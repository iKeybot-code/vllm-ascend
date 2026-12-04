# SPDX-License-Identifier: Apache-2.0
from contextvars import ContextVar
from dataclasses import dataclass, field

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.request import Request


@dataclass(frozen=True)
class GDNPrefillCheckpointGroup:
    group_id: int
    block_size: int


@dataclass(frozen=True)
class GDNPrefillCheckpointPlan:
    request_id: str
    query_start: int
    query_end: int
    position: int
    groups: tuple[GDNPrefillCheckpointGroup, ...]

    @property
    def num_pages(self) -> int:
        return len(self.groups)


@dataclass(frozen=True)
class GDNPrefillCheckpointTarget:
    request_id: str
    group_id: int
    position: int
    block_id: int
    query_start: int
    query_end: int
    reservation_id: int


@dataclass
class GDNPrefillCheckpointStep:
    candidate: GDNPrefillCheckpointPlan | None = None
    plans: dict[str, GDNPrefillCheckpointPlan] = field(default_factory=dict)
    targets: list[GDNPrefillCheckpointTarget] = field(default_factory=list)


@dataclass
class _Reservation:
    plan: GDNPrefillCheckpointPlan
    blocks: tuple[KVCacheBlock, ...]
    cancelled: bool = False


class GDNPrefillCheckpointBlocks:
    """Own all checkpoint pages for a request until completion or rollback."""

    def __init__(self, pool: BlockPool):
        self.pool = pool
        self._pending: dict[int, _Reservation] = {}
        self._next_reservation_id = 0
        # A count records the failed admission. None marks a recovered retry
        # already attempted, after which the native path must get a turn.
        self._native_retries: dict[str, int | None] = {}

    def retry_native(self, request_id: str) -> None:
        self._native_retries.setdefault(request_id, self.pool.get_num_free_blocks())

    def take_native_retry(self, request_id: str) -> bool:
        if request_id not in self._native_retries:
            return False
        failed_free = self._native_retries[request_id]
        if failed_free is not None and self.pool.get_num_free_blocks() > failed_free:
            self._native_retries[request_id] = None
            return False
        del self._native_retries[request_id]
        return True

    def reserve(self, plan: GDNPrefillCheckpointPlan) -> tuple[GDNPrefillCheckpointTarget, ...]:
        hash_size = self.pool.hash_block_size
        if not plan.query_start < plan.position < plan.query_end or plan.position % hash_size:
            raise ValueError("Checkpoint position must be inside the query and hash aligned")
        if (
            not plan.groups
            or len({group.group_id for group in plan.groups}) != plan.num_pages
            or any(group.block_size <= 0 or group.block_size % hash_size for group in plan.groups)
        ):
            raise ValueError("Checkpoint groups must be unique with hash-aligned block sizes")
        if plan.num_pages > self.pool.get_num_free_blocks():
            return ()
        blocks = tuple(self.pool.get_new_blocks(plan.num_pages))
        self._native_retries.pop(plan.request_id, None)
        reservation_id = self._next_reservation_id
        self._next_reservation_id += 1
        self._pending[reservation_id] = _Reservation(plan, blocks)
        return tuple(
            GDNPrefillCheckpointTarget(
                plan.request_id, group.group_id, plan.position, block.block_id, plan.query_start, plan.query_end, reservation_id
            )
            for group, block in zip(plan.groups, blocks, strict=True)
        )

    def cancel_request(self, request_id: str) -> None:
        self._native_retries.pop(request_id, None)
        for reservation in self._pending.values():
            if reservation.plan.request_id == request_id:
                reservation.cancelled = True

    def finish(self, reservation_id: int, request: Request | None = None) -> bool:
        """Publish a completed request's pages, or release unpublished pages."""
        reservation = self._pending[reservation_id]
        if request is not None and reservation.plan.request_id != request.request_id:
            raise ValueError("Checkpoint completion belongs to another request")
        del self._pending[reservation_id]
        publish = request is not None and not reservation.cancelled
        plan, blocks = reservation.plan, reservation.blocks
        try:
            if request is not None and publish:
                for group, block in zip(plan.groups, blocks, strict=True):
                    self.pool.cache_partial_block(
                        request, block, plan.position, group.group_id, group.block_size
                    )
        except Exception:
            # The held pages belong exclusively to this reservation. Remove
            # any hashes published before a later group failed.
            for block in blocks:
                if block.block_hash is not None:
                    self.pool._maybe_evict_cached_block(block)
            raise
        finally:
            self.pool.free_blocks(blocks)
        return publish


def checkpoint_pages(manager) -> GDNPrefillCheckpointBlocks:
    pages = getattr(manager, "_ascend_gdn_prefill_checkpoint_blocks", None)
    if pages is None:
        pages = GDNPrefillCheckpointBlocks(manager.block_pool)
        manager._ascend_gdn_prefill_checkpoint_blocks = pages
    return pages


gdn_checkpoint_step: ContextVar[GDNPrefillCheckpointStep | None] = ContextVar(
    "ascend_gdn_checkpoint_step", default=None
)
worker_checkpoint_targets: ContextVar[tuple[GDNPrefillCheckpointTarget, ...]] = ContextVar(
    "ascend_worker_checkpoint_targets", default=()
)
