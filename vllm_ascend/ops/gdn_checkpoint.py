# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Export GDN recurrent states at planned prefix-cache boundaries."""

import torch
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ops.triton.fla.chunk import chunk_gated_delta_rule_checkpoint
from vllm_ascend.utils import get_mamba_cache_mode, vllm_version_is

GDN_CHECKPOINT_ALIGNMENT = 64


def _supports_checkpoint_boundary_policy(config) -> bool:
    transfer = config.kv_transfer_config
    if transfer is None:
        # Local prefill keeps the original checkpoint eligibility. Layer
        # initialization performs the model and cache capability checks.
        return True

    # Limit PD to the non-pooled pull producer. Its prefix lookup and final
    # state transfer share the same truncated prompt endpoint.
    extra_config = transfer.kv_connector_extra_config or {}
    return not (
        transfer.kv_connector != "MooncakeConnectorV2"
        or transfer.kv_role != "kv_producer"
        or not {"prefill", "decode"} <= set(extra_config)
        or "pool" in extra_config
        or extra_config.get("use_layerwise", False)
        or not getattr(config.model_config, "enforce_eager", False)
        or not getattr(config.cache_config, "enable_prefix_caching", False)
        or getattr(config.cache_config, "prefix_cache_retention_interval", None) != 0
        or getattr(config.parallel_config, "prefill_context_parallel_size", 1) != 1
        or getattr(config.parallel_config, "decode_context_parallel_size", 1) != 1
        or getattr(config.parallel_config, "use_ubatching", False)
    )


def initialize_gdn_checkpoints(layer) -> None:
    if not get_ascend_config().gdn_internal_prefill_checkpoints:
        return
    # Do not advertise unsupported layers: the upstream all-layer capability
    # check keeps the scheduler's split fallback when any layer cannot export.
    config = layer.vllm_config
    if (
        get_mamba_cache_mode(config.cache_config) != "align"
        or config.parallel_config.prefill_context_parallel_size != 1
        or config.model_config.dtype != torch.bfloat16
        or config.parallel_config.use_ubatching
        or layer.head_k_dim != 128
        or layer.head_v_dim != 128
    ):
        return
    if not _supports_checkpoint_boundary_policy(config):
        logger.warning_once("GDN internal prefill checkpoints are disabled for this KV transfer configuration.")
        return
    from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointExporter

    from vllm_ascend.attention.gdn import use_fla_checkpoint_prefill

    layer._ascend_gdn_prefill_backend = "fla" if use_fla_checkpoint_prefill() else "triton"
    layer._ascend_internal_checkpoint_enabled = True
    layer.register_buffer("_ascend_checkpoint_workspace", None, persistent=False)
    layer._checkpoint_alignment = GDN_CHECKPOINT_ALIGNMENT
    layer._max_num_batched_tokens = config.scheduler_config.max_num_batched_tokens
    layer._checkpoint_exporter = MambaPrefillCheckpointExporter(state_len=layer.conv_kernel_size - 1)


def ensure_gdn_checkpoint_workspace(layer, tensor):
    if getattr(layer, "_exports_checkpoints", False) and layer._ascend_checkpoint_workspace is None:
        # Allocate during the profiling forward, including when its metadata is
        # None, so KV-cache sizing accounts for the persistent FP32 snapshots.
        shape = (
            layer.vllm_config.scheduler_config.max_num_seqs,
            layer.num_v_heads // layer.tp_size,
            layer.head_v_dim,
            layer.head_k_dim,
        )
        # With ubatching excluded, layer export is ordered before the next
        # layer's recurrence on the worker stream. Share scratch, not KV state.
        context = getattr(layer.vllm_config.compilation_config, "static_forward_context", None) or {}
        for candidate in context.values():
            workspace = getattr(candidate, "_ascend_checkpoint_workspace", None)
            if (
                workspace is not None
                and getattr(candidate, "vllm_config", None) is layer.vllm_config
                and tuple(workspace.shape) == shape
                and workspace.dtype == torch.float32
                and workspace.device == tensor.device
            ):
                layer._ascend_checkpoint_workspace = workspace
                return
        layer._ascend_checkpoint_workspace = tensor.new_empty(shape, dtype=torch.float32)


def _write_gdn_checkpoint(layer, checkpoint, raw_qkv, states, cu_seqlens) -> None:
    # Ascend's conv state is [page, history, channel]; the shared exporter
    # accepts [page, channel, history]. Preserve its padded page strides.
    # TODO(vllm-ascend): Remove this version gate when v0.36.0 support ends;
    # upstream vllm commit 60d79086 added the optional `trackers` argument to
    # MambaPrefillCheckpointExporter.export on main.
    # Ascend's GDN kv_cache is (conv_state, ssm_state), plus an FP32
    # RecoverSSM state when enabled (use_replayssm is forced False there).
    # No ReplaySSM trackers are allocated, so never pass ssm_state as one.
    use_replayssm = getattr(layer, "use_replayssm", False)
    layer._checkpoint_exporter.export(
        checkpoint,
        raw_qkv=raw_qkv,
        conv_state=layer.kv_cache[0].transpose(-1, -2),
        recurrent_checkpoint=states,
        recurrent_state=layer.kv_cache[1],
        cu_seqlens=cu_seqlens,
        **(
            {}
            if vllm_version_is("0.36.0")
            else {"trackers": layer.kv_cache[-1] if (use_replayssm and len(layer.kv_cache) > 2) else None}
        ),
    )


def run_fla_checkpoint_prefill(
    layer, metadata, raw_qkv, q, k, v, g, beta, initial_state, fused_fwd, *, head_first_qkv=None
):
    """Restart CHUNK32/64 at the cache-dtype state written to the checkpoint page."""
    from vllm_ascend.device.device_op import DeviceOperator

    prefill_meta = metadata.non_spec_prefill_metadata
    plan = prefill_meta.fla_checkpoint_plan
    scale = k.shape[-1] ** -0.5
    cache_dtype = layer.kv_cache[1].dtype if layer is not None else initial_state.dtype

    if plan is None:
        first, final_state_cache = DeviceOperator.fla_gdn_prefill(
            q, k, v, g, beta, initial_state, scale, prefill_meta.chunk, fused_fwd, disable_recompute=True
        )
        final_state_cache = final_state_cache.to(cache_dtype).contiguous()
        _write_gdn_checkpoint(layer, metadata.checkpoint, raw_qkv, final_state_cache, metadata.prefill_query_start_loc)
        return first, final_state_cache

    if plan.pack is not None:
        tokens, nk, dim = q.shape[1:]
        nv = v.shape[2]
        if (
            head_first_qkv is not None
            and plan.qkv_pack is not None
            and plan.qkv_heads == (nk, nv)
            and head_first_qkv.shape == (2 * nk + nv, tokens, dim)
            and head_first_qkv.is_contiguous()
        ):
            packed = head_first_qkv.view(-1, dim).index_select(0, plan.qkv_pack)
            # narrow returns views, unlike split which can launch Slice on NPU.
            q, k, v = (
                packed.narrow(0, offset * tokens, heads * tokens).view(1, tokens, heads, dim)
                for offset, heads in ((0, nk), (nk, nk), (2 * nk, nv))
            )
            del packed
        else:
            q, k, v = (x.index_select(1, plan.pack) for x in (q, k, v))
        g, beta = (x.index_select(1, plan.pack) for x in (g, beta))
    else:
        # Slicing head-first views makes each FLA call materialize its own
        # sequence-major Q/K/V. Pack once so both token ranges are views.
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()

    def prefill(span, state, chunks):
        output, final_state = DeviceOperator.fla_gdn_prefill(
            q[:, span],
            k[:, span],
            v[:, span],
            g[:, span],
            beta[:, span],
            state,
            scale,
            chunks,
            fused_fwd,
            disable_recompute=True,
        )
        # Keep rows dense in cache_dtype for checkpoint export, tail resume, and final scatter.
        return output, final_state.to(cache_dtype).contiguous()

    first, final_state_cache = prefill(slice(plan.first_tokens), initial_state, plan.first)
    # First-stage rows retain their original order. The convolution window
    # always addresses the original tokens, not the packed FLA inputs.
    _write_gdn_checkpoint(layer, metadata.checkpoint, raw_qkv, final_state_cache, metadata.prefill_query_start_loc)

    rows = plan.tail_rows
    if rows is None:
        tail_state = final_state_cache
    elif isinstance(rows, slice):
        tail_state = final_state_cache[rows]
    else:
        tail_state = final_state_cache.index_select(0, rows)
    second, final = prefill(slice(plan.first_tokens, None), tail_state, plan.second)
    # Release the packed inputs before materializing the combined output.
    q = k = v = g = beta = None
    if isinstance(rows, slice):
        tail_state.copy_(final)
        final = final_state_cache
    elif rows is not None:
        final_state_cache.index_copy_(0, rows, final)
        final = final_state_cache
    del tail_state, final_state_cache
    output = torch.cat((first, second), dim=1)
    if plan.pack is not None:
        output = output.index_select(1, plan.unpack)
    return output, final


def run_gdn_checkpoint_prefill(layer, metadata, raw_qkv, q, k, v, g, beta, initial_state):
    checkpoint = metadata.checkpoint
    cu_seqlens = metadata.prefill_query_start_loc
    states = None if checkpoint is None else layer._ascend_checkpoint_workspace[: initial_state.shape[0]]
    output, final_state = chunk_gated_delta_rule_checkpoint(
        q,
        k,
        v,
        g,
        beta,
        initial_state.transpose(-1, -2),
        cu_seqlens,
        metadata.non_spec_prefill_metadata.chunk,
        states,
        None if checkpoint is None else checkpoint.checkpoint_offsets,
        checkpoint_state_dtype=layer.kv_cache[1].dtype,
    )
    if checkpoint is not None:
        _write_gdn_checkpoint(layer, checkpoint, raw_qkv, states, cu_seqlens)
    return output, final_state.transpose(-1, -2).contiguous()
