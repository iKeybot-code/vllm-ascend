# A3 FLA FP32 checkpoints

The vLLM-Ascend fast path uses the optional FP32 checkpoint interface in the A3 FLA runtime. The companion patch applies to [flash-linear-attention-npu at `7b0b1b7c14d87bba0e057a1ed341dd77a2c02b4b`](https://github.com/flashserve/flash-linear-attention-npu/commit/7b0b1b7c14d87bba0e057a1ed341dd77a2c02b4b).

Apply `a3-fla-fp32-checkpoint.patch` in that checkout. On the A3 CANN build environment, build the OPP overlay and a wheel exporting the GDN forward adapter.

```bash
bash build.sh --soc=ascend910_93 --pkg --vendor_name=fla_npu_transformer \
  --ops=chunk_gated_delta_rule_fwd,chunk_fwd_h
cd torch_custom/fla_npu
FLA_NPU_SOC=ascend910_93 FLA_NPU_OVERLAY_OPS=chunk_gated_delta_rule_fwd \
  python3 setup.py bdist_wheel
```

Install both artifacts in the isolated inference environment before starting vLLM. Use the paths to the built wheel and run package.

```bash
python3 -m fla_npu_opp_manage --overlay --source "$FLA_WHEEL"
python3 -m fla_npu_opp_manage --overlay --source "$FLA_OPP_RUN"
```

Confirm that the OPP manager reports an active combination. The vLLM-Ascend integration checks the adapter signature at runtime and retains the existing exporter when the optional interface is unavailable.
