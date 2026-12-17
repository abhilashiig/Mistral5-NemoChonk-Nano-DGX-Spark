# DGX Spark (GB10, sm_121) patches

Against Mistral's fork at `16916ca8d880553d3fa46e40715654c1b6d2f2c3` (see `BASE_COMMIT`). Each patch applies cleanly to a pristine checkout. `all_patches.diff` (+446 -27 across 11 files) is the full combined patch applied by `scripts/install.sh`; `sm121_dispatch.diff` and `online_mxfp8_and_lm_head.diff` are kept as smaller historical Pass 1 subsets. The RTX 3090 patches (separate repo) touch some of the same lines, so use one set per source tree.

## `sm121_dispatch.diff` (+11 -3): needed to run at all

The fork's MXFP4 MoE path on Blackwell is a CuTe-DSL W4A8 kernel that needs tcgen05, which GB10 (sm_121) does not have. GB10 does have Humming's SM12x MXMMA (block-scaled `mma.sync`) kernels, and Humming is the only MoE backend that implements the experts' clamped ReLU^2.

- `nvidia/moe.py`: `moe_backend="humming"` on the SM12x family too (was SM90 only).
- `nvidia/mxfp4_routed_experts.py`: SM12x takes the Hopper route (`Mxfp4MoEMethod` for the packed experts) instead of the tcgen05-only W4A8 method.
- `nvidia/sparse_mqa.py`: the sparse-MQA backend accepts capability major 12 (Triton kernels).

The trunk keeps the checkpoint's MXFP8 layers and the KV cache keeps the fork's `fp8_ds_mla` default.

## `online_mxfp8_and_lm_head.diff` (+107 -2): Pass 1 opt-in 8-bit switches

The checkpoint ships the 32 GDP (linear attention) projections, the latent MoE down/up projections and the lm_head in BF16. At batch 1 that is most of the ~8.2 GB read per token, and GB10 decode is memory-bandwidth bound.

- `VLLM_ML5_ONLINE_MXFP8=1` (`fp8_scales.py`, `model.py`): stop excluding those BF16 projections from MXFP8, and quantize them at load time with the same rule the checkpoint's own scales follow: one e8m0 scale per 1x32 block, `2^ceil(log2(amax / 448))`. We checked that rule against two of Mistral's scaled layers (`layers.3.ffn.ffn.w1`, `layers.5.attention.wq`): 100% match.
- `VLLM_ML5_MXFP8_LM_HEAD=1` (`model.py`, `logits_processor.py`, TP=1 only): an MXFP8 copy of the lm_head that the logits processor uses instead of the BF16 weight. FlashInfer's `mm_mxfp8` only outputs BF16/FP16, so logits come out in BF16 and are upcast to the FP32 head dtype (stock accumulates the head in FP32). The MTP drafter shares the lm_head module, so draft logits use it too.

## Pass 2 additions in `all_patches.diff` (default `E32` hybrid INT4 + MXFP8 path)

All quantization switches remain opt-in and off by default unless set by `scripts/start.sh` (which now defaults to `VARIANT=E32`).

1. **Online INT4 asymmetric (`g32` / `g16`) with MSE-optimal range clipping (`online/int4.py`, `fp8_scales.py`, `mxfp4_routed_experts.py`, `model.py`)**:
   - `VLLM_ML5_ONLINE_INT4=1`, `VLLM_ML5_INT4_LM_HEAD=1`, `VLLM_ML5_INT4_GROUP_SIZE=32|16` (using `Int4PerGroup32AsymLMHeadMethod` / `Int4PerGroup16AsymLMHeadMethod` on Humming's `HummingLinearKernel` W4A16).
   - `VLLM_ML5_INT4_MSE_CLIP=1` (default on): vectorized GPU MSE-optimal per-group range shrinking (`shrink` over `(1.0, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76)`) at load time, plus experimental online NVFP4 support (`VLLM_ML5_ONLINE_NVFP4=1`, `VLLM_ML5_NVFP4_LM_HEAD=1`).
2. **Selective 8-bit retention (`VLLM_ML5_KEEP_ATTN=1`, `VLLM_ML5_KEEP_LATENT=1` in `fp8_scales.py`, `mxfp4_routed_experts.py`, `model.py`)**:
   - Keeps SparseMQA `qkv_proj` / `o_proj` (`input_size == 4096`), `indexer.wq_b`, and routed expert latent `down/up` projections in MXFP8 (on `HummingMxfp8LinearKernel` when `B12xMxfp8LinearKernel` is disabled), while DeltaNet (`wqkv_gate`, `o_proj`), shared experts, dense FFNs, MTP projections, and `lm_head` run in 4-bit `HummingLinearKernel`.
   - Dequantizes MXFP8 checkpoint weights to BF16 during `prepare_ml5_weights` for 4-bit target layers, and handles `pending_bf16` fallback cleanly for retained MXFP8 layers.
3. **Free redundant BF16 `lm_head.weight` (`model.py`)**:
   - Releases the ~1.61 GiB BF16 `lm_head.weight` after `load_weights` once the quantized `logits_*` head is populated (`logits_int4` / `logits_nvfp4` / `logits_mxfp8`).
4. **Honor `VLLM_DISABLED_KERNELS` in `init_nvfp4_linear_kernel` (`kernels/linear/__init__.py`)**:
   - Clears `force_kernel` when present in `VLLM_DISABLED_KERNELS`, preventing forced selection of `MarlinNvFp4LinearKernel` on `sm_121`.
5. **Warmup transient peak reduction (`vllm/v1/worker/gpu/sample/prompt_logprob.py`)**:
   - Reduces `CHUNK_SIZE` from `1024` to `128`, cutting warmup peak memory overhead (~4.05 GiB down to ~2.03 GiB) and freeing ~0.5M+ tokens of GPU KV cache capacity.
6. **Bit-exact fast Triton MoE activation (`nvidia/mlp.py`, `fused_humming_moe.py`)**:
   - `VLLM_ML5_FAST_MOE_ACT=1` (default on): adds `_clamped_relu2_bf16_exact_into` to compute clamped ReLU^2 on BF16 directly in Triton (`max_diff = 0.0`, 100% bit-exact match vs `humming::launch_process_input`), eliminating ~2.35 ms/tok of Humming input-processing launch overhead.
7. **Fused multi-step MTP CUDA graph for `MISTRAL_SPARSE_MQA` (`nvidia/sparse_mqa.py`)**:
   - Enables `supports_draft_decode_metadata_update = (self.dcp_size == 1)` and implements `update_draft_decode_metadata`, removing the `"cannot update draft decode metadata in place"` fallback so all MTP draft steps execute inside one fused CUDA graph.

Bytes read per decoded token, from the checkpoint headers (`tools/bytes_est.py`): stock `8.21 GB`, variant `A` `6.19 GB`, variant `B` `5.41 GB`, variant `E` (`g16`) `4.34 GB`, variant `E32` (`g32`) `3.87 GB`.
