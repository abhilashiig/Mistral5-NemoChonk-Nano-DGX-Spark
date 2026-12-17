# DGX Spark (GB10, sm_121) patches

Against Mistral's fork at `16916ca8d880553d3fa46e40715654c1b6d2f2c3` (see `BASE_COMMIT`). Each one applies cleanly to a pristine checkout; `all_patches.diff` is the two below together and is what `scripts/install.sh` applies. The RTX 3090 patches (separate repo) touch the same lines, so use one set per source tree.

## `sm121_dispatch.diff` (+11 -3): needed to run at all

The fork's MXFP4 MoE path on Blackwell is a CuTe-DSL W4A8 kernel that needs tcgen05, which GB10 (sm_121) does not have. GB10 does have Humming's SM12x MXMMA (block-scaled `mma.sync`) kernels, and Humming is the only MoE backend that implements the experts' clamped ReLU^2.

- `nvidia/moe.py`: `moe_backend="humming"` on the SM12x family too (was SM90 only).
- `nvidia/mxfp4_routed_experts.py`: SM12x takes the Hopper route (`Mxfp4MoEMethod` for the packed experts) instead of the tcgen05-only W4A8 method.
- `nvidia/sparse_mqa.py`: the sparse-MQA backend accepts capability major 12 (Triton kernels).

The trunk keeps the checkpoint's MXFP8 layers and the KV cache keeps the fork's `fp8_ds_mla` default.

## `online_mxfp8_and_lm_head.diff` (+107 -2): opt-in 8-bit, off unless the env vars are set

The checkpoint ships the 32 GDP (linear attention) projections, the latent MoE down/up projections and the lm_head in BF16. At batch 1 that is most of the ~8.2 GB read per token, and GB10 decode is memory-bandwidth bound.

- `VLLM_ML5_ONLINE_MXFP8=1` (`fp8_scales.py`, `model.py`): stop excluding those BF16 projections from MXFP8, and quantize them at load time with the same rule the checkpoint's own scales follow: one e8m0 scale per 1x32 block, `2^ceil(log2(amax / 448))`. We checked that rule against two of Mistral's scaled layers (`layers.3.ffn.ffn.w1`, `layers.5.attention.wq`): 100% match.
- `VLLM_ML5_MXFP8_LM_HEAD=1` (`model.py`, `logits_processor.py`, TP=1 only): an MXFP8 copy of the lm_head that the logits processor uses instead of the BF16 weight. FlashInfer's `mm_mxfp8` only outputs BF16/FP16, so logits come out in BF16 and are upcast to the FP32 head dtype (stock accumulates the head in FP32). The MTP drafter shares the lm_head module, so draft logits use it too. The BF16 lm_head stays loaded (about 0.83 GB extra); it could be dropped later.

Bytes read per decoded token, from the checkpoint headers (`tools/bytes_est.py`): stock 8.21 GB, variant A (GDP + latent to MXFP8) 6.19 GB, variant B (A + lm_head) 5.41 GB.

These switches only change numerics if you set them. For speed they need a fast MXFP8 GEMM: run them with `scripts/start_fp8.sh`, which also moves every MXFP8 linear to FlashInfer's b12x kernel (README, known limits).
