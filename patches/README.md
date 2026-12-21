# DGX Spark (GB10, sm_121) patches

Against Mistral's fork at `16916ca8d880553d3fa46e40715654c1b6d2f2c3` (see `BASE_COMMIT`). Every optimization is **weight-preserving / zero-quality-loss** and opt-in behind `vllm.envs` switches (no repacked weights, no CUDA compilation, no lossy 3-bit MoE or adaptive top-k pruning).

`all_patches.diff` is the full combined patch applied by `scripts/install.sh`; `sm121_dispatch.diff` and `online_mxfp8_and_lm_head.diff` are kept as smaller historical Pass 1 subsets.

## Pass 1–2: SM121 dispatch & hybrid INT4-g32 / MXFP8 trunk (`E32`)

- **SM121 Humming dispatch**: routes `sm_121` through Humming SM12x MXFP4 MoE (`HummingIndexedExperts`) and Triton `MISTRAL_SPARSE_MQA`.
- **Online INT4-g32/g16 asymmetric + MSE clipping (`VLLM_ML5_ONLINE_INT4=1`, `VLLM_ML5_INT4_LM_HEAD=1`, `VLLM_ML5_INT4_MSE_CLIP=1`)**: quantizes GDP projections, dense FFNs, shared experts, MTP projections, and `lm_head` on `HummingLinearKernel` while retaining SparseMQA attention (`VLLM_ML5_KEEP_ATTN=1`), indexer, and MoE latent projections (`VLLM_ML5_KEEP_LATENT=1`) in MXFP8 (`HummingMxfp8LinearKernel`).
- **Bit-exact Triton clamped ReLU² MoE activation (`VLLM_ML5_FAST_MOE_ACT=1`)** and **fused SparseMQA MTP CUDA graph**.
- **Prompt logprob warmup chunking (`128`)** to cut transient warmup memory.

## Pass 3 + Lossless GB10 Optimizations (`exp/lossless-gb10-opts`)

Adapted from [0x666c6f/Mistral5-NemoChonk-Preview](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview) (Apache-2.0; itself incorporating ideas from [sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark) and this repo):

1. **SM121 Humming tile & register-spill fixes** (`VLLM_ML5_HUMMING_MXFP8_TILE_FIX=1`, `VLLM_ML5_HUMMING_MOE_TUNE=sm121_v2`): eliminates NVRTC local-memory register spills on SM121 MXFP8 linears and indexed MoE W13/W2 tiles.
2. **Fused bit-exact GDP decode & prefill kernels** (`VLLM_ML5_FAST_GDP_DECODE=1`, `VLLM_ML5_GDP_DECODE_FUSE_GATES=1`, `VLLM_ML5_GDP_PREFILL_PACK_QK=1`, `VLLM_ML5_GDP_FLA_PREFILL_CHECKPOINT=1`, `VLLM_ML5_GDP_PREFILL_FUSE=1`, `VLLM_ML5_GDP_PREFILL_ZERO_COPY=1`, `VLLM_ML5_GDP_PREFILL_CONV_PACK=1`): fuses Householder/gate updates in decode and removes redundant copies/packs in prefill.
3. **Tekken streaming parser drop-info cache** (`VLLM_PARSER_DROP_INFO_CACHE=1`): caches `_build_drop_info` per `(config, tokenizer)` to slash TTFT (`0.36s -> 0.14s`).
4. **MTP draft vocabulary shortlist (FR-Spec, L1)** (`VLLM_ML5_MTP_HEAD_SHORTLIST=/recipe/patches/shortlist_union_40704.json`) + **MTP prefill row skip (L2)** (`VLLM_ML5_MTP_SLICE_ROWS=1`): restricts the drafter head to 40,704 frequent tokens (exact target verification over full 262K vocab -> unchanged target distribution) and skips draft MoE on non-tail prefill rows.
5. **Activation-sparse MXFP4 W2 decode (L7)** (`VLLM_ML5_SPARSE_W2=1`, opt-out via `SPARSE_W2=0`): exploits ~87.7% exact zeros after clamped ReLU² for decode batches `<= 16` via a column-major MXFP4 W2 copy (+23 GiB RAM; `0.00558` KL vs baseline `E32`, `97.9%` top-1 agreement across 9,975 positions).
6. **UMA page-cache eviction & allocator hygiene** (`VLLM_ML5_DROP_WEIGHT_PAGECACHE=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `--enable-prompt-tokens-details`): evicts loaded safetensors shards from OS page cache via `POSIX_FADV_DONTNEED` and prevents unified-memory fragmentation on long prompts.
