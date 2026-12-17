# Mistral 5 Nano (NemoChonk 95B-A7B Preview) on one DGX Spark: vLLM, 1M context, MTP, optional 8-bit trunk

**Status: checkpoint (2026-12-17).** The model serves on a single DGX Spark at its full 1,048,576-token context with MTP, reasoning, tool calling and vision, and passes our quality bar as shipped (17/17 functional checks, GSM8K-50 49/50). This repo is the working recipe, our patches to Mistral's vLLM fork, an opt-in 8-bit load path that roughly doubles single-user speed, and the first measurements.

Mistral's reference engine for [Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) is a [vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview) that supports Hopper (sm_90) and Blackwell datacenter GPUs (sm_100/103) only. The DGX Spark's GB10 is sm_121: no tcgen05, so the fork's Blackwell MoE kernel cannot run. This recipe sends GB10 down the Hopper route with Humming's SM12x MXFP4 kernels, runs in the vllm-omni nightly container (the matching torch and FlashInfer for aarch64), and adds an option to quantize the checkpoint's BF16 layers to MXFP8 at load on FlashInfer's SM12x-native b12x kernel.

For the other platform, see [tonyd2wild/Mistral5-NemoChonk-Nano-4x-RTX3090](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-4x-RTX3090) (four RTX 3090s, tensor parallel 4).

Unofficial community recipe. Not affiliated with Mistral AI or NVIDIA. This repo has no weights.

| | Stock (as shipped) | 8-bit variant A | 8-bit variant B |
|---|---|---|---|
| Launch | `scripts/start.sh` | `VARIANT=A scripts/start_fp8.sh` | `scripts/start_fp8.sh` (default variant) |
| What changes | nothing | GDP and latent MoE projections to MXFP8 at load, all MXFP8 on b12x | A + the lm_head in MXFP8 |
| Context per request | 1,048,576 | 1,048,576 | 1,048,576 |
| KV pool (MTP on, `GMU=0.75`) | 4,257,355 tokens | 4,526,010 tokens | 4,161,407 tokens |
| Decode, 1 user, temp 0 (MTP 3) | 29.3 tok/s | 38.5 tok/s | **52.0 tok/s** |
| Decode per user / aggregate, 4 users | 25.4 / 51.2 tok/s | 30.6 / 61.5 tok/s | 36.0 / 74.9 tok/s |
| Time to first token, short prompt | 0.45 s | 0.42 s | 0.38 s |
| MTP acceptance (3 draft tokens) | mean accepted length 2.37 to 2.40 | 2.33 to 2.40 | 2.37 to 2.38 |
| Top-1 agreement with stock / mean KL | 0.977 / 0.0047 (run-to-run floor) | 0.968 / 0.0092 | 0.965 / 0.0101 |
| GSM8K-50 / functional checks | 49 of 50 / 17/17 | 49 of 50 / 17/17 | 48 of 50 / 17/17 |

Cold prefill (stock): about 2,500 tok/s on 8K and 32K-token prompts. Weights in memory: 59.8 GiB stock with MTP, 58.8 GiB variant B with MTP.

As of 2026-12-17 our Spark serves variant B with MTP 3 at 1,048,576 context on its OpenAI API. Stock is the default in this repo (`start.sh`) and the rollback.

## 1. The model

- **Mistral 5 Nano Preview** (NemoChonk family), jointly pretrained by Mistral and NVIDIA, released 2026-12-17 (model card changelog). 95.2B total parameters, 6.7B active. 1,048,576-token context. Text and image in, text out. Tool calling. Reasoning effort `low`, `high` or `max`.
- 72 sublayers: 32 GDP linear-attention layers, 8 sparse-MQA ("DSA") attention layers with one KV head and a top-2048 indexer, 28 MoE layers (512 routed experts, top 10, plus a shared expert, with latent down/up projections) and 4 dense FFN layers. One MTP layer used for 3 draft tokens. A 30-layer vision encoder. 262,144-token vocabulary.
- Checkpoint: [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), 63.3 GB (4 safetensors shards, `params.json`, `tekken.json`). The routed experts are packed MXFP4. Part of the trunk carries MXFP8 block scales and is served as MXFP8; the GDP projections, the latent MoE projections and the lm_head are BF16 with no scales. Those BF16 layers are what the 8-bit variants quantize.
- The model card's hardware: 1x H100 or H200. License: Mistral 5 Ecosystem Open-Weight License, a modified MIT license (see `MODEL_LICENSE.md`).

```bash
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ~/models/NemoChonk-Nano-95B-A7B-Preview
(cd ~/models/NemoChonk-Nano-95B-A7B-Preview && sha256sum -c /path/to/this/repo/scripts/weights.sha256)
```

## 2. Hardware and software (as tested)

| Item | Value |
|---|---|
| System | DGX Spark, GB10 (sm_121), 128 GB unified memory |
| OS | Ubuntu 24.04.5 LTS, kernel 7.0.0-1025-nvidia |
| Driver / CUDA | 580.178.04 / 13.0 |
| Container image | `vllm/vllm-omni:nightly-f6e0087788a977e906200deb77e2605f5a9ca5d1`: Python 3.12, torch 2.14.0+cu132, flashinfer 0.7.6.post1 with the sm121a JIT cache, humming-kernels 0.1.20, nvidia-cutlass-dsl 4.8.0 |
| Python env | a venv inside the container with `--system-site-packages` (reuses the image's packages); the fork adds mistral_common 2.0.0rc1, huggingface_hub 2.8.0, meteorjson |
| Engine | Mistral's fork at `16916ca8d880553d3fa46e40715654c1b6d2f2c3`, editable install on the precompiled aarch64 CUDA 13.2 kernels pinned by the model card (`5443de9e975463966b139b7d0432f074b3f0cfc2`; `_C` has sm_120 SASS, which runs on sm_121) + `patches/` |

## 3. Install

```bash
git clone https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark.git
cd Mistral5-NemoChonk-Nano-DGX-Spark
NEMO_HOME=~/nemochonk MODEL_DIR=~/models/NemoChonk-Nano-95B-A7B-Preview ./scripts/install.sh
```

`install.sh` clones the fork into `$NEMO_HOME/src` at the pinned commit, applies `patches/all_patches.diff`, pulls the image and creates a long-lived container named `nemochonk` (mounts: `$NEMO_HOME` at `/work`, the weights read-only at `/model`, this repo read-only at `/recipe`), makes a venv inside it that reuses the image's packages, and installs the fork editable on the precompiled kernels. Nothing is compiled. Settings live in `scripts/common.sh`; all of them can be overridden from the environment. The serve scripts expect the GPU to be free.

**Things the model card's install does not cover:**

1. **The patches.** The fork's Blackwell MoE kernel (CuTe-DSL W4A8) needs tcgen05, which GB10 does not have. `patches/sm121_dispatch.diff` sends sm_121 down the Hopper route with Humming's SM12x kernels and lets sparse MQA run its Triton kernels. See `patches/README.md`.
2. **The vllm-omni nightly image.** The fork wants torch 2.14.0 and FlashInfer 0.7.6.post1; that image has exactly those for aarch64, plus FlashInfer's sm121a JIT cache. `scripts/constraints.txt` pins the image's versions so pip leaves them alone.
3. **`VLLM_MAIN_CUDA_VERSION=13.2`** next to `VLLM_USE_PRECOMPILED=1`, so pip picks the aarch64 CUDA 13.2 precompiled wheel. No CUDA compile.
4. **`PYTHONPATH=/work/src`.** Otherwise the image's own vLLM 0.35 wins over the editable install.
5. **`VLLM_PLUGINS=""`** so the vllm-omni and LMCache plugins in the image do not load.
6. **`git config --global --add safe.directory /work/src`** inside the container (root in the container, your uid on the clone).
7. **`--mm-encoder-attn-backend TORCH_SDPA`.** The precompiled FlashAttention for the vision encoder only has PTX built by CUDA 13.2; driver 580 is CUDA 13.0, so it fails with `cudaErrorUnsupportedPtxVersion`.

## 4. Run

```bash
./scripts/start.sh                  # stock weights, MTP 3, 1,048,576 context, port 8000
VARIANT=A ./scripts/start_fp8.sh    # 8-bit GDP + latent projections
./scripts/start_fp8.sh              # variant B: A + 8-bit lm_head (start_fp8.sh's default)
VARIANT=S2 ./scripts/start_fp8.sh   # stock weights, only the b12x kernel switch
MTP=0 ./scripts/start.sh            # any of the above without MTP
./scripts/stop.sh
```

`start.sh` runs `scripts/serve.sh` inside the container and waits for the server. Env overrides: `PORT` (8000), `MAXLEN` (1048576), `MAXSEQS` (16), `MAXBATCHED` (8192), `GMU` (0.75), `MTP` (1), `MTP_TOKENS` (3). Logs go to `$NEMO_HOME/logs/`, newest at `serve_latest.log`. Weights load in about 40 to 75 s.

| Flag or setting | Why |
|---|---|
| `--tokenizer-mode mistral --config-format mistral --load-format mistral` | The checkpoint ships Mistral-format `params.json` and `tekken.json`, as the model card runs it. |
| `--max-model-len 1048576` | The model's full context. |
| `--gpu-memory-utilization 0.75` | Leaves about a quarter of the 128 GB unified memory to the OS and everything else, and still gives a 4.2M to 4.5M-token KV pool (about 4 full 1M-token requests). |
| `--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'` | The checkpoint's own MTP layer, as the model card runs it. |
| `--mm-encoder-attn-backend TORCH_SDPA` | Section 3. |
| `--reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice` | Reasoning in `message.reasoning`, OpenAI-style tool calls. |
| `VLLM_DISABLED_KERNELS=FlashInferCutedslMxfp8LinearKernel,FlashInferCutlassMxfp8LinearKernel,MarlinMxfp8LinearKernel` | Set by `start_fp8.sh`: makes vLLM pick FlashInfer's b12x for every MXFP8 linear (section 7). |
| `VLLM_ML5_ONLINE_MXFP8=1`, `VLLM_ML5_MXFP8_LM_HEAD=1` | Set by `start_fp8.sh` for A and B: our patch's opt-in switches (`patches/README.md`). Off by default. |

The KV cache stays small for a 1M context because only the 8 sparse-MQA layers (plus the MTP layer) and their indexers keep a per-token cache (one KV head, `fp8_ds_mla`); the 32 GDP layers keep a fixed-size state per request.

Backends the stock server reports: `HummingIndexedExperts [w=float4e2m1]` x28, `FlashInferCutlassMxfp8LinearKernel` x88 (the MXFP8 trunk), `MISTRAL_SPARSE_MQA [kv_cache=fp8_ds_mla]` x8, `DEEPSEEK_V32_INDEXER` x8, `GDN_ATTN` x32, vision `TORCH_SDPA` x30 (`results/stock/startup_lines.txt`). `start_fp8.sh` moves the MXFP8 linears to `B12xMxfp8LinearKernel`: 88 for S2, 208 for A, 209 for B (`results/drive.log` has each launch).

### Using it

OpenAI-compatible at `http://<host>:8000/v1`, model id `nemochonk-nano`. Mistral recommends `temperature 1.0`, `top_p 1.0`, `min_p 0.005`; pass them per request. Through the Mistral tokenizer path, `reasoning_effort` accepts `low`, `high` and `max` only, and `chat_template_kwargs` is rejected, so set the effort with `reasoning_effort`.

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "nemochonk-nano",
  "messages": [{"role": "user", "content": "How many primes are there below 100?"}],
  "reasoning_effort": "low", "temperature": 1.0, "top_p": 1.0, "min_p": 0.005}'
```

## 5. Test harness (`eval/`)

All scripts talk to `$NANO_URL` (default `http://localhost:8000`) and use the standard library only, except `checks.py` (Pillow, for the vision test image; `suite.sh` runs it inside the container, which has Pillow).

| Script | What it measures |
|---|---|
| `checks.py` | 17 functional checks: chat (math, code, plain), 9 tool-calling cases (auto, forced function, `required`, two parallel calls, no tool needed, `tool_choice: none`, tool-result follow-up, streaming), reasoning effort `none` (must return HTTP 400), `low`, `high`, `max`, and vision (a generated image with shapes and text). |
| `gsm8k.py` + `gsm8k50.json` | The first 50 GSM8K test items, temp 0, `reasoning_effort: low`, 8 at a time. |
| `bench_categories_mistral.py` | Real-prompt speed and auto-graded quality: 8 categories (coding with hidden tests, reasoning, JSON, HTML, prose, narrative, summary, format), streaming. `--per-cat N` keeps N prompts per category. Sends `reasoning_effort` instead of `chat_template_kwargs`. |
| `kl.py` + `kl_prompts50.json` | Logit agreement vs stock: `gen` (stock server, temp 0, 256 tokens per prompt), `score` (any server, `prompt_logprobs=20` over prompt + generation), `cmp` (top-1 agreement and KL over the top 20, renormalized). |
| `suite.sh <variant> <mtp\|nomtp>` | Everything for one running server: no MTP = KL score + C1/C4 bench; MTP = C1/C4/C1 temp 0.3 bench + GSM8K + checks. Writes `results/<variant>/`. |
| `drive.sh "<variant>:<mtp\|nomtp> ..."` | Restarts the server for each step and runs `suite.sh` (this is how `results/` was made). |
| `prefill.py` | Cold prefill: unique prompts of a given length, `max_tokens 1`, request wall time. |
| `wall.py` | End to end: one 1,000-token essay at temp 0, 0.3 and 1.0, tokens divided by wall time including TTFT. |
| `needle.py` | Long-context retrieval: a code hidden at a given depth in N tokens of filler. Not run yet. |
| `quick.py` | One request, prints reasoning and content. |

To reproduce the comparison: start stock with `MTP=0 ./scripts/start.sh`, run `python3 eval/kl.py gen eval/kl_prompts50.json $NEMO_HOME/kl/kl_ref_tokens.json` once, then `eval/drive.sh "stock:nomtp S2:nomtp A:nomtp B:nomtp stock:mtp S2:mtp A:mtp B:mtp"`.

What the bench numbers mean:

- **Decode tok/s** = (completion tokens - 1) / (last token time - first token time), per request; the tables show the median over the prompts. Reasoning tokens count (`low` effort used 37 to 51 reasoning tokens on the bat-and-ball check).
- **TTFT** = time to the first streamed token, reasoning or content.
- **4-user aggregate** = all completion tokens in a batch of 4 different prompts divided by that batch's wall time; median over the batches.
- **MTP acceptance length** = 1 + accepted / (drafted / 3), from vLLM's `SpecDecoding metrics` log lines during the run.
- **Auto score** checks each answer where it can be checked. It sits at 0.79 to 0.91 in the 600-token runs. Nearly every item below 1.00 is one of the longer prose and story prompts cut off at the 600-token cap while still reasoning; the one real miss is a summary that broke its two-sentence rule (variant A, temp 0.3). With a 2,000-token cap stock scores 1.000 (section 6).
- The summary prompts read five documents from a `bench-docs/` folder at the repo root (`NOTES.md`, `REPORT.md`, `x_article_paste.txt`, `README.md`, `tweet.md`, cut to 3,000 to 7,000 characters). We do not ship ours; without them the prompt says "(document missing)". Our runs had documents in place, so the summary prompts are a few thousand tokens long.

## 6. Results

24 prompts (3 per category), 600-token cap, `reasoning_effort: low`, temp 0 unless noted. Raw logs: `results/` (one folder per variant, plus `drive.log` with each server's backends and KV pool).

Variants: **stock** = the checkpoint as shipped; **S2** = stock weights, MXFP8 trunk moved from FlashInfer CUTLASS to b12x; **A** = S2 + GDP and latent projections to MXFP8 at load; **B** = A + the lm_head in MXFP8.

| Variant | MTP | Decode 1 user | 1 user, temp 0.3 | Per user, 4 users | Aggregate, 4 users | TTFT 1 / 4 users | MTP acceptance (C1 / C4 / C1 t0.3) | KV pool at 1M |
|---|---|---|---|---|---|---|---|---|
| stock | off | 17.5 | | 16.9 | 38.4 | 0.39 / 1.13 s | | 5,467,077 |
| stock | 3 | 29.3 | 27.6 | 25.4 | 51.2 | 0.45 / 1.19 s | 2.37 / 2.40 / 2.38 | 4,257,355 |
| S2 | off | 21.3 | | 20.2 | 44.8 | 0.39 / 1.08 s | | 5,720,518 |
| S2 | 3 | 32.7 | 32.8 | 27.9 | 54.2 | 0.44 / 1.21 s | 2.38 / 2.34 / 2.41 | 4,202,528 |
| A | off | 30.6 | | 24.5 | 56.3 | 0.35 / 1.05 s | | 5,752,546 |
| A | 3 | 38.5 | 36.5 | 30.6 | 61.5 | 0.42 / 1.18 s | 2.40 / 2.36 / 2.33 | 4,526,010 |
| B | off | 36.6 | | 26.6 | 61.4 | 0.34 / 1.02 s | | 5,270,730 |
| **B** | **3** | **52.0** | 50.2 | 36.0 | 74.9 | 0.38 / 1.11 s | 2.38 / 2.37 / 2.38 | 4,161,407 |

Quality (KL on the no-MTP server: 50 prompts, 9,872 scored positions, reference = stock temp-0 generations; GSM8K and checks on the MTP server):

| Variant | Top-1 agreement vs stock | Mean KL | p99 KL | Max KL | GSM8K-50 | Checks |
|---|---|---|---|---|---|---|
| stock vs stock (noise floor) | 0.9769 | 0.00466 | 0.061 | 0.233 | 49/50 | 17/17 |
| S2 (kernel switch only) | 0.9755 | 0.0047 | 0.060 | 0.269 | 49/50 | 17/17 |
| A (GDP + latent MXFP8) | 0.9676 | 0.0092 | 0.116 | 0.802 | 49/50 | 17/17 |
| B (A + lm_head MXFP8) | 0.9653 | 0.0101 | 0.118 | 0.823 | 48/50 | 17/17 |

- The noise floor is the stock server scoring the same tokens twice (`results/stock/kl_noise_floor.txt`); scoring is not bit-identical run to run. S2 sits on that floor, so the b12x kernel costs no accuracy. A and B roughly double the mean KL and lose about one point of top-1 agreement.
- GSM8K: every run misses item 12 (answers 12, expected 13), as the RTX 3090 runs do. B also misses item 16 (answers 170, expected 230). One extra miss in 50 is within run-to-run noise for a single pass, but it is the only regression we saw, so we count B as below the bar until a larger eval says otherwise. A meets it.
- Where the single-user speed comes from (no MTP): stock 17.5, b12x kernel 21.3 (+22%), 8-bit GDP + latent 30.6, 8-bit lm_head 36.6 tok/s (2.09x stock). With MTP 3: 29.3, 32.7, 38.5, 52.0 (1.77x stock).
- Longer run, stock with MTP 3, 40 prompts, 2,000-token cap (`results/full_bench_2000tok/`): 28.6 tok/s at 1 user (auto score 1.000), 24.2 per user and 56.8 aggregate at 4 users (auto score 0.995), TTFT 0.46 / 1.23 s.
- Cold prefill, stock: 8.2K tokens in 3.2 s (2,520 tok/s), 32.6K in 12.7 s (2,570 tok/s). The first request after start took 5.7 s for 8.2K (warmup).
- Weights in memory (vLLM's "Model loading took"): stock 58.1 GiB without MTP, 59.8 GiB with MTP; variant B 57.1 / 58.8 GiB (it keeps the BF16 lm_head next to the MXFP8 copy).

## 7. Known limits

- **The Spark is memory-bandwidth bound, and the checkpoint keeps its biggest per-token reads in BF16.** Stock reads about 8.2 GB of weights per decoded token (checkpoint-header count, `tools/bytes_est.py`). A decode profile (eager, no MTP, about 50 ms of GPU time per token) put about 23 ms in cuBLAS BF16 GEMVs for the 32 GDP layers' projections and the latent MoE projections, about 9 ms in the BF16 lm_head (262,144 x 3,072), about 16 ms in the MXFP8 trunk on FlashInfer CUTLASS, and about 7 ms in the Humming MoE. The 8-bit variants cut the bytes (A 6.19 GB, B 5.41 GB per token) at a measurable KL cost (section 6). They are opt-in; stock stays the default.
- **FlashInfer's CUTLASS MXFP8 linear is slow at decode on GB10.** It is what the fork picks for the MXFP8 trunk, and it reaches only 60 to 100 GB/s at batch 1. FlashInfer's SM12x-native b12x MXFP8 GEMM reaches about 200 to 217 GB/s on the large shapes (`tools/t_gemm_bw.py`, `tools/t_b12x.py`, idle GB10, microseconds per call):

  | Shape (N x K) | M | BF16 cuBLAS | MXFP8 CUTLASS | MXFP8 b12x |
  |---|---|---|---|---|
  | GDP wqkv_gate 18432 x 3072 | 1 | 676 | 634 | 291 |
  | GDP wqkv_gate | 4 | 491 | 615 | 290 |
  | shared expert w1 4096 x 3072 | 1 | 148 | 188 | 76 |
  | lm_head 262144 x 3072 | 1 | 9,386 | 8,263 | 3,825 |
  | lm_head | 4 | 6,931 | 8,067 | 4,022 |

  The fix is in `start_fp8.sh`: `VLLM_DISABLED_KERNELS` makes vLLM pick b12x (S2 is that switch alone). vLLM's `--linear-backend b12x` should do the same (not tested). At M up to 4, b12x runs the activations in BF16 (weight-only 8-bit); small shapes show a ~70 us Python-dispatch floor in eager mode.
- **Marlin MXFP8 is not an option with the precompiled wheel.** Its repack kernel has only CUDA 13.2 PTX and fails on driver 580 (`cudaErrorUnsupportedPtxVersion`).
- **Variant B's lm_head is TP=1 only**, computes logits in BF16 (stock accumulates in FP32), and keeps the BF16 lm_head loaded next to its MXFP8 copy (the copy is about 0.83 GB extra).
- **Reasoning cannot be switched off.** `reasoning_effort: "none"` returns HTTP 400: through the Mistral tokenizer path only `low`, `high` and `max` are accepted (the model's `tekken.json` settings), and `chat_template_kwargs` is rejected. `low` is the cheapest.
- **MTP with sparse MQA rebuilds draft metadata eagerly** (vLLM logs "cannot update draft decode metadata in place").
- **Not tested yet:** long-context retrieval (`eval/needle.py`) and prompts anywhere near 1M tokens, image-heavy prompts beyond the one vision check, more than 4 concurrent users, a larger accuracy eval for B, and an MXFP4 or NVFP4 version of the BF16 layers.

## 8. Files

```
patches/BASE_COMMIT                     fork commit the patches are made against
patches/all_patches.diff                the two below together (what install.sh applies)
patches/sm121_dispatch.diff             GB10 on the Hopper MoE route + sparse MQA on sm_12x
patches/online_mxfp8_and_lm_head.diff   opt-in 8-bit load of the BF16 layers + MXFP8 lm_head
patches/README.md                       a note per patch
scripts/common.sh                       settings (sourced by the others)
scripts/install.sh                      fork + patches + container + venv
scripts/start.sh, serve.sh              stock launch (serve.sh runs inside the container)
scripts/start_fp8.sh                    8-bit variants A / B / S2
scripts/stop.sh
scripts/constraints.txt                 pins the image's torch / FlashInfer / CUDA packages for pip
scripts/weights.sha256                  sha256 of the 4 weight shards and tekken.json (match Hugging Face)
eval/                                   test harness (section 5)
tools/                                  decode-shape GEMM microbenchmarks and the bytes-per-token estimate
results/                                stock/, S2/, A/, B/, full_bench_2000tok/, drive.log, stock_mtp.log, stock_nomtp.log
```

Paths and ports in the logs were made generic (`$NEMO_HOME`, `$PORT`). The per-prompt JSON outputs of the bench and the raw KL score files are not included.

## Credits

- [Mistral AI](https://mistral.ai) for Mistral 5 Nano and the [NemoChonk vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview) (Apache-2.0); NVIDIA, Mistral's pretraining partner on this model.
- The [vLLM](https://github.com/vllm-project/vllm) project (Apache-2.0) and the vllm-omni nightly image.
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer) (CUTLASS and b12x MXFP8 GEMMs), Humming kernels (MXFP4 MoE on SM12x), [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (GDP recurrence), [Triton](https://github.com/triton-lang/triton).
- [GSM8K](https://github.com/openai/grade-school-math) (Cobbe et al., 2021) for the first 50 test items in `eval/gsm8k50.json`.

## License

Our patches, scripts and harness are Apache-2.0 (`LICENSE`), the same license as vLLM and Mistral's fork, since the patches modify that fork. See `NOTICE`. This repo contains no model weights; the weights are under the Mistral 5 Ecosystem Open-Weight License, reproduced in `MODEL_LICENSE.md`. The 8-bit variants are built in GPU memory at load time from those weights and fall under the same license.
