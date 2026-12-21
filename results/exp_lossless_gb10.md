# Lossless GB10 Optimization Experiments (`exp/lossless-gb10-opts`)

Measured 2026-12-21 on one NVIDIA DGX Spark (GB10, `sm_121`, 128 GB unified memory) using the **official stock MXFP4 checkpoint** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`), 1,048,576-token context, zero repacked weights, zero lossy MoE/routing changes (L6 3-bit MoE and L8 adaptive top-k excluded; Q2 `lm_head` screen rejected after failing `tool_forced_function` 16/17).

## 1. `spark-omlx-bench.py` (Single 32K–200K + Concurrent 1x/2x/4x `pp1k`)

| Metric | Dec 18 Ref | Baseline `E32` (`MTP=3`) | Bit-Exact Core + 40K Shortlist (`MTP=3`, `SPARSE_W2=0`) | Bit-Exact Core + 40K Shortlist (`MTP=2`, `SPARSE_W2=0`) | Bit-Exact Core + 40K Shortlist (`MTP=1`, `SPARSE_W2=0`) | **+ `SPARSE_W2=1` (`MTP=2`, default)** | **+ `SPARSE_W2=1` (`MTP=3`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **32K Prefill (t/s)** | 3,124 | 3,094 | 3,647 | **3,653** | 3,632 | 3,631 | 3,643 |
| **64K Prefill (t/s)** | 3,006 | 3,009 | 3,491 | **3,505** | 3,491 | 3,482 | 3,476 |
| **128K Prefill (t/s)** | 2,735 | 2,763 | 3,156 | **3,172** | 3,158 | 3,146 | 3,143 |
| **200K Prefill (t/s)** | 2,548 | 2,548 | 2,873 | **2,894** | 2,871 | 2,871 | 2,862 |
| **32K Decode (t/s)** | 65.6 | 69.7 | 76.8 | 83.2 | 85.7 | **99.7** | **103.6** |
| **64K Decode (t/s)** | 60.6 | 60.0 | 80.1 | 84.5 | 81.6 | **91.2** | **93.1** |
| **128K Decode (t/s)** | 57.9 | 56.6 | 70.4 | 74.6 | 70.4 | **82.1** | 74.6 |
| **200K Decode (t/s)** | 56.6 | 54.7 | 65.6 | 66.7 | 64.3 | **78.2** | 73.6 |
| **1x `pp1k` Decode (t/s)** | 78.6 | 80.3 | 96.4 | 95.5 | 84.5 | 110.9 | **114.7** |
| **2x `pp1k` Decode (t/s)** | 115.0 | 112.1 | 144.2 | 144.3 | 133.9 | 157.8 | **176.9** |
| **4x `pp1k` Decode (t/s)** | 156.0 | 196.9 | 213.5 | 207.9 | 195.6 | 244.3 | **255.2** |
| **Peak Host Memory** | 99.8 GB | 98.34 GB | **96.87 GB** | 97.21 GB | 97.05 GB | 100.51 GB | 100.37 GB |
| **GPU KV Pool (1M ctx)** | — | 5.37M (5.13x) | 5.06M (4.82x) | 5.20M (4.96x) | 5.26M (5.02x) | 1.70M (1.62x) | 1.65M (1.57x) |
| **Functional checks** | — | 17/17 | 17/17 | — | — | **17/17** | **17/17** |

## 2. Real-Prompt Benchmark (`eval/bench_categories_mistral.py`, 24 prompts, 600-tok cap, temp 0)

| Config | C1 Decode med | C1 TTFT med | C4 Per-User / Agg | C4 TTFT med | Checks | Notes |
|---|---:|---:|---:|---:|---|---|
| Baseline `E32` (`MTP=3`, README) | 71.5 tok/s | 0.36 s | 43.2 / 90.8 tok/s | 1.09 s | 17/17 | Reference |
| **Lossless + `SPARSE_W2=1` (`MTP=2`, default)** | **104.2 tok/s (+45.7%)** | **0.14 s** | **65.9 / 133.9 tok/s (+47.5%)** | **0.29 s** | **17/17** | Best overall |
| Lossless + `SPARSE_W2=1` (`MTP=3`) | 103.2 tok/s (+44.3%) | 0.14 s | 64.6 / 125.5 tok/s | 0.32 s | 17/17 | Highest `pp1k` 4x |
| + `Q2_HEAD` (`single`, margin 10) | 107.2 tok/s | 0.14 s | 66.0 / 141.6 tok/s | 0.33 s | **16/17 (FAIL)** | **Rejected**: broke `tool_forced_function` & 8.95s first-req stall |

## 3. Strict Logit Parity / KL Check (`eval/kl.py`, 9,975 positions, `MTP=0`, `MAXBATCHED=16`)

`MAXBATCHED=16` forces every scored chunk to `<= 16` tokens so `SPARSE_W2=1` executes on **100% of all 9,975 positions**:

| Comparison | Top-1 Agreement | Mean KL | p99 KL | Max KL | Notes |
|---|---:|---:|---:|---:|---|
| *Stock vs Stock noise floor (README)* | *0.9769* | *0.00466* | *0.0610* | *0.233* | *FP nondeterminism floor* |
| **Bit-Exact Core vs Baseline `E32`** | **0.9846** | **0.00461** | **0.0616** | **0.294** | At noise floor (zero loss) |
| **Core + `SPARSE_W2=1` vs Baseline `E32`** | **0.9790** | **0.00558** | **0.0687** | **0.533** | +0.00097 KL over noise floor |
| **Core + `SPARSE_W2=1` vs Bit-Exact Core** | **0.9811** | **0.00541** | **0.0660** | **0.654** | Effectively indistinguishable |

## 4. End-to-End Default Launch Verification (`./scripts/start.sh`)

- Boot (`VARIANT=E32`, `SPARSE_W2=1`, `MTP_TOKENS=2`, `GMU=0.78`, `1,048,576` context): `78.73 GiB` loaded in `63.2 s`, `1,691,336` GPU KV tokens (`1.61x` 1M context).
- Functional suite (`eval/checks.py`): **17/17 PASS**.
- Long-context needle (`eval/needle.py 131072 0.5`): `130,754` prompt tokens, depth `0.5`, **`42.0 s`** (vs `46.6 s` baseline), expected `1810-TUNDRA`, got `'1810-TUNDRA'` -> **PASS**.
