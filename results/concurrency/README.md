# Mistral 5 NemoChonk Nano on one DGX Spark: concurrency 1 to 16 users, TTFT, prefill, max context, KV

Measured 2026-12-17 from a client machine on the same LAN against the Spark's OpenAI endpoint (model `nemochonk-nano`), this recipe's `VARIANT=E32` + MTP 3, `--max-model-len 1048576 --max-num-seqs 16`. The server was not changed for this run (read-only). Every number below is from this run unless it says it comes from the main README.

## Headline (30 real prompts, temp 0, reasoning effort `low`, max_tokens 600, MTP 3)

| Users at once | Aggregate throughput (tok/s) | Per-user throughput (tok/s, median) | TTFT median / p90 (s) | First answer token median (s) |
|---|---|---|---|---|
| 1 | 60 | **72** | 0.36 / 0.62 | 1.9 |
| 2 | 89 | 53 | 0.45 / 0.67 | 2.3 |
| 4 | **126** | 37 | 0.53 / 1.26 | 3.3 |
| 8 | 168 | 25 | 0.67 / 1.40 | 5.2 |
| 16 | **220** | 16 | 0.84 / 1.61 | 7.8 |

- **Concurrency:** aggregate goes 60 -> 220 tok/s from 1 to 16 users (3.7x); each user drops from 72 to 16 tok/s. MTP acceptance holds at 2.38 to 2.42 tokens per step at every level.
- **Thinking mode** (effort `high`, 1 user, 20 prompts, max_tokens 1500): 68.8 tok/s per stream, first answer token 4.0 s median, 20/20 graded correct.
- **temp 0.3** (1 user): 67.6 tok/s per stream (main README: 67.7).
- **Cold prefill:** 8K 2.6 s (3,102 tok/s), 32K 10.1 s (3,245 tok/s), 128K 45.6 s (2,878 tok/s), 512K 277.5 s (1,889 tok/s).
- **Max context:** needle at **1,048,085 prompt tokens** (+400 reserved for the answer = 1,048,485 of 1,048,576), depth 0.501: **PASS** (expected `4080-MAPLE`, got `4080-MAPLE`). Time to first token 810 s (13.5 min, ~1,294 tok/s average prefill), total 811 s. RAM available on the Spark stayed at or above 22.2 GiB; KV pool usage peaked at 20.8%.
- **KV pool:** 5,060,578 tokens on this server instance = 4.83x a 1,048,576-token request (4 full-context sessions at once), or about 316K tokens for each of the 16 slots.

![Throughput vs concurrency](charts/throughput_vs_concurrency.png)

![Per-user throughput by prompt type, 1 vs 16 users](charts/category_c1_vs_c16.png)

## Server config (as measured, nothing changed for this run)

- **Box:** 1x NVIDIA DGX Spark (GB10, sm_121, 128 GB unified memory, 121.6 GiB visible), driver 580.178.04 (CUDA 13.0), kernel 7.0.0-1025-nvidia.
- **Engine:** Mistral's vLLM fork `v0.1.dev1+g16916ca8d` with this repo's sm_121 patches (`patches/all_patches.diff`), in the vllm-omni nightly container (torch 2.14.0+cu132, FlashInfer 0.7.6.post1). Launched by `scripts/start_fp8.sh` (VARIANT=E32).
- **Variant E32:** online INT4 W4A16 (group 32, asymmetric, MSE clip) for the GDP/DeltaNet projections, shared experts, dense FFNs, MTP linears and the lm_head (HummingLinearKernel); SparseMQA attention, routed latent projections and indexer `wq_b` kept in MXFP8 (HummingMxfp8LinearKernel); routed experts MXFP4 (Humming); fused SparseMQA MTP CUDA graph.
- **Flags:** `--max-model-len 1048576 --max-num-seqs 16 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.75 --speculative-config '{"method":"mtp","num_speculative_tokens":3}' --tokenizer-mode mistral --config-format mistral --load-format mistral --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice --mm-encoder-attn-backend TORCH_SDPA`. KV dtype `fp8_ds_mla`, block size 1408, prefix caching on, chunked prefill on, CUDA graphs FULL_AND_PIECEWISE.
- **Server instance:** started 2026-12-17, weights + non-torch 58.2 GiB at load (55.63 GiB model).
- **Client:** a client machine on the same LAN (ping 1.5 ms), Python standard-library streaming client. TTFT includes that network hop. Nothing heavy ran on the Spark; the Spark was only read (`free`, `nvidia-smi`, the server log, `/metrics`).

## Method

- **Prompts:** the recipe's own 24-prompt suite (`eval/bench_categories_mistral.py --per-cat 3`: coding, reasoning, JSON, HTML, prose, narrative, summary, format) plus 3 SQL prompts (schema + query: join/GROUP BY/HAVING, window-function top-2 per group with a tie, LAG month-over-month with a year filter; executed in sqlite3 and compared to a reference result) and 3 math word problems (money, work-rate, average speed; numeric `ANSWER:` check). 30 real prompts. No counting or filler prompt anywhere.
- **Summary documents (not included):** the summary prompts read documents from a `bench-docs/` folder (five file names: `NOTES.md`, `REPORT.md`, `x_article_paste.txt`, `README.md`, `tweet.md`). With 3 prompts per category this run used the first three, each cut to its first 5,500 to 7,000 characters, so the three summary prompts were 1,770, 2,172 and 2,229 tokens long. Ours are internal technical notes, so they are not in this repo. To rerun, supply your own technical documents of similar size under those names (`--docs DIR`). Without them the summary prompts say "(document missing)" and become short prompts, which lowers their TTFT.
- **Sampling:** temp 0, top_p 1, max_tokens 600, `reasoning_effort: "low"`, MTP 3 on (same as the main README's E32 runs).
- **Reasoning cannot be switched off on this model.** The server only accepts `low`, `high`, `max` (`"none"` returns HTTP 400), and leaving the field out still produces a short reasoning block (17*23 probe: 41 reasoning tokens omitted vs 40 with `low`). The recipe's own suite also sends `low` for its "reasoning off" runs. So the headline here is effort `low` (the minimum), and the "thinking mode" row uses effort `high`. The 600-token cap counts reasoning tokens, which is why some narrative/SQL answers come back empty or cut (see auto scores).
- **Concurrency level C:** C closed-loop workers; worker i walks the whole 30-prompt list (interleaved by category) starting at offset i*30/C, so C copies of the list are in flight and every moment mixes prompt types. Levels run back to back on an idle server (each level waits for `num_requests_running` = 0 first; it was 0 before every level).
- **Cold everything:** every request carries a unique `cache_salt`, so no prompt is served from the prefix cache (`prefix_cache_hits` delta = 0 on every level).
- **Metrics:** TTFT = first streamed token (reasoning or answer). "First answer token" = first `delta.content`. Per-stream throughput = (completion_tokens - 1) / (t_end - t_first) per request (the same definition as the main README's decode tok/s; completion tokens include reasoning tokens). Aggregate (all C busy) = tokens generated between the start and the moment the first worker finished its list (tokens spread evenly over each request's generation time), divided by that window; aggregate (whole level) = all tokens / level wall time. MTP acceptance = deltas of the `vllm:spec_decode_*` counters around each level. `/metrics` sampled every 1 s during each level.

## Full tables

### Aggregate vs concurrency (30 real prompts, temp 0, reasoning_effort low, max_tokens 600, C copies of the list in flight)

| Concurrency | Requests | Aggregate tok/s (all C busy) | Aggregate tok/s (whole level) | Per-stream tok/s (median) | Per-stream p10 | TTFT median s | TTFT p90 s | First answer token median s | MTP accept len | Auto score | Running during window (mean/min/max) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 | 30 | **59.7** | 59.7 | **71.9** | 59.2 | 0.36 | 0.62 | 1.90 | 2.42 | 0.927 | 0.94/0/1 |
| C2 | 60 | **89.1** | 89.0 | **52.7** | 42.6 | 0.45 | 0.67 | 2.31 | 2.38 | 0.917 | 1.88/1/2 |
| C4 | 120 | **126.0** | 124.3 | **36.8** | 30.0 | 0.53 | 1.26 | 3.26 | 2.38 | 0.940 | 3.82/2/4 |
| C8 | 240 | **168.2** | 167.1 | **24.6** | 19.2 | 0.67 | 1.40 | 5.24 | 2.38 | 0.916 | 7.71/5/8 |
| C16 | 480 | **220.5** | 218.5 | **15.8** | 12.5 | 0.84 | 1.61 | 7.80 | 2.38 | 0.911 | 15.47/1/16 |

### Per-stream throughput by category (median decode tok/s per request) x concurrency

| Category | C1 | C2 | C4 | C8 | C16 | C16 vs C1 |
|---|---|---|---|---|---|---|
| coding | 76.1 | 52.9 | 37.6 | 25.4 | 16.4 | 0.22x |
| reasoning | 75.9 | 53.3 | 40.5 | 26.4 | 16.2 | 0.21x |
| json | 75.6 | 57.1 | 41.3 | 28.0 | 17.7 | 0.23x |
| html | 73.7 | 56.3 | 40.5 | 26.4 | 16.7 | 0.23x |
| prose | 62.9 | 50.8 | 33.3 | 22.5 | 15.0 | 0.24x |
| narrative | 53.0 | 42.6 | 27.8 | 18.7 | 12.1 | 0.23x |
| summary | 69.2 | 53.2 | 36.9 | 24.7 | 15.9 | 0.23x |
| format | 74.6 | 59.6 | 38.1 | 25.6 | 16.6 | 0.22x |
| sql | 65.5 | 47.6 | 34.6 | 21.0 | 13.8 | 0.21x |
| math | 73.6 | 58.3 | 38.2 | 25.5 | 16.6 | 0.23x |

### TTFT median by category (s) x concurrency

| Category | prompt tokens (median) | C1 | C2 | C4 | C8 | C16 |
|---|---|---|---|---|---|---|
| coding | 52 | 0.36 | 0.44 | 0.53 | 0.68 | 0.80 |
| reasoning | 59 | 0.35 | 0.44 | 0.52 | 0.67 | 0.87 |
| json | 65 | 0.37 | 0.44 | 0.57 | 0.65 | 0.83 |
| html | 73 | 0.37 | 0.44 | 0.50 | 0.68 | 0.86 |
| prose | 38 | 0.34 | 0.43 | 0.51 | 0.63 | 0.80 |
| narrative | 52 | 0.35 | 0.44 | 0.51 | 0.64 | 0.82 |
| summary | 2,172 | 1.22 | 1.28 | 1.33 | 1.47 | 1.62 |
| format | 48 | 0.34 | 0.45 | 0.50 | 0.67 | 0.83 |
| sql | 204 | 0.51 | 0.53 | 0.59 | 0.70 | 0.85 |
| math | 78 | 0.36 | 0.46 | 0.52 | 0.64 | 0.81 |

### Auto score by category x concurrency (graded output; 600-token cap includes reasoning)

| Category | C1 | C2 | C4 | C8 | C16 | length-capped at C1 |
|---|---|---|---|---|---|---|
| coding | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 of 3 |
| reasoning | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 of 3 |
| json | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 of 3 |
| html | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 of 3 |
| prose | 1.00 | 0.83 | 1.00 | 0.79 | 0.85 | 0 of 3 |
| narrative | 0.60 | 0.50 | 0.40 | 0.41 | 0.43 | 2 of 3 |
| summary | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0 of 3 |
| format | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 of 3 |
| sql | 0.67 | 0.83 | 1.00 | 0.96 | 0.83 | 1 of 3 |
| math | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 of 3 |

### MTP (3 draft tokens) acceptance from /metrics counter deltas

| Run | Drafts | Draft tokens | Accepted | Draft acceptance | Mean acceptance length | Per position (1st/2nd/3rd) |
|---|---|---|---|---|---|---|
| C1 t0 | 3,402 | 10,206 | 4,826 | 0.473 | 2.419 | 0.7 / 0.461 / 0.257 |
| C2 t0 | 6,818 | 20,454 | 9,427 | 0.461 | 2.383 | 0.693 / 0.441 / 0.248 |
| C4 t0 | 13,545 | 40,635 | 18,744 | 0.461 | 2.384 | 0.696 / 0.442 / 0.246 |
| C8 t0 | 27,717 | 83,151 | 38,218 | 0.46 | 2.379 | 0.694 / 0.438 / 0.247 |
| C16 t0 | 55,561 | 166,683 | 76,549 | 0.459 | 2.378 | 0.691 / 0.439 / 0.248 |
| C1 t03 | 3,525 | 10,575 | 4,632 | 0.438 | 2.314 | 0.67 / 0.409 / 0.235 |
| C1 high | 3,695 | 11,085 | 5,433 | 0.49 | 2.47 | 0.721 / 0.474 / 0.275 |

### C1 variants

| Run | Prompts | max_tokens | Per-stream tok/s (median) | Aggregate tok/s | TTFT median s | First answer token median s | Completion tokens median | Reasoning tokens median | Auto score |
|---|---|---|---|---|---|---|---|---|---|
| temp 0, effort low (headline) | 30 | 600 | 71.9 | 59.7 | 0.36 | 1.90 | 220 | 128 | 0.927 |
| temp 0.3, effort low | 30 | 600 | 67.6 | 57.3 | 0.37 | 2.16 | 210 | 109 | 0.900 |
| temp 0, effort high (thinking) | 20 | 1500 | 68.8 | 63.1 | 0.36 | 4.02 | 364 | 253 | 1.000 |

### Cold prefill (unique prompt + unique cache_salt, max_tokens 1)

| Prompt tokens | Time s | Prefill tok/s | RAM available min (GiB) | Note |
|---|---|---|---|---|
| 8,226 | 3.95 | 2,082 | 22.9 |  |
| 8,189 | 2.64 | 3,102 | 23.1 |  |
| 32,899 | 11.77 | 2,795 | 22.4 |  |
| 32,680 | 10.07 | 3,245 | 22.4 |  |
| 131,235 | 45.60 | 2,878 | 22.3 |  |
| 524,189 | 277.52 | 1,889 | 22.3 |  |

### Needle: 1,048,085 prompt tokens + max_tokens 400 = 1,048,485 of 1,048,576

- depth 0.501, expected `4080-MAPLE`, got `4080-MAPLE` -> **PASS**; time to first token 809.69 s, total 811.44 s (~1,294 tok/s average prefill), RAM available min 22.2 GiB, KV pool usage peak 20.8%

## KV cache and max concurrent sessions

| Source | Value |
|---|---|
| The server log, this instance (2026-12-17 22:28 UTC) | `GPU KV cache size: 5,060,578 tokens, Maximum concurrency for 1,048,576 tokens per request: 4.83x`; `Extended KV cache to 3692 blocks (28.76 GiB)` |
| `/metrics` `vllm:cache_config_info` | `kv_cache_size_tokens=5060578`, `num_gpu_blocks=3692`, `block_size=1408`, `cache_dtype=fp8_ds_mla`, `kv_cache_max_concurrency=4.826` |
| The main README (same E32 config, an earlier start at 22:03 UTC) | 5,418,328 tokens (5.17x). The pool is sized from free memory after warmup, so it moves by a few percent from one start to the next. This run's number is 5,060,578. |

What that means on this box:
- **4 full-context sessions at once.** 5,060,578 / 1,048,576 = 4.83, so four 1M-token conversations fit in KV at the same time (a fifth does not).
- **All 16 slots can carry long context together.** `max-num-seqs` is 16, and 5,060,578 / 16 = about 316K tokens each.
- **For chat-sized prompts the 16-sequence cap binds, not KV.** At 16 users with short prompts the pool peaked at 7.6% (about 0.47%, or ~17 of the 1408-token blocks, per active request, which includes the fixed per-request GDP recurrent state). The 524K prefill peaked at 10.7% and the 1M needle at 20.8% of the pool.

## Things to know

- **"Reasoning off" does not exist on this model.** See Method. The main README's and this run's headline numbers are effort `low` (median 128 reasoning tokens per answer at 1 user). The time to first answer token (after that short reasoning block) is 1.9 s at 1 user and 7.8 s at 16 users, while the first streamed token arrives in 0.36 s / 0.84 s. If a UI hides reasoning, the answer-start time is the one users feel.
- **1 user matches the main README.** Per-stream median 71.9 tok/s vs 71.5 there (coding 76 vs 71.5, JSON 76 vs 81, prose 63 vs 62, narrative 53 vs 51), temp 0.3 67.6 vs 67.7. MTP acceptance length 2.42 vs 2.32.
- **4 users differs from the main README's 4-user numbers by method, not by server.** That bench runs batches of 4 and waits for the slowest request before the next batch (so part of each batch runs with fewer than 4 streams): aggregate 90.8, per-stream 43.2. This run keeps 4 requests in flight all the time (mean 3.82 running): aggregate 126, per-stream 36.8.
- **Aggregate at 1 user (60) is below the per-stream rate (72)** because the aggregate counts all wall time, including each request's prefill and reasoning start and the turnaround between requests.
- **Overlap was real.** In the steady window the server reported the full C running most of the time (C16: 16 or 15 running in 499 of 545 one-second samples, mean 15.47); the dips are the moments between one request finishing and the worker's next one arriving. The lone "1" in the C16 min column is a single sample.
- **Endpoint was otherwise idle.** `num_requests_running` was 0 before every level, nothing was waiting at any point (`num_requests_waiting` max 0, one 1-request blip at C4), and the server's `generation_tokens_total` delta equals the client's token sum exactly on every level, so no other client's traffic is in these numbers.
- **Auto scores dip from length caps, not wrong answers.** All 88 graded misses across the 930 sweep requests stopped at the 600-token cap (which includes reasoning); not one request that finished on its own was graded wrong. Narrative prompts (150 to 300 words plus reasoning) hit the cap most, then prose1 and sql3, more often at higher C because temp-0 outputs shift with batch composition. Coding, JSON, HTML, math, reasoning and format score 1.00 at every level. With effort `high` and a 1,500 cap, 20/20 passed.
- **The first cold prefill of each size was slower** (8K: 3.95 s then 2.64 s; 32K: 11.77 s then 10.07 s); 128K and 512K got one run each, so they may carry a little of that first-run cost. The main README's prefill run shows the same pattern (8K 2.88 s then 2.55 s, `results/E32/prefill.txt`).
- **Prefill slows with length** (about 3,100 to 3,250 tok/s at 8K to 32K, 2,878 at 128K, 1,889 at 512K): the sparse-MQA indexer still scores every earlier token.
- **RAM on the Spark** stayed at 22 to 23 GiB available through every long run (floor for aborting was 10 GiB; never reached).
- **Not shown on purpose:** no counting / max-draft-acceptance prompt anywhere, so there is no "peak ceiling" row.

## Reproduce

Start the server with `./scripts/start.sh` (E32, MTP 3, port 8000), put your own documents for the summary prompts in `results/concurrency/scripts/bench-docs/` (or pass `--docs DIR`), then:

```bash
cd results/concurrency
python3 scripts/bench_sweep.py --base http://localhost:8000 --levels 1,2,4,8,16 --tag t0       # the sweep
python3 scripts/longctx.py prefill --base http://localhost:8000                               # cold prefill 8K to 512K
python3 scripts/longctx.py needle --base http://localhost:8000 --tokens 1048100 --depth 0.5   # 1M needle (~14 min)
python3 scripts/make_report.py                                                                # tables.md + charts/
```

`scripts/run_all.sh` runs the whole set in the order we ran it (`BASE=http://<host>:8000 scripts/run_all.sh`). All scripts use the Python standard library only, except `make_report.py` (matplotlib, numpy).

`longctx.py` can abort a long request if the Spark runs low on RAM: it reads `free -m` every 2 s and closes the request if "available" drops under 10 GiB (`--min-avail-mib`). It reads `free` locally when `--base` is localhost, or on the server with `--ssh user@host`; otherwise the watch is off.

## Files

- `scripts/bench_sweep.py`: the concurrency sweep (prompts + graders, `/metrics` sampling, MTP acceptance). Writes `raw/sweep_<tag>_c<C>.json`.
- `scripts/longctx.py`: cold prefill and the needle test, with the optional RAM watch. Writes `raw/prefill_cold.json` and `raw/needle_<tokens>.json`.
- `scripts/make_report.py`: `tables.md` and the two charts from `raw/`.
- `scripts/run_all.sh`: the full run in order.
- `tables.md`: the full tables above, as `make_report.py` writes them.
- `charts/throughput_vs_concurrency.png`, `charts/category_c1_vs_c16.png`.

The per-request JSON (full model outputs) is not included.
