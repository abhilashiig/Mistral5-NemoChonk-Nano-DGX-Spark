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
