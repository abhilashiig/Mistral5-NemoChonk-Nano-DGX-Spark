#!/usr/bin/env bash
# The full run behind results/concurrency/README.md, in the order it ran.
# BASE = the server's OpenAI endpoint (default http://localhost:8000). Writes raw/*.json and logs/*.log next to scripts/.
# The summary prompts need documents in scripts/bench-docs/ (or pass --docs DIR to bench_sweep.py); see the README.
# For the RAM watch on a remote server, add --ssh user@host to the longctx.py lines.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE="${BASE:-http://localhost:8000}"
mkdir -p raw logs
python3 scripts/bench_sweep.py --base "$BASE" --levels 1,2,4,8,16 --tag t0 > logs/sweep_t0.log 2>&1
python3 scripts/bench_sweep.py --base "$BASE" --levels 1 --temp 0.3 --tag t03 > logs/sweep_t03_c1.log 2>&1
python3 scripts/bench_sweep.py --base "$BASE" --levels 1 --effort high --max-tokens 1500 --per-cat 2 --tag high > logs/sweep_high_c1.log 2>&1
python3 scripts/longctx.py prefill --base "$BASE" --sizes 8192,32768,131072,524288 --reps 2,2,1,1 > logs/prefill.log 2>&1
python3 scripts/longctx.py needle --base "$BASE" --tokens 1048100 --depth 0.5 --max-tokens 400 > logs/needle_1m.log 2>&1
python3 scripts/make_report.py > logs/make_report.log 2>&1
echo "done $(date +%H:%M:%S)"
