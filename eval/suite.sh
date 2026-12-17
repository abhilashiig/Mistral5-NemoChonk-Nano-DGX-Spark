#!/bin/bash
# suite.sh <variant> <mtp|nomtp>  -  the stock vs 8-bit comparison suite, against the server on :$PORT
#   mtp  : speed C1 t0, C4 t0, C1 t0.3 (24 prompts, 3 per category, max 600 tokens, effort low)
#          + MTP acceptance from the server log + GSM8K-50 + the 17 functional checks
#   nomtp: KL / top-1 vs the stock reference (needs $KL_REF and the stock scores, see README) + speed C1 t0, C4 t0
# Outputs go to results/<variant>/ (override with OUT=...).
V=$1; M=$2
# shellcheck source=../scripts/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/common.sh"
cd "$RECIPE_DIR"
NANO_URL=http://localhost:$PORT; export NANO_URL
OUT=${OUT:-results/$V}; mkdir -p "$OUT" results
KL_DIR=${KL_DIR:-$NEMO_HOME/kl}; KL_REF=${KL_REF:-$KL_DIR/kl_ref_tokens.json}; mkdir -p "$KL_DIR"
LOG=$NEMO_HOME/logs/serve_latest.log
B="python3 eval/bench_categories_mistral.py $NANO_URL nemochonk-nano"
acc() {  # MTP acceptance from the SpecDecoding log lines after line $1
  tail -n +"$1" "$LOG" | grep "SpecDecoding metrics" | sed -E 's/.*Accepted: ([0-9]+) tokens, Drafted: ([0-9]+) tokens.*/\1 \2/' |
    awk '{a+=$1; d+=$2} END {if (d>0) printf "MTP accepted %d / drafted %d = %.3f, mean acceptance length %.2f\n", a, d, a/d, 1+a/(d/3); else print "no MTP metrics"}'
}
run() {  # run <tag> <args...>
  local tag=$1; shift
  local l0; l0=$(wc -l < "$LOG")
  $B "$V-$M" "$@" --per-cat 3 --max-tokens 600 --tag "$tag" > "$OUT/bench_${M}_$tag.txt" 2>&1
  grep "done:" "$OUT/bench_${M}_$tag.txt"
  [ "$M" = mtp ] && acc $((l0+1)) | tee -a "$OUT/bench_${M}_$tag.txt"
}
echo "== $V $M $(date +%H:%M)"
if [ "$M" = mtp ]; then
  run c1t0 --concurrency 1 --temp 0
  run c4t0 --concurrency 4 --temp 0
  run c1t03 --concurrency 1 --temp 0.3
  python3 eval/gsm8k.py eval/gsm8k50.json "$OUT/gsm8k.json" low | tee "$OUT/gsm8k.txt"
  # checks.py draws a test image with Pillow; the container's python has it
  docker exec "$CONTAINER" python3 /recipe/eval/checks.py "$NANO_URL/v1" > "$OUT/checks.txt" 2>&1; tail -1 "$OUT/checks.txt"; grep FAIL "$OUT/checks.txt"
else
  python3 eval/kl.py score "$KL_REF" "$KL_DIR/${V}_kl_scores.json" | tee "$OUT/kl.txt"
  [ -f "$KL_DIR/stock_kl_scores.json" ] && python3 eval/kl.py cmp "$KL_DIR/stock_kl_scores.json" "$KL_DIR/${V}_kl_scores.json" | tee -a "$OUT/kl.txt"
  run c1t0 --concurrency 1 --temp 0
  run c4t0 --concurrency 4 --temp 0
fi
echo "== done $(date +%H:%M)"
