#!/bin/bash
# drive.sh "stock:nomtp S2:nomtp A:nomtp B:nomtp S2:mtp A:mtp B:mtp"
# Restarts the server for each <variant>:<mtp|nomtp> step and runs eval/suite.sh against it.
# shellcheck source=../scripts/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/common.sh"
S=$RECIPE_DIR/scripts
for step in $1; do
  V=${step%%:*}; M=${step##*:}
  echo "### $V $M $(date +%H:%M:%S)"
  "$S/stop.sh"
  MTPV=1; [ "$M" = nomtp ] && MTPV=0
  if [ "$V" = stock ]; then MTP=$MTPV "$S/start.sh"; else VARIANT=$V MTP=$MTPV "$S/start_fp8.sh"; fi ||
    { echo "START FAILED $V $M"; grep -E "Error|error" "$NEMO_HOME/logs/serve_latest.log" | tail -5; continue; }
  grep -E "Backends selected|linear  |moe  |online|MXFP8_LM_HEAD|VLLM_ML5|KV cache size|Model loading took" "$NEMO_HOME/logs/serve_latest.log" | cut -c1-260
  "$RECIPE_DIR/eval/suite.sh" "$V" "$M"
done
echo "### ALL DONE $(date +%H:%M:%S)"
