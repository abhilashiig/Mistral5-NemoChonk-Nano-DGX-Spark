#!/bin/bash
# Start NemoChonk Nano on one DGX Spark: OpenAI API on :$PORT (model id nemochonk-nano), stock weights.
# Env overrides: PORT=8000 MAXLEN=1048576 MAXSEQS=16 MAXBATCHED=8192 GMU=0.75 MTP=1 MTP_TOKENS=3 WAIT=1
#   8-bit variants: use start_fp8.sh (it passes VLLM_ML5_ONLINE_MXFP8 / VLLM_ML5_MXFP8_LM_HEAD /
#   VLLM_DISABLED_KERNELS through to the server).
# Extra args go to `vllm serve`. Logs: $NEMO_HOME/logs/serve_latest.log
set -euo pipefail
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ensure_container
if docker exec "$CONTAINER" pgrep -f "vllm serve" >/dev/null; then
  echo "already running (stop first: scripts/stop.sh)"; exit 1
fi
LOG=serve_$(date +%Y%m%d_%H%M%S).log
ENVS=()
for v in PORT MAXLEN MAXSEQS MAXBATCHED GMU MTP MTP_TOKENS VLLM_ML5_ONLINE_MXFP8 VLLM_ML5_MXFP8_LM_HEAD VLLM_DISABLED_KERNELS; do
  [ -n "${!v:-}" ] && ENVS+=(-e "$v=${!v}")
done
docker exec -d "${ENVS[@]}" "$CONTAINER" bash -c "/recipe/scripts/serve.sh $* > /work/logs/$LOG 2>&1"
ln -sfn "$LOG" "$NEMO_HOME/logs/serve_latest.log"
echo "starting, log: $NEMO_HOME/logs/$LOG"
if [ "${WAIT:-1}" = "1" ]; then
  for _ in $(seq 1 120); do
    if curl -sf -m 2 "http://localhost:$PORT/v1/models" >/dev/null; then echo "ready on :$PORT"; exit 0; fi
    if grep -qE "EngineCore failed|Traceback" "$NEMO_HOME/logs/$LOG" 2>/dev/null; then echo "FAILED, see log"; exit 1; fi
    sleep 5
  done
  echo "not ready after 10 min, see log"; exit 1
fi
