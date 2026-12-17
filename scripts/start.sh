#!/bin/bash
# Start NemoChonk Nano on one DGX Spark: OpenAI API on :$PORT (model id nemochonk-nano).
# Default: VARIANT=E32 (INT4-g32 + MSE clip on GDP/FFN/shared/MTP/lm_head; SparseMQA/latent kept in MXFP8 on Humming),
#          MTP=1, MTP_TOKENS=3, 1,048,576 context.
# Variants:
#   VARIANT=E32 (default) : INT4-g32 + selective MXFP8 retention (fastest; 71.5 tok/s C1, 294/300 GSM8K-300)
#   VARIANT=E             : INT4-g16 + selective MXFP8 retention (higher fidelity; KL 0.0197, 68.1 tok/s C1)
#   VARIANT=B             : 8-bit MXFP8 GDP + latent + lm_head on b12x
#   VARIANT=A             : 8-bit MXFP8 GDP + latent on b12x, lm_head BF16
#   VARIANT=S2            : stock weights, MXFP8 trunk moved to b12x
#   VARIANT=stock         : stock weights & stock kernels (rollback)
#   VARIANT=C|C_MX8HEAD|D|D16 : optional NVFP4 / full INT4 ablation variants
# Env overrides: PORT=8000 MAXLEN=1048576 MAXSEQS=16 MAXBATCHED=8192 GMU=0.75 MTP=1 MTP_TOKENS=3 WAIT=1
# Extra args go to `vllm serve`. Logs: $NEMO_HOME/logs/serve_latest.log
set -euo pipefail
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

VARIANT=${VARIANT:-E32}
BASE_DISABLED="FlashInferCutedslMxfp8LinearKernel,FlashInferCutlassMxfp8LinearKernel,MarlinMxfp8LinearKernel,B12xNvFp4W4A16LinearKernel,FlashInferCuteDslNvFp4W4A16LinearKernel,MarlinNvFp4LinearKernel,MarlinLinearKernel,ConchLinearKernel,CutlassW4A8LinearKernel,MacheteLinearKernel"

case "$VARIANT" in
  E32)
    export VLLM_ML5_ONLINE_INT4=1 VLLM_ML5_INT4_LM_HEAD=1 VLLM_ML5_INT4_GROUP_SIZE=32
    export VLLM_ML5_KEEP_ATTN=1 VLLM_ML5_KEEP_LATENT=1
    export VLLM_DISABLED_KERNELS="$BASE_DISABLED,B12xMxfp8LinearKernel,EmulationMxfp8LinearKernel"
    ;;
  E)
    export VLLM_ML5_ONLINE_INT4=1 VLLM_ML5_INT4_LM_HEAD=1 VLLM_ML5_INT4_GROUP_SIZE=16
    export VLLM_ML5_KEEP_ATTN=1 VLLM_ML5_KEEP_LATENT=1
    export VLLM_DISABLED_KERNELS="$BASE_DISABLED,B12xMxfp8LinearKernel,EmulationMxfp8LinearKernel"
    ;;
  D)
    export VLLM_ML5_ONLINE_INT4=1 VLLM_ML5_INT4_LM_HEAD=1 VLLM_ML5_INT4_GROUP_SIZE=32
    export VLLM_DISABLED_KERNELS="$BASE_DISABLED"
    ;;
  D16)
    export VLLM_ML5_ONLINE_INT4=1 VLLM_ML5_INT4_LM_HEAD=1 VLLM_ML5_INT4_GROUP_SIZE=16
    export VLLM_DISABLED_KERNELS="$BASE_DISABLED"
    ;;
  C)
    export VLLM_ML5_ONLINE_NVFP4=1 VLLM_ML5_NVFP4_LM_HEAD=1
    export VLLM_DISABLED_KERNELS="$BASE_DISABLED"
    ;;
  C_MX8HEAD)
    export VLLM_ML5_ONLINE_NVFP4=1 VLLM_ML5_MXFP8_LM_HEAD=1
    export VLLM_DISABLED_KERNELS="$BASE_DISABLED"
    ;;
  B)
    export VLLM_ML5_ONLINE_MXFP8=1 VLLM_ML5_MXFP8_LM_HEAD=1
    export VLLM_DISABLED_KERNELS="$BASE_DISABLED"
    ;;
  A)
    export VLLM_ML5_ONLINE_MXFP8=1
    export VLLM_DISABLED_KERNELS="$BASE_DISABLED"
    ;;
  S2)
    export VLLM_DISABLED_KERNELS="$BASE_DISABLED"
    ;;
  stock)
    unset VLLM_ML5_ONLINE_MXFP8 VLLM_ML5_MXFP8_LM_HEAD VLLM_ML5_ONLINE_NVFP4 VLLM_ML5_NVFP4_LM_HEAD \
          VLLM_ML5_ONLINE_INT4 VLLM_ML5_INT4_LM_HEAD VLLM_ML5_INT4_GROUP_SIZE VLLM_ML5_INT4_MSE_CLIP \
          VLLM_ML5_NVFP4_KEEP_ATTN VLLM_ML5_NVFP4_KEEP_LATENT VLLM_ML5_KEEP_ATTN VLLM_ML5_KEEP_LATENT \
          VLLM_ML5_FAST_MOE_ACT VLLM_DISABLED_KERNELS
    ;;
  *)
    echo "Unknown VARIANT=$VARIANT (expected E32, E, B, A, S2, stock, C, C_MX8HEAD, D, D16)"; exit 1
    ;;
esac
echo "variant $VARIANT"

ensure_container
if docker exec "$CONTAINER" pgrep -f "vllm serve" >/dev/null; then
  echo "already running (stop first: scripts/stop.sh)"; exit 1
fi
LOG=serve_$(date +%Y%m%d_%H%M%S).log
ENVS=()
for v in PORT MAXLEN MAXSEQS MAXBATCHED GMU MTP MTP_TOKENS \
         VLLM_ML5_ONLINE_MXFP8 VLLM_ML5_MXFP8_LM_HEAD \
         VLLM_ML5_ONLINE_NVFP4 VLLM_ML5_NVFP4_LM_HEAD \
         VLLM_ML5_ONLINE_INT4 VLLM_ML5_INT4_LM_HEAD VLLM_ML5_INT4_GROUP_SIZE VLLM_ML5_INT4_MSE_CLIP \
         VLLM_ML5_NVFP4_KEEP_ATTN VLLM_ML5_NVFP4_KEEP_LATENT VLLM_ML5_KEEP_ATTN VLLM_ML5_KEEP_LATENT \
         VLLM_ML5_FAST_MOE_ACT VLLM_DISABLED_KERNELS; do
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
