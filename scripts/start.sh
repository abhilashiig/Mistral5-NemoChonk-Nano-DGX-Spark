#!/bin/bash
# Start NemoChonk Nano on one DGX Spark: OpenAI API on :$PORT (model id nemochonk-nano).
# Default: VARIANT=E32 (INT4-g32 + MSE clip on GDP/FFN/shared/MTP/lm_head; SparseMQA/latent MXFP8 on Humming;
#          lossless GB10 Pass 3 + fused GDP + parser cache + 40K FR-Spec draft shortlist + SPARSE_W2=1),
#          MTP=1, MTP_TOKENS=2, 1,048,576 context.
# Variants:
#   VARIANT=E32 (default) : INT4-g32 + selective MXFP8 + lossless GB10 opts + SPARSE_W2=1 (fastest)
#   SPARSE_W2=0 ./scripts/start.sh : same without SPARSE_W2 (-23 GiB RAM, ~5.2M KV tokens at GMU=0.75)
#   VARIANT=E             : INT4-g16 + selective MXFP8 + lossless GB10 opts
#   VARIANT=B             : 8-bit MXFP8 GDP + latent + lm_head
#   VARIANT=A             : 8-bit MXFP8 GDP + latent, lm_head BF16
#   VARIANT=S2            : stock weights, MXFP8 trunk moved to b12x
#   VARIANT=stock         : stock weights & stock kernels (rollback)
# Env overrides: PORT=8000 MAXLEN=1048576 MAXSEQS=16 MAXBATCHED=8192 GMU=0.78 (0.75 w/ SPARSE_W2=0)
#                MTP=1 MTP_TOKENS=2 SPARSE_W2=1 SHORTLIST=1 WAIT=1
# Extra args go to `vllm serve`. Logs: $NEMO_HOME/logs/serve_latest.log
set -euo pipefail
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

VARIANT=${VARIANT:-E32}
BASE_DISABLED="FlashInferCutedslMxfp8LinearKernel,FlashInferCutlassMxfp8LinearKernel,MarlinMxfp8LinearKernel,B12xNvFp4W4A16LinearKernel,FlashInferCuteDslNvFp4W4A16LinearKernel,MarlinNvFp4LinearKernel,MarlinLinearKernel,ConchLinearKernel,CutlassW4A8LinearKernel,MacheteLinearKernel"

enable_lossless_gb10_opts() {
  export VLLM_ML5_FAST_MOE_ACT="${VLLM_ML5_FAST_MOE_ACT:-1}"
  export VLLM_ML5_HUMMING_MXFP8_TILE_FIX="${VLLM_ML5_HUMMING_MXFP8_TILE_FIX:-1}"
  export VLLM_ML5_HUMMING_MOE_TUNE="${VLLM_ML5_HUMMING_MOE_TUNE:-sm121_v2}"
  export VLLM_ML5_FAST_GDP_DECODE="${VLLM_ML5_FAST_GDP_DECODE:-1}"
  export VLLM_ML5_GDP_DECODE_FUSE_GATES="${VLLM_ML5_GDP_DECODE_FUSE_GATES:-1}"
  export VLLM_ML5_GDP_PREFILL_PACK_QK="${VLLM_ML5_GDP_PREFILL_PACK_QK:-1}"
  export VLLM_ML5_GDP_FLA_PREFILL_CHECKPOINT="${VLLM_ML5_GDP_FLA_PREFILL_CHECKPOINT:-1}"
  export VLLM_ML5_GDP_PREFILL_FUSE="${VLLM_ML5_GDP_PREFILL_FUSE:-1}"
  export VLLM_ML5_GDP_PREFILL_ZERO_COPY="${VLLM_ML5_GDP_PREFILL_ZERO_COPY:-1}"
  export VLLM_ML5_GDP_PREFILL_CONV_PACK="${VLLM_ML5_GDP_PREFILL_CONV_PACK:-1}"
  export VLLM_PARSER_DROP_INFO_CACHE="${VLLM_PARSER_DROP_INFO_CACHE:-1}"
  export VLLM_ML5_MTP_SLICE_ROWS="${VLLM_ML5_MTP_SLICE_ROWS:-1}"
  export VLLM_ML5_DROP_WEIGHT_PAGECACHE="${VLLM_ML5_DROP_WEIGHT_PAGECACHE:-1}"
  if [ "${SHORTLIST:-1}" = "1" ] && [ "${MTP:-1}" = "1" ]; then
    export VLLM_ML5_MTP_HEAD_SHORTLIST="${VLLM_ML5_MTP_HEAD_SHORTLIST:-/recipe/patches/shortlist_union_40704.json}"
  fi
  export VLLM_ML5_SPARSE_W2="${VLLM_ML5_SPARSE_W2:-${SPARSE_W2:-1}}"
  if [ -z "${GMU:-}" ]; then
    if [ "${VLLM_ML5_SPARSE_W2}" = "1" ]; then
      export GMU=0.78
    else
      export GMU=0.75
    fi
  fi
}

case "$VARIANT" in
  E32)
    export VLLM_ML5_ONLINE_INT4=1 VLLM_ML5_INT4_LM_HEAD=1 VLLM_ML5_INT4_GROUP_SIZE=32
    export VLLM_ML5_INT4_MSE_CLIP="${VLLM_ML5_INT4_MSE_CLIP:-1}"
    export VLLM_ML5_KEEP_ATTN=1 VLLM_ML5_KEEP_LATENT=1
    export VLLM_DISABLED_KERNELS="$BASE_DISABLED,B12xMxfp8LinearKernel,EmulationMxfp8LinearKernel"
    enable_lossless_gb10_opts
    ;;
  E)
    export VLLM_ML5_ONLINE_INT4=1 VLLM_ML5_INT4_LM_HEAD=1 VLLM_ML5_INT4_GROUP_SIZE=16
    export VLLM_ML5_INT4_MSE_CLIP="${VLLM_ML5_INT4_MSE_CLIP:-1}"
    export VLLM_ML5_KEEP_ATTN=1 VLLM_ML5_KEEP_LATENT=1
    export VLLM_DISABLED_KERNELS="$BASE_DISABLED,B12xMxfp8LinearKernel,EmulationMxfp8LinearKernel"
    enable_lossless_gb10_opts
    ;;
  D)
    export VLLM_ML5_ONLINE_INT4=1 VLLM_ML5_INT4_LM_HEAD=1 VLLM_ML5_INT4_GROUP_SIZE=32
    export VLLM_ML5_INT4_MSE_CLIP="${VLLM_ML5_INT4_MSE_CLIP:-1}"
    export VLLM_DISABLED_KERNELS="$BASE_DISABLED"
    ;;
  D16)
    export VLLM_ML5_ONLINE_INT4=1 VLLM_ML5_INT4_LM_HEAD=1 VLLM_ML5_INT4_GROUP_SIZE=16
    export VLLM_ML5_INT4_MSE_CLIP="${VLLM_ML5_INT4_MSE_CLIP:-1}"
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
    unset VLLM_ML5_ONLINE_MXFP8 VLLM_ML5_MXFP8_LM_HEAD VLLM_ML5_FP8_LM_HEAD VLLM_ML5_MTP_INT4_HEAD \
          VLLM_ML5_ONLINE_INT4 VLLM_ML5_INT4_LM_HEAD VLLM_ML5_INT4_GROUP_SIZE VLLM_ML5_INT4_MSE_CLIP \
          VLLM_ML5_KEEP_ATTN VLLM_ML5_KEEP_LATENT \
          VLLM_ML5_FAST_MOE_ACT VLLM_ML5_HUMMING_MXFP8_TILE_FIX VLLM_ML5_HUMMING_MOE_TUNE \
          VLLM_ML5_FAST_GDP_DECODE VLLM_ML5_GDP_DECODE_FUSE_GATES \
          VLLM_ML5_GDP_PREFILL_PACK_QK VLLM_ML5_GDP_FLA_PREFILL_CHECKPOINT VLLM_ML5_GDP_PREFILL_FUSE \
          VLLM_ML5_GDP_PREFILL_ZERO_COPY VLLM_ML5_GDP_PREFILL_CONV_PACK \
          VLLM_PARSER_DROP_INFO_CACHE VLLM_ML5_MTP_SLICE_ROWS VLLM_ML5_MTP_HEAD_SHORTLIST \
          VLLM_ML5_SPARSE_W2 VLLM_ML5_DROP_WEIGHT_PAGECACHE VLLM_DISABLED_KERNELS
    ;;
  *)
    echo "Unknown VARIANT=$VARIANT (expected E32, E, B, A, S2, stock, D, D16)"; exit 1
    ;;
esac
echo "variant $VARIANT (SPARSE_W2=${VLLM_ML5_SPARSE_W2:-0}, MTP_TOKENS=${MTP_TOKENS:-2}, GMU=${GMU:-0.75})"

ensure_container
if docker exec "$CONTAINER" pgrep -f "vllm serve" >/dev/null; then
  echo "already running (stop first: scripts/stop.sh)"; exit 1
fi
LOG=serve_$(date +%Y%m%d_%H%M%S).log
ENVS=()
for v in PORT MAXLEN MAXSEQS MAXBATCHED GMU MTP MTP_TOKENS PYTORCH_CUDA_ALLOC_CONF \
         VLLM_ML5_ONLINE_MXFP8 VLLM_ML5_MXFP8_LM_HEAD VLLM_ML5_FP8_LM_HEAD VLLM_ML5_MTP_INT4_HEAD \
         VLLM_ML5_ONLINE_INT4 VLLM_ML5_INT4_LM_HEAD VLLM_ML5_INT4_GROUP_SIZE VLLM_ML5_INT4_MSE_CLIP \
         VLLM_ML5_KEEP_ATTN VLLM_ML5_KEEP_LATENT \
         VLLM_ML5_FAST_MOE_ACT VLLM_ML5_HUMMING_MXFP8_TILE_FIX VLLM_ML5_HUMMING_MOE_TUNE \
         VLLM_ML5_FAST_GDP_DECODE VLLM_ML5_GDP_DECODE_FUSE_GATES \
         VLLM_ML5_GDP_PREFILL_PACK_QK VLLM_ML5_GDP_FLA_PREFILL_CHECKPOINT VLLM_ML5_GDP_PREFILL_FUSE \
         VLLM_ML5_GDP_PREFILL_ZERO_COPY VLLM_ML5_GDP_PREFILL_CONV_PACK \
         VLLM_PARSER_DROP_INFO_CACHE VLLM_ML5_MTP_SLICE_ROWS VLLM_ML5_MTP_HEAD_SHORTLIST \
         VLLM_ML5_SPARSE_W2 VLLM_ML5_DROP_WEIGHT_PAGECACHE VLLM_DISABLED_KERNELS; do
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
