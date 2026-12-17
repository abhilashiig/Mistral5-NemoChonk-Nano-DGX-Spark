#!/bin/bash
# 8-bit NemoChonk Nano on one DGX Spark (same port and flags as start.sh; start.sh = stock / rollback).
# Needs patches/all_patches.diff (the online MXFP8 switches are opt-in and do nothing unless set).
#   VARIANT=B (default): GDP projections + latent down/up + lm_head -> MXFP8 at load
#                        (block 32, e8m0 scale = 2^ceil(log2(amax/448)), the checkpoint's own rule)
#   VARIANT=A          : same, but lm_head stays BF16
#   VARIANT=S2         : stock weights, only the MXFP8 kernel switch
# All variants run MXFP8 linears (including the checkpoint's existing MXFP8 trunk) on b12x, FlashInfer's
# SM12x-native MXFP8 GEMM. The default FlashInfer CUTLASS MXFP8 path only reaches 60-100 GB/s at decode on
# GB10, and Marlin MXFP8 has no sm_12x code in the precompiled wheel.
# Other env overrides as in start.sh (PORT MAXLEN MAXSEQS MAXBATCHED GMU MTP MTP_TOKENS).
VARIANT=${VARIANT:-B}
export VLLM_DISABLED_KERNELS=FlashInferCutedslMxfp8LinearKernel,FlashInferCutlassMxfp8LinearKernel,MarlinMxfp8LinearKernel
case "$VARIANT" in
  A)  export VLLM_ML5_ONLINE_MXFP8=1 ;;
  B)  export VLLM_ML5_ONLINE_MXFP8=1 VLLM_ML5_MXFP8_LM_HEAD=1 ;;
  S2) ;;
  *)  echo "VARIANT must be A, B or S2"; exit 1 ;;
esac
echo "variant $VARIANT"
exec "$(dirname "${BASH_SOURCE[0]}")/start.sh" "$@"
