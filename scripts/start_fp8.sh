#!/bin/bash
# Backwards-compatible launcher wrapper for quantized NemoChonk Nano variants on DGX Spark.
# scripts/start.sh now defaults to VARIANT=E32 directly; set VARIANT=B for 8-bit MXFP8 or VARIANT=stock for stock BF16.
VARIANT=${VARIANT:-E32}
export VARIANT
exec "$(dirname "${BASH_SOURCE[0]}")/start.sh" "$@"
