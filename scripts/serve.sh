#!/bin/bash
# Runs INSIDE the container (started by scripts/start.sh on the host). Paths are the container mounts:
#   /work = NEMO_HOME (fork in /work/src, venv in /work/venv), /model = the weights.
cd /work
export HF_HOME=/work/hfcache
export PYTHONPATH=/work/src          # the editable finder loses to the image's own vllm otherwise
export VLLM_PLUGINS=""               # don't load the vllm-omni / lmcache plugins that ship in the image
export TRITON_CACHE_DIR=/work/cache/triton
export VLLM_CACHE_ROOT=/work/cache/vllm
export FLASHINFER_WORKSPACE_BASE=/work/cache/flashinfer
export TORCHINDUCTOR_CACHE_DIR=/work/cache/inductor
export CUDA_CACHE_PATH=/work/cache/nv
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p /work/cache
SPEC_ARGS=()
if [ "${MTP:-1}" = "1" ]; then
  SPEC_ARGS=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": ${MTP_TOKENS:-2}}")
fi
exec /work/venv/bin/vllm serve /model \
  --served-model-name nemochonk-nano \
  --host 0.0.0.0 --port "${PORT:-8000}" \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --enable-prompt-tokens-details \
  --mm-encoder-attn-backend TORCH_SDPA \
  --max-model-len "${MAXLEN:-1048576}" \
  --max-num-seqs "${MAXSEQS:-16}" \
  --max-num-batched-tokens "${MAXBATCHED:-8192}" \
  --gpu-memory-utilization "${GMU:-0.75}" \
  "${SPEC_ARGS[@]}" \
  "$@"
