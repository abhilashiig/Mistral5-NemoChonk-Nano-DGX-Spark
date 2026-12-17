#!/usr/bin/env bash
# Install Mistral's NemoChonk vLLM fork for one DGX Spark (GB10, sm_121):
#   the vllm-omni nightly image (it has the exact torch / FlashInfer the fork wants)
#   + a venv on top that reuses the image's packages
#   + the fork, editable, on the precompiled aarch64 cu132 kernels (no CUDA compile)
#   + our sm_121 patches.
#
#   NEMO_HOME=~/nemochonk MODEL_DIR=~/models/NemoChonk-Nano-95B-A7B-Preview ./scripts/install.sh
set -euo pipefail
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
PATCH=${PATCH:-$RECIPE_DIR/patches/all_patches.diff}   # sm_121 dispatch + opt-in MXFP8 switches

# 1. fork at the pinned commit (on the host, inside NEMO_HOME)
mkdir -p "$NEMO_HOME"
[ -d "$NEMO_HOME/src/.git" ] || git clone "$FORK_URL" "$NEMO_HOME/src"
git -C "$NEMO_HOME/src" fetch -q origin "$FORK_COMMIT" 2>/dev/null || true
git -C "$NEMO_HOME/src" checkout -q "$FORK_COMMIT"

# 2. our patches (skip if already applied)
if git -C "$NEMO_HOME/src" apply --reverse --check "$PATCH" 2>/dev/null; then
  echo "patches already applied"
else
  git -C "$NEMO_HOME/src" apply "$PATCH"
  echo "patches applied"
fi

# 3. container + venv that sees the image's torch 2.14.0+cu132, flashinfer 0.7.6.post1, humming, cutlass-dsl
docker pull "$IMAGE"
ensure_container
docker exec "$CONTAINER" bash -c '
  set -e
  git config --global --add safe.directory /work/src      # container runs as root, the clone is yours
  if [ ! -x /work/venv/bin/pip ]; then
    if command -v uv >/dev/null; then uv venv --seed --system-site-packages --python /usr/bin/python3 /work/venv
    else python3 -m venv --system-site-packages /work/venv; fi
  fi'

# 4. the fork, editable, precompiled; constraints pin the image's own versions so pip leaves them alone
docker exec \
  -e PIP_CACHE_DIR=/work/.pipcache \
  -e VLLM_USE_PRECOMPILED=1 \
  -e VLLM_PRECOMPILED_WHEEL_COMMIT="$PRECOMPILED_COMMIT" \
  -e VLLM_MAIN_CUDA_VERSION=13.2 \
  "$CONTAINER" bash -c '
  set -e
  cd /work/src
  /work/venv/bin/pip install "setuptools>=78.1.1,<81.0.0" "setuptools-rust>=1.9.0,<1.14" "setuptools-scm>=8"
  nice -n 10 /work/venv/bin/pip install -e . --no-build-isolation -c /recipe/scripts/constraints.txt
  echo INSTALL_DONE'
