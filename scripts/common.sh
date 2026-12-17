# Shared settings for the DGX Spark scripts (sourced, not run). Override any of these in the environment.
NEMO_HOME=${NEMO_HOME:-$HOME/nemochonk}                                 # fork clone, venv, caches, logs; mounted at /work
MODEL_DIR=${MODEL_DIR:-$HOME/models/NemoChonk-Nano-95B-A7B-Preview}     # the downloaded weights; mounted read-only at /model
IMAGE=${IMAGE:-vllm/vllm-omni:nightly-f6e0087788a977e906200deb77e2605f5a9ca5d1}   # torch 2.14.0+cu132, flashinfer 0.7.6.post1 (sm121a jit cache)
CONTAINER=${CONTAINER:-nemochonk}
PORT=${PORT:-8000}
FORK_URL=${FORK_URL:-https://github.com/mistral/Mistral5-NemoChonk-Preview.git}
FORK_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3        # the commit our patches are made against
PRECOMPILED_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2  # same pin as the model card

RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)   # this repo; mounted read-only at /recipe

# Create (once) and start the long-lived container the server runs in. It idles on `sleep infinity`;
# start.sh / stop.sh only start and stop the vllm process inside it.
ensure_container() {
  mkdir -p "$NEMO_HOME/logs" "$NEMO_HOME/cache"
  if ! docker inspect "$CONTAINER" >/dev/null 2>&1; then
    docker run -d --name "$CONTAINER" --gpus all --ipc=host --network host \
      --ulimit memlock=-1 --ulimit stack=67108864 \
      -v "$NEMO_HOME":/work -v "$MODEL_DIR":/model:ro -v "$RECIPE_DIR":/recipe:ro \
      -e HF_HOME=/work/hfcache --entrypoint sleep "$IMAGE" infinity >/dev/null
  fi
  [ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER")" = "true" ] || docker start "$CONTAINER" >/dev/null
}
