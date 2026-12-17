#!/bin/bash
# Stop the NemoChonk Nano server. The container keeps idling; `docker stop nemochonk` stops it too.
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
docker exec "$CONTAINER" pkill -f "vllm serve" 2>/dev/null || { echo "not running"; exit 0; }
for _ in $(seq 1 30); do
  docker exec "$CONTAINER" pgrep -f "vllm serve|VLLM::EngineCore" >/dev/null 2>&1 || { echo "stopped"; exit 0; }
  sleep 2
done
docker exec "$CONTAINER" pkill -9 -f "vllm serve|VLLM::EngineCore"; echo "killed"
