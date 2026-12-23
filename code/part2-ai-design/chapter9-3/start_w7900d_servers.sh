#!/bin/bash
# Start the six vLLM OpenAI servers used for the W7900D replay on WX-7900.
# Requires 8 x Radeon PRO W7900D 48 GiB and the two model directories under
# /data0/luyzh/models (pass a different root/model names via env to adapt).
set -euo pipefail
MODELS_ROOT=${MODELS_ROOT:-/data0/luyzh/models}
IMAGE=${IMAGE:-docker.m.daocloud.io/vllm/vllm-openai-rocm:v0.34.0}
NAME_PREFIX=${NAME_PREFIX:-ch93s}

start_pool() {
  local name=$1 port=$2 vis=$3 model=$4 tp=$5 maxlen=$6 maxseqs=$7
  shift 7
  docker run -d --name "$name" --network host --shm-size 8g \
    --device=/dev/kfd --device=/dev/dri --pull=never \
    -e HIP_VISIBLE_DEVICES="$vis" -e OMP_NUM_THREADS=4 \
    -v "$MODELS_ROOT/$model":/model:ro \
    "$IMAGE" \
    /model --host 127.0.0.1 --port "$port" --served-model-name "$model" \
    --tensor-parallel-size "$tp" --max-model-len "$maxlen" \
    --max-num-seqs "$maxseqs" --max-num-batched-tokens 4096 \
    --gpu-memory-utilization 0.92 --enforce-eager --language-model-only "$@"
}

# 32B side substitute: Qwen3.6-35B-A3B BF16, two TP=2 replicas on GPUs 0-3.
start_pool "$NAME_PREFIX-18101" 18101 0,1 qwen3.6-35b-a3b 2 54000 12 --no-enable-prefix-caching
start_pool "$NAME_PREFIX-18103" 18103 2,3 qwen3.6-35b-a3b 2 54000 12 --no-enable-prefix-caching
# 7B side substitute: Qwen3-8B BF16, four single-GPU replicas on GPUs 4-7.
for gpu in 4 5 6 7; do
  start_pool "$NAME_PREFIX-$((18100 + gpu))" "$((18100 + gpu))" "$gpu" qwen3-8b 1 32000 8
done
