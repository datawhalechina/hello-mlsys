#!/usr/bin/env bash
# Run inside the pinned image after mounting the repository at /work.
set -eu
cd /work
export MLSYS_DEVICE=395
mkdir -p results logs /mnt/public
test -e /mnt/public/models || ln -s /work/models /mnt/public/models
base=code/part1-modeling
edge=code/part2-serving/chapter6-1
sla=code/part2-serving/chapter6-2
for i in 1 2 3; do
    python "$edge/hw_replay.py" --tag 395 --model /work/models/Qwen3-1.7B --workload workloads/assistant_prompts.requests.jsonl --out "$edge/results/395/91-$i.json"
done
python "$base/chapter2/bench_cal.py"
python code/part3-multi-gpu/chapter8/shards_395.py
(
    vllm serve /work/models/Qwen3-1.7B --served-model-name qwen3-1.7b --host 127.0.0.1 --port 8000 --max-model-len 16384 --max-num-seqs 32 --gpu-memory-utilization 0.35 --no-enable-prefix-caching --enforce-eager >logs/v17long 2>&1 &
    pid=$!
    trap 'status=$?; kill "$pid" 2>/dev/null || true; wait "$pid" || true; exit "$status"' EXIT
    for i in {1..180}; do
        kill -0 "$pid"
        if curl -fs http://127.0.0.1:8000/health; then break; fi
        sleep 3
    done
    curl -fs http://127.0.0.1:8000/health
    for i in 1 2 3; do
        python "$sla/hw_replay.py" --tag 395 --base-url http://127.0.0.1:8000 --workload workloads/mixed_burst.requests.jsonl --out "$sla/results/395/92-$i.json"
    done
)
python scripts/395/e2e.py
python "$base/chapter3/mem_real.py"
