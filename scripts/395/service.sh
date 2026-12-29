#!/usr/bin/env bash
set -eu
cd /work
bash scripts/395/rocblas.sh
export MLSYS_DEVICE=395 MLSYS_IN_CONTAINER=1
base=code/part1-modeling
serving=code/part2-serving
url=http://127.0.0.1:8000
mkdir -p /results/hw-395/{closed,open,low}
test -e /models || ln -s /work/models /models
if [[ $1 == vllm || $1 == fp8 ]]; then
  model=Qwen3-4B
  if [[ $1 == fp8 ]]; then model=Qwen3-4B-FP8; fi
  server=(vllm serve /models/$model --served-model-name qwen3-4b --host 127.0.0.1 --port 8000 --max-model-len 4096 --max-num-seqs 64 --gpu-memory-utilization 0.35 --no-enable-prefix-caching --enforce-eager)
  version=$(python -c 'from importlib.metadata import version; print(version("vllm"))')
  fmt=bf16
  if [[ $1 == fp8 ]]; then fmt=fp8_e4m3; fi
else
  port=18081
  case $1 in
    q8_0) port=18082 ;;
    q4_k_m) port=18083 ;;
  esac
  url=http://127.0.0.1:$port
  fmt=$1
  version=b7782
  slots=1
  ctx=4096
  if [[ $fmt == f16 && ${2:-} == bench ]]; then slots=64; ctx=32768; fi
  server=(llama.cpp-b7782/build/bin/llama-server -fit off -m models/qwen3-4b-$fmt.gguf --alias qwen3-4b -ngl 99 --host 127.0.0.1 --port "$port" -np "$slots" -c "$ctx" --no-cache-prompt --metrics)
fi
"${server[@]}" >"logs/server-$1-${2:-latency}" 2>&1 &
pid=$!
trap 'status=$?; kill "$pid" 2>/dev/null || true; wait "$pid" || true; exit "$status"' EXIT
for i in {1..180}; do
  kill -0 "$pid"
  if curl -fs "$url/health" >/dev/null; then break; fi
  sleep 3
done
curl -fs "$url/health"
framework=llamacpp
if [[ $1 == vllm || $1 == fp8 ]]; then framework=vllm; fi
if [[ ${2:-} != bench ]]; then
  tag=${framework}_${fmt}_395
  python "$base/chapter4/latency_client.py" --base-url "$url" --model qwen3-4b --prompt-file "$base/chapter4/eval/prompt.txt" --vram-gpu 0 --tag "$tag" --out "$base/chapter4/results/latency_$tag.json"
fi
if [[ $1 == vllm && ${2:-} != latency ]]; then
  python "$serving/chapter5/run_bench.py" --mode closed --points 1,8,32,64 --out-dir hw-395/closed --prefix hw395
  python "$serving/chapter5/run_bench.py" --mode open --rates 8,24 --num-prompts 120 --out-dir hw-395/open --prefix hw395open
  python "$serving/chapter5/run_bench.py" --mode open --rates 1,2 --num-prompts 120 --out-dir hw-395/low --prefix hw395low
fi
if [[ ${2:-} == bench || ($1 == vllm && ${2:-} != latency) ]]; then
  python "$serving/chapter6/bench_framework.py" --framework "$framework" --base-url "$url" --model qwen3-4b --out-dir "$serving/chapter6/results/framework-395/$framework" --framework-version "$version" --server-command "${server[*]}" --note "gfx1151 UMA, VRAM counter excludes GTT"
fi
