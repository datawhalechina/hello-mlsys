#!/usr/bin/env bash
set -u
failed=0
cd /work
test -e /models || ln -s /work/models /models
bash scripts/395/rocblas.sh
export MLSYS_DEVICE=395 MLSYS_PPL_UTIL=0.35
base=code/part1-modeling
ch4=$base/chapter4
llama=(env LD_LIBRARY_PATH=/work/llama.cpp ROCBLAS_TENSILE_LIBPATH=/work/llama.cpp/rocblas/library)
run() {
    local name=$1
    shift
    echo "$(date -u +%FT%TZ) start $name"
    "$@" >logs/"$name" 2>&1
    status=$?
    if (( status != 0 )); then failed=1; fi
    echo "$(date -u +%FT%TZ) exit=$status $name"
}
run ops python "$base/chapter1/bench_ops.py"
for fmt in q4_k_m q8_0; do
    run quant-$fmt "${llama[@]}" llama.cpp/llama-quantize models/qwen3-4b-f16.gguf models/qwen3-4b-$fmt.gguf "${fmt^^}" 8
done
for fmt in f16 q8_0 q4_k_m fp8; do
    run lat-$fmt bash scripts/395/service.sh "$fmt" latency
done
for fmt in f16 q8_0 q4_k_m; do
    run ppl-$fmt llama.cpp-b7782/build/bin/llama-perplexity -fit off -m models/qwen3-4b-$fmt.gguf -f "$ch4/eval/wikitext-2-test.txt" -c 1024 -b 512 -ngl 99
done
mkdir -p "$ch4/results/395"
for fmt in f16 q8_0 q4_k_m; do cp "logs/ppl-$fmt" "$ch4/results/395/built-ppl-$fmt"; done
run parse-ppl python scripts/395/ppl.py
run ppl-bf16 python "$ch4/ppl_vllm.py" "$ch4/eval/wikitext-2-test.txt" "$ch4/results/ppl_vllm_bf16_395.json" /models/Qwen3-4B
if [[ -s "$ch4/results/latency_vllm_fp8_e4m3_395.json" ]]; then
    run ppl-fp8 python "$ch4/ppl_vllm.py" "$ch4/eval/wikitext-2-test.txt" "$ch4/results/ppl_vllm_fp8_e4m3_395.json" /models/Qwen3-4B-FP8
fi
run bench-f16 bash scripts/395/service.sh f16 bench
exit "$failed"
