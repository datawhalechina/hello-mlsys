#!/usr/bin/env bash
# 第 4、6 章：llama.cpp
REPO="${REPO:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"
. "$(dirname "$(readlink -f "$0")")/env-torch.sh"; export MLSYS_DEVICE=w7900d
C=$REPO/code; B=$WORK/llama.cpp/build/bin/llama-server; H=http://127.0.0.1
up(){ for i in $(seq 180); do curl -sf $1/health >/dev/null && return 0; sleep 1; done; echo TIMEOUT; return 1; }
cd $C/part1-modeling/chapter4
for q in f16 q8_0 q4_k_m; do
 $B -m /app/gguf/qwen3-4b-$q.gguf -ngl 999 -c 4096 -np 1 --no-cache-prompt --port 8021 > $WORK/lc_$q.log 2>&1 & P=$!
 up $H:8021 && python3 latency_client.py --base-url $H:8021 --model /app/gguf/qwen3-4b-$q.gguf --prompt-file eval/prompt.txt --vram-gpu 0 --tag llamacpp_${q}_w7900d --out results/latency_llamacpp_${q}_w7900d.json --server-args "llama-server -ngl 999 -c 4096 -np 1 --no-cache-prompt" | tail -1
 kill $P; wait $P 2>/dev/null; sleep 3
done
cd $C/part2-serving/chapter6; O=results/framework-w7900d; mkdir -p $O/llamacpp $O/llamacpp-128k
SC="llama-server -m /app/gguf/qwen3-4b-f16.gguf --n-gpu-layers 999 --parallel 64 --ctx-size 32768 --flash-attn on --no-cache-prompt --metrics --perf"
$B -m /app/gguf/qwen3-4b-f16.gguf --n-gpu-layers 999 --parallel 64 --ctx-size 32768 --flash-attn on --no-cache-prompt --metrics --perf --port 18002 > $WORK/lc_fw.log 2>&1 & P=$!
up $H:18002 && python3 bench_framework.py --framework llamacpp --base-url $H:18002 --model qwen3-4b --out-dir $O/llamacpp --framework-version "llama.cpp b12169 (3ed7284), ROCm 10.1.0" --server-command "$SC" --note "AMD Radeon PRO W7900D; F16 GGUF; continuous batching; prompt cache disabled; 64 slots x 512 ctx" > $WORK/fw_lc.log 2>&1
python3 bench_framework.py --framework llamacpp --base-url $H:18002 --model qwen3-4b --concurrency 16,48 --out-dir $O/llamacpp-holdout --framework-version "llama.cpp b12169 (3ed7284), ROCm 10.1.0" --server-command "$SC" --note "C=16/48, same points as the RX 7900 XTX holdout" > $WORK/fw_lch.log 2>&1
kill $P; wait $P 2>/dev/null; sleep 3
$B -m /app/gguf/qwen3-4b-f16.gguf --n-gpu-layers 999 --parallel 1 --ctx-size 131072 --flash-attn on --no-cache-prompt --port 18002 --verbosity 4 > $O/llamacpp-128k/probe.log 2>&1 & P=$!
up $H:18002; echo "vram_used_bytes $(cat $MLSYS_DRM/mem_info_vram_used)" | tee $O/llamacpp-128k/vram.txt; kill $P; wait $P 2>/dev/null
