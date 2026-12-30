#!/usr/bin/env bash
# 第 5、6、6.2 章：vLLM
REPO="${REPO:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"
. "$(dirname "$(readlink -f "$0")")/env-vllm.sh"; export MLSYS_DEVICE=w7900d
C=$REPO/code; H=http://127.0.0.1; 
up(){ for i in $(seq 400); do curl -sf $1/health >/dev/null && return 0; sleep 1; done; echo TIMEOUT; return 1; }
dn(){ kill $P; wait $P 2>/dev/null; sleep 6; }
A="--gpu-memory-utilization 0.90 --max-model-len 4096 --max-num-seqs 64 --no-enable-prefix-caching"
cd $C/part2-serving/chapter5
vllm serve /models/Qwen3-4B --served-model-name qwen3-4b $A --port 8000 > $WORK/vl_ch5.log 2>&1 & P=$!
up $H:8000 && python run_bench.py --mode closed --points 1,8,32,64 --num-prompts 200 --out-dir hw-w7900d/closed --prefix hww7900d > $WORK/ch5c.log 2>&1
python run_bench.py --mode open --rates 8,24 --num-prompts 120 --out-dir hw-w7900d/open --prefix hww7900dopen > $WORK/ch5o.log 2>&1
dn
cd $C/part2-serving/chapter6; O=results/framework-w7900d; V="vLLM $(python -c 'import vllm;print(vllm.__version__)' 2>/dev/null | tail -1), ROCm 10.1.0, torch 2.13.0"
vllm serve /models/Qwen3-4B --served-model-name qwen3-4b $A --port 18001 > $WORK/vl_ch6.log 2>&1 & P=$!
up $H:18001 && python bench_framework.py --framework vllm --base-url $H:18001 --model qwen3-4b --out-dir $O/vllm --framework-version "$V" --server-command "vllm serve /models/Qwen3-4B $A" --note "AMD Radeon PRO W7900D; BF16 HF checkpoint; prefix caching disabled" > $WORK/fw_vl.log 2>&1
python bench_framework.py --framework vllm --base-url $H:18001 --model qwen3-4b --concurrency 16,48 --out-dir $O/vllm-holdout --framework-version "$V" --server-command "vllm serve /models/Qwen3-4B $A" --note "C=16/48, same points as the RX 7900 XTX holdout" > $WORK/fw_vlh.log 2>&1
dn
cd $C/part2-serving/chapter6-2
python - <<'P'
import json
d=json.load(open('results/hw_7900xtx.json'))
open(__import__('os').environ['WORK']+'/mixed_burst.requests.jsonl','w').write(''.join(json.dumps({"request_id":r["request_id"],"category":r["category"],"arrival_ms":r["arrival_ms"],"input_tokens":r["input_tokens_target"],"output_tokens_target":r["output_tokens_target"]})+"\n" for r in d["requests"]))
P
vllm serve /models/Qwen3-1.7B --served-model-name qwen3-1.7b --max-model-len 16384 --gpu-memory-utilization 0.80 --max-num-seqs 32 --no-enable-prefix-caching --port 18003 > $WORK/vl_ch62.log 2>&1 & P=$!
up $H:18003 && python hw_replay.py --tag w7900d --base-url $H:18003 --workload $WORK/mixed_burst.requests.jsonl
for i in 1 2 3; do python hw_replay.py --tag w7900d --base-url $H:18003 --workload $WORK/mixed_burst.requests.jsonl --out $WORK/rep$i.json; done
dn
