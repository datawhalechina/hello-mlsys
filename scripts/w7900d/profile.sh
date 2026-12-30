#!/usr/bin/env bash
# 第 6 章性能剖析：vLLM 用 torch profiler，llama.cpp 由 rocprofv3 启动后按压测时间窗截取
REPO="${REPO:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"; HERE="$(dirname "$(readlink -f "$0")")"
export MLSYS_DEVICE=w7900d; H=http://127.0.0.1
up(){ for i in $(seq 400); do curl -sf $1/health >/dev/null && return 0; sleep 1; done; echo TIMEOUT; return 1; }
. "$HERE/env-torch.sh"; cd $REPO/code/part2-serving/chapter6; O=results/framework-w7900d/profiles; rm -rf $WORK/prof; mkdir -p $O $WORK/prof/vllm
BF="--model qwen3-4b --concurrency 8 --num-prompts 20 --warmup 2"
(
. "$HERE/env-vllm.sh"
A="--gpu-memory-utilization 0.90 --max-model-len 4096 --max-num-seqs 64 --no-enable-prefix-caching"
vllm serve /models/Qwen3-4B --served-model-name qwen3-4b $A --port 18001 --profiler-config.profiler=torch --profiler-config.torch_profiler_dir=$WORK/prof/vllm > $WORK/vl_prof.log 2>&1 & P=$!
up $H:18001 && curl -s -X POST -w "start %{http_code}\n" $H:18001/start_profile
python bench_framework.py --framework vllm --base-url $H:18001 $BF --out-dir $O/vllm --framework-version "vLLM $(python -c 'import vllm;print(vllm.__version__)' 2>/dev/null | tail -1), ROCm 10.1.0, torch 2.13.0" --server-command "vllm serve /models/Qwen3-4B $A --profiler-config.profiler=torch" --note "torch profiler start/stop; not part of main sweep" > $WORK/prof_vl.log 2>&1
curl -s -m 280 -X POST -w "stop %{http_code}\n" $H:18001/stop_profile; sleep 5; kill $P; wait $P 2>/dev/null; sleep 6
)
. "$HERE/env-torch.sh"; H=http://127.0.0.1:18002
cd $REPO/code/part2-serving/chapter6; O=results/framework-w7900d/profiles
S="-m /app/gguf/qwen3-4b-f16.gguf --n-gpu-layers 999 --parallel 64 --ctx-size 32768 --flash-attn on --no-cache-prompt --metrics --perf"
rocprofv3 --kernel-trace --hip-graph-trace --output-format csv -d $WORK/prof/llama -o t -- $WORK/llama.cpp/build/bin/llama-server $S --port 18002 > $WORK/lc_prof.log 2>&1 & P=$!
for i in $(seq 180); do curl -sf $H/health >/dev/null && break; sleep 1; done; sleep 2
T='import time;print(time.clock_gettime_ns(time.CLOCK_BOOTTIME))'
T0=$(python3 -c "$T")
python3 bench_framework.py --framework llamacpp --base-url $H --model qwen3-4b --concurrency 8 --num-prompts 20 --warmup 2 --out-dir $O/llama --framework-version "llama.cpp b12169 (3ed7284), ROCm 10.1.0" --server-command "rocprofv3 --kernel-trace --hip-graph-trace -- llama-server $S" --note "rocprofv3 launch mode; not part of main sweep" > $WORK/prof_lc.log 2>&1
T1=$(python3 -c "$T"); pkill -TERM -x llama-server; wait $P
python3 - $T0 $T1 <<'P'
import csv,glob,os,sys
W=os.environ['WORK']
a,b=int(sys.argv[1]),int(sys.argv[2]); f=glob.glob(W+'/prof/llama/**/*kernel_trace.csv',recursive=True)[0]
r=csv.DictReader(open(f,newline='')); w=csv.DictWriter(open(W+'/prof/llama-window.csv','w',newline=''),r.fieldnames); w.writeheader(); n=k=0
for x in r:
    n+=1
    if a<=int(x['Start_Timestamp']) and int(x['End_Timestamp'])<=b: k+=1; w.writerow(x)
print('all',n,'in window',k,'window_s',(b-a)/1e9)
P
# 单点结果放到 profiles/<框架>/，不要让 c8/summary.json 覆盖总 summary.json
for f in vllm llama; do mv $O/$f/c8/requests.jsonl $O/$f/ && rm -r $O/$f/c8; done
cp $WORK/prof_vl.log $O/vllm/bench.log; cp $WORK/prof_lc.log $O/llama/bench.log
zcat $WORK/prof/vllm/rank0.*.json.gz > $WORK/prof/vllm.json
python3 summarize_profiles.py --llama-trace $WORK/prof/llama-window.csv --vllm-trace $WORK/prof/vllm.json --results-dir results/framework-w7900d --gpu "AMD Radeon PRO W7900D 47.98 GiB (gfx1100)" --llama-tool "rocprofv3 1.4.1 launch mode, --kernel-trace --hip-graph-trace, kernels cut to the benchmark window (warmup included)" --vllm-tool "vLLM /start_profile + /stop_profile, torch profiler, ROCm 10.1.0"
