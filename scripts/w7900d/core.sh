#!/usr/bin/env bash
# 第 1、2、3、6.1、7、8 章：PyTorch 单卡测量
REPO="${REPO:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"
. "$(dirname "$(readlink -f "$0")")/env-torch.sh"; export MLSYS_DEVICE=w7900d
C=$REPO/code
python3 - "$REPO" "$WORK" <<'P'
import json,sys
d=json.load(open(sys.argv[1]+'/code/part2-serving/chapter6-1/results/hw_9070xt.json'))
open(sys.argv[2]+'/assistant_prompts.requests.jsonl','w').write(''.join(json.dumps({"request_id":r["request_id"],"input_tokens":r["input_tokens"],"output_tokens_target":r["output_tokens"]})+"\n" for r in d["requests"]))
P
cd $C/part1-modeling/chapter1 && python3 bench_ops.py && python3 bench_qwen.py && python3 diag_launch.py
cd $C/part1-modeling/chapter2 && python3 bench_cal.py && python3 e2e_eager.py --out results/e2e_qwen1.7b_w7900d.json
cd $C/part1-modeling/chapter3 && python3 mem_real.py && python3 load_only.py --out results/load_only_w7900d.json
cd $C/part3-multi-gpu/chapter8 && python3 shards_395.py results/tp_pp_vram_w7900d.json
cd $REPO/runs/archive/chapter5 && python3 - "$REPO" <<'P'
import json,platform,sys,datetime,torch,pcie_probe
r=pcie_probe.probe("w7900d","cuda:0"); r["device_name"]=torch.cuda.get_device_name(0)
r["env"]={"timestamp_utc":datetime.datetime.utcnow().isoformat(timespec="seconds")+"Z","python":sys.version.split()[0],"os":platform.platform(),"torch":torch.__version__,"gpus":[{"name":"AMD Radeon PRO W7900D","arch":"gfx1100","vram_gib":47.98}],"driver":open("/sys/module/amdgpu/version").read().strip(),"pcie_link":"Gen4 x16 (16 GT/s)"}
open(sys.argv[1]+"/code/part3-multi-gpu/chapter7/results/pcie_probe_w7900d.json","w").write(json.dumps(r,indent=2,ensure_ascii=False)); print(json.dumps(r))
P
cd $C/part2-serving/chapter6-1 && for i in 1 2 3; do python3 hw_replay.py --tag w7900d --model /models/Qwen3-1.7B --workload $WORK/assistant_prompts.requests.jsonl --out $WORK/w61_$i.json; done
