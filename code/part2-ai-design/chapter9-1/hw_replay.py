"""Chapter 9.1 real-hardware replay of the frozen six-request assistant workload.

Runs HuggingFace Qwen3-1.7B BF16 in eager mode on the selected GPU and records
per-request TTFT, TPOT, decode speed and peak allocator VRAM.  Example:
  HIP_VISIBLE_DEVICES=1 python3 hw_replay.py --tag 9070xt
"""
import argparse
import json
import statistics
import os
import shlex
import shutil
import sys
import subprocess
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent
WORKLOAD = Path("/mnt/luyuzhou/hello-mlsys/hello-mlsys-agent/packages/lab/tasks/9.1-edge/workloads/assistant_prompts.requests.jsonl")
MODEL = "/mnt/public/models/Qwen3-1.7B"


def memory_snapshot():
    stats = {}
    for f in Path("/sys/class/drm").glob("card*/device/mem_info_*"):
        if f.name.startswith(("mem_info_vram_", "mem_info_gtt_")):
            stats[f.name] = int(f.read_text())
    for path, field in [("/proc/meminfo", "MemAvailable"), ("/proc/self/status", "VmRSS")]:
        for line in Path(path).read_text().splitlines():
            if line.startswith(field + ":"):
                stats[field] = int(line.split()[1]) * 1024
    return stats


def vram():
    if not shutil.which("rocm-smi"):
        return {}
    s = subprocess.run(["rocm-smi", "--showmeminfo", "vram"], capture_output=True, text=True).stdout
    rows = {}
    for line in s.splitlines():
        if "GPU[" in line and "VRAM Total" in line:
            idx = line.split("GPU[")[1].split("]")[0]
            nums = [x for x in line.replace("(B)", "").replace(":", " ").split() if x.isdigit()]
            if nums:
                rows[idx] = int(nums[-1])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--workload", type=Path, default=WORKLOAD)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or (ROOT / "results" / f"hw_{args.tag}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    reqs = [json.loads(l) for l in args.workload.read_text().splitlines() if l.strip()]
    initial = memory_snapshot() if args.tag == "395" else None
    before = vram()
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": "cuda:0"}, low_cpu_mem_usage=True
    ).eval()
    load = time.time() - t0
    loaded = memory_snapshot() if initial else None
    after = vram()
    rows = []
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        w = torch.arange(1000, 1064, dtype=torch.long, device="cuda:0").remainder(model.config.vocab_size).unsqueeze(0)
        o = model(input_ids=w, use_cache=True)
        past = o.past_key_values
        nxt = o.logits[:, -1, :].argmax(-1, keepdim=True)
        for _ in range(4):
            o = model(input_ids=nxt, use_cache=True, past_key_values=past)
            past = o.past_key_values
            nxt = o.logits[:, -1, :].argmax(-1, keepdim=True)
        torch.cuda.synchronize()
        del past, o, nxt, w
    with torch.inference_mode():
        for r in reqs:
            ids = torch.arange(1000, 1000 + r["input_tokens"], dtype=torch.long, device="cuda:0").remainder(model.config.vocab_size).unsqueeze(0)
            torch.cuda.synchronize()
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record()
            o = model(input_ids=ids, use_cache=True)
            past = o.past_key_values
            nxt = o.logits[:, -1, :].argmax(-1, keepdim=True)
            e.record()
            torch.cuda.synchronize()
            ttft = s.elapsed_time(e)
            steps = []
            for _ in range(r["output_tokens_target"] - 1):
                s2, e2 = torch.cuda.Event(True), torch.cuda.Event(True)
                s2.record()
                o = model(input_ids=nxt, use_cache=True, past_key_values=past)
                e2.record()
                torch.cuda.synchronize()
                steps.append(s2.elapsed_time(e2))
                past = o.past_key_values
                nxt = o.logits[:, -1, :].argmax(-1, keepdim=True)
            tpot = statistics.mean(steps)
            rows.append({
                "request_id": r["request_id"],
                "input_tokens": r["input_tokens"],
                "output_tokens": r["output_tokens_target"],
                "ttft_ms": round(ttft, 3),
                "tpot_ms": round(tpot, 3),
                "decode_tok_s": round(1000 / tpot, 2),
                "e2e_ms": round(ttft + sum(steps), 3),
            })
            del past, o, nxt, ids
    res = {
        "model": "Qwen3-1.7B BF16 (eager HF)",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "load_s": round(load, 3),
        "vram_before": before,
        "vram_after_load": after,
        "load_delta_bytes": {k: after.get(k, 0) - before.get(k, 0) for k in after},
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 4),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 4),
        "requests": rows,
        "hardware_validated": True,
        "command": f"HIP_VISIBLE_DEVICES={os.environ.get('HIP_VISIBLE_DEVICES')} python3 {shlex.join(sys.argv)}",
    }
    if initial:
        res["memory_bytes"] = {"before": initial, "loaded": loaded, "end": memory_snapshot()}
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
