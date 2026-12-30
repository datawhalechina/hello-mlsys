#!/usr/bin/env python3
"""Qwen3 单请求端到端基线：PyTorch eager 逐 token 生成，记录 TTFT / TPOT / 加载显存增量。

协议与 results/e2e_qwen1.7b_7900xtx.json 相同：512 token 输入、32 token 输出、BF16、
预热 1 次后计 3 次。显存取 sysfs 的设备级计数器。

  MLSYS_DRM=/sys/class/drm/card3/device python3 e2e_eager.py --out results/e2e_qwen1.7b_w7900d.json
"""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
import transformers

from common import MODEL_17, now_iso


def vram_used():
    return int(Path(os.environ["MLSYS_DRM"], "mem_info_vram_used").read_text())


def pct(values, p):
    data = sorted(values)
    pos = (len(data) - 1) * p / 100
    lo = int(pos)
    hi = min(lo + 1, len(data) - 1)
    return data[lo] + (data[hi] - data[lo]) * (pos - lo)


@torch.no_grad()
def generate(model, ids, output_tokens):
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    token = out.logits[:, -1].argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    first = time.perf_counter()
    cache = out.past_key_values
    for _ in range(output_tokens - 1):
        out = model(input_ids=token, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        token = out.logits[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize()
    end = time.perf_counter()
    return (first - start) * 1000, (end - first) * 1000 / (output_tokens - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_17)
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--output-tokens", type=int, default=32)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    before = vram_used()
    start = time.perf_counter()
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - start
    after = vram_used()

    torch.manual_seed(42)
    ids = torch.randint(0, model.config.vocab_size, (1, args.prompt_tokens), device="cuda")
    generate(model, ids, args.output_tokens)
    ttft, tpot = zip(*(generate(model, ids, args.output_tokens) for _ in range(args.runs)))
    res = {
        "measured_at": now_iso(),
        "model": args.model, "device": "cuda:0", "dtype": "bfloat16",
        "torch": torch.__version__, "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "prompt_tokens": args.prompt_tokens, "output_tokens": args.output_tokens,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "load_s": load_s,
        "vram_before_bytes": before, "vram_after_load_bytes": after,
        "load_vram_delta_bytes": after - before,
        "ttft_ms_runs": ttft, "ttft_ms_p50": pct(ttft, 50), "ttft_ms_p99": pct(ttft, 99),
        "tpot_ms_runs": tpot, "tpot_ms_p50": pct(tpot, 50), "tpot_ms_p99": pct(tpot, 99),
        "decode_tok_s_p50": 1000 / statistics.median(tpot),
        "torch_peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "torch_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "hardware_validated": True,
    }
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
