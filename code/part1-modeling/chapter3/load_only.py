#!/usr/bin/env python3
"""只加载 Qwen3-4B 权重，对账理论体积、torch allocator 和设备级显存（sysfs）。

协议与 results/vllm_controlled_7900xtx.json 相同。
  MLSYS_DRM=/sys/class/drm/card3/device python3 load_only.py --out results/load_only_w7900d.json
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from common import MODEL_4B, now_iso


def vram(key):
    return int(Path(os.environ["MLSYS_DRM"], f"mem_info_vram_{key}").read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    before = vram("used")
    start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(MODEL_4B, dtype=torch.bfloat16).cuda().eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - start
    after = vram("used")
    params = sum(p.numel() for p in model.parameters())
    allocated, reserved = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    overhead = after - before - params * 2
    gib = lambda b: round(b / 2**30, 4)  # noqa: E731
    res = {
        "measured_at": now_iso(),
        "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "model": MODEL_4B, "dtype": "bfloat16", "load_s": round(load_s, 3),
        "parameter_count": params,
        "theoretical_weight_bytes": params * 2, "theoretical_weight_gib": gib(params * 2),
        "vram_total_bytes": vram("total"),
        "vram_used_before_bytes": before, "vram_used_after_bytes": after,
        "vram_delta_bytes": after - before, "vram_delta_gib": gib(after - before),
        "torch_allocated_after_bytes": allocated, "torch_allocated_after_gib": gib(allocated),
        "torch_reserved_after_bytes": reserved, "torch_reserved_after_gib": gib(reserved),
        "driver_and_allocator_overhead_bytes": overhead,
        "driver_and_allocator_overhead_gib": gib(overhead),
        "memory_source": "sysfs mem_info_vram_used (device-wide, same counter as rocm-smi)",
        "hardware_validated": True,
    }
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
