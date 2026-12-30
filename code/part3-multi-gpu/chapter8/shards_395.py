"""Chapter 6 single-GPU TP/PP shard VRAM measurement on Ryzen AI MAX+ 395 (notebook 04).

Pass an output path to run it on another card, e.g. results/tp_pp_vram_w7900d.json.
"""
import datetime
import json
import sys
import torch
import torch.nn as nn

GIB = 2 ** 30
DTYPE = torch.bfloat16
DEMO_CFG = {"L": 12, "d": 1536, "nq": 16, "nkv": 4, "hd": 96, "inter": 4608, "vocab": 151936, "tie": True}


class QwenBlockShard(nn.Module):
    def __init__(self, c: dict, tp: int = 1, dtype=DTYPE):
        super().__init__()
        d, dq, dkv, inter = c["d"], c["nq"] * c["hd"], c["nkv"] * c["hd"], c["inter"]
        self.q = nn.Linear(d, dq // tp, bias=False, dtype=dtype)
        self.k = nn.Linear(d, dkv // tp, bias=False, dtype=dtype)
        self.v = nn.Linear(d, dkv // tp, bias=False, dtype=dtype)
        self.o = nn.Linear(dq // tp, d, bias=False, dtype=dtype)
        self.gate = nn.Linear(d, inter // tp, bias=False, dtype=dtype)
        self.up = nn.Linear(d, inter // tp, bias=False, dtype=dtype)
        self.down = nn.Linear(inter // tp, d, bias=False, dtype=dtype)


def measure_shard_vram(scheme: str, p: int = 2) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_b = torch.cuda.memory_allocated()
    c = DEMO_CFG
    layers_n = c["L"] if scheme in ("full", "tp") else c["L"] // p
    tp_div = p if scheme == "tp" else 1
    embed = nn.Embedding(c["vocab"], c["d"], dtype=DTYPE, device="cuda:0")
    blocks = nn.ModuleList([QwenBlockShard(c, tp=tp_div, dtype=DTYPE).to("cuda:0") for _ in range(layers_n)])
    torch.cuda.synchronize(0)
    alloc_gib = (torch.cuda.memory_allocated() - base_b) / GIB
    res_gib = torch.cuda.memory_reserved() / GIB
    embed_params = sum(t.numel() for t in embed.parameters())
    layer_params = sum(t.numel() for t in blocks.parameters())
    n_params = embed_params + layer_params
    del embed, blocks
    torch.cuda.empty_cache()
    return {
        "params_m": round(n_params / 1e6, 3),
        "embed_gib": round(embed_params * 2 / GIB, 4),
        "layers_gib": round(layer_params * 2 / GIB, 4),
        "theo_gib": round(n_params * 2 / GIB, 4),
        "alloc_gib": round(alloc_gib, 4),
        "res_gib": round(res_gib, 4),
    }


def main():
    full = measure_shard_vram("full", p=1)
    tp2 = measure_shard_vram("tp", p=2)
    pp2 = measure_shard_vram("pp", p=2)
    res = {
        "measured_at": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "config": DEMO_CFG,
        "schemes": {"full": full, "tp2_single_gpu": tp2, "pp2_single_gpu": pp2},
        "note": "Single-GPU shard weight allocation (notebook 04 Step 1.2); no communication measured",
        "hardware_validated": True,
    }
    out = sys.argv[1] if len(sys.argv) > 1 else "code/part3-multi-gpu/chapter8/results/tp_pp_vram_395.json"
    with open(out, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
