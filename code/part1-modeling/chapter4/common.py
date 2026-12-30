"""第 4 章共享工具：环境快照、模型结构、名义常数（跨章同 schema）。

与 Ch0 §0.3 协议、Ch2/Ch3 common.py 对齐。本章维度：精度/量化 ——
  显存账 = N_params × bytes/param（随量化方案变）
  decode 时间 = max(FLOPs/(PEAK·η), Bytes/(BW·β))（Ch2 校准 roofline）
三个口径（对账表用）：
  公式口径：ledger（逐组件 × bpw）
  引擎口径：vLLM 启动账本 / llama.cpp 加载日志 / GGUF 文件体积
  设备口径：rocm-smi --showmeminfo vram（宿主侧，含 driver/runtime/一切分配）
"""
import datetime
import json
import os
import re
import subprocess
from pathlib import Path

MODEL_06 = "/mnt/public/models/Qwen3-0.6B"
MODEL_17 = "/mnt/public/models/Qwen3-1.7B"
MODEL_4B = "/mnt/public/models/Qwen3-4B"

RESULTS = Path(__file__).parent / "results"

# --- Ch2 校准常数（来源：code/part1-modeling/chapter2/results/cal_9070xt.json）---
PEAK_TFLOPS = 195.0      # bf16 名义峰值（Ch0/Ch1 冻结，9070 XT）
BW_GBPS = 640.0          # HBM3 名义带宽（Ch0/Ch1 冻结，9070 XT）
ETA = 0.6243             # 计算侧系数（Ch2 §2.3 拟合，GEMM 4096³/5120³ 甜区两点）
BETA = 0.9054            # 访存侧系数（Ch2 §2.3 拟合，LN/Softmax 真流式两点）
RIDGE = PEAK_TFLOPS * 1e3 / BW_GBPS   # ≈304.7（Ch1 冻结口径）

# 7900 XTX（辅助卡，gfx1100）名义常数：GDDR6 384-bit 19.5 Gbps = 960 GB/s，
# bf16 峰值 7900 XTX = 123 TFLOPS（AMD 规格；本章辅助对照用）
PEAK_TFLOPS_7900 = 123.0
BW_GBPS_7900 = 960.0


def now_iso() -> str:
    return datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"


def save_json(name: str, payload: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    p = RESULTS / name
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return p


def model_cfg(path: str) -> dict:
    """从 HF config.json 读结构参数（账本公式的输入；与 Ch3 同口径）。

    本机无 GPU、仅运行账本时，模型目录可能不存在；此时按目录名回退到仓库内
    随章保存的 config.json，同时保留原始 path 供真机实验使用。
    """
    cfg_path = Path(path) / "config.json"
    if not cfg_path.is_file():
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / Path(path).name / "config.json"
    c = json.loads(cfg_path.read_text())
    return {
        "name": Path(path).name,
        "path": path,
        "n_layers": c["num_hidden_layers"],
        "hidden": c["hidden_size"],
        "n_q_heads": c["num_attention_heads"],
        "n_kv_heads": c.get("num_key_value_heads", c["num_attention_heads"]),
        "head_dim": c.get("head_dim", c["hidden_size"] // c["num_attention_heads"]),
        "inter": c["intermediate_size"],
        "vocab": c["vocab_size"],
        "tie_weights": c.get("tie_word_embeddings", False),
    }


def weight_components(c: dict) -> dict:
    """Qwen3 逐组件参数量（与 Ch3 mem_ledger 同口径）。"""
    L, d = c["n_layers"], c["hidden"]
    d_q = c["n_q_heads"] * c["head_dim"]
    d_kv = c["n_kv_heads"] * c["head_dim"]
    per_layer = {
        "q_proj": d * d_q,
        "k_proj": d * d_kv,
        "v_proj": d * d_kv,
        "o_proj": d_q * d,
        "gate_up_down": 3 * d * c["inter"],
        "q_norm": d_q,
        "k_norm": d_kv,
        "layernorms": 2 * d,
    }
    out = {
        "embed_tokens": c["vocab"] * d,
        "per_layer_total": sum(per_layer.values()),
        "n_layers": L,
        "attention_total": L * sum(v for k, v in per_layer.items()
                                   if k in ("q_proj", "k_proj", "v_proj", "o_proj")),
        "mlp_total": L * per_layer["gate_up_down"],
        "norms_total": L * (per_layer["q_norm"] + per_layer["k_norm"] + per_layer["layernorms"]),
        "final_norm": d,
    }
    if not c["tie_weights"]:
        out["lm_head"] = c["vocab"] * d
    out["total"] = (out["embed_tokens"] + L * out["per_layer_total"] + out["final_norm"]
                    + out.get("lm_head", 0))
    return out


def kv_per_token_bytes(c: dict, bytes_elem: float) -> float:
    """每 token KV 字节数：2(K+V) × L × H_kv × D_head × bytes（GQA 口径，Ch3 §3.2）。"""
    return 2 * c["n_layers"] * c["n_kv_heads"] * c["head_dim"] * bytes_elem


def env_block(host: bool = True, gpu_index: int = 1) -> dict:
    """环境与硬件快照（与 Ch2/Ch3 同 schema；宿主侧 rocm-smi，容器侧 amdsmi）。

    gpu_index 指 rocm-smi 的 GPU[i] 序号：本机 0 为 RX 7900 XTX，1 为 RX 9070 XT。
    默认 1 保持主测卡口径；延迟客户端会传入实际采样卡，避免 7900 XTX 结果误标。
    """
    if os.getenv("MLSYS_DEVICE") == "395":
        gpu, gpu_arch, driver = "AMD Radeon 8060S Graphics", "gfx1151", "unknown"
        vram = int(Path("/sys/class/drm/card0/device/mem_info_vram_total").read_text()) / 2**30
    elif os.getenv("MLSYS_DEVICE") == "w7900d":
        gpu, gpu_arch = "AMD Radeon PRO W7900D", {"AMD Radeon PRO W7900D": "gfx1100"}
        driver = Path("/sys/module/amdgpu/version").read_text().strip()
        vram = round(int(Path(os.environ["MLSYS_DRM"], "mem_info_vram_total").read_text()) / 2**30, 2)
    elif host:
        gpu_arch, vram = _host_arch_vram(gpu_index)
        driver = _host_driver()
        gpu = _host_gpu_name(gpu_index)
    else:  # 容器内（无 torch 时兜底）
        gpu, gpu_arch, vram, driver = "container", {}, None, "unknown"
    return {
        "timestamp_utc": now_iso(),
        "python": __import__("sys").version.split()[0],
        "os": __import__("platform").platform(),
        "gpu": gpu,
        "gpu_arch": gpu_arch,
        "vram_gib": vram,
        "driver": driver,
    }


def _rocm_smi_cards() -> tuple[dict, dict, dict]:
    """解析 rocm-smi：返回 {idx: name}、{name: gfx}、{idx: vram_gib}。"""
    out = subprocess.run(["rocm-smi", "--showproductname", "--showmeminfo", "vram"],
                         capture_output=True, text=True, timeout=30).stdout
    names, arch, vram = {}, {}, {}
    for line in out.splitlines():
        m = re.match(r"GPU\[(\d+)\]\s*:\s*(.*)", line)
        if not m:
            continue
        idx, body = int(m.group(1)), m.group(2)
        if "Card Series:" in body:
            names[idx] = body.split("Card Series:")[1].strip()
        elif "GFX Version:" in body and idx in names:
            arch[names[idx]] = body.split("GFX Version:")[1].strip()
        elif "VRAM Total Memory (B):" in body:
            n = re.search(r"VRAM Total Memory \(B\):\s*(\d+)", body)
            if n:
                vram[idx] = round(int(n.group(1)) / 2**30, 2)
    return names, arch, vram


def _host_arch_vram(gpu_index: int = 1):
    _, arch, vram = _rocm_smi_cards()
    return arch, vram.get(gpu_index)


def _host_gpu_name(gpu_index: int = 1) -> str:
    names, _, _ = _rocm_smi_cards()
    return names.get(gpu_index, "unknown")


def _host_gpu1_name() -> str:
    """兼容旧调用：返回主测卡 GPU[1] 的名称。"""
    return _host_gpu_name(1)


def _host_driver() -> str:
    try:
        out = subprocess.run(["rocm-smi", "--showdriverversion"],
                             capture_output=True, text=True, timeout=15).stdout
        m = re.search(r"(\d+\.\d+\.\d+)", out.stdout if hasattr(out, "stdout") else out)
        return m.group(1) if m else "unknown"
    except Exception:
        return "unknown"
