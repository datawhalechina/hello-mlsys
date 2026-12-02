"""第 2 章能耗最小验证：空闲基线 + 一段推理 + 每请求 J（RX 9070 XT）。

方法（energy_meter.py 口径）：
  拓扑    gpu_topology() 自动映射 torch 索引 → BDF → hwmon，落盘进结果
  保活    KeepAlive：0.5 s 一次 256² matmul，SMU 保持"清醒空闲"（~15 W）
  采样    EnergyMeter：sysfs power1_average（µW 归一）每 0.5 s 一次
  空闲窗  10 s 纯保活，idle_w = 样本中位数
  负载    Qwen3-0.6B bf16 顺序 generate 10 请求 × 128 token（固定 prompt / 种子）
  对账    负载窗内每 2 s 一次 rocm-smi --showpower，与 sysfs 序列并排落盘
  读数    gross = ∫P dt（梯形）；net = gross − idle_w × 窗长；per_request = net / 10
运行：
  cd code/part1-modeling/chapter2
  HIP_VISIBLE_DEVICES=1 python3 diag_energy.py
输出：results/energy_9070xt.json（含拓扑映射、样本序列、对账序列，可供跨章对账）
"""
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import MODEL_06, env_block, now_iso, save_json
from energy_meter import gpu_topology, rocm_smi_power_w, start_meter

DEVICE = "cuda:0"          # HIP_VISIBLE_DEVICES=1 后 9070 XT 是索引 0
MODEL = MODEL_06           # Qwen3-0.6B bf16：16 GB 卡上的最小真实推理负载
IDLE_S = 10.0
N_REQ = 10
MAX_NEW = 128
CROSSCHECK_EVERY_S = 2.0
PROMPT = ("请用三句话解释什么是张量并行，然后各用一句话说明它和"
          "数据并行、流水线并行的区别。")


def main():
    torch.manual_seed(42)
    topo = gpu_topology()
    gpu = next((g for g in topo["gpus"] if "9070" in g["name"]), None) \
        or (topo["gpus"][0] if topo["gpus"] else None)
    if gpu is None or not gpu.get("hwmon"):
        raise RuntimeError(f"no 9070 XT with hwmon in topology: {topo}")

    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16) \
                             .to(DEVICE).eval()
    tok = AutoTokenizer.from_pretrained(MODEL)
    inputs = tok(PROMPT, return_tensors="pt").to(DEVICE)

    # warmup：冷启动（图编译 / 缓存 / SMU 唤醒）不进任何窗口
    with torch.inference_mode():
        for _ in range(3):
            model.generate(**inputs, max_new_tokens=16, do_sample=False)
        torch.cuda.synchronize()

    keep, meter = start_meter(gpu, DEVICE)
    try:
        # 空闲窗：只跑 keep-alive
        i0, i1 = meter.mark(), meter.mark()
        time.sleep(IDLE_S)
        i1 = meter.mark()
        idle = meter.idle_w(i0, i1)

        # 负载窗：mark 定界 = 首请求发起前 → 末请求完成后（与 sandbox 口径一致）
        cross = []
        c_t0 = time.monotonic()
        w0 = meter.mark()
        t_wall = time.perf_counter()
        with torch.inference_mode():
            for _ in range(N_REQ):
                model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False)
                torch.cuda.synchronize()
                if time.monotonic() - c_t0 >= CROSSCHECK_EVERY_S:
                    cross.append({"t_off_s": round(time.monotonic() - w0, 2),
                                  "rocm_smi_w": rocm_smi_power_w(gpu["rocm_smi_idx"])})
                    c_t0 = time.monotonic()
        w1 = meter.mark()
        wall_s = time.perf_counter() - t_wall

        gross = meter.energy_j(w0, w1)
        net = (gross - idle * (w1 - w0)) if (gross is not None and idle is not None) else None
        series = [(round(t - w0, 2), round(w, 2)) for t, w in meter.samples if w0 <= t <= w1]
        report = {
            "date": now_iso(),
            "environment": env_block(),
            "config": {"model": MODEL, "dtype": "bfloat16", "n_requests": N_REQ,
                       "max_new_tokens": MAX_NEW, "idle_s": IDLE_S,
                       "sample_period_s": meter.period_s,
                       "prompt": PROMPT, "seed": 42},
            "topology": gpu,
            "idle_w": idle,
            "window_s": round(w1 - w0, 3),
            "wall_s": round(wall_s, 3),
            "gross_j": round(gross, 3) if gross is not None else None,
            "net_j": round(net, 3) if net is not None else None,
            "j_per_request": round(net / N_REQ, 3) if net is not None else None,
            "ms_per_request": round(wall_s * 1000 / N_REQ, 1),
            "sampled": len(series),
            "missed": meter.missed,
            "samples_t_w": series,
            "crosscheck_rocm_smi": cross,
            "note": ("net 已扣 keep-alive 底噪（~15 W）；gross 含底噪与 sysfs 0.5 s 采样"
                     " 的梯形近似误差（<1%）。SMU 休眠期读数失效，空闲窗为“清醒空闲”而非“完全休眠”。"),
        }
        path = save_json("energy_9070xt.json", report)
        print(f"gpu={gpu['name']} ({gpu['bdf']}) hwmon={gpu['hwmon']} "
              f"n_torch={topo['n_torch']} n_sysfs={topo['n_sysfs']}")
        print(f"idle={idle} W  window={report['window_s']} s  wall={report['wall_s']} s")
        print(f"gross={report['gross_j']} J  net={report['net_j']} J  "
              f"per_request={report['j_per_request']} J  ({report['ms_per_request']} ms/req)")
        print(f"sampled={report['sampled']} missed={report['missed']} -> {path}")
    finally:
        meter.stop()
        keep.stop()


if __name__ == "__main__":
    main()
