#!/usr/bin/env python3
"""E12 选修观察卡：Ascend 910C 纸面校准（预测 → 校准 → 留出验证）。

定位：Ch1–2 闭环在第三平台（非课程硬件池）上的纸面复刻。
- 校准集 = RBA ascend 分支冻结微基准（GEMM 4096³/8192³、STREAM copy/triad），逐条来源见
  microbench-measured.json 与 claims-verification.md；
- 留出 = 同仓库任务级表（NanoChat/LLaVA/Flash-Next/3DGS 的 SOL%）+ 4-Gap 归因；
- 产出 = 校准系数 eta/beta、任务级假设检验、以及 Qwen3 18 点预测底稿
  （未来若 910C 真机可用，该底稿即留出验证集）。

公式实现：自包含复现 msys-simulator 的 Ch1 nominal 计数协议
（hello_mlsys_ch1_nominal_v1；公式源：msys-simulator @ 6729ace，
course_roofline.py::_component/_attention/_point 与 layout.py::layer_parameters），
不 import 模拟器本体——输入全部固定为本目录 JSON，可长期复现。

用法：
    python3 paper-calibration.py [--out-dir results]

输出：
    <out-dir>/paper-calibration-report.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# 计数协议（与 msys-simulator Ch1 nominal v1 一致）
# ---------------------------------------------------------------------------

COUNTING = {
    "bf16_bytes": 2,
    "prefill_attention": "full_square",
    "prefill_lm_head": "omitted",
    "decode_context_includes_current": True,
    "prefill_gemm_activation_bytes_per_layer_hidden": 28.0,
    "decode_gemm_activation_bytes_per_layer_hidden": 0.0,
    "elementwise_flops_per_layer_hidden": 8.0,
    "elementwise_bytes_per_layer_hidden": 4.0,
}

AXES = {"prefill_lengths": [128, 512, 2048], "decode_batch_sizes": [1, 4, 16], "decode_context": 1024}


def linear_params_per_layer(cfg: dict) -> int:
    """Qwen3 dense 单层 linear 参数量（tp=1，无 bias）。

    layout.py::layer_parameters: q_o = 2*h*qdim; k_v = 2*h*kv_heads*head_dim;
    ffn = 3*h*intermediate。
    """
    hidden = cfg["hidden_size"]
    qdim = cfg["num_attention_heads"] * cfg["head_dim"]
    kvdim = cfg["num_key_value_heads"] * cfg["head_dim"]
    return (2 * hidden * qdim + 2 * hidden * kvdim + 3 * hidden * cfg["intermediate_size"])


def component(name: str, flops: float, nbytes: float, peak_tflops: float,
              bw_gbps: float) -> dict:
    """course_roofline.py::_component：t_comp = flops/(peak*1e9) [ms]，
    t_mem = bytes/(bw*1e6) [ms]，t = max。"""
    tc, tm = flops / (peak_tflops * 1e9), nbytes / (bw_gbps * 1e6)
    return {"component": name, "flops": flops, "bytes": nbytes, "ai": flops / nbytes,
            "bound": "compute" if tc >= tm else "memory",
            "t_compute_ms": tc, "t_memory_ms": tm, "t_ms": max(tc, tm)}


def attention(model: dict, phase: str, size: int, context: int, hw: dict) -> dict:
    """course_roofline.py::_attention（full_square / 含当前 token 的 decode 上下文）。"""
    layers, dq = model["num_hidden_layers"], model["num_attention_heads"] * model["head_dim"]
    dkv = model["num_key_value_heads"] * model["head_dim"]
    if phase == "prefill":
        flops, traffic = 4 * layers * dq * size ** 2, 4 * size * (dq + dkv) * layers
    else:
        flops, traffic = 4 * layers * size * context * dq, 4 * layers * size * context * dkv
    return component("attention", flops, traffic, hw["matrix_tflops"], hw["bandwidth_gbps"])


def point(model: dict, phase: str, size: int, hw: dict, eta: float, beta: float) -> dict:
    """course_roofline.py::_point：GEMM + attention + elementwise 三分量；
    校准迁移与 run_calibrated_chapter1 相同：t_compute/=eta, t_memory/=beta
    （注意：elementwise 走 vector 峰值，其 compute 侧被 matrix eta 校准——
    与课程一致的域外假设，报告 notes 中声明）。"""
    cfg = model
    lh = cfg["num_hidden_layers"] * cfg["hidden_size"]
    linear_total = linear_params_per_layer(cfg) * cfg["num_hidden_layers"]
    head = cfg["hidden_size"] * cfg["vocab_size"]
    if phase == "prefill":
        head_used = 0 if COUNTING["prefill_lm_head"] == "omitted" else head
        f_gemm = 2 * (linear_total * size + head_used)
        d_gemm = 2 * (linear_total + head_used) + size * lh * COUNTING[
            "prefill_gemm_activation_bytes_per_layer_hidden"]
        sequence = size
    else:
        f_gemm = 2 * (linear_total + head) * size
        d_gemm = 2 * (linear_total + head) + size * lh * COUNTING[
            "decode_gemm_activation_bytes_per_layer_hidden"]
        sequence = AXES["decode_context"]

    def cal(c: dict) -> dict:
        c = dict(c)
        c["t_compute_ms"], c["t_memory_ms"] = c["t_compute_ms"] / eta, c["t_memory_ms"] / beta
        c["t_ms"] = max(c["t_compute_ms"], c["t_memory_ms"])
        c["bound"] = "compute" if c["t_compute_ms"] >= c["t_memory_ms"] else "memory"
        return c

    nominal = [
        component("gemm", f_gemm, d_gemm, hw["matrix_tflops"], hw["bandwidth_gbps"]),
        attention(model, phase, size, sequence, hw),
        component("elementwise", size * lh * COUNTING["elementwise_flops_per_layer_hidden"],
                  size * lh * COUNTING["elementwise_bytes_per_layer_hidden"],
                  hw["vector_tflops"], hw["bandwidth_gbps"]),
    ]
    calibrated = [cal(c) for c in nominal]

    def pack(cs: list[dict]) -> dict:
        step = math.fsum(c["t_ms"] for c in cs)
        dom = max(cs, key=lambda c: c["t_ms"])["component"]
        tps = (sequence if phase == "prefill" else size) * 1000 / step
        return {"t_step_ms": round(step, 6), "aggregate_tps": round(tps, 3),
                "dominant_component": dom,
                "gemm_bound": cs[0]["bound"], "attention_bound": cs[1]["bound"]}

    return {"phase": phase, "size": size, "sequence": sequence,
            "nominal": pack(nominal), "calibrated": pack(calibrated)}


# ---------------------------------------------------------------------------
# Step 1：纸面规格比值 → 实测比值
# ---------------------------------------------------------------------------

def step1_spec_ratio(hw: dict, mb: dict) -> dict:
    a, h = hw["ascend910c"], hw["h200"]
    rows = []
    for label, spec_a, spec_h, m_a, m_h in (
        ("BF16 GEMM 4096³", a["matrix_tflops"], h["matrix_tflops"],
         mb["microbench"]["gemm_bf16_cube"][0]["achieved_tflops"],
         mb["h200_microbench"]["gemm_bf16"][0]["achieved_tflops"]),
        ("BF16 GEMM 8192³", a["matrix_tflops"], h["matrix_tflops"],
         mb["microbench"]["gemm_bf16_cube"][1]["achieved_tflops"],
         mb["h200_microbench"]["gemm_bf16"][1]["achieved_tflops"]),
        ("HBM STREAM copy", a["bandwidth_gbps"], h["bandwidth_gbps"],
         mb["microbench"]["hbm_stream"][0]["achieved_gbps"],
         mb["h200_microbench"]["hbm_stream"][0]["achieved_gbps"]),
        ("HBM STREAM triad", a["bandwidth_gbps"], h["bandwidth_gbps"],
         mb["microbench"]["hbm_stream"][1]["achieved_gbps"],
         mb["h200_microbench"]["hbm_stream"][1]["achieved_gbps"]),
        ("FP32 矢量峰值", a["vector_tflops"], h["vector_tflops"],
         mb["fp32_vector_peak_910c"]["achieved_tflops"],
         mb["h200_microbench"]["fp32_vector_peak"]["achieved_tflops_gemm"]),
    ):
        spec_ratio = spec_a / spec_h
        meas_ratio = m_a / m_h
        rows.append({"metric": label, "spec_ratio_910c_over_h200": round(spec_ratio, 4),
                     "measured_ratio": round(meas_ratio, 4),
                     "err_pct": round((spec_ratio / meas_ratio - 1) * 100, 1)})
    return {"rows": rows,
            "finding": ("纸面规格比值是一阶近似且方向不定：BF16 GEMM 比值被低估 ~13%（910C Cube 达规格 84.9%，"
                        "H200 仅 73.8%），HBM STREAM copy 比值被高估 ~13%（79.3% vs 89.4%，triad 高估 ~22%），"
                        "FP32 矢量被低估 ~24%（H200 实测口径含 GEMM 路径）。"
                        "平台间比较必须叠加各自平台的达成率（eta/beta）——这就是 Ch2 校准在第三平台上的动机。")}


# ---------------------------------------------------------------------------
# Step 2：纸面校准（课程公式：eta = Σt_nom/Σt_meas，fit 点；beta 同）
# ---------------------------------------------------------------------------

def step2_calibration(hw: dict, mb: dict) -> dict:
    a, h = hw["ascend910c"], hw["h200"]

    def fit(peak: float, bw: float, gemm_points: list[dict], stream_points: list[dict]):
        # 时间加权：t = flops / achieved（GEMM flops = 2·s³；STREAM 按单位流量 1/achieved）
        eta_num, eta_den = 0.0, 0.0
        eta_per, beta_per = {}, {}
        for p, s in ((p, int(p["shape"].split("^")[0])) for p in gemm_points):
            fl = 2 * s ** 3
            t_nom = fl / (peak * 1e12)
            t_meas = fl / (p["achieved_tflops"] * 1e12)
            eta_per[p["shape"]] = round(t_nom / t_meas, 4)
            eta_num += t_nom
            eta_den += t_meas
        for p in stream_points:
            t_nom = 1.0 / bw  # 单位流量时间
            t_meas = 1.0 / p["achieved_gbps"]
            beta_per[p["bench"]] = round(t_nom / t_meas, 4)
        beta_num = sum(1.0 / bw for _ in stream_points)
        beta_den = sum(1.0 / p["achieved_gbps"] for p in stream_points)
        return eta_num / eta_den, beta_num / beta_den, eta_per, beta_per

    eta_a, beta_a, eta_per, beta_per = fit(a["matrix_tflops"], a["bandwidth_gbps"],
                                           mb["microbench"]["gemm_bf16_cube"],
                                           mb["microbench"]["hbm_stream"])
    eta_h, beta_h, eta_per_h, beta_per_h = fit(h["matrix_tflops"], h["bandwidth_gbps"],
                                               mb["h200_microbench"]["gemm_bf16"],
                                               mb["h200_microbench"]["hbm_stream"])
    ridge_a = a["matrix_tflops"] * 1000 / a["bandwidth_gbps"]
    ridge_analysis = mb["empirical_ridge_bf16"]["spec_ridge"]["ascend910c"]
    return {"eta_ascend910c": round(eta_a, 4), "beta_ascend910c": round(beta_a, 4),
            "eta_h200": round(eta_h, 4), "beta_h200": round(beta_h, 4),
            "eta_per_point_ascend": eta_per, "beta_per_point_ascend": beta_per,
            "eta_per_point_h200": eta_per_h, "beta_per_point_h200": beta_per_h,
            "formula": "课程 Ch2 公式：eta = Σt_nominal/Σt_measured（fit 点），beta 同（单位流量）",
            "consistency": {"ridge_from_spec_flop_per_byte": ridge_a,
                            "ridge_declared_in_rba_analysis": ridge_analysis,
                            "match": abs(ridge_a - ridge_analysis) < 1e-6}}


# ---------------------------------------------------------------------------
# Step 3：任务级留出验证（H1：两平台 SOL 接近）
# ---------------------------------------------------------------------------

def step3_task_holdout(mb: dict) -> dict:
    rows = []
    for t in mb["tasks"]["rows"]:
        delta = t["h200"] - t["ascend"]
        applicable = t.get("h1_domain", True)
        rows.append({"task": t["task"], "metric": t["metric"],
                     "sol_h200_pct": t["h200"], "sol_ascend_pct": t["ascend"],
                     "delta_pp": round(delta, 1), "h1_applicable": applicable,
                     "h1_holds": (abs(delta) <= 5.0) if applicable else None,
                     **({"h1_domain_reason": t["h1_domain_reason"]} if not applicable else {}),
                     "detail": t["detail"]})
    gaps = mb["structural_gaps"]["gaps"]
    return {
        "hypothesis": ("H1（博客核心论断 + 本卡校准模型，仅适用于 h1_domain=true 的'同任务、同 agent、"
                       "严格 BF16 LLM/VLM'行）：同一 agent 优化在达到各平台经验 roofline 的比例上接近"
                       "（SOL_910C ≈ SOL_H200，容差 5pp）；若某行失配，差异应能由 4-Gap 结构性因素解释，"
                       "而不是 Roofline 模型本身失效。h1_domain=false 的行（不同精度域/硅片/数据集）"
                       "不参与 H1 判定，仅作背景。"),
        "rows": rows,
        "flash_next_attribution": {
            "finding": ("Flash-Next decode MBU 差 17.9pp（46.0 vs 28.1），H1 失配。"
                        "量级核对：decode 16.54 ms/tok 中 96× 串行 HCCL all_reduce 占 3.2–3.5 ms"
                        "（≈19–21%），叠加闭源 epilogue ~638 GB/step 不可融合流量与 TP=8/EP=8 "
                        "被迫并行配置（64 GB 墙，H200 仅需 TP=4/EP=4），28.1% 落在合理量级。"
                        "结论：这是结构约束（Gap G3+G2）压低 decode 类任务的有效上限，"
                        "不是 Roofline 失效。"),
            "gaps": gaps,
        },
    }


# ---------------------------------------------------------------------------
# Step 4：Qwen3 18 点 × 双平台预测底稿（未来真机留出验证集）
# ---------------------------------------------------------------------------

def step4_qwen3_grid(models: list[dict], hw: dict, cal: dict) -> dict:
    out = {}
    for pid, hw_ in (("ascend910c", hw["ascend910c"]), ("h200", hw["h200"])):
        eta = cal[f"eta_{pid}"]
        beta = cal[f"beta_{pid}"]
        rows = []
        for m in models:
            for phase, sizes in (("prefill", AXES["prefill_lengths"]),
                                 ("decode", AXES["decode_batch_sizes"])):
                for s in sizes:
                    p = point(m, phase, s, hw_, eta, beta)
                    rows.append({"model": m["name"], **p})
        out[pid] = rows
    return {
        "note": ("预测底稿（非测量）：Ch1 同一网格（prefill 128/512/2048，decode B1/4/16 ctx1024，"
                 "BF16、lm_head 省略、full_square attention）。910C 侧用本卡拟合的 eta/beta，"
                 "H200 侧用同一公式自其微基准拟合的 eta/beta，两平台口径一致。"
                 "若 910C 真机可用，本表即 Ch2 式留出验证集。"),
        "domain_transfer_assumptions": [
            "eta 来自大 GEMM 微基准，迁移到全模型 GEMM/Attention 是域外假设（与课程 Ch2 声明一致）",
            "elementwise 的 vector 峰值（11.06 TF/s）被 matrix eta 校准——Cube/Vector 分离架构下该假设最弱，真机验证时优先检查",
            "未建模 HCCL 通信与多卡并行（本底稿为单卡口径；176.7B 类多卡任务需另行建通信模型）",
        ],
        "points": out,
    }


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(HERE / "results"))
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hw = json.loads((HERE / "hardware.json").read_text(encoding="utf-8"))["platforms"]
    mb = json.loads((HERE / "microbench-measured.json").read_text(encoding="utf-8"))
    models = json.loads((HERE / "qwen3-models.json").read_text(encoding="utf-8"))["models"]
    models = [{"name": m["name"], **m["hf_config"]} for m in models]

    cal = step2_calibration(hw, mb)
    report = {
        "schema_version": 1,
        "protocol": "e12_paper_calibration_v1",
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "meta": {
            "card": "E12 跨平台观察：H200 vs 910C（选修观察卡，无课程真机）",
            "formula_source": "msys-simulator @ 6729ace，hello_mlsys_ch1_nominal_v1（course_roofline.py/layout.py，逐条对齐）",
            "data_source": "DAGroup-PKU/ResearchBoost-Agent ascend @ 7b7ce38（转录，无新测量；核对表见 claims-verification.md）",
            "license_note": "RBA 仓库无 license；本实验仅引用 + 链接",
        },
        "step1_spec_ratio": step1_spec_ratio(hw, mb),
        "step2_calibration": cal,
        "step3_task_holdout": step3_task_holdout(mb),
        "step4_qwen3_predictions": step4_qwen3_grid(models, hw, cal),
    }
    dest = out_dir / "paper-calibration-report.json"
    dest.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {dest}")
    c = cal
    print(f"eta(910C)={c['eta_ascend910c']} beta(910C)={c['beta_ascend910c']} "
          f"eta(H200)={c['eta_h200']} beta(H200)={c['beta_h200']} "
          f"ridge_check={c['consistency']['match']}")
    for r in report["step3_task_holdout"]["rows"]:
        flag = "N/A" if r["h1_holds"] is None else ("OK " if r["h1_holds"] else "GAP")
        print(f"[{flag}] {r['task'][:52]:52s} Δ={r['delta_pp']:>6} pp")
    return 0


if __name__ == "__main__":
    sys.exit(main())
