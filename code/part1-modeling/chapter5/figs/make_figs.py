#!/usr/bin/env python3
"""第 5 章配图生成：3 张中文标签 PNG（对应正文 5.3 与 5.4 节）。

数据来源（全部来自 results/comm_ledger.json，与正文数字同源）：
  fig1  results/comm_ledger.json   curves          四档拓扑 Ring-AR 曲线 + 拐点 D*（P=2/4）
  fig2  results/comm_ledger.json   tp_layer_share  TP=2/4 单层通信占比（Qwen3-1.7B）
  fig3  results/comm_ledger.json   nvlink_gain     NVLink 300GB/s 收益区间（P=2）

配色（dataviz 中性浅色板，light 模式，与第 2/3/4 章一致）：
  蓝 #2a78d6 / 橙 #eb6834 / 青 #1baf7a / 红 #e34948；
  文字一律用墨色 token，不写灰色脚注；轴带单位；标题含硬件与口径。

输出（index.md 以相对路径引用）：
  docs/part1-modeling/chapter5/images/fig1-ring-ar-curves.png
  docs/part1-modeling/chapter5/images/fig2-tp-comm-share.png
  docs/part1-modeling/chapter5/images/fig3-nvlink-gain.png

运行：
  cd code/part1-modeling/chapter5
  python3 figs/make_figs.py
（无 GPU 依赖，纯画图；读取只读存档 results/comm_ledger.json。）

字体：Noto Sans CJK SC。figs/fonts/*.otf 因版权考虑不入仓（已 .gitignore）。
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUT_DIR = HERE.parents[3] / "docs" / "part1-modeling" / "chapter5" / "images"

# ---------- 调色板（light，与第 2/3/4 章一致） ----------
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
SURFACE, GRID, BASELINE = "#fcfcfb", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, RED = "#2a78d6", "#eb6834", "#1baf7a", "#e34948"
NEUTRAL = "#d8d7d0"

TOPO_COLOR = {
    "pcie4_x16": BLUE,      # 本机档
    "xgmi_ring": ORANGE,
    "roce100g": RED,
    "nvlink300": AQUA,
}
TOPO_CN = {
    "pcie4_x16": "PCIe 4.0 ×16（25 GB/s）",
    "xgmi_ring": "xGMI 单链（64 GB/s）",
    "roce100g": "100G RoCEv2（11 GB/s）",
    "nvlink300": "NVLink 300（300 GB/s）",
}

# ---------- 中文字体 ----------
FONT_DIR = HERE / "fonts"


def setup_font():
    for p in (FONT_DIR / "NotoSansCJKsc-Regular.otf",
              FONT_DIR / "NotoSansCJKsc-Bold.otf"):
        if p.exists():
            font_manager.fontManager.addfont(str(p))
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 10.5,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def style_ax(ax, title=None, xlabel=None, ylabel=None):
    ax.set_facecolor(SURFACE)
    for s in ax.spines.values():
        s.set_color(BASELINE)
        s.set_linewidth(1.0)
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.tick_params(colors=INK2)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=10)
    if title:
        ax.set_title(title, color=INK, fontsize=11.5, fontweight="bold",
                     loc="left", pad=10)


def _load(name):
    return json.loads((RESULTS / name).read_text())


def fig1_ring_ar_curves(ledger):
    """四档拓扑 Ring-AR 时间曲线（log-log）+ 拐点 D*，左 P=2 / 右 P=4。"""
    curves = ledger["curves"]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.7))
    # Stagger annotation positions per topology so labels never collide
    ann_offsets = {
        "roce100g": (0.12, 3.8, "right"),
        "pcie4_x16": (1.8, 2.4, "left"),
        "xgmi_ring": (0.14, 0.48, "right"),
        "nvlink300": (1.8, 0.55, "left"),
    }
    for ax, p in zip(axes, (2, 4)):
        for name in TOPO_COLOR:
            key = f"{name}_P{p}"
            d = curves[key]
            ks = [pt["msg_kb"] for pt in d["points"]]
            ts = [pt["t_ar_ms"] for pt in d["points"]]
            ax.loglog(ks, ts, color=TOPO_COLOR[name], linewidth=1.8,
                      label=TOPO_CN[name])
            dx = d["crossover_kb"]
            if 1 <= dx <= 1e6:
                tx = 4 * (p - 1) * d["alpha_us"] * 1e-3   # 拐点处总耗时 = 2×启动项
                ax.axvline(dx, color=TOPO_COLOR[name], linewidth=0.8, linestyle=":", alpha=0.65)
                ax.scatter([dx], [tx], color=TOPO_COLOR[name], s=18, zorder=5)
                xm, ym, ha = ann_offsets[name]
                ax.annotate(f"D*={g(dx)}", xy=(dx, tx), xytext=(dx * xm, tx * ym),
                            fontsize=8.0, color=TOPO_COLOR[name], ha=ha, va="center",
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
                            arrowprops=dict(arrowstyle="-", color=TOPO_COLOR[name], lw=0.7, alpha=0.75))
        style_ax(ax, title=f"P={p}：Ring-AllReduce 时间 vs 消息体量",
                 xlabel="消息体量 D（KB）", ylabel="单次耗时 T_AR（ms）")
        ax.set_xlim(0.7, 2e6)
    axes[0].legend(frameon=False, fontsize=8.6, labelcolor=INK2, loc="upper left")
    fig.suptitle("四档参考互联的 Ring-AllReduce 耗时曲线（T = 2(P−1)α + 2·(P−1)/P·D/BW）",
                 color=INK, fontsize=12.0, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    save_fig(fig, "fig1-ring-ar-curves.png")


def g(kb):
    return f"{kb/1024:.2f}MB" if kb >= 1024 else f"{kb:.0f}KB"


def fig2_tp_share(ledger):
    """TP=2/4 单层 Transformer 通信占比（Qwen3-1.7B），100% 平衡线。"""
    t = ledger["tp_layer_share"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    for ax, p in zip(axes, (2, 4)):
        rows = [r for r in t["rows"] if r["tp"] == p]
        toks = [r["tokens"] for r in rows]
        w = 0.19
        x = np.arange(len(toks))
        for i, name in enumerate(TOPO_COLOR):
            vals = [r[name]["comm_share_pct"] for r in rows]
            bars = ax.bar(x + (i - 1.5) * w, vals, w,
                          color=TOPO_COLOR[name], label=TOPO_CN[name],
                          edgecolor="white", linewidth=0.5)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 3, f"{v:.0f}",
                        ha="center", va="bottom", color=INK, fontsize=7.6)
        ax.axhline(100, color=RED, linewidth=1.0, linestyle="--")
        ax.text(len(toks) - 0.45, 105, "100%：通信=计算（盈亏线）",
                color=RED, fontsize=8.8, ha="right")
        ax.set_xticks(x, [f"{v}" for v in toks])
        ax.set_ylim(0, max(max(r[name]["comm_share_pct"] for r in rows
                               for name in TOPO_COLOR) * 1.12, 115))
        style_ax(ax, title=f"TP={p}：单层 fwd 两次 All-Reduce 占计算时间比",
                 xlabel="批内 token 数 B·S", ylabel="通信占比（%）")
    axes[0].legend(frameon=False, fontsize=8.2, labelcolor=INK2, loc="upper left")
    fig.suptitle(f"{t['model']}（hidden={t['hidden']}）：Megatron 口径每层 2 次 AR，"
                 "payload=B·S·D·bf16；计算=32·N·D²/(P·195TFLOPS·0.6243)",
                 color=INK, fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save_fig(fig, "fig2-tp-comm-share.png")


def fig3_nvlink_gain(ledger):
    """NVLink 300GB/s 相对其余三档的加速比（P=2，Ring AR）+ 收益区间。"""
    nv = ledger["nvlink_gain"]
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for name, d in nv["per_topology"].items():
        pts = d["points"]
        ks = [pt["msg_kb"] for pt in pts]
        sp = [pt["speedup"] for pt in pts]
        ax.loglog(ks, sp, color=TOPO_COLOR[name], linewidth=1.8,
                  label=f"{TOPO_CN[name]}：最大 {d['max_speedup']}×")
        ax.scatter([ks[0]], [sp[0]], color=TOPO_COLOR[name], s=18, zorder=5)
        if name == "roce100g":
            xytext = (ks[0] * 1.8, sp[0] * 1.32)
        elif name == "pcie4_x16":
            xytext = (ks[0] * 1.8, sp[0] * 0.72)
        else:
            xytext = (ks[0] * 1.8, sp[0] * 0.78)
        ax.annotate(f"{sp[0]}× @1KB", xy=(ks[0], sp[0]), xytext=xytext,
                    fontsize=8.2, color=TOPO_COLOR[name],
                    arrowprops=dict(arrowstyle="-", color=TOPO_COLOR[name], lw=0.7, alpha=0.7))
    style_ax(ax, title="NVLink 300（300 GB/s, α=1µs）相对其余三档的 P=2 Ring-AR 加速比",
             xlabel="消息体量 D（KB）", ylabel="加速比（×）")
    ax.set_xlim(0.7, 2e6)
    ax.set_ylim(0.72, 36)
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.6,
              labelcolor=INK2, loc="lower right")
    fig.tight_layout()
    save_fig(fig, "fig3-nvlink-gain.png")


# ---------- 保存 + 字节级验证 ----------
GEOM = {}


def save_fig(fig, name):
    out = OUT_DIR / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    md5 = hashlib.md5(out.read_bytes()).hexdigest()
    print(f"  {out}  md5={md5}")
    return out, md5


if __name__ == "__main__":
    setup_font()
    ledger = _load("comm_ledger.json")
    print("figs:")
    fig1_ring_ar_curves(ledger)
    fig2_tp_share(ledger)
    fig3_nvlink_gain(ledger)
    print("done")
