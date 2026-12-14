"""Generate the chapter's comparison from the archived replay summaries."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / name).read_text())


def plot():
    data = read("results/summary.json")["large"]
    keys = read("results/selection.json")["figure"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 410" role="img" aria-labelledby="title">',
        '<title id="title">四张 48 GiB 教学卡，各方案的模拟完成时间和逐卡忙碌率</title>',
        '<rect width="900" height="410" rx="18" fill="#f5f8fb"/>',
        '<g font-family="Noto Sans CJK SC,system-ui,sans-serif" font-size="16" fill="#0b0b0b">',
    ]

    def label(x, y, t, extra=""):
        svg.append(f'<text x="{x}" y="{y}" {extra}>{t}</text>')

    label(24, 39, "方案")
    label(176, 39, "总完成时间（小时）")
    label(550, 39, "各卡忙碌率")
    for i, (name, key) in enumerate(keys.items()):
        row = data[key]
        y = 77 + 59 * i
        label(24, y + 5, name)
        hours = row["makespan_s"] / 3600
        svg.append(
            f'<rect x="176" y="{y - 11}" width="{hours * 31:.2f}" height="22" rx="4" fill="#2a78d6"/>'
        )
        label(186 + hours * 31, y + 5, f"{hours:.2f}")
        x = 550
        for pool, color in [("32B", "#006b61"), ("7B", "#994814")]:
            for u in row[pool]["utilization_pct"]:
                svg.append(
                    f'<rect x="{x}" y="{y - 18}" width="73" height="36" fill="{color}" rx="6"/>'
                )
                label(x + 36, y + 5, f"{u:.1f}%", 'text-anchor="middle" fill="white"')
                x += 81
    label(24, 385, "4 × 48 GiB · 模拟 · 613 次调用 · 全部完成")
    label(550, 385, "绿色  32B 池", 'fill="#006b61"')
    label(715, 385, "棕色  7B 池", 'fill="#994814"')
    svg.append("</g></svg>")
    path = ROOT.parents[2] / "docs/part2-ai-design/chapter9-3/images/placement.svg"
    path.write_text("\n".join(svg) + "\n")


if __name__ == "__main__":
    plot()
