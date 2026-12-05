# E12 · 跨平台观察：H200 vs Ascend 910C（选修观察卡）

选修 Part 3 案例卡 E12 的代码与数据目录。定位：**观察卡**——910C 不在课程硬件池（无真机实操），
"实测"一侧由 RBA 冻结数据代位，闭环形态为"预测 → 纸面校准 → 任务级留出"，即 Ch1–2 在第三平台上的纸面复刻。

## 文件

| 文件 | 说明 |
|---|---|
| `claims-verification.md` | Phase 0 数字核对表：博客/README 声称 → 仓库 trace 背书，逐条 ✅/⚠️ |
| `hardware.json` | 910C 与 H200 硬件卡（纸面规格 + 架构 + 软件栈，逐条来源） |
| `microbench-measured.json` | 冻结测量数据：微基准（校准集）+ 任务级表（留出）+ 4-Gap 归因 |
| `qwen3-models.json` | Qwen3 0.6B/1.7B/4B 几何，逐字固定自 msys-simulator `examples/course/chapter1.plan.json` @ 6729ace |
| `paper-calibration.py` | 纸面校准脚本（自包含，纯标准库；复现 Ch1 nominal 计数协议） |
| `results.md` | 学生侧结果摘要（预测 vs 实测 + 误差归因 + 预测底稿） |
| `results/paper-calibration-report.json` | 脚本完整输出（72 点预测底稿 + 全部中间量） |

## 复现

```bash
cd code/part3-electives/e12-ascend-910c
python3 paper-calibration.py
```

无硬件依赖、无网络依赖。输入全部固定为本目录 JSON，长期可复现。

## 引用与许可

- 博客（内容来源，中英）：
  - 中文：https://ai4ai-for-anything.github.io/blog/ascend-910c/?lang=zh
  - English: https://ai4ai-for-anything.github.io/blog/ascend-910c/
- 代码仓库（数据与 trace 来源）：
  https://github.com/DAGroup-PKU/ResearchBoost-Agent （`ascend` 分支，本卡固定 @ `7b7ce38`）
- **许可声明**：RBA 仓库无 license 文件（GitHub `license: null`，默认保留所有权利）。
  本卡**仅引用 + 链接**其公开数据，不复制其代码与正文；本目录脚本与文档为课程原创。
  若日后需要将 RBA 代码引入课程实验，须先向作者确认许可。
- 公式来源：msys-simulator Ch1 nominal 计数协议（`hello_mlsys_ch1_nominal_v1`，@ 6729ace，
  `course_roofline.py`/`layout.py`）；本脚本自包含复现该协议，未 import 模拟器本体。

## 数据口径

- 910C：`Ascend910_9382`（910C-64G），24 AIC Cube @ 376 TFLOPS BF16 + 48 AIV（192 KB UB），HBM 1,600 GB/s，CANN 8.5.1；
- 对照：H200（143 GB，CUDA 12.8，Torch 2.9.1）；
- 测量条件：严格 BF16/FP32 下限（零量化）；单卡微基准；任务级为 agent 10h 优化口径（Gemini 4 Neon / GLM-5.4）。
