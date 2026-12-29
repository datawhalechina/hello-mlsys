# 910C 案例卡 · 数字核对表（Phase 0 验证门）

- 核对日期：2026-12-01
- 核对对象：`DAGroup-PKU/ResearchBoost-Agent` `ascend` 分支 @ `7b7ce38`（仓库 2026-11-30 仍在更新，活跃维护）
- 方法：对博客/README 声称的每个数字，在仓库内检索 trace 或分析文件背书。✅ = 有背书；⚠️ = 需注明或待核
- **结论：验证门通过**。"预测 → 验证"闭环需要的核心数字（微基准表、任务级 SOL%、4-Gap）全部有 trace 背书；卡片需带 3 条注记 + 1 条 license 声明。

## 一、微基准表（博客 §2.1；Phase 1 纸面校准的数据源）

| 数字 | 声称处 | 仓库背书 | 状态 |
|---|---|---|---|
| BF16 GEMM：910C `319.2 / 294.8 TF/s`（`376` 的 84.9% / 78.4%）；H200 `730.6 / 680.3 TF/s`（`989.5` 的 73.8% / 68.8%）；比值 2.3× | 博客 §2.1 / README | `docs/gpu-vs-npu-analysis.md` L11；`traces/11` L75-76（完整微基准表） | ✅ |
| HBM STREAM：910C `1,269.5 / 1,194.1 GB/s`（Copy/Triad，`1,600` 的 79.3% / 74.6%）；H200 `4,292 / 4,371 GB/s`（`4,800` 的 89.4% / 91.1%）；比值 3.4–3.7× | 博客 §2.1 | `analysis.md` L13；`traces/11`（经验 STREAM `1,268.5 GB/s`） | ✅ |
| FP32 矢量峰值：910C `11.06 TF/s`（48 AIV，ridge `8.71`）；H200 `51.1 / 45.2 TF/s`（`67.0` 纸面）；比值 6.06× | 博客 §2.1 | `analysis.md` L15 | ✅ |
| BF16 经验 ridge：H200 `~158 FLOP/B`；910C `242–252 FLOP/B`（更吃带宽） | 博客 §2.3 | `analysis.md` L14、L33 | ✅ |

## 二、任务级数字（博客 §2.2 + Results 表）

| 数字 | 声称处 | 仓库背书 | 状态 |
|---|---|---|---|
| LLaVA-1.5-7B 8×910C SFT：Neon `6.46× / 56.52% MFU` vs GLM-5.4 `5.99× / 51.90%`（10h） | 博客 §3.1 / README L34 | `analysis.md` §2 L22；`traces/13`；git commit `7b7ce38` 信息 | ✅（4 源一致） |
| LLaVA +完整 skill：`6.84× / 59.25% MFU`（CANN 8.5.1） | README L26 | `analysis.md` §4 L41；`traces/13` L19 | ✅ |
| NanoChat D24：910C `2.18× / 44.60% strict MFU / 92.6% SOL` vs H200 `93.7%` | 博客 §2.2 | README L35；`analysis.md` L21；`traces/09`（`48.64%` model MFU = `92.6%` hw roofline） | ✅ |
| NanoChat GLM-5.4：`1.76× / 36.08%`；纯 PyTorch vs 10 个 Ascend C 差 `+8.52pp` | README L26 | `analysis.md` §3 L28、§4 L42；`traces/13` | ✅ |
| 3DGS 30K（garden，4.18M G）：`203.5×`、`28.10 ms/iter`、`27.512 dB` PSNR、`0.8685` SSIM、`1h 43m` | 博客 §1.2 | README L36；`analysis.md` L24；`traces/08`（`203.46×`） | ✅ |
| Flash-Next 176.7B（TP8/EP8）：bs=8 `3.41× / 483.8 tok/s / 28.1% STREAM`；bs=1 `48.9× / 96.4 tok/s`；`136/136` 逐 token 一致 | 博客 §1.3 / README L38 | `traces/10`（`56.34 → 16.54 ms/tok`，`483.8 / 60.47 tok/s`，136/136 greedy）；README L38 | ✅ |
| **"Prefill 52.3×"** | 博客（首轮提取） | 仓库无 `52.3`；最接近：`traces/02` 早期阶段 `45.32× (L4096)`、最终 `48.9×` | ⚠️ **待核**——博客正文未回查（提取摘要可能误读或为旧值）；卡片引用前需人工对一眼 |
| 256K RL 64×910C：端到端 `2.82×`（`23,408 → 8,299 s`）、Rollout `3.59×`、`7.80M tok`、`0 MB` HBM drift | 博客 TLDR | README L39；`traces/12` L18 | ✅ |
| Flash-QSA 64K：`indexer 1,347.05 GB/s`（经验 STREAM 的 106% / 峰值的 84.2%）、`cos_sim = 1.000000` | 博客 §1.3 | `traces/11` L17；README L37 | ✅ |

## 三、结构性声称（4-Gap + 失败模式）

| 声称 | 声称处 | 仓库背书 | 状态 |
|---|---|---|---|
| 4-Gap：① 中层 DSL 成熟度 ② 闭源 GEMM epilogue 边界 ③ 多卡物理限制 ④ 静默回退 + FP32 硅片定位 | 博客 §2.3 | `docs/gpu-vs-npu-analysis.md` §3 L26-36（四项全有，且带子数据） | ✅ |
| 子数据：`96×` 串行 HCCL all_reduce `3.2–3.5 ms/step`；64 GB 墙 → `TP=8/EP=8`（H200 `TP=4/EP=4`）；prefill chunk `2048` vs `8192`；`MatMulV2`/FIA 闭源 + MC2 不支持（`EZ1001`）→ `~638 GB/step` 不可避免 HBM 流量；512 experts/8 卡细粒度 MoE | — | `analysis.md` §3 L28-35 | ✅（比博客更细，可直接引用并注源） |
| **"静默回退 1933×"** | 博客 §2.3（提取） | `skills/ascend-opt/references/03` L7；`traces/02` L8 | ⚠️ **语义更正**——原文是"修复 `bool.scatter_` 后比 AiCPU 回退版**快 1,933×**"；回退本身是 100×–2000× 慢（例：`2,513 ms/layer` @ 4K QSA）。卡片必须写原语义。 |
| 13 份 trace 含失败死路（MC2 `EZ1001`、`torchair` fwd+bwd grad bug、`chunk_size=128` 精度退化、nilpotent GDN 不稳） | 博客 | `traces/README.md` L1-3 + 全表 | ✅（"含 rejected dead ends"本身是教学素材） |
| Skill 包：`SKILL.md`（31 行路由）+ 6 张按需参考卡，progressive disclosure | 博客 §3 | `skills/ascend-opt/` 六卡齐全 | ✅ |

## 四、环境与版本

| 项 | 值 | 备注 |
|---|---|---|
| 910C 硬件 | `Ascend910_9382`（910C-64G）：24 AIC Cube @ `376 TFLOPS` BF16 + 48 AIV（每核 `192 KB` UB，32B 对齐）、HBM `1,600 GB/s`、`64 GiB` | `SKILL.md` L9-11；`traces/11` 头 |
| H200 对照 | 143 GB、700 W、纸面 `989.5 TF/s` / `4,800 GB/s`、CUDA 12.8、Torch 2.9.1 | `analysis.md` L7 |
| CANN 版本 | **`8.5.1`（最终 runs）** | ⚠️ `SKILL.md` 写 `8.2.RC1`（旧版；早期 trace 如 #01 在 8.2.RC1）。卡片以 8.5.1 为准 |
| PyTorch / torch_npu | `2.6.0`（`SKILL.md` 口径） | 早期口径，卡片引用时注明 |
| 仓库活跃度 | `pushed_at 2026-11-30`；`ascend` 为 feature 分支（默认 main）；~33 MB | 活跃更新 → 博客/仓库数字漂移风险已实际出现（见 52.3× 条） |
| **License** | **无**（GitHub API `license: null`；仓库内无 LICENSE 文件） | ⚠️ 默认保留所有权利。卡片只能**引用 + 链接**，不复制代码与正文；日后若要引入代码需先向作者要 license |

## 五、验证门结论

- **通过**。微基准表（Phase 1 校准数据源）与任务级数字全部有 trace 背书，4-Gap 可在 `analysis.md §3` 取得比博客更完整的版本。
- 卡片必须带的注记：
  1. `52.3×` 待核（引用前人工对博客正文）；
  2. `1933×` 按原语义写（修复后快 1933×，回退本身 100×–2000×）；
  3. CANN 以 `8.5.1` 为准（skill 卡旧版 8.2.RC1）；
  4. license 声明：仓库无 license，仅引用 + 链接。
- Phase 1 可启动：910C 硬件卡 = `{376 TFLOPS BF16, 1,600 GB/s HBM, 64 GiB}`，校准数据 = 第一节，留出 = 第二节任务级。硬件参数经 `DeviceSpec` 数据文件注入（`mlsys_sim/schema.py`），不改模拟器仓库代码。
