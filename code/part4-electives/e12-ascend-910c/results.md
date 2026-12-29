# E12 · 纸面校准结果（Ascend 910C，观察卡）

> 复现：`python3 paper-calibration.py`（自包含，输入 = 本目录 JSON，输出 = `results/paper-calibration-report.json`）。
> 数据来源：RBA `ascend` @ 7b7ce38 冻结微基准与任务表（转录，无新测量；逐条核对见 `claims-verification.md`）。
> 公式：msys-simulator Ch1 nominal 计数协议（hello_mlsys_ch1_nominal_v1，@ 6729ace 逐条对齐）。
> 定位：Ch1–2 闭环（预测 → 校准 → 留出）在**非课程硬件池**第三平台上的纸面复刻——910C 无真机，测量由 RBA 冻结数据代位。

## Step 1 · 预测：纸面规格比值能否解释实测差距？

预测：910C/H200 各指标比值 ≈ 纸面规格比值。

| 指标 | 规格比值（910C/H200） | 实测比值 | 预测误差 |
|---|---:|---:|---:|
| BF16 GEMM 4096³ | 0.3800 | 0.4369 | **−13.0%** |
| BF16 GEMM 8192³ | 0.3800 | 0.4333 | **−12.3%** |
| HBM STREAM copy | 0.3333 | 0.2958 | **+12.7%** |
| HBM STREAM triad | 0.3333 | 0.2732 | **+22.0%** |
| FP32 矢量峰值 | 0.1651 | 0.2164 | **−23.7%** |

**结论：规格比值是一阶近似且方向不定。** 910C Cube 达规格 84.9% 而 H200 仅 73.8%（GEMM 比值被低估），910C STREAM 仅 79.3% 而 H200 89.4%（带宽比值被高估）——两平台的"达成率"不同且不可由规格推出。这就是为什么 Ch2 的校准系数（eta/beta）必须逐平台从实测拟合。

## Step 2 · 校准：拟合 910C 的 eta/beta

课程 Ch2 公式（eta = Σt_nominal/Σt_measured，仅 fit 点；beta 同，按单位流量）：

| 系数 | 910C | H200（同公式自其微基准） |
|---|---:|---:|
| eta（GEMM：4096³ + 8192³） | **0.7906** | 0.6928 |
| beta（STREAM：copy + triad） | **0.7692** | 0.9023 |

逐点达成率：eta 0.8489（4096³）/ 0.7839（8192³）；beta 0.7934（copy）/ 0.7463（triad）。

**自洽检查**：由规格算出的 BF16 ridge = 376×1000/1600 = **235 FLOP/B**，与 RBA 分析声明的 spec ridge 235 一致 ✅（经验 ridge 242–252，更吃带宽）。

## Step 3 · 留出验证：任务级 SOL%（H1 假设检验）

**H1**（博客核心论断 + 本卡校准模型）：同任务、同 agent、严格 BF16 的 LLM/VLM 任务上，SOL_910C ≈ SOL_H200（容差 5pp）；失配行应由 4-Gap 结构性因素解释。

| 任务 | 指标 | H200 | 910C | Δ | H1 |
|---|---|---:|---:|---:|:--:|
| NanoChat D24（strict BF16） | SOL% | 93.7 | 92.6 | 1.1 pp | ✅ 成立 |
| LLaVA-1.5-7B SFT | SOL% | ~95 | ~91 | 4.0 pp | ✅ 成立 |
| Qwen3.8-Flash-Next 176.7B decode（bs=8） | STREAM MBU% | 46.0 | 28.1 | **17.9 pp** | ❌ 失配 |
| 3DGS 30K（FP32） | FP32 峰值% | 16.4 | 3.88 | 12.5 pp | — 不适用（FP32 图形域 + 硅片差 6.06× + 数据集不同） |

**失配归因（176.7B decode）**：Roofline 校准模型无法单独解释 17.9pp——这是**结构约束**压低了 910C 的有效上限：
1. 64 GB HBM 墙迫使 `TP=8/EP=8`（H200 仅需 TP=4/EP=4）：带宽分母与复制权重翻倍，固定同步/启动延迟不减半；
2. HCCS vs NVLink4：96× 串行 HCCL all_reduce ≈ 3.2–3.5 ms/step，占 decode 16.54 ms/tok 的 **19–21%**（量级核对：46% × (1−0.2) ≈ 37%，再叠加闭源 epilogue 的 ~638 GB/step 不可融合流量 → 28.1% 落在合理量级）；
3. 高 ridge（242–252 FLOP/B）× 512 experts/8 卡细粒度 MoE 切分 + Cube/Vector 物理分离。

**教学点**：校准系数解决"同一 roofline 上跑得多满"；但当硬件把任务**逼进不同的并行配置**（显存墙改 TP/EP）时，Roofline 的分母本身变了——预测失配是信号，不是模型失效。

## Step 4 · 预测底稿：Qwen3 18 点 × 双平台（未来真机留出验证集）

Ch1 同一网格（prefill 128/512/2048；decode B1/4/16，ctx 1024；BF16，lm_head 省略，full_square attention）。910C 用本卡 eta/beta，H200 用同公式自其微基准拟合的 eta/beta。节选（完整 72 行见 report）：

| 模型 | 相位 | 规格 | 910C 名义→校准 (ms) | 910C 校准 tok/s | 主瓶颈 |
|---|---|---:|---:|---:|---|
| Qwen3-0.6B | prefill s=128 | — | 0.6514 → 0.8469 | 151,141 | gemm |
| Qwen3-0.6B | prefill s=2048 | — | 7.5031 → 9.4955 | 215,681 | gemm |
| Qwen3-0.6B | decode b=1 | ctx1024 | 0.8185 → 1.0640 | 939.8 | gemm |
| Qwen3-4B | decode b=1 | ctx1024 | 5.1224 → 6.6594 | 150.2 | gemm |
| Qwen3-4B | decode b=16 | ctx1024 | 6.5415 → 8.5043 | 1,881.4 | gemm |

H200 对照（decode b=16 校准）：0.6B 0.71 ms / 1.7B 1.23 ms / 4B 2.42 ms。

**域外假设声明**（与课程 Ch2 声明一致）：
- eta 来自大 GEMM 微基准，迁移到全模型 GEMM/Attention 是域外假设；
- elementwise 走 11.06 TF/s 的 vector 峰值，但其 compute 侧被 matrix eta 校准——Cube/Vector 分离架构下该假设**最弱**，真机验证时优先检查；
- 本底稿为单卡口径，未建模 HCCL 通信与多卡并行（176.7B 类任务需另行建通信模型）。

**用途**：若 910C 真机可用，本表 54 点（910C）即 Ch2 式留出验证集——先落盘预测，再实测，再算误差。

## 注记（随卡发布）

1. 博客首轮提取的"Prefill 52.3×"未在 RBA 仓库出现（最终 48.9× bs=1；早期 45.32×）——引用前需人工对博客正文，本卡不用此数；
2. "静默回退 1933×"按原语义：修复 `bool.scatter_` 后比 AiCPU 回退版**快** 1933×（回退本身 100×–2000× 慢），见附录 F；
3. CANN 以 8.5.1 为准（skill 卡旧版 8.2.RC1）；
4. RBA 仓库无 license 声明——本卡仅引用 + 链接。
