---
title: "第 0 章 协议与纸面演练"
description: "Hello MLSys · 第 0 章 协议与纸面演练 · 教程定位、硬件图谱、统一测量协议、模拟器工具链与能力边界"
---

# 第 0 章 协议与纸面演练

::: danger ⚠️ Alpha内测版本警告
这是早期内部版本，内容还不完整，也可能有错误。欢迎提 Issue 反馈问题或建议。
:::

## 本章导读

> 本章不装环境，不跑训练，也不调 kernel。我们先说清楚四件事。前两件是这本书为谁解决什么问题、你手里有什么硬件和模型。后两件是测量要遵守什么规则才可信，模拟器能做什么、不能做什么。读完并做完本章实验，你会有一份字段完整的纸面实验底稿。后续每一章的真机实验都用它做模板，全书第一条“预测 → 实测 → 校准”闭环也从它开始。

## 教学目标

- 能说明本教程在 AMD Hello 系列中的位置（hello-rocm 入门实践、hello-gpu 计算优化、hello-mlsys 服务平台），以及 MLSys·im 与 mlsys-simulator 两个模拟器的分工，并复述“预测 → 实测 → 校准 → 决策”的学习闭环；
- 能列出目标 AMD 卡的算力、显存带宽、显存容量与互联参数，并注明参数来源，区分**标称值**与**实测有效值**；
- 能执行统一测量协议：token、GB / GiB、延迟和功耗的计数约定，预热、重复次数与方差记录，以及预先划分校准集与留出配置；
- 能说清模拟器能建模什么（性能、显存、排队、通信）、不能建模什么，以及缺项时最小教学分析模型起什么作用；
- 能填写一份字段完整的纸面实验底稿（硬件版本、ROCm 版本、预热次数、重复次数、留出配置），并只用纸笔算一次权重显存和 Roofline。

## 0.1 教程定位与学习路径

### 为什么需要一门 ML Systems

mlsysbook.ai 第 1 章有一句话：“世界正匆忙地建造 AI 系统，但并没有在*工程化*地建造它们（The world is rushing to build AI systems. It is not engineering them.）”意思是，大量 AI 系统是在试错中搭起来的：先跑起来再说，慢了再调。

CMU 15-442/15-642 课程开篇问的也是这件事：**为什么需要 ML Systems？** 因为除了模型效果，一个模型能不能上线、成本多少、尾延迟是否达标，都由系统决定。系统的行为可以用 FLOPs、字节数、带宽和延迟这些物理量来预测，不必全靠试。

预测从本书的第一条定律开始。mlsysbook.ai 称它为 **Iron Law of ML Systems**，它把一步的耗时拆成三项：

```text
T ≈ D / BW  +  O / (R · η)  +  L
     └─数据项─┘  └───计算项───┘  └─开销项─┘
  搬运数据的下界  计算的下界(打折)  调度/启动/通信
```

- **D / BW**：这一步要搬多少字节（权重、KV），除以带宽，就是搬数据的时间下界；
- **O / (R·η)**：这一步要做多少 FLOPs，除以峰值算力，再除以**利用率 η**。η 表示你离硬件极限还有多远；
- **L**：启动 kernel、调度、通信等固定开销。

注意，roofline 引擎不会把前两项相加，实际取的是 `max(数据项, 计算项) + 开销项`。搬数据和做运算同时进行，所以一步至少要花掉较慢那一项的时间（whichever is larger）。

第 1 章会反复用到这个公式。“预测”就是把具体的模型、硬件和配置代进去算，“校准”则是回头检查 η 和 L 猜得对不对。

### 这本书和它的姐妹教程

本书属于 AMD Hello 系列。三个项目可以独立学习，也能用同一个模型串起来实践：在 hello-rocm 中训练、微调和使用模型，在 hello-gpu 中理解并优化计算，在 hello-mlsys 中把模型部署为高效的共享服务。

| 教程 | 回答的问题 | 本书与它的关系 |
| --- | --- | --- |
| **hello-rocm** | AI 入门实践：环境准备、模型推理、训练、微调与 Agent 开发 | 环境安装、模型使用与微调一律引用它，本书不复述 |
| **hello-gpu** | GPU 计算优化：GPU 编程、数据类型、GEMM 与算子优化（kernel 级） | 算子和 kernel 调优由它讲；本书把算子当“黑盒成本”，只关心它的 FLOPs 与字节数 |
| **hello-mlsys（本书）** | **LLM 服务平台：怎样把模型部署成高效的共享服务，怎么知道它有效** | 以 vLLM 为主线，在 AMD 设备上从单机部署走到多机服务，用模拟预测、用真机验证和校准 |

“先预测、再实测”要用到两个模拟器：

| 工具 | 是什么 | 本书怎么用 |
| --- | --- | --- |
| **MLSys·im** | mlsysbook.ai 配套的系统建模方法与参考模拟器（Roofline 等解析公式与硬件参数档案） | **参考模拟器**：本书解析层借它的方法与公式，也用它核对学生的手算 |
| **[mlsys-simulator](https://github.com/eyuansu62/mlsys-simulator)** | 课程自研的确定性 CPU 服务模拟器：请求到达、continuous batching、KV 内存压力、抢占与重算、TP/PP、Prefix Cache、Chunked Prefill、多副本路由 | 本书的主工具（§1.1/§1.4 的 simulate/predict 六元组接口即它）；源码公开在 GitHub |

三本教程各管一段：从零跑起模型、完成训练与微调，看 hello-rocm。想看懂并优化每一次计算，看 hello-gpu。本书讲怎样把模型部署成高效的共享服务，用模拟做预测，用 AMD 真机验证和校准。训练显存优化和集群调度平台不在本书主线。

### 全书的学习闭环：预测 → 实测 → 校准 → 决策

每章都按同一个七步闭环展开。它和“先跑起来再说”不同，**预测必须发生在测量之前，并留下记录**。

```text
定义场景与约束 → 运行模拟器并留存预测 → 选择实测点 → AMD 真机验证
        ↑                                              │
        └────────── 设计决策 ← 留出验证 ← 解释误差与校准 ┘
```

走这个闭环要守四条纪律。后面各章会反复引用，定义只写在这里：

1. **预测先于测量，并留下记录。** 先看了测量值，再“拟合”出来的预测只能叫回拟合（back-fitting），不算预测。
2. **校准集用来拟合，留出集只用来评测。** 用留出结果回头再调参，这组留出集就作废了，必须换新的留出配置。看过答案再填参数，验证就没有意义。
3. **重复不等于泛化。** 同一个配置跑 3 轮，测的是方差，不能宣称“第 1、2 轮校准、第 3 轮验证”。
4. **结论必须带证据等级。** 从低到高是 `mock`（LLM 当模拟器，只走流程）< `simulated`（真 DES 模拟器 + 校准参数）< `measured`（真机）。要得出 `hardware_validated` 的结论，必须有留出集上的真机证据。

### 这本书适合谁，前置要求是什么

**前置要求**：

| 要求 | 说明 |
| --- | --- |
| Python / PyTorch | 能读懂推理服务代码（如 vLLM 的启动参数），不必会写 kernel |
| Linux 命令行 | 会装环境、跑脚本、看日志；熟悉 `git` |
| 英文文档阅读 | ROCm / vLLM 上游文档以英文为准 |
| 基础概率统计 | 理解均值、p99、方差，能看懂“50 个样本的 p99 说明不了什么” |

**读者画像**：

| 如果你…… | 这本书给你…… |
| --- | --- |
| 用 PyTorch 能跑模型，但说不清系统性能从哪来 | 用 FLOPs、字节和带宽解释系统行为的方法 |
| 想进 MLSys / AI Infra 方向 | 与 CMU 15-442 大纲对齐的建模主线 + 可复现的校准实验 |
| 做容量规划、量化选型、框架选型，缺判断依据 | 每章一个可量化的决策：显存账本、误差预算、α-β 通信、SLO 容量 |
| 想以 AMD 设备为主力学习环境 | 9070 XT 为主线的完整真机路径 + W7900D 多卡章节 + Ryzen AI Max+ 395 端侧实测 + 没有设备时的云端与纯 CPU 做法 |

**这本书不做什么**：

- 不是为了反 NVIDIA。这些问题与平台无关，换成 NVIDIA 卡只是换参数，方法不变；
- 不是 kernel 调优手册，那是 hello-gpu 的内容；
- 不承诺“一次预测精确到 ±5%”。本书的目标是量级可信、误差经过校准、决策有证据，精度来自校准。

### 学习路线图

本书分成单机部署、服务评测、单机优化、多机服务、进阶协同五个模块，**章节顺序就是推荐的学习顺序**。第 0–2 章是性能分析基础，后面各章都会用到。下表列出现有章节和所属模块：

| 部分 | 章节 | 你会完成什么 | 所属模块 |
| --- | --- | --- | --- |
| **Part 0** | 第 0 章（本章） | 填出一份字段完整的纸面实验底稿（含纯纸面手算） | 性能分析基础 |
| **Part 1** 建模与校准：一张卡能跑多快、占多少显存？ | 第 1 章 | Roofline 预测：预填充 / 解码宏观拆解、瓶颈判定与时间量级 | 性能分析基础 |
| | 第 2 章 | 第一次真机校准：拟合 η_compute、η_mem、T_launch，留出集验证 | 性能分析基础 |
| | 第 3 章 | 显存账本：权重 + KV 缓存，容量上限与并发上限 | 单机优化 |
| | 第 4 章 | 量化误差预算：位宽、显存 / 速度 / 质量折中 | 单机优化 |
| **Part 2** 单机服务：请求多了会怎样，框架怎么选？ | 第 5 章 | 服务排队：连续批处理、SLO 容量边界与压测规程 | 服务评测 |
| | 第 6 章 | 框架取舍：vLLM 与 llama.cpp 等的系统级对比 | 单机优化 |
| | 第 6.1 章 | 实战：端侧部署助手 | 单机优化 |
| | 第 6.2 章 | 实战：单机服务满足 SLO | 单机优化 |
| **Part 3** 多卡协同：怎么拆模型，通信要付出多少代价？ | 第 7 章 | 通信建模：α-β 模型，PCIe / 链路带宽实测 | 进阶协同 |
| | 第 8 章 | 模型并行：DP / TP / PP 的显存与通信代价 | 进阶协同 |
| | 第 8.1 章 | 实战：W7900D 多卡集群设计 | 进阶协同 |
| **Part 4** | 选读与案例库 | KV 搬运 vs 重算等专题 + 案例卡 | 选读 |
| **附录 A–F** | 硬件卡 / 模型卡 / 术语 / 参考 / 社区 / 排错 | 全书查询手册 | —— |

## 0.2 AMD GPU 硬件图谱

### 教学档位 T1–T4

本书把实验用到的硬件分成四个档位，另加端侧设备。没有对应的硬件，也能完成各章的模拟器部分。

| 档位 | 硬件 | 角色 | 参数与使用方式 |
| --- | --- | --- | --- |
| **T1** | RX 9070 XT 16 GB（单卡） | 主线真机：Part 1、Part 2 实验 | 官方参数见下表 |
| 辅助 | RX 7900 XTX 24 GB（RDNA 3，960 GB/s） | 辅助测量：第 4 章留出验证、第 7 章 PCIe 实测 | 实验时记录参数 |
| **T2** | W7900D 48 GB（单卡） | T1 装不下或需更大显存的场景 | 官方参数见下表；ROCm 10.2.0 起官方支持；[单卡实测记录](https://github.com/datawhalechina/hello-mlsys/blob/main/scripts/w7900d/README.md)（ROCm 10.1.0）；手边没有卡，可以用 [AMD Radeon Cloud](https://datawhalechina.github.io/hello-rocm/zh/cloud/amd-radeon-cloud) |
| **T3** | W7900D 48 GB 多卡（≥4 卡） | 第 8.1 章：32B + 7B 级 deep-research 负载的集群设计 | 官方参数见下表；需要自备多卡机器 |
| 端侧 | Ryzen AI Max+ 395（CPU / GPU 共享统一内存） | 端侧部署与资源受限场景（第 6.1 章） | 官方参数见下表；手边没有设备，可以用 [AUP Learning Cloud](https://datawhalechina.github.io/hello-rocm/zh/cloud/aup-learning-cloud) |
| **T4** | 无 GPU / 云端 | 替代路径：纯 CPU 预测（第 1–8 章的预测部分均可完成）或云端 ROCm 环境 | 见本节末尾的“没有设备怎么办” |
| 观察卡 | Ascend 910C 64 GB（第三平台） | 选修 E12 跨平台纸面校准（**无真机**，RBA 冻结数据代替实测） | 参数转录自 RBA，见 Part 4 E12 与附录 A |

### 为什么选 AMD

理由和 hello-gpu 一致，这里只说结论：

- **消费级卡买得起**：9070 XT 是学生和小型实验室真能买到的卡，做真机校准不依赖机房；
- **生态年轻也有好处**：文档有缺口，工具链有差异，你就得去查一手资料，而这正是 MLSys 要练的能力；
- **问题与平台无关**：Roofline、显存账本、α-β 通信在 NVIDIA 上同样成立，换卡只换参数表；
- **消费卡没有数据中心互联**：9070 XT 多卡只能走 PCIe，所以第 7 章的“通信吃掉多少并行收益”会很具体。在 PCIe 上做 TP 代价很高，你必须做真实的取舍。

### RX 9070 XT（T1）关键参数

下表数字全部来自 **AMD 官方产品页**，来源列可以点击核对。标着“推导”的是本教程为教学做的换算，不是 AMD 给的数。标称值只用于第 1 章的预测，真机有效值以第 2 章的校准为准。

| 参数 | 标称值 | 来源 / 备注 |
| --- | --- | --- |
| 架构 | RDNA 4（Navi 48，gfx1201），64 CU / 4096 SP | [AMD 官方页](https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9070xt.html) |
| 加速频率 | ≤ 2970 MHz（游戏频率 2400 MHz） | AMD 官方页 |
| FP32 向量峰值 | 48.7 TFLOPS | AMD 官方页 |
| FP16 矩阵峰值 | 195 TFLOPS（矩阵指令路径） | AMD 官方页 |
| FP8 / INT8 矩阵 | 389 TFLOPs / 389 TOPs | AMD 官方页 |
| 显存 | 16 GB GDDR6，256-bit，20 Gbps | AMD 官方页 |
| 显存带宽 | 640 GB/s（256-bit × 20 Gbps 标称） | 由上式推导；**实测见第 2 章** |
| 主机互联 | PCIe 5.0 x16 | AMD 官方页 |
| 板卡功耗 | 304 W | AMD 官方页 |
| ROCm / 驱动版本 | 实验时记录（`rocminfo`、`rocm-smi`） | 每次真机实验先做环境快照再运行 |

有了算力和带宽，就能算出**教学用的拐点**（ridge point；推导值，第 1 章 Roofline 图的纵轴交点）：

- FP16 矩阵路径：195e12 / 640e9 ≈ **305 FLOP/byte**
- FP32 向量路径：48.7e12 / 640e9 ≈ **76 FLOP/byte**

AI 高于拐点是计算受限（compute-bound），低于拐点是访存受限（memory-bound）。注意这里用的是标称带宽。第 2 章拟合出有效带宽后，拐点会移动，这是“预测 → 校准”第一次带来看得见的变化。

### W7900D（T2 / T3）

| 参数 | 值 | 来源 / 备注 |
| --- | --- | --- |
| 架构 | RDNA 3（gfx1100），Radeon PRO 工作站卡 | [AMD 官方页（中文站）](https://www.amd.com/zh-cn/products/graphics/workstations/radeon-pro/w7900d.html) |
| 显存 | 48 GB GDDR6 ECC，384-bit | AMD 官方页 |
| 显存带宽 | 864 GB/s | AMD 官方页 |
| FP16 矩阵峰值 / FP32 峰值 | 106 TFLOPS / 53 TFLOPS | AMD 官方页 |
| 板卡功耗 | 295 W | AMD 官方页 |
| 软件支持 | ROCm 10.2.0 起列入官方支持；更早的 ROCm 版本未列出此卡 | [ROCm 兼容性矩阵](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html) |
| 集群规模 / 互联拓扑 | ≥ 4 卡；拓扑与链路实验时记录 | 第 8.1 章场景定义 |

教学用的拐点（推导值）：FP16 矩阵路径 106e12 / 864e9 ≈ **123 FLOP/byte**。

### Ryzen AI Max+ 395（端侧）

| 参数 | 值 | 来源 / 备注 |
| --- | --- | --- |
| GPU | Radeon 8060S，40 CU（gfx1151） | [AMD 官方页](https://www.amd.com/en/products/processors/laptop/ryzen/ai-300-series/amd-ryzen-ai-max-plus-395.html) |
| 内存 | 最高 128 GB LPDDR5x-8000，256-bit，CPU / GPU 共享统一内存 | AMD 官方页 |
| 内存带宽 | ≈ 256 GB/s（256-bit × 8000 MT/s） | 由上式推导；AMD 博客给出同一数值 |
| GPU 可用内存 | Windows：可变显存（VGM）最高 96 GB（128 GB 机型）；Linux：默认约为系统内存的 50%，可调高 | AMD 博客；[ROCm 系统优化文档](https://rocm.docs.amd.com/en/latest/reference/system-optimization/rdna3-5.html) |

统一内存由 CPU 和 GPU 共享，估算设备容量时，不能把两者可见的空间重复相加。

端侧设备的特点是**容量大、带宽低**。它放得下 16 GB 显卡放不下的模型，但解码每步都要读一遍权重，速度受 ≈256 GB/s 限制，比 RX 9070 XT 的 640 GB/s 慢得多。第 6.1 章做端侧选型，权衡的就是这一点。

下表用 Ryzen AI Max+ 395 上的例子把各章串起来。读表时，先想想每一行改变了什么条件，再看它影响了哪个指标。

| 章节 | 395 实测结果 | 可以看出什么？ |
| --- | --- | --- |
| 1 算子性能 | 4096³ 矩阵乘法达到 37.11 TFLOPS（BF16） | 这个数值描述特定规模下的计算速度，不能直接预测模型生成速度。 |
| 2 性能预测 | 校准后，三种留出算子的预测误差均不超过 5.2%，但在序列长度为 512 的注意力算子上，实际耗时约为预测的 3.5 倍。 | 在简单算子上校准后，还要用复杂算子检验预测。 |
| 3 内存占用 | 1.7B 模型的 BF16 权重约占 3.20 GiB，框架实际分配 3.21 GiB，预留 4.33 GiB。 | 预留空间里也有暂未使用的部分。 |
| 4 量化 | 从 F16 换到 Q4_K_M，解码速度从 25.8 升至 68.0 tok/s，困惑度从 13.35 升至 13.64。 | 生成更快了，但在同一段评测文本上，模型预测下一个词的能力略有下降。 |
| 5 并发 | 并发从 8 增至 64，吞吐从 179 升至 645 tok/s，首 token 延迟的 P99 从 0.52 升至 4.07 秒。 | 系统每秒生成更多 token，等待最久的用户却要更晚才能看到回答。 |
| 6 推理引擎 | 并发为 8 时，vLLM 和 llama.cpp 的首 token 延迟 P99 分别为 0.52 和 0.95 秒。 | 如果目标是 0.8 秒以内，这组测试中只有 vLLM 达标。 |
| 6.1 端侧选型 | 1.7B 模型的输入从 48 增至 4096 token，首 token 延迟从 38 增至 784 毫秒。 | 只用短问题测试，会低估长文问答的等待时间。 |
| 6.2 突发请求 | 12 条请求全部完成，首 token 延迟 P99 约为 4.3 秒。 | 即使所有请求都能完成，仍可能超过 2 秒的服务目标。 |
| 8 模型分片 | 完整模型占用 1.06 GiB，张量并行和流水线并行各分两份后，单份分别占用 0.74 和 0.75 GiB。 | 分片后仍有重复开销。单卡测得的占用量无法说明多卡加速比。 |

### 推理框架支持（截至 2026 年 12 月）

同一个框架在不同 AMD 设备上的支持程度差别很大，选型前先核对官方文档：

| 框架 | RX 9070 XT / RX 7900 XTX / W7900D | Ryzen AI Max+ 395 | 本书用法 |
| --- | --- | --- | --- |
| **vLLM** | ✅ 官方支持（Linux；W7900D 按 gfx1100 覆盖） | ✅ 官方支持（Linux，需 ROCm ≥ 7.0.2） | 主线框架 |
| **llama.cpp**（`llama-server`） | ✅ 官方提供 ROCm 与 Vulkan 构建 | ✅ 官方提供 ROCm 与 Vulkan 构建 | 对照实验与端侧部署 |
| **SGLang** | ⚠️ 可用 AMD 提供的镜像，需关闭 AITER，部分 MoE 模型可能无法运行；支持列表有 RX 9070 XT、RX 7900 XTX，没有单列 W7900D；上游主分支还不支持 | ⚠️ 上游文档有专门说明，使用带 `gfx1151` 标签的每日构建镜像；AMD 的 SGLang 支持列表还没有这款芯片 | 选读，见第 6 章框架对比 |

AITER 是 AMD 面向 Instinct 数据中心显卡的加速库，AMD 的 SGLang 镜像默认开启它。在 Radeon 上启动前，要先设置 `SGLANG_USE_AITER=false` 和 `SGLANG_ROCM_FUSED_DECODE_MLA=false`。

**Radeon 多卡张量并行**：vLLM 在 Radeon 上走 RCCL，官方文档没有给出多卡支持说明，社区有 TP=2 启动失败的公开问题，第 7 章本机双卡 RCCL 也没有跑通。本书涉及 Radeon 多卡的结论一律以实测为准，并注明是“行为验证”还是“性能验证”。

来源：[vLLM 安装文档（ROCm）](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/)、[llama.cpp 构建文档](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)、[SGLang AMD GPU 文档](https://docs.sglang.io/docs/hardware-platforms/amd_gpu.md)、[AMD ROCm 上的 SGLang](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/sglang.html)、[SGLang issue #46900](https://github.com/sgl-project/sglang/issues/46900)、[vLLM issue #38587](https://github.com/vllm-project/vllm/issues/38587)。

### 模型档位

全书主线使用 Qwen3 系列。完整架构参数以各模型 Hugging Face 的 `config.json` 为准：

| 模型 | 架构要点（HF config） | 用在哪 | 为什么 |
| --- | --- | --- | --- |
| **Qwen3-0.6B** | 28 层，hidden 1024，16 q-heads / 8 kv-heads，head_dim 128，embedding 与 LM head 共享 | 第 1/2 章建模与校准 | 最小、最快，profile 友好，校准集首选 |
| **Qwen3-1.7B** | 28 层，hidden 2048，16 / 8 heads，inter 6144 | 第 2 章 kernel 归因（认知用途）、第 4/5/7 章对比 | 中档，暴露更多算子结构 |
| **Qwen3-4B** | 36 层，hidden 2560，32 / 8 heads，inter 9728 | 第 5/6 章服务负载 | 16 GB 显存下最直观的主力档位 |
| Qwen3-8B / Qwen3-32B | —— | 第 8 章并行切分、第 8.1 章集群（7B–8B 级与 32B 两档） | 32B 单卡装不下，必须决定怎么切分 |

::: tip 命名约定
模型名统一使用 Hugging Face 仓库 ID：`Qwen/Qwen3-0.6B` / `Qwen/Qwen3-1.7B` / `Qwen/Qwen3-4B`（0.6B 为 0.59 B 参数）。引用实验脚本与模型卡时以仓库 ID 为准。
:::

### 真机验证命令与环境快照

每次真机实验都**先记录环境，再运行**。最小快照如下，写入底稿的 `environment` 字段：

```bash
rocm-smi --showproductname --showmeminfo vram   # 卡型、显存总量
rocminfo                                        # 驱动 / ROCm 版本、GPU 型号
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
vllm --version                                  # 若使用 vLLM
```

还有一条规则：**配置不可用时，不要悄悄改配置**。标注 `unsupported`，保留报错与版本号。软件版本和 ROCm 版本都是误差的可能来源，第 2 章归因时要用。

### 没有设备怎么办（T4）

| 你的情况 | 可以怎么做 |
| --- | --- |
| 没有 GPU，只想先学方法 | 第 1 章（Roofline 预测）与第 3 章（显存账本）**只用 CPU 就能完成**，其余各章也可以先做预测部分 |
| 想用 W7900D 做单卡实验 | 在 AMD Radeon Cloud 上开一个 GPU 实例，底层显卡主要是 W7900D |
| 想做 W7900D 多卡实验（第 8.1 章） | Radeon Cloud 的常规规格是单卡。没有多卡机器时，用上面的 W7900D 标称参数跑模拟器 |
| 想在 Ryzen AI Max+ 395 上做端侧实验 | 用 AUP Learning Cloud，在浏览器里登录使用 |

两个云平台的用法在 hello-rocm 里有完整说明，本书不重复：

| 平台 | 设备 | 使用说明 |
| --- | --- | --- |
| **AMD Radeon Cloud**（云算力） | 主要是 Radeon PRO W7900D | [使用指南](https://datawhalechina.github.io/hello-rocm/zh/cloud/amd-radeon-cloud) · [注册与积分兑换](https://datawhalechina.github.io/hello-rocm/zh/cloud/radeon-compute-credits) · [启动容器、Notebook 与 SSH](https://datawhalechina.github.io/hello-rocm/zh/cloud/radeon-containers) · [作品集](https://datawhalechina.github.io/hello-rocm/zh/cloud/radeon-templates) · [Token Factory 在线模型](https://datawhalechina.github.io/hello-rocm/zh/cloud/radeon-token-factory) |
| **AUP Learning Cloud**（端侧算力） | Ryzen AI Max+ 395、Ryzen AI 9 HX 370 | [使用指南](https://datawhalechina.github.io/hello-rocm/zh/cloud/aup-learning-cloud) |

在云端做实验，测量协议不变。开机后先用上面的命令确认显卡型号和 ROCm 版本，再如实写进底稿，不同型号的数据不能混用。Token Factory 只提供在线模型接口，看不到服务用的硬件和框架配置，所以不能代替本书的真机测量。

## 0.3 统一测量协议

### 为什么需要协议

性能工作里，假优化的最大来源不是算法，而是**测量方式**：真的更快了，还是只是换了量法？常见的有三种：

- **单位混用**：16 GB 写成 16000 MB 或 15.26 GiB，显存账本就对不上；
- **没有预热**：第一条请求要承担冷启动、缓存未命中和 JIT 编译的成本，TTFT 会偏差一个数量级；
- **先看答案再拟合**：在测量集上拟合参数，再自称“验证”，那叫回拟合。

有了协议，任何一章、任何人、任何时候的测量结果才可以互相比较。本节就是全书统一的测量协议，每章都必须遵守。

### 单位口径

| 项 | 约定 |
| --- | --- |
| token 数 | 按实际 tokenizer + chat template 计算（含 system prompt 与模板），分别记录“原始输入长度”与“完整输入 token 数” |
| 容量（显存等） | 二进制 **GiB**（2³⁰ 字节），与 `rocm-smi`（MiB ÷ 1024）、PyTorch 分配报告对齐 |
| 带宽 / 互联速率 | 十进制 **GB/s**（10⁹ B/s），与标称规格一致 |
| 首次出现 | 必须同时标注单位；同一实验内禁止混用（“权重 1.19 GB”与“KV 112 KiB/token”可以并存，因为都标了单位，但同一列必须统一） |
| 延迟 | ms；TTFT 从客户端提交时刻起算（含网络 + 排队）；TPOT = (末段到达 − 首段到达)/(N−1)，仅 N>1 且正常完成时报告，标注为客户端估计 |
| 功耗 | W（板卡级），记录采样间隔；**降频（throttling）要当作误差来源记下来**，不能当噪音 |
| 可复现性 | 随机种子、软件版本、拓扑必须记录在底稿 |

### 四种身份标识

每条测量记录由四个 ID 唯一确定：

| ID | 含义 | 不变量 |
| --- | --- | --- |
| `trace_id` | 请求内容 / 顺序 / tokenizer / 模板 / 生成目标的不可变指纹 | 换了任何一个 → 新 trace |
| `config_id` | 模型 / 设备 / 版本 / 引擎参数 / 并发 / 开关的组合指纹 | 底稿 `scenario + environment` 的指纹 |
| `run_id` | 一次完整重放（30 预热 + 150 测量） | 重跑不覆盖，新 run 新 ID |
| `request_id` | trace 内稳定的请求序号 | 预热与测量段分开标注 |

预测记录还要带上 `prediction_id`、模拟器版本和校准版本，并与 `config_id` 绑定。这样，**预测和测量靠 `config_id` 对齐，再用时间戳判断“预测先于测量”**。

### 负载（workload）定义

§0.4 的六元组以 `simulate(workload, …)` 打头，四种身份标识里也已经有 `trace_id`。但 `workload`（trace）到底是什么，必须先定下来，否则每章不知道该给模拟器输入什么。

**一个负载 = 一组请求 + 它们的到达方式**，整体用 `trace_id` 作指纹。请求内容、顺序、tokenizer、模板、生成目标，换任何一项都是新 trace。全书只用两种形式：

| 形式 | 到达方式 | 由什么刻画 | 本书用在哪 |
| --- | --- | --- | --- |
| **离线 batch（定形扫描）** | 请求一次性给定，无到达时间；固定并发池（闭环） | **轴**：prefill 输入长度 S（b=1）、decode batch 大小 B + 平均 ctx | 第 1、2 章的 Roofline 与校准实验 |
| **在线到达（开环 trace）** | 每条请求带到达时间戳，到达独立于完成 | **分布**：到达间隔、输入 token 长度、输出目标长度（三个分布） | 第 5 章 DES（容量拐点 / SLO） |

使用时有两条纪律：

- **trace 的最小格式**（逐条请求）：`request_id`（trace 内稳定序号）、到达时间（在线给 / 离线无）、prompt token 序列、目标输出长度、（可选）system prompt 与 chat template 字段。离线 batch 没有到达时间，换成一根扫描轴（S 或 B）。这时我们问的不是“第 k 条请求几点到”，而是“沿这根轴扫过去，性能怎么变”。
- **闭环和开环**：固定并发池是**闭环**，实际到达由完成时间决定（见“预热、重复与方差”节的补位规则）。离线 batch 天然是闭环。**开环**排队需要独立的到达 trace。模拟器必须执行相同的补位（refill）规则，否则“预测 vs 实测”差的是协议，而不是系统。

`S∈{128,512,2048}`、`B∈{1,4,16}`、`ctx=1024` 这组具体取值，到第 1 章 §1.4 第一次用到这些轴时再说明理由。**在线到达**形式（到达间隔分布 + 输入/输出长度分布 → 容量拐点）是第 5 章 DES 的输入，到第 5 章再展开。

### 预热、重复与方差

- **10 条预热 + 50 条测量**，整条 trace 完整重放 **3 轮**（每配置 = 30 预热 + 150 测量）；
- 预热单独记账，不计入测量。每轮开始时恢复到相同的初始状态（重启服务，或显式声明 KV / 缓存状态）；
- 报告样本数、失败数、超时数；
- **50 条请求的 p99 接近最慢的那条，不能当作稳定的尾延迟，也不能用来得出 SLO 容量的结论**。要报 p99，必须另给样本预算；
- 单请求超时 180 s，整轮预算 900 s。失败轮要保留，重跑用新 `run_id`，**不得覆盖原始记录**；
- 固定并发池是**闭环**（closed-loop），实际到达时间取决于完成时间。模拟器必须执行相同的补位（refill）规则，否则“预测 vs 实测”差的是协议，而不是系统。想测开环排队，需要独立的开环 trace。

### 校准集与留出集

- 测量**之前**就要冻结场景、候选矩阵、预测指标、参数来源和校准 / 留出清单，全部写进底稿；
- **校准集用于拟合，留出集只用于评测**。用留出结果回头再调参，这组留出集就作废，必须换新的留出配置；
- 同一配置跑 3 轮测的是**方差**，不得宣称“第 1、2 轮校准、第 3 轮验证”；
- 模拟器超出外推域时，默认停住并标注（`unsupported` / `out_of_domain`），不编造置信区间。

### 四个入口：predict / measure / compare / calibrate

全书实验共用四类入口，对应 `code/` 下的脚本：

```text
predict   模型 + 配置 → 预测指标（测前留存，带 prediction_id 与时间戳）
measure   真机 / 模拟器后端 → 逐请求 + 系统指标（带 run_id）
compare   预测 vs 实测 → 误差 + 归因 + 结论（证据等级由两侧最高者决定）
calibrate 校准集实测 → 新的参数版本（η_compute / η_mem / T_launch，必须过留出集）
```

本节统一了测量怎么做，下一节讲预测用什么工具。两者的结果都写进 0.5 的底稿。

## 0.4 模拟器工具链与能力边界

### 预测从哪来：三层结构

本书的模拟器是 [mlsys-simulator](https://github.com/eyuansu62/mlsys-simulator)，系统规范见其仓库文档。它的预测由公式算出，不是写死几个固定数字，一共分三层：

```text
┌─ 校准层：标称值 → 真机有效值（η_compute / η_mem / T_launch），带版本与适用域
├─ DES 层：请求到达 / 准入 / batch 组织 / KV 占用 / 排队 / 多副本
│          状态机；只感知 prefill 步与 decode 步，时间由解析层给出
└─ 解析层：一步 = 宏观组件分解（GEMM 类 / Attention 类 / Element-wise 类）
           每组件：工作量(FLOPs, 字节) → Roofline → 时间
           t_step = Σ max(T_compute, T_memory) + T_fixed   ← Iron Law 实例
```

- **解析层**回答“一步要多久”。它把工作量分成三类。GEMM 类在预填充（prefill）时随输入 token 数增长，是 O(S)；在小批解码（decode）时要读一遍全部权重，天然访存受限。Attention 类在预填充时是 O(S²)，在解码时要读全部 KV。Element-wise 类（RMSNorm / RoPE / 激活）按带宽下限计；
- **DES 层**回答“一条请求从提交到完成要多久”。它调用解析层的 `predict_prefill(batch_tokens, …)` / `predict_decode_step(batch_size, context_lengths, …)` 获取每步耗时，**不下探到 kernel 级**；
- **校准层**回答“标称值和真机差多少”。第 2 章在两个固定阶段（定长预填充、定并发解码）的端到端耗时上拟合三个参数，再用没见过的负载配置做留出验证。

运行入口要给六个输入（六元组），得到的五个产物都存成文件：

```text
simulate(workload, infra, strategy, calibration, evaluation, execution)
→ manifest.json / result.json / requests.jsonl / events.jsonl / logs.txt
```

`workload` 是 trace，`infra` 是硬件档位（T1–T4），`strategy` 是调度/切分策略，`calibration` 是参数版本，`evaluation` 定义指标与服务目标（SLO），`execution` 记录种子、模拟器版本与预算。

### 能力边界表

| 机制 | 状态 | 依赖章节 |
| --- | --- | --- |
| 性能：预填充 / 解码单步耗时 | ✅ 解析模型 + 真机校准 | 第 1、2 章 |
| 显存：权重 / KV 账本（含量化存储的字节账与反量化开销） | ✅ 解析模型 | 第 3、4、6.1 章 |
| 排队 / batch 组织 / 连续批处理 | ✅ DES | 第 5、6.2 章 |
| 抢占与重算 / 可选 CPU KV swap | ✅ DES | 第 5（归因）、8.1 章 |
| 前缀缓存 / 分块预填充（Chunked Prefill） | ✅ DES | 第 5、6.2 章 |
| 多副本路由与负载均衡 | ✅ DES | 多机服务、第 8.1 章 |
| TP / PP 切分 | ✅ TP 在线建模、PP 解析建模 | 第 8、8.1 章 |
| 通信：α-β 模型（AllReduce 等） | ⚠️ 模型已定义；真机链路参数只标定了一部分：第 7 章有 PCIe 实测，不包括 Radeon 双卡 RCCL | 第 7、8 章 |
| 投机解码 / MoE 路由 | ⬜ 选读（案例卡） | Part 4 |
| **答案质量** | ❌ `not_evaluated`，模拟器不判断质量，必须真评 | 第 4、6.1 章 |
| kernel 级执行 / 框架调度器内部 | ❌ 黑盒，只能靠测量观察 | 第 6 章 |

上表以 mlsys-simulator 当前版本为准。**软件支持某个机制，不等于该配置已在 AMD 真机上验证了精度**。精度结论只来自本书各章的留出验证。

还有一条硬规则：**遇到不支持的机制，要明确拒绝运行或返回 `not_covered`，不能悄悄忽略参数**（`E_MECHANISM_UNSUPPORTED`）。宁可报错，也不假装支持。没核实的项，不写成“上游已支持”。

### 证据等级与结论等级

| 证据等级 | 含义 | 能支撑的结论 |
| --- | --- | --- |
| `mock` | LLM 自己当模拟器（量级粗，只为走通流程） | `mock_only` |
| `simulated` | 真 DES 模拟器 + 校准参数 | `simulation_validated`（需说明参数适用域） |
| `measured` | AMD 真机 | `hardware_validated`（需留出集 + 证据与局限说明） |
| —— | 预测与实测差距过大，且没找到原因 | `unresolved`（如实报告，不强行下结论） |

### 模拟器告诉不了你的事（以及怎么办）

- **质量**：量化掉点多少、换了提示词体验如何，都必须真评（第 4 章误差预算 + 第 6.1 章评测集）；
- **框架调度器的真实行为**：模拟器建模的是“应有的批处理语义”。真实 vLLM、llama.cpp 等框架的调度细节，以测量为准（第 6 章）；
- **kernel 级性能**：某个 kernel 在 RDNA4 上有没有跑满，由 hello-gpu 讲，本书只引用其结论。

预测与实测**对不上时**，按四类偏差找原因：测量噪音、参数漂移（η、L 过期）、机制缺失（`not_covered` 被漏标）、实现语义差异（模拟器与真机的补位、批处理规则不一致）。第 2 章会第一次完整走一遍这个归因流程。

上游缺项时，我们用**最小教学分析模型**补齐。它要能解释（一页纸能推完），有手算示例（本章 0.5.3 就是模板），并写明适用范围。

## 0.5 纸面实验底稿

### 为什么先填底稿

闭环的第一步是“预测先于测量，并留下记录”。没有纸面记录，就没有闭环。底稿就是全书统一的记录方式：**每个实验一份底稿，字段固定，每次重跑新建目录，不覆盖历史**。本章只在纸面上演练，从第 2 章起，真机实验也用同一个模板。

### 底稿模板

完整模板见 [`experiment-draft.yaml`](/part0-intro/chapter0/experiment-draft.yaml)，点击可查看或复制，源码位于 `docs/public/part0-intro/chapter0/`。里面有填写说明和一个已填好的示例，后续各章的底稿共用这个模板。顶层字段如下：

| 字段 | 填什么 |
| --- | --- |
| `experiment_id` / `chapter` | 底稿编号与所属章节 |
| `hypothesis` | 你认为会发生什么 + 为什么，不是实验步骤 |
| `scenario` | 模型 / 硬件档位 / 负载，是 `config_id` 的指纹 |
| `environment` | 真机快照（§0.2 命令）或 `paper-only` |
| `prediction` | 预测工具、参数版本、预测指标；`stored_at` 必须先于测量 |
| `measurement_plan` | 预热 / 样本 / 轮次 / 超时；校准集与留出集（测前冻结） |
| `acceptance` | 误差阈值与决策规则 |

后续章节使用时，整体替换示例值，字段结构保持不变。重跑实验要新建底稿文件，不覆盖历史。

### 手算示例：Qwen3-0.6B 的一次 decode 步 + 一份显存账本

这就是“纸面演练”的全部内容：只用手头已核实的参数（§0.2 硬件表 + HF config），在用模拟器之前，先把量级算出来。第 1 章的模拟器会重跑同一场景，**手算和模拟器的差异就是第一条校准记录**。

先列出**架构事实**（Qwen/Qwen3-0.6B，HF `config.json`）：28 层；hidden 1024；16 q-heads / 8 kv-heads；head_dim 128（注意 Q 输出维度 = 16×128 = 2048 ≠ hidden）；intermediate 3072；embedding 与 LM head 共享；BF16。

**第 1 步：参数计数 → 每步权重字节数（decode 的 GEMM 类工作量）**

| 块 | 每层参数 | ×28 层 |
| --- | --- | --- |
| Q (1024→2048) + K,V (1024→1024×2) + O (2048→1024) | 2.10M + 1.05M + 1.05M + 2.10M ≈ 6.29M | 176.1M |
| FFN (gate/up/down，1024×3072×3) | 9.44M | 264.2M |
| LayerNorm（忽略不计） | ~2K | ~0.1M |
| **层小计** | **15.73M** | **440.4M** |
| embedding + LM head（共享，151,936×1024） | —— | 155.6M |
| **总计** | | **≈ 596M 参数** |

解码时，GEMM 类每步要读的权重 = 全部层参数 + LM head 投影。embedding 表本身只按 1 个 token 查表，不算在内：

```text
每步权重字节 ≈ (440.4M + 155.6M) × 2 B ≈ 1.19 GB（十进制）≈ 1.11 GiB（二进制）
t_weight = 1.19e9 B ÷ 640 GB/s ≈ 1.85 ms   （标称带宽，η = 1）
```

**第 2 步：Attention 类 = decode 的 KV 全读**

```text
KV / token = 2 (K,V) × 28 层 × 8 kv-heads × 128 dim × 2 B = 114,688 B = 112 KiB/token
ctx = 1024 → KV 读取 = 112 KiB × 1024 = 112 MiB（≈ 117 MB 十进制）
t_kv = 0.117e9 B ÷ 640 GB/s ≈ 0.18 ms
QK^T / Softmax·V 的 FLOPs ≈ 数十 MFLOP，对 195 TFLOPS 可忽略 → Attention 类 memory-bound
```

**第 3 步：瓶颈判定与时间下界**

```text
AI(GEMM 类) ≈ 1.19 GFLOP ÷ 1.19 GB ≈ 1.0 FLOP/byte  ≪  ridge 305 → Memory-bound
t_step ≈ t_weight + t_kv + T_launch ≈ 1.85 + 0.18 + T_launch(ms，未校准)
       ≈ 2.0–2.3 ms  →  decode 上限 ≈ 430–500 tok/s（B=1，标称，无开销折扣）
```

结论是：**B=1 的解码是典型的访存受限，一步的耗时 ≈ 读一遍全部权重**。底稿的 `hypothesis` 字段就从这里来。真实的 η 是多少，要等第 2 章的真机测量告诉你。

**第 4 步：显存账本（同场景的容量面）**

```text
可用显存 = 16 GiB × 0.80（gpu_memory_utilization）= 12.8 GiB
权重占用 ≈ 1.11 GiB
框架 / 激活开销 ≈ 0.5 GiB（假设值，声明；真机以第 2 章 profile 为准）
KV 预算 ≈ 12.8 − 1.11 − 0.5 ≈ 11.2 GiB
KV 容量 ≈ 11.2 GiB ÷ 112 KiB/token ≈ 105,000 token
→ 例如 50 并发 × 2048 ctx 可容纳；10 并发 × 10,000 ctx 可容纳
```

### 验收清单

- [ ] `hypothesis` 写的是“我认为会发生什么 + 为什么”，而不是实验步骤；
- [ ] `prediction.stored_at` 时间戳早于任何测量开始；
- [ ] 容量用 GiB、带宽用 GB/s，同一列不混用；
- [ ] 四个 ID（trace/config/run/request）与 `prediction_id` 齐全；
- [ ] 校准集与留出配置**已冻结**，留出集未参与任何拟合；
- [ ] 重跑产生新 `run_id`，原始记录未被覆盖；
- [ ] 不支持的机制标注了 `not_covered`，没有悄悄改配置。

## 实验设计

### 模拟器实验

完成 0.5.3 的纸面手算，并填写一份字段完整的底稿，这就是本章的交付物。到第 1 章，再用模拟器重跑同一场景（Qwen3-0.6B，T1，decode B=1/ctx=1024），把“手算 vs 模拟器”的差异存档，作为第一条**预测对预测**的校准记录。

### 真机实验：无

本章不使用真机，底稿 `environment` 字段填 `paper-only`。真机验证与 Profile 从第 2 章开始。

### 闭环与交付

- **预测（测前留存）**：留存 0.5.3 手算的解码单步耗时与显存账本，连同底稿字段（硬件版本、ROCm 版本、预热 10、重复 3 轮 × 50、留出配置）。
- **实测（选点运行）**：本章无。
- **校准（解释误差）**：本章无。第 2 章产生第一条真机校准记录（η_compute / η_mem / T_launch）。
- **决策（提交）**：提交一份字段完整的纸面实验底稿（含验收清单全勾），作为后续各章实验底稿的模板。

## 本章小结

- 本书的闭环是“定义场景 → 留存预测 → 选点 → 实测 → 校准 → 留出验证 → 决策”。四条纪律贯穿全书：预测留下记录、校准与留出不混用、重复不等于泛化、结论带证据等级；
- 硬件分四档。T1 是 RX 9070 XT（标称 640 GB/s、FP16 矩阵 195 TFLOPS，来源 AMD 官方页；拐点 ≈305 / ≈76 FLOP/byte），RX 7900 XTX 作辅助测量。T2/T3 是 W7900D 48 GB（864 GB/s，ROCm 10.2.0 起官方支持）。端侧是 Ryzen AI Max+ 395（统一内存最高 128 GB、≈256 GB/s）。T4 没有设备，可以做纯 CPU 预测，也可以用云端环境。推理框架以 vLLM 为主线，llama.cpp 做对照与端侧，SGLang 作为选读；
- 测量协议的最小集：容量用 GiB、带宽用 GB/s；四种 ID；10 预热 + 50 测量 × 3 轮；闭环并发按补位规则；校准集和留出集先冻结；50 样本不支撑 p99 结论；
- 模拟器分三层（解析 / DES / 校准），边界写明：质量 `not_evaluated`，kernel 级是黑盒，不支持的机制明确拒绝，不悄悄忽略；
- 交付物是一份字段完整的纸面实验底稿，包括 Qwen3-0.6B 在 T1 上的解码单步手算（≈2.0–2.3 ms/step，访存受限）与显存账本（KV 容量 ≈10.5 万 token）。

## 延伸阅读

- [mlsysbook.ai](https://mlsysbook.ai/) ——《Machine Learning Systems》Vol I（Harvard CS249r，Vijay Janapa Reddi 等，MIT Press，CC BY-NC-SA 4.0）：第 1 章 "The World Rushing to Build AI Systems" 与 "Iron Law of ML Systems" 是本章 0.1 的直接来源；同站 [MLSys·im 页面](https://mlsysbook.ai/#mlsys-im) 介绍本书解析层所用的解析建模框架。
- [CMU 15-442/15-642: Machine Learning Systems](https://mlsyscourse.org/)（Tianqi Chen, Zhihao Jia）：Week 1 "Why ML Systems?" 与全书主题排序（GPU 架构 → 并行化 → 显存 → LLM serving）可作为对照大纲。
- [hello-gpu](https://github.com/datawhalechina/hello-gpu)：同硬件（RX 9070 XT + ROCm）的 GPU 编程与算子优化教程；本书把算子视为黑盒成本，kernel 级细节以它为准。
- [hello-rocm](https://github.com/datawhalechina/hello-rocm)：AMD 平台上的环境准备、模型推理、训练、微调与 Agent 入门。
- Williams, Waterman & Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures*（CACM 2009）——第 1 章 Roofline 图的原始文献。
- [mlsys-simulator](https://github.com/eyuansu62/mlsys-simulator)：本书主工具的源码与文档（校准、验证规范、课程工作流）。
