# Notebook 动手学习

本目录提供与教程正文配套的可交互 Jupyter Notebook。每个章节按硬件门槛分层设计，避免特定机器绑定：

- **纯 CPU Notebook（`*_cpu.ipynb`）**：零 GPU 依赖，可在个人笔记本或任意云端 CPU 环境直接运行，覆盖公式推演、模型对比与基于离线实测存档的拟合分析。
- **云 GPU Notebook（`*_gpu.ipynb`）**：兼容主流 CUDA / ROCm 环境，无特定机型硬编码，推荐使用云 GPU 平台（如 Colab、AutoDL、Kaggle 或实验室 Linux GPU 节点）动手实测。

## 第 3 篇：多卡协同

### 第 7 章：通信代价模型与 Scale-up / Scale-out

| Notebook | 硬件需求 | 核心过程与内容 |
| --- | --- | --- |
| [01_ring_allreduce_and_alpha_beta_cpu.ipynb](./part3-multi-gpu/chapter7/01_ring_allreduce_and_alpha_beta_cpu.ipynb) | 纯 CPU（零 GPU） | 4 卡 Ring-AllReduce 6 步数据块流转模拟、启动项/带宽项分步拆解与拐点 $D^*$、可选 CPU `gloo` 逐进程跟踪 |
| [02_tp_comm_share_cpu.ipynb](./part3-multi-gpu/chapter7/02_tp_comm_share_cpu.ipynb) | 纯 CPU（零 GPU） | 小矩阵列/行切分与局部和还原、单层计算与通信分步拆算、批量/并行度挤压与 1.7B/8B/70B 宽度敏感性 |
| [03_offline_fit_and_holdout_cpu.ipynb](./part3-multi-gpu/chapter7/03_offline_fit_and_holdout_cpu.ipynb) | 纯 CPU（零 GPU） | 14 个原始实测点检查、闭式最小二乘拟合与逐点残差诊断、留出外推检验、三层折损对账 |
| [04_cloud_gpu_comm_bench_gpu.ipynb](./part3-multi-gpu/chapter7/04_cloud_gpu_comm_bench_gpu.ipynb) | 云 GPU（单卡 / 双卡） | 64 MB 冷启动与采样抖动解剖、单卡 PCIe 爬坡曲线、双卡裸 D2D 全双工测试、通信库 12 点校准与 2 点留出标定 |

### 第 8 章：模型并行策略与显存 / 算力拆解

| Notebook | 硬件需求 | 核心过程与内容 |
| --- | --- | --- |
| [01_memory_and_gqa_sharding_cpu.ipynb](./part3-multi-gpu/chapter8/01_memory_and_gqa_sharding_cpu.ipynb) | 纯 CPU（零 GPU） | 单步 4 项 FLOPs 与 PP `lm_head` 耗时对比、单卡与 DP/TP/PP 推理显存拆算、四档模型与多档显卡容量选型 |
| [02_tp_comm_and_pp_bubble_cpu.ipynb](./part3-multi-gpu/chapter8/02_tp_comm_and_pp_bubble_cpu.ipynb) | 纯 CPU（零 GPU） | Prefill vs Decode 单次启动/带宽拆算、不同互联与 TP 卡数下的 $S_{\min}$ 与占比曲线、32B 跨节点对比、PP 点对点传输与 GPipe 甘特模拟/气泡曲线 |
| [03_fsdp_and_mini_tp_pp_verify_cpu.ipynb](./part3-multi-gpu/chapter8/03_fsdp_and_mini_tp_pp_verify_cpu.ipynb) | 纯 CPU（零 GPU） | 训练态 16 B/param（DP vs ZeRO/FSDP）与批大小效应、4 层迷你 Qwen3 的 TP=2 权重切分/All-Reduce 跟踪与 PP=2 阶段传输对照 |
| [04_cloud_gpu_tp_pp_vram_gpu.ipynb](./part3-multi-gpu/chapter8/04_cloud_gpu_tp_pp_vram_gpu.ipynb) | 云 GPU（单卡 / 双卡） | 单卡实测全模型 vs TP=2/PP=2 显存降幅（含共享词表拆解与对比图）、可选双卡 Linux NCCL/RCCL TP=2 前向通信占比实测 |
