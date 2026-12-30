# 第 7 章数据存档与配图脚本

本目录仅保留支撑[第 7 章正文](../../../docs/part3-multi-gpu/chapter7/index.md)数字溯源与静态配图生成的最小文件集：

- `results/`：正文引用的 5 份只读离线数据存档（含特定硬件的实测数据，供正文溯源及纯 CPU Notebook 离线复算使用）：
  - `comm_ledger.json`：四档参考互联的理论曲线、拐点与 TP 单层通信占比账本
  - `gloo_semantics.json`：CPU `gloo` 2/4 rank 行为验证存档
  - `pcie_probe_7900xtx.json`：RX 7900 XTX 单卡 `cuda:0` PCIe 1-hop 实测存档（1 GiB H2D / D2H 约 14.31 / 14.15 GB/s；不是双卡 D2D 或集合通信）
  - `pcie_probe_w7900d.json`：Radeon PRO W7900D 单卡、PCIe 4.0 x16 的同一测量（1 GiB H2D / D2H 约 28.19 / 26.76 GB/s），正文暂未引用
  - `nccl_probe_v100nv6.json`：双卡 V100（NVLink2）NCCL 拟合与留出验证存档（亦供第 8 章引用）
  - `p2p_raw_v100nv6.json`：双卡 V100（NVLink2）裸 P2P 拷贝实测存档
- `figs/make_figs.py`：从 `results/comm_ledger.json` 生成正文图 1–3 的脚本。

## 面向读者的动手实验

请直接使用 [notebooks/part3-multi-gpu/chapter7/](../../../notebooks/part3-multi-gpu/chapter7/) 中按知识点拆分的 4 份 Notebook：

1. **纯 CPU**：`01_ring_allreduce_and_alpha_beta_cpu.ipynb`（Ring 搬运模拟、$\alpha\text{–}\beta$ 拐点与可选 `gloo`）
2. **纯 CPU**：`02_tp_comm_share_cpu.ipynb`（小矩阵列/行切分与 TP 通信占比拆解）
3. **纯 CPU**：`03_offline_fit_and_holdout_cpu.ipynb`（基于本目录只读存档的最小二乘拟合、残差诊断与三层折损）
4. **云 GPU**：`04_cloud_gpu_comm_bench_gpu.ipynb`（单卡 PCIe 与双卡 P2P / 通信库实时标定）

> 历史实验底稿、早期宿主机专用探针及 AMD 双卡排障日志已归档至 `runs/archive/chapter5/`。

> 建模口径：`comm_ledger.json` 中 xGMI 曲线的物理背景是 AMD MI300 的 7 条 × 128 GB/s 双向链路；其中 64 GB/s 仅作为简化名义单链对照参数，不代表某个单向集合通信原语的有效带宽。
