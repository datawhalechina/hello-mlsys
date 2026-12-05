# 第 6 章数据存档与配图脚本

本目录仅保留支撑[第 6 章正文](../../../docs/part1-modeling/chapter6/index.md)数字溯源与静态配图生成的最小文件集：

- `results/`：正文引用的 2 份只读离线数据存档：
  - `parallel_ledger.json`：DP / TP / PP 推理显存水位、TP 通信占比、PP 气泡与训练态 FSDP 理论账本
  - `gloo_tp_pp_4b.json`：Qwen3-4B 真实权重 2-rank 行为验证存档
- `figs/make_figs.py`：从 `results/parallel_ledger.json` 生成正文 `fig6-1` 至 `fig6-4` 的脚本。

## 面向读者的动手实验

请直接使用 [notebooks/part1-modeling/chapter6/](../../../notebooks/part1-modeling/chapter6/) 中按知识点拆分的 4 份 Notebook：

1. **纯 CPU**：`01_memory_and_gqa_sharding_cpu.ipynb`（算力分布、单卡与多卡推理显存拆算、四档模型容量选型）
2. **纯 CPU**：`02_tp_comm_and_pp_bubble_cpu.ipynb`（TP 通信占比拆解与跨节点边界、PP 点对点传输与 GPipe 气泡模拟）
3. **纯 CPU**：`03_fsdp_and_mini_tp_pp_verify_cpu.ipynb`（训练态 FSDP 拆算与迷你 Qwen3 的 TP / PP 前向实现）
4. **云 GPU**：`04_cloud_gpu_tp_pp_vram_gpu.ipynb`（单卡真实显存降幅测量与可选双卡 NCCL/RCCL TP=2 实测）

> 历史脚本与实验底稿已归档至 `runs/archive/chapter6/`。
