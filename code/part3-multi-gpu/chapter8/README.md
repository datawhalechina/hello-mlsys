# 第 8 章数据存档与配图脚本

本目录仅保留支撑[第 8 章正文](../../../docs/part3-multi-gpu/chapter8/index.md)数字溯源与静态配图生成的最小文件集：

- `results/`：正文引用的 2 份只读离线数据存档：
  - `parallel_ledger.json`：DP / TP / PP 推理显存水位、TP 通信占比、PP 气泡与训练态 FSDP 理论账本
  - `gloo_tp_pp_4b.json`：Qwen3-4B 真实权重 2-rank 行为验证存档
- `figs/make_figs.py`：从 `results/parallel_ledger.json` 生成正文 `fig8-1` 至 `fig8-4` 的脚本。

## 面向读者的动手实验

请直接使用 [notebooks/part3-multi-gpu/chapter8/](../../../notebooks/part3-multi-gpu/chapter8/) 中按知识点拆分的 4 份 Notebook：

1. **纯 CPU**：`01_memory_and_gqa_sharding_cpu.ipynb`（算力分布、单卡与多卡推理显存拆算、四档模型容量选型）
2. **纯 CPU**：`02_tp_comm_and_pp_bubble_cpu.ipynb`（TP 通信占比拆解与跨节点边界、PP 点对点传输与 GPipe 气泡模拟）
3. **纯 CPU**：`03_fsdp_and_mini_tp_pp_verify_cpu.ipynb`（训练态 FSDP 拆算与迷你 Qwen3 的 TP / PP 前向实现）
4. **云 GPU**：`04_cloud_gpu_tp_pp_vram_gpu.ipynb`（单卡真实显存降幅测量与可选双卡 NCCL/RCCL TP=2 实测）

> 历史脚本与实验底稿已归档至 `runs/archive/chapter6/`。

## 口径说明

- `parallel_ledger.json` 中的通信占比以理论计算时间下界为分母基准，因此是**保守上界**：`share ≤ 10%` 可由该上界证明达标，`share > 10%` 只表示无法由该上界证明达标，不应当作实测超标或方案不可行。
- 流水线气泡公式 $(P-1)/(m+P-1)$ 对应**有限批 GPipe、本轮结束前排空**；持续 Decode 稳态无需逐轮排空，只需至少 $m \ge P$ 个在途微批。
- 训练态静态模型状态按标准混合精度 Adam 的 `16 B/param` 计；若梯度以 FP32 存储，则为 `18 B/param`。
- 交互动画尚未上线，当前以正文表格和 `docs/part3-multi-gpu/chapter8/images/` 下的静态图呈现同一口径的数据。
