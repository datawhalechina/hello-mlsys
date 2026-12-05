---
title: "附录 A 硬件参数"
description: "Hello MLSys · 附录 A 硬件参数 · 待补充"
---

# 附录 A 硬件参数

::: danger ⚠️ Alpha内测版本警告
此为早期内部构建版本，尚不完整且可能存在错误，欢迎大家提Issue反馈问题或建议。
:::

## 本章导读

> 课程硬件池与观察平台参数。真机档位的完整参数以各章实验页为准；本附录先收录选修 E12 观察卡所需的第三平台参数（转录自 RBA，无课程真机测量）。

## A.1 观察平台（选修 E12）

以下参数转录自 RBA `ascend` 分支（@ 7b7ce38）`docs/gpu-vs-npu-analysis.md` §1 与 `traces/11`，供 Part 3 E12 纸面校准使用；**不是课程真机测量值**，逐条来源见 `code/part3-electives/e12-ascend-910c/hardware.json`。

| 平台 | 矩阵峰值 | 矢量峰值 | HBM 带宽 | 显存 | 架构要点 |
|---|---|---|---|---|---|
| Ascend 910C（`Ascend910_9382`，910C-64G） | 376 TFLOPS BF16（Cube，24 AIC 核） | 11.06 TFLOPS FP32（48 AIV 核） | 1,600 GB/s（实测 STREAM Copy 1,269.5，79.3%） | 64 GiB | Cube/Vector 物理分离；每核 192 KB UB（32B 对齐）；CANN 8.5.1 + HCCL |
| NVIDIA H200（对照） | 989.5 TFLOPS BF16（实测 GEMM 730.6，73.8%） | 67.0 TFLOPS FP32（实测 GEMM 51.1） | 4,800 GB/s（实测 STREAM Copy 4,292，89.4%） | 143 GB | CUDA 12.8 + NVLink 4.0 |

派生量：BF16 纸面 ridge = 376×1000/1600 = **235 FLOP/B**（经验 ridge 242–252，910C 更吃带宽）；两平台规格比值 GEMM 0.380 / STREAM 0.333 / FP32 0.165。

## 延伸阅读

- 选修 E12 案例卡（Part 3）与 `code/part3-electives/e12-ascend-910c/`（硬件卡、核对表、纸面校准脚本）。
