---
title: "第 1 章 模拟器估算、Roofline 与瓶颈"
description: "Hello MLSys · 第 1 章 模拟器估算、Roofline 与瓶颈 · Roofline、算术强度、Compute-bound / Memory-bound 判定、计算时间量级估算"
---

# 第 1 章 模拟器估算、Roofline 与瓶颈

## 本章导读

> 一块 GPU 的标称算力有 195 TFLOPS。用它跑一个 6 亿参数的语言模型，单条请求每秒最多却只能生成几百个 token，矩阵计算单元大部分时间都在空转。可是同一块卡、同一个模型，换成长文本输入，算力利用率又会大幅上升。再到真机上一测，单步耗时还可能比按显存带宽和峰值算力算出的下界慢十倍以上。那么，给定模型结构和硬件参数，怎样判断一次前向计算卡在哪里：是算力，是显存带宽，还是进入 GPU 之前的调度？
>
> 1.1 从单个算子讲起，建立 Roofline 模型，定义计算上限、访存上限和拐点。1.2 定下运算量和流量的计数约定，算出三类典型算子的算术强度，看它们各自卡在哪里。1.3 把算子拼成完整的一步，看模型规模、批大小和输入长度怎样改变主要成本。1.4 讲解析模拟器能可靠回答哪些问题，以及先预测、再测量的对照方法。1.5 拿 RX 9070 XT 的单算子和全模型实测对照下界，看框架实现和 CPU 发射开销怎样影响实测的单步耗时。章末实验给出复现命令和离线存档，可以逐项核对每个指标。

::: info 互动演示：公式动画与瓶颈实验室

在网页上阅读时，本章 13 处核心公式下方都有动画，可以拖动参数、播放或单步观察计算与访存的变化。在 GitHub 上阅读时，可以展开公式下方的预览入口。

- [整章公式动画阅读版](https://datawhalechina.github.io/hello-mlsys/demos/chapter1/reader.html#formula-max)
- [Roofline、Batching 与 CPU / GPU 综合实验](https://datawhalechina.github.io/hello-mlsys/demos/chapter1/index.html)

:::

## 教学目标

- 能写出 Roofline 模型的耗时形式和吞吐形式，分清矩阵管线与向量管线的拐点，并说明标称下界在什么条件下适用。
- 能按统一的计数约定，算出 GEMM、Attention（含 FlashAttention 与 GQA 解码）和逐元素算子的算术强度，判断它们受限于计算还是显存带宽。
- 能用“组件内取最大值、组件间求和”的规则估算整步耗时，并解释批大小 $B$ 和输入长度 $S$ 怎样改变瓶颈。
- 能从字节复用的角度，找出“运算量不小、却是访存受限”的算子，不再只看浮点运算数。
- 能对照真机实测与标称下界，分清差距来自硬件效率、软件开销、计数方法，还是 CPU 发射瓶颈。

## 1.1 Roofline 模型

### 计算上限、访存上限与固定开销

GPU 执行一个算子要做三件事：先把数据从高带宽显存（HBM）搬进片上缓存和寄存器，再由计算单元做浮点运算，最后把结果写回显存。这个过程能跑多快，有两个硬件上限：

- **峰值算力** $P_{\mathrm{peak}}$（单位 FLOP/s）：计算单元每秒最多做多少次浮点运算。实际能用上的比例叫**计算效率** $\eta \in (0, 1]$。
- **峰值带宽** $\mathrm{BW}_{\mathrm{peak}}$（单位 B/s）：HBM 和计算单元之间每秒最多搬多少字节。

搬数据和做运算是同时进行的：数据分块流进来，到一块算一块，不用等全部搬完。所以单个算子有多快，由慢的一侧决定，它的耗时至少等于计算耗时和访存耗时中较大的那个。除此之外，调度和发射 kernel 也要花时间，这部分与数据规模无关，叫固定开销 $T_{\mathrm{fixed}}$。合起来，就得到单步耗时模型：

$$
t_{\mathrm{step}} = \max\!\left(\frac{\mathrm{FLOPs}}{P_{\mathrm{peak}} \cdot \eta},\; \frac{\mathrm{Bytes}}{\mathrm{BW}_{\mathrm{peak}}}\right) + T_{\mathrm{fixed}}.
$$

<!-- formula-demo:start:max -->
<FormulaDemo scene="max" title="max：计算与访存为什么取较大者" />

<details>
<summary>预览与独立演示入口</summary>

[![公式动画：max：计算与访存为什么取较大者](../../public/demos/chapter1/formula-covers/max.svg)](https://datawhalechina.github.io/hello-mlsys/demos/chapter1/reader.html#formula-max)

[打开交互动画：max：计算与访存为什么取较大者](https://datawhalechina.github.io/hello-mlsys/demos/chapter1/reader.html#formula-max)：拖动 η 与显存流量，播放并行资源动画。

</details>
<!-- formula-demo:end:max -->

为什么取 $\max$，而不是相加？相加等于假设数据全部搬完，计算单元才开始工作。实际上两件事重叠进行，慢的一侧决定耗时，快的一侧有一部分能力闲着。[mlsysbook.ai：System Paradigms](https://mlsysbook.ai)

### 屋顶线与拐点

我们先不管固定开销 $T_{\mathrm{fixed}}$，并假设效率 $\eta = 1$。用总运算量 $\mathrm{FLOPs}$ 除以单步耗时，就得到这个算子在这块硬件上理论上最高能达到的算力（Attainable FLOPS）。再定义**算术强度** $\mathrm{AI} = \mathrm{FLOPs} / \mathrm{Bytes}$，也就是每搬 1 字节做多少次浮点运算。代入上式，就得到 **Roofline 模型**：[Williams, Waterman & Patterson (2009)](https://doi.org/10.1145/1498765.1498785)

$$
\mathrm{Attainable\;FLOPS} = \min\!\left(P_{\mathrm{peak}},\; \mathrm{AI} \times \mathrm{BW}_{\mathrm{peak}}\right).
$$

<!-- formula-demo:start:roof -->
<FormulaDemo scene="roof" title="min：访存斜坡与计算屋顶" />

<details>
<summary>预览与独立演示入口</summary>

[![公式动画：min：访存斜坡与计算屋顶](../../public/demos/chapter1/formula-covers/roof.svg)](https://datawhalechina.github.io/hello-mlsys/demos/chapter1/reader.html#formula-roof)

[打开交互动画：min：访存斜坡与计算屋顶](https://datawhalechina.github.io/hello-mlsys/demos/chapter1/reader.html#formula-roof)：拖动 AI，观察可达性能何时封顶。

</details>
<!-- formula-demo:end:roof -->

把它画在双对数坐标系里，就是一条斜坡接一条水平线：

- **左侧斜坡**：$\mathrm{AI}$ 较小，可达算力等于 $\mathrm{AI} \times \mathrm{BW}_{\mathrm{peak}}$。这时数据供不上，增加计算单元也不会更快。这种情况叫**访存受限**（memory-bound）。
- **右侧平顶**：$\mathrm{AI}$ 足够大，可达算力停在 $P_{\mathrm{peak}}$。这时数据供得上，想更快，要么提高计算吞吐，要么减少运算量。这种情况叫**计算受限**（compute-bound）。

斜坡和平顶的交点，叫这块硬件的**拐点**（ridge point，也称机器平衡点）：

$$
\mathrm{AI}^* = \frac{P_{\mathrm{peak}}}{\mathrm{BW}_{\mathrm{peak}}}.
$$

<!-- formula-demo:start:ridge -->
<FormulaDemo scene="ridge" title="拐点：让两条资源上限相等" />

<details>
<summary>预览与独立演示入口</summary>

[![公式动画：拐点：让两条资源上限相等](../../public/demos/chapter1/formula-covers/ridge.svg)](https://datawhalechina.github.io/hello-mlsys/demos/chapter1/reader.html#formula-ridge)

[打开交互动画：拐点：让两条资源上限相等](https://datawhalechina.github.io/hello-mlsys/demos/chapter1/reader.html#formula-ridge)：分别改变峰值和带宽，观察拐点移动。

</details>
<!-- formula-demo:end:ridge -->

判断瓶颈，就是拿算子的 $\mathrm{AI}$ 和硬件的 $\mathrm{AI}^*$ 比大小：$\mathrm{AI} < \mathrm{AI}^*$ 是访存受限，$\mathrm{AI} > \mathrm{AI}^*$ 是计算受限。

有两个概念容易混淆：Roofline 里的 **memory-bound 指显存带宽不够快，而不是显存容量不够大（OOM）**。容量决定模型权重和缓存装不装得下，放在[第 3 章](/part1-modeling/chapter3/)讨论。本章只看搬数据和做运算，谁先碰到速度上限。

### 同一块硬件的不同计算管线

现代 GPU 里通常不止一条计算管线。矩阵乘跑在专用的矩阵管线上，归一化、位置编码和激活函数跑在通用的向量管线上。两条管线的峰值算力不同，却共用同一块 HBM 的带宽，所以各有各的拐点。以本书实验用的 **AMD Radeon RX 9070 XT** 为例（硬件参数见[第 0 章](/part0-intro/chapter0/)）：

| 计算管线 | 典型算子 | 峰值算力 $P_{\mathrm{peak}}$ | 标称显存带宽 $\mathrm{BW}_{\mathrm{peak}}$ | 拐点 $\mathrm{AI}^*$ |
| --- | --- | ---: | ---: | ---: |
| BF16 矩阵管线 | GEMM、线性投影、注意力矩阵乘 | 195 TFLOPS | 640 GB/s | $\approx 305\;\text{FLOP/byte}$ |
| FP32 向量管线 | RMSNorm、LayerNorm、RoPE、SiLU | 48.7 TFLOPS | 640 GB/s | $\approx 76\;\text{FLOP/byte}$ |

判断瓶颈之前，必须先确认算子跑在哪条管线上。在这块卡上，BF16 矩阵乘每搬 1 字节要做 305 次以上的浮点运算，才会进入计算受限区。归一化只跑在向量管线上，如果拿矩阵峰值去套，拐点和下界都会算错。

![同一块硬件的两条计算管线示意：左面板为 BF16 矩阵管线（峰值 195 TFLOPS、共享带宽 640 GB/s、拐点约 305 FLOP/byte），大 GEMM 坐在计算屋顶上；右面板为 FP32 向量管线（峰值 48.7 TFLOPS、拐点约 76 FLOP/byte），逐元素算子恒落在访存斜坡上。两条管线共享同一块 HBM，因此同一块硬件存在两个不同的拐点。](./images/fig1-0-two-pipelines.svg)

### 标称下界与多组件合成

本章的估算都用**标称参数**：$\eta = 1$、标称峰值带宽、$T_{\mathrm{fixed}} = 0$。这样算出来的不是对真实耗时的精确预测，而是**标称下界**（也叫理论下界）。真实的算子还受指令调度、缓存未命中和 kernel 效率影响，耗时只会大于或等于这个下界。

单个算子内部，计算和访存同时进行，所以取 $\max$。完整的前向传播不一样：算子一层接一层执行，后一个要等前一个的结果，不能当作完全重叠。所以要先算出每个组件的下界，再相加，最后加上固定开销：

$$
t_c = \max\!\left(t_{\mathrm{compute}, c},\; t_{\mathrm{memory}, c}\right),
\qquad
t_{\mathrm{step}} = \sum_{c} t_c + T_{\mathrm{fixed}}.
$$

<!-- formula-demo:start:compose -->
<FormulaDemo scene="compose" title="组件内 max，组件间 sum" />

<details>
<summary>预览与独立演示入口</summary>

[![公式动画：组件内 max，组件间 sum](../../public/demos/chapter1/formula-covers/compose.svg)](https://datawhalechina.github.io/hello-mlsys/demos/chapter1/reader.html#formula-compose)

[打开交互动画：组件内 max，组件间 sum](https://datawhalechina.github.io/hello-mlsys/demos/chapter1/reader.html#formula-compose)：播放两个依次执行的组件，比较两种合成方式。

</details>
<!-- formula-demo:end:compose -->

能不能先把所有组件的运算量和流量加起来，只取一次 $\max$？不能。1.3 节会给出数学证明和数值反例。

## 1.2 算术强度与三类典型算子

### 定义与统一计数口径

算子落在拐点的哪一侧，要看它的算术强度：

$$
\mathrm{AI} = \frac{\mathrm{FLOPs}}{\mathrm{Bytes}}.
$$

<!-- formula-demo:start:ai -->
<FormulaDemo scene="ai" title="AI：每个字节做了多少计算" />

<details>
<summary>预览与独立演示入口</summary>

[![公式动画：AI：每个字节做了多少计算](../../public/demos/chapter1/formula-covers/ai.svg)](https://datawhalechina.github.io/hello-mlsys/demos/chapter1/reader.html#formula-ai)：改变运算量和读写流量，看比例如何变化。

</details>
<!-- formula-demo:end:ai -->

计算 $\mathrm{AI}$ 时，计数方法必须统一，否则同一个算子会算出不同的交叉点。最容易弄错的是分母 $\mathrm{Bytes}$：**它是这一步在 HBM 和计算单元之间实际搬了多少字节（读入加写回），而不是数据在显存里占多大空间**。

举个例子。某模型的权重在显存里占 1.19 GB。解码时取 $B = 1$，权重要从头到尾读一遍，流量是 1.19 GB。批大小增到 $B = 16$，同一份权重还是只读一遍，流量仍是 1.19 GB。变多的只是激活值和键值缓存（KV Cache，下文称 KV 缓存）的读写。

::: info 本章统一的计数约定

| 计数项 | 统一约定 |
| --- | --- |
| 乘加运算（FMA） | $1\;\text{FMA} = 2\;\text{FLOPs}$ |
| BF16 元素大小 | $2\;\text{bytes}$ |
| HBM 流量（$\mathrm{Bytes}$） | 本步从 HBM 读取与写回的字节总和（权重 + KV 缓存 + 激活） |
| 片上缓存与寄存器 | 中间结果若留在 SRAM 或寄存器中，不计入 HBM 流量 |
| 矩阵乘 $(M \times K) \times (K \times N)$（BF16） | $\mathrm{FLOPs} = 2MNK$；$\mathrm{Bytes} = 2(MK + KN + MN)$ |

:::

下文的例子都用 **Qwen3-0.6B** 的结构参数：

- 共 $L = 28$ 层，隐藏维 $d_{\mathrm{model}} = 1024$。
- 采用分组查询注意力（GQA），每层有 $n_q = 16$ 个查询头和 $n_{kv} = 8$ 个键值头。单头维度 $d_{\mathrm{head}} = 128$，即 $d_q = 2048$、$d_{kv} = 1024$。
- 总参数量 $P \approx 5.96 \times 10^8$，其中不含词表输出头的线性层参数量 $P_{\mathrm{linear}} \approx 4.40 \times 10^8$。

### 线性层（GEMM）：权重复用决定瓶颈

语言模型的大部分参数都用在矩阵乘里：注意力投影（Q/K/V/O）和前馈网络（FFN）。

先看**解码阶段（Decode）**。每一步为 $B$ 条请求各生成 1 个新 token，对应矩阵乘的行数 $M = B$。先数运算量：每条请求都要经过参与线性计算的全部参数 $P$（含输出词表投影 LM head），每个参数做 1 次乘加，也就是 2 FLOPs，合计约 $2PB$。再数流量：这 $P$ 个 BF16 参数只从 HBM 读一次，共 $2P$ 字节。$B$ 远小于隐藏维度时，激活值的读写量 $O(B)$ 比权重小得多，于是：

$$
\mathrm{FLOPs} \approx 2PB,
\qquad
\mathrm{Bytes} \approx 2P + O(B),
\qquad
\mathrm{AI}_{\mathrm{decode}}(B) \approx B.
$$

<!-- formula-demo:start:reuse -->
<FormulaDemo scene="reuse" title="GEMM：权重复用次数约等于 B" />

<details>
<summary>预览与独立演示入口</summary>

[![公式动画：GEMM：权重复用次数约等于 B](../../public/demos/chapter1/formula-covers/reuse.svg)](https://datawhalechina.github.io/hello-mlsys/demos/chapter1/reader.html#formula-reuse)：拖动 B，看同一份权重如何被多个 token 复用。

</details>
<!-- formula-demo:end:reuse -->

也就是说，BF16 解码时，线性层的算术强度约等于批大小 $B$：一份权重被多少个 token 复用，它就约等于多少。

$B = 1$ 时，$\mathrm{AI} \approx 1$，远低于 RX 9070 XT 的矩阵拐点 305。这时一步要花多久，主要看读一遍权重的时间 $2P / \mathrm{BW}_{\mathrm{peak}}$。批大小增到 $B = 16$，$\mathrm{AI} \approx 16$，仍在斜坡上。要让单卡解码的线性层进入计算受限区，批大小得和拐点差不多大（$B^* \approx 305$）。

再看**预填充阶段（Prefill）**。单条请求的 $S$ 个输入 token 一次并行处理，矩阵乘的行数变成 $M = S$（LM head 只作用于最后一个 token，这里忽略）。权重同样只读一遍，于是：

$$
\mathrm{FLOPs} \approx 2P_{\mathrm{linear}}S,
\qquad
\mathrm{Bytes} \approx 2P_{\mathrm{linear}} + O(S).
$$

<!-- formula-demo:start:prefill -->
<FormulaDemo scene="prefill" title="Prefill：序列增长与瓶颈切换" />

<details>
<summary>预览与独立演示入口</summary>

[![公式动画：Prefill：序列增长与瓶颈切换](../../public/demos/chapter1/formula-covers/prefill.svg)](https://datawhalechina.github.io/hello-mlsys/demos/chapter1/reader.html#formula-prefill)：拖动 S，对比计算与访存时间。

</details>
<!-- formula-demo:end:prefill -->

输入长度 $S$ 越大，权重复用的次数越多，算术强度也跟着线性上升。输入长到 $S^*$ 时，算子正好跨过拐点，这个长度叫交叉长度。在 RX 9070 XT 上运行 Qwen3-0.6B，$S^*$ 约在 300 到 450 之间，具体取决于激活算子融合了多少。比 $S^*$ 短，预填充也卡在读权重上；比 $S^*$ 长，矩阵计算成为主要瓶颈。

### 注意力机制（Attention）：分块与键值缓存

注意力层在预填充和解码两个阶段，读写显存的方式差别很大。

先看**预填充阶段**。长度为 $S$ 的输入经过 $L$ 层注意力，$QK^\top$ 和 $\mathrm{Softmax} \cdot V$ 两次矩阵乘一共约做 $4S^2 d_q L$ 次浮点运算。

流量有多大，要看 $S \times S$ 的注意力分数矩阵放在哪里。FlashAttention 的理想情况是把它留在片上 SRAM 里完成归一化，只从 HBM 读入 $Q, K, V$，再写回输出 $O$。这时流量随 $S$ 线性增长，算术强度与 $S$ 成正比：

$$
\mathrm{FLOPs} \approx 4S^2 d_q L,
\qquad
\mathrm{Bytes}_{\mathrm{FA}} \approx 2S(2d_q + 2d_{kv})L,
\qquad
\mathrm{AI}_{\mathrm{FA}} \approx \frac{d_q}{d_q + d_{kv}} S.
$$

<!-- formula-demo:start:attention -->
<FormulaDemo scene="attention" title="Attention：S² / S 为什么变成 S" />

<details>
<summary>预览与独立演示入口</summary>

[![公式动画：Attention：S² / S 为什么变成 S](../../public/demos/chapter1/formula-covers/attention.svg)](https://datawhalechina.github.io/hello-mlsys/demos/chapter1/reader.html#formula-attention)：观察理想化输入输出口径下 AI 随 S 增长。

</details>
<!-- formula-demo:end:attention -->

代入 Qwen3-0.6B 的 $d_q = 2048$ 和 $d_{kv} = 1024$，可得 $\mathrm{AI}_{\mathrm{FA}} \approx 0.67 S$。$S = 512$ 时，$\mathrm{AI}_{\mathrm{FA}} \approx 341$，刚刚跨过 305 的矩阵拐点。$S = 128$ 时，$\mathrm{AI}_{\mathrm{FA}} \approx 85$，还在斜坡上。

如果不在片上分块，就是朴素实现（Naive Attention）：$n_q$ 个头的 $S \times S$ 中间矩阵以 BF16 写进 HBM，再读出来一次。流量因此多了 $4 n_q S^2 L$ 字节：

$$
\mathrm{Bytes}_{\mathrm{naive}} \approx 4 n_q S^2 L + \mathrm{Bytes}_{\mathrm{FA}},
\qquad
\lim_{S \to \infty} \mathrm{AI}_{\mathrm{naive}} = \frac{d_q}{n_q} = d_{\mathrm{head}} = 128\;\text{FLOP/byte}.
$$

<!-- formula-demo:start:flash -->
<FormulaDemo scene="flash" title="Naive 与分块：中间矩阵写在哪里" />

<details>
<summary>预览与独立演示入口</summary>

[![公式动画：Naive 与分块：中间矩阵写在哪里](../../public/demos/chapter1/formula-covers/flash.svg)](https://datawhalechina.github.io/hello-mlsys/demos/chapter1/reader.html#formula-flash)：播放矩阵物化与片上 tile 的机制对照。

</details>
<!-- formula-demo:end:flash -->

分子和分母都按 $O(S^2)$ 增长，所以不管输入多长，朴素实现的算术强度都低于 $d_{\mathrm{head}} = 128$，到不了 RX 9070 XT 的 305 拐点。如果再算上 Softmax 的多趟读写，实际数值还会更低。

**FlashAttention** 用片上分块（tiling）和重计算，省掉了 $S \times S$ 矩阵的 HBM 读写。效果有多大，可以看 [Dao et al. (2022)](https://arxiv.org/abs/2205.14135) 公开的 A100 实测数据：

- 标准注意力：做 66.6 GFLOPs，搬 40.3 GB，耗时 41.7 ms。
- FlashAttention：因为要重算，浮点运算多了约 13%（75.2 GFLOPs）。但 HBM 流量降到 4.4 GB（缩减约 9 倍），耗时也降到 7.3 ms（提速 5.7 倍）。

[CMU 15-442 Week 5](https://msyscourse.org) 算子在访存斜坡上时，多算一点、少搬很多，就能直接把它推向计算屋顶。

再看**解码阶段**。每一步有 $B$ 条请求，每条请求都用 1 个新的查询向量，把长度为 $S_{\mathrm{ctx}}$ 的历史 KV 缓存扫一遍。各条请求的上下文互相独立，缓存不能共用。所以总运算量和 KV 流量都随 $B$ 和 $S_{\mathrm{ctx}}$ 线性增长：

$$
\mathrm{FLOPs} \approx 4 B S_{\mathrm{ctx}} d_q L,
\qquad
\mathrm{Bytes}_{\mathrm{KV}} \approx 4 B S_{\mathrm{ctx}} d_{kv} L,
\qquad
\mathrm{AI}_{\mathrm{decode,attn}} = \frac{d_q}{d_{kv}}.
$$

<!-- formula-demo:start:kv -->
<FormulaDemo scene="kv" title="KV：为什么 B 和 ctx 被约掉" />

<details>
<summary>预览与独立演示入口</summary>

[![公式动画：KV：为什么 B 和 ctx 被约掉](../../public/demos/chapter1/formula-covers/kv.svg)](https://datawhalechina.github.io/hello-mlsys/demos/chapter1/reader.html#formula-kv)：增加请求和上下文，看计算与流量同倍增长。

</details>
<!-- formula-demo:end:kv -->

两式相除，$B$ 和 $S_{\mathrm{ctx}}$ 都约掉了。对 Qwen3-0.6B（$d_q / d_{kv} = 2$），解码注意力的算术强度恒等于 2。批大小增大，线性层的权重能多复用几次，读 KV 缓存的成本却摊不薄。减少键值头数量（GQA）、压缩 KV 位宽、复用公共前缀（Prefix Cache），都是为了减少这部分带宽占用。

![解码的两类流量对照：左侧同一列 HBM 权重只读取一遍，即被 B=4 个 token 复用，算术强度 AI≈B；右侧两条请求的 KV 缓存各自独立、无法共享，FLOPs 与 Bytes 同时正比于 B×S_ctx，比值中 B 与 S_ctx 相互抵消，AI 恒等于 d_q/d_kv=2。底部标注 KV 接管点：B=16 时 KV 流量 1.88 GB 已超过权重本身 1.19 GB。](./images/fig1-0-reuse-vs-kv.svg)

### 向量与逐元素算子

RMSNorm、LayerNorm、RoPE 和 SiLU 等逐元素算子，对每个元素只做少量浮点运算，却要把整个张量从 HBM 读进来，再把结果写回去（BF16 一读一写约 4 字节/元素）：

$$
\mathrm{FLOPs} \approx O(1)\;\text{FLOP/元素},
\qquad
\mathrm{Bytes} \approx 4\;\text{bytes/元素},
\qquad
\mathrm{AI} \approx 1\text{–}2.
$$

<!-- formula-demo:start:vector -->
<FormulaDemo scene="vector" title="向量算子：读写字节如何计数" />

<details>
<summary>预览与独立演示入口</summary>

[![公式动画：向量算子：读写字节如何计数](../../public/demos/chapter1/formula-covers/vector.svg)](https://datawhalechina.github.io/hello-mlsys/demos/chapter1/reader.html#formula-vector)：调整元素数量与每元素 FLOPs，看带宽下界。

</details>
<!-- formula-demo:end:vector -->

向量管线的拐点是 76，所以这类算子始终是访存受限。单个算子的理论耗时通常不到 10 微秒，看上去可以忽略。但它们逐层执行，如果没有融合，就会带来大量独立的 kernel 发射。批大小较小时，这是固定开销的重要来源。

### 容易误判的两类算子

有两类算子，凭直觉最容易误判成计算受限：

1. **单请求解码线性层（$B = 1$）**：一步要乘遍模型的全部参数（Qwen3-0.6B 约 1.19 GFLOP），看上去运算量很大。但每个权重只用一次，实际 $\mathrm{AI} \approx 1$，几乎全部耗时都花在读 1.19 GB 权重上。
2. **朴素预填充注意力（$S = 512$）**：运算量随 $S^2$ 增长，28 层合计约 60 GFLOP。但 $S \times S$ 中间矩阵要写进 HBM 再读出来，总流量升到约 646 MB。$\mathrm{AI}$ 因此降到约 93，仍远低于 305 的拐点。

两类误判的原因相同：只数了浮点运算，没有数这些运算搬了多少字节。

## 1.3 从单算子到整步：合成、缩放与瓶颈切换

### 逐组件合成的不等式

估算完整一步的标称耗时，要先对每个组件取计算耗时和访存耗时的较大者，再把各组件相加：

$$
t_{\mathrm{step}} = \sum_{c} \max\!\left(t_{\mathrm{compute}, c},\; t_{\mathrm{memory}, c}\right) + T_{\mathrm{fixed}}.
$$

<!-- formula-demo:start:compose-step -->
<FormulaDemo scene="compose-step" title="逐组件合成 step 时间" />

<details>
<summary>预览与独立演示入口</summary>

[![公式动画：逐组件合成 step 时间](../../public/demos/chapter1/formula-covers/compose-step.svg)](https://datawhalechina.github.io/hello-mlsys/demos/chapter1/reader.html#formula-compose-step)：让两个组件绑定不同资源，逐步查看总时间。

</details>
<!-- formula-demo:end:compose-step -->

如果不拆组件，先把整步的计算耗时和访存耗时分别加起来，再取一次 $\max$，结果在数学上一定小于或等于上面的值：

$$
\sum_{c} \max\!\left(t_{\mathrm{compute}, c},\; t_{\mathrm{memory}, c}\right) \;\ge\; \max\!\left(\sum_{c} t_{\mathrm{compute}, c},\; \sum_{c} t_{\mathrm{memory}, c}\right).
$$

<!-- formula-demo:start:inequality -->
<FormulaDemo scene="inequality" title="Σmax ≥ maxΣ：低估发生在哪里" />

<details>
<summary>预览与独立演示入口</summary>

[![公式动画：Σmax ≥ maxΣ：低估发生在哪里](../../public/demos/chapter1/formula-covers/inequality.svg)](https://datawhalechina.github.io/hello-mlsys/demos/chapter1/reader.html#formula-inequality)：对比逐组件结果与整段错误重叠。

</details>
<!-- formula-demo:end:inequality -->

只有所有组件都卡在同一种资源上，等号才成立（全是访存受限，或全是计算受限）。只要不同组件分处拐点两侧，合并计算就等于假设组件 A 闲着的带宽可以提前借给后面的组件 B，总耗时会被系统性地低估。

::: details 双组件数值反例

设组件 A 的计算耗时为 8 ms、访存耗时为 2 ms（计算受限）。组件 B 正好反过来，计算耗时为 2 ms、访存耗时为 8 ms（访存受限）。两者依次执行，正确的标称下界是 $\max(8, 2) + \max(2, 8) = 16\;\text{ms}$。如果先求和，总计算耗时和总访存耗时都是 10 ms，再取 $\max$ 只得到 10 ms，低估了 6 ms。

:::

![逐组件合成与整段合并合成的数值反例：组件 A 计算受限（t_comp=8 ms、t_mem=2 ms），组件 B 访存受限（t_comp=2 ms、t_mem=8 ms）。左面板按「组件内取 max、组件间求和」得到 16 ms 并画出依次执行的时间线；右面板先求和再取一次 max 得到 10 ms，等价于假设 A 空闲的带宽可被 B 提前借用，系统性低估 6 ms（37.5%）。](./images/fig1-0-compose-max-sum.svg)

### 单步解码拆解与模型缩放

现在拿 Qwen3-0.6B 在 RX 9070 XT 上的单步解码，逐个组件算一遍（$B = 1$，上下文长度 $\mathrm{ctx} = 1024$，标称下界 $\eta = 1$）：

| 组件 | 运算量 FLOPs | HBM 流量 Bytes | 算术强度 AI | $t_{\mathrm{comp}}$ | $t_{\mathrm{mem}}$ | $t_c$ | 瓶颈判定 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| GEMM（线性层 + LM head） | $1.19 \times 10^9$ | $1.19\;\text{GB}$ | $1.0$ | $6.1\;\mu\text{s}$ | $1.86\;\text{ms}$ | $1.86\;\text{ms}$ | 访存受限 |
| Attention（KV 遍历） | $2.3 \times 10^8$ | $117\;\text{MB}$ | $2.0$ | $1.2\;\mu\text{s}$ | $0.18\;\text{ms}$ | $0.18\;\text{ms}$ | 访存受限 |
| Element-wise（Norm/RoPE/SiLU） | $<10^7$ | $<1\;\text{MB}$ | $1\text{–}2$ | $<0.1\;\mu\text{s}$ | $<0.002\;\text{ms}$ | $\approx 0$ | 访存受限 |
| **整步合计（标称下界）** | — | — | — | — | — | **$\approx 2.05\;\text{ms} + T_{\mathrm{fixed}}$** | 全组件访存受限 |

这 2.05 ms 里，线性层读权重占了 91%（1.86 ms），对应的单请求理论吞吐上限约 430–500 tok/s。$B = 1$ 时，单步耗时几乎由 $2P / \mathrm{BW}_{\mathrm{peak}}$ 决定。所以在同一块 GPU 上，单请求解码的吞吐上限近似与参数量 $P$ 成反比：

| 模型 | BF16 权重大小 | 单步下界（$B=1, \mathrm{ctx}=1024$） | 理论吞吐上限 |
| --- | ---: | ---: | ---: |
| Qwen3-0.6B | $1.19\;\text{GB}$ | $\approx 2.0\;\text{ms}$ | $\approx 430\text{–}500\;\text{tok/s}$ |
| Qwen3-1.7B | $\approx 3.4\;\text{GB}$ | $\approx 5.3\;\text{ms}$ | $\approx 180\text{–}190\;\text{tok/s}$ |
| Qwen3-4B | $\approx 8.0\;\text{GB}$ | $\approx 12.5\;\text{ms}$ | $\approx 80\;\text{tok/s}$ |

想少花时间读权重，从公式上看只有两条路：让每个权重少占几个字节（模型量化，见[第 4 章](/part1-modeling/chapter4/)），或者让更多请求一起处理，把同一份权重多用几次。

### 批大小曲线：权重复用与 KV 接管

模型还是 Qwen3-0.6B，$\mathrm{ctx} = 1024$ 不变，把解码批大小 $B$ 从 1 提高到 4，再到 16。权重每步只读一遍，线性层的访存下界几乎不变，维持在 1.86–1.91 ms。但每条请求都要读自己的 KV 缓存，所以注意力的耗时随 $B$ 线性增长（0.18 → 0.73 → 2.94 ms）：

| 批大小 $B$ | GEMM AI | KV 流量 | $t_{\mathrm{step}}$ 下界 | 聚合吞吐上限 | 单请求吞吐上限 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.0 | 117 MB | $\approx 2.1\;\text{ms}$ | $\approx 480\;\text{tok/s}$ | $\approx 480\;\text{tok/s}$ |
| 4 | 4.0 | 469 MB | $\approx 2.6\;\text{ms}$ | $\approx 1,540\;\text{tok/s}$ | $\approx 385\;\text{tok/s}$ |
| 16 | 16.0 | 1.88 GB | $\approx 4.9\;\text{ms}$ | $\approx 3,300\;\text{tok/s}$ | $\approx 206\;\text{tok/s}$ |

批大小从 1 增到 16，同一份权重被 16 个 token 复用，聚合吞吐上限提高了 6.8 倍（480 → 3,300 tok/s）。[第 5 章](/part2-serving/chapter5/)的连续批处理能提升服务容量，硬件上的原因就在这里。

与此同时，单请求吞吐上限从 480 降到 206 tok/s。到 $B = 16$ 时，KV 缓存流量（1.88 GB）已经超过模型权重（1.19 GB），成了整步最大的访存成本。如果只用一句“整步 $\mathrm{AI} \approx B$”概括解码，就看不到这个变化：批大小到了中等，主要成本已经从读权重变成读 KV 缓存。

### 预填充序列曲线与阶段不对称

还是这块卡和 Qwen3-0.6B，再看单请求（$b = 1$）预填充的耗时怎样随输入长度 $S$ 变化（激活按未融合计数，约 0.8 MB/token）：

| 输入长度 $S$ | GEMM $t_{\mathrm{comp}}$ | GEMM $t_{\mathrm{mem}}$ | GEMM 判定 | Attention $t_c$（按 FlashAttention 计） | $t_{\mathrm{step}}$ 下界 | 整步主导瓶颈 |
| ---: | ---: | ---: | --- | ---: | ---: | --- |
| 128 | $0.58\;\text{ms}$ | $\approx 1.4\text{–}1.5\;\text{ms}$ | 访存受限 | $0.07\;\text{ms}$（访存） | $\approx 1.5\;\text{ms}$ | 访存（读权重） |
| 512 | $2.3\;\text{ms}$ | $\approx 2.0\;\text{ms}$ | 计算（贴边） | $0.31\;\text{ms}$（计算，$\mathrm{AI}\approx 341$） | $\approx 2.7\;\text{ms}$ | 计算（GEMM） |
| 2048 | $9.3\;\text{ms}$ | $\approx 4.0\;\text{ms}$ | 计算受限 | $4.9\;\text{ms}$（计算，$\mathrm{AI}\approx 1365$） | $\approx 14\;\text{ms}$ | 计算（GEMM + Attn） |

把解码和预填充的表放在一起看，同一个模型在两个阶段卡的地方不一样，这叫推理负载的**阶段不对称**（phase asymmetry）。常规解码（$B \le 16$）和短预填充（$S = 128$）都是访存受限。输入长度跨过交叉长度 $S^* \approx 300\text{–}450$ 后，预填充转为计算受限。到 $S = 2048$ 时，注意力的 $S^2$ 项已经占到整步耗时的三分之一以上。

一个阶段缺带宽，另一个阶段缺算力。后面讲混合批调度和预填充/解码分离（PD 分离）时，还会反复用到这一点。

## 1.4 用解析模拟器做预测

模型规模、批大小、输入长度和硬件参数一组合，就有几十种配置。逐一上真机太费时间，设备也不一定够。所以我们把 1.1–1.3 节的逐组件计数和 Roofline 公式写成**解析模拟器**，在 CPU 上用毫秒级时间把所有配置算完。先找出关键的交叉点，再挑少数信息量最大的配置上真机检验。

本课程的计算方法参考了 Harvard CS249r 教材配套的开源建模工具 [mlsysbook.ai（MLSys·im）](https://mlsysbook.ai)。在同一套逐组件 FLOPs/Bytes 计数之上，我们还配套了确定性服务模拟器 [mlsys-simulator](https://github.com/eyuansu62/mlsys-simulator)，后续章节会用它研究连续批处理、KV 显存压力和多卡并行。用解析模拟器之前，先分清哪些结果能信、哪些还要确认：

- **可以依赖的结果**：每个组件卡在哪里（计算受限或访存受限），交叉点在哪里（$B^*$ 与 $S^*$），以及不同配置之间谁快谁慢。
- **需要真机校准或确认的结果**：绝对毫秒数和输出质量。没有校准（$\eta = 1, T_{\mathrm{fixed}} = 0$）时，毫秒数只是标称下界，真实执行通常慢 $1.5\text{–}2\times$ 以上。解析模型也只数运算量和字节数，不预测输出质量，所以量化等改动对精度的影响，必须由真机评测确认。

上真机之前，先按标称参数写下预测值，再拿实测逐项对照。这样就不会事后调参数去凑实测，也才能看清两者差在哪里：是硬件效率，是框架实现，还是调度机制。

## 1.5 真机锚定：当理论下界遇上真实 GPU

现在把 1.2 和 1.3 节的标称预测，拿到 **AMD Radeon RX 9070 XT**（PyTorch + ROCm，BF16，SDPA 后端）上检验。这里先不拟合硬件效率 $\eta$，校准和留出验证放在[第 2 章](/part1-modeling/chapter2/)。我们只问两个问题：标称预测是不是严格构成真实耗时的下界？实测和下界的差距来自哪里？

### 单算子的下界检验

先单独测三个代表性算子，排除整网逐层调度的干扰（原始数据见 `code/part1-modeling/chapter1/results/ops_9070xt.json`）：

| 算子配置 | 算术强度 AI | 标称下界（ms） | 真机实测（ms） | 实测 / 下界 | 差距来自哪里 |
| --- | ---: | ---: | ---: | ---: | --- |
| Matmul $4096^3$（BF16） | $1365.3$ | $0.70$（计算） | $1.06$ | $1.5\times$ | 实测 $130.2 / 195\;\text{TFLOPS}$，矩阵效率 $\eta_{\mathrm{gemm}} \approx 67\%$ |
| LayerNorm $S=2048, d=1024$ | $1.0$ | $0.013$（访存） | $0.027$ | $2.1\times$ | 实测 $307.1 / 640\;\text{GB/s}$，小算子带宽利用率 $48\%$ |
| Attention Fused（28 层，$S=512$） | $256.0$ | $0.37$（访存） | $1.63$ | $4.4\times$ | AI 低于 305，实测仅约 144/640 GB/s；按 MHA 16/16 计数 + kernel 效率 + 发射开销 |
| Attention Naive MATH（28 层，$S=512$） | $85.3$ | $1.10$（访存） | $15.31$ | $13.9\times$ | 物化 $S \times S$ 矩阵 + Softmax 多趟 HBM 读写 + 实现开销 |

把标称下界（空心点）和实测结果（实心点）画在同一张 RX 9070 XT 双屋顶图上：

![RX 9070 XT 双屋顶图，横轴为算术强度，纵轴为可达算力。空心点表示标称下界，实心点表示 Matmul、LayerNorm 与两种 Attention 实现的真机实测位置，所有实测点均落在对应屋顶之下。](./images/fig1-roofline.png)

所有实测点都落在对应的屋顶之下，说明标称模型给出的确实是下界。大矩阵乘达到标称矩阵算力的 67%，单个 LayerNorm 达到标称显存带宽的 48%。

再看 28 层、$S = 512$ 的注意力。强制关掉融合、走 MATH 后端，耗时 15.31 ms；用默认的 ROCm fused kernel，耗时 1.63 ms，提速 9.4 倍。这直接印证了省掉 $S \times S$ 中间矩阵 HBM 读写的收益。

::: details 为什么图中 Attention 单算子的 AI 是 256 / 85，而非 1.2 节的 341 / 93？

这套环境的 ROCm fused SDPA kernel 要求查询头和键值头数量相等（MHA 16/16），所以单算子测试用的是 16/16 等头。每层读写 4 个一样大的张量（$Q, K, V, O$），理想 $\mathrm{AI} = S / 2 = 256$，朴素版 $\mathrm{AI} = 85.3$。

全模型推理时，Qwen3-0.6B 用的是 16q/8kv 的 GQA。框架会先执行 `repeat_kv`，把 K/V 展开成 16 头，再调用 fused kernel。按 $B = 1, \mathrm{ctx} = 1024$ 估算，展开这一步会多出约 352 MB 的 HBM 读写（对应约 0.55 ms 标称带宽时间）。这是框架实现带来的计数差异。

:::

### 全模型实测与层数相关的耗时地板

接着测完整模型。在 PyTorch eager 模式下，分别测 Qwen3-0.6B、1.7B 和 4B 的单步解码与预填充耗时（数据见 `code/part1-modeling/chapter1/results/qwen_9070xt.json`）：

| 配置 | 标称下界（ms） | 真机实测（ms） | 实测 / 下界 | 现象 |
| --- | ---: | ---: | ---: | --- |
| 0.6B · Decode $B=1, \mathrm{ctx}=1024$ | $2.0$ | $29.30$ | $14.7\times$ | 远高于 2.0 ms 的读权重下界 |
| 0.6B · Decode $B=4, \mathrm{ctx}=1024$ | $2.6$ | $29.43$ | $11.3\times$ | $B$ 增至 4 倍，单步耗时只增加 $0.13\;\text{ms}$ |
| 0.6B · Decode $B=16, \mathrm{ctx}=1024$ | $4.9$ | $29.58$ | $6.0\times$ | $B$ 增至 16 倍，单步耗时只增加 $0.28\;\text{ms}$ |
| 1.7B · Decode $B=1, \mathrm{ctx}=1024$ | $5.3$ | $29.74$ | $5.6\times$ | 权重增至 $2.9\times$，耗时与 0.6B 几乎一致 |
| 4B · Decode $B=1, \mathrm{ctx}=1024$ | $12.5$ | $39.35$ | $3.1\times$ | 耗时比 $39.35 / 29.30 = 1.34$，接近层数比 $36 / 28 = 1.29$ |
| 0.6B · Prefill $S=128$ | $1.5$ | $30.13$ | $20.1\times$ | 停在约 30 ms 的固定开销上 |
| 0.6B · Prefill $S=512$ | $2.7$ | $32.01$ | $11.9\times$ | 相对 $S=128$ 增加 $1.88\;\text{ms}$ |
| 0.6B · Prefill $S=2048$ | $14.0$ | $52.57$ | $3.8\times$ | 相对 $S=128$ 增加 $22.44\;\text{ms}$，为下界增量（$12.5\;\text{ms}$）的 $1.8\times$ |
| 1.7B · Prefill $S=512$ | $\approx 7.8$ | $37.46$ | $4.8\times$ | 固定开销之上，再加模型计算的增量 |
| 4B · Prefill $S=512$ | $\approx 18.5$ | $62.44$ | $3.4\times$ | 固定开销之上，再加模型计算的增量 |

把实测和标称下界放在一起，按模型规模、批大小和输入长度画成三张图：

![模型缩放对比：横轴为 Qwen3-0.6B、1.7B 和 4B 的参数量，纵轴为解码 B=1 单步耗时。实测点位于下界线之上，但 0.6B 与 1.7B 几乎持平，4B 仅按层数比例抬升。](./images/fig4-scaling.png)

![批大小曲线对比：Qwen3-0.6B 在 ctx=1024、B=1/4/16 下的单步耗时与吞吐。实测单步耗时近乎水平，聚合吞吐随 B 近似线性上升。](./images/fig2-batching.png)

![预填充序列曲线对比：Qwen3-0.6B 在 S=128/512/2048 下的标称下界与实测耗时。实测在短序列处停留在约 30 ms 地板，长序列处的耗时增量与下界增量成比例。](./images/fig3-prefill.png)

对照表格和图，可以看到三个规律：

1. **解码耗时的增幅接近层数比，远小于权重比。** 0.6B 和 1.7B 都是 28 层，权重相差近 3 倍，解码耗时却都停在 29.3–29.7 ms。4B 有 36 层，耗时升到 39.35 ms，是 0.6B 的 $1.34\times$。这很接近层数比 $36/28 = 1.29$，离权重比 $8.0 / 1.19 = 6.7$ 很远。
2. **批大小从 1 到 16，单步耗时几乎不变。** 0.6B 解码的单步耗时只增加 0.28 ms，聚合吞吐因此从 34.1 tok/s 升到 540.9 tok/s（$15.8\times$）。1.3 节预测读 KV 缓存会拉高单步耗时，但在端到端耗时里并没有出现。
3. **长输入的增长仍符合 Roofline。** 预填充从 $S = 128$ 增到 $S = 2048$，扣掉 30 ms 的固定开销后，实测增量（22.44 ms）是下界增量（12.5 ms）的 1.8 倍。这说明 GPU 侧的耗时仍按 Roofline 的规律增长，只是在短输入和小批解码时，被约 29 ms 的固定开销盖住了。

### 隔离诊断：识别 CPU 发射瓶颈

这 29 ms 的固定开销从哪里来？我们对 Qwen3-0.6B（$B = 1, \mathrm{ctx} = 1024$）做四组隔离测量，逐个排除可能的原因（数据见 `code/part1-modeling/chapter1/results/launch_diag_9070xt.json`）：

| 诊断项 | 测量方式 | 直接观测值 | 排除或确认的因素 |
| --- | --- | ---: | --- |
| A. 逐步同步 | 每步结束后强制同步等待 GPU | $28.92\;\text{ms/步}$ | 基线端到端耗时 |
| B. 32 步突发 | 连续提交 32 步后仅同步一次 | $28.67\;\text{ms/步}$ | 去掉每步同步后耗时几乎不变，排除同步等待主导 |
| C. 纯 CPU 入队 | 仅计 CPU 端发射 kernel 的耗时，不等待 GPU | $29.54\;\text{ms/步}$ | CPU 发射速率本身已达约 29 ms/步 |
| D. Profiler 剖析 | 统计单步 kernel 总数与 GPU 自身执行时间之和 | $1591\;\text{个 kernel}$，$12.29\;\text{ms}$ | GPU 实际忙碌比例约 43%（$12.29 / 28.92$），其余时间在等任务 |

由 C 和 D 两项，可以算出每个 kernel 的平均开销。在 PyTorch eager 模式下，28 层的模型每解码 1 个 token，CPU 要逐个发射 1591 个小 kernel：

- CPU 发射一个 kernel，平均约 18.6 微秒（$29.54\;\text{ms} / 1591$）。
- GPU 执行一个 kernel，平均只要 7.7 微秒（$12.29\;\text{ms} / 1591$）。

CPU 发射得比 GPU 执行得慢，所以 GPU 有一半以上的时间在等任务。这时，1.1 节公式里的固定开销 $T_{\mathrm{fixed}} \approx 18.6\,\mu\text{s} \times 1591 \approx 29\;\text{ms}$ 已经不能忽略，单步耗时主要由它决定。

![CPU 发射瓶颈时间线：上方 CPU 发射行中 kernel 背靠背填满命令队列（平均约 18.6 µs/核），下方 GPU 执行行中每个 kernel 只跑约 7.7 µs，执行块之间是等待下一个 kernel 下发的空档，GPU 忙碌比例仅 43%。底部四张卡片给出 A/B/C/D 隔离测量：逐步同步 28.92 ms、32 步突发 28.67 ms、纯 CPU 入队 29.54 ms、Profiler 统计 1591 个 kernel 与 GPU 自身时间合计 12.29 ms。](./images/fig1-0-launch-starve.svg)

这也解释了单步耗时为什么与层数成正比：层数越多，kernel 就越多，CPU 发射的时间也越长。到了 $S = 2048$ 的预填充，单个矩阵乘和注意力 kernel 在 GPU 上要执行很久，超过了 CPU 发射的时间。GPU 重新跑满，耗时增量又回到 Roofline 预测的规律上。

### 实测对后续校准的约束

这组诊断也划清了性能建模的边界：这 29 ms 的发射开销是 PyTorch eager 模式下的现象，不能直接套到所有推理框架上。生产级推理引擎会用 CUDA Graphs / HIP Graphs 和算子融合，把上千个小 kernel 合并成极少数几次发射，从而压低 $T_{\mathrm{fixed}}$。

校准之前，也要先把发射开销分出来。如果直接用 2.0 ms 的下界除以 29.30 ms 的端到端耗时，就会得出“GPU 显存带宽利用率只有 7%”，把 CPU 发射慢误算成 GPU 带宽没用满。在[第 2 章](/part1-modeling/chapter2/)，我们会先用性能剖析分离出真实的 GPU 执行时间，再拟合效率参数 $\eta$，并做留出验证。

## 实验：从单个算子到整步解码

只看矩阵乘法的速度，能预测一次解码要多久吗？用 1.5 节的三组数据检验你的判断。

1. 用矩阵乘法的运算量除以实测时间，算出它达到了峰值算力的百分之几。再用同样的思路求 LayerNorm 的带宽利用率。
2. 把模型从 0.6B 换到 1.7B，权重增加到约 2.9 倍。如果每步耗时完全由读取权重决定，解码耗时应该怎样变化？对照实测值，找出这个假设解释不了的现象。
3. 查出每步 GPU 实际工作的时间和整步耗时，算出 GPU 忙碌比例。结合连续提交多步的结果，判断减少同步等待能否显著加快解码。

## 练习

1. 某 GPU 的 BF16 矩阵峰值为 312 TFLOPS，FP32 向量峰值为 19.5 TFLOPS，标称显存带宽为 2,000 GB/s。分别计算该卡在两条管线上的 Roofline 拐点 $\mathrm{AI}^*$。若一个 BF16 矩阵乘的算术强度为 120 FLOP/byte，它属于计算受限还是访存受限？
2. 沿用第 1 题的硬件参数。按 1.2 节的计数约定，计算一个 BF16 矩阵乘（$M = 16, K = 4096, N = 4096$）的 $\mathrm{FLOPs}$、HBM $\mathrm{Bytes}$、算术强度 $\mathrm{AI}$ 和标称耗时下界（$\eta = 1, T_{\mathrm{fixed}} = 0$）。保持 $K$ 和 $N$ 不变，$M$ 增大到多少时，这个算子恰好跨过矩阵管线的拐点？
3. 在 Qwen3-0.6B（$d_q = 2048, d_{kv} = 1024$，权重 1.19 GB）的解码阶段，上下文长度固定为 $\mathrm{ctx} = 1024$（单条请求 KV 流量约 117 MB），批大小从 $B = 1$ 增大到 $B = 32$。分别说明线性层 GEMM 与解码 Attention 的算术强度如何变化，并计算 $B = 32$ 时两者的 HBM 流量，判断哪一项占主导。
4. 某模型采用多头注意力（MHA，查询头与键值头均为 32，单头维度 $d_{\mathrm{head}} = 128$）。在 BF16 朴素实现（中间矩阵写一次、读一次）下，当输入长度 $S \to \infty$ 时，其算术强度的极限是多少？若改为分组查询注意力（GQA，32 个查询头共享 4 个键值头），解码阶段 Attention 的算术强度是多少？
5. 一个前向步骤包含两个串行执行的组件：组件 1 的计算耗时为 12 ms、访存耗时为 3 ms；组件 2 的计算耗时为 2 ms、访存耗时为 10 ms。求正确的逐组件标称下界；若错误地先将两者的计算耗时与访存耗时分别求和再取 $\max$，会低估多少毫秒？
6. 在 1.5 节的真机数据中，Qwen3-0.6B 在 $B = 16$ 时的实测单步耗时为 29.58 ms，几乎与 $B = 1$（29.30 ms）相同，但聚合吞吐从 34.1 tok/s 升至 540.9 tok/s。解释为何单步耗时几乎不变时聚合吞吐仍能提高近 16 倍；这组数据能否说明 GPU 侧在 $B = 16$ 时没有增加 KV 缓存读取耗时？
7. 某次测试在 PyTorch eager 模式下测得单步解码耗时为 30 ms，而按权重大小与标称带宽算出的访存下界为 2 ms。有人据此推断“该模型在 GPU 上的有效显存带宽利用率只有 $2 / 30 \approx 6.7\%$”。指出这一推断的错误之处，并说明应补充哪两项测量来验证真正的瓶颈。

::: details 参考答案

1. 矩阵管线拐点 $\mathrm{AI}^*_{\mathrm{mat}} = 312 \times 10^{12} / (2000 \times 10^9) = 156\;\text{FLOP/byte}$；向量管线拐点 $\mathrm{AI}^*_{\mathrm{vec}} = 19.5 \times 10^{12} / (2000 \times 10^9) = 9.75\;\text{FLOP/byte}$。由于 $120 < 156$，该矩阵乘属于访存受限。
2. $\mathrm{FLOPs} = 2 \times 16 \times 4096 \times 4096 \approx 5.37 \times 10^8$；$\mathrm{Bytes} = 2 \times (16 \times 4096 + 4096 \times 4096 + 16 \times 4096) \approx 3.38 \times 10^7\;\text{B}$（约 33.8 MB）。由此得 $\mathrm{AI} \approx 15.9\;\text{FLOP/byte} < 156$，属于访存受限；标称下界 $t_{\mathrm{mem}} \approx 3.38 \times 10^7 / (2 \times 10^{12}) \approx 16.9\;\mu\text{s}$。令 $2MNK / [2(NK + M(K+N))] = 156$，代入 $K = N = 4096$ 解得 $M \approx 169$（粗略近似为拐点值 156）。
3. 线性层 GEMM 的 $\mathrm{AI} \approx B$，随 $B$ 从 1 线性增至 32；解码 Attention 的 $\mathrm{AI} = d_q / d_{kv} = 2$，不随 $B$ 变化。在 $B = 32$ 时，权重流量仍为 1.19 GB，而 KV 缓存流量达到 $32 \times 117\;\text{MB} \approx 3.74\;\text{GB}$，KV 遍历成为最大的访存成本。
4. 朴素实现的大 $S$ 极限 $\mathrm{AI}_{\mathrm{naive}} \to d_q / n_q = d_{\mathrm{head}} = 128\;\text{FLOP/byte}$。改为 32q/4kv 的 GQA 后，解码阶段 Attention 的 $\mathrm{AI} = d_q / d_{kv} = 32 / 4 = 8\;\text{FLOP/byte}$。
5. 正确的逐组件下界为 $\max(12, 3) + \max(2, 10) = 22\;\text{ms}$。若先分别求和再取 $\max$，得到 $\max(12 + 2,\; 3 + 10) = 14\;\text{ms}$，低估了 8 ms。
6. 聚合吞吐等于 $B / t_{\mathrm{step}}$。$t_{\mathrm{step}}$ 主要由约 29 ms 的 CPU 发射开销决定，随 $B$ 几乎不变，而每步产出的 token 数变为 16 倍，所以聚合吞吐提高近 16 倍。这不能说明 GPU 侧没有增加 KV 流量：KV 缓存读取耗时确实在 GPU 侧增长（约 12 ms 尺度内），只是还没超过 29 ms 的发射开销，在端到端耗时里看不出来。
7. 错误在于把 30 ms 的端到端耗时全部算成 GPU 访存耗时，忽略了 $T_{\mathrm{fixed}}$，尤其是 eager 模式下的 CPU kernel 发射开销。应补充两项测量：① 测量纯 CPU 入队耗时，或连续提交多步、中途不同步时的平均步长，判断耗时是否受限于 CPU 发射；② 用 profiler 统计单步 kernel 数和 GPU 自身执行时间（`gpu_self_ms`），再用真实的 GPU 执行时间评估显存带宽利用率。

:::
