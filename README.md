<div align="center">
  <img src="./docs/public/images/head.png" alt="Hello MLSys：连接设备，搭建平台，让每一份 AI 算力更高效" width="100%">
  <p><strong>连接设备，搭建平台，让每一份 AI 算力更高效 🚀</strong></p>
</div>

<div align="center">

*单机部署 · 服务评测 · 单机优化 · 多机服务 · 进阶协同*

<p align="center">
  <a href="./README_en.md"><img alt="English" src="https://img.shields.io/badge/English-d9d9d9"></a>
  <a href="./README.md"><img alt="简体中文" src="https://img.shields.io/badge/简体中文-d9d9d9"></a>
</p>

</div>

<div align="center">

<a href="https://datawhalechina.github.io/hello-mlsys/"><img alt="在线阅读" src="https://img.shields.io/badge/%F0%9F%9A%80_%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-%E5%AE%8C%E6%95%B4%E6%95%99%E7%A8%8B-ed1941?logo=amd&logoColor=white&labelColor=1a1a1a" height="28"></a> | <a href="https://datawhalechina.github.io/hello-mlsys/curriculum/"><img alt="全书目录" src="https://img.shields.io/badge/%F0%9F%93%9A_%E5%85%A8%E4%B9%A6%E7%9B%AE%E5%BD%95-%E7%AB%A0%E8%8A%82%E5%AF%BC%E8%88%AA-ed1941?logo=amd&logoColor=white&labelColor=1a1a1a" height="28"></a> | <a href="https://github.com/datawhalechina/hello-rocm"><img alt="hello-rocm AI 入门实践" src="https://img.shields.io/badge/%F0%9F%9B%A0%EF%B8%8F_hello--rocm-AI_%E5%85%A5%E9%97%A8%E5%AE%9E%E8%B7%B5-1a73e8?logo=github&logoColor=white&labelColor=1a1a1a" height="28"></a> | <a href="https://datawhalechina.github.io/hello-rocm/zh/cloud/amd-radeon-cloud"><img alt="AMD Radeon Cloud 云算力" src="https://img.shields.io/badge/%E2%98%81%EF%B8%8F_AMD_Radeon_Cloud-%E4%BA%91%E7%AE%97%E5%8A%9B-00a3e0?logo=amd&logoColor=white&labelColor=1a1a1a" height="28"></a> | <a href="https://datawhalechina.github.io/hello-rocm/zh/cloud/aup-learning-cloud"><img alt="AUP Learning Cloud 端侧算力" src="https://img.shields.io/badge/%E2%98%81%EF%B8%8F_AUP_Learning_Cloud-%E7%AB%AF%E4%BE%A7%E7%AE%97%E5%8A%9B-00a3e0?logo=amd&logoColor=white&labelColor=1a1a1a" height="28"></a> | <a href="https://github.com/datawhalechina/hello-gpu"><img alt="hello-gpu GPU 计算优化" src="https://img.shields.io/badge/%E2%9A%A1_hello--gpu-GPU_%E8%AE%A1%E7%AE%97%E4%BC%98%E5%8C%96-1a73e8?logo=github&logoColor=white&labelColor=1a1a1a" height="28"></a>

</div>

<p align="center">
  <img src="./docs/public/aup-logo.png" alt="AMD University Program" height="44">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="./docs/public/rocm-logo.png" alt="AMD ROCm" height="44">
</p>

> [!CAUTION]
> ⚠️ Alpha 内测版本警告：此为早期内部构建版本，尚不完整且可能存在错误，欢迎大家提 Issue 反馈问题或建议。

&emsp;&emsp;🎓 **和新加坡国立大学（NUS）的同学一起学 MLSys！** 本项目由 NUS 的同学参与共建，也会和更多 NUS 同学一起边学边做。欢迎你加入我们，在 AMD 设备上从一台机器的模型服务，走到多人共享的 LLM 服务平台。

&emsp;&emsp;模型能跑起来以后，接下来通常要把它变成别人也能用的服务：一台机器能扛多少并发，首 token 要等多久、生成够不够快，量化、批处理、KV Cache 和框架参数怎么配，几台机器又该怎么接成一个共享的服务。

&emsp;&emsp;这些问题都牵涉模型、硬件、框架配置、负载和服务目标之间的取舍，靠反复试错既慢又费机时。

&emsp;&emsp;hello-mlsys 想帮你少走这些弯路。教程基于 AMD 硬件，主线用 Linux 上的 vLLM，llama.cpp 用来做对照实验和端侧部署；SGLang 作为选读，放在第 6 章的框架对比里。全书围绕一个问题：

> 给定设备、任务和服务目标，模型精度、推理框架和资源配置该怎么选，整体服务才更高效？

&emsp;&emsp;具体做法是先预测、再实测。调参之前，用模拟器 [mlsys-simulator](https://github.com/eyuansu62/mlsys-simulator) 估出性能、显存和容量的大致边界，并把预测记下来；然后只挑几组最能说明问题的配置上 AMD 真机测，解释偏差、校准模型，最后做配置决策。

&emsp;&emsp;三个实战章（第 6.1、6.2、8.1 章）有一个配套的 Agent 学习工作台 [hello-mlsys-lab](https://github.com/taowangcheng/hello-mlsys-lab)，目前还在开发和测试。学员在本地课程页或终端里和 AI 助手对话，讨论设计任务，用 [mlsys-simulator](https://github.com/eyuansu62/mlsys-simulator) 跑仿真、规划实验，再把仿真和实测结果放在一起比较。接入 AMD 沙盒之前，真机测量用的是替身数据。

&emsp;&emsp;**这不是一本推理框架的使用手册。学完以后，你应该能自己把模型部署成服务，用统一的口径评测它，找到瓶颈并调优，也知道什么时候该加机器、怎么加。任何人都可以提出 issue 或是提交 PR，共同构建维护这个项目。**

### AMD Hello 系列

&emsp;&emsp;hello-mlsys 是 AMD Hello 系列的三个项目之一，另外两个是 hello-rocm 和 hello-gpu。三个项目可以分开学，也可以用同一个模型串起来：在 hello-rocm 里训练、微调和使用模型，在 hello-gpu 里理解并优化它的计算，再在 hello-mlsys 里把它部署成共享服务。

| 项目 | 标语 | 核心定位 |
| ---- | ---- | ---- |
| [**hello-rocm**](https://github.com/datawhalechina/hello-rocm) | 每个 AI 小白，从零开始，动手实践的第一站。 | 基于 AMD 平台的 AI 与 Agentic AI 入门实践手册 |
| [**hello-gpu**](https://github.com/datawhalechina/hello-gpu) | 看懂 GPU，亲手优化每一次计算。 | 从自己训练的小模型数据类型、GEMM 优化出发，学习 GPU 编程与 Agent 辅助优化 |
| **hello-mlsys**（本项目） | 连接设备，搭建平台，让每一份 AI 算力更高效。 | 以 vLLM 等开源推理框架为案例，学习 LLM 服务部署、性能优化与多机服务构建 |

> &emsp;&emsp;***学习建议：先读[第 0 章 协议与纸面演练](https://datawhalechina.github.io/hello-mlsys/part0-intro/chapter0/)，统一 token、GB/GiB、延迟这些测量口径；再读第 1、2 章，掌握 Roofline、Profile 和校准方法；之后按顺序往下学，学到第 6.1、6.2 和 8.1 章时，用三个实战把前面的方法用起来。手边没有 AMD 显卡的话，第 1 章的 Roofline 预测和第 3 章的显存账本只用 CPU 就能做完。***

## 项目意义

&emsp;&emsp;什么是 MLSys？

> MLSys（Machine Learning Systems）研究怎样让机器学习模型在真实硬件和真实负载上高效、可靠地运行，同时控制成本。放到 LLM 推理上，看的是整套服务能稳定交付多少有效工作，单个请求跑多快只是其中一部分。

&emsp;&emsp;模型越来越大，推理也越来越贵，配置选错的代价跟着变大。现有资料大多只讲到一半：框架教程教你怎么启动，很少解释为什么这样配、换一台机器还成不成立；论文给出的模型，又很少拿去和真机对一对。

&emsp;&emsp;实验平台包括两类 AMD 硬件：独立显卡（Radeon RX 9070 XT、Radeon 7900 系列），单卡就能做真机实验，多卡组合用于并行和集群实验；端侧设备（Ryzen AI Max+ 395），统一内存容量大，适合端侧部署和资源受限场景。书里的评测方法、显存账本、通信模型和排队论换到别的平台同样适用，换硬件只需要换一套参数。

&emsp;&emsp;手边没有设备，也可以用云端环境：[AMD Radeon Cloud](https://datawhalechina.github.io/hello-rocm/zh/cloud/amd-radeon-cloud) 主要提供 Radeon PRO W7900D，常规规格是单卡；[AUP Learning Cloud](https://datawhalechina.github.io/hello-rocm/zh/cloud/aup-learning-cloud) 提供 Ryzen AI Max+ 395 等端侧设备，目前处于内测阶段。注册、积分和启动方法见 hello-rocm 的使用指南。

&emsp;&emsp;***我们希望每一位学习者都能把手边的设备用起来，搭出自己的服务平台，并且说得清每一份算力花在了哪里。***

## 项目受众

&emsp;&emsp;本项目适合以下学习者：

* 已经能在本地跑通模型，希望把它部署成稳定服务、供应用或团队调用的开发者；
* 实验室或团队里有几台 AMD 设备，想搭建多人共享 LLM 服务平台的同学与工程师；
* 想进入 MLSys / AI Infra / 推理优化方向，希望掌握服务评测、性能优化与多机部署方法的学习者；
* 需要为推理服务做容量规划、量化选型或框架选型，却缺少实测依据的开发者；
* 希望了解 AMD GPU / ROCm 生态下 LLM 服务系统的学习者。

> &emsp;&emsp;你不需要有算子开发经验，但最好具备 Python、PyTorch、Linux 基础与英文文档阅读能力；环境安装和模型使用、微调的基础可以先在 hello-rocm 中补齐。

## 项目规划及进展

### 章节与实验覆盖

| 标记 | 含义 |
| :----: | ---- |
| ✅ | 已实测；「模拟器」一列表示已有模拟或估算结果 |
| 🚧 | 进行中 |
| — | 这一章不需要 |

| 章节 | 主题 | 模拟器 | RX 9070 XT | Radeon 7900 系列 | Ryzen AI Max+ 395 |
| ---- | ---- | :----: | :----: | :----: | :----: |
| **第 0 篇：入门** | | | | | |
| [第 0 章](https://datawhalechina.github.io/hello-mlsys/part0-intro/chapter0/) | 定位、硬件图谱、统一测量协议、纸面手算 | — | — | — | — |
| **第 1 篇：建模与校准** | | | | | |
| [第 1 章](https://datawhalechina.github.io/hello-mlsys/part1-modeling/chapter1/) | 用模拟器估算时间，Roofline 与瓶颈 | ✅ | ✅ | 🚧 | ✅ |
| [第 2 章](https://datawhalechina.github.io/hello-mlsys/part1-modeling/chapter2/) | 第一次真机 Profile，用实测样例校准 | ✅ | ✅ | ✅ | ✅ |
| [第 3 章](https://datawhalechina.github.io/hello-mlsys/part1-modeling/chapter3/) | 显存占用估算：模型权重与 KV Cache | ✅ | ✅ | ✅ | ✅ |
| [第 4 章](https://datawhalechina.github.io/hello-mlsys/part1-modeling/chapter4/) | 精度、量化方法与误差预算 | ✅ | ✅ | ✅ | ✅ |
| **第 2 篇：单机服务** | | | | | |
| [第 5 章](https://datawhalechina.github.io/hello-mlsys/part2-serving/chapter5/) | 服务性能与服务质量：延迟、有效吞吐与 SLO 容量 | ✅ | ✅ | ✅ | ✅ |
| [第 6 章](https://datawhalechina.github.io/hello-mlsys/part2-serving/chapter6/) | 推理框架的系统取舍、Profile 与性能分析 | ✅ | ✅ | ✅ | ✅ |
| [第 6.1 章](https://datawhalechina.github.io/hello-mlsys/part2-serving/chapter6-1/) | 实战：端侧部署助手 | ✅ | ✅ | ✅ | ✅ |
| [第 6.2 章](https://datawhalechina.github.io/hello-mlsys/part2-serving/chapter6-2/) | 实战：单机服务满足 SLO | ✅ | ✅ | ✅ | ✅ |
| **第 3 篇：多卡协同** | | | | | |
| [第 7 章](https://datawhalechina.github.io/hello-mlsys/part3-multi-gpu/chapter7/) | 通信代价模型与 Scale-up / Scale-out | ✅ | 🚧 | 🚧 | — |
| [第 8 章](https://datawhalechina.github.io/hello-mlsys/part3-multi-gpu/chapter8/) | 模型并行策略与显存 / 算力拆解 | ✅ | 🚧 | 🚧 | 🚧 |
| [第 8.1 章](https://datawhalechina.github.io/hello-mlsys/part3-multi-gpu/chapter8-1/) | 实战：负载启发的推理集群设计 | ✅ | — | ✅ | — |
| **第 4 篇：选修与案例库** | | | | | |
| [选修](https://datawhalechina.github.io/hello-mlsys/part4-electives/) | 优先选修实验与扩展案例卡 | ✅ | 🚧 | 🚧 | 🚧 |

> Radeon 7900 系列包括 RX 7900 XTX 和 Radeon PRO W7900D。两张卡的数据不能混用，具体型号以各处结果的标注为准。<br>
> 第 8.1 章的真机实验用的是替代模型；选修目前只完成了案例 E12 的纸面校准。

### 项目结构

```
hello-mlsys/
├── docs/                      # VitePress 教程站点源文件
│   ├── part0-intro/           # 第 0 篇：入门
│   ├── part1-modeling/        # 第 1 篇：建模与校准
│   ├── part2-serving/         # 第 2 篇：单机服务
│   ├── part3-multi-gpu/       # 第 3 篇：多卡协同
│   ├── part4-electives/       # 第 4 篇：选修与案例库
│   ├── appendix/              # 附录 A–F
│   ├── curriculum/            # 全书目录（由大纲生成）
│   └── .vitepress/            # 站点配置与全书大纲（outline.mjs）
├── code/                      # 各章实验代码、测量记录与图表脚本
├── notebooks/                 # Notebook 动手学习
└── scripts/                   # 环境配置、构建与检查脚本
```

## 目录

> 章节顺序就是推荐的学习顺序。全书内容覆盖「单机部署、服务评测、单机优化、多机服务、进阶协同」五个模块，其中「单机部署」与「多机服务」正在编写，完成后插入相应位置。第 7、8 章还没有 AMD 多卡通信的实测，用的是模型估算和双卡 V100 的数据。「正文」一列中，✅ 表示初稿已完成，🚧 表示还在写。

| 章节名 | 简介 | 所属模块 | 正文 |
| ---- | ---- | ---- | ---- |
| **第 0 篇：入门** | 先约定怎么估算、怎么测量，再用纸笔算一遍。 | | |
| [第 0 章 协议与纸面演练](./docs/part0-intro/chapter0/index.md) | 教程定位、硬件图谱、统一测量协议、模拟器工具链与能力边界 | 性能分析基础 | ✅ |
| **第 1 篇：建模与校准** | 一个模型在一张卡上能跑多快、占多少显存？先估算，再用真机校准。 | | |
| [第 1 章 模拟器估算、Roofline 与瓶颈](./docs/part1-modeling/chapter1/index.md) · [代码](./code/part1-modeling/chapter1) | Roofline、算术强度、Compute-bound / Memory-bound 判定、计算时间量级估算 | 性能分析基础 | ✅ |
| [第 2 章 第一次真机 Profile 与性能校准](./docs/part1-modeling/chapter2/index.md) · [代码](./code/part1-modeling/chapter2) | 真机准入检查、最小 Profile 跑通、误差归因、校准集与留出验证 | 性能分析基础 | ✅ |
| [第 3 章 显存占用估算：模型权重与 KV Cache](./docs/part1-modeling/chapter3/index.md) · [代码](./code/part1-modeling/chapter3) | 权重显存、KV Cache、激活与碎片开销、最大可服务上下文与并发 | 单机优化 | ✅ |
| [第 4 章 精度、量化方法与误差预算](./docs/part1-modeling/chapter4/index.md) · [代码](./code/part1-modeling/chapter4) | 数值格式、精度 / 延迟 / 显存三维权衡、误差预算分配 | 单机优化 | ✅ |
| **第 2 篇：单机服务** | 从跑通模型到服务用户：请求多了会怎样，框架怎么选？最后做两个单机实战。 | | |
| [第 5 章 服务性能与服务质量](./docs/part2-serving/chapter5/index.md) · [代码](./code/part2-serving/chapter5) | 衡量推理服务的延迟与有效吞吐，按 SLO 判断达标容量和服务余量。比较开环与闭环压测，用排队论分析等待，讲解连续批处理中的请求调度与缓存约束，并通过离散事件模拟预测服务表现。 | 服务评测 | ✅ |
| [第 6 章 推理框架的系统取舍、Profile 与性能分析](./docs/part2-serving/chapter6/index.md) · [代码](./code/part2-serving/chapter6) | 推理框架四条取舍轴、显存先行预筛、并发容量与粗筛外推、框架级 Profile 归因与按约束选型 | 单机优化 | ✅ |
| [第 6.1 章 实战：端侧部署助手](./docs/part2-serving/chapter6-1/index.md) · [代码](./code/part2-serving/chapter6-1) | 资源受限场景下的模型、精度、上下文与 KV 配置选型 | 单机优化 | ✅ |
| [第 6.2 章 实战：单机服务满足 SLO](./docs/part2-serving/chapter6-2/index.md) · [代码](./code/part2-serving/chapter6-2) | 单卡容量规划：显存上界与排队上界、实测拐点与留出验证 | 单机优化 | ✅ |
| **第 3 篇：多卡协同** | 一张卡不够用时，怎么拆模型，通信要付出多少代价？最后设计一个推理集群。 | | |
| [第 7 章 通信代价模型与 Scale-up / Scale-out](./docs/part3-multi-gpu/chapter7/index.md) · [代码](./code/part3-multi-gpu/chapter7) | 节点内与节点间互联、集合通信原语、Ring-AllReduce、α–β 代价模型、张量并行通信占比与真机校准 | 进阶协同 | ✅ |
| [第 8 章 模型并行策略与显存 / 算力拆解](./docs/part3-multi-gpu/chapter8/index.md) · [代码](./code/part3-multi-gpu/chapter8) | DP / TP / PP 切分维度、推理显存红线、TP 通信预算与规模外推、PP 气泡与微批门槛、训练态 FSDP 与综合决策 | 进阶协同 | ✅ |
| [第 8.1 章 实战：负载启发的推理集群设计](./docs/part3-multi-gpu/chapter8-1/index.md) · [代码](./code/part3-multi-gpu/chapter8-1) | 冻结的 deep-research 轨迹上以总墙钟最短为目标：32B/7B 两档模型协作与多种并行策略，先模拟筛选配置，并在 8×W7900D 上用替代模型做全量轨迹真机重放 | 进阶协同 | ✅ |
| **第 4 篇：选修与案例库** | 按兴趣选读，不影响主线。 | | |
| [选修与案例库](./docs/part4-electives/index.md) · [代码](./code/part4-electives) | 优先选修实验与扩展案例卡 | 选修 | 🚧 |
| **附录** |  | | |
| [附录 A 硬件参数](./docs/appendix/appendix-a-hardware/index.md) | 待补充 | —— | 🚧 |
| [附录 B 模型卡](./docs/appendix/appendix-b-model-cards/index.md) | 待补充 | —— | 🚧 |
| [附录 C 术语表](./docs/appendix/appendix-c-glossary/index.md) | 待补充 | —— | 🚧 |
| [附录 D 参考资源](./docs/appendix/appendix-d-references/index.md) | 待补充 | —— | 🚧 |
| [附录 E 社区共建](./docs/appendix/appendix-e-community/index.md) | 待补充 | —— | 🚧 |
| [附录 F 常见失败模式与排查清单](./docs/appendix/appendix-f-troubleshooting/index.md) | 含 rocprofv3 PMC 修复记录 | —— | ✅ |

## 贡献者名单

### 核心贡献者

- 陆遥-指导教师-项目负责人（新加坡国立大学计算机学院助理教授）
- [yuzhou-项目负责人](https://github.com/youyoulyz)（上海科技大学博士在读）
- [秦博文-项目成员](https://github.com/eyuansu62)（新加坡国立大学博士在读，[mlsys-simulator](https://github.com/eyuansu62/mlsys-simulator) 模拟器搭建与校准）
- [Tao Wangcheng-项目成员](https://github.com/taowangcheng)（新加坡国立大学博士在读，[hello-mlsys-lab](https://github.com/taowangcheng/hello-mlsys-lab) 配套 Agent 开发与测试）
- [潘嘉航-项目成员](https://github.com/amdjiahangpan)（AMD 软件工程师）
- [刘伟鸿-项目成员](https://github.com/Weihong-Liu)（Datawhale 成员）
- yanhui-项目成员（新加坡国立大学 MComp 硕士）
- [郑纪言-项目成员](https://github.com/Keyan0412)（新加坡国立大学 MComp 硕士）

> 注：欢迎更多贡献者加入！

### 其他

- 如果有任何想法可以联系我们，也欢迎大家多多提出 issue
- 特别感谢以下为教程做出贡献的同学！
- 感谢 AMD University Program 对本项目的支持！

<div align="center">
  <a href="https://github.com/datawhalechina/hello-mlsys/graphs/contributors">
    <img src="https://contrib.rocks/image?repo=datawhalechina/hello-mlsys" alt="Hello MLSys 项目贡献者" />
  </a>
</div>

## 参与贡献

&emsp;&emsp;欢迎各种形式的贡献，比如：

* 完善或新增教程章节
* 修复错误与 Bug
* 在其他 AMD 设备上复跑实验、补充实测与校准数据
* 分享你在 AMD 设备上部署与优化 LLM 服务的实践经验
* 提出建议与想法

&emsp;&emsp;参与前请先读[贡献指南 CONTRIBUTING.md](./CONTRIBUTING.md)，里面写了内容该放在哪里、章节和实验记录怎么写、怎么在本地预览，以及 PR 流程。

- 如果你发现了一些问题，可以提 Issue 进行反馈；
- 如果你想参与贡献本项目，可以提 Pull Request，我们会尽快 review。

## LICENSE

<a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/"><img alt="知识共享许可协议" style="border-width:0" src="https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-lightgrey" /></a><br />本作品采用<a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/">知识共享署名-非商业性使用-相同方式共享 4.0 国际许可协议</a>进行许可。

---

<div align="center">

**让我们一起连接设备、搭建平台，让每一份 AI 算力更高效！** 💪

Made with ❤️ by the hello-mlsys community

</div>
