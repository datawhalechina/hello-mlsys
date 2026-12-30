<div align="center">
  <img src="./docs/public/images/head_en.png" alt="Hello MLSys: Connect devices, build platforms, make every unit of AI compute more efficient" width="100%">
  <p><strong>Connect devices, build platforms, make every unit of AI compute more efficient 🚀</strong></p>
</div>

<div align="center">

*Single-machine deployment · Serving benchmarks · Single-machine optimization · Multi-machine serving · Advanced collaboration*

<p align="center">
  <a href="./README_en.md"><img alt="English" src="https://img.shields.io/badge/English-d9d9d9"></a>
  <a href="./README.md"><img alt="简体中文" src="https://img.shields.io/badge/简体中文-d9d9d9"></a>
</p>

</div>

<div align="center">

<a href="https://datawhalechina.github.io/hello-mlsys/"><img alt="Read Online" src="https://img.shields.io/badge/%F0%9F%9A%80_Read_Online-Full_Tutorial-ed1941?logo=amd&logoColor=white&labelColor=1a1a1a" height="28"></a> | <a href="https://datawhalechina.github.io/hello-mlsys/curriculum/"><img alt="Curriculum" src="https://img.shields.io/badge/%F0%9F%93%9A_Curriculum-Chapter_Guide-ed1941?logo=amd&logoColor=white&labelColor=1a1a1a" height="28"></a> | <a href="https://github.com/datawhalechina/hello-rocm"><img alt="hello-rocm: AI Hands-on Start" src="https://img.shields.io/badge/%F0%9F%9B%A0%EF%B8%8F_hello--rocm-AI_Hands--on_Start-1a73e8?logo=github&logoColor=white&labelColor=1a1a1a" height="28"></a> | <a href="https://github.com/datawhalechina/hello-gpu"><img alt="hello-gpu: GPU Optimization" src="https://img.shields.io/badge/%E2%9A%A1_hello--gpu-GPU_Optimization-1a73e8?logo=github&logoColor=white&labelColor=1a1a1a" height="28"></a> | <a href="https://datawhalechina.github.io/hello-rocm/zh/cloud/amd-radeon-cloud"><img alt="AMD Radeon Cloud: Cloud GPUs" src="https://img.shields.io/badge/%E2%98%81%EF%B8%8F_AMD_Radeon_Cloud-Cloud_GPUs-00a3e0?logo=amd&logoColor=white&labelColor=1a1a1a" height="28"></a> | <a href="https://datawhalechina.github.io/hello-rocm/zh/cloud/aup-learning-cloud"><img alt="AUP Learning Cloud: Edge Devices" src="https://img.shields.io/badge/%E2%98%81%EF%B8%8F_AUP_Learning_Cloud-Edge_Devices-00a3e0?logo=amd&logoColor=white&labelColor=1a1a1a" height="28"></a>

</div>

<p align="center">
  <img src="./docs/public/aup-logo.png" alt="AMD University Program" height="44">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="./docs/public/rocm-logo.png" alt="AMD ROCm" height="44">
</p>

> [!CAUTION]
> ⚠️ Alpha preview: this is an early internal build. It is incomplete and may contain errors. Issues with bug reports or suggestions are welcome.
>
> The tutorial body is currently written in Chinese; this English README gives an overview of the project.

&emsp;&emsp;🎓 **Learn MLSys together with students at the National University of Singapore (NUS)!** This project is co-built by NUS students, and more NUS students will join in to learn and build along the way. Join us and go from serving a model on one machine to a multi-user LLM serving platform on AMD devices.

&emsp;&emsp;Once a model runs, the next job is usually turning it into a service other people can use: how many concurrent requests one machine can handle, how long the first token takes and whether generation is fast enough, how to set quantization, batching, KV cache, and framework parameters, and how to connect a few machines into one shared service.

&emsp;&emsp;All of these involve trade-offs among model, hardware, framework configuration, workload, and service targets, and trial and error is slow and burns machine time.

&emsp;&emsp;hello-mlsys is meant to spare you those detours. It is built on AMD hardware: the main line uses vLLM on Linux, and llama.cpp is used for comparison experiments and on-device deployment. SGLang is optional reading, covered in the framework comparison in Chapter 6. The whole book revolves around one question:

> Given the devices, tasks, and service targets, how should you choose model precision, inference framework, and resource configuration so the whole service runs more efficiently?

&emsp;&emsp;In practice, we predict first and measure second. Before tuning anything, use [mlsys-simulator](https://github.com/eyuansu62/mlsys-simulator) to estimate rough limits on performance, memory, and capacity, and write the predictions down; then take only the few configurations that tell you the most to real AMD hardware, explain the gaps, calibrate the model, and make the configuration decision.

&emsp;&emsp;The three hands-on design chapters (6.1, 6.2, and 8.1) have a companion agent-based learning workbench, [hello-mlsys-lab](https://github.com/taowangcheng/hello-mlsys-lab), which is still in development and testing. Learners talk with an AI assistant in a local course page or the terminal to discuss design tasks, run simulations with [mlsys-simulator](https://github.com/eyuansu62/mlsys-simulator), plan experiments, and compare the simulated results with measurements. Until the AMD sandbox is connected, hardware measurements use stand-in data.

&emsp;&emsp;**This is not a user manual for inference frameworks. By the end, you should be able to deploy a model as a service yourself, benchmark it under consistent conventions, find the bottleneck and tune it, and know when and how to add machines. Anyone is welcome to open an issue or submit a PR to help build and maintain this project.**

### The AMD Hello Series

&emsp;&emsp;hello-mlsys is one of three projects in the AMD Hello series; the other two are hello-rocm and hello-gpu. You can study them separately or connect them through the same model: train, fine-tune, and use it in hello-rocm, understand and optimize its computation in hello-gpu, then deploy it as a shared service in hello-mlsys.

| Project | Slogan | Focus |
| ---- | ---- | ---- |
| [**hello-rocm**](https://github.com/datawhalechina/hello-rocm) | The first hands-on stop for every AI beginner, starting from zero. | A hands-on guide to AI and agentic AI on AMD platforms |
| [**hello-gpu**](https://github.com/datawhalechina/hello-gpu) | Understand the GPU and optimize every computation yourself. | Starting from the data types and GEMM optimization of a small model you trained, learn GPU programming and agent-assisted optimization |
| **hello-mlsys** (this project) | Connect devices, build platforms, make every unit of AI compute more efficient. | Using vLLM and other open-source inference frameworks as case studies, learn LLM serving deployment, performance optimization, and multi-machine serving |

> &emsp;&emsp;***Study tip: start with [Chapter 0: Protocol and Paper Drill](https://datawhalechina.github.io/hello-mlsys/part0-intro/chapter0/) to align on measurement conventions such as tokens, GB/GiB, and latency; then read Chapters 1 and 2 for Roofline, profiling, and calibration; work through the rest in order, and put these methods to use in the hands-on design problems of Chapters 6.1, 6.2, and 8.1. No AMD GPU at hand? The Roofline predictions in Chapter 1 and the memory ledger in Chapter 3 run on a CPU alone.***

## Why This Project

&emsp;&emsp;What is MLSys?

> MLSys (Machine Learning Systems) studies how to run machine learning models efficiently and reliably on real hardware under real workloads while keeping costs under control. For LLM inference, what counts is how much useful work the whole service can reliably deliver; how fast a single request runs is only part of it.

&emsp;&emsp;Models keep growing and inference keeps getting more expensive, so a wrong configuration costs more as well. Most material covers only half of the story: framework tutorials show you how to launch a server but rarely explain why it is configured that way or whether the setting still holds on another machine, and the models in papers are seldom checked against real hardware.

&emsp;&emsp;The experiments cover two kinds of AMD hardware: discrete GPUs (Radeon RX 9070 XT, Radeon 7900 series), where a single card is enough for real-hardware experiments and multi-GPU setups serve the parallelism and cluster experiments; and edge devices (Ryzen AI Max+ 395), whose large unified memory suits on-device deployment and resource-constrained scenarios. The benchmarking methods, memory ledgers, communication models, and queueing theory in this book carry over to other platforms; switching hardware only means switching the parameters.

&emsp;&emsp;No device at hand? Use a cloud environment instead: [AMD Radeon Cloud](https://datawhalechina.github.io/hello-rocm/zh/cloud/amd-radeon-cloud) mainly provides the Radeon PRO W7900D, with a single GPU as the regular configuration; [AUP Learning Cloud](https://datawhalechina.github.io/hello-rocm/zh/cloud/aup-learning-cloud) provides edge devices such as the Ryzen AI Max+ 395 and is currently in internal testing. See the hello-rocm guides (in Chinese) for registration, credits, and launch steps.

&emsp;&emsp;***We hope every learner can put the devices at hand to work, build a serving platform of their own, and be able to say where every unit of compute goes.***

## Who This Is For

&emsp;&emsp;This project is for:

* Developers who can already run a model locally and want to deploy it as a stable service for applications or their team;
* Students and engineers whose lab or team has a few AMD machines and wants to build a shared LLM serving platform;
* Learners who want to enter MLSys / AI Infra / inference optimization and master serving benchmarks, performance optimization, and multi-machine deployment;
* Developers who need to do capacity planning, quantization selection, or framework selection for inference services but lack measured evidence;
* Learners who want to understand LLM serving systems in the AMD GPU / ROCm ecosystem.

> &emsp;&emsp;You do not need kernel development experience, but you should be comfortable with Python, PyTorch, Linux, and reading English documentation; environment setup and the basics of using and fine-tuning models can be picked up in hello-rocm first.

## Roadmap and Progress

### Chapters and Experiment Coverage

| Mark | Meaning |
| :----: | ---- |
| ✅ | Measured; in the Simulator column, simulation or estimates are available |
| 🚧 | In progress |
| — | Not needed for this chapter |

| Chapter | Topic | Simulator | RX 9070 XT | Radeon 7900 series | Ryzen AI Max+ 395 |
| ---- | ---- | :----: | :----: | :----: | :----: |
| **Part 0: Introduction** | | | | | |
| [Ch 0](https://datawhalechina.github.io/hello-mlsys/part0-intro/chapter0/) | Positioning, hardware map, measurement protocol, paper calculation | — | — | — | — |
| **Part 1: Modeling and Calibration** | | | | | |
| [Ch 1](https://datawhalechina.github.io/hello-mlsys/part1-modeling/chapter1/) | Estimating time with a simulator, Roofline, and bottlenecks | ✅ | ✅ | 🚧 | ✅ |
| [Ch 2](https://datawhalechina.github.io/hello-mlsys/part1-modeling/chapter2/) | First real-hardware profile and calibration with measured samples | ✅ | ✅ | ✅ | ✅ |
| [Ch 3](https://datawhalechina.github.io/hello-mlsys/part1-modeling/chapter3/) | Memory estimation: model weights and KV cache | ✅ | ✅ | ✅ | ✅ |
| [Ch 4](https://datawhalechina.github.io/hello-mlsys/part1-modeling/chapter4/) | Precision, quantization, and error budgets | ✅ | ✅ | ✅ | ✅ |
| **Part 2: Single-Machine Serving** | | | | | |
| [Ch 5](https://datawhalechina.github.io/hello-mlsys/part2-serving/chapter5/) | Serving performance and quality: latency, goodput, and SLO capacity | ✅ | ✅ | ✅ | ✅ |
| [Ch 6](https://datawhalechina.github.io/hello-mlsys/part2-serving/chapter6/) | Inference framework trade-offs, profiling, and performance analysis | ✅ | ✅ | ✅ | ✅ |
| [Ch 6.1](https://datawhalechina.github.io/hello-mlsys/part2-serving/chapter6-1/) | Hands-on: on-device deployment assistant | ✅ | ✅ | ✅ | ✅ |
| [Ch 6.2](https://datawhalechina.github.io/hello-mlsys/part2-serving/chapter6-2/) | Hands-on: meeting an SLO on a single machine | ✅ | ✅ | ✅ | ✅ |
| **Part 3: Multi-GPU Collaboration** | | | | | |
| [Ch 7](https://datawhalechina.github.io/hello-mlsys/part3-multi-gpu/chapter7/) | Communication cost models and scale-up / scale-out | ✅ | 🚧 | 🚧 | — |
| [Ch 8](https://datawhalechina.github.io/hello-mlsys/part3-multi-gpu/chapter8/) | Model parallelism and memory / compute partitioning | ✅ | 🚧 | 🚧 | 🚧 |
| [Ch 8.1](https://datawhalechina.github.io/hello-mlsys/part3-multi-gpu/chapter8-1/) | Hands-on: workload-driven inference cluster design | ✅ | — | ✅ | — |
| **Part 4: Electives and Case Library** | | | | | |
| [Electives](https://datawhalechina.github.io/hello-mlsys/part4-electives/) | Priority electives and extended case cards | ✅ | 🚧 | 🚧 | 🚧 |

> Radeon 7900 series covers the RX 7900 XTX and the Radeon PRO W7900D; their numbers are not interchangeable, so check the exact model given with each result.<br>
> The real-hardware runs in Chapter 8.1 use surrogate models; among the electives, only case E12 is complete so far, as a paper calibration.

### Repository Layout

```
hello-mlsys/
├── docs/                      # VitePress tutorial site sources
│   ├── part0-intro/           # Part 0: Introduction
│   ├── part1-modeling/        # Part 1: Modeling and Calibration
│   ├── part2-serving/         # Part 2: Single-Machine Serving
│   ├── part3-multi-gpu/       # Part 3: Multi-GPU Collaboration
│   ├── part4-electives/       # Part 4: Electives and Case Library
│   ├── appendix/              # Appendices A–F
│   ├── curriculum/            # Full curriculum (generated from the outline)
│   └── .vitepress/            # Site config and book outline (outline.mjs)
├── code/                      # Per-chapter experiment code, measurement records, and plotting scripts
├── notebooks/                 # Hands-on notebooks
└── scripts/                   # Environment setup, build, and check scripts
```

## Contents

> The chapter order is the recommended learning order. The book covers five modules: single-machine deployment, serving benchmarks, single-machine optimization, multi-machine serving, and advanced collaboration; "single-machine deployment" and "multi-machine serving" are being written and will be inserted at the appropriate places. Chapters 7 and 8 do not have AMD multi-GPU communication measurements yet; they use model estimates and data from two V100 cards. In the Text column, ✅ means the first draft is complete and 🚧 means it is still being written. Chapter links point to the Chinese text.

| Chapter | Summary | Module | Text |
| ---- | ---- | ---- | ---- |
| **Part 0: Introduction** | Agree on how to estimate and how to measure, then work through one example on paper. | | |
| [Chapter 0 Protocol and Paper Drill](./docs/part0-intro/chapter0/index.md) | Tutorial positioning, hardware map, unified measurement protocol, simulator toolchain and its limits | Performance-analysis foundations | ✅ |
| **Part 1: Modeling and Calibration** | How fast can one model run on one card, and how much memory does it take? Estimate first, then calibrate on real hardware. | | |
| [Chapter 1 Simulator Estimates, Roofline, and Bottlenecks](./docs/part1-modeling/chapter1/index.md) · [code](./code/part1-modeling/chapter1) | Roofline, arithmetic intensity, compute-bound / memory-bound classification, order-of-magnitude time estimates | Performance-analysis foundations | ✅ |
| [Chapter 2 First Real-Hardware Profile and Performance Calibration](./docs/part1-modeling/chapter2/index.md) · [code](./code/part1-modeling/chapter2) | Hardware readiness checks, minimal profiling, error attribution, calibration and holdout sets | Performance-analysis foundations | ✅ |
| [Chapter 3 Memory Estimation: Model Weights and KV Cache](./docs/part1-modeling/chapter3/index.md) · [code](./code/part1-modeling/chapter3) | Weight memory, KV cache, activation and fragmentation overhead, maximum servable context and concurrency | Single-machine optimization | ✅ |
| [Chapter 4 Precision, Quantization, and Error Budgets](./docs/part1-modeling/chapter4/index.md) · [code](./code/part1-modeling/chapter4) | Numeric formats, precision / latency / memory trade-offs, error budget allocation | Single-machine optimization | ✅ |
| **Part 2: Single-Machine Serving** | From a running model to a service with users: what happens as requests grow, and which framework fits? Ends with two single-machine projects. | | |
| [Chapter 5 Serving Performance and Quality of Service](./docs/part2-serving/chapter5/index.md) · [code](./code/part2-serving/chapter5) | Measure latency and goodput of an inference service and judge SLO-compliant capacity and headroom; compare open-loop and closed-loop load tests, analyze waiting with queueing theory, explain request scheduling and cache constraints in continuous batching, and predict service behavior with discrete-event simulation | Serving benchmarks | ✅ |
| [Chapter 6 Inference Framework Trade-offs, Profiling, and Performance Analysis](./docs/part2-serving/chapter6/index.md) · [code](./code/part2-serving/chapter6) | Four framework trade-offs, memory-first screening, concurrency capacity and coarse extrapolation, framework-level profiling, and constraint-based selection | Single-machine optimization | ✅ |
| [Chapter 6.1 Hands-on: On-Device Deployment Assistant](./docs/part2-serving/chapter6-1/index.md) · [code](./code/part2-serving/chapter6-1) | Choosing model, precision, context, and KV configuration under tight resource limits | Single-machine optimization | ✅ |
| [Chapter 6.2 Hands-on: Meeting an SLO on a Single Machine](./docs/part2-serving/chapter6-2/index.md) · [code](./code/part2-serving/chapter6-2) | Single-GPU capacity planning: memory and queueing upper bounds, measured knee, holdout validation | Single-machine optimization | ✅ |
| **Part 3: Multi-GPU Collaboration** | When one card is not enough, how do you split a model, and what does communication cost? Ends with designing an inference cluster. | | |
| [Chapter 7 Communication Cost Models and Scale-up / Scale-out](./docs/part3-multi-gpu/chapter7/index.md) · [code](./code/part3-multi-gpu/chapter7) | Intra-node and inter-node interconnects, collective communication primitives, Ring-AllReduce, α–β cost model, tensor-parallel communication share, and real-hardware calibration | Advanced collaboration | ✅ |
| [Chapter 8 Model Parallelism and Memory / Compute Partitioning](./docs/part3-multi-gpu/chapter8/index.md) · [code](./code/part3-multi-gpu/chapter8) | DP / TP / PP partitioning dimensions, inference memory limits, TP communication budget and holdout check, PP bubbles and micro-batch thresholds, training FSDP, and partitioning decisions | Advanced collaboration | ✅ |
| [Chapter 8.1 Hands-on: Workload-Driven Inference Cluster Design](./docs/part3-multi-gpu/chapter8-1/index.md) · [code](./code/part3-multi-gpu/chapter8-1) | Minimizing total wall-clock time on a frozen deep-research trace: 32B/7B model collaboration and multiple parallel strategies, screened in simulation and replayed end to end on 8×W7900D with surrogate models | Advanced collaboration | ✅ |
| **Part 4: Electives and Case Library** | Pick what interests you; not required for the main line. | | |
| [Electives and Case Library](./docs/part4-electives/index.md) · [code](./code/part4-electives) | Priority electives and extended case cards | Electives | 🚧 |
| **Appendices** | | | |
| [Appendix A Hardware Parameters](./docs/appendix/appendix-a-hardware/index.md) | Coming soon | —— | 🚧 |
| [Appendix B Model Cards](./docs/appendix/appendix-b-model-cards/index.md) | Coming soon | —— | 🚧 |
| [Appendix C Glossary](./docs/appendix/appendix-c-glossary/index.md) | Coming soon | —— | 🚧 |
| [Appendix D References](./docs/appendix/appendix-d-references/index.md) | Coming soon | —— | 🚧 |
| [Appendix E Community](./docs/appendix/appendix-e-community/index.md) | Coming soon | —— | 🚧 |
| [Appendix F Common Failure Modes and Troubleshooting Checklist](./docs/appendix/appendix-f-troubleshooting/index.md) | Includes the rocprofv3 PMC fix record | —— | ✅ |

## Contributors

### Core Contributors

- Yao Lu - Faculty Advisor & Project Lead (Assistant Professor, School of Computing, National University of Singapore)
- [yuzhou - Project Lead](https://github.com/youyoulyz) (PhD student, ShanghaiTech University)
- [Bowen Qin - Project Member](https://github.com/eyuansu62) (PhD student, National University of Singapore; builds and calibrates [mlsys-simulator](https://github.com/eyuansu62/mlsys-simulator))
- [Tao Wangcheng - Project Member](https://github.com/taowangcheng) (PhD student, National University of Singapore; develops and tests the companion agent [hello-mlsys-lab](https://github.com/taowangcheng/hello-mlsys-lab))
- [Jiahang Pan - Project Member](https://github.com/amdjiahangpan) (Software Engineer, AMD)
- [Weihong Liu - Project Member](https://github.com/Weihong-Liu) (Datawhale member)
- yanhui - Project Member (MComp student, National University of Singapore)
- [Jiyan Zheng - Project Member](https://github.com/Keyan0412) (MComp student, National University of Singapore)

> Note: more contributors are welcome!

### Others

- If you have any ideas, feel free to contact us, and please open issues
- Special thanks to everyone who has contributed to the tutorial!
- Thanks to the AMD University Program for supporting this project!

<div align="center">
  <a href="https://github.com/datawhalechina/hello-mlsys/graphs/contributors">
    <img src="https://contrib.rocks/image?repo=datawhalechina/hello-mlsys" alt="Hello MLSys contributors" />
  </a>
</div>

## Contributing

&emsp;&emsp;All kinds of contributions are welcome, for example:

* Improving existing chapters or adding new ones
* Fixing errors and bugs
* Re-running experiments on other AMD devices and adding measurement and calibration data
* Sharing your experience deploying and optimizing LLM services on AMD devices
* Sharing suggestions and ideas

&emsp;&emsp;Before contributing, please read the [Contributing Guide CONTRIBUTING_en.md](./CONTRIBUTING_en.md). It covers where content belongs, how to write chapters and measurement records, how to preview locally, and the PR workflow.

- If you find a problem, please open an issue;
- If you would like to contribute, please open a pull request and we will review it as soon as possible.

## License

<a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/"><img alt="Creative Commons License" style="border-width:0" src="https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-lightgrey" /></a><br />This work is licensed under a <a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/">Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License</a>.

---

<div align="center">

**Let's connect devices, build platforms, and make every unit of AI compute more efficient!** 💪

Made with ❤️ by the hello-mlsys community

</div>
