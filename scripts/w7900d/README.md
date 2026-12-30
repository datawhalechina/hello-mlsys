# Radeon PRO W7900D 单卡实测

2026-12-30 在云端容器中的单张 W7900D（gfx1100）上串行运行，协议、负载和参数与已有留档相同：第 1 章对照 RX 9070 XT，其余各章对照 RX 7900 XTX。各章正文暂未引用这些数据。

## 环境

| 项目 | 版本或数值 |
| --- | --- |
| 显存 / 功耗上限 | 47.98 GiB / 241 W（AMD 官方页的板卡功耗为 295 W） |
| ROCm | 10.1.0。AMD 从 10.2.0 起才把 W7900D 列入支持 |
| 第 1、2、3、6.1、7、8 章 | Python 3.12.3，PyTorch 2.14.0+rocm10.1.0，Transformers 5.16.1 |
| 第 4、6 章 llama.cpp | b12169（3ed7284），本机编译，`GPU_TARGETS=gfx1100` |
| 第 5、6、6.2 章 vLLM | 0.29.1.dev0+rocm10.1.0.g98dff2a81.d20261002，Python 3.14.11，PyTorch 2.13.0+rocm10.1.0，Transformers 5.27.1 |

vLLM 与 llama.cpp 的源码版本和 7900 XTX 相同。PyTorch 几章的版本不同：7900 XTX 用的是 2.16.0 开发版，所以这几章的差异不能全部归因于显卡。

## 结果

| 章 | 测量 | RX 7900 XTX | W7900D | 留档（`code/` 下） |
| --- | --- | ---: | ---: | --- |
| 2 | 计算 / 带宽校准系数 | 0.670 / 0.816 | 0.633 / 0.815 | `part1-modeling/chapter2/results/cal_w7900d.json` |
| 2 | Qwen3-1.7B 首 token（ms） | 34.6 | 40.5 | `part1-modeling/chapter2/results/e2e_qwen1.7b_w7900d.json` |
| 3 | Qwen3-4B 加载后显存增量（GiB） | 7.73 | 7.78 | `part1-modeling/chapter3/results/load_only_w7900d.json`、`mem_real_w7900d.json` |
| 4 | llama.cpp TPOT，F16 / Q8 / Q4（ms） | 11.8 / 8.4 / 5.9 | 13.5 / 9.4 / 6.8 | `part1-modeling/chapter4/results/latency_llamacpp_*_w7900d.json` |
| 5 | vLLM 吞吐，并发 1 / 8 / 32 / 64（tok/s） | 96 / 549 / 1419 / 1861 | 84 / 475 / 1227 / 1595 | `part2-serving/chapter5/results/hw-w7900d/` |
| 6 | 框架对照与性能剖析 | 见正文 | 见留档说明 | `part2-serving/chapter6/results/framework-w7900d/` |
| 6.1 | 6 条请求的 TTFT 中位数 / 最长输入 TTFT（ms） | 46.8 / 225.8 | 58.8 / 265.9 | `part2-serving/chapter6-1/results/hw_w7900d.json` |
| 6.1 | 解码速度（tok/s） | 42–44 | 43–51 | 同上 |
| 6.2 | TTFT P99（ms，上限 2000） | 1547 | 1995–2103 | `part2-serving/chapter6-2/results/hw_w7900d.json` |
| 7 | PCIe 上传 / 下载，1 GiB（GB/s） | 14.3 / 14.2 | 28.2 / 26.8 | `part3-multi-gpu/chapter7/results/pcie_probe_w7900d.json` |
| 8 | 单卡分片分配显存，不切 / TP2 / PP2（GiB） | 1.0645 / 0.7388 / 0.7500 | 1.0645 / 0.7388 / 0.7500 | `part3-multi-gpu/chapter8/results/tp_pp_vram_w7900d.json` |

第 1 章没有 7900 XTX 数据，对照的是正文使用的 9070 XT。留档在 `part1-modeling/chapter1/results/` 下的 `ops_w7900d.json`、`qwen_w7900d.json` 和 `launch_diag_w7900d.json`，共跑两轮，取第 1 轮。

| 第 1 章测量 | RX 9070 XT | W7900D |
| --- | ---: | ---: |
| 4096³ 矩阵乘耗时（ms）/ 占标称算力 | 1.06 / 67% | 1.95 / 66% |
| LayerNorm 实测带宽（GB/s）/ 占标称带宽 | 307 / 48% | 322 / 37% |
| 单步解码，0.6B / 1.7B / 4B，B=1（ms） | 29.3 / 29.7 / 39.3 | 20.8 / 21.6 / 27.2 |
| 0.6B 单步解码，B=16（ms） | 29.6 | 25.3 |
| 每步 kernel 数 / 每个 kernel 的 CPU 发射耗时（μs） | 1591 / 18.6 | 1591 / 12.6 |
| GPU 忙碌比例 | 43% | 73% |

0.6B 和 1.7B 的单步耗时仍然接近，瓶颈还是 CPU 发射。W7900D 的固定开销更低，原因是 CPU 发射每个 kernel 更快；两台机器的主机和 PyTorch 版本都不同，不能算作显卡更快。

读数时注意：

- 第 6.2 章重放 4 次，只有 1 次低于 2000 ms，不能写成稳定达标。
- 第 6.1 章跑了 3 轮，取第 2 轮。第 1 轮 p02 的首 token 出现一次性偏高（106 ms），三轮原始数据都保留在 `rounds` 中。
- 第 7 章测的是主机与显卡之间的带宽，不是多卡通信。
- 第 6 章的剖析中，容器禁用 ptrace，`rocprofv3` 改为直接启动 llama-server，再截取压测时间窗。剖析压测的 `summary.json` 头信息是按启动参数和日志还原的，测量数据没有改动。

没有覆盖：第 7 和 8 章的多卡部分、选修。第 8.1 章另有 8 卡替代模型重放，见 `code/part3-multi-gpu/chapter8-1/README.md`。

## 复现

1. 把 Qwen3-0.6B、Qwen3-1.7B、Qwen3-4B 的 HF 目录放到 `/models/`，并把 `/mnt/public/models` 链接到它，把 Qwen3-4B 的 F16、Q8_0、Q4_K_M GGUF 放到 `/app/gguf/`，文件名为 `qwen3-4b-f16.gguf`、`qwen3-4b-q8_0.gguf`、`qwen3-4b-q4_k_m.gguf`。
2. 按 [AMD 的 vLLM 安装文档](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/vllm.html?rocm-ver=10.1.0&fam=radeon&gpu=w7900-dual-slot&vllm-ver=0.29&i=pip&w=compute&gfx=gfx1100)，用 Python 3.14 在 `$WORK/vllm-venv` 中安装 vLLM 0.29。包声明依赖的 `amd-aiter` 构建没有公开下载，本次安装时跳过了它。
3. 在 `$WORK/llama.cpp` 中编译 llama.cpp b12169：

```bash
. scripts/w7900d/env-torch.sh
cd $WORK/llama.cpp
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DGPU_TARGETS=gfx1100 \
  -DCMAKE_HIP_COMPILER=$ROCM_PATH/lib/llvm/bin/clang++ -DCMAKE_HIP_COMPILER_ROCM_ROOT=$ROCM_PATH \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF
cmake --build build --target llama-server llama-quantize
```

4. 在仓库副本中依次运行，避免覆盖留档。`WORK` 默认为 `/workspace`；机器上有多张 AMD 显卡时，用 `MLSYS_DRM` 指定对应的 `/sys/class/drm/cardN/device`。

```bash
export WORK=/workspace
bash scripts/w7900d/core.sh       # 第 1、2、3、6.1、7、8 章
bash scripts/w7900d/llamacpp.sh   # 第 4、6 章
bash scripts/w7900d/vllm.sh       # 第 5、6、6.2 章
bash scripts/w7900d/profile.sh    # 第 6 章性能剖析
```
