# Ryzen AI MAX+ 395 单机复测

2026-12-27 在 Radeon 8060S（gfx1151）上串行运行。使用项目统一镜像，精确版本见 `environment.json`。镜像标记为 vLLM 0.29.0，实际包为 0.29.1.dev0。第 6 章原始记录中的版本参数来自镜像标签。框架可见 96 GiB GTT，专用 VRAM 只有 512 MiB。Ch1–3 环境里的显存容量来自 torch，第 4、6 章 的 VRAM 采样只含专用部分。vLLM 为共享内存留出余量，使用 0.35 和 eager，不能将与独显的差异全部归因于硬件。

## 复现

使用独立工作区，避免覆盖留档。将 Qwen3-0.6B、1.7B、4B 和 4B-FP8 的 HF 目录及 4B F16 GGUF 放在 `models/` 下。将上一轮 b7782 的 Linux HIP 发行包解压到 `llama.cpp/` 供量化使用。校验数据见 `SHA256SUMS`。推理和 PPL 使用统一镜像内针对 gfx1151 编译的 b7782。源码包不含 git 元数据，程序自报版本为 0，源码摘要由 build.sh 校验。使用相邻的 hello-mlsys-agent 仓库（本次 d4c67a4）。

```bash
mkdir -p logs results workloads
cp ../hello-mlsys-agent/packages/lab/tasks/{9.1-edge,9.2-sla}/workloads/*.requests.jsonl workloads/
sha256sum -c scripts/395/SHA256SUMS
curl -fL https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b7782 -o ly395llama.tgz
docker run --rm --device /dev/kfd --device /dev/dri --group-add video \
  --group-add "$(stat -c %g /dev/kfd)" --ipc host -v "$PWD":/work -w /work \
  -e HIP_VISIBLE_DEVICES=0 -e HF_HUB_OFFLINE=1 --entrypoint bash \
  rocm/vllm@sha256:e0ea9a10b729573ea8598bdc073bda0ea382fe1037eec7c0761b6fa7f46baaf4 \
  -ec 'bash scripts/395/build.sh
       bash scripts/395/core.sh
       bash scripts/395/service.sh vllm
       bash scripts/395/remaining.sh'
PYTHONPATH=../hello-mlsys-agent/packages/simulator python3 scripts/395/compare.py
```

原始回放保留三轮，`hw_395.json` 为第二轮。模拟对照使用 catalog v3 的 395 预设，按请求计算三轮中位数，误差为（模拟值 − 实测值）/ 实测值。Ch2 算子校准另沿用本章误差定义。能耗缺测，未做质量通过判定。第 8 章仅分配单个分片，不覆盖通信、第 7 章或第 8.1 章多设备实验。

第 4 章使用同一份 WikiText-2。llama.cpp b7782 默认只统计每个完整 1024 token 窗口后半段的 511 个预测位置，vLLM 对每窗除首 token 以外的位置计分并保留尾窗。请在同一引擎内比较 PPL。FP8 使用默认 W8A8 内核配置，日志提示没有 8060S 专用调优文件。

## 第 6.1 章容量扩展

下载官方 Qwen/Qwen3-14B-GGUF 和 Qwen/Qwen3-32B-GGUF 的 Q4_K_M 文件，使用 `capacity.py` 中记录的 revision。将它们放入 `models/`，然后在上面的同一容器内运行 `python scripts/395/capacity.py 4 14 32`。脚本在加载前校验 SHA-256，使用 8192 上下文、单槽、全层 GPU 卸载和 64 token 输出。每个输入长度预热一次、测三次。输入为合成 token，速度指标不评价回答质量。

| Qwen3 Q4_K_M | 加载后 GTT 增量 (GiB) | 512 输入 TTFT (ms) | 512 解码 (tok/s) | 4096 输入 TTFT (ms) | 4096 解码 (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4B | 3.89 | 237.07 | 67.98 | 2356.16 | 54.83 |
| 14B | 9.67 | 719.08 | 23.71 | 6429.66 | 20.07 |
| 32B | 20.44 | 1635.70 | 10.84 | 15106.63 | 10.31 |

三组均全层卸载到 GPU。GTT 增量取服务就绪与启动前的系统计数器之差，包含运行时开销，受其他进程影响。这里验证的是给定长度下的单请求推理，未测最大可装载模型或最大并发。4B 由本地 F16 量化，14B 和 32B 使用官方 GGUF。

结果检查可在仓库根目录运行 `python3 scripts/395/check.py`。第 4 章延迟脚本已修正 wall_s 重复扣除起点的问题，五种配置均使用修正后的数据。第 3 章启动账本摘自 4B vLLM 日志。原始 PPL 输出见 `chapter4/results/395/`。
