# 第 9.3 章可复现实验

在本目录运行。读取结果与生成 SVG 仅需 Python 3.10+ 标准库。重放使用 [mlsys-simulator 557a775](https://github.com/eyuansu62/mlsys-simulator/tree/557a77598b679d73769b4b3fdbe6994cf6642ebd) 的原生 DAG 接口。生成数据时使用本地 1db68f5，二者模拟路径一致，差异限于 Web 预设、说明和 Web 测试。

```bash
export PYTHONPATH="$(realpath ../../../../mlsys-simulator)"
python replay.py large 2-3-3-4-512-28 --out /tmp/ch93-example.json
python figs/make_figs.py
```

运行耗时取决于 CPU。输出包含计划、摘要、逐请求记录和设备记录。默认 Python 模式下脚本断言请求数、输入与实际输出、模型、依赖时刻、排队、完成时间、资源清空及完成链对账，并比对存档。请勿用 `python -O` 关闭断言。

## 负载与数据来源

- `inputs/large.json` 和 `inputs/small.json` 来自 hello-mlsys-agent 的 254683b，目录为 `packages/lab/tasks/9.3-dag/workloads/deep_research_{large,small}.requests.jsonl`。trace_source 是对应归一化 JSONL 的 SHA-256。模型名去掉 llm- 前缀并转为大写，保留顺序、节点 ID、输入输出长度、父节点、到达时刻和相对依赖间隔。只包含调度字段，无提示词正文。模型池模板取自模拟器的 `examples/course/dag-candidates.plan.json`，基线并发、KV 池与执行预算见输入文件。
- 每个方案都从空缓存开始。种子 42，事件上限 600 万，模拟截止 200000 秒。设备独占，未计入跨模型数据搬运和编排开销。记录逐请求观察，关闭详细事件。完成链含资源等待。
- `results/summary.json` 按负载、方案索引。trace_sha256 是原生 DAG 的标识，与上游源文件的字节哈希含义不同。configuration_sha256 覆盖部署与执行参数。基线 0、1、2 在两条轨迹上此前均运行过，第二条轨迹用于新增配置的迁移检验，不能视作从未看过的盲测集。

## 方案编号

单个数字直接选择 pools0（32B BF16 TP2）、pools1（32B FP8）或 pools2（32B INT4），7B 均为 FP8。多段编号依次指定模板、32B 卡数、32B 每副本并发、7B 每副本并发、预填充分块 token 数、32B 每卡 KV GiB。此时 7B 每卡 KV 为 36 GiB，最大批量取 8 和本池并发上限的较大者。第七段缺省时两池均用 BF16 KV，1 表示两池均用一字节 KV，2 在 1 的基础上将 7B 权重改为每参数 0.515625 字节。第八段可单独指定 7B 分块。量化仅建模存储字节与融合反量化开销。

例如 `2-3-3-4-512-28` 使用三张卡各自部署一份 32B INT4，剩余一张部署 7B FP8，两个池的每副本并发上限分别为 3 与 4。扫描使用预先给定的若干配置和局部加测，未穷举所有组合。

用 `python verify.py` 可离线复核 72 份摘要中的完成计数、负载汇总、完成链时间、跨轨迹配置标识和三个开发集候选的排名。

## W7900D 真机重放（2026-12-15 large / 2026-12-23 small）

`replay_w7900d.py` 在 WX-7900（单节点 8 × Radeon PRO W7900D 48 GiB；Ubuntu 24.04.3，宿主 ROCm 7.2.4，Docker 29.8.1）的六个 vLLM OpenAI 服务上重放冻结 DAG。它保留请求 ID、输入/输出长度、依赖、间隔与目标模型路由；prompt 用请求 ID 作种子的等长合成 token，`temperature=0`、`ignore_eos=True`，输出强制到冻结目标长度。服务端由 `start_w7900d_servers.sh` 启动，模型是替代模型（Qwen3.6-35B-A3B BF16 与 Qwen3-8B BF16），不是本章四张教学卡的 32B/7B 几何与量化设置；因此这些数字不能与模拟结果直接比较，也不是对模拟的校准。

- 32B 侧：Qwen3.6-35B-A3B BF16，2 个副本 × TP=2（GPU 0–3），`--max-model-len 54000 --max-num-seqs 12 --no-enable-prefix-caching`。`large`（2026-12-15）第二个副本为 `--max-num-seqs 8` 且前缀缓存默认开启（随机 prompt 零命中）；`small`（2026-12-23）两个副本均为 12 并关闭前缀缓存。
- 7B 侧：Qwen3-8B BF16，4 个单卡副本（GPU 4–7），`--max-model-len 32000 --max-num-seqs 8`。
- 公共参数：`vllm-openai-rocm:v0.34.0`、`--max-num-batched-tokens 4096 --gpu-memory-utilization 0.92 --enforce-eager --language-model-only`。客户端在途上限 12（32B 池）/ 24（7B 池），按最空闲副本路由。

| 轨迹 | 请求 | 完成 | makespan（s） | 输入 / 输出 token | 输出吞吐（tok/s） | 原始记录 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `large` | 613 | 613/613 | 4720.53 | 14,436,962 / 1,048,056 | 222.0 | `results/w7900d-20261215-large.jsonl` |
| `small` | 292 | 292/292 | 2740.09 | 6,404,990 / 408,163 | 149.0 | `results/w7900d-20261223-small.jsonl` |

`small` 用流式响应记录了每条请求的首 token 时刻（`first_token`），`large` 没有记录。两条轨迹均 0 重试、0 失败，逐请求输入/输出长度与模型对应均通过校验（`python3 summarize_w7900d.py` 重算 `results/w7900d-replay-summary.json`）。重放的局限、完成链拆分和读法见章节 9.7 末尾。
