# Chapter 9.1 interactive demonstrations

Four scenes in the Chapter 2 suite pattern, for 《第 9.1 章 端侧部署助手》:

1. `ledger` — 显存账本：静态加法与整池预留（模型 × 权重精度 × KV 精度 × ctx × util；公式口径 vs 预留口径对 14 GiB 红线）。
2. `twophase` — 两段式成本：预填充计算受限 × 解码访存受限（六条冻结请求锚点 + η/β 解析旋钮；隐含 η≈0.46 读数）。
3. `energy` — 能耗账本：按字节付电钱（e_byte/e_flop 费率、预填充/解码/空闲地板分段、与冻结请求一致时步长切换模拟口径，对齐 §9.5 手算 ~440 J）。
4. `evidence` — 预测对实测：核对与证据等级（模拟 9070 XT 名义档 vs 真机 7900 XTX；TTFT / 解码 / 显存两本账；解码 ~2× 乐观标 warn，不归因）。

## Data provenance

`data.js` 由 `scripts/build-chapter91-demos.py` 的 `snapshot()` 从存档 JSON 生成，不手抄观测值：

- `runs/course-all-20261120/ch9-agent/task-9.1.response.json`（simulated / uncalibrated，input_sha256 记录在 data.js）；
- `runs/course-all-20261120/hw-ch9-1-qwen1.7b/result.json`（RX 7900 XTX，HF 路径，hardware_validated）；
- `runs/course-all-20261120/inputs/agent/task-9.1.protocol.request.json`（冻结负载长度与类别）。

模型几何、精度有效宽度（INT4 = 0.515625）与设备速率为目录/模拟器声明值，页面 source 字段逐一标注。每个场景带 tag（解析模型 / 模拟锚点 / 一阶估计 / 实测对照）与 source；η/β 是教学旋钮不是拟合系数，不插值生成测量，不用锚点反向调参。

## Integration

- 章节源 `docs/part2-ai-design/chapter9-1/index.md`：章首 `::: info` 容器 + 四处 `<!-- ch91-demo:start:id -->` 区域（`<FormulaDemo chapter="9-1" scene="id">` + cover 链接 + 打开交互演示一行）。构建时区域替换为 `<section class="lab">` 占位，由 app.js 填充。
- `FormulaDemo.vue` 的 chapter prop 扩为 `'1' | '2' | '9-1' | '9-2'`；embed.html 沿用 ch2 的 iframe 高度回报协议。
- 离线阅读版：`docs/public/demos/chapter9-1/index.html`（整章 HTML + 交互面板），由构建脚本从章节 markdown 生成；`::: warning / ::: details` 与 `$$`/行内数学按离线口径转换（无 KaTeX 依赖）。

## Regenerate & verify

```bash
python3 scripts/build-chapter91-demos.py   # 重新生成 data.js + index.html
node tests/chapter91-demos.mjs             # 账本/两段式/能耗/证据锚点 + 边界 + 结构检查
node_modules/.bin/vitepress build docs     # 站点构建（FormulaDemo 与章节页）
```

播放键在全部四个场景都有可见运动（条形增长）；默认 progress=1 打开即见完整图形。Verified（2026-12-07）：模型锚点（KV 112/144/72 KiB、静态账本 4.04/11.99/9.74 GiB、prefill 下界 71.4 ms、隐含 η 0.456、p03 能耗 ~439 J）、存档交叉核对、4 场景结构与 covers 存在、全部控件组合边界、app.js 无头加载绘制、VitePress 构建通过。浏览器逐场景人工复核待做（同 ch2 流程）。