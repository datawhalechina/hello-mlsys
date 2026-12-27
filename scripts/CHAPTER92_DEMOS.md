# Chapter 9.2 interactive demonstrations

Five scenes in the Chapter 2 / 9.1 suite pattern, for 《第 9.2 章 单机服务满足 SLO》:

1. `dualcap` — 两个容量上界：显存与排队，取小（util 滑块 × KV 精度；显存上界 vs 负载需求 26,432 token vs 实测峰值 25,040 token；余量倍数与"谁先生效"判定）。
2. `timeline` — 请求时间线：准入排队与预填充串行（四档并发的 12 条请求三段色带；播放键 = 时间从 0 走过，竖线 playhead 逐条揭示；下半同一时间轴上 TTFT 随到达抬落：早到短请求不排队所以低、爆发段叠上来就高，只有并发足够时后到短请求才回落；conc8 仍留 r010 约 1.09 s 准入等待，细则称 conc10 才消失，当前存档缺 `response-conc10.json`，标待确认；r004 准入时刻 = r003 首 token 时刻，差 0.0 ms 直接取自存档字段）。
3. `sweep` — 并发扫描：拐点、饱和点与 goodput 平台（三视图：goodput vs 裸吞吐、TTFT P50/P99 + 2000 ms 红线、窗口与 KV 峰值；16/32/64 逐位相同标注为饱和证据）。
4. `chunked` — 分块预填充负结果（五指标 × 四配置；warn 态；三观察 + mixed_batching=False 配置事实 + 归因开放待补）。
5. `p99stats` — 12 条样本的 P99 与统计边界（播放键按 TTFT 从小到大揭示圆点；P50/P99/max 标记 + 红线；P99≈max、零方差≠样本充分、完成率护栏）。

## Data provenance

`data.js` 由 `scripts/build-chapter92-demos.py` 的 `snapshot()` 生成：

- `runs/ch92-sweep-20261207/summary.json`（六档并发 + 三档分块的汇总指标与逐请求 TTFT）；
- `runs/ch92-sweep-20261207/response-{conc1,conc4,conc8,conc32}.json`（时间线四档的 started/first_token/finished 逐条）；
- `hello-mlsys-agent/.../protocol-v1.20/task-9.2.protocol.request.json`（冻结十二条负载的到达/输入/输出/前缀组；构建脚本 assert 其存在）。

池为线性近似（锚点：存档预留 9.09 GiB @ util 0.8），页面 source / data-note 标注；观测数字不手抄、不插值。

## Integration

- 章节源 `docs/part2-ai-design/chapter9-2/index.md`：章首 `::: info` 容器 + 五处 `<!-- ch92-demo:start:id -->` 区域（`<FormulaDemo chapter="9-2">` + cover + 打开交互演示一行）；构建时替换为 `<section class="lab">`。
- 离线阅读版 `docs/public/demos/chapter9-2/index.html` 由构建脚本从 markdown 生成（`:::` 容器与数学按离线口径转换）。
- 两章套件默认 progress=1（打开即见完整图形）；播放键让全部九个场景都有可见运动：条形增长、时间线 playhead 推进、p99stats 圆点揭示（tests 与 jsdom move 检查覆盖）。

## Regenerate & verify

```bash
python3 scripts/build-chapter92-demos.py   # 重新生成 data.js + index.html
node tests/chapter92-demos.mjs             # 锚点 + 边界 + 结构检查
node_modules/.bin/vitepress build docs     # 站点构建
```

Verified（2026-12-07）：分位数口径与 sweep 驱动一致（P99 709.6999…）、需求 26,432 / 上界 ~8.5 万 / 余量 3.2×、r004−r003 差 0.0、conc1 背离 3.5×、分块 38.0/40.9/41.0、时间线三段、结构 5 场景与 covers、全控件组合边界；jsdom 五场景联动零错误；VitePress 构建通过（5 个 iframe 指向 embed）。浏览器逐场景人工复核待做。