(() => {
  const GiB = 2 ** 30;
  const parameterCount = 4022.6e6;
  const gib = (value) => value.toFixed(3) + ' GiB';
  const outcomes = [
    { name: 'llama.cpp F16', vram: 8.5826, speed: 56.3, ttft: 66.26, ppl: 13.3078, baseline: 13.3078 },
    { name: 'llama.cpp Q8_0', vram: 4.9458, speed: 99.7, ttft: 66.87, ppl: 13.3643, baseline: 13.3078 },
    { name: 'llama.cpp Q4_K_M', vram: 3.2837, speed: 139.6, ttft: 78.9, ppl: 13.5406, baseline: 13.3078 },
    { name: 'vLLM FP8', vram: 14.7317, speed: 28.5, ttft: 83.48, ppl: 15.4620, baseline: 15.3487 },
  ];
  const gguf = [
    { name: 'F16', bits: 16, bytes: 8051285408, ledger: 7.493, decode: 16.884, prefill: 62.08 },
    { name: 'Q8_0', bits: 8, bytes: 4280405408, ledger: 4.532, decode: 8.324, prefill: 66.44 },
    { name: 'Q4_K_M', bits: 4, bytes: 2497280928, ledger: 2.840, decode: 6.123, prefill: 78.28 },
  ];

  function quantPlot(original, restored) {
    const domain = Math.max(...original.map(Math.abs));
    const x = (value) => 42 + (value / domain + 1) * 185;
    const lines = original.map((value, i) => {
      const y = 11 + 19 * i;
      return '<line class="axis" x1="42" y1="' + y + '" x2="412" y2="' + y + '"/>' +
        '<text x="4" y="' + (y + 4) + '" font-size="11" fill="#52647d">w' + (i + 1) + '</text>' +
        '<line class="connector" x1="' + x(value) + '" x2="' + x(restored[i]) + '" y1="' + (y - 4) + '" y2="' + (y + 4) + '"/>' +
        '<circle cx="' + x(value) + '" cy="' + (y - 4) + '" r="3.6" fill="#386cdb"/>' +
        '<circle cx="' + x(restored[i]) + '" cy="' + (y + 4) + '" r="3.6" fill="#22a692"/>';
    }).join('');
    return '<svg class="quant-plot" viewBox="0 0 424 177" role="img" aria-label="各权重量化前后位置。' +
      original.map((value, i) => 'w' + (i + 1) + '：' + value + ' → ' + restored[i].toFixed(3)).join('，') + '">' +
      lines + '<text x="42" y="174" font-size="11" fill="#52647d" text-anchor="middle">−' + domain + '</text>' +
      '<text x="227" y="174" font-size="11" fill="#52647d" text-anchor="middle">0</text>' +
      '<text x="412" y="174" font-size="11" fill="#52647d" text-anchor="middle">+' + domain + '</text></svg>';
  }

  window.modelingLab = {
    number: 4,
    title: '精度、量化与误差预算',
    scenes: [
      {
        id: 'scaling', tab: '量化缩放', title: '离群值如何拉大量化步长', basis: '数值示意',
        prompt: '放大最后一个权重，再切换全局与分块缩放，比较其余七个值的误差。',
        source: '第 4 章 §4.1 · 8 个合成权重，等距对称 RTN。分块大小为 4，教学用简化模型。',
        playKey: 'outlier', steps: [1, 2, 3, 4, 5, 6, 7, 8],
        controls: [
          { id: 'bits', label: '权重位数', initial: 4, options: [[4, 'INT4'], [8, 'INT8']] },
          { id: 'blocks', label: '缩放粒度', initial: 0, options: [[0, '每张量'], [1, '每 4 个值']] },
          { id: 'outlier', label: '离群值 w8', initial: 3, min: 1, max: 8, increment: 1 },
        ],
        render({ bits, blocks, outlier }) {
          const original = [-0.84, -0.35, 0.18, 0.73, -0.54, 0.27, 0.89, outlier];
          const qmax = 2 ** (bits - 1) - 1;
          const scale = (group) => Math.max(...group.map(Math.abs)) / qmax;
          const scales = blocks ? [scale(original.slice(0, 4)), scale(original.slice(4))] : [scale(original)];
          const restored = original.map((value, i) => {
            const unit = scales[blocks ? Math.floor(i / 4) : 0];
            return Math.sign(value) * Math.round(Math.abs(value) / unit) * unit;
          });
          const rmse = Math.sqrt(original.slice(0, -1).reduce((sum, value, i) => sum + (restored[i] - value) ** 2, 0) / 7);
          return {
            chart: quantPlot(original, restored) + '<ul class="legend"><li><i class="blue"></i>原值</li><li><i class="mint"></i>还原值</li><li><i class="orange"></i>舍入误差</li></ul>',
            metrics: [['整数范围', '±' + qmax], ['量化步长', scales.map((unit) => unit.toFixed(3)).join(' / ')], ['其余七个值的 RMSE', rmse.toFixed(4)]],
            insight: blocks
              ? 'w1–w4 使用自己的步长，改变 w8 不会影响这一组。w5–w7 仍与 w8 共享第二组步长。'
              : '所有值共享 absmax / ' + qmax + '。w8 越大，所有权重共用的网格越稀疏。',
          };
        },
      },
      {
        id: 'bytes', tab: '文件字节', title: '从名义位宽到实际文件大小', basis: '公式与文件观测',
        prompt: '切换三种 GGUF 格式，比较纯载荷估算、章节账本与真实文件。',
        source: '第 4 章 §4.2、§4.3 · 以约 4.0226B 参数换算文件整体 bpw。',
        playKey: 'format', steps: [0, 1, 2],
        controls: [{ id: 'format', label: 'GGUF 格式', initial: 2, options: gguf.map(({ name }, i) => [i, name]) }],
        render({ format }) {
          const { name, bits, bytes, ledger } = gguf[format];
          const file = bytes / GiB;
          const nominal = parameterCount * bits / 8 / GiB;
          const bpw = bytes * 8 / parameterCount;
          return {
            chart: '<p>同一模型 · 横条满格为 8 GiB</p>' + barRows([
              ['名义位宽估算', nominal, gib(nominal), 'gray'],
              ['GGUF 文件', file, gib(file), 'mint'],
              ['章节权重账本', ledger, gib(ledger), 'blue'],
            ], 8),
            metrics: [['名义位宽', bits + ' bit'], ['文件整体位宽', bpw.toFixed(2) + ' bpw'], ['账本与文件之差', (ledger - file).toFixed(3) + ' GiB']],
            insight: name === 'F16'
              ? 'F16 的三条读数接近，文件整体约为 16 bpw。'
              : name + ' 的文件包含缩放信息' + (format === 2 ? '及混合精度张量' : '') + '。账本中额外保留的 F16 份额使估算偏大。',
          };
        },
      },
      {
        id: 'kernel', tab: 'Decode 与 Prefill', title: '切换推理阶段，观察最快的量化档', basis: '实测回放',
        prompt: '切换负载阶段，查看同一卡、同一引擎下三个格式的排序。',
        source: '第 4 章 §4.5 · RX 9070 XT / llama.cpp ROCm。Decode 为 rocprofv3 kernel trace，512-token Prefill 为 llama-bench -p 512 -n 0 -r 5。',
        playKey: 'phase', steps: [0, 1],
        controls: [{ id: 'phase', label: '负载阶段', initial: 0, options: [[0, '单步 Decode'], [1, '512-token Prefill']] }],
        render({ phase }) {
          const key = phase ? 'prefill' : 'decode';
          const rows = [...gguf].sort((a, b) => a[key] - b[key]);
          return {
            chart: '<p>' + (phase ? 'Prefill 耗时（512 token，llama-bench）' : 'Decode 的 GPU 时间（每步，kernel trace）') + '</p>' +
              barRows(rows.map((row, i) => [row.name, row[key], row[key].toFixed(phase ? 2 : 3) + ' ms', i === 0 ? 'mint' : 'blue']), phase ? 120 : 18),
            metrics: [['最快格式', rows[0].name], ['相对 F16 加速', (gguf[0][key] / rows[0][key]).toFixed(2) + '×'], ['主导路径', phase ? '批量 GEMM + 解包/缩放' : 'GEMV']],
            insight: phase
              ? '这组 512-token prefill 里 F16 最快，Q8_0 次之，Q4_K_M 最慢。Q4_K/Q6_K 的混合解包与子块缩放在批量 GEMM 中占用时间。'
              : '单请求 decode 读权重流量更敏感，Q4_K_M 最快。权重反量化融合在 GEMV 内部。',
          };
        },
      },
      {
        id: 'budget', tab: '部署预算', title: '收紧预算，看哪个条件先越界', basis: '实测结果 · 自定义阈值',
        prompt: '切换配置并调整预算。把容许 PPL 退化调到 1%，再比较 Q4_K_M 与 Q8_0。',
        source: '第 4 章 §4.4、§4.6 · 9070 XT。显存取设备用量减空闲基线，PPL 用各自引擎内基线。',
        playKey: 'format', steps: [0, 1, 2, 3],
        controls: [
          { id: 'format', label: '实测配置', initial: 2, options: outcomes.map(({ name }, i) => [i, name]) },
          { id: 'memory', label: '显存上限', initial: 15.72, options: [[4, '4 GiB'], [8, '8 GiB'], [15.72, '15.72 GiB']] },
          { id: 'quality', label: '允许 PPL 退化', initial: 10, min: 0, max: 10, increment: 0.5, format: (value) => value + '%' },
          { id: 'speed', label: '最低 Decode 吞吐', initial: 20, min: 20, max: 150, increment: 5, format: (value) => value + ' tok/s' },
        ],
        render({ format, memory, quality, speed }) {
          const row = outcomes[format];
          const ratio = row.ppl / row.baseline;
          const checks = [
            ['设备显存', row.vram / memory, row.vram.toFixed(2) + ' GiB'],
            ['Decode 吞吐', speed / row.speed, row.speed.toFixed(1) + ' tok/s'],
            ['TTFT（2 s）', row.ttft / 2000, row.ttft.toFixed(1) + ' ms'],
            ['PPL 比值', ratio / (1 + quality / 100), ratio.toFixed(4) + '×'],
          ];
          const failed = checks.filter(([, used]) => used > 1).map(([label]) => label);
          return {
            chart: '<p>满格代表达到该项阈值 · 橙色标出超限项</p>' +
              barRows(checks.map(([label, used, value]) => [label, used, value, used > 1 ? 'orange' : 'mint']), 1),
            metrics: [['通过预算', (checks.length - failed.length) + ' / ' + checks.length], ['引擎内 PPL 基线', row.baseline.toFixed(4)], ['PPL 退化', '+' + ((ratio - 1) * 100).toFixed(2) + '%']],
            insight: failed.length ? '超出当前阈值：' + failed.join('、') + '。' : '这个配置通过当前的四项预算。',
          };
        },
      },
    ],
  };
})();
