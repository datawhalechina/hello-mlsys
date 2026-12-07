(() => {
  const GiB = 2 ** 30;
  const integer = (value) => value.toLocaleString('zh-CN');
  const gib = (value) => value.toFixed(3) + ' GiB';
  const million = (value) => (value / 1e6).toFixed(2) + ' M';
  const formats = [[4, 'FP32'], [2, 'BF16'], [1, 'FP8 / INT8（名义）'], [0.5, 'INT4（名义）']];
  const models = [
    { name: 'Qwen3-0.6B', parameters: 596.1e6, layers: 28 },
    { name: 'Qwen3-1.7B', parameters: 1720.7e6, layers: 28 },
    { name: 'Qwen3-4B', parameters: 4022.6e6, layers: 36 },
  ];
  const pressure = [
    { requests: 2, wall: 9.55, throughput: 53.6 },
    { requests: 4, wall: 10.59, throughput: 96.7 },
    { requests: 8, wall: 13.75, throughput: 131.1 },
    { requests: 16, wall: 27.31, throughput: 142.3 },
  ];

  window.modelingLab = {
    number: 3,
    title: '显存占用估算',
    scenes: [
      {
        id: 'weights', tab: '静态权重', title: '拆开模型的权重账本', basis: '公式演示',
        prompt: '切换精度，再关闭权重共享，看看多出来的一份输出头会占多少显存。',
        source: '第 3 章 §3.1.1 · Qwen3-1.7B 章节参数。低精度按名义字节数估算，量化元数据见第 4 章。',
        playKey: 'bytes', steps: [4, 2, 1, 0.5],
        controls: [
          { id: 'bytes', label: '权重精度', initial: 2, options: formats },
          { id: 'untied', label: '词嵌入与输出头', initial: 0, options: [[0, '共享'], [1, '各存一份']] },
        ],
        render({ bytes, untied }) {
          const embeddings = 151936 * 2048;
          const attention = 28 * (2 * 2048 ** 2 + 2 * 2048 * 1024);
          const mlp = 28 * 3 * 2048 * 6144;
          const norms = 28 * (2048 + 1024 + 2 * 2048) + 2048;
          const total = embeddings * (1 + untied) + attention + mlp + norms;
          const parts = [
            ['注意力投影', attention, 'blue'], ['MLP', mlp, 'mint'],
            ['输入嵌入', embeddings, 'gray'], ['独立输出头', embeddings * untied, 'orange'],
            ['归一化', norms, 'gray'],
          ].map(([label, count, color]) => [label, count * bytes / GiB, gib(count * bytes / GiB), color]);
          return {
            chart: '<p>各组件权重显存 · 横条满格为 8 GiB</p>' + stackedBar(parts, 8),
            metrics: [['参数量', million(total)], ['每参数', bytes + ' B'], ['权重显存', gib(total * bytes / GiB)]],
            insight: '共享省下一份 151,936 × 2,048 的矩阵，按当前精度折合 ' + gib(embeddings * bytes / GiB) + '。',
          };
        },
      },
      {
        id: 'kv', tab: 'KV 写入', title: '看一个 token 写入多少 KV', basis: '公式演示',
        prompt: '切换 GQA 与 MHA，再逐步追加 token。每一步会在每一层同时写入 K 和 V。',
        source: '第 3 章 §3.1.2 · Qwen3-1.7B，28 层，头维 128，16 个查询头；格子展示单条序列。',
        playKey: 'tokens', steps: [1, 2, 3, 4, 5, 6, 7, 8],
        controls: [
          { id: 'tokens', label: '已写入 token', initial: 1, min: 1, max: 8, increment: 1 },
          { id: 'heads', label: 'KV 头数', initial: 8, options: [[4, '4 · GQA 示意'], [8, '8 · GQA'], [16, '16 · MHA']] },
          { id: 'bytes', label: 'KV 元素', initial: 2, options: [[2, 'BF16 · 2 B'], [1, '1 B（容量假设）']] },
        ],
        render({ heads, bytes, tokens }) {
          const perToken = 2 * 28 * heads * 128 * bytes / 1024;
          const cells = (label) => '<div class="cells" aria-hidden="true">' +
            Array.from({ length: 8 }, (_, i) => '<span class="' + (i + 1 === tokens ? 'new' : i < tokens ? 'live' : '') + '">' +
              label + (i + 1) + '</span>').join('') + '</div>';
          return {
            chart: '<p>每层的 K 和 V 槽位 · 绿色为当前步</p>' + cells('K') + cells('V') +
              barRows([['总 KV', tokens * perToken, integer(tokens * perToken) + ' KiB', 'blue']], 1792),
            metrics: [['每 token', perToken + ' KiB'], ['已写入 token', tokens], ['在 4,096 token 时', gib(4096 * perToken * 1024 / GiB)]],
            insight: '2 × 28 × ' + heads + ' × 128 × ' + bytes + ' B = ' + perToken + ' KiB/token。相同精度下，KV 占用是 MHA 的 ' + heads / 16 * 100 + '%。',
          };
        },
      },
      {
        id: 'capacity', tab: '上下文与并发', title: '同一个 KV 池能装多少请求', basis: '解析式模拟',
        prompt: '挑一个模型，拉长单请求上下文，再调大并发，观察预算何时耗尽。',
        source: '第 3 章 §3.2 · RX 9070 XT 的解析式模型，权重显存按章节表格保留三位小数。权重与 KV 均为 BF16。',
        playKey: 'batch', steps: [1, 4, 8, 11, 12, 16, 24, 32],
        controls: [
          { id: 'model', label: '模型', initial: 2, options: models.map(({ name }, index) => [index, name]) },
          { id: 'length', label: '每请求 token', initial: 4096, min: 1024, max: 32768, increment: 1024, format: integer },
          { id: 'batch', label: '设定并发', initial: 8, options: [1, 4, 8, 11, 12, 16, 24, 32].map((value) => [value, value + ' 个请求']) },
        ],
        render({ model, length, batch }) {
          const { parameters, layers } = models[model];
          const perToken = 2 * layers * 8 * 128 * 2;
          const weights = Number((2 * parameters / GiB).toFixed(3));
          const limit = 15.9 * 0.9;
          const reserve = 0.5;
          const available = limit - weights - reserve;
          const capacity = Math.floor(available * GiB / perToken);
          const need = batch * length * perToken / GiB;
          const overflow = need > available;
          return {
            chart: '<p>显存预算 · ' + gib(limit) + '</p>' + stackedBar([
              ['权重', weights, gib(weights), 'blue'], ['运行时预留', reserve, gib(reserve), 'orange'],
              ['KV 需求', Math.min(available, need), gib(need), overflow ? 'orange' : 'mint'],
              ['剩余', Math.max(0, available - need), gib(Math.max(0, available - need)), 'gray'],
            ], limit),
            metrics: [['KV 总容量', integer(capacity) + ' tok'], ['该长度最大并发', Math.floor(capacity / length)], ['当前并发的最大长度', integer(Math.floor(capacity / batch)) + ' tok']],
            insight: '当前需要 ' + integer(batch * length) + ' token。' +
              (overflow ? '超出显存预算 ' + gib(need - available) + '。' : '在解析式容量以内。'),
          };
        },
      },
      {
        id: 'pressure', tab: '并发压测', title: 'KV 池饱和时，耗时如何变化', basis: '实测回放',
        prompt: '逐档回放 2、4、8、16 路请求，对照总耗时与聚合吞吐。',
        source: '第 3 章 §3.3.3 · vLLM，Qwen3-4B，40,928-token 池，单请求 4,352 token。格子按池容量推算，实际调度以实验记录为准。',
        playKey: 'point', steps: [0, 1, 2, 3],
        controls: [{ id: 'point', label: '实测并发档', initial: 0, options: pressure.map(({ requests }, index) => [index, requests + ' 路']) }],
        render({ point }) {
          const { requests, wall, throughput } = pressure[point];
          const demand = requests * 4352;
          const pool = 40928;
          const slots = Math.floor(pool / 4352);
          const cells = Array.from({ length: requests }, (_, i) =>
            '<span class="' + (i < slots ? 'live' : 'waiting') + '">请求 ' + (i + 1) + '</span>'
          ).join('');
          return {
            chart: '<p>整请求容量估算 · 蓝色可同时驻留，橙色超出池容量</p>' +
              '<div class="cells" aria-hidden="true">' + cells + '</div>' +
              barRows([['KV 池需求', demand, Math.round(demand / pool * 100) + '%', demand > pool ? 'orange' : 'mint']], pool),
            metrics: [['KV 需求', integer(demand) + ' tok'], ['总耗时', wall.toFixed(2) + ' s'], ['聚合吞吐', throughput.toFixed(1) + ' tok/s']],
            insight: demand > pool
              ? '从 8 路加到 16 路，总耗时约翻倍，聚合吞吐仅从 131.1 提高到 142.3 tok/s。该档实际记录为 0 次抢占。'
              : '这一档的总 token 数仍在池内。播放到 16 路，可看到超池后的总耗时变化。',
          };
        },
      },
    ],
  };
})();
