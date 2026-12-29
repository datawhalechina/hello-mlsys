// 全书大纲：站点导航、侧边栏、全书目录、章节骨架与 README 目录均由此文件生成。
// 修改后运行 `npm run docs:sync-outline` 同步。

export const repoUrl = `https://github.com/${process.env.GITHUB_REPOSITORY || 'datawhalechina/hello-mlsys'}`

export const parts = [
  {
    prefix: '/part0-intro/',
    navText: '入门',
    title: '入门：协议与纸面演练',
    readmeTitle: '第 0 篇：入门',
    intro: '先约定怎么估算、怎么测量，再用纸笔算一遍。',
    chapters: [
      {
        path: '/part0-intro/chapter0/',
        source: 'docs/part0-intro/chapter0/index.md',
        code: 'code/part0-intro/chapter0',
        label: '第 0 章',
        number: '0',
        title: '协议与纸面演练',
        summary: '教程定位、硬件图谱、统一测量协议、模拟器工具链与能力边界',
        status: '✅',
        module: '性能分析基础',
        lead: '本章说明本教程的定位与学习路径，建立贯穿全书的统一测量协议，并认识模拟器工具链能做什么、不能做什么。读完后，你应该能用模拟器输出填写一份字段完整的纸面实验底稿。',
        sections: [
          ['教程定位与学习路径', '说明本教程与 hello-rocm、hello-gpu 的分工，以及“预测 → 实测 → 校准 → 决策”的学习闭环。'],
          ['AMD GPU 硬件图谱', '整理后续实验需要的算力、带宽、显存与互联参数，并注明参数来源。'],
          ['统一测量协议', '统一 token、GB/GiB、延迟与功耗口径，约定预热、重复次数、方差记录，以及校准集与留出集的划分。'],
          ['模拟器工具链与能力边界', '认识模拟器覆盖的性能、显存、排队与通信建模范围，区分已支持与待补齐的能力。'],
          ['纸面实验底稿', '用模拟器输出填写一份实验底稿，确认硬件版本、软件版本、预热次数、重复次数与留出配置等字段完整。']
        ]
      }
    ]
  },
  {
    prefix: '/part1-modeling/',
    navText: '建模与校准',
    title: '建模与校准',
    readmeTitle: '第 1 篇：建模与校准',
    intro: '一个模型在一张卡上能跑多快、占多少显存？先估算，再用真机校准。',
    chapters: [
      {
        path: '/part1-modeling/chapter1/',
        source: 'docs/part1-modeling/chapter1/index.md',
        code: 'code/part1-modeling/chapter1',
        label: '第 1 章',
        number: '1',
        title: '模拟器估算、Roofline 与瓶颈',
        summary: 'Roofline、算术强度、Compute-bound / Memory-bound 判定、计算时间量级估算',
        status: '✅',
        module: '性能分析基础',
        lead: '本章建立性能预测的第一层直觉：一个算子在给定硬件上的理论上限是多少，瓶颈落在计算还是访存。读完后，你应该能先用模拟器给出预测，再带着预测去看真机数据。',
        sections: [
          ['Roofline 模型', '理解 Attainable FLOPS = min(Peak FLOPS, AI × Peak Bandwidth) 的含义与适用边界。'],
          ['算术强度与瓶颈判定', '计算算子的算术强度，判断它是 Compute-bound 还是 Memory-bound。'],
          ['计算时间量级估算', '从工作量与硬件峰值估算执行时间的数量级。'],
          ['模拟器实验：预测典型算子的瓶颈与时间', '用模拟器预测矩阵乘、LayerNorm 与 FlashAttention 的瓶颈类型和预测时间，并用一个“看起来像 Compute-bound、实际受带宽限制”的算子校准直觉。']
        ]
      },
      {
        path: '/part1-modeling/chapter2/',
        source: 'docs/part1-modeling/chapter2/index.md',
        code: 'code/part1-modeling/chapter2',
        label: '第 2 章',
        number: '2',
        title: '第一次真机 Profile 与性能校准',
        summary: '真机准入检查、最小 Profile 跑通、误差归因、校准集与留出验证',
        status: '✅',
        module: '性能分析基础',
        lead: '本章第一次把模拟器预测带上真机：先跑通最小 Profile，再用校准集拟合修正系数，最后在留出配置上检验修正能否泛化。读完后，你应该能完成一次完整的“预测 → 实测 → 校准 → 留出验证”。',
        sections: [
          ['真机准入检查', '确认硬件、驱动与软件版本满足实验要求，并记录实验环境。'],
          ['第一次最小 Profile', '用 rocprof-compute 跑通一个简单 kernel，不追求全面指标，只确认工具链可用。'],
          ['校准集：预测与实测对比', '选取若干算子，对比模拟器预测与实测结果，计算误差并拟合修正系数。'],
          ['误差归因', '检查降频、内存碎片、软件版本与模拟器假设不一致等误差来源，并逐项记录。'],
          ['留出验证', '在未参与校准的算子上验证“预测 → 修正 → 再预测”的误差是否在可接受范围。'],
          ['端到端模型运行与 Profile', '跑通一个小规模 LLM 的端到端推理与 Profile。']
        ]
      },
      {
        path: '/part1-modeling/chapter3/',
        source: 'docs/part1-modeling/chapter3/index.md',
        code: 'code/part1-modeling/chapter3',
        label: '第 3 章',
        number: '3',
        title: '显存占用估算：模型权重与 KV Cache',
        summary: '权重显存、KV Cache、激活与碎片开销、最大可服务上下文与并发',
        status: '✅',
        module: '单机优化',
        lead: '本章回答“什么能放得下”：把显存拆成权重、KV Cache 与运行时开销三本账，先用公式手算，再与模拟器和真机读数对答案。',
        sections: [
          ['权重显存', '权重显存 = 参数量 × 每参数字节数。'],
          ['KV Cache 显存', '每 token KV 字节数 = 2 × 层数 × KV 头数 × 头维度 × 每元素字节数，理解 MHA 与 GQA 的差异。'],
          ['激活与碎片开销', '区分张量占用、allocated / reserved 与设备总占用。'],
          ['模拟器实验：最大可服务上下文与并发', '给定模型配置与序列长度，预测权重显存、每 token KV 显存，以及目标卡上的最大可服务上下文与并发数。'],
          ['真机验证：权重与 KV Cache', '对比加载模型前后的显存读数，观察推理框架的 KV Cache 预留行为。'],
          ['改变序列长度与并发', '调整最大序列长度或并发数，测量 KV Cache 增长并与公式预测对比。']
        ]
      },
      {
        path: '/part1-modeling/chapter4/',
        source: 'docs/part1-modeling/chapter4/index.md',
        code: 'code/part1-modeling/chapter4',
        label: '第 4 章',
        number: '4',
        title: '精度、量化方法与误差预算',
        summary: '数值格式、精度 / 延迟 / 显存三维权衡、误差预算分配',
        status: '✅',
        module: '单机优化',
        lead: '本章把量化当成一个多约束的设计问题：显存、延迟与质量三者同时有预算，哪个约束最先被撑破？读完后，你应该理解“显存减半”与“延迟下降”并不是一回事。',
        sections: [
          ['数值格式', '比较 FP16、BF16、FP8、INT8、INT4 的表示范围与精度差异。'],
          ['精度、延迟与显存的三维权衡', '理解量化如何同时影响三个维度，以及反量化开销从何而来。'],
          ['误差预算', '在质量底线约束下分配误差预算。'],
          ['模拟器实验：多约束下的量化方案筛选', '给定显存、延迟与精度损失约束，预测不同量化方案能否同时满足，并指出最先被撑破的约束。'],
          ['真机验证：显存、延迟与质量', '对同一模型的不同精度版本测量显存占用、延迟中位数与小评测集上的质量。'],
          ['低比特为什么不一定更快', '用实测数据解释量化收益的边界。']
        ]
      }
    ]
  },
  {
    prefix: '/part2-serving/',
    navText: '单机服务',
    title: '单机服务',
    readmeTitle: '第 2 篇：单机服务',
    intro: '从跑通模型到服务用户：请求多了会怎样，框架怎么选？最后做两个单机实战。',
    chapters: [
      {
        path: '/part2-serving/chapter5/',
        source: 'docs/part2-serving/chapter5/index.md',
        code: 'code/part2-serving/chapter5',
        label: '第 5 章',
        number: '5',
        title: '服务性能与服务质量',
        summary: '衡量推理服务的延迟与有效吞吐，按 SLO 判断达标容量和服务余量。比较开环与闭环压测，用排队论分析等待，讲解连续批处理中的请求调度与缓存约束，并通过离散事件模拟预测服务表现。',
        status: '✅',
        module: '服务评测',
        lead: '本章从单次推理走向在线服务：请求会排队，延迟有分布，SLA 由尾部决定。读完后，你应该能预测并实测出“SLA 即将被突破”的并发水位。',
        sections: [
          ['服务延迟指标', '定义 TTFT、TPOT / ITL 与端到端延迟。'],
          ['分位数与尾延迟', '理解 P50、P95、P99 在 SLA 中的作用。'],
          ['并发、吞吐与排队拐点', '理解并发数与吞吐的关系，以及排队拐点的成因；区分 batch 大小与在线用户数。'],
          ['模拟器实验：P99 随并发的变化', '给定服务时间分布与到达率，预测 P99 随并发增长的曲线，标出 SLA 水位。'],
          ['真机压测：扫描并发', '启动推理服务，扫描并发并输出 TTFT、TPOT 与 P99 曲线。'],
          ['拐点对比与误差来源', '对比预测与实测拐点，分析 KV Cache 抢占、调度延迟与算力饱和等误差来源。']
        ]
      },
      {
        path: '/part2-serving/chapter6/',
        source: 'docs/part2-serving/chapter6/index.md',
        code: 'code/part2-serving/chapter6',
        label: '第 6 章',
        number: '6',
        title: '推理框架的系统取舍、Profile 与性能分析',
        summary: '推理框架四条取舍轴、显存先行预筛、并发容量与粗筛外推、框架级 Profile 归因与按约束选型',
        status: '✅',
        module: '单机优化',
        lead: '本章用前面建立的 Roofline、内核剖析、显存与排队模型，解释不同推理框架在同一场景下的差异，并在列明混淆变量的前提下做出选型决策。',
        sections: [
          ['推理框架的系统取舍与测量规范', '拆解执行路径、算子融合、调度策略与缓存组织四条取舍轴，明确测量规范与流式 TPOT 口径陷阱。'],
          ['静态显存预筛与模型边界', '用静态显存公式与 128K OOM 案例先排除不可行配置，区分确定性静态显存模型与高并发动态延迟模型的可靠性边界。'],
          ['并发扫描与有效容量', '对比主扫描下裸吞吐与 SLO 有效吞吐的背离，并用 Little 定律与容量排查追查延迟去向。'],
          ['容量探测：粗筛外推与真机验收的分工', '讨论如何用粗扫描与轻量外推缩小搜索区间，说明小样本外推的局限以及目标水位必须真机验收的原因。'],
          ['框架级内核剖析与综合归因', '比较每步发射数、批摊薄发射密度、GPU 忙碌比例与算子构成，串联 Roofline、显存与排队模型解释框架差距。'],
          ['混淆变量审计与选型边界', '审计端到端比较中的不等价变量，建立按业务约束选型与触发重新实测的通用边界。']
        ]
      },
      {
        path: '/part2-serving/chapter6-1/',
        source: 'docs/part2-serving/chapter6-1/index.md',
        code: 'code/part2-serving/chapter6-1',
        label: '第 6.1 章',
        number: '6.1',
        title: '实战：端侧部署助手',
        summary: '资源受限场景下的模型、精度、上下文与 KV 配置选型',
        status: '✅',
        module: '单机优化',
        lead: '本章在资源受限的端侧约束下，与 AI 一起完成一次部署选型：先用模拟器筛选候选方案，再选少量配置实测，把采纳、修改或否决的理由写进决策日志。',
        sections: [
          ['端侧约束与候选方案', '明确显存、首 token 延迟与解码速度约束，列出模型与量化候选。'],
          ['模拟器筛选', '预测哪些组合能同时满足约束，并指出最紧的约束。'],
          ['真机验证', '对选中的配置测量显存、TTFT 与解码速度，与预测的可服务性对比。'],
          ['设计决策与决策日志', '在“能放下但更慢”与“更小模型但更快”之间做出取舍并记录理由。']
        ]
      },
      {
        path: '/part2-serving/chapter6-2/',
        source: 'docs/part2-serving/chapter6-2/index.md',
        code: 'code/part2-serving/chapter6-2',
        label: '第 6.2 章',
        number: '6.2',
        title: '实战：单机服务满足 SLO',
        summary: '单卡容量规划：显存上界与排队上界、实测拐点与留出验证',
        status: '✅',
        module: '单机优化',
        lead: '本章综合运用量化、排队与推理框架三章的模型，在单机上通过框架参数、量化与并发限制满足给定 SLO。',
        sections: [
          ['SLO 目标与容量上界', '用显存模型预测可开的最大 KV Cache，用排队模型预测目标 SLO 下的最大安全并发，两者取小。'],
          ['实测拐点', '扫描并发，找到 P99 刚好不超标的并发点，并与预测上界对比。'],
          ['误差归因', '分析显存碎片、调度开销与功耗降频等偏差来源。'],
          ['留出验证', '更换 prompt 长度分布，检查之前选定的并发限制是否仍然安全。']
        ]
      }
    ]
  },
  {
    prefix: '/part3-multi-gpu/',
    navText: '多卡协同',
    title: '多卡协同',
    readmeTitle: '第 3 篇：多卡协同',
    intro: '一张卡不够用时，怎么拆模型，通信要付出多少代价？最后设计一个推理集群。',
    chapters: [
      {
        path: '/part3-multi-gpu/chapter7/',
        source: 'docs/part3-multi-gpu/chapter7/index.md',
        code: 'code/part3-multi-gpu/chapter7',
        label: '第 7 章',
        number: '7',
        title: '通信代价模型与 Scale-up / Scale-out',
        summary: '节点内与节点间互联、集合通信原语、Ring-AllReduce、α–β 代价模型、张量并行通信占比与真机校准',
        status: '✅',
        module: '进阶协同',
        lead: '本章建立通信的一阶代价模型 T ≈ α + β × Data，分析张量并行的通信占比，并用真机实测校准模型参数。读完后，你应该能判断一次集合通信处在延迟主导区还是带宽主导区，并把纸面估算落地到真实硬件。',
        sections: [
          ['硬件互联与扩展轴', '比较节点内专用直连、通用 PCIe 与跨节点网络的物理路径与量级差异，区分 Scale-up 与 Scale-out。'],
          ['集合通信原语与 Ring 算法', '理解 All-Gather、Reduce-Scatter、All-Reduce 和 All-to-All 的数据流动，推导 Ring-AllReduce 流量与 algbw/busbw。'],
          ['α–β 通信代价模型', '用启动开销与带宽项刻画通信时间，导出延迟主导区与带宽主导区的分界拐点 D* 及高速链路加速区间。'],
          ['张量并行的通信占比', '结合矩阵列切分与行切分估算单层通信占比，分析互联选择、并行规模与模型宽度的影响。'],
          ['通信模型的真机校准', '对照硬件规格与通信库实测的差距，拟合有效参数并重估真机拐点，明确不同测速路径的适用范围。']
        ]
      },
      {
        path: '/part3-multi-gpu/chapter8/',
        source: 'docs/part3-multi-gpu/chapter8/index.md',
        code: 'code/part3-multi-gpu/chapter8',
        label: '第 8 章',
        number: '8',
        title: '模型并行策略与显存 / 算力拆解',
        summary: 'DP / TP / PP 切分维度、推理显存红线、TP 通信预算与规模外推、PP 气泡与微批门槛、训练态 FSDP 与综合决策',
        status: '✅',
        module: '进阶协同',
        lead: '本章从显存、算力与通信三个维度拆解模型并行策略：比较 DP、TP、PP 与 FSDP 的代价边界，给出 10% 通信与气泡预算线的定量判据，并汇成一套四步切分决策流程。',
        sections: [
          ['并行切分路径与算力分布', '比较 DP、TP 与 PP 的切分维度，推导三者在单卡计算量上的等价性与 PP 末级负载特征。'],
          ['推理显存占用与卡容量边界', '核算推理四项显存与 GQA 键值头切分冗余边界，按显卡可用显存上限筛选可行方案。'],
          ['张量并行与通信占比边界', '映射注意力与前馈层的行列切分，用 10% 预算线比较 Prefill/Decode 通信占比并外推至更大模型规模。'],
          ['流水线并行与微批调度', '区分点对点传输开销与 GPipe 气泡比例，推导压缩气泡的最小微批门槛及 TP/PP 互补关系。'],
          ['训练态的数据并行与 FSDP 全分片', '拆解混合精度 16 字节模型状态与 ZeRO/FSDP 分片流程，分析批大小对训练通信占比的影响。'],
          ['并行切分决策', '把显存红线、互联通信预算与流水线微批门槛串成四步决策流程，通过端到端案例演练多卡选型。']
        ]
      },
      {
        path: '/part3-multi-gpu/chapter8-1/',
        source: 'docs/part3-multi-gpu/chapter8-1/index.md',
        code: 'code/part3-multi-gpu/chapter8-1',
        label: '第 8.1 章',
        number: '8.1',
        title: '实战：负载启发的推理集群设计',
        summary: '冻结的 deep-research 轨迹上以总墙钟最短为目标：32B/7B 两档模型协作与多种并行策略，先模拟筛选配置，并在 8×W7900D 上用替代模型做全量轨迹真机重放',
        status: '✅',
        module: '进阶协同',
        lead: '本章是全书的结营章：给定一条冻结的 claudecode deep-research 轨迹（50+ subagent、32B/7B 两档请求），先在四张 48 GiB 教学卡上模拟筛选配置并留存预测，再用 8×W7900D 上的替代模型做全量轨迹真机重放，明确区分模拟、实测与校准边界。',
        sections: [
          ['冻结轨迹与约束', '固定的 deep-research 轨迹：50+ subagent、多控制节点 RAG、32B/7B 两档请求；请求内容冻结不可改，infra 策略是唯一决策变量。'],
          ['候选 infra 配置', '四张 48 GiB 教学卡（声明几何）上的部署参考：32B 的并行/精度候选与 7B 的副本数，显存余量、并行通信开销与排队长度的取舍。'],
          ['墙钟目标与调度', '以总墙钟最短为目标的 DAG 调度：subagent 依赖与到达顺序、优先级/抢占、批处理与 KV 预算。'],
          ['实测分层与回退', '模拟为主线的教学预测；真机在 8×W7900D 上用替代模型重放全量轨迹（验证流程与规模，非精度校准）；无集群资源时可用 CPU 复现模拟。'],
          ['验证边界与外推', '第二条轨迹检验配置排序；区分教学模拟、替代模型真机重放与未完成的同口径校准。']
        ]
      }
    ]
  },
  {
    prefix: '/part4-electives/',
    navText: '选修与案例库',
    title: '选修与案例库',
    readmeTitle: '第 4 篇：选修与案例库',
    intro: '按兴趣选读，不影响主线。',
    chapters: [
      {
        path: '/part4-electives/',
        source: 'docs/part4-electives/index.md',
        code: 'code/part4-electives',
        label: '',
        number: '',
        title: '选修与案例库',
        summary: '优先选修实验与扩展案例卡',
        status: '🚧',
        module: '选修',
        lead: '必修章节之后的优先选修与扩展案例卡。案例卡统一按“场景 → 预测 → 验证 → 复盘”组织：学生页先给问题、约束与模拟入口，实测答案和原因放复盘页。',
        sections: [
          ['C05（优先选修）：KV 搬运 vs 重算', '已有解析计算器；补 AMD 实际传输与重算参数、路径分解和边界验证。'],
          ['案例卡清单', '统一格式“场景 → 预测 → 验证 → 复盘”：02 缓存层次、04 双卡 MTP、05 投机解码、06 MoE 路由、09 MLA/CSA/HCA、11 存储后端、双机互联。'],
          ['案例 E12（选修，观察卡）：H200 vs 910C 跨平台纸面校准', '第三平台观察卡：RBA 冻结微基准代位实测，拟合 eta/beta 后对任务级 SOL% 做留出检验；910C 无课程真机、RBA 仓库无 license，仅引用 + 链接。'],
          ['移出必修', '07 MoE kernel 参数调优移出必修，关联 hello-gpu 作为选读。']
        ]
      }
    ]
  },
  {
    prefix: '/appendix/',
    navText: '附录',
    title: '附录',
    readmeTitle: '附录',
    chapters: [
      ['a', 'hardware', '硬件参数'],
      ['b', 'model-cards', '模型卡'],
      ['c', 'glossary', '术语表'],
      ['d', 'references', '参考资源'],
      ['e', 'community', '社区共建'],
      ['f', 'troubleshooting', '常见失败模式与排查清单']
    ].map(([letter, slug, title]) => ({
      path: `/appendix/appendix-${letter}-${slug}/`,
      source: `docs/appendix/appendix-${letter}-${slug}/index.md`,
      label: `附录 ${letter.toUpperCase()}`,
      number: '',
      title,
      summary: '待补充',
      status: '🚧',
      module: '——',
      lead: '待补充。',
      sections: []
    })).map((chapter) => chapter.title === '常见失败模式与排查清单'
      ? { ...chapter, summary: '含 rocprofv3 PMC 修复记录', status: '✅' }
      : chapter)
  }
]

export const chapters = parts.flatMap((part) => part.chapters.map((chapter) => ({ ...chapter, part })))

export function chapterHeading(chapter) {
  return chapter.label ? `${chapter.label} ${chapter.title}` : chapter.title
}

export const navItems = [
  { text: '首页', link: '/' },
  { text: '全书目录', link: '/curriculum/' },
  {
    text: '阅读教程',
    items: parts.map((part) => ({
      text: part.navText,
      link: part.chapters[0].path,
    })),
  },
]

export const sidebar = parts.map((part) => ({
  text: part.readmeTitle,
  collapsed: false,
  items: part.chapters.map((chapter) => ({
    text: chapterHeading(chapter),
    link: chapter.path,
  })),
}))
