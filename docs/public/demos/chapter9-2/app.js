(()=>{'use strict';
const D=globalThis.Ch92Data,M=globalThis.Ch92Models;
const C={primary:'#386cdb',secondary:'#22a692',orange:'#e49847',pale:'#eef2f7',neutral:'#b4c1d4',red:'#c0564a'};
const n=(v,d=3)=>v===null||v===undefined?'—':v.toLocaleString('zh-CN',{maximumFractionDigits:d});
const text=(x,y,t,cls='',align='')=>`<text x="${x}" y="${y}" class="${cls}" ${align?`text-anchor="${align}"`:''}>${t}</text>`;
const rect=(x,y,w,h,c,extra='')=>`<rect x="${x}" y="${y}" width="${Math.max(0,w)}" height="${h}" rx="5" fill="${c}" ${extra}/>`;
const line=(x,y,x2,y2,c='#e9edf3',extra='')=>`<line x1="${x}" y1="${y}" x2="${x2}" y2="${y2}" stroke="${c}" ${extra}/>`;
const dot=(x,y,c=C.orange,r=4)=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${c}" stroke="white" stroke-width="2"/>`;
const stat=(label,value,unit='')=>`<div><small>${label}</small><b>${value}</b><em>${unit}</em></div>`;
const legend=(labels)=>labels.map(([s,c])=>`<span><i style="background:${c}"></i>${s}</span>`).join('');
const slider=(key,label,min,max,step,value,unit='',digits=2)=>({key,label,min,max,step,value,unit,digits});
const select=(key,label,options,value)=>({key,label,options,value});
const VERD=v=>v.p99<2000&&v.completion>=0.99?'PASS':'FAIL';
const specs={
dualcap:{title:'两个容量上界：显存与排队，取小',hint:'容量规划从算两个上界开始，取小生效。',tag:'解析模型',formula:'显存上界 = (util×16 − 权重 3.17 − 运行时 0.54) GiB ÷ 每 token KV 字节；负载需求 = Σ(输入+输出)',source:'KV 每 token 字节为 GQA 公式（1.7B BF16 = 114 KiB）；池锚点 9.09 GiB 为存档模拟器预留值（util 0.8），其余 util 为线性近似；负载需求手算自冻结十二条请求。全部为解析计算，不执行 GPU。',controls:[slider('util','显存预算 util',.5,.95,.05,.8,'',2),select('kv','KV 精度',[['BF16','BF16 · 112 KiB/token'],['FP8','FP8 · 56 KiB/token'],['INT8','INT8 · 56 KiB/token']],'BF16')]},
timeline:{title:'请求时间线：准入排队与预填充串行',hint:'播放键让时间从 0 走过：上半逐条揭示三段色带，下半同一条时间轴上 TTFT 随到达抬落。',tag:'实测数据（模拟重放）',formula:'TTFT = first_token − arrival；准入等待 = started − arrival',source:'runs/ch92-sweep-20261207/response-<variant>.json · 模拟器 1.24.0 确定性重放，种子 42，simulated / uncalibrated。四档并发逐条取自存档响应，不插值。',vb:'0 0 590 430',controls:[select('variant','并发档',[['conc32','基准 · 并发 32'],['conc8','并发 8'],['conc4','并发 4 · FAIL 档'],['conc1','并发 1 · 严格串行']],'conc32')]},
sweep:{title:'并发扫描：拐点、饱和点与 goodput 平台',hint:'只动并发上限一个旋钮的九轮扫描，取六档。',tag:'实测数据（模拟重放）',formula:'goodput = 合格请求输出 ÷ 窗口；合格 = TTFT < 2000 ms；窗口 = 末条完成 − 首条到达',source:'runs/ch92-sweep-20261207/summary.json · 模拟器 1.24.0，种子 42，simulated / uncalibrated。16 / 32 / 64 三档逐位相同是在途峰值 ≤ 12 的饱和证据，不是巧合。',controls:[select('view','指标视图',[['throughput','吞吐 · goodput vs 裸'],['latency','延迟 · TTFT P50 / P99'],['footprint','足迹 · 窗口与 KV 峰值']],'throughput')]},
chunked:{title:'分块预填充：一个逐条读的负结果',hint:'三档块大小全线恶化——负结果也是资产。',tag:'实测数据 / 负结果',formula:'单变量对照：并发 32 固定，只动 chunked_prefill_tokens ∈ {256, 1024, 4096}',source:'runs/ch92-sweep-20261207/summary.json · 与基准同种子同负载。配置事实（分块时 mixed_batching=False）核自 agent 协议校验代码；归因是开放问题，标待补。',controls:[select('metric','指标',[['p50','TTFT P50（ms）'],['p99','TTFT P99（ms）'],['goodput','goodput（tok/s）'],['window','窗口（s）'],['kv','KV 峰值（GiB）']],'p50')]},
p99stats:{title:'12 条样本的 P99 与统计边界',hint:'播放键按 TTFT 从小到大揭示圆点：P99 落在最后揭示的那几条之间。n = 12 时它几乎就是最大值。',tag:'实测数据 / 口径检查',formula:'P99 = 线性插值分位数；n = 12 时落在最两条之间',source:'runs/ch92-sweep-20261207/summary.json · 逐请求 TTFT 来自存档响应；负载 meta 自我注明"十二条请求撑不起 P99 结论"。零方差是确定性模拟的性质，不是样本充分。',controls:[select('variant','并发档',[['conc1','并发 1'],['conc4','并发 4'],['conc8','并发 8'],['conc16','并发 16'],['conc32','并发 32 · 基准'],['conc64','并发 64']],'conc32')]}
};
function renderScene(kind,v,p){let svg='',stats='',message='',warn=false,labels=[];
if(kind==='dualcap'){const pool=M.poolGiB(v.util,D.device.weightsGib,D.device.runtimeGib),cap=M.capTokens(pool,M.kvBytes[v.kv]),dem=M.demandTokens(D.workload),peak=D.peak.kvPeakTokens;const mx=Math.max(cap,dem,peak)*1.15,X=t=>150+t/mx*390;
svg=text(18,26,'在途 token：上界 vs 需求 vs 实测峰值','bold');[['显存上界 · 池÷token',cap,C.primary],['负载需求 · 全在途',dem,C.orange],['实测 KV 峰值',peak,C.secondary]].forEach(([nm,val,c],i)=>{const y=44+i*56;svg+=text(18,y+16,nm,'small')+rect(150,y,390,24,'#f3f6fb')+rect(150,y,(X(val)-150)*p,24,c)+text(150,y+44,n(val/1e4,2)+' 万 token','small');});
stats=stat('KV 池',n(pool,2),'GiB')+stat('显存上界',n(cap/1e4,2),'万 token')+stat('负载需求',n(dem/1e4,2),'万 token')+'';const ratio=cap/dem;if(ratio<1){warn=true;stats+=stat('上界 ÷ 需求',n(ratio,2),'×');message='显存上界小于负载需求：显存先生效——这正是练习 1 的角色反转变体。单卡内没有任何旋钮组合能救（KV 量化减半也差一个数量级），结论是"这份负载不属于单机"。';}else{stats+=stat('上界 ÷ 需求',n(ratio,1),'×');message='显存上界对这份负载有 '+n(ratio,1)+' 倍余量，不生效；绑定的是排队侧的 SLO 安全并发——9.3 节扫描给出拐点在 4 与 8 之间。取小生效的是用户感受得到的那一条。';}if(v.kv!=='BF16')message+=' KV 精度减半使上界翻倍：需求逼近上界时，KV 精度是第一出路。';message+=' 池为线性近似（锚点：存档预留 9.09 GiB @ util 0.8）。';labels=[['显存上界',C.primary],['负载需求',C.orange],['实测峰值',C.secondary]];}
if(kind==='timeline'){const rows=D.timelines[v.variant];const mx=Math.max(...rows.map(r=>r.finished))*1.02,X=t=>70+t/mx*440;const T=p*mx;
const tt=rows.map(r=>M.segments(r).ttft),maxT=Math.max(...tt,2200)*1.05,Y=val=>402-val/maxT*62;
svg=text(18,16,'上半：到达 → 准入等待 → 预填充 → 解码（竖线 = 播放到的时刻）','bold');
let revealed=0;
rows.forEach((r,i)=>{const y=30+i*22;svg+=text(18,y+11,r.id,'small');const vis=Math.min(r.finished,T);
if(vis>r.arrival){revealed++;const wEnd=Math.min(r.started,vis),pEnd=Math.min(r.first,vis);
if(wEnd>r.arrival)svg+=rect(X(r.arrival),y,Math.max(1.5,X(wEnd)-X(r.arrival)),13,C.neutral);
if(pEnd>r.started)svg+=rect(X(r.started),y,Math.max(1.5,X(pEnd)-X(r.started)),13,C.primary);
if(vis>r.first)svg+=rect(X(r.first),y,Math.max(1.5,X(vis)-X(r.first)),13,C.orange);
if(r.first<=T){svg+=dot(X(r.first),y+6.5,C.red,3.5);svg+=text(585,y+11,n(M.segments(r).ttft,0)+' ms','small','end');}
else svg+=text(585,y+11,'—','small','end');}
else svg+=text(585,y+11,'—','small','end');});
svg+=text(18,318,'下半：同一时间轴上的 TTFT（圆点 = 该请求首 token 出现）','bold');
svg+=line(X(0),402,X(mx),402,C.neutral);
if(2000<=maxT)svg+=line(X(0),Y(2000),X(mx),Y(2000),C.red,'stroke-dasharray="6 4" stroke-width="1.5"')+text(X(mx)+4,Y(2000)+4,'红线 2000','small');
const shown=rows.filter(r=>r.first<=T);
if(shown.length>1)svg+=`<polyline points="${shown.map(r=>X(r.arrival)+','+Y(M.segments(r).ttft)).join(' ')}" fill="none" stroke="${C.primary}" stroke-width="2"/>`;
shown.forEach(r=>{svg+=dot(X(r.arrival),Y(M.segments(r).ttft),C.red,4.5);});
[0,5000,10000,15000].forEach(t=>{if(t<mx)svg+=text(X(t),416,n(t/1000,0)+'k','small','middle');});
svg+=line(X(T),24,X(T),404,C.secondary,'stroke-width="2"')+`<text x="${Math.min(X(T)+5,470)}" y="30" class="small" fill="${C.secondary}">t = ${n(T,0)} ms</text>`;
const vr=D.variants.find(x=>x.variant===v.variant);const t3=rows.find(r=>r.id==='r003'),t4=rows.find(r=>r.id==='r004');const diff=v.variant==='conc32'?t4.started-t3.first:null;
stats=stat('已揭示',revealed,'/ 12')+stat('TTFT P99',n(vr.p99,1),'ms')+stat('r004 准入 − r003 首 token',diff===null?'—':n(diff,1),'ms');
const story=' 时间故事：早到的短请求几乎不排队；t ≈ 1000–1050 ms 六条扎堆，长预填充占住算力，后面请求的 TTFT 被抬高；只有并发足够、槽位宽松时，t > 2000 ms 新到的短请求才回到 ~20 ms。';
if(v.variant==='conc32')message='r004 在 600 ms 到达却等了 54.9 ms 才进场：它的准入时刻恰好等于 r003 首 token 时刻（差 '+n(diff,1)+' ms）——短请求等整段长预填充做完。'+story;
else if(v.variant==='conc8')message='conc8 仍有准入等待：r010 等到 2144.6 ms 才进场（约 1.09 s 等待），P99 1075.6 ms 包含这段等待；r011/r012 的准入等待约 492.6 / 799.5 ms。“并发到 10 才消失”仅据细则，存档缺 conc10，标待确认。'+story;
else if(v.variant==='conc4')message='FAIL 档：爆发段 r010–r012 被准入排队顶到 2872–3695 ms，P99 3635.9 ms 越线——准入排队叠加在预填充串行之上。'+story;
else message='严格串行：r012 要等前面十一条全部跑完，TTFT 15038 ms；只有 3/12 合格，goodput 21.4 对裸吞吐 74.9。'+story;message+=' 延迟的抬落先找占用者，再谈开销。';labels=[['准入等待',C.neutral],['预填充',C.primary],['解码',C.orange],['首 token → TTFT',C.red]];}
if(kind==='sweep'){const rows=D.variants.slice(0,6);const isT=v.view==='throughput',isL=v.view==='latency';const mx=isT?Math.max(...rows.map(r=>r.raw))*1.15:isL?Math.max(...rows.map(r=>r.p99))*1.15:Math.max(...rows.map(r=>r.window))*1.15;const X=val=>110+val/mx*430;
svg=text(18,16,isT?'goodput 与裸吞吐（tok/s）':isL?'TTFT P50 / P99（ms）· 红线 = 2000 ms':'窗口（s）· 两根条独立标尺，读数字','bold');
rows.forEach((r,i)=>{const y=34+i*44;svg+=text(18,y+10,'conc '+r.conc,'small')+text(18,y+26,VERD(r),'small');
if(isT){svg+=rect(110,y,430*r.goodput/mx*p,12,C.primary)+text(110+430*r.goodput/mx+6,y+10,n(r.goodput,1),'small')+rect(110,y+16,430*r.raw/mx*p,12,C.orange)+text(110+430*r.raw/mx+6,y+26,n(r.raw,1),'small');}
else if(isL){svg+=rect(110,y,430*r.p50/mx*p,12,C.primary)+text(110+430*r.p50/mx+6,y+10,n(r.p50,1),'small')+rect(110,y+16,430*r.p99/mx*p,12,C.orange)+text(110+430*r.p99/mx+6,y+26,n(r.p99,1),'small');}
else{svg+=rect(110,y,430*r.window/mx*p,12,C.primary)+text(110+430*r.window/mx+6,y+10,n(r.window,2)+' s','small')+rect(110,y+16,430*(r.kv/Math.max(...rows.map(q=>q.kv)))*1.0/1.0*p,12,C.secondary)+text(110+430*(r.kv/Math.max(...rows.map(q=>q.kv)))+6,y+26,n(r.kv,2)+' GiB · 合格 '+r.elig+'/12','small');}});
if(isL&&2000<mx)svg+=line(110+430*2000/mx,28,110+430*2000/mx,300,C.red,'stroke-dasharray="6 4" stroke-width="2"')+`<text x="${110+430*2000/mx+6}" y="312" class="small" fill="${C.red}">红线 2000 ms</text>`;
if(isT){const c1=rows[0];stats=stat('conc1 背离',n(c1.raw/c1.goodput,1),'×')+stat('goodput 平台',n(rows[3].goodput,1),'tok/s')+stat('饱和点',16,'');message='goodput 沿 21.4 → 150.9 → 199.2 → 200.7 爬升后停在 ~201 tok/s 的平台；并发 1 的裸吞吐 74.9 对 goodput 21.4 背离 3.5 倍——过载越重两个数字分得越开。拐点在 4 与 8 之间，饱和点 16（在途峰值 ≤ 12）。';}
else if(isL){stats=stat('conc4 P99',n(rows[1].p99,1),'ms')+stat('conc8 P99',n(rows[2].p99,1),'ms')+stat('conc16 P99',n(rows[3].p99,1),'ms');message='拐点在 4 与 8 之间：conc4 的 P99 3635.9 越线（准入排队叠加预填充串行），conc8 回落到 1075.6。P99 随并发单调改善但 goodput 到平台就停——延迟是约束，产出是目标。';}
else{stats=stat('conc1 窗口',n(rows[0].window,2),'s')+stat('conc16 窗口',n(rows[3].window,2),'s')+stat('KV 峰值',n(rows[3].kv,2),'GiB');message='窗口从 17.95 s 缩到 6.70 s 后不再变化；KV 峰值 0.90 → 2.67 GiB 对 9.09 GiB 的池始终有余量——显存侧从不绑定这份负载。';}
labels=isT?[['goodput',C.primary],['裸吞吐',C.orange]]:isL?[['P50',C.primary],['P99',C.orange]]:[['窗口',C.primary],['KV 峰值',C.secondary]];}
if(kind==='chunked'){const rows=D.chunked;const key={p50:'p50',p99:'p99',goodput:'goodput',window:'window',kv:'kv'}[v.metric];const unit={p50:'ms',p99:'ms',goodput:'tok/s',window:'s',kv:'GiB'}[v.metric];const mx=Math.max(...rows.map(r=>r[key]))*1.2;warn=true;
rows.forEach((r,i)=>{const y=44+i*56;svg+=text(18,y+16,r.name,'small')+rect(150,y,390,24,'#f3f6fb')+rect(150,y,390*r[key]/mx*p,24,i===0?C.secondary:C.orange)+text(150,y+44,n(r[key],1)+' '+unit+' · 合格 '+r.elig+'/12','small');});
stats=stat('P50 恶化',n(rows[1].p50/rows[0].p50,0),'×')+stat('goodput 塌落',n(rows[0].goodput-rows[1].goodput,1),'tok/s')+stat('块大小档位',3,'');
message='三档全线恶化且彼此接近：连 4096 的大块（长请求只切两段）也一样差，单块短请求的 TTFT 也膨胀 ~30 倍，KV 峰值反而下降——模式是"全部排队"，不是块内效率问题。';
if(v.metric==='p50'||v.metric==='p99')message+=' 连本来只有一块的 256-token 请求也从 ~20 ms 膨胀到 ~4000 ms。';
if(v.metric==='goodput')message+=' 合格数从 12/12 跌到 4/12：靠排队换来的"完成"不算合格。';
if(v.metric==='window')message+=' 整个预填充阶段像被串行化并拉长，而不是被交错隐藏。';
if(v.metric==='kv')message+=' 同时在途的请求变少（2.67 → 1.80 GiB），执行结构整体变了。';message+=' 可核查的配置事实：当前 agent 协议分块时不做混合批（每块独立成轮）；主导假设是每块固定开销加预填充流串行——坐实需要迭代级证据，归因开放（待补）。';labels=[['基准（不分块）',C.secondary],['分块档位',C.orange]];}
if(kind==='p99stats'){const vr=D.variants.find(x=>x.variant===v.variant);const ts=vr.ttfts;const mx=Math.max(ts[ts.length-1],2000)*1.08,X=t=>60+t/mx*470;
svg=text(18,20,'12 条 TTFT 分布（ms）· 红线 = 2000','bold');svg+=line(60,150,530,150,C.neutral);[0,5000,10000,15000].forEach(t=>{if(t<mx)svg+=line(X(t),144,X(t),156,C.neutral)+text(X(t),172,n(t/1000,0)+'k','small','middle');});
ts.forEach((t,i)=>{if(p>=(i+1)/(ts.length+1))svg+=dot(X(t),150,C.primary,5);});
if(p>0.9)[['P50',vr.p50,C.secondary],['P99',vr.p99,C.orange],['max',ts[ts.length-1],C.red]].forEach(([nm,val,c],i)=>{svg+=line(X(val),60+i*24,X(val),144,c,'stroke-dasharray="4 4" stroke-width="2"')+`<text x="${X(val)+5}" y="${56+i*24}" class="small" fill="${c}">${nm} ${n(val,1)}</text>`;});
if(2000<mx)svg+=line(X(2000),40,X(2000),160,C.red,'stroke-width="2"')+`<text x="${X(2000)+5}" y="36" class="small" fill="${C.red}">红线</text>`;
svg+=text(18,200,'每个圆点是一条请求；P99 插值落在最两条之间','small');
stats=stat('样本 n',12,'')+stat('P50',n(vr.p50,1),'ms')+stat('P99',n(vr.p99,1),'ms')+'';stats+=stat('最大值',n(ts[ts.length-1],1),'ms · '+vr.maxId);
message='n = 12 时 P99 与最大值几乎重合：它度量的是"这份负载里最倒霉的一条"（'+vr.maxId+'）。换一份负载，最倒霉的那条就换了，结论不迁移。';
if(vr.p99>=2000){warn=true;message+=' 这一档 P99 越线：'+vr.maxId+' 的 '+n(vr.p99,0)+' ms 就是判定依据本身。';}
message+=' 同种子零方差消掉的是噪声、消不掉抽样误差；完成率护栏 0.99 定义"通过"的边界（当前协议无拒绝/抢占路径，恒为 1.00）。';labels=[['单请求 TTFT',C.primary],['P99',C.orange],['最大值 / 红线',C.red]];}
return{svg,stats,message,warn,labels};}
const stand=document.querySelector('#standalone-scene');if(stand){const key=new URLSearchParams(location.search).get('scene')||'dualcap';if(specs[key]){const el=document.createElement('section');el.className='lab';el.id='scene-'+key;el.dataset.scene=key;stand.append(el);}else stand.textContent='未找到这个演示，请返回章节重新选择。';}
const instances=[];let raf=0,previous=0;
function animate(time){const dt=previous?Math.min(time-previous,100):0;previous=time;let active=false;for(const i of instances)if(i.playing){i.progress=Math.min(1,i.progress+dt/6500);i.draw();if(i.progress>=1){i.playing=false;i.play.textContent='重播';}else active=true;}if(active)raf=requestAnimationFrame(animate);else{raf=0;previous=0;}}
function start(){if(!raf){previous=0;raf=requestAnimationFrame(animate);}}
for(const el of document.querySelectorAll('[data-scene]')){const kind=el.dataset.scene,d=specs[kind];if(!d)continue;const values=Object.fromEntries(d.controls.map(c=>[c.key,c.value]));
el.innerHTML=`<div class="lab-head"><div><span class="kicker ${d.tag.includes('示意')||d.tag.includes('负结果')?'amber':''}">${d.tag}</span><h4>${d.title}</h4><p>${d.hint}</p></div><button class="expand" aria-expanded="false">放大</button></div><div class="lab-body"><div class="viz"><div class="legend"></div><svg class="scene-svg" viewBox="0 0 590 302" role="img" aria-label="${d.title}"></svg><div class="stats" aria-live="off"></div><div class="insight"></div><div class="formula">${d.formula}</div></div><div class="controls">${d.controls.map(c=>c.options?`<div><label for="${el.id}-${c.key}">${c.label}</label><select id="${el.id}-${c.key}" data-key="${c.key}">${c.options.map(([val,label])=>`<option value="${val}" ${val===c.value?'selected':''}>${label}</option>`).join('')}</select></div>`:`<div><label for="${el.id}-${c.key}">${c.label}<output data-output="${c.key}"></output></label><input id="${el.id}-${c.key}" data-key="${c.key}" type="range" min="${c.min}" max="${c.max}" value="${c.value}" step="${c.step}"></div>`).join('')}<div class="data-note"></div></div></div><div class="playback"><button class="play">播放</button><button class="step">单步</button><button class="reset">重置</button><label for="${el.id}-progress">进度</label><input id="${el.id}-progress" class="progress" type="range" min="0" max="100" step="1" value="0" aria-label="动画进度"><output class="percent">0%</output></div><div class="source">${d.source}</div>`;
const play=el.querySelector('.play'),svg=el.querySelector('svg'),stats=el.querySelector('.stats'),insight=el.querySelector('.insight');
const i={el,play,playing:false,progress:1,draw(){const r=renderScene(kind,values,this.progress);svg.setAttribute('viewBox',d.vb||'0 0 590 302');svg.innerHTML=r.svg;stats.innerHTML=r.stats;insight.textContent=r.message;insight.classList.toggle('warn',r.warn);el.querySelector('.legend').innerHTML=legend(r.labels);el.querySelector('.progress').value=this.progress*100;el.querySelector('.percent').textContent=Math.round(this.progress*100)+'%';for(const c of d.controls)if(!c.options)el.querySelector(`[data-output="${c.key}"]`).textContent=n(values[c.key],c.digits)+(c.unit?' '+c.unit:'');let note='改变参数，观察口径；播放只推进图形过程，不改变存档数据。';if(kind==='dualcap')note='池为线性近似（锚点 9.09 GiB @ util 0.8）；需求手算自冻结十二条请求。';if(kind==='timeline')note='四档并发逐条取自存档响应 JSON；r004/r003 之差直接来自 started/first_token 字段。';if(kind==='sweep')note='footprint 视图两根条独立标尺，只读数字；16/32/64 逐位相同是饱和证据。';if(kind==='chunked')note='负结果原样呈现；归因是开放问题，标待补。';if(kind==='p99stats')note='逐请求 TTFT 来自存档；n=12 的 P99≈最大值是口径事实，不是拟合结果。';el.querySelector('.data-note').textContent=note;}};
function stop(){i.playing=false;play.textContent='播放';}
play.addEventListener('click',()=>{if(i.playing){stop();return;}if(i.progress===1)i.progress=0;i.playing=true;play.textContent='暂停';start();});el.querySelector('.step').addEventListener('click',()=>{stop();i.progress=Math.min(1,i.progress+.125);i.draw();});el.querySelector('.progress').addEventListener('input',e=>{stop();i.progress=Number(e.target.value)/100;i.draw();});
el.querySelector('.reset').addEventListener('click',()=>{stop();i.progress=1;for(const c of d.controls){values[c.key]=c.value;const input=el.querySelector(`[data-key="${c.key}"]`);if(input)input.value=c.value;}i.draw();});
el.querySelectorAll('[data-key]').forEach(input=>input.addEventListener('input',()=>{const c=d.controls.find(c=>c.key===input.dataset.key);values[c.key]=c.options?input.value:Number(input.value);i.draw();}));
const expand=el.querySelector('.expand');expand.addEventListener('click',()=>{const open=el.classList.toggle('expanded');expand.textContent=open?'收起':'放大';expand.setAttribute('aria-expanded',String(open));});instances.push(i);i.draw();}
if(typeof IntersectionObserver!=='undefined'){const visibility=new IntersectionObserver(entries=>entries.forEach(e=>{if(!e.isIntersecting){const i=instances.find(i=>i.el===e.target);if(i){i.playing=false;i.play.textContent='播放';}}}));instances.forEach(i=>visibility.observe(i.el));}
document.addEventListener('visibilitychange',()=>{if(document.hidden)for(const i of instances){i.playing=false;i.play.textContent='播放';}});document.addEventListener('keydown',e=>{if(e.key==='Escape')document.querySelectorAll('.lab.expanded').forEach(el=>{el.classList.remove('expanded');el.querySelector('.expand').textContent='放大';el.querySelector('.expand').setAttribute('aria-expanded','false');});});
if(stand){let pending=false;const report=()=>{if(pending)return;pending=true;requestAnimationFrame(()=>{pending=false;parent.postMessage({type:'hello-mlsys:formula-height',scene:new URLSearchParams(location.search).get('scene')||'dualcap',height:Math.ceil(stand.getBoundingClientRect().height)+2},location.origin);});};if(typeof ResizeObserver!=='undefined')new ResizeObserver(report).observe(stand);window.addEventListener('load',report);}
})();