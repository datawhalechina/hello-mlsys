from pathlib import Path
import json,re,html
import markdown
ROOT=Path(__file__).resolve().parent.parent
PUBLIC=ROOT/'docs/public/demos/chapter9-2'
SOURCE=ROOT/'docs/part2-ai-design/chapter9-2/index.md'
SWEEP=ROOT/'runs/ch92-sweep-20261207'
# 冻结负载的权威来源是 protocol-v1.20 基请求（hello-mlsys-agent 仓库）；
# 观测数字一律从 runs/ch92-sweep-20261207 存档快照，不手抄。
BASE_REQ=ROOT.parent/'hello-mlsys-agent/packages/lab/integrations/mlsys-simulator/examples/protocol-v1.20/task-9.2.protocol.request.json'
CONCS=['conc1','conc4','conc8','conc16','conc32','conc64']
TIMELINE_CONCS=['conc32','conc8','conc4','conc1']
def snapshot():
 assert BASE_REQ.exists(),f'missing base request: {BASE_REQ}'
 req=json.loads(BASE_REQ.read_text(encoding='utf-8'))
 summ=json.loads((SWEEP/'summary.json').read_text(encoding='utf-8'))
 rows={r['variant']:r for r in summ['rows']}
 CAT={'short':'短','mid':'中','long':'长'}
 workload=[{'id':r['request_id'],'arrival':r['arrival_ms'],'in':r['input_tokens'],'out':r['output_tokens_target'],'cat':CAT.get(r['category'],r['category']),'prefix':r['prefix_group']} for r in req['workload']['requests']]
 def slim(v):
  r=rows[v]
  per=r['per_request']
  tt=sorted(x['ttft_ms'] for x in per if x['ttft_ms'] is not None)
  maxid=max((x for x in per if x['ttft_ms'] is not None),key=lambda x:x['ttft_ms'])['request_id']
  return{'variant':v,'conc':int(v.replace('conc','').split('_')[0]),'p50':r['ttft_ms']['p50'],'p99':r['ttft_ms']['p99'],'max':r['ttft_ms']['max'],'goodput':r['goodput_tok_s'],'raw':r['raw_tok_s'],'window':r['window_s'],'kv':r['kv_peak_gib'],'elig':r['eligible_requests'],'completion':r['completion_rate'],'ttfts':tt,'maxId':maxid}
 variants=[slim(v) for v in CONCS]
 chunked=[{'name':'基准（不分块）','p50':rows['conc32']['ttft_ms']['p50'],'p99':rows['conc32']['ttft_ms']['p99'],'goodput':rows['conc32']['goodput_tok_s'],'window':rows['conc32']['window_s'],'kv':rows['conc32']['kv_peak_gib'],'elig':rows['conc32']['eligible_requests']}]
 for v,name in [('conc32_chunked256','分块 256'),('conc32_chunked1024','分块 1024'),('conc32_chunked4096','分块 4096')]:
  r=rows[v]
  chunked.append({'name':name,'p50':r['ttft_ms']['p50'],'p99':r['ttft_ms']['p99'],'goodput':r['goodput_tok_s'],'window':r['window_s'],'kv':r['kv_peak_gib'],'elig':r['eligible_requests']})
 timelines={}
 for v in TIMELINE_CONCS:
  resp=json.loads((SWEEP/f'response-{v}.json').read_text(encoding='utf-8'))
  timelines[v]=[{'id':x['request_id'],'arrival':x['arrival_ms'] if 'arrival_ms' in x else next(w['arrival'] for w in workload if w['id']==x['request_id']),'started':x['started_ms'],'first':x['first_token_ms'],'finished':x['finished_ms'],'out':x['output_tokens']} for x in resp['requests']]
 dev=rows['conc32']
 resp32=json.loads((SWEEP/'response-conc32.json').read_text(encoding='utf-8'))
 pd=resp32['per_device'][0]
 weightsGib=round(1.7e9*2/2**30,2)
 poolAnchor=round(pd['kv_pool_reserved_bytes']/2**30,2)
 data={'workload':workload,'variants':variants,'chunked':chunked,'timelines':timelines,
  'device':{'weightsGib':weightsGib,'runtimeGib':round(0.8*16-weightsGib-poolAnchor,2),'poolAnchorGiB':poolAnchor},
  'peak':{'kvPeakGiB':round(pd['kv_peak_bytes']/2**30,2),'kvPeakTokens':round(pd['kv_peak_bytes']/114688)},
  'meta':{'simulator':summ['simulator_version'],'seed':summ['seed'],'baseRequestSha256':summ['base_request_sha256'],'evidence':'simulated (uncalibrated)','conventions':summ['metric_conventions'],'sources':['runs/ch92-sweep-20261207/summary.json','runs/ch92-sweep-20261207/response-*.json','protocol-v1.20/task-9.2.protocol.request.json']}}
 (PUBLIC/'data.js').write_text('globalThis.Ch92Data = '+json.dumps(data,ensure_ascii=False,separators=(',',':'))+';\n',encoding='utf-8')
 return data
def tex2html(s):
 for a,b in [(r'\times','×'),(r'\approx','≈'),(r'\to','→'),(r'\eta','η'),(r'\beta','β'),('{,}',',')]:s=s.replace(a,b)
 s=re.sub(r'\\(?:mathrm|text)\{([^{}]*)\}',r'\1',s)
 s=re.sub(r'\^\{([^{}]*)\}',r'<sup>\1</sup>',s)
 s=re.sub(r'_\{([^{}]*)\}',r'<sub>\1</sub>',s)
 s=re.sub(r'\^(\w)',r'<sup>\1</sup>',s)
 return s.strip()
def build():
 data=snapshot()
 scenes=json.loads((PUBLIC/'scenes.json').read_text(encoding='utf-8'))
 renderer=markdown.Markdown(extensions=['tables','fenced_code','toc','sane_lists'])
 source=SOURCE.read_text(encoding='utf-8')
 source=re.sub(r'\A---\n.*?\n---\n','',source,flags=re.S)
 source=re.sub(r'<!-- ch92-intro:start -->.*?<!-- ch92-intro:end -->','',source,flags=re.S)
 def scene(m):
  key=m[1]
  assert key in {e['id'] for e in scenes},key
  return f'\n<section class="lab" id="scene-{key}" data-scene="{key}"></section>\n'
 source=re.sub(r'<!-- ch92-demo:start:([\w-]+) -->.*?<!-- ch92-demo:end:\1 -->',scene,source,flags=re.S)
 def disp(m):return '\n\n<pre class="math">'+tex2html(m.group(1))+'\n</pre>\n\n'
 source=re.sub(r'\$\$(.+?)\$\$',disp,source,flags=re.S)
 source=re.sub(r'\$(?!\$)([^$\n]+?)\$',lambda m:'<code>'+tex2html(m.group(1))+'</code>',source)
 source=re.sub(r'::: warning (.*?)\n(.*?)\n:::',lambda m:'<div class="notice warn"><b>'+m[1]+'</b> '+m[2].replace('\n','<br>')+'</div>',source,flags=re.S)
 source=re.sub(r'::: info (.*?)\n(.*?)\n:::',lambda m:'<div class="notice"><b>'+m[1]+'</b> '+m[2]+'</div>',source,flags=re.S)
 source=re.sub(r'::: tip (.*?)\n(.*?)\n:::',lambda m:'<div class="notice"><b>'+m[1]+'</b> '+m[2].replace('\n','<br>')+'</div>',source,flags=re.S)
 source=re.sub(r'::: details (.*?)\n(.*?)\n:::',lambda m:'<details><summary>'+m[1]+'</summary>\n\n'+renderer.convert(m[2])+'\n</details>',source,flags=re.S)
 content=renderer.convert(source)
 content=re.sub(r'href="/(?!/)([^"]*)"',lambda m:'href="https://datawhalechina.github.io/hello-mlsys/'+m[1]+'"',content)
 nav='<h3>CHAPTER 09.2 / 阅读导航</h3>'+''.join('<a href="#'+i+'">'+html.unescape(re.sub('<[^>]+>','',t))+'</a>' for i,t in re.findall(r'<h2 id="([^"]+)">(.*?)</h2>',content))
 nav+='<h3>INTERACTIVE / 交互实验</h3>'+''.join(f'<a href="#scene-{s["id"]}">{s["title"]}</a>' for s in scenes)
 banner='<div class="chapter-intro"><small>SINGLE-NODE CAPACITY LAB / CHAPTER 09.2</small><b>门开多宽，承诺才不破。</b><p>五组交互覆盖双上界取小、请求时间线、并发扫描、分块预填充负结果与小样本统计边界。存档重放数据逐条标注；不自动播放，不需要 GPU。</p></div>'
 head='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>第 9.2 章 · 单机容量实验室 | Hello MLSys</title><link rel="stylesheet" href="style.css"><script src="data.js" defer></script><script src="models.js" defer></script><script src="app.js" defer></script></head><body id="top"><header><a href="#top">HELLO MLSYS / 单机容量实验室</a><small>CHAPTER 09.2 · 5 组交互 · 离线可用</small><a href="../chapter9-1/index.html">第 9.1 章演示 ↗</a></header><div class="layout"><aside>'
 foot='<footer>交互设计参考：<a href="https://datawhalechina.github.io/hello-gpu/atlas/amd/">GPU Atlas</a> · <a href="https://datawhalechina.github.io/dive-into-embodied-ai/cs123/pd-playground">PD Playground</a> · <a href="https://datawhalechina.github.io/hello-rocm/zh/">hello-rocm</a>。图形和代码为本课件独立实现。</footer></article></div><a href="#top" class="backtop">回到顶部 ↑</a></body></html>'
 page=head+nav+'</aside><article>'+banner+content+foot
 (PUBLIC/'index.html').write_text(page,encoding='utf-8')
 print('Generated Chapter 9.2 reader and data snapshot:',len(scenes),'scenes;',len(data['variants']),'concurrency variants +',len(data['chunked']),'chunked configs.')
if __name__=='__main__':build()