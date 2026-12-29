from pathlib import Path
import json,re,html
import markdown
ROOT=Path(__file__).resolve().parent.parent
PUBLIC=ROOT/'docs/public/demos/chapter9-1'
SOURCE=ROOT/'docs/part2-ai-design/chapter9-1/index.md'
RUNS=ROOT/'runs/course-all-20261120'
# 几何/宽度/设备常量为目录声明值（来源注释见 data.js 与页面 source 字段）；
# 观测数据一律从存档 JSON 快照，不手抄。
def snapshot():
 sim=json.loads((RUNS/'ch9-agent/task-9.1.response.json').read_text(encoding='utf-8'))
 hw=json.loads((RUNS/'hw-ch9-1-qwen1.7b/result.json').read_text(encoding='utf-8'))
 req=json.loads((RUNS/'inputs/agent/task-9.1.protocol.request.json').read_text(encoding='utf-8'))
 CAT={'chat':'闲聊','summarize':'摘要','qa_with_context':'带上下文问答'}
 workload=[{'id':r['request_id'],'input':r['input_tokens'],'output':r['output_tokens_target'],'category':CAT[r['category']]} for r in req['workload']['requests']]
 simreqs=[]
 for r in sim['requests']:
  w=next(x for x in workload if x['id']==r['request_id'])
  ttft=r['first_token_ms']-r['ready_ms']
  dec=(r['finished_ms']-r['first_token_ms'])/(r['output_tokens']-1)
  simreqs.append({'id':r['request_id'],'inTok':w['input'],'outTok':r['output_tokens'],'ttftMs':round(ttft,2),'decMsPerTok':round(dec,3),'decTokS':round(1000/dec,1)})
 dev=sim['per_device'][0]
 data={'models':{'1.7b':{'name':'Qwen3-1.7B','layers':28,'hidden':2048,'qHeads':16,'kvHeads':8,'headDim':128,'params':1.7e9},'4b':{'name':'Qwen3-4B','layers':36,'hidden':2560,'qHeads':32,'kvHeads':8,'headDim':128,'params':4.02e9}},
  'device':{'name':'RX 9070 XT（课程名义档）','vramGib':16,'bwGBs':640,'tflopsF':195e12,'pBoard':304,'pIdle':15,'redlineGib':14,'widths':{'BF16':2.0,'FP8':1.0,'INT8':1.0,'INT4':0.515625}},
  'hwDevice':{'name':'RX 7900 XTX','bwNominalGBs':960},
  'workload':workload,
  'sim':{'meta':{'evidence':sim['evidence_level'],'calibration':sim['calibration']['kind'],'backend':sim['backend']['name']+' '+sim['backend']['version'],'catalog':sim['catalog_version'],'modelRevision':sim['model_revisions']['qwen3-1.7b'],'inputSha256':sim['input_sha256']},'perDevice':{'physicalPeakGiB':round(dev['physical_peak_bytes']/2**30,2),'kvPeakGiB':round(dev['kv_peak_bytes']/2**30,2),'kvPoolReservedGiB':round(dev['kv_pool_reserved_bytes']/2**30,2)},'requests':simreqs},
  'hw':{'meta':{'model':hw['model'],'device':hw['device'],'loadS':round(hw['load_s'],2),'hardwareValidated':hw.get('hardware_validated')},'vram':{'loadDeltaGB':round(hw['load_delta_bytes']['0']/1e9,2),'peakAllocGiB':round(hw['peak_allocated_gib'],2),'peakResGiB':round(hw['peak_reserved_gib'],2)},'requests':[{'id':r['request_id'],'ttftMs':round(r['ttft_ms'],2),'tpotMs':round(r['tpot_ms'],2),'decTokS':round(r['decode_tok_s'],1),'e2eMs':round(r['e2e_ms'],1)} for r in hw['requests']]},
  'sources':['runs/course-all-20261120/ch9-agent/task-9.1.response.json','runs/course-all-20261120/hw-ch9-1-qwen1.7b/result.json','runs/course-all-20261120/inputs/agent/task-9.1.protocol.request.json']}
 (PUBLIC/'data.js').write_text('globalThis.Ch91Data = '+json.dumps(data,ensure_ascii=False,separators=(',',':'))+';\n',encoding='utf-8')
 return data
def tex2html(s):
 # 离线演示页不加载 KaTeX：把本章用到的少量 LaTeX 宏转成 Unicode/HTML 标签。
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
 source=re.sub(r'<!-- ch91-intro:start -->.*?<!-- ch91-intro:end -->','',source,flags=re.S)
 def scene(m):
  key=m[1]
  assert key in {e['id'] for e in scenes},key
  return f'\n<section class="lab" id="scene-{key}" data-scene="{key}"></section>\n'
 source=re.sub(r'<!-- ch91-demo:start:([\w-]+) -->.*?<!-- ch91-demo:end:\1 -->',scene,source,flags=re.S)
 def disp(m):return '\n\n<pre class="math">'+tex2html(m.group(1))+'\n</pre>\n\n'
 source=re.sub(r'\$\$(.+?)\$\$',disp,source,flags=re.S)
 source=re.sub(r'\$(?!\$)([^$\n]+?)\$',lambda m:'<code>'+tex2html(m.group(1))+'</code>',source)
 source=re.sub(r'::: warning (.*?)\n(.*?)\n:::',lambda m:'<div class="notice warn"><b>'+m[1]+'</b> '+m[2].replace('\n','<br>')+'</div>',source,flags=re.S)
 source=re.sub(r'::: info (.*?)\n(.*?)\n:::',lambda m:'<div class="notice"><b>'+m[1]+'</b> '+m[2]+'</div>',source,flags=re.S)
 source=re.sub(r'::: tip (.*?)\n(.*?)\n:::',lambda m:'<div class="notice"><b>'+m[1]+'</b> '+m[2].replace('\n','<br>')+'</div>',source,flags=re.S)
 source=re.sub(r'::: details (.*?)\n(.*?)\n:::',lambda m:'<details><summary>'+m[1]+'</summary>\n\n'+renderer.convert(m[2])+'\n</details>',source,flags=re.S)
 content=renderer.convert(source)
 content=re.sub(r'href="/(?!/)([^"]*)"',lambda m:'href="https://datawhalechina.github.io/hello-mlsys/'+m[1]+'"',content)
 nav='<h3>CHAPTER 09.1 / 阅读导航</h3>'+''.join('<a href="#'+i+'">'+html.unescape(re.sub('<[^>]+>','',t))+'</a>' for i,t in re.findall(r'<h2 id="([^"]+)">(.*?)</h2>',content))
 nav+='<h3>INTERACTIVE / 交互实验</h3>'+''.join(f'<a href="#scene-{s["id"]}">{s["title"]}</a>' for s in scenes)
 banner='<div class="chapter-intro"><small>EDGE DEPLOYMENT LAB / CHAPTER 09.1</small><b>把账本算清楚，再把证据带回来。</b><p>四组交互覆盖显存账本、两段式成本、能耗账本与模拟对实测核对。解析计算与存档实测分别标注；不自动播放，不需要 GPU。</p></div>'
 head='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>第 9.1 章 · 端侧部署账本实验室 | Hello MLSys</title><link rel="stylesheet" href="style.css"><script src="data.js" defer></script><script src="models.js" defer></script><script src="app.js" defer></script></head><body id="top"><header><a href="#top">HELLO MLSYS / 端侧部署实验室</a><small>CHAPTER 09.1 · 4 组交互 · 离线可用</small><a href="../chapter2/index.html">第 2 章演示 ↗</a></header><div class="layout"><aside>'
 foot='<footer>交互设计参考：<a href="https://datawhalechina.github.io/hello-gpu/atlas/amd/">GPU Atlas</a> · <a href="https://datawhalechina.github.io/dive-into-embodied-ai/cs123/pd-playground">PD Playground</a> · <a href="https://datawhalechina.github.io/hello-rocm/zh/">hello-rocm</a>。图形和代码为本课件独立实现。</footer></article></div><a href="#top" class="backtop">回到顶部 ↑</a></body></html>'
 page=head+nav+'</aside><article>'+banner+content+foot
 (PUBLIC/'index.html').write_text(page,encoding='utf-8')
 print('Generated Chapter 9.1 reader and data snapshot:',len(scenes),'scenes;',len(data['sim']['requests']),'sim +',len(data['hw']['requests']),'hw requests.')
if __name__=='__main__':build()