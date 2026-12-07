import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
await import('../docs/public/demos/chapter9-2/data.js');
await import('../docs/public/demos/chapter9-2/models.js');
const D=globalThis.Ch92Data,M=globalThis.Ch92Models;
const near=(a,b,t=1e-6)=>assert.ok(Math.abs(a-b)<t,`${a} != ${b}`);
// 分位数口径与 sweep 驱动一致（线性插值；n=12 时 P99≈max）
const v32=D.variants.find(v=>v.variant==='conc32');
near(M.percentile(v32.ttfts,0.99),v32.p99,1e-9);
near(v32.p99,709.7,0.1);near(v32.goodput,200.7,0.1);assert.equal(v32.maxId,'r009');
// 双上界：需求手算 26,432 token；池锚点 9.09 GiB；上界 ≈8.5 万
assert.equal(M.demandTokens(D.workload),26432);
near(M.poolGiB(0.8,D.device.weightsGib,D.device.runtimeGib),9.09,0.01);
const cap=M.capTokens(9.09,114688);
assert.ok(cap>80000&&cap<90000,`cap ${cap}`);
assert.ok(cap/M.demandTokens(D.workload)>3);
near(M.capTokens(9.09,M.kvBytes.FP8),cap*2,1);
near(D.peak.kvPeakTokens,25040,1);
// 时间线三段与正文读数
const t32=D.timelines.conc32;
const r3=t32.find(x=>x.id==='r003'),r4=t32.find(x=>x.id==='r004');
near(r4.started-r3.first,0,1e-3); // r004 准入时刻 = r003 首 token 时刻
const s4=M.segments(r4);
near(s4.wait,54.9,0.2);near(s4.ttft,67.6,0.2);
const t1=D.timelines.conc1;
const r12=t1.find(x=>x.id==='r012');
near(M.segments(r12).ttft,15038,2);
// 扫描与负结果存档
const v1=D.variants.find(v=>v.variant==='conc1'),v4=D.variants.find(v=>v.variant==='conc4');
near(v1.raw/v1.goodput,3.5,0.05);assert.equal(v1.elig,3);
near(v4.p99,3635.9,0.1);
near(D.chunked[0].goodput,200.7,0.1);
near(D.chunked[1].goodput,38.0,0.1);near(D.chunked[2].goodput,40.9,0.1);near(D.chunked[3].goodput,41.0,0.1);
assert.equal(D.chunked[1].elig,4);
// 结构：5 个场景在 md 与页面中各就各位，容器与数学已转换
const root=new URL('../',import.meta.url);
const source=readFileSync(new URL('docs/part2-ai-design/chapter9-2/index.md',root),'utf8');
const page=readFileSync(new URL('docs/public/demos/chapter9-2/index.html',root),'utf8');
const scenes=JSON.parse(readFileSync(new URL('docs/public/demos/chapter9-2/scenes.json',root),'utf8'));
assert.equal(scenes.length,5);
assert.equal((source.match(/<FormulaDemo chapter="9-2"/g)||[]).length,5);
assert.equal((page.match(/data-scene=/g)||[]).length,5);
assert.ok(!page.includes(':::')&&!page.includes('$$')&&!page.includes('\\times')&&!page.includes('127.0.0.1'));
for(const s of scenes)assert.ok(existsSync(new URL(`docs/public/demos/chapter9-2/covers/${s.id}.svg`,root)),s.id);
console.log('Chapter 9.2 dual-cap, timeline, sweep, chunked and p99 anchors passed.');
// 边界：util / KV 精度 / 视图组合全部有限
for(const util of [0.5,0.8,0.95])for(const kv of ['BF16','FP8','INT8']){
 const cap2=M.capTokens(M.poolGiB(util,D.device.weightsGib,D.device.runtimeGib),M.kvBytes[kv]);
 assert.ok(Number.isFinite(cap2)&&cap2>0);
}
for(const v of D.variants)for(const x of [v.p50,v.p99,v.goodput,v.raw,v.window,v.kv])assert.ok(Number.isFinite(x));
for(const t of Object.values(D.timelines))for(const r of t){const s=M.segments(r);assert.ok(Number.isFinite(s.wait)&&s.wait>=-1e-9&&Number.isFinite(s.ttft));}
console.log('Boundary checks passed.');