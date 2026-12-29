import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
await import('../docs/public/demos/chapter6-1/data.js');
await import('../docs/public/demos/chapter6-1/models.js');
const D=globalThis.Ch61Data,M=globalThis.Ch61Models;
const near=(a,b,t=1e-6)=>assert.ok(Math.abs(a-b)<t,`${a} != ${b}`);
const dev=D.device,m17=D.models['1.7b'],m4=D.models['4b'];
// KV 公式锚点（6.1.2 节 / 第 6 章 6.2 节同一笔账）
assert.equal(M.kvBytesPerToken(m17,2),114688);
assert.equal(M.kvBytesPerToken(m4,2),147456);
assert.equal(M.kvBytesPerToken(m4,1),73728);
// 有效宽度与元数据税
assert.equal(dev.widths.INT4,0.515625);
near(M.weightBytes(m17,dev.widths.BF16)/2**30,3.17,0.01);
// 6.1.2 候选表逐行核对
const led=M.ledger(m17,'BF16','BF16',8192,0.8,dev);
near(led.staticGib,4.04,0.02);near(led.budgetGib,12.8,1e-9);assert.ok(!led.over);
const crit=M.ledger(m4,'BF16','BF16',32768,0.8,dev);
near(crit.staticGib,11.99,0.02);assert.ok(crit.headroomGib>1.9&&crit.headroomGib<2.1);
const fp8=M.ledger(m4,'BF16','FP8',32768,0.8,dev);
near(fp8.staticGib,9.74,0.02);assert.ok(!fp8.over);
near(M.ledger(m17,'INT4','BF16',8192,0.8,dev).weightGib,0.82,0.01);
// 两段式下界与隐含效率
near(M.prefillMs(m17,4096,dev,1),71.4,0.5);
near(M.decodeMsPerTok(M.weightBytes(m17,2),0,dev,1),5.31,0.02);
const p01=D.sim.requests.find(r=>r.id==='p01'),p03=D.sim.requests.find(r=>r.id==='p03'),p06=D.sim.requests.find(r=>r.id==='p06');
near(p01.ttftMs,11.4,0.1);near(p06.ttftMs,156.7,0.1);near(p06.decTokS,79.7,0.2);
near(M.prefillMs(m17,4096,dev,1)/p06.ttftMs,0.456,0.01);
// 能耗费率与 6.1.5 节手算例（p03 ≈ 440 J，解码主导）
const r=M.energyRates(dev);
near(r.eByteJ*1e9,0.4516,0.001);near(r.eFlopJ*1e12,1.482,0.01);
const e=M.requestEnergy(m17,'BF16','BF16',512,256,dev,p03.decMsPerTok);
assert.ok(e.totalJ>430&&e.totalJ<450,`p03 total ${e.totalJ}`);
assert.ok(e.decodeShare>0.85);
// 真机存档与模拟显存口径
const h1=D.hw.requests.find(x=>x.id==='p01');
near(h1.ttftMs,28.4,0.1);near(h1.decTokS,42.1,0.1);
near(D.sim.perDevice.physicalPeakGiB,12.49,0.01);
near(D.sim.perDevice.kvPoolReservedGiB,9.09,0.01);
// 结构：4 个场景在 md 与页面中各就各位，容器与数学已转换
const root=new URL('../',import.meta.url);
const source=readFileSync(new URL('docs/part2-serving/chapter6-1/index.md',root),'utf8');
const page=readFileSync(new URL('docs/public/demos/chapter6-1/index.html',root),'utf8');
const scenes=JSON.parse(readFileSync(new URL('docs/public/demos/chapter6-1/scenes.json',root),'utf8'));
assert.equal(scenes.length,4);
assert.equal((source.match(/<FormulaDemo chapter="6-1"/g)||[]).length,4);
assert.equal((page.match(/data-scene=/g)||[]).length,4);
assert.ok(!page.includes(':::')&&!page.includes('$$')&&!page.includes('\\times')&&!page.includes('127.0.0.1'));
for(const s of scenes)assert.ok(existsSync(new URL(`docs/public/demos/chapter6-1/covers/${s.id}.svg`,root)),s.id);
console.log('Chapter 6.1 ledger, two-phase, energy and evidence anchors passed.');
// 边界：全部控件组合与滑块端点有限且为正
for(const mk of ['1.7b','4b'])for(const w of ['BF16','FP8','INT8','INT4'])for(const kv of ['BF16','FP8','INT8'])for(const ctx of [512,8192,32768])for(const util of [0.5,0.8,0.95]){
 const l=M.ledger(D.models[mk],w,kv,ctx,util,dev);
 for(const v of [l.weightGib,l.kvGib,l.staticGib,l.budgetGib,l.headroomGib])assert.ok(Number.isFinite(v));
}
for(const r of D.sim.requests)for(const v of [r.ttftMs,r.decMsPerTok,r.decTokS])assert.ok(Number.isFinite(v)&&v>0);
for(const x of [M.requestEnergy(m17,'INT4','BF16',48,64,dev,5),M.requestEnergy(m4,'BF16','BF16',4096,1024,dev,20)]){
 assert.ok(Number.isFinite(x.totalJ)&&x.totalJ>0);assert.ok(x.wh>0&&x.wh<5);
}
console.log('Boundary checks passed.');