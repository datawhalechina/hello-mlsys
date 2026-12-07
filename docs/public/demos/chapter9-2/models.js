(function(root){
const GIB=2**30;
// 分位数口径与 sweep_ch92.py 的 percentile() 一致：线性插值，n=12 时 P99≈最大值。
function percentile(sorted,q){if(!sorted.length)return null;const i=q*(sorted.length-1),lo=Math.floor(i),hi=Math.min(lo+1,sorted.length-1),f=i-lo;return sorted[lo]*(1-f)+sorted[hi]*f;}
// 显存上界的线性近似：池 = util×16 GiB − 权重 − 运行时预留；锚点 util 0.8 → 9.09 GiB（存档预留值）。
function poolGiB(util,weightsGib,runtimeGib){return util*16-weightsGib-runtimeGib;}
function capTokens(poolGib,kvBytes){return poolGib*GIB/kvBytes;}
function demandTokens(workload){return workload.reduce((s,w)=>s+w.in+w.out,0);}
// 时间线三段：准入等待 / 预填充 / 解码；TTFT = 首 token − 到达。
function segments(t){return{wait:t.started-t.arrival,prefill:t.first-t.started,decode:t.finished-t.first,ttft:t.first-t.arrival};}
const kvBytes={BF16:114688,FP8:57344,INT8:57344};
const api={GIB,percentile,poolGiB,capTokens,demandTokens,segments,kvBytes};
root.Ch92Models=api;if(typeof module!=='undefined')module.exports=api;
})(typeof globalThis!=='undefined'?globalThis:this);