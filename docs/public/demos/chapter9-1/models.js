(function(root){
const GIB=2**30,GB=1e9;
// 设备速率约定：dev.tflopsF 为稠密 BF16 FLOP/s（195e12），dev.bwGBs 为显存带宽 GB/s（640，十进制）。
// 静态显存账本：权重按声明的有效字节宽度（含分组量化元数据），KV 按 GQA 公式逐 token 累积。
function kvBytesPerToken(m,kvBytes){return 2*m.layers*m.kvHeads*m.headDim*kvBytes;}
function weightBytes(m,width){return Math.ceil(m.params*width);}
function ledger(m,wKey,kvKey,ctx,util,dev){const wb=weightBytes(m,dev.widths[wKey]),kvTok=kvBytesPerToken(m,dev.widths[kvKey]),kv=kvTok*ctx;const staticGib=(wb+kv)/GIB;return{weightGib:wb/GIB,kvPerTokKiB:kvTok/1024,kvGib:kv/GIB,staticGib,budgetGib:util*dev.vramGib,headroomGib:dev.redlineGib-staticGib,over:staticGib>dev.redlineGib,kvShare:kv/(wb+kv)};}
// 两段式：预填充计算受限（FLOPs=2×参数量×token），解码访存受限（每步扫权重+已积累 KV）。
function flops(m,tokens){return 2*m.params*tokens;}
function prefillMs(m,tokens,dev,eta){return flops(m,tokens)/(dev.tflopsF*eta)*1000;}
function decodeMsPerTok(wBytes,kvBytes,dev,beta){return (wBytes+kvBytes)/(dev.bwGBs*GB*beta)*1000;}
// 能耗费率：净功率（板功耗−空闲）按绑定资源摊到字节与 FLOPs；空闲时间是独立的地板项。
function energyRates(dev){const net=dev.pBoard-dev.pIdle;return{eByteJ:net/(dev.bwGBs*GB),eFlopJ:net/dev.tflopsF};}
function requestEnergy(m,wKey,kvKey,inTok,outTok,dev,stepMs){const r=energyRates(dev),wb=weightBytes(m,dev.widths[wKey]);const prefillJ=flops(m,inTok)*r.eFlopJ,decodeJ=outTok*wb*r.eByteJ,idleJ=outTok*stepMs/1000*dev.pIdle;const totalJ=prefillJ+decodeJ+idleJ;return{prefillJ,decodeJ,idleJ,totalJ,wh:totalJ/3600,decodeShare:decodeJ/totalJ,eByteJ:r.eByteJ,eFlopJ:r.eFlopJ};}
const relRatio=(a,b)=>b/a;
const api={GIB,GB,kvBytesPerToken,weightBytes,ledger,flops,prefillMs,decodeMsPerTok,energyRates,requestEnergy,relRatio};
root.Ch91Models=api;if(typeof module!=='undefined')module.exports=api;
})(typeof globalThis!=='undefined'?globalThis:this);