---
title: 全书目录
description: Hello MLSys 的学习路线、全部章节与附录。
outline: [2, 2]
editLink: false
prev: false
next: false
---

<!-- 此页由 docs/.vitepress/sync-outline.mjs 生成，请在 outline.mjs 中维护章节。 -->

# 全书目录

章节顺序就是推荐的学习顺序。全书内容覆盖「单机部署、服务评测、单机优化、多机服务、进阶协同」五个模块，每章后标注了所属模块；「单机部署」与「多机服务」正在编写，完成后插入相应位置。选修案例和附录可按需查阅。

::: info 阅读说明
教程处于 Alpha 阶段，部分章节仍为大纲或待补充内容，请以各章现有正文与验证记录为准。
:::

## 第 0 篇：入门

先约定怎么估算、怎么测量，再用纸笔算一遍。

- [第 0 章 协议与纸面演练](/part0-intro/chapter0/) — 教程定位、硬件图谱、统一测量协议、模拟器工具链与能力边界（性能分析基础）

## 第 1 篇：建模与校准

一个模型在一张卡上能跑多快、占多少显存？先估算，再用真机校准。

- [第 1 章 模拟器估算、Roofline 与瓶颈](/part1-modeling/chapter1/) — Roofline、算术强度、Compute-bound / Memory-bound 判定、计算时间量级估算（性能分析基础）
- [第 2 章 第一次真机 Profile 与性能校准](/part1-modeling/chapter2/) — 真机准入检查、最小 Profile 跑通、误差归因、校准集与留出验证（性能分析基础）
- [第 3 章 显存占用估算：模型权重与 KV Cache](/part1-modeling/chapter3/) — 权重显存、KV Cache、激活与碎片开销、最大可服务上下文与并发（单机优化）
- [第 4 章 精度、量化方法与误差预算](/part1-modeling/chapter4/) — 数值格式、精度 / 延迟 / 显存三维权衡、误差预算分配（单机优化）

## 第 2 篇：单机服务

从跑通模型到服务用户：请求多了会怎样，框架怎么选？最后做两个单机实战。

- [第 5 章 服务性能与服务质量](/part2-serving/chapter5/) — 衡量推理服务的延迟与有效吞吐，按 SLO 判断达标容量和服务余量。比较开环与闭环压测，用排队论分析等待，讲解连续批处理中的请求调度与缓存约束，并通过离散事件模拟预测服务表现。（服务评测）
- [第 6 章 推理框架的系统取舍、Profile 与性能分析](/part2-serving/chapter6/) — 推理框架四条取舍轴、显存先行预筛、并发容量与粗筛外推、框架级 Profile 归因与按约束选型（单机优化）
- [第 6.1 章 实战：端侧部署助手](/part2-serving/chapter6-1/) — 资源受限场景下的模型、精度、上下文与 KV 配置选型（单机优化）
- [第 6.2 章 实战：单机服务满足 SLO](/part2-serving/chapter6-2/) — 单卡容量规划：显存上界与排队上界、实测拐点与留出验证（单机优化）

## 第 3 篇：多卡协同

一张卡不够用时，怎么拆模型，通信要付出多少代价？最后设计一个推理集群。

- [第 7 章 通信代价模型与 Scale-up / Scale-out](/part3-multi-gpu/chapter7/) — 节点内与节点间互联、集合通信原语、Ring-AllReduce、α–β 代价模型、张量并行通信占比与真机校准（进阶协同）
- [第 8 章 模型并行策略与显存 / 算力拆解](/part3-multi-gpu/chapter8/) — DP / TP / PP 切分维度、推理显存红线、TP 通信预算与规模外推、PP 气泡与微批门槛、训练态 FSDP 与综合决策（进阶协同）
- [第 8.1 章 实战：负载启发的推理集群设计](/part3-multi-gpu/chapter8-1/) — 冻结的 deep-research 轨迹上以总墙钟最短为目标：32B/7B 两档模型协作与多种并行策略，先模拟筛选配置，并在 8×W7900D 上用替代模型做全量轨迹真机重放（进阶协同）

## 第 4 篇：选修与案例库

按兴趣选读，不影响主线。

- [选修与案例库](/part4-electives/) — 优先选修实验与扩展案例卡（选修）

## 附录

- [附录 A 硬件参数](/appendix/appendix-a-hardware/) — 待补充
- [附录 B 模型卡](/appendix/appendix-b-model-cards/) — 待补充
- [附录 C 术语表](/appendix/appendix-c-glossary/) — 待补充
- [附录 D 参考资源](/appendix/appendix-d-references/) — 待补充
- [附录 E 社区共建](/appendix/appendix-e-community/) — 待补充
- [附录 F 常见失败模式与排查清单](/appendix/appendix-f-troubleshooting/) — 含 rocprofv3 PMC 修复记录
