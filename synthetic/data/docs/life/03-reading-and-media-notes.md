# 读书笔记、摄影风格与影音清单

## 分布式系统与存储引擎笔记
- 精读《Designing Data-Intensive Applications》（DDIA）第三章与第九章：
  - `LSM-Tree` vs `B-Tree` tradeoff: append-only `MemTable` + `SSTable` compaction delivers high sequential write throughput at the cost of write amplification (`WA`) and background compaction tail latency, whereas `B-Tree` gives predictable in-place page reads.
  - 整理了 Raft 共识、向量时钟和 CRDT 的对比，直接启发了 `PocketLedger` 后续采用混合逻辑时钟（HLC）操作日志来做离线多端合并。

## 街头摄影与器材记录
- 主力机身是富士 X-S20 配 23mm f/2 定焦头，轻便不招摇，适合塞在双肩包侧袋里随时抓拍。
- 平时常在海湾市旧码头赶着日落逆光拍渔船和归港渔民，最爱富士胶片模拟里的经典克罗姆，讨厌拉过头的数码味浓艳滤镜。后期只微调阴影曲线和色温，保留暗部颗粒感。

## 科幻小说与电影
- 小说重读清单：《挽救计划》（Project Hail Mary）里用硬核实验法一步步验证外星物理规律的爽感极强；Greg Egan《置换城市》和姜峯楠《呼吸》则让我重新思考记忆载体、信息熵与长期个人知识归档的意义。
- 最爱的三部电影：《银翼杀手 2049》（Roger Deakins 的雾气橙蓝光影调度堪称教科书）、《降临》（语言结构重塑时间感知）、《爆裂鼓手》（关于极致执念与技艺代价的张力）。
