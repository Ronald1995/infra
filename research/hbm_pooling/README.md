# HBM 池化（Peer-L1）完整系统设计与实机验证总览

> **目标**：在 NPU 超节点（32 卡 → 64 卡 → 1024 卡）PD 分离推理架构下，打通 **Router 路由感知层 → vLLM V1 引擎内核层 → Peer-L1 跨节点 HBM/DRAM 池化层 → Mooncake L2 三层水位协同层**，在**削减 50%+ Mooncake CPU 内存**的同时，实现更高的多轮缓存命中率、更低的首 Token 延迟（TTFT）与零劣化 Decode ITL。

![HBM 池化全栈三仓架构动效图](assets/00_overall_architecture.svg)

> **动态交互体验**：本目录每篇设计文档同时提供两套可视化：
> 1. **GitHub 原生纯 CSS 动效 SVG**（`assets/*.svg`）：直接在 GitHub 页面中呈现数据流与状态切换动画，自适应明暗主题；
> 2. **零依赖离线交互式 HTML 原理图**（[`interactive/index.html`](interactive/index.html)）：支持滑块调控、场景切换、冷扫描注入与故障混沌仿真。克隆仓库后用浏览器直接打开，或在仓库 **Settings → Pages** 开启 GitHub Pages 即可在线交互浏览（访问 `<pages-url>/research/hbm_pooling/interactive/`）。

---

## 一、背景与核心问题

在大规模 PD 分离推理与长上下文 Agentic 多轮负载下，传统“单机 HBM APC + 统一落盘 Mooncake CPU DRAM L2”存在 4 个结构性瓶颈：

1. **HBM 与 CPU 内存双倍冗余写放大**：每次 Prefill 计算完都会同步/异步写入 Mooncake，导致热前缀在多个 Prefill HBM 与 Mooncake CPU DRAM 之间重复存储；高并发下 Mooncake 快速触顶触发 LRU 盲目淘汰（`evictions > 0`），反过来拉高重算延迟。
2. **Router 盲路由与控制面广播风暴**：传统 `cache_aware` 依赖调用引擎 `/render` 接口，在高压或未开启 `--enable-scale-out` 时会大量退化为 `missing_tokens`；即使卸载到空闲节点，目标 Prefill 也不知道哪个 Peer 持有热块，只能全集群广播 `probe`，在 1024 卡（128 个 Peer）下不可扩展。
3. **突发冷扫描冲刷多轮 Agent 缓存 & Decode 输出丢失**：纯 LRU 遇到一次性长冷请求会瞬间洗掉活跃多轮 Agent 上下文；同时 Decode 生成的回复 KV 停留在 Decode 侧，传统方案若开启 `save_decode_cache=True` 会把大量 `pd_import` Prompt 块与单轮冷块全量写入 Mooncake，写放大极高且拉垮 Decode ITL。
4. **与本地 DRAM Tiering（HiSparse / 本地大页 DRAM 分层）割裂**：64 卡大规模部署中 Decode 节点每卡持有 135–160 GiB 本地 Host DRAM（THP），若不能在解耦前提下安全纳入 L1 共享视图，就会白白浪费海量零 NPU 干扰的只读缓存池。

---

## 二、子特性文档与交互图谱索引

本设计文档按子特性拆分为 **7 篇独立深度文章**，覆盖我们在三个仓库落地的全部特性：

| 序号 | 子特性模块 | 设计文档 | GitHub 动效图 | 离线交互原理图 | 核心解决的问题 |
|---|---|---|---|---|---|
| 01 | **Router 前缀归位、Soft Cell 与 Hint 单播** | [01_router_prefix_home_and_peer_l1_hint.md](01_router_prefix_home_and_peer_l1_hint.md) | [SVG](assets/01_router_hint_flow.svg) | [交互仿真](interactive/01_router_hint.html) | 消除 `missing_tokens`、冷前缀汇聚、拥塞卸载单播探测与 1024 卡软分域溢出 |
| 02 | **Exclusive HBM-L2 池化与三层水位去重** | [02_exclusive_hbm_l2_and_three_tier_gc.md](02_exclusive_hbm_l2_and_three_tier_gc.md) | [SVG](assets/02_exclusive_three_tier_gc.svg) | [交互仿真](interactive/02_exclusive_gc.html) | 原生三段式 `BlockPool`、Lazy Last-Copy 懒写与 `0.78/0.65 → 0.84 → 0.88` 三层水位 GC |
| 03 | **会话感知 KV 驻留（Session Retention）** | [03_session_aware_kv_retention.md](03_session_aware_kv_retention.md) | [SVG](assets/03_session_retention_tiers.svg) | [交互仿真](interactive/03_session_retention.html) | 6 级热度分层、Cold-Backed 反转修复与 Tail-First 淘汰，抵御突发冷扫描颠簸 |
| 04 | **Decode 闲置借出与异构融合 Triton 重排** | [04_decode_hbm_lending_and_hetero_repack.md](04_decode_hbm_lending_and_hetero_repack.md) | [SVG](assets/04_decode_lending_repack.svg) | [交互仿真](interactive/04_decode_lending.html) | 原生 `WAKEUP` <1ms 按需 Pin、无锁目录与 `TP4,PCP1 → TP1,PCP8` 异构融合重排 |
| 05 | **Decode 四重过滤卸载、引用计数 GC 与活性解耦** | [05_decode_eviction_offload_and_dl2_gc.md](05_decode_eviction_offload_and_dl2_gc.md) | [SVG](assets/05_decode_offload_funnel.svg) | [交互仿真](interactive/05_decode_offload.html) | 四重漏斗削减 99.1% 无效 PUT、共享前缀防误删 GC、杀 D 后 `dl2:` 直查恢复 |
| 06 | **HiSparse / DRAM Tier 解耦兼容适配器** | [06_hisparse_decoupled_tier_adapter.md](06_hisparse_decoupled_tier_adapter.md) | [SVG](assets/06_hisparse_tier_borrowing.svg) | [交互仿真](interactive/06_hisparse_borrowing.html) | 零 `import hisparse` 依赖倒置、双域门控与 135 GiB 本地 DRAM 零 NPU 干扰借用 |
| 07 | **1024 卡超节点分片高可用与混沌自愈** | [07_superpod_1024_scalability_and_reliability.md](07_superpod_1024_scalability_and_reliability.md) | [SVG](assets/07_superpod_1024_sharded_ha.svg) | [交互仿真](interactive/07_superpod_1024_ha.html) | 8 分片 `ShardedDirectory`、O(1) 剪枝、`PeerQuarantine`、租约自愈与跨进程 Prometheus |

---

## 三、三层协同架构与共享接口契约

HBM 池化横跨 **3 个核心组件层**，通过最小化、向后兼容的接口契约实现解耦演进：

| 组件层 | 职责边界 | 核心能力与改造内容 |
|---|---|---|
| **`vllm-router`（Rust / PyO3）** | 流量入口与全局前缀调度 | `--local-prefix-keying` 零 RPC 前缀键、Rendezvous `Prefix-Home`、`Soft Cell` 软分域、`cache_aware` / `kv_aware` / Regular 全模式 `X-Peer-L1-Hint` 注入与 Prometheus 指标 |
| **`vLLM V1 Core`（Serving & EngineCore）** | 通用引擎钩子与协议透传 | OpenAI 入口透传 `X-Peer-L1-Hint` 到 `kv_transfer_params["peer_l1_hint"]`；原生 `BlockPool.eviction_order_policy` / `deprioritize_blocks`；`KVConnectorBase_V1.has_pending_push_work()`；`EngineCoreProc` / `DPEngineCoreProc` `<1ms WAKEUP` 唤醒机制 |
| **`vLLM-Ascend`（`peer_l1` 插件层）** | 分布式 KV 池化与硬件加速 | `peer_l1/` 全套核心模块（Exclusive、Pressure、SessionRetention、DecodeLender、DecodeEvictionOffloader、DecodeTierAdapter、LayoutCodec、异构融合 Triton Repack、ShardedDirectory、PlacementTable、PeerQuarantine、跨进程 Prometheus） |

### 跨仓 3 条铁律契约

1. **HTTP Hint Header 契约**：
   - 名称：`X-Peer-L1-Hint`（大小写不敏感），值格式为规范化 `worker.url()`：`http://<host>:<port>`（DP=1）或 `http://<host>:<port>@<dp_rank>`（DP>1）。
   - 仅在 **Prefill** 或 **Regular** 请求上由可信 Router 下发；**绝不发往 Decode**，**禁止自指**（`hint == target_worker.url()` 时强制剥离）。
   - `vLLM V1 Core` 入口校验长度 `<= 512` 且无控制字符后写入 `request.kv_transfer_params["peer_l1_hint"]`，不覆盖其它键；`peer_l1/config.py` 的 `normalize_peer_http_url` 保留 `@dp_rank` 精确反查 ZMQ endpoint。
2. **原生引擎钩子契约**：
   - `BlockPool.eviction_order_policy` 实现 `classify(blocks) -> list[bool]`、`on_reuse(block)`、`reset()`；未配置时 100% 走原快路径零开销。
   - `EngineCoreRequestType.WAKEUP` 仅唤醒调度器服务 `ControlInbox`，不破坏 DP lockstep，不空跑 NPU forward step。
3. **三层 Mooncake 统一内存水位契约**：
   - **第 1 层（`0.78` 触发 / `0.65` 解除）**：P/D 联合无损去重（清理 P HBM 存活冗余副本 + D TTL 过期/P 已有全副本 `dl2:` 冗余块）。
   - **第 2 层（`0.84`）**：Decode 侧暂停新增 `dl2:` PUT 反压。
   - **第 3 层（`0.88` 64 卡 / `0.90` 32 卡）**：Mooncake Master 兜底淘汰红线（稳态目标 `master_successful_evictions_total ≈ 0`）。
   - 64 卡部署显式配置 `master_metrics_url="http://<master_ip>:19103/metrics"`，避免默认 `:9003` 端口采样失明。

---

## 四、NPU 超节点实机全链路验证成绩单

以下所有数据均来自 NPU 超节点实机压测与大规模仿真验证（32 卡 4 机、64 卡 8 机真实权重、1024 卡 128-Peer 仿真与实机混沌测试）：

### 4.1 64 卡真权重全栈终验（`P: DP4/EP32 + D: DP8/EP32`，AgentX 多轮长上下文基准 `c=240`）

| 实验配置 | Mooncake 集群配额 | Mooncake 实测峰值 / 盲目淘汰 | Peer-L1 命中 tokens | Hint Fanout 跳过率 | TTFT P99 | Active Decode 吞吐 | Decode ITL P50 |
|---|---|---|---|---|---|---|---|
| **纯 Mooncake 544G 基线** | `544 GiB`（17 GB/卡） | `478.6 GiB` / `4` 次（`610k` 键 / `181.6 GiB`） | `0` | — | `102.51 s` | `1,056.27 tok/s` | `11.64 ms` |
| **4P Peer-L1 + Session + 三层水位** | `265.6 GiB`（**-51.2%**） | **`0.00 GiB` / `0` 次** | **`5.58M`** | **`52/52` (100%)** | — | — | **`10.13 ms` (-13.0%)** |
| **全栈叠加（+ 135 GiB DRAM Tier + DLend + `dl2:` GC）** | `265.6 GiB`（**-51.2%**） | **`0.00 GiB` / `0` 次** | **`8.69M`** | **`131/131` (100%)** | **`77.74 s` (-24.2%)** | **`1,080.20 tok/s` (+2.3%)** | **`11.54 ms` (-0.9%，零劣化)** |

> **64 卡真权重闭环专项门禁（真实权重自然生成模式）**：
> - **异构精度门禁**：Turn-1 `6/6`（100%）greedy 输出 SHA-256 比特级一致；`owner_rejections_domain = 0`、`Triton scatter fallback = 0`、`0` ACL 二次注册。
> - **长停顿多轮恢复**：150s Tool-Call 停顿 + 48 路冷扫描冲击后，Turn-2 命中 **`87.68%`**（TTFT **`1.59×`** 加速，真实多 Token 预测接受率 `48.33%–57.01%`）。
> - **Decode 借出闭环突发**：多轮输出命中 **`98.4%`**（`1,536/1,561` 块）。

### 4.2 32 卡长稳态与专项消融（4 机 `2P2D`，`1200s` AgentX 基准 `c=240`）

| 消融维度 | 对照基线 | 开启特性后实测收益 |
|---|---|---|
| **HBM 池化 + Router 本地前缀键** | 400G MC 基线（`1,376` reqs, TTFT `178.8s`, ITL P99 `77.2ms`, `missing_tokens 45.6%`） | **200G MC (`-50.8%`)**：完成请求 **`1,513` (+9.9%)**、TTFT **`99.9s` (-44.1%)**、ITL P99 **`28.0ms` (-63.7%)**、`missing_tokens 0.0%`、probe 延迟 **`-57.7%`** |
| **Session 感知抗冷扫描** | 纯 LRU（Agent L1 命中 `0%`, TTFT `9,434ms`） | Agent L1 HBM 命中 **`63.6%` (`968,704 tok`)**、Mooncake 重载 **`-64.1%`**、TTFT **`-34.4%`**；1200s 长流叠加 TTFT P50 再降 **`4.1%`**、`mc_evict -23%` |
| **闭环多轮 Decode Lending** | 无 Decode 借出 | 5 轮对话（`gen=2,560`）直接命中 **`91.4%` (`234/256`)**、吞吐 `+3.2%`、TTFT `-3.6%`、ITL P99 **`-10.7%`**；Long-CoT（`gen=8,192`）命中 **`57.0%`**（`2.05M tok`） |
| **Decode 四重过滤卸载 + 叠加全栈** | 原生 `save_decode_cache=True` / 纯 MC 基线 | 无效 PUT 削减 **`99.1%`**；Decode ITL 变化 **`+0.2%–+0.9%` (`<2%`)**；全栈 1200s 较 400G 基线 TTFT P50 **`-55.5%`**、MC 占用 **`-50.1%`** |
| **1024 卡扩展与混沌高可用** | 128-Peer 无索引广播 / 单点 Directory | 128-Peer × 8-Shard 仿真冷未命中 **`128 → 0 RPC` (`4.97ms`)**；实机 Shard-1 `iptables DROP` + 恢复 **100% HTTP 200**、`0` traceback、恢复后热读 **`2.1×`** 加速 |

### 4.3 已知边界与透明说明

为确保工程落地可复现，以下实验边界须明确记录：
- **底层高并发基线约束**：64 卡 `c=240` 高并发下偶发底层 MoE 通信算子超时（与 `peer_l1` 无关，基线与开启组同现）；关闭 DRAM 分层时需确保 PD 双端量化尺度缓存（`scale_cache`）布局契约一致。
- **数据集回放特性**：标准多轮回放语料中，Decode 动态生成 token 不会出现在下一轮回放 prompt 中，因此 Decode Lending 与 `dl2:` 的真实多轮输出收益通过**闭环多轮基准（真实权重自然生成）**量化验证。
- **稀疏注意力 `HiSparseConnector` 实机验收**：`HiSparseAwareTierAdapter` 与 `HiSparse{BF16,FP8}Codec` 已完成全套写屏障、Sticky Hot 保护与比特级单测，64 卡实机已完整验证 `DramTierAdapter`（135 GiB Host DRAM 分层），稀疏注意力专属权重就绪后即可直接复用同套门禁验收。

---

## 五、推荐阅读顺序

1. 先从 **[01 · Router 前缀归位与 Hint 单播](01_router_prefix_home_and_peer_l1_hint.md)** 入手，理解流量如何在进入引擎前被精准引导；
2. 接着看 **[02 · Exclusive HBM-L2 与三层水位](02_exclusive_hbm_l2_and_three_tier_gc.md)** 与 **[03 · Session 感知驻留](03_session_aware_kv_retention.md)**，掌握 Prefill 侧如何在 50% CPU 内存下反超命中率；
3. 再阅读 **[04 · Decode 借出与重排](04_decode_hbm_lending_and_hetero_repack.md)**、**[05 · Decode 四重过滤卸载](05_decode_eviction_offload_and_dl2_gc.md)** 与 **[06 · HiSparse 解耦适配](06_hisparse_decoupled_tier_adapter.md)**，看清 Decode HBM + 135 GiB 本地 DRAM 如何零 NPU 干扰反哺 Prefill；
4. 最后阅读 **[07 · 1024 卡超节点扩展与高可用](07_superpod_1024_scalability_and_reliability.md)**，了解百节点规模下的分片容错、O(1) 剪枝与块级自愈体系。
