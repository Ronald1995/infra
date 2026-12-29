# 03 · 会话感知 KV 驻留（`SessionRetentionTracker`）

> **定位**：解决纯 LRU 在 Agentic 多轮与突发一次性冷扫描混合负载下的缓存颠簸问题，核心位于 **`vLLM-Ascend` 的 `peer_l1/session_retention.py`**（并与 `retention.py`、`decode.py`、`decode_offload.py` 协同）。

![会话感知 6 级 KV 驻留 vs 纯 LRU 动效图](assets/03_session_retention_tiers.svg)

> **[打开交互式原理图（一键注入冷扫描波次对比纯 LRU 与 6 级驻留）](interactive/03_session_retention.html)** · [返回总览](README.md)

---

## 一、背景：纯 LRU 在 Agentic 推理场景下的两个致命盲区

即使拥有了跨节点 HBM 池化与 Exclusive 三段式淘汰队列，传统 **时间维度纯 LRU** 在真实生产混部流量中仍会剧烈抖动：

1. **突发一次性冷扫描（Cold-Scan Thrashing）**：当集群同时涌入一批长文本总结、一次性批处理或随机单轮评测请求时，这些块的访问时间最新，纯 LRU 会把它们放到队尾保护，反而把停顿 1–3 分钟等待工具调用（Tool-Call）的**高价值活跃多轮 Agent 会话**全部挤出 HBM！
2. **Cold-Backed Inversion（冷块已落盘反转陷阱）**：在 Exclusive 模式下，如果不区分“已落盘 L2 的一次性冷块”与“尚未落盘的活跃多轮独有块”，或者反过来让刚写入不久的一次性冷块占据高保护位置，会导致活跃 Agent 块被迫先刷盘再从 Mooncake 重载，形成昂贵的“HBM → L2 → HBM”往返抖动。
3. **长前缀顺序误伤（Head-First 破坏性淘汰）**：KV Prefix Cache 具有严格的前缀依赖关系——只要前缀第 0 块被淘汰，后面所有第 1..N 块即便还留在 HBM 里也全部失效。纯随机或按释放倒序淘汰很容易误伤头部公共前缀块。

---

## 二、核心机制设计

### 2.1 会话信号提取与生命周期追踪

`SessionRetentionTracker` 通过轻量级会话标识（请求级 `session_id` / 前缀指纹派生键）实时维护每个会话的 4 类状态：

- `turn_count`：会话已完成的对话轮数（区分 1-turn 冷请求 vs 多轮活跃 Agent）；
- `last_active_ts`：最近一次活跃时间戳，结合 `session_idle_ttl_s` 判断会话是否进入过期窗口；
- `ended: bool`：是否收到显式结束信号（`session_ended=True`）；
- `has_l2_backup: bool`：块是否已有 Mooncake L2 或其他 Peer 副本兜底。

### 2.2 6 级淘汰优先级阶梯（T0 → T5）

`SessionRetentionTracker` 实现原生 `BlockPool.eviction_order_policy` 协议，将空闲缓存块划分为 **6 个明确等级**（**T0 最先淘汰 → T5 最晚淘汰**）：

| 层级 | 块类型特征 | 淘汰行为与设计意图 |
|---|---|---|
| **T0** | 显式 `ended=True` 已结束会话 / 超过 TTL 过期单轮 / 集群重复冷块 | **最先淘汰**：彻底释放已死会话占用的 HBM，避免僵尸块滞留 |
| **T1** | **Cold-Backed（已落盘 L2 的单轮冷块）** | **Cold-Backed 反转修复核心**：因为已有 L2 备份且为单轮，淘汰成本极低且无需再写，优先腾出空间给活跃 Agent |
| **T2** | 尚未落盘的 1-turn 一次性冷扫描独有块 | **吸收扫描冲击**：新一波一次性冷扫描到来时，只顶替旧的 T2 冷扫描块，绝不穿透到上层保护区 |
| **T3** | 已有 L2 备份的温多轮会话块 | 保留在 HBM 减少重载；仅在极端内存压力下让位于无 L2 兜底的 T4 独有块 |
| **T4** | **无 L2 兜底的活跃多轮 Agent 独有块** | **高优先级核心保护**：确保 Tool-Call 停顿期间零驱逐、Turn-2 直接命中 L1 HBM |
| **T5** | 多会话高频复用的公共前缀头块（System Prompt / 共享文档头） | **最高优先级保护**：全集群复用率最高，最后淘汰 |

### 2.3 Tail-First 同层淘汰策略

- 在同一个优先级桶内部，采用 **Tail-First（从后缀尾块向前缀头块倒序淘汰）**：
  - 当不得不释放一个长序列的部分块时，优先淘汰 `block_idx` 最大的尾块，最大化保留前缀 `0..k` 连续可命中的有效长度，避免“淘汰第 0 块导致整条 32k 链全部作废”的雪崩效应。

### 2.4 Prefill 与 Decode 双端联动

`SessionRetentionTracker` 不仅服务于 Prefill 侧 `BlockPool` 淘汰排序，还深度复用于 Decode 侧：
- **Decode `DecodeCacheOrder`**：同步把 `ended=True` 已结束会话的 Decode 块降级到最优先淘汰位置；
- **Decode 四重过滤卸载（Gate 3）**：在 `DecodeEvictionOffloader` 决定是否把即将被淘汰的 Decode 块写入 Mooncake `dl2:` 前，查询 `SessionRetentionTracker`——直接跳过 `ended=True`、TTL 过期与单轮冷请求，避免为毫无复用意价值的会话浪费 Mooncake 写带宽和容量（详见 [第 05 篇](05_decode_eviction_offload_and_dl2_gc.md)）。

---

## 三、实机验证结果

### 3.1 专项抗冷扫描消融（32 卡 NPU 集群）

在 32 卡集群上向活跃多轮 Agent 会话注入突发一次性冷扫描请求，直接对比纯 LRU 与 6 级 `SessionRetentionTracker`：

| 指标 | 纯 LRU（Session OFF） | 6 级 SessionRetention（ON） | 变化幅度 |
|---|---|---|---|
| **Agent L1 HBM 命中 token 数** | `0`（`0.0%`） | **`968,704 tokens`（`63.6%`）** | **从 0% 跃升至 63.6%** |
| **Mooncake L2 重载字节数** | 基准 `100%` | **`-64.1%`** | 大幅削减跨层重载开销 |
| **Agent TTFT Avg** | `9,434 ms` | **`6,190 ms`** | **`-34.4%`** |
| **Agent TTFT P95** | 基准 | **`-35.1%`** | 显著收敛长尾抖动 |

### 3.2 1200s 生产长流叠加消融（Session OFF vs Session ON）

在已修复 `proactive_pin_demotions` 与 `0.78/0.65` 去重水位的 32 卡双集群并行 1200s AgentX 长流消融中（在已经很高的 HBM Sharing 基线上继续叠加 Session Retention）：
- **TTFT P50**：`71.15s → 68.24s`（**`-4.1%`**）
- **Mooncake 有效命中（`mc_hits`）**：**`+21%`**
- **Mooncake 淘汰次数（`mc_evict`）**：**`-23%`**
- **`drop_inventory_timeout`**：从早期 `2,783` 降至 **`0`**，`leader_degraded = 0`。

### 3.3 64 卡真权重 150s 停顿 + 48 路冷扫描抗冲刷验证

在 64 卡真权重部署（真实权重自然生成模式）中，让多轮会话停顿 **150 秒**并同时灌入 **48 路一次性冷扫描**：
- 停顿后 Turn-2 依然实现 **`87.68%`** 高命中率，TTFT 提速 **`1.59×`**，真实多 Token 预测（MTP）接受率稳定在 `48.33%–57.01%`。

---

> 导航：[← 上一篇：02 · Exclusive 与三层水位](02_exclusive_hbm_l2_and_three_tier_gc.md) · [返回总览](README.md) · [打开交互原理图](interactive/03_session_retention.html) · [下一篇：04 · Decode 借出与异构重排 →](04_decode_hbm_lending_and_hetero_repack.md)
