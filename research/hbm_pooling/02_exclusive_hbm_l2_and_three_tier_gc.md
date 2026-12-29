# 02 · Exclusive HBM-L2 池化、原生三段式 BlockPool 与三层水位去重

> **定位**：HBM 池化降低 **50%+ Mooncake CPU 内存占用**、同时提升集群总命中率的核心引擎，横跨 **`vLLM V1 Core`（`BlockPool` & `Scheduler`）** 与 **`vLLM-Ascend`（`peer_l1/{exclusive,pressure,hybrid,transport}.py`）**。

![Exclusive HBM-L2 池化与三层水位去重动效图](assets/02_exclusive_three_tier_gc.svg)

> **[打开交互式原理图（实时拖动 Mooncake 水位滑块与淘汰演练）](interactive/02_exclusive_gc.html)** · [返回总览](README.md)

---

## 一、背景：为什么传统 Mooncake 池化内存翻倍且易触发盲删？

在未开启 Exclusive HBM 池化之前，所有 Prefill 节点默认采取 **Inclusive 写回（计算完即写 L2）**：

1. **HBM 与 CPU 双份并存**：刚刚计算完的热 KV 块既占着 Prefill HBM，又立即占一份 Mooncake CPU DRAM，有效容量相当于直接折半；
2. **盲目驱逐抖动**：当 Mooncake 写满（达到 `0.88–0.90` 红线）时，Mooncake Master 只能执行全局无感知 LRU 盲删（`master_successful_evictions_total` 飙升），误删掉仅存在 L2 的珍贵唯一副本，而大量 HBM 里本来还有多份副本的冗余块却赖在 CPU 内存里；
3. **运行时 Monkey-Patch 脆弱**：早期通过 Ascend 侧 `patch_peer_l1_block_pool.py` 强行改写 vLLM 内部 `BlockPool` 与 `Scheduler` 逻辑，版本升级极易断裂。

---

## 二、核心机制设计

### 2.1 原生 `vLLM V1 Core` 三段式 `BlockPool` 淘汰顺序

涉及文件：`vllm/v1/core/block_pool.py`、`vllm/v1/core/sched/scheduler.py`、`vllm/distributed/kv_transfer/kv_connector/v1/base.py`

将原本位于 Ascend 侧的补丁原生合入 vLLM V1 Core（`patch_peer_l1_block_pool.py` 自动检测原生支持并静默跳过）：

1. **`BlockPool.eviction_order_policy: Any | None = None`**：
   - 未启用策略时保持原快路径零开销；
   - 启用策略后，`free_blocks(ordered_blocks)` 调用 `policy.classify(blocks_to_evict_last)`，把空闲队列严格维持为三段（队头最先淘汰 → 队尾最晚淘汰）：
     - **第 1 段（队头）**：未哈希空块（无内容，复用零代价）；
     - **第 2 段（中段）**：集群已有副本 / 已落盘的重复缓存块（淘汰直接丢弃，**0 Mooncake PUT**）；
     - **第 3 段（队尾）**：本机独有的唯一热缓存块（最后淘汰，且淘汰时触发 Exclusive 懒写回）。
   - 提供 `deprioritize_blocks(blocks)` 将刚落盘或已失活的空闲块直接移至 `free_block_queue` 队头优先回收；并在 `touch()`、`get_new_blocks()`、`reset_prefix_cache()` 中回调 `policy.on_reuse(block)` 与 `policy.reset()`。
2. **`KVConnectorBase_V1.has_pending_push_work() -> bool`**：
   - `Scheduler.has_unfinished_requests()` 纳入该检查，确保 0 活跃请求空闲期，仍在排队的 Exclusive 异步写回（`peer_batch`）仍能被完整驱动 fence 落盘，不丢块。

### 2.2 Exclusive 懒写回（Lazy Last-Copy Writeback）

涉及文件：`peer_l1/exclusive.py`、`peer_l1/scheduler.py`、`peer_l1/hybrid.py`

- **写路径（从“算完就写”变为“最后一份被挤出才写”）**：
  - Prefill 新生成的块先只保留在 HBM，并在 `ShardedDirectory` 登记副本计数 `ref_peers`；
  - 当另一台 Prefill 通过 `X-Peer-L1-Hint` 或 `PlacementTable` 命中该块时，直接通过 HCCS/RDMA 零拷贝从 Peer HBM 拉取，全程不碰 Mooncake；
  - 当某台 Prefill 发生 HBM 淘汰时：
    - 若目录确认集群中**仍有其它 Peer 持有该块**（`copies > 1`）→ **直接本地丢弃，0 Mooncake PUT**；
    - 仅当它是集群中**最后一份 HBM 副本**（`copies == 1`）时，才触发异步 Lazy Writeback 写入 Mooncake L2。
- **反过度刷盘修复（关键优化）**：
  - 早期版本 `proactive_pin_demotions` 在未发生真实缺页时也过于激进地把温热 HBM 块刷盘，造成高并发下命中率下降。收紧策略后，**仅在真实 `allocation_shortfall > 0` 或明确低水位缺口时触发刷盘**，保住热 HBM 块同时杜绝无效写放大。

### 2.3 P/D 统一三层 Mooncake 内存水位阶梯

涉及文件：`peer_l1/pressure.py`、`peer_l1/exclusive.py`、`peer_l1/decode_offload.py`

| 水位层级 | 触发 / 解除阈值 | 执行动作 | 设计目标 |
|---|---|---|---|
| **第 1 层：P/D 联合无损去重** | **`0.78` 触发 / `0.65` 解除** | 抢在 Mooncake 盲删前留出 `10–12%` 缓冲带，按 `reclaim_batch_budget` 优先无损删除：① P 侧 HBM 仍存活的 L2 冗余副本；② D 侧 TTL 过期 `reclaimable`、D 本地仍存活或 P 已有全副本的 `dl2:` 冗余块 | 在不损失任何全集群唯一缓存的前提下快速削峰 |
| **第 2 层：Decode 反压停写** | **`0.84` 触发** | 暂停 Decode 侧新增 `dl2:` 驱逐卸载 PUT，仅保留 Prefill Exclusive 的最后一副本应急通道 | 保护宝贵 CPU 内存留给不可替代的 Prefill 唯一块 |
| **第 3 层：Mooncake 兜底红线** | **`0.88`（64 卡）/ `0.90`（32 卡）** | Mooncake Master 原生 LRU 兜底淘汰 | 稳态下前两层已完全消化峰值，使 `master_successful_evictions_total ≈ 0` |

> **关键工程坑与修复**：
> 1. **64 卡指标端口对齐**：多机集群中 Mooncake Master 若将 Prometheus 端口配置在自定义端口（如 `:19103` 而非默认 `:9003`），必须显式透传 `master_metrics_url="http://<master>:19103/metrics"`，否则水位采样器会持续读不到压力而失明；
> 2. **PCP=8 全分片读写补丁保护（`group_pcp_shards`）**：在 `PCP=8, TP=1` 拓扑下，必须保护 `ascend_store/{metadata,kv_transfer,pool_worker,ascend_store_connector}.py` 中的全分片聚合逻辑，防止每个 rank 退化为只写 `1/8` 分片导致 L2 `batch_is_exist` 100% miss；
> 3. **Prefill `_StageSlot` 与按需 Pin**：支持可配置 `_NUM_STAGE_SLOTS`（默认 2，1024 卡支持配置至 4），并将非 Exclusive 模式下的 Full P 预占窗口演进为调度线程按需 Pin，进一步释放超大 MoE 模型 HBM。

---

## 三、实机验证结果

| 对比维度 | 基线（传统 Inclusive Mooncake） | 开启 Exclusive + 三层水位 | 收益说明 |
|---|---|---|---|
| **32 卡对比：400G 基线 vs 200G 池化** | MC 占用 `354.44 GiB` (`13` 次盲删)，TTFT `178.8s`，`1,376` reqs | MC 占用 **`174.31 GiB` (-50.8%)**，TTFT **`99.9s` (-44.1%)**，**`1,513` reqs (+9.9%)** | **CPU 内存砍半，吞吐反增近 10%，TTFT 几乎腰斩** |
| **64 卡真权重：544G 基线 vs 265.6G 池化** | MC 峰值 `478.6 GiB`，触发 `4` 次盲删（淘汰 `610k` 键 / `181.6 GiB`） | MC 实际占用 **`0.00 GiB`**，**`0` 次盲目淘汰**，Peer-L1 命中 **`5.58M–8.69M` tokens** | 热工作集在 4 台 Prefill HBM + Decode DRAM 池内闭环自给自足，50% 配额下仍有巨大余量 |

---

> 导航：[← 上一篇：01 · Router 前缀归位与 Hint](01_router_prefix_home_and_peer_l1_hint.md) · [返回总览](README.md) · [打开交互原理图](interactive/02_exclusive_gc.html) · [下一篇：03 · Session 感知驻留 →](03_session_aware_kv_retention.md)
