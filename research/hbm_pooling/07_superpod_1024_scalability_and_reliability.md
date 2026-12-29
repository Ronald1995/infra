# 07 · 1024 卡超节点扩展性、分片容错与块级自愈体系

> **定位**：把 HBM 池化从 32/64 卡推向 **1024 卡超节点（128 个 Peer）生产可用**，彻底消除控制面单点瓶颈、广播风暴、读端强杀泄漏与 DMA 异常整机雪崩，核心位于 **`vLLM-Ascend` 的 `peer_l1/{directory,placement,worker,owner,control,transport,metrics,orchestrator}.py`**。

![1024 卡超节点分片容错与块级自愈动效图](assets/07_superpod_1024_sharded_ha.svg)

> **[打开交互式原理图（一键演练分片断网、128-Peer 剪枝、kill -9 与块级隔离）](interactive/07_superpod_1024_ha.html)** · [返回总览](README.md)

---

## 一、从 32 卡走向 1024 卡超节点的 6 大扩展与可靠瓶颈

在 32 卡（2–4 个 Peer）能顺畅运行的方案，放大到 1024 卡（如 128 个 Prefill Peer + 128 个 Decode Peer）会立即撞上 6 堵墙：

1. **单 Leader `Directory` 成为吞吐与可用性单点**：单节点处理 128-Peer 的 `publish/evict` 元数据极易超时；且早期 `exclusive.py` 存在“Leader 自身不续心跳 + `100ms` 过紧超时 + 恢复瞬间一次性重发 51,500 块打爆 ZMQ”的误降级死循环（早期测试曾引发 `447` 次抖动、误写 `73,333` 块）；
2. **无 Hint 场景的全量 `probe` 广播风暴**：即使有 Router Hint，冷启动或溢出回退时向 128 个 Peer 广播 `probe` 仍会瞬间打穿控制面延迟；
3. **JSON 控制面序列化开销大 & 跨机 RoCE 带宽无防护**：长上下文 `8192 keys` 的 JSON 序列化 CPU 消耗极高；跨超节点 RoCE 借用若不设净增益门槛与字节限流，会干扰 PD 关键传输路径；
4. **远端 DMA 不确定异常（`UncertainReadError`）引发整机雪崩**：早期 `PeerQuarantine` 仅定义未接入，一旦遇到底层读超时/不确定状态直接抛 fatal 异常击穿 `KVCacheStoreRecvingThread`；
5. **读端 `kill -9` 造成源端永久 Pin 泄漏**：读取方在 `begin` 之后被强杀无法发送 `release`，导致源端物理块永远无法回收；
6. **Prometheus 跨进程指标不可见**：`EngineCore` 子进程注册在本地 `REGISTRY` 的指标无法从父进程 `APIServer` 的 `:19271/metrics` 抓取。

---

## 二、核心架构与可靠性工程设计

### 2.1 一致性哈希分片 `ShardedDirectory` + 防惊群无风暴恢复

涉及文件：`peer_l1/directory.py`、`peer_l1/exclusive.py`、`peer_l1/config.py`

- **按 `page_key` 一致性哈希分片（默认 4–8 分片）**：将全局目录均匀拆分至多个分片（可分摊到不同 Prefill 节点或独立部署），单分片仅承接 `1/K` 负载。
- **消除 Leader 误降级死循环**：
  - Leader 自身免受 TTL 驱逐；将 `membership_ttl_s` 调宽至 `30–60s`、RPC `timeout_ms` 调宽至 `500–1000ms`、连续失败阈值 `leader_fail_threshold = 5`，并将 `KeyError/ValueError` 与网络超时解耦；
  - 引入轻量心跳与动态 TTL 成员管理，单实例重启自动剔除与重入，不再需要全组 drain；
  - **单分片故障隔离**：任意单个分片失联时，**仅该分片对应的 `1/K` 键空间**平滑降级为保守写回（绝不卡死 HBM 淘汰或请求调度），其余 `(K-1)/K` 分片 100% 保持正常 Exclusive；
  - **防惊群分块重建**：分片恢复后按 `directory_rejoin_jitter_s` 错峰重入，并通过 `rebuild_shard(chunk_size=4096)` 限速分块同步目录（例如 10,000 keys 自动切分为 `[4096, 4096, 1808]`），彻底终结恢复风暴。

### 2.2 O(1) `PlacementTable` 索引剪枝 + 拓扑层级 QoS 限流

涉及文件：`peer_l1/placement.py`、`peer_l1/scheduler.py`、`peer_l1/transport.py`

- **无 Hint 也能零广播**：将 `PlacementTable` 扩展为覆盖 P↔P 与 P↔D 的共享 KV-Event 索引表。
  - 冷未命中查表为空 → **发出 `0` 次网络 `probe` RPC**；
  - 热命中直接定位 Top-1 / Top-2 候选 Peer → 仅发单播探测，彻底取消 1024 卡全量广播。
- **三级拓扑亲和与跨机限流**：
  - 在 `PeerConfig` 引入 `cell_id` / `node_id`、`remote_min_peer_blocks`（跨机最小净增益门槛，默认 `≥ 8` 块）与 `max_read_inflight_bytes`（跨机出入向字节上限）；
  - `PeerScheduler._ordered_active_peers` 严格按 **`同实例 DP > 同机/同 Cell HCCS > 跨机/跨 Cell RoCE`** 排序，跨机命中低于净增益门槛不触发远端读，并在 `transport.py` 执行字节信号量限流，保护 PD 主干与 Decode ITL。

### 2.3 块级 `PeerQuarantine` 隔离 + 活跃 Grant 安全租约自愈

涉及文件：`peer_l1/worker.py`、`peer_l1/owner.py`、`kv_pool/ascend_store/kv_transfer.py`

- **块级隔离而非进程崩溃**：在 Worker 初始化时正式实例化 `PeerQuarantine` 并注入 `PeerWorker`：
  - 当某次远端读抛出 `UncertainReadError` 时，仅将受影响的目标物理块 ID 锁入 `PeerQuarantine`（与 `BlockPool` 联动持有额外引用禁止复用，防止在途异步 DMA 写坏后续请求）；
  - 当前请求无缝降级为本地 Prefill 重算返回正常 `HTTP 200`，**绝不击穿接收线程**；
  - 当隔离块数达到池容量安全阈值（`1/16`）时自动触发熔断，暂停该节点远端读并告警。
- **源端活跃 Grant 最大租约上限**：
  - 在 `owner.py` 为已 `begin` 的活跃 grant 引入上限 `max_active_grant_ms = max(30_000, 3 * grant_ms)`，配合读端 `generation` / `deadline` 校验与 owner 级 `1s → 30s` 指数退避；
  - 即便读取端被 `kill -9` 强杀，源端 Pin 预算也会在 `≤ 60s` 内自动安全回收，零永久泄漏。

### 2.4 `msgspec` 二进制控制面、热摘挂、鉴权与跨进程 Prometheus

涉及文件：`peer_l1/control.py`、`peer_l1/metrics.py`、`peer_l1/orchestrator.py`、`peer_l1/layout_adapter.py`

- **`msgspec` 二进制协议**：将 `control.py` 的 `_pack/_unpack` 从 JSON 升级为 `msgspec` 二进制编码（保留协议版本号向后兼容），大幅压低 `8192 keys` 大包的 CPU 与网络开销。
- **可运维与安全治理**：
  - 空闲期支持在线热摘除 / 接入（`detach` / `re-attach`），免重启运维；
  - ZMQ 控制面支持可选 CurveZMQ / 共享 Token 鉴权开关；
  - 预留在线权重热更新命名空间版本滚动键、长尾大块读租约续期，以及 `orchestrator.py` 异步 Agentic 主动缓存编排接口（`PREFETCH` / `SESSION_PIN` / `DEMOTE`）与独立可插拔 `LayoutAdapter`。
- **跨进程 Prometheus 指标打通**：
  - 仿照 `AscendStoreKVConnectorStats → AscendStorePromMetrics` 通道，将 `EngineCore` 子进程采集的 `peer_l1` 核心指标（`hit_tokens`、`hint_probe_total`、`hint_probe_hit`、`hint_fanout_skipped`、`probe P50/P99`、`quarantined_blocks`、`decode_gate_triggers`、`leader_degraded_entries`）聚合透传至父进程 `APIServer` `/metrics` 端点，实现开箱即用的生产监控。

---

## 三、仿真与 NPU 超节点实机混沌验证结果

| 验证项目 | 规模 / 注入方式 | 实测结果 |
|---|---|---|
| **128-Peer × 8-Shard 大规模仿真**（`11/11` pytest, `0.66s`） | 模拟 1024 卡（128 个 Prefill Peer × 8 分片目录） | • 冷未命中剪枝：**`128 → 0 RPC`**，总查表耗时 **`4.97 ms`**<br>• 热命中单播：**`1 / 128` RPC**<br>• 1/8 分片宕机：其余 **`7/8` 保持活跃 Exclusive**<br>• 恢复分块：`rebuild_shard(10000, chunk_size=4096)` 精确拆分为 `[4096, 4096, 1808]` |
| **NPU 超节点实机混沌演练** | 在线对 Shard-1 注入 `iptables DROP` 断网 → 持续压测 → 解除隔离自愈 + Decode ZMQ 拒收演练 | • 全程 **`100% HTTP 200`**<br>• `degrading_safely = 0`、`traceback = 0`<br>• 恢复后热读 TTFT 立即恢复 **`2.1×`** 加速 |
| **64 卡真权重全栈稳态可观测性** | 8 机 64 卡真权重全栈运行 | `leader_degraded_entries = 0`、`audit_failures = 0`、`quarantined_blocks = 0`；APIServer `:19271/metrics` 可直接抓取全量 `peer_l1_*` 指标 |

---

> 导航：[← 上一篇：06 · HiSparse 解耦适配](06_hisparse_decoupled_tier_adapter.md) · [返回总览](README.md) · [打开交互原理图](interactive/07_superpod_1024_ha.html) · [交互图谱总览](interactive/index.html)
