# 05 · Decode 临驱逐四重过滤卸载、双向引用计数 GC 与活性解耦

> **定位**：在不开启高写放大原生 `save_decode_cache=True` 的前提下，解决长 Tool-Call 停顿（2–5 分钟）与 Long-CoT 多轮对话中 Decode 输出块被挤出 HBM 丢失的难题，核心位于 **`vLLM-Ascend` 的 `peer_l1/decode_offload.py`**（并与 `session_retention.py`、`pressure.py`、`hybrid.py`、`decode.py` 联动）。

![Decode 四重过滤卸载与双向引用计数 GC 动效图](assets/05_decode_offload_funnel.svg)

> **[打开交互式原理图（测试 6 类候选块漏斗 + 共享前缀防误删 & 杀 D 演练）](interactive/05_decode_offload.html)** · [返回总览](README.md)

---

## 一、背景：纯 Decode Lending 的缺口 vs 原生 `save_decode_cache=True` 的陷阱

- **纯 Decode Lending 的短板**：Decode HBM 容量有限。当 Agent 会话进入 2–5 分钟的外部工具调用停顿，或者 Decode 遭遇并发洪峰时，Turn-1 的生成块在 Turn-2 到来之前就被挤出了 Decode HBM，导致 Prefill 无法借到、只能全量重算。
- **原生 `save_decode_cache=True` 的灾难**：vLLM/Ascend 原生开关会把 Decode 里的所有块（包括早已在 Prefill 侧存在、由 PD 传过来的 `pd_import` Prompt 块，以及大量只用一次的单轮冷请求、已结束会话块）全部无脑写入 Mooncake，不仅带来 **10×–100× 无效网络写放大**，还会直接冲爆 Mooncake DRAM 并拉垮 Decode ITL。

---

## 二、核心设计：五大工程约定

### 2.1 明确卸载边界与临驱逐懒写窗口

- **唯一卸载对象**：只处理**本轮已算完、引用归零（`ref_cnt == 0`）、`ready == True` 且 `origin == "local_compute"`** 的闲置 APC 块。
  - **绝不处理** `ref_cnt > 0` 的运行中请求抢占（归 `PreemptOffloadConnectorV1` 管辖）；
  - **绝不重写** `pd_import` 导入的 Prompt 块。
- **临驱逐前沿懒写（`AllocationWindow`）**：
  - 严禁在 `get_new_blocks()` 分配热路径上同步写盘；
  - 仅在 `free_block_queue` 临近淘汰队头的动态窗口（结合 `AllocationWindow`：`alloc_rate × put_latency` 收窄 Pass 2，替代粗放的固定 `free_ratio=0.35`）才异步触发落盘，源头避免过早写入随后很快又被复用或结束的块。

### 2.2 四重准入过滤漏斗（削减 99.1% 无效 PUT）

任何进入临驱逐窗口的候选块，必须连续通过全部 4 道门禁才允许发起异步 Mooncake `dl2:` PUT：

| 门禁 | 检查条件 | 拦截对象与收益 |
|---|---|---|
| **Gate 1：来源与引用** | `ref_cnt == 0` ∧ `ready` ∧ `origin == "local_compute"` | 彻底屏蔽 `pd_import` Prompt 块与运行中块，杜绝重复写 Prompt |
| **Gate 2：集群去重** | `!PlacementTable.has_full_copy(block_key)` | 若 Prefill 已经借走并持有全副本，直接跳过（实测单次压测拦截 `1,083` 块冗余写） |
| **Gate 3：会话价值** | 查询 Decode 侧 `SessionRetentionTracker` | 跳过 `ended=True` 已结束会话、TTL 过期会话与单轮冷请求（实测拦截 `1,127` 块冷写，`offload_skipped_session_ended` 计数） |
| **Gate 4：水位与 Gate** | `DecodeLender.gate_open() == True` ∧ `MC DRAM < 0.84` | Mooncake 达到第 2 层 `0.84` 水位或 Decode 高压关 Gate 时立即暂停新 PUT，死守 ITL `<2%` 劣化 |

- **Pin 安全与零死锁**：在途异步 PUT 的临时 Pin 严格受 `max_inflight` 与字节预算约束；无论 PUT 成功或失败，**必释放临时 Pin**，并在完成后立即调用 `BlockPool.deprioritize_blocks()` 将该块移至队头优先回收，杜绝 DMA-after-free 与 HBM 泄漏。

### 2.3 双向引用计数 `DecodeL2Registry` 与三层水位主动 GC

对标 Prefill 侧 `ExclusiveStore`，主动回收已无价值的 `dl2:` Mooncake 空间，防止 CPU 内存缓慢泄漏：

- **双向引用计数表**：维护 `dl2_key -> set[session_key]` 与 `session_key -> set[dl2_key]`，**彻底防止多分支会话共享同一前缀块时被其中一个会话误删**！
- **显式 `session_ended=True` 立即清理**：仅当某 `dl2_key` 关联的所有 session 全部结束、引用计数归零后，立即异步调用 `batch_remove(keys, False)` 清理；对于 MQA / Summary 全局共享键，严格限定**仅 `tp_rank == 0` 单 rank 发删**，避免多 TP 重复删除放大 Master 负载。
- **三层水位联动无损 GC（第 1 层 `0.78/0.65`）**：当 Mooncake 压力触及 `0.78` 时，主动清理三类无损冗余 `dl2:` 块：① 隐式 TTL 超时标记为 `reclaimable` 的块；② D 本地 HBM/DRAM 仍存活的冗余副本；③ P 侧已持有全副本的块。
- **本地淘汰联动**：`DecodeCacheOrder` 同步优先淘汰 `ended=True` 已结束会话块与已落盘 `dl2:` 块。

### 2.4 Prefill 无缝命中、10× 批量读与 Decode 进程活性解耦

解决“如果 Decode 满载关 Gate 甚至被 `kill -9` 重启了，Prefill 还能不能读到已经落盘的 `dl2:` 块？”：

1. **Gate 关闭态兼容**：即便 `DecodeLender.gate_open() == False`，Decode 的 `probe` 对已登记在 `DecodeL2Registry` 中的块仍返回特殊代际号 **`DECODE_L2_GEN = -1`**，引导 Prefill 绕开 Decode 直接去 Mooncake 读；Prefill 在调度期执行 `exists` 校验，若已被 Mooncake 极端淘汰则优雅降级重算，零异常崩溃。
2. **终态进程活性完全解耦**：Prefill 侧 `HybridLookup` 对 L1 与 L2-P 均缺失的页面，直接拼出**确定性 `decode_l2_key`** 向 Mooncake 批量发起 `batch_is_exist`——即使对应 Decode 节点已经宕机重启，Prefill 照样无损命中历史生成块！
3. **异构原生写出 + 10× 批量融合重排读**：
   - Decode 端保持零计算原生写出（含 Partial Summary 尾块裁剪写）；
   - Prefill 侧实现批量异构 `dl2:` 读取（`execute_hetero_l2_to_p_read`），将逐块零散读取优化为批量拉取 + `_StageSlot` 融合 Triton 解包（同构 PD 架构下可直接按 P 格式写出实现零 Repack 命中）。

---

## 三、实机与单元测试验证结果

| 验证项目 | 实测结果 | 达标情况 |
|---|---|---|
| **单元测试 + 三层水位联动测试** | 覆盖四重过滤、共享前缀防误删、MQA 仅 `tp_rank==0` 发删、`0.78` 无损清理、`0.84` 反压停写、Decode 离线直查 `dl2:`、Pin 零泄漏 | **100% 全绿** |
| **写放大削减专项消融** | 仅产出 **`21` 次有效 PUT**，精准拦截 `1,127` 次冷/结束请求 + `1,083` 次 P 已有副本 + `1,166` 次 Gate 暂停 —— 较全量写削减 **`99.1%`** 无效 PUT | 远超 `≥ 70%` 门禁 |
| **Decode ITL 保护** | 压测对比纯 Decode Lending，Decode ITL 变化 **`+0.2% / +0.5% / +0.9%`** | 严格满足 **`< 2%`** |
| **32 卡全栈 1200s 叠加压测** | 累计提交 `17,943` `dl2:` 块，实机触发 `24` 次在线批量异构 `dl2:` 读；较 400G 纯 MC 基线 TTFT P50 **`-55.5%`**、MC 占用 **`-50.1%`** | 精度 100% 一致，0 报错 |
| **64 卡真权重 150s 停顿 + 杀 Decode 恢复** | 150s Tool-Call 停顿 + 48 路冷扫后 Turn-2 命中 **`87.68%`（`1.59×` TTFT 加速）**；强杀 Decode 节点 D0 后 `HybridLookup` 从 `dl2:` 无损命中恢复 | 完全解耦 Decode 活性 |

---

> 导航：[← 上一篇：04 · Decode 借出与重排](04_decode_hbm_lending_and_hetero_repack.md) · [返回总览](README.md) · [打开交互原理图](interactive/05_decode_offload.html) · [下一篇：06 · HiSparse 解耦适配 →](06_hisparse_decoupled_tier_adapter.md)
