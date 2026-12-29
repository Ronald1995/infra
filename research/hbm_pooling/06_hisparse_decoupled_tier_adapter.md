# 06 · HiSparse / DRAM Tier 解耦兼容适配器（`DecodeTierAdapter`）

> **定位**：在不引入任何强耦合依赖（**核心零 `import hisparse`**）的前提下，让 Peer-L1 无缝兼容无分层纯 HBM、64 卡本地 135 GiB Host DRAM Tiering 以及稀疏注意力 `HiSparseConnector`，把本地巨量 Host DRAM 转化为**零 NPU 干扰、零 ACL 二次注册**的全集群只读共享缓存池。

![HiSparse / DRAM Tier 解耦借用动效图](assets/06_hisparse_tier_borrowing.svg)

> **[打开交互式原理图（5 步沉浸式演示双域门控与零拷贝借用）](interactive/06_hisparse_borrowing.html)** · [返回总览](README.md)

---

## 一、先理清一个核心概念：为什么物理是“本地 Host KV”，逻辑却归池化管理？

在 64 卡 PD 分离部署或稀疏注意力分层（HiSparse）部署中，每张 Decode 卡除了 HBM 外，还挂载了 **135–160 GiB 的本地 Host DRAM（THP 大页）**。很多人容易混淆它与 Mooncake CPU 池的关系，其实二者是**物理归属与逻辑共享的解耦**：

| 维度 | 物理归属（Local Ownership） | 逻辑池化视图（Peer-L1 Shared View） |
|---|---|---|
| **谁分配、谁淘汰内存？** | 本地 Decode 进程的 DRAM 分层规划器 / `HiSparseConnector` | Peer-L1 **绝不接管**本地分配器，也**绝不二次拷贝** |
| **谁能读里面的 KV？** | 原本只有本机 Decode 自己能读 | 通过 `DecodeTierAdapter` **复用已有 RDMA 注册句柄**，全集群所有 Prefill（如 4 台 DP4）都能直接零拷贝 RDMA 借走 |
| **为什么比借 HBM 更香？** | HBM 借出必须抢 Decode NPU 显存带宽，满载时要关 Gate | Host DRAM 走主机内存 + RoCE/HCCS 通道，**完全脱离 Decode NPU 计算负载**，Decode 满载时照样 100% 放行借出！ |

---

## 二、核心架构：依赖倒置（核心零 `import hisparse`）

涉及文件：`peer_l1/tier_adapter.py`、`peer_l1/layout_codec.py`、`peer_l1/decode.py`、`peer_l1/transport.py`、`kv_pool/ascend_store/pool_scheduler.py`

我们通过抽象接口 **`DecodeTierAdapter`** 与 **`LayoutCodec`** 将介质差异和布局差异完全隔离在适配器层，确保 **HiSparse OFF 时 100% 零回归、HiSparse ON 时零入侵自动接管**：

| 自动探测适配器 | 适用部署环境 | 核心能力 |
|---|---|---|
| **`DeviceBlockPoolAdapter`（默认）** | 无 HiSparse / 纯 HBM 32 卡或 64 卡环境 | 传统单 HBM 域管理，行为与老版本 100% 等价 |
| **`DramTierAdapter`** | 64 卡 Decode 本地大页 DRAM 分层配置（每卡 135 GiB THP + LFU Hot Cache） | 放行 `host_resident` / DRAM tier 组，通过 `kv_cache_manager.get_block_pool(gid)` 分池管理，复用已有 RDMA 内存区 |
| **`HiSparseAwareTierAdapter` + `HiSparse{BF16,FP8}Codec`** | 稀疏注意力 `HiSparseConnector`（含 GPU HBM + Host DRAM + Sticky Hot） | 注入 `dma_stream` 写完成屏障防竞态、保护 `Sticky Hot` `unpin_blocks` 租约、Prefill `_StageSlot` 融合 Triton BF16/FP8 异构解包 |

---

## 三、5 项关键工程机制

### 3.1 严格过滤伴随组 & 防同号 `block_id` 串台
- `pool_scheduler.py` 改由 `adapter.validate_peer_config()` 放行合法的 `host_resident` / DRAM tier 组，同时**明确跳过** `enable_kv_transfer=False`、`TailRing`、`hot` 与 `HiSparseCompanionSpec` 伴随辅助组，避免把非主 KV 缓冲区错误暴露给远程读取。
- 因为 GPU HBM 与 Host DRAM 各自独立从 `0` 开始分配 `block_id`，Peer-L1 在内部句柄与 `PlacementTable` 中显式引入 **`domain` 域标识**（`(domain="device"|"host", group_id, block_id)`），彻底杜绝同号物理块串台。

### 3.2 `DecodeLender` 双域独立门控（`device_gate` vs `host_gate`）
- **GPU 域 `device_gate`**：与 Decode NPU 活跃序列数和 HBM 压力强绑定；高并发时果断关闭，死守 Decode ITL；
- **Host 域 `host_gate`**：**与 Decode NPU 计算负载彻底解耦**！只要主机 RDMA 带宽和借用并发配额健康，哪怕 `device_gate == False`，`host_gate` 依然持续保持 `OPEN`，把每卡 135–160 GiB 的本地 Host DRAM 源源不断地借给 Prefill 复用。

### 3.3 `transport.py` 复用既有 TransferEngine 句柄（0 ACL 二次注册）
- 放行 CPU `MappedHostTensor` / DRAM THP slab 指针直接作为 Peer-L1 只读源地址；
- 直接复用底层已经向 Mooncake TransferEngine / HIXL 完成注册的内存区域句柄，达成 **0 ACL 二次内存注册**、**0 额外 Host 内存拷贝**、**0 Host OOM 风险**。

### 3.4 三层驱逐不变量：绝不拦截 `HBM → Host/DRAM` 溢出
- 当存在 HiSparse / DRAM Tiering 时，KV 块从 HBM 溢入本地 135 GiB Host DRAM 是最便宜的本地层次迁移：
  - **HBM → Host DRAM 溢出：0 Mooncake PUT**（Peer-L1 绝不拦截、不额外发网络写）；
  - **Host DRAM 驱逐前沿（H2L2）**：仅当 135 GiB 本地 Host DRAM 也即将满溢时，才由 `DecodeEvictionOffloader` 介入执行 [第 05 篇](05_decode_eviction_offload_and_dl2_gc.md) 的**四重过滤漏斗 + 三层水位主动 GC** 写往 Mooncake L2。

### 3.5 HiSparse 专属安全护栏（写屏障 + Sticky Hot 保护）
- **异步 `dma_stream` 写完成屏障**：在 `HiSparseAwareTierAdapter` 中，仅在确认 HBM→Host `dma_stream` 异步拷贝事件完成后才将该 Host 块置为 `ready=True`，杜绝 Prefill 读到写了一半的脏块；
- **`Sticky Hot` 零破坏**：借用期间叠加独立只读引用计数，归还 `release` 时绝不误触 HiSparse 自身的 `Sticky Hot` `unpin_blocks` 租约。

---

## 四、实机与单元测试验证结果

| 验证项目 | 验证范围与结果 |
|---|---|
| **HiSparse OFF 零回归验证** | 32 卡纯 HBM 环境自动选中 `DeviceBlockPoolAdapter`，全套单测与实机指标 **100% 零回归** |
| **HiSparse ON 专项单测** | 同号 GPU/Host `block_id` 防串台、`dma_stream` 写屏障竞态拦截、`0` ACL 二次注册、HBM→Host 溢出 `0` PUT、`Sticky Hot` 租约零破坏、双域门控独立放行、BF16/FP8 异构解包比特级一致 —— **100% 全绿** |
| **64 卡真权重全栈叠加（135 GiB 本地 DRAM）** | 自动切换 `DramTierAdapter`：**每 Decode DP 稳定 `~41k–44k` ready 块**、**`0` ACL 二次注册**、**`0` Host OOM**、**`0` `owner_rejections_domain`**、**Peer-L1 命中 `8.69M` tok**、**TTFT P99 `-24.2%`**、**Decode ITL P50 `-0.9%`（零劣化）**、真实 greedy **SHA-256 100% 一致** |

> **后续待验证项说明**：64 卡真权重集群已完整验证 `DramTierAdapter`（135 GiB Host DRAM Tiering）；稀疏注意力 `HiSparseConnector` 专属实机验收将在获得对应模型权重后直接按同套门禁执行（当前单元测试已全量覆盖）。

---

> 导航：[← 上一篇：05 · Decode 四重过滤卸载](05_decode_eviction_offload_and_dl2_gc.md) · [返回总览](README.md) · [打开交互原理图](interactive/06_hisparse_borrowing.html) · [下一篇：07 · 1024 卡超节点高可用 →](07_superpod_1024_scalability_and_reliability.md)
