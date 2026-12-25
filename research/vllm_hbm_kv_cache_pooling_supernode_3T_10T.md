# 面向超节点的 HBM KV Cache 池化架构与 3T/10T 大模型应用分析

> 基于 vLLM [RFC #64295](https://github.com/vllm-project/vllm/issues/64295)（L1 Sharing）及 PeerL1Connector 相关实现。
>
> 版本：2026-12-24  
> 研究范围：Agentic 多轮会话推理、PD 分离、HBM/CPU 分层缓存、128 卡与 1024 卡高速互联域。文中将公开实验与理论测算明确区分；3T/10T 模型参数、芯片 HBM 和并行配置均为可替换的建模假设，不代表已发布产品规格或真实部署结果。

## 1. 背景：HBM 池化、超节点与 KV Cache 压缩趋势

### 1.1 Agentic 推理改变了 KV Cache 的资源诉求

传统单轮推理通常在请求结束后回收 KV Cache，而 Agentic 推理具有长上下文、多轮请求、工具调用暂停、子 Agent 分支等特点。一个用户会话在本轮推理结束后，已有 KV Cache 仍具有很高的后续复用价值。

RFC 使用 SemiAnalysis AgentX 的 [cc-traces-weka-062126](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126) 数据集。公开统计如下：

| 指标 | 数值 |
|---|---:|
| 原始会话数 | 393 |
| 模型请求数 | 98,827 |
| Main Agent 请求数 | 56,798 |
| Subagent 请求数 | 42,029（42.5%） |
| 总 Input Tokens | 21,635,381,376 |
| 总 Output Tokens | 106,474,498 |
| 平均请求输入长度 | 218.9K |
| 输入长度 P50 / P90 / P95 | 142K / 549.5K / 682.9K |
| 原始 Trace 可缓存输入比例 | 约 98% |

来源：[数据集 stats.txt](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/blob/main/stats.txt)、[公开分布统计](https://inferencex.semianalysis.com/infx/agentx/cc-traces-weka-062126)。原始 Trace 可复用比例不等于部署实际命中率，且请求平均长度并非时间加权的会话驻留长度。

多轮会话不能按累计 Prefill Token 数直接计算 KV 容量。例如某会话五轮输入长度分别为 100K、120K、140K、160K、180K，在纯追加且全部缓存复用的情况下，累计输入为 700K，但只需要保留 180K tokens 对应的不重复 KV。存在上下文裁剪和 Subagent 分支时，容量应计算仍需保留的 Prefix Block 集合的并集。

因此需要区分：

- **需要保留的 KV 容量（每份只数一次）**：当前请求正在使用、或希望为后续轮次保留的 KV，重复前缀只计算一份。
- **物理 KV 容量**：需保留的唯一 KV 经 TP 布局复制、DP 副本复制和 P/D/CPU 跨层复制后的实际字节数。
- **Active KV**：运行中或正在传输、必须受保护且不可随意淘汰的 Block。
- **Evictable Prefix KV**：当前没有请求引用，但可能被后续会话复用的有效缓存。

标准 vLLM BlockPool 中，引用计数为零的 Block 可以进入 Free Block Queue，同时保留 Hash 和缓存数据，直到下一次分配时被淘汰。因此 Active KV Usage 低不能说明 需要保留的 Prefix KV 很少，也不能说明 CPU Pool 无用。参见 [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/stable/design/prefix_caching/)。

### 1.2 现有 KV Pool 的结构性问题

现有推理系统可将 KV Cache 分为三个层级：

| 层级 | 资源 | 特征 |
|---|---|---|
| L1 | 每个 Replica 的设备 HBM | 本地 Attention 使用，访问最快，但通常是私有缓存 |
| L2 | CPU DRAM / 共享主机内存池 | 跨实例复用能力强，但需要向设备恢复 KV |
| L3 | SSD / 远程 KV Store | 容量更大，读写代价通常更高 |

~~~mermaid
flowchart TB
    U[用户多轮会话] --> RT[Cache-aware / Load-balanced Router]
    RT --> A[Prefill Replica A]
    RT --> B[Prefill Replica B]
    RT --> C[Prefill Replica C]
    A --> HA[私有 HBM A]
    B --> HB[私有 HBM B]
    C --> HC[私有 HBM C]
    HA <--> CPU[共享 CPU KV Pool]
    HB <--> CPU
    HC <--> CPU
    CPU <--> L3[SSD / Remote Store]
~~~

当前常见 CPU Pool 架构存在以下问题。

1. **HBM 容量孤立**：某 Replica 的 KV 即使仍位于 HBM，其他 Replica 也往往不能直接复用，必须加载外部副本或重新计算。
2. **HBM 与 CPU 重复存储**：采用 Write-through 时，热 KV 同时存在于设备和主机内存；跨 Replica 请求还可能产生多份 HBM 副本。
3. **Cache Affinity 与 Load Balance 冲突**：Sticky Routing 有利于本地命中，却可能使部分 P 实例出现大量 Waiting；负载均衡将请求发往空闲实例时，又可能损失本地命中。
4. **额外传输与控制开销**：CPU Load、Save、查找、注册、DMA 和同步都可能影响 Prefill 调度。即使通算掩盖良好，仍会占用内存及传输资源。

RFC #64295 的主要诉求正是解决 L1 私有化造成的有效容量损失，进而降低 CPU 共享池的容量与读写压力。

### 1.3 KV Cache 压缩趋势：为什么仍然需要 HBM 池化？

模型 KV Cache 已不再必然随模型参数量、层数和上下文等比例增长。以 DeepSeek 系列为例，MLA、序列压缩、低精度存储、跨层 KV 共享、Sliding Window Replay 等技术显著降低了持久 KV 的存储量。

| 模型或场景 | 全局 KV / 原始 Token | 1M Token 全局 KV | 说明 |
|---|---:|---:|---|
| V4-Pro | 约 4,924 B | 4.92 GB | 根据 CSA/HCA 的共享 KV 维度及压缩率按均一 8-bit 近似；非实测配置 |
| V4.1-Flash | 890 B | 0.89 GB | [官方 FP4 设计值](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)，不含全部运行状态 |
| 自定义未来模型 | 由实际 KV Cache Group 决定 | 由架构及精度决定 | 应采用框架实际分配字节数 |

V4-Pro 的近似计算口径为 30 个 CSA 层与 31 个 HCA 层，主 KV 维度 512、CSA indexer 维度 128，压缩比分别为 4 和 128。假设两类 KV 元素均为 1 B：

~~~text
K_Pro = [30 × (512 + 128) / 4 + 31 × 512 / 128] × 1 B
      = 4,924 B/token
~~~

该近似忽略混合精度、Scale、Padding、SWA、Draft KV 及实际布局差异。V4.1-Flash 的 890 B/token 是官方理论全局 KV 设计值，PeerL1 PR 实验实际使用 FP8 main KV 和 MXFP4 indexer，不能直接视为相同字节预算。

压缩趋势对 HBM 池化产生两种方向相反但并不矛盾的影响：

- **容量扩展的边际收益下降**：在较低并发下，少量设备的本地 HBM 就可能容纳全部需要保留的 KV，继续扩大共享池不一定能提升命中。
- **HBM 替代 CPU Pool 的可行性上升**：更小的 KV 使近期会话需要复用的 KV 更容易完全驻留在设备侧。如果这些 HBM 能跨 Replica 共享，则可以减少乃至取消大容量 CPU 池。
- **跨副本共享和调度解耦仍然必要**：压缩无法自动消除 KV 所有权隔离和重复存储，也无法保证请求始终路由到拥有其 Prefix 的 Replica。
- **真实并发会持续扩大**：实际用户持续进入、退出及分支执行，Replica 扩展伴随会话数增长，即使单 Token KV 很小，也可能产生 TB 级 KV 存储需求。
- **大模型权重与运行空间挤占 HBM**：3T/10T 模型的权重、EP/TP buffer 与计算 workspace 会影响实际可用于 KV 的 HBM，不能以芯片总 HBM 估算池化容量。

因此，HBM 池化的必要性不能仅根据 KV Bytes/token 判断，应根据所需 KV 的 HBM 容量覆盖比例、缓存位置、物理副本数、通信代价和 SLA 联合分析。

### 1.4 HBM 池化与超节点的区别

HBM 池化是一种软件架构，不专属于超节点。普通 8 卡服务器已可通过 P2P/IPC 读取其他设备 HBM，普通多服务器也可通过设备直达 RDMA 实现跨实例共享。超节点提供的是更大范围的、更低成本的 Scale-up 互联机会，不会自动实现统一 Block 管理、全域 KV 去重或内存一致性。

RFC 以机柜级 Helios / NVL72 为愿景。例如 72×432 GB 约为 31.1 TB 的物理 HBM，实际 KV Budget 必须扣除模型权重及其他开销。RFC 原型和后续 vLLM PR 主要验证 8/16 GPU 等部署；未公开证明 NVL72 全域，更未证明昇腾 1024 卡全域池化的性能。

~~~mermaid
flowchart LR
    subgraph Conventional["普通多服务器"]
        A["8 卡 L1 域"] <-->|"Scale-out RDMA"| B["8 卡 L1 域"]
        A <--> C["CPU Pool"]
        B <--> C
    end
    subgraph Supernode["超节点（逻辑架构）"]
        D["近端 HBM 域 1"] <-->|"Scale-up / 分层互联"| E["近端 HBM 域 2"]
        D <--> I["全局 KV Directory"]
        E <--> I
        I --- F["CPU 冷缓存补充层"]
    end
~~~

超节点有价值的关键是：

1. 扩大低成本可访问的兼容 KV Cache Owner 数量。
2. 通过全域去重提高有效 HBM 容量，并利用不同子域负载波动下的空闲空间。
3. 减少部分跨域 RDMA 流量，改善 P→D 与远端 Prefix 恢复之间的资源竞争。
4. 对大模型提供更大的并行拓扑选择空间，使多个 P/D 计算实例能在同一高速互联域内共存。

如果超节点内只有一个 Attention KV Owner、没有跨实例复用、各域需要复用的 KV 已经全部本地命中，或跨域通信成本很高，则扩大池化域的收益可能有限。

---

## 2. P 节点 HBM 池化架构原理

### 2.1 目标架构：L1 Sharing 与分层统一缓存

以两个 Prefill Replica 为例，Replica A 已经完成某 Session 的前一轮。下一轮请求被路由到 Replica B，B 可以根据 Block Hash 发现 A 的缓存，并直接将有效 KV 恢复到自身设备 HBM。

~~~mermaid
flowchart TB
    R[负载感知 Router] --> B[Prefill Replica B / Reader]
    A[Prefill Replica A / Owner] -->|KV Events| I[Placement Index]
    B -->|Lookup - Block Hash| I
    I -->|Candidate Owners| B
    B -->|Acquire / Grant / Release| A
    AH[(Owner HBM / BlockPool)] ==>|P2P 或 RDMA| BH[(Reader HBM / BlockPool)]
    A --- AH
    B --- BH
    BH --> F[本地 Attention Forward]
    CPU[(CPU / L2 Pool)] -->|Fallback 或补充 Load| BH
~~~

需要强调，当前 PeerL1 是远端 KV Copy，而不是让 Attention Kernel 直接引用其他设备的内存地址。计算仍使用 Reader 本地的 KV Block，Reader 必须分配本地空间，远端读取完成后仍可能产生新的 HBM 副本。

真正的完整池化在 RFC 中包含五个相互独立的能力：

| 模块 | 主要职责 |
|---|---|
| Placement Discovery | 获知哪些 Owner/Tier 持有哪些 Block Hash |
| Owner Reservation | 校验缓存有效性并保护源 Block |
| Transport | 完成 HBM→HBM 安全传输 |
| Load Planning | 决定使用 Local/Peer/L2/L3 或 Recompute |
| Offload / Eviction Policy | 决定副本保留、去重、迁移和淘汰 |

这样可以复用 vLLM 的 Scheduler、KVCacheManager、BlockPool、KV Connector，而不必改变 Attention Kernel 的基本计算逻辑。

### 2.2 Placement Index：缓存位置发现

每个 KV Owner 通过现有 BlockStored、BlockRemoved、AllBlocksCleared 等 KV Events 发布缓存变化。PlacementListener 根据这些事件维护 Block Hash 与候选 Owner 的映射。

关键设计是：**Index 只提供位置提示，不承诺某 Block 一定存在，也不返回可以直接访问的物理地址。** 事件传播延迟、乱序、丢失或者 Owner 淘汰均可能导致位置过期。

Owner 才是有效物理 Block 和读权限的权威来源。Reader 根据位置提示选取候选 Owner，再通过 Acquire 获取有效 Grant。

同实例发现可以采用直接订阅。跨实例规模较大时，[PR #73573](https://github.com/vllm-project/vllm/pull/73573) 实现了可选 Index 进程：每个成员只需向 Index 发布 KV Events，Reader 从统一端点订阅并维护本地位置表。

这个实现减少了连接数量，但仍向 Reader 转发所有成员事件，整体事件复制量在全互联情况下可能随规模近似平方增长，当前实现成员数限制为 256 Rank。1024 卡场景应考虑按模型、拓扑域和 Block Hash 分区的目录，并具有局部查询、增量更新、故障恢复和全局回退能力。

### 2.3 Acquire/Grant 与安全 Block 生命周期

在 Reader 真正读取 Owner 的 HBM 前，必须保证：

- Block Hash 和 KV Group 与请求一致。
- 源 KV 已经完成所有相关写入。
- 源 Block 不会在传输期间被驱逐或重新分配。
- Owner Epoch 与请求兼容，避免进程重启后误用旧地址。
- 模型权重版本、Tokenizer、KV 精度和并行布局兼容。

最新拆分实现复用普通 BlockPool 引用计数：Owner 在 Scheduler 线程中授权读取并对 Block 执行 touch，Reader 完成传输后 Release，Owner 再通过 free_blocks 解除引用保护。

~~~mermaid
sequenceDiagram
    participant R as Reader Scheduler
    participant I as Placement Index
    participant O as Owner Scheduler
    participant T as Transport / Worker
    R->>I: Lookup block hashes
    I-->>R: Candidate Owner
    R->>O: Acquire (hashes, group, epoch)
    Note over O: 校验 Hash、完成状态及容量，Pin 源 Block
    O-->>R: Grant (有效 Block IDs / Lease)
    Note over R: 分配目标 KV Block
    R->>T: 提交 HBM→HBM Copy
    T-->>R: Copy 完成或经过验证的 Load Ready
    R->>R: 使用本地 KV 执行剩余 Prefill
    R->>O: Release
    Note over O: 解除源 Block 引用
~~~

对于 IPC，数据流在同一步骤内通过 Copy Stream 与 Model Stream 建立正确的依赖，当前实现依据已完成 Step 的水位释放引用。跨实例 RDMA 异步 Load 则需要等待数据实际 Ready 后才能执行消费它的 Forward，且在传输确认安全完成时即可解除源端引用。在任一路径上，Release 不能早于数据面完成或其他可靠的安全回收条件。

### 2.4 与 Scheduler 的异步集成

PeerL1 的早期版本在 Scheduler 线程内等待远端 Grant；当远端响应慢时，本 Rank 的其他 Running 请求也会等待。最新方案根据 Review 调整为异步控制面：

1. 新请求进入时，通过 on_new_request 发起 Lookup 和 Acquire。
2. get_num_new_matched_tokens 在 Grant 尚未返回时通知 Scheduler 跳过该请求，而不是阻塞整个 Engine。
3. 后续调度周期继续检查 Grant，若本地 Prefix、请求状态等已变化，则重新验证或规划。
4. 获得有效 Grant 并完成本地 Block 分配后，构建 Connector Metadata，提交异步 Load 或有序 IPC Copy。
5. 数据完成后进入 Forward，更新相关缓存状态，最终释放 Owner 的引用。

相关实现：[PR #73282](https://github.com/vllm-project/vllm/pull/73282)、[PR #73283](https://github.com/vllm-project/vllm/pull/73283)。

对于 AgentX 中 P 实例 Waiting 堆积问题，这种调度方式与优化 Load/Forward 掩盖互补，但不能保证一定消除空泡。远端控制面查找、Grant 等待、目标 HBM 分配以及传输资源竞争仍可能将请求延迟转移到其他阶段。

### 2.5 数据面 Transport 及失败处理

同实例 PR 使用 CUDA/HIP IPC；跨实例 [PR #73572](https://github.com/vllm-project/vllm/pull/73572) 抽象 PeerReadTransport，并提供 MoRI-IO RDMA 实现。昇腾应继承通用控制面与生命周期机制，再提供满足平台能力的 Scale-up 和 Scale-out Transport。

跨实例实现使用 30 秒 Owner Lease，Reader 使用更保守的期限；传输异常时可恢复为 Recompute。如果 RDMA 已提交但尚不能确认停止写入，则读目标 Block 不可立即释放，否则迟到的 DMA 可能覆盖下一请求的 KV。当前 PR 对这类 Block 采取 Quarantine，直到 Transport 确认真正 Drain，必要时延迟到进程退出。

RFC 评论还讨论了 Generation Number 校验方案。Generation 可用于确认读期间物理 slot 未发生换代，但不能替代设备写入完成、取消和内存复用的严格顺序控制。

### 2.6 HBM 与 CPU 联合规划：从 Sharing 到真正 Pooling

RFC 提议按照 Block 选择不同存储来源：

~~~text
本地 HBM 已命中的 Prefix
    → 近端 Peer HBM
    → 远端 Peer HBM
    → CPU/L2/L3
    → 必要的 Recompute
~~~

实际需要基于 Prefix 连续性及每个 KV Group 的有效范围选择加载计划，而非任意离散 Block。截止本文日期，拆分 PeerL1 PR 主要选择一个能够提供最长有效 Prefix 的 Owner；尚未完整支持同时从多个 Peer 和 CPU Connector 按 Block 聚合恢复。

此外需要将淘汰策略从本地 LRU 扩展为 Replica-aware Eviction。在保持一致性和计算正确性的前提下：

- 优先驱逐已有其他可访问副本的非活跃 Block。
- 对无 CPU 副本的最后一个 HBM 副本，在淘汰前选择 Offload 或允许后续重算。
- 将 Write-through 逐步扩展到 Last-copy Offload / Exclusive Cache。
- 防止多个 Owner 同时淘汰最后副本产生竞态；位置提示可用于最佳努力的淘汰排序，但若需要保证持久性，就应引入更严格的迁移和提交协议。

| 存储策略 | HBM | CPU | 主要特征 |
|---|---|---|---|
| Write-through | 热缓存 | 热缓存重复副本 | 简单可靠，CPU 写入和容量开销较大 |
| Best-effort Tiering | 热缓存 | 选择性缓存 | 根据复用价值与容量动态平衡 |
| Last-copy Offload | 热缓存 | HBM 中不存在的有效块 | 更高有效容量，需处理跨 Owner 竞态和失败 |
| HBM-only | 主要需保留的 KV | 不设 KV Pool | 适用于 HBM 覆盖足够、允许未命中重算的场景 |

上述完整联合规划和全局去重是 RFC 的长期设计目标，并非当前拆分 PR 已经全部具备的能力。

### 2.7 RFC 的 Prefill HBM Sharing 实验

RFC 原型在 MI355X、DeepSeek-V4-Pro、PD 分离、P 节点 8 个 Replica、Concurrency 384、AgentX 一小时条件下测试。

| 指标 | Sticky + L2 1.5 TB | LB + L2 1.5 TB | LB + L2 1.0 TB | LB + L1 Sharing + L2 1.0 TB |
|---|---:|---:|---:|---:|
| Input Throughput (M tok/s) | 1.190 | 1.221 | 1.144 | 1.241 |
| TTFT mean (s) | 16.1 | 13.6 | 17.2 | 15.1 |
| TTFT P50 (s) | 9.37 | 9.02 | 10.96 | 10.49 |
| TTFT P90 (s) | 34.6 | 26.7 | 36.5 | 29.9 |
| TTFT P99 (s) | 99.8 | 75.6 | 100.4 | 83.0 |

公开实验说明：

- L2 同为 1.5 TB 时，LB 相对于 Sticky 的尾部 TTFT 改善明显，说明缓存亲和性不能替代负载均衡。
- L2 从 1.5 TB 降到 1 TB 后，吞吐下降约 6.3%，P50 增加约 21.5%，表明该配置存在实际缓存容量压力。
- 相同 1 TB L2 下开启 L1 Sharing，吞吐增加 8.5%，约 29% Prompt Tokens 来自 Peer GPU。
- 与 1.5 TB L2 基线相比，1 TB + HBM Sharing 的吞吐增加 1.6%，节省 500 GB CPU Pool，但 TTFT P50 高 16.3%。**主收益在于容量替代，而不是绝对时延必然更优。**

后续 [PR #68821](https://github.com/vllm-project/vllm/pull/68821) 在双 V4.1-Flash 实例（各 DP8+EP）、Concurrency 512 的结果如下：

| 方案 | CPU KV Pool | Input Throughput | TTFT P50/P99 |
|---|---:|---:|---:|
| PeerL1 + Round-robin | 0 | 2.81M tok/s | 2.40 / 17.57 s |
| UMBP + Round-robin | 每节点 896 GiB | 2.77M tok/s | 3.15 / 16.13 s |
| UMBP + Sticky | 每节点 896 GiB | 2.89M tok/s | 1.79 / 16.21 s |

该结果说明在此负载与模型下，不配置 CPU KV Pool 也可以得到与大容量 CPU 池接近的吞吐，但尾部 TTFT 和优良 Sticky Routing 仍可能更有优势。实验使用的是早期 PR 版本，不是已合入主线的生产配置。

---

## 3. D Lending 的架构原理

### 3.1 D 节点为什么可以参与 HBM 池化？

PD 分离下，P 主要负责上下文 Prefill，D 负责自回归 Decode。P 完成请求 Prefill 后，完整或有效范围内的 KV 传输给 D，D 在生成过程中产生新增 KV。

对 AgentX 多轮会话而言，下轮 P 请求不仅可能复用前一次 P 保存的 Prompt KV，也可能复用已在 D 中产生或保留的会话 KV（需满足 Hash 与实际输入一致、缓存布局兼容、有效位置完整等条件）。

如果 D 自身负载较低，大量可淘汰 Prefix KV 可以成为共享 HBM 的重要组成部分，不必将其全部复制到 CPU。D Lending 的核心是让 P 能访问 D 中有效的历史缓存，同时保障 D 的实时 Decode SLA。

~~~mermaid
flowchart LR
    A["Session 第 n 轮 Prefill"] --> PH[ P HBM ]
    PH ==>|P→D KV Transfer| DH[ D HBM ]
    DH --> DE[Decode n 轮]
    DE --> HOLD[保留可复用 Prompt/Output KV]
    HOLD --> IDX[Placement Index]
    NEXT["Session 第 n+1 轮路由至 P"] --> P2[Prefill Reader]
    P2 -->|Lookup / Acquire| IDX
    HOLD ==>|D→P Peer Read| P2
    P2 --> FORWARD[执行新增 Context]
~~~

需要区分两种 Lending 形式：

- **RFC 理想形态**：D 将闲置 HBM 动态作为额外 L1 共享容量，可缓存其他 Replica 的热 KV。
- **当前参考代码形态**：主要发布 D 自己通过 PD Transfer 和 Decode 得到的有效 Prefix Cache，允许 P 读取，并在 D 侧增加淘汰排序和 Admission Gate。并未实现任意 P 请求都能主动将 KV 写入 D 的统一远端内存分配器。

### 3.2 Decode 负载优先：容量控制模型

D 节点的可借用容量必须建立在 Active Decode 得到保障的基础上：

~~~text
M_D_lend(t) = max(0, M_D_KV - M_D_active(t) - M_D_reserve) × eta_D

0 ≤ eta_D ≤ 1
~~~

其中：

- `M_D_KV`：D 实际 KV Budget，扣除权重、workspace 等之后。
- `M_D_active(t)`：当前运行请求占用的 KV。
- `M_D_reserve`：新 Decode 请求、并发突增与传输保护的安全容量；不重复计入 Active KV。
- `eta_D`：可共享空闲容量的比例，随负载动态变化。所有容量项使用同一单位。

Lending 不能将正在使用的源 Block 直接回收。即使 D 出现计算压力，也必须先停止接受新的 Acquire，再等待已发放的 Grant 安全完成或失效，然后才能回收相关空间。

### 3.3 D Lending 的三个主要控制机制

完整参考 [PR #68821](https://github.com/vllm-project/vllm/pull/68821) 中提出了如下机制。

| 机制 | 作用 |
|---|---|
| DecodeCacheOrder | 当 D 存在 HBM 压力时，优先淘汰在 P 仍有副本的非活跃 KV，尽量保留 D 特有 KV |
| Protected Cap | 限制 Peer Read Pin 住的物理 Block 数量，避免 P 读请求耗尽 D 可调度空间 |
| Admission Gate | 根据 Free Block、Running Request、Waiting Request 等资源压力判断是否允许新的 Peer Read |

D 处于 Lending Role 时可以只向 P 提供缓存，不必在自身 Decode 调度路径发起外部 Prefix Acquire，避免给关键 Decode 路径增加新的控制面等待。

对于 DeepSeek-V4 之类的 Hybrid KV Cache / SWA 场景，还需要在 P→D Transfer 保留未来 Prefix Replay 所需窗口尾部。参考实现的 MoRIIO READ mode 增加 pd_replay_retention，确保 D 可以获得并保留适合后续复用的 Prompt KV。它依赖兼容的 Cache Group、Block Size、滑窗、Hash Lookahead 与 PD 元数据。

### 3.4 Decode HBM Lending 实验分析

RFC 在 V4-Pro 原型中进一步对比 D Lending。

| 指标 | 纯 L2 1.5 TB | L1 + L2 0.5 TB | L1 + D Lending + L2 0.5 TB | L1 + D Lending + L2 0.25 TB |
|---|---:|---:|---:|---:|
| Input Throughput (M tok/s) | 1.221 | 1.164 | 1.257 | 1.239 |
| TTFT P50 (s) | 9.02 | 12.33 | 9.51 | 9.62 |
| TTFT P99 (s) | 75.6 | 108.7 | 82.2 | 89.2 |
| 总缓存命中率 | 96.23% | 95.74% | 96.20% | 96.16% |
| Peer P HBM 命中 | — | 28.9% | 28.4% | 28.2% |
| D HBM 命中 | — | — | 4.6% | 4.8% |
| CPU DRAM 命中 | 32.1% | 4.3% | 0.08% | 0.04% |
| D 借用 HBM (稳态) | — | — | 0.62 TB | 0.61 TB |

主要结论：

- 相同 0.5 TB L2 下，D Lending 将 Input Throughput 提升 8.0%，TTFT P50 降低 22.9%。
- 总命中率仅增加 0.46 个百分点，但未命中比例由 4.26% 降至 3.80%，相对降低 10.8%。
- D Lending 的核心收益是将几乎全部残余 CPU 流量替换为 D HBM 读取；相比纯 L2 1.5 TB，0.25 TB 混合方案可减少 1.25 TB CPU Pool，吞吐仍高 1.5%，但尾部时延更高。
- RFC 作者补充说明 D Lending 时 Output Throughput 增加 6.6%，ITL P50 增加 3.5%；测试中 D 未遇到明显 HBM 不足，仍需 Decode-heavy 场景验证。[作者评论](https://github.com/vllm-project/vllm/issues/64295#issuecomment-6942749750)

后续 [PR #68821](https://github.com/vllm-project/vllm/pull/68821) 在 V4-Pro 的 1P1D、Concurrency 384、开启 Sliding Window Replay 条件下进一步报告：

| 方案 | CPU KV Pool | Input Throughput | TTFT P50 / P95 | Cache Hit Rate |
|---|---:|---:|---:|---:|
| PeerL1 + Decode Lending | 0 | 550.6K tok/s | 4.28 / 17.37 s | 94.9% |
| UMBP | 1,400 GiB | 543.6K tok/s | 4.11 / 15.07 s | 95.9% |

该结果证明特定负载下 V4-Pro 也有机会完全依赖 HBM，但带来的主要收益是省去 1,400 GiB CPU KV Pool 并维持接近吞吐，不是 TTFT 全面改善。此实验与早期 RFC 原型的绝对 throughput 不可直接横向比较。

### 3.5 对 ITL 的风险与超节点的价值

P Lending Load 可能与 D 的 Attention HBM 访问、EP/TP 通信以及 P→D 正常交接竞争资源。超节点可将更大范围的 D HBM 放入低成本共享域，但并不自动解决资源竞争。

应在 D 侧实施清晰的优先级：本地 Decode > 原有 P→D 关键交接 > 低优先级共享读取，并结合速率限制、Copy Stream/硬件通道支持、D 侧 Admission Gate、负载水位和 ITL 反馈限制借出。

RFC 作者另外报告 2P1D、两 P 节点跨 RDMA Sharing 相比仅同节点共享，吞吐 +21.3%、TTFT P50 -54.8%、ITL P50 +16.0%。这表明共享域扩大可能明显改善 Prefill，但也存在 Decode 干扰的代价；单次对照并不能证明 ITL 变化完全由网络竞争造成。

---

## 4. 当前 3T 模型的 HBM 池化使用分析及未来 10T 探讨

### 4.1 分析目标与公平比较基线

这一章回答三个实际问题：

1. 3T/10T 模型加载权重后，128 卡或 1024 卡还有多少 HBM 可以存 KV Cache？
2. 给定同时提供服务的用户会话数量，需要保留多少 KV Cache，现有 HBM 能否全部存下？
3. 如果部分实例的 HBM 已满、部分实例还有闲置空间，1024 卡超节点能否通过共享闲置 HBM，减少 CPU 内存配置需求？

采用类似 AgentX 的长上下文、多轮复用、Subagent 分支的请求模式，但假设真实服务的用户数可以随完整模型 Replica 数量增长，而不是将原始数据集的 393 个会话固定不变地放大硬件规模。

比较相同总卡数下的两种架构：

- 方案 A：8 个独立的 128 卡高速域，共 1024 卡。各域优先使用本域 HBM；如果容量不足，使用 CPU Pool，或通过额外的跨域 RDMA Sharing 解决。
- 方案 B：一个 1024 卡超节点，使用分层全域 HBM Sharing，优先使用近端 HBM，同时允许借用其他域的闲置 HBM。

这里的 128/1024 指可参与高速互联的设备数，不等同于模型 Replica 的卡数。对同一个模型进行 A/B 比较时，必须保持权重、并行配置、用户负载、KV 格式和 SLA 一致。模型之间的对比则主要用于展示权重规模和部署方式对缓存容量的影响。全域可访问性、数据传输带宽与 KV Layout 兼容性仍需实测；不假设 1024 卡之间的访问无成本。

### 4.2 模型权重占用后，实际还有多少 HBM 可以存 KV？

先算设备端**可用于 KV Cache 的物理 HBM 容量**（原文 KV Budget）。它不是模型或用户当前实际使用的 KV 量，而是扣除模型权重和运行开销后，可分配给 KV 的空间上限。

以下以十进制 GB/TB 为单位，假设模型权重均匀分布在一个完整 Replica 的 G 张卡上：

~~~text
模型总权重 (B) = 模型参数量 × 平均权重字节数 × 权重额外开销系数

单卡权重 (GB) = 模型总权重 (B) / G / 10^9

单卡可用于 KV 的 HBM (GB)
  = 单卡物理 HBM × 可用比例 - 单卡运行空间 - 单卡权重

一个 128 卡域可用于 KV 的 HBM (TB)
  = 单卡可用于 KV 的 HBM (GB) × 128 / 1000
~~~

如果扣除权重和运行空间后结果不大于零，则当前配置无法提供可用的 KV 缓存空间；计算 KV 容量时取零，但不能因此认为该配置可以正常部署。

| 建模参数 | 假设值 |
|---|---:|
| 单卡物理 HBM | 128 GB |
| 允许使用的 HBM 比例 | 90% |
| 单卡运行空间（激活、通信 Buffer 等） | 20 GB |
| 平均权重存储字节数 | 0.6 B/parameter |
| 权重额外开销系数 | 1.1 |
| 3T 模型总权重 | 1.98 TB |
| 10T 模型总权重 | 6.60 TB |

以 3T 模型用 32 卡、10T 模型用 128 卡部署为例，逐项计算：

| 单卡容量拆解 | 3T（32 卡/Replica） | 10T（128 卡/Replica） |
|---|---:|---:|
| 单卡物理 HBM | 128 GB | 128 GB |
| 允许使用的 HBM（90%） | 115.2 GB | 115.2 GB |
| 减去运行空间 | 20 GB | 20 GB |
| 减去单卡权重 | 61.875 GB | 51.5625 GB |
| **最终可用于存放 KV 的 HBM** | **33.325 GB** | **43.6375 GB** |
| **128 卡合计** | **4.266 TB** | **5.586 TB** |

可以看到，这个例子中 10T 的单卡 KV 空间反而更大。原因不是 10T 模型的 KV Cache 天然更省，而是参数量扩大约 3.33 倍，部署卡数扩大 4 倍，单卡承担的权重减少了。

若改变每个 Replica 的部署卡数，结果也会改变：

| 模型 | 完整 Replica 卡数 G | 单卡可用于 KV 的 HBM | 128 卡内完整 Replica 数 | 1024 卡内完整 Replica 数 |
|---|---:|---:|---:|---:|
| 3T | 32 | 33.3 GB | 4 | 32 |
| 3T | 64 | 64.3 GB | 2 | 16 |
| 10T | 64 | 不足以部署 | — | — |
| 10T | 128 | 43.6 GB | 1 | 8 |
| 10T | 256 | 69.4 GB | 无法在单域内部署 | 4 |

0.6 B/parameter、权重均匀分布和运行空间均为理论假设，实际 EP/TP 分片及权重复制、Dense 参数、Engram、通信 Buffer、激活以及 KV Group 分配粒度都可能改变可用容量。完整 Replica 内也可能存在多个独立 Attention KV Owner，不能把完整模型实例数等同于 KV Owner 数。

未来若 10T 权重使用 1.0 B/parameter、额外系数 1.1，则总权重约 11 TB；128 卡扣除运行空间后共约 12.186 TB，留给 KV 的空间仅约 1.186 TB。若按 BF16 估算，权重约 22 TB，则无法在本示例的单 128 卡域部署。这一部分体现的是大模型部署能力，而非 HBM 池化本身的收益。

### 4.3 真实多轮用户到底需要保留多少 KV Cache？

#### 4.3.1 先算一个用户会话的 KV 容量

多轮对话的历史输入具有共同前缀。假设一个用户进行 5 轮交互，输入长度分别为 100K、120K、140K、160K、180K tokens，且每轮都只在前一轮有效前缀后追加新内容。

| 轮次 | 当轮完整输入长度 | 可复用的历史 KV 对应 Token | 新增 KV 对应 Token | 累计需保留的唯一 Token |
|---|---:|---:|---:|---:|
| 第 1 轮 | 100K | 0 | 100K | 100K |
| 第 2 轮 | 120K | 100K | 20K | 120K |
| 第 3 轮 | 140K | 120K | 20K | 140K |
| 第 4 轮 | 160K | 140K | 20K | 160K |
| 第 5 轮 | 180K | 160K | 20K | 180K |

累计输入量是 700K tokens，但并不需要存储 700K tokens 对应的 KV。只要历史前缀仍保留并可复用，同一份历史 KV 不必重复存储，最终只需保留 180K tokens 对应的唯一 KV。若上下文裁剪、重写或子 Agent 分支产生不同的 Block，则另外保留仍有复用价值的非重复部分。

假设每个原始 Token 在完整模型的所有 KV Cache Group 中合计对应 5,000 字节（尚未计入物理复制）：

~~~text
单个会话主路径所需 KV = 219,000 tokens × 5,000 B/token
                       = 1.095 GB

额外分支和历史 KV       = 1.095 GB × 50%
                       = 0.5475 GB

单个会话合计需保留 KV   = 1.095 + 0.5475
                       = 1.6425 GB
~~~

219K 来自 AgentX 的平均请求输入长度（约 218.9K），这里仅作为平均会话当前保留上下文长度的建模假设，两者在真实服务中并不等价。50% 是假设分支和历史缓存去重后仍需增加的存储量，不是 AgentX 已测得的分支容量比例，也不能由 Subagent 请求数占比直接推导。

这里的“需要保留”指：系统希望在指定缓存保留策略下，留住这些 KV 以供当前请求执行或后续轮次复用。既包括正在推理的会话，也可以包括正在等待工具返回、等待下一轮输入而暂时未执行的会话。它不是每一时刻正在执行 Forward 的 batch 请求数，也不是把所有历史请求都永久保存。

#### 4.3.2 从一个会话扩展到整个服务

定义：

- N：总设备数；G：部署一个完整模型 Replica 的设备数。
- R = floor(N / G)：能够部署的完整 Replica 数（本模型只统计完整部署的设备）。
- C_R：每个 Replica 同时需要保留 KV 的用户会话数。
- L：每个会话平均主路径上下文 Token 数。
- K：每个原始 Token 的全模型 KV 字节数，不含物理副本。
- F：去重后的分支及历史扩展系数，例如额外 50% 时 F = 1.5。

~~~text
一个 Replica 需保留的 KV 数据量（每份 KV 只数一次）
  = C_R × L × K × F

整个服务需保留的 KV 数据量（每份 KV 只数一次）
  = floor(N / G) × C_R × L × K × F
  = KV_need
~~~

容量按 B 计算，再除以 10^9 或 10^12 转为十进制 GB/TB。该简化公式假设不同用户的 KV 基本独立；跨会话共享系统 Prompt 时，应在相同模型和安全隔离范围内进一步扣除共享 Block，不能重复计数。更准确的方法是从时间点上的活跃会话、暂停会话及尚未过期的历史缓存出发，以 Block Hash 去重，直接合计仍需保留的 Block 字节数；若已计算了这些 Block，就不应再次乘 F。

AgentX 全量 216.35 亿输入 Token 是整个 Trace 的累计访问量，不能直接乘 KV 字节数作为某一时刻所需存储量。真实容量还取决于会话到达速率、生命周期、轮间间隔、上下文增长/裁剪、分支存活时长及缓存淘汰策略。

#### 4.3.3 为什么有 4 TB 物理 HBM，却可能放不下 3 TB 的 KV？

必须区分**需要存的数据量**、**实际占用的物理 HBM**和**可存入的上限**。假设一份完整会话 KV 为 1.6425 GB，且某种并行配置要求所有数据在两张设备上各存一份，那么该会话实际占用 3.285 GB 的物理 HBM。

~~~text
需要保留的唯一 KV：1.6425 GB

卡 A：1.6425 GB（副本 1）
卡 B：1.6425 GB（副本 2）

实际物理 HBM 占用：3.285 GB
~~~

两份内容相同，因此对用户而言仍然只保留了一份 1.6425 GB 的历史数据。这里用 r_layout 表示由 KV 并行布局导致的物理容量倍数，r_dup 表示额外的跨 Owner 缓存副本倍数（不重复计算已经计入布局的副本）。完全分片时 r_layout 可为 1；例如 MLA 等场景若某个 KV Group 在 TP4 四卡内完全复制，该 Group 的 r_layout 为 4；PP 按层划分本身通常不引入同样的复制。复杂 Hybrid KV/PCP/DCP 应逐组计算，不能直接假定所有层都复制。

~~~text
物理 HBM 容量需求
  = KV_need × r_layout × r_dup

可用于 KV 的物理 HBM 总容量
  = R × G × 单卡可用于 KV 的 HBM

HBM 最多能保存多少不重复的 KV（按一份计算）
  = 可用于 KV 的物理 HBM 总容量 / (r_layout × r_dup)
  = H_unique

理想独占 CPU Pool 最少需要补充的 KV 容量
  = max(KV_need - H_unique, 0)
~~~

H_unique 就是原文所称“有效 HBM”，并不是另一种不同的硬件容量，而是把物理 HBM 按实际存储副本数折算成能够保存的唯一 KV 数据量。也可以完全从物理占用角度判断：若所有 KV 都驻留 HBM，所需的物理容量是否超过可用 HBM 总容量。

CPU 补充容量的公式仅适用于理想的独占分层缓存：CPU 可以按一份逻辑数据存放 HBM 无法容纳的 KV，且可将其恢复到正确的并行布局。若 CPU Store 本身保留各 Rank 的重复副本、采用 Write-through、需要副本容错或存在额外空间开销，实际 CPU 内存会更大。所有执行中不可淘汰的 KV 仍必须满足本地 Attention 的布局和容量要求；远端缓存池不能直接代替这部分本地空间。以上模型还假设 HBM 可用空间可被有效共享，因此是理想容量估算，不是实际分配器利用率或命中率。

### 4.4 并发随 Replica 增长，单纯扩大到 1024 卡能否获得容量优势？

先考虑同一个模型，且每个 Replica 的用户会话数和部署方案保持不变。

例如 3T 模型用 32 卡部署一个 Replica，每个 Replica 负责保留 384 个会话的 KV：

- 128 卡可以部署 4 个 Replica，需要保留 1,536 个会话的 KV。
- 1024 卡可以部署 32 个 Replica，需要保留 12,288 个会话的 KV。
- 可用于 KV 的 HBM 和需要保留的 KV 数据量都会扩大 8 倍。

~~~text
HBM 可容纳的唯一 KV / 用户需要保留的唯一 KV
  = (G × 单卡可用于 KV 的 HBM)
    / (C_R × L × K × F × r_layout × r_dup)
~~~

完整 Replica 数 R 在分子、分母中抵消。因此在每个 Replica 保留会话数不变且流量、容量完全均匀时，1024 卡的容量覆盖比例不会自动高于 128 卡。比例大于 1 时表示存在容量余量，实际容量覆盖率最多为 100%；它不是实际 Cache Hit Rate。

扩大共享范围的额外收益主要来自：

1. 一个域里的用户上下文更长或会话更多时，可借用另一个域的闲置 HBM。
2. 请求可以调度至更多空闲的 P/D 实例，不必严格绑定到原始缓存所在实例。
3. 允许跨实例读取并减少不必要的 KV 副本，使已有 HBM 保存更多唯一数据。
4. 更灵活的 P/D 共置和 D Lending，使 Decode 的闲置空间可用于后续 Prefill 复用。
5. 更快的跨域数据读取和更统一的淘汰/Offload 策略，有机会降低 CPU 依赖。

### 4.5 128 卡域与 1024 卡超节点：容量逐步算例

#### 4.5.1 两个模型在相同用户规模下需要多少 KV？

采用 4.3 的示例参数：5,000 B/token、219K 主路径上下文、额外 50% 的非重复分支与历史 KV。所以每个会话需保留 1.6425 GB 的唯一 KV。为控制变量，令每张卡对应 12 个需保留 KV 的会话；每 128 卡域有 1,536 个会话。

注意：12 是容量测算假设，不是每张卡实际并行执行 12 个请求。10T 模型能否在 128 卡 Replica 实现同样的用户服务能力，需要以真实 TTFT、ITL、SLA Goodput 和计算/通信性能验证。

~~~text
128 卡域需要保存的唯一 KV
  = 1,536 × 1.6425 GB = 2.52288 TB

1024 卡域需要保存的唯一 KV
  = 12,288 × 1.6425 GB = 20.18304 TB
~~~

| 指标 | 3T（32 卡/Replica） | 10T（128 卡/Replica） |
|---|---:|---:|
| 每 128 卡域完整 Replica 数 | 4 | 1 |
| 每 Replica 需保留 KV 的会话数（假设） | 384 | 1,536 |
| 每 128 卡域需保留 KV 的会话数 | 1,536 | 1,536 |
| 1024 卡需保留 KV 的会话数 | 12,288 | 12,288 |
| 单个会话需保留的唯一 KV | 1.6425 GB | 1.6425 GB |
| 每 128 卡域需保留的 KV（每份只数一次） | 2.523 TB | 2.523 TB |
| 1024 卡需保留的 KV（每份只数一次） | 20.183 TB | 20.183 TB |

这里刻意让两种模型的 K、L 和用户规模均相同，是为了单独比较模型权重与并行部署对缓存容量的影响，不意味着未来 10T 模型实际一定是 5 KB/token，也不意味着两种模型都具有相同的用户服务能力。

#### 4.5.2 HBM 能否存下这些用户的 KV？

为了演示复制影响，假设每份 KV 在 HBM 中平均需要两个物理副本（布局复制 2×，额外 Owner 复制 1×）。以下比较的每一行都按同一个 128 卡域计算。

| 指标 | 3T（32 卡/Replica） | 10T（128 卡/Replica） |
|---|---:|---:|
| 用户需要保留的唯一 KV（A） | 2.523 TB | 2.523 TB |
| 若全部驻留 HBM，需占用的物理 HBM（A × 2） | 5.046 TB | 5.046 TB |
| 权重及运行空间扣除后，能用于 KV 的物理 HBM（B） | 4.266 TB | 5.586 TB |
| **这些 HBM 最多能存的唯一 KV（B / 2）** | **2.133 TB** | **2.793 TB** |
| **尚无法存入 HBM 的唯一 KV（CPU 理想补充量）** | **0.390 TB** | **0 TB** |
| HBM 中额外可容纳的唯一 KV | 0 TB | 0.270 TB |

3T：需要保留 2.523 TB 的唯一 KV，但 4.266 TB 的物理 HBM 在两份复制条件下只能放入 2.133 TB，因此约 0.390 TB 的唯一数据需要由 CPU 兜底。若强制全部放入 HBM，则物理 HBM 缺口约为 0.780 TB。

10T：需要保留的数据量同样为 2.523 TB，但可用于 KV 的物理 HBM 为 5.586 TB，相当于可容纳 2.793 TB 的唯一 KV，因此理论上可以全部存下，还有约 0.270 TB 的唯一 KV 容量余量（约 0.540 TB 物理 HBM）。

**2× 复制不是 RFC 测试结论，也不是 3T/10T 的必然布局。** 如果实际软硬件技术能避免该复制，容量诉求会显著下降。对同样 1,536 个会话改变复制系数：

| 每份唯一 KV 对应的物理容量倍数 | 3T 可存的唯一 KV | 3T CPU 理想补充量 | 10T 可存的唯一 KV | 10T CPU 理想补充量 |
|---|---:|---:|---:|---:|
| 1×（无复制） | 4.266 TB | 0 TB | 5.586 TB | 0 TB |
| 2× | 2.133 TB | 0.390 TB | 2.793 TB | 0 TB |
| 4× | 1.066 TB | 1.456 TB | 1.396 TB | 1.126 TB |

这一结果说明，扩展池化域之前，应先按真实 KV Group、TP/PCP/DCP 等布局推导每个 Token 实际占用多少 HBM。减少布局复制与扩大池化范围是两种不同且可叠加的优化；HBM 池化本身不自动消除 Attention 要求的物理副本。

#### 4.5.3 真实用户分布不均匀时，1024 卡能节约多少 CPU 内存？

前面假设每个 128 卡域所需保存的数据均为 2.523 TB。实际用户的会话长度、数量、分支数及历史保存时长不断变化，可能出现一些域的 HBM 已经不足，而另一些域仍有空闲 HBM。

假设总并发及总 KV 需求不变，但八个域各自需要保存的 KV 为平均值的 0.60、0.75、0.85、0.95、1.05、1.15、1.25、1.40 倍。这是为了展示容量互补机制而构造的分布，不是 AgentX 实测的八域负载。

沿用 2× 布局复制，3T 每域最多存 2.133 TB 的唯一 KV，10T 每域最多存 2.793 TB。下表中所有缺口及闲置均按唯一 KV 容量计算，单位 TB：

| 128 卡域 | 需保留的唯一 KV | 3T 未存入 HBM | 3T 闲置（可再存入） | 10T 未存入 HBM | 10T 闲置（可再存入） |
|---|---:|---:|---:|---:|---:|
| 域 1 | 1.514 | 0 | 0.619 | 0 | 1.279 |
| 域 2 | 1.892 | 0 | 0.241 | 0 | 0.901 |
| 域 3 | 2.144 | 0.012 | 0 | 0 | 0.648 |
| 域 4 | 2.397 | 0.264 | 0 | 0 | 0.396 |
| 域 5 | 2.649 | 0.516 | 0 | 0 | 0.144 |
| 域 6 | 2.901 | 0.769 | 0 | 0.109 | 0 |
| 域 7 | 3.154 | 1.021 | 0 | 0.361 | 0 |
| 域 8 | 3.532 | 1.399 | 0 | 0.739 | 0 |

以 10T 的域 8 为例：该域需要保存 3.532 TB 的唯一 KV，但只能保存约 2.793 TB，有约 0.739 TB 装不下；然而域 1 还有约 1.279 TB 的容量余量。如果所有域互不共享，则域 8 必须将这部分 KV 转入 CPU 或淘汰后重新计算；如果可以跨域共享，域 1 就有机会替域 8 保存这些允许从远端读取的缓存数据。

计算整个 1024 卡集群的 CPU 需求：

~~~text
8 个独立 128 卡域：
  CPU 理想补充量 = 各域 max(需保留 KV - 本域可存 KV, 0) 之和

1024 卡理想全域共享：
  CPU 理想补充量 = max(八域需保留 KV 总量 - 八域可存 KV 总量, 0)
~~~

| 指标（1024 卡合计，按唯一 KV 计算） | 3T | 10T |
|---|---:|---:|
| 总共需要保留的 KV | 20.183 TB | 20.183 TB |
| 所有 HBM 合计可保存的 KV | 17.062 TB | 22.342 TB |
| 8×128 卡独立域：CPU 理想补充量 | 3.980 TB | 1.209 TB |
| 1024 卡理想全域共享：CPU 理想补充量 | 3.121 TB | 0 TB |
| **共享闲置 HBM 所减少的 CPU 容量** | **0.860 TB** | **1.209 TB** |

表格用未四舍五入的参数计算，展示时保留三位小数。这个例子里：

- 3T：整个集群 HBM 容量仍不足以存下所有需保留的 KV，因此即使实现全域共享，仍需约 3.121 TB CPU 补充，但可以通过利用原本闲置的 HBM 节省约 0.860 TB CPU。
- 10T：整个集群 HBM 的总容量已经足够，只是部分域容量不足、其他域有闲置空间。理想全域共享可以将约 1.209 TB CPU 缺口降为零。

这就是在总卡数、总并发及总物理 HBM 相同的前提下，1024 卡共享域的容量互补价值。但若所有域的容量和负载本来就完全均匀，或 8×128 卡也能通过 RDMA 实现等效的跨域 HBM 共享，增量容量收益会减少乃至消失。实际仍必须保留正在执行请求的本地 KV，兼顾传输带宽、安全水位、故障容错、ITL 与读写路径；CPU 实际配置不能直接等同于表中的理想补充量。

从统计角度看，这种容量互补依赖各域的需求是否同时上涨。在每个域平均需保留的 KV 容量和方差相同、不同域之间两两相关系数均为 rho 的假设下，m 个域汇总后的相对波动（CV，标准差/均值）为：

~~~text
CV_pool = CV_local × sqrt((1 + (m - 1) × rho) / m)
~~~

例如 8 个域各自 KV 容量波动 CV 为 30%，互相不相关时汇总 CV 约 10.6%；当 rho = 0.5 时为 22.5%；完全同向波动时没有统计复用收益。这说明不同域的业务负载波动越不相关，共享闲置 HBM 的潜在收益越大，但真实重尾请求、租户隔离及时间相关性需要用 Trace 回放验证，不能直接将这一统计模型作为容量保证。

### 4.6 3T 模型场景分析

如果 3T 模型可在 32～64 卡完成部署，128 卡域可包含多个完整 Replica，已经能够进行相当规模的 P 节点并行和 Peer HBM Sharing。部分配置还可以在同一个 128 卡域内满足 PD 分离。

因此 3T 更需要研究：

- 128 卡 HBM Sharing 是否已经达到目标 KV 容量覆盖率。
- 128 域之间是否存在显著负载不均衡与重复 KV。
- 1024 卡域扩大后，跨域 Peer Load 是否能被 Forward 掩盖。
- 更大共享池是否能降低 CPU DRAM 的配置，而不仅提高总吞吐。
- 同时面对 EP、TP、PD Transfer 和共享读取时是否保持 SLA。

对于具备高压缩 KV 的 3T 模型，如果 128 卡已覆盖实际热数据，并且会话亲和性和负载均衡策略足够好，1024 卡全域共享的额外收益可能有限。可以先建设 128 卡以内的局部 HBM Pool，再提供跨域目录和按需借用。

### 4.7 10T 模型场景探讨

10T 模型可能通过更多 MoE Experts 扩张，也可能增加 Attention 层与维度，KV/token 不一定随参数量增加。未来高压缩模型甚至可能在权重规模扩大时降低 KV/token。

从系统部署看，如果一个 P 或 D Replica 就需要 128 卡，那么 128 卡域无法同时部署完整 P+D：

~~~mermaid
flowchart TB
    subgraph S128["128 卡独立域"]
        P128["完整 P : 128 卡"]
    end
    subgraph D128["另外 128 卡独立域"]
        D128N["完整 D : 128 卡"]
    end
    P128 <-->|"跨域 P→D / D→P"| D128N
    subgraph S1024["1024 卡域"]
        P1["P1 : 128"] --- I["分层 HBM Pool"]
        P2["P2 : 128"] --- I
        PN["其他 P"] --- I
        D1["D1 : 128"] --- I
        D2["D2 : 128"] --- I
        DN["其他 D"] --- I
    end
~~~

1024 卡可在同一高速互联域内放入多个 P/D 实例，实现 P→P Prefix Sharing、P→D KV Transfer 和 D→P Lending 的统一规划。对于需要 256 卡或更大的模型部署，128 卡域甚至无法独立运行完整 Replica，1024 卡的部署优势更突出。

即使 KV 高度压缩，真实用户并发也可能因服务规模增长而达到数千或数万。以 8,192 用户会话、219K 平均上下文、50% 分支及历史 KV 扩展为例：

| 单 Token 全局 KV 字节数 | 需要保留的唯一 KV 容量 |
|---|---:|
| 890 B | 2.395 TB |
| 5,000 B | 13.455 TB |
| 16,000 B | 43.057 TB |

上述逻辑字节数未乘布局复制或物理副本系数。大模型、长上下文、高并发形成的存储需求既取决于 KV 压缩，也取决于权重实际驻留空间及可访问的 Owner 范围。

因此 10T 场景下 1024 卡的主要潜在价值是：更大的模型部署自由度、P/D 共置与容量互补、更低成本的跨实例 KV 共享，以及以 HBM 为主的热缓存层。对于小 KV、足够空闲 HBM 的模型，可以将目标设为减少或取消 CPU KV Pool，而非仅仅追求更大缓存容量。

### 4.8 超节点分层池化与通信约束

不建议把 1024 卡全部视为均匀、无成本、扁平的共享内存。参考 RFC 当前 Index 的规模约束，以及模型 EP/TP 通信与 KV 传输之间的竞争，建议采用分层架构：

~~~mermaid
flowchart TB
    IDX["全局 KV Directory：模型兼容域、Block Hash、Owner"]
    IDX --- A["近端域 A / P 与 D"]
    IDX --- B["近端域 B / P 与 D"]
    IDX --- C["近端域 N / P 与 D"]
    A --- L1A["Local HBM / Peer HBM"]
    B --- L1B["Local HBM / Peer HBM"]
    C --- L1C["Local HBM / Peer HBM"]
    L1A <-->|"跨域按需共享"| L1B
    L1B <-->|"跨域按需共享"| L1C
    L1A <--> CPU["CPU/L2 冷数据与容量兜底"]
    L1B <--> CPU
    L1C <--> CPU
~~~

跨域数据面应区分本地命中、近端 HBM、远端 HBM 和 CPU Load。根据请求工作量、排队时间、有效带宽、控制开销和源端负载动态选择，而不是总选择最长 Prefix。

若系统输入吞吐 `Q`（tokens/s）中有 `h_peer` 比例需要 Peer HBM 恢复，且 `K` 为每原始 Token 对应的 KV 字节数，则逻辑带宽需求近似为：

~~~text
B_peer = Q × h_peer × K                    (B/s)

示例：  100,000,000 × 0.30 × 5,000 B/s
       = 150,000,000,000 B/s
       = 150 GB/s
~~~

这里 5 KB = 5,000 B，采用十进制单位。物理传输量还可能乘以 Layout Replication。示例尚未包含 P→D Transfer 和 TP/EP 通信。真正关心的应是热点链路与源端/目标端的有效吞吐，而不是只看全域总带宽。

### 4.9 实验与落地建议

以下阶段可分别在上游 vLLM 与 vLLM-Ascend 中推进：

| 阶段 | 目标 |
|---|---|
| 1. 单域基础共享 | NPU PeerReadTransport，验证同实例 DP/EP 与跨实例 HBM 读取正确性 |
| 2. 多域共享 | 128/1024 卡分层 Directory、拓扑感知数据面及限速 |
| 3. HBM+CPU 联合 | 与 Mooncake 联合 Block Load Planning、最佳来源选择、Fallback |
| 4. Decode Lending | P/D 缓存可见性、Replay Retention、动态 Admission Gate、ITL 保护 |
| 5. 容量优化 | Replica-aware Eviction、HBM-HBM 与 HBM-CPU 去重、Last-copy Offload |
| 6. 大模型支持 | TP/PP/PCP/DCP/Hybrid KV Layout、必要的 Resharding 与故障恢复 |

建议在相同总卡数、相同模型部署、相同设备 KV Budget、相同业务负载和 SLA 下做固定总用户 KV 需求与随 Replica 扩大用户数两类实验：

| 组别 | 实验方案 |
|---|---|
| A | 8×128 卡私有 HBM + CPU Pool |
| B | 8×128 卡域内 HBM Sharing + CPU Pool |
| C | 8×128 卡跨域 RDMA HBM Sharing |
| D | 1024 卡分层 Scale-up HBM Sharing |
| E | D + Decode Lending |
| F | E + HBM/CPU 去重与 CPU 容量扫描 |

对每组保持公平路由对照（Sticky、Round-robin、Cache-aware Load Balance），测量以下指标：

- TTFT P50/P90/P99、ITL P50/P99、P+D 端到端 SLA Goodput 和单卡总吞吐。
- HBM 本地、近端 Peer、远端 Peer、D Lending、CPU Pool 的来源比例。
- 实际未命中及重新 Prefill Token 数、Waiting 时间、KV Load/Save 传输字节。
- Active Block、Evictable Cached Block、Unique Cache Footprint、物理复制系数。
- P/D 紧张水位、备用容量、失败/Lease/Quarantine 指标、互联域拥塞和 D Gate 拒绝比例。
- 达到同一 TTFT P50 ≤ 3s 与给定 ITL SLA 所需的最小 CPU Pool 容量及最优单卡吞吐（3s 为示例性的业务目标，应随真实服务要求调整）。

对于 AgentX 数据集，下一步应基于原始 64-token Hash Block Trace 做 Replay，生成在不同并发、路由、KV Layout、池化规模下的 Miss Ratio Curve、Block 复用距离与随时间变化的需保留的 KV 容量。本文解析容量模型未完成完整原始 Trace 回放，因此不可将容量示例当作真实命中率或 SLA 预测。

### 4.10 结论

| 维度 | 3T 模型 | 未来 10T 模型 |
|---|---|---|
| 128 卡池化价值 | 通常已有多个 KV Owner / 服务实例，有机会覆盖大量热 KV | 当完整 Replica 接近 128 卡时，P/D 共置和跨实例空间受限 |
| 1024 卡潜在增量 | 跨域容量互补、负载均衡、去重、高速访问 | 大并行部署、P/D 全域协同、大范围 HBM 共享、减少 CPU Pool |
| 全局容量优势 | 非必然，需要真实负载不均衡及共享策略 | 同样非必然，依赖每 Replica 并发及 KV Layout |
| 高压缩 KV 下的重点 | 判断 128 卡是否已足够 | 探索以全域 HBM 为主的热缓存体系 |
| 关键限制 | 控制面规模、互联竞争、去重收益 | 权重与 KV 预算、跨布局、D SLA、拓扑及故障域 |

**HBM 池化的核心价值不是把所有设备的物理 HBM 简单相加，而是增加可访问的唯一 KV 容量、降低跨副本复用代价、解耦负载均衡与缓存亲和性，并将 HBM 与 CPU 从多份冗余缓存逐步演进为协同的分层存储资源。**

对于 3T/10T 模型，1024 卡超节点能否显著优于 128 卡域，最终要用相同卡数、相同真实用户负载和相同 SLA 下的 CPU 内存节省与单卡吞吐来证明。当前 RFC 有价值的原型结果已经证明 L1 Sharing、D Lending 的可行性，但没有完成 1024 卡全域验证。

---

### 参考资料与实现状态

- [vLLM RFC #64295: Let replicas read each other's GPU KV cache](https://github.com/vllm-project/vllm/issues/64295)
- [RFC 作者答复：Lease、Index、跨节点扩展、Decode Lending 实验](https://github.com/vllm-project/vllm/issues/64295#issuecomment-6942749750)
- [PR #68821: 完整参考实现（包括 Decode Lending）](https://github.com/vllm-project/vllm/pull/68821)
- [PR #73282: Control Channel / Placement](https://github.com/vllm-project/vllm/pull/73282)
- [PR #73283: 同实例 DP Rank 共享](https://github.com/vllm-project/vllm/pull/73283)
- [PR #73284: Unit Tests](https://github.com/vllm-project/vllm/pull/73284)
- [PR #73572: 跨实例 RDMA Sharing](https://github.com/vllm-project/vllm/pull/73572)
- [PR #73573: 可选 Index](https://github.com/vllm-project/vllm/pull/73573)
- [AgentX 原始数据集](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126)
- [DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro)
- [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)

截至 2026-12-24，RFC 为 Open，相关拆分 PR 尚未合入主线。当前拆分的实现重点是跨副本 Prefix KV 读取、异步 Acquire、租约与位置发现；Decode Lending 在完整参考 PR 中，进一步提交计划、全域去重、混合多源加载、异构并行布局与超节点规模化仍需推进。

