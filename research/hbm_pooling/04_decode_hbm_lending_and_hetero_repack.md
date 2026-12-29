# 04 · Decode 闲置借出（Decode Lending）与异构融合 Triton 重排

> **定位**：打通 PD 分离架构下“Decode 生成的 KV 无法直接反哺下一轮 Prefill”的断层，横跨 **`vLLM V1 Core`（`EngineCoreProc.WAKEUP`）** 与 **`vLLM-Ascend`（`peer_l1/{decode,owner,layout_codec,transport}.py` 与异构重排内核）**。

![Decode 闲置借出与异构 Triton 重排动效图](assets/04_decode_lending_repack.svg)

> **[打开交互式原理图（分步演练 WAKEUP 按需 Pin 与 64 卡精度修复开关）](interactive/04_decode_lending.html)** · [返回总览](README.md)

---

## 一、背景：PD 分离下的“生成块孤岛”与三大工程难题

在多轮对话与 Long-CoT 推理中，Turn-1 的回答（往往长达 2,000–8,000 tokens）由 Decode 节点逐 token 生成，紧接着会作为 Turn-2 的输入送回 Prefill 节点。若不做 Decode 借出，Prefill 必须对 Turn-1 的全部生成内容重算一遍。要让 Prefill 直接从 Decode 借走这些 KV 块，必须攻克三个难题：

1. **绝不能拖慢 Decode ITL**：Decode 是延迟极度敏感的逐 token 生成路径，任何同步锁、重排计算或常驻大窗口 Pin 都会直接造成 ITL 抖动或 Preemption；
2. **Decode 空闲期控制面响应延迟**：当 Decode 处于 0 活跃请求或低频步进时，如果没有轻量唤醒机制，控制面按需 Pin 请求会卡死在引擎等待队列里；
3. **PD 异构并行拓扑布局不匹配（混合注意力典型场景）**：
   - **Decode 侧**：`TP=4, PCP=1`，采用原生混合注意力布局（含 MQA + SWA + Partial Summary 尾块）；
   - **Prefill 侧**：`TP=1, PCP=8`，采用上下文并行（PCP）序列分片布局。
   - 如果要求 Decode 端先做转换再发，会严重占用 Decode 算力和显存。

---

## 二、核心机制设计

### 2.1 无锁 `PlacementPoller` + 零常驻预 Pin

涉及文件：`peer_l1/decode.py`、`peer_l1/owner.py`、`peer_l1/placement.py`

- **只借出已完成闲置块**：Decode 生成结束、请求释放后，对应 KV 块引用归零（`ref_cnt == 0`）并标记 `origin == "local_compute"`，进入 APC 缓存。
- **无锁查重与目录广播**：后台 `PlacementPoller` 无锁增量扫描新增就绪块并上报给 Prefill 侧 `PlacementTable`，Decode 前向调度热路径零锁竞争。
- **`DecodeLender` 门控保护**：在 `reserve` 准入前检查 Decode 当前负载状态（活跃请求数、空闲 HBM 比例、步进压力）；一旦 Decode 进入高压区间立即关闭 `gate_open()`，直接拒收新的借出请求，从根源死守 Decode ITL。

### 2.2 原生 `EngineCoreProc.WAKEUP`：0 活跃请求 `<1ms` 按需 Pin

涉及文件：`vllm/v1/engine/core.py`（`vLLM V1 Core`）、`peer_l1/owner.py`、`kv_pool/ascend_store/ascend_store_connector.py`

- 在 `vLLM V1 Core` 原生引入轻量级 `EngineCoreRequestType.WAKEUP` 回调绑定机制（`register_wakeup_callback` / `service_idle_control_plane`）：
  1. 当 Prefill 发来 `reserve` 请求借用 Decode 的某个物理块时，ZMQ 接收线程将请求投递进 `ControlInbox` 并触发 `WAKEUP`；
  2. 即使 Decode 引擎正处于 0 活跃请求空闲态，调度线程也能在 **`<1ms`** 内被唤醒，仅在 `ControlInbox` 中瞬时为目标物理块增加 Pin 引用（不破坏 DP lockstep，**绝不空跑 NPU forward step**）；
  3. Prefill 读取完成后立即发送 `release` 解除 Pin，彻底消除常驻 Pin 窗口对稀缺 HBM 的浪费。

### 2.3 Decode 零计算直拉 + Prefill `_StageSlot` 融合 Triton 异构重排

涉及文件：`peer_l1/layout_codec.py`、`peer_l1/transport.py` 及融合 Triton 异构重排内核模块

- **非对称卸载原则（Decode 零计算，Prefill 扛重排）**：
  - Decode 端什么都不算，直接把原生 `TP4, PCP1` 内存块通过 Mooncake TE / HIXL 暴露给 Prefill；
  - Prefill 端配置双缓冲 `_StageSlot`（`_NUM_STAGE_SLOTS = 2`，1024 卡支持可配至 `4`），把异步 RDMA/HCCS 传输与算子解包完全流水线重叠；
  - 数据落入 `_StageSlot` 后，调用融合 Triton 内核一次性完成 `TP4, PCP1 → TP1, PCP8` 布局重排并写入目标 Prefill HBM 块，完整支持 MQA、SWA 以及 Partial Summary 尾块。

### 2.4 64 卡真权重实机排出的 2 个关键生产级修复

在 64 卡大规模真权重部署验收中，我们定位并彻底解决了两个隐藏极深的异构重排生产问题：

1. **SWA 块大小校验对齐（消除 `owner_rejections_domain`）**：
   - 根因：Decode 侧 SWA 实际块大小与 `peer_l1` 默认假设的 `64` 不一致，导致 Prefill 发出的借用请求在 Decode Owner 端遭遇大量 `owner_rejections_domain` 拒收。
   - 修复：按引擎实际 SWA 块大小动态配置并校验域签名，实机验证 `owner_rejections_domain` 降为 **`0`**。
2. **Triton Scatter UB Tile 上限调优（消除 NPU 片上 UB 溢出回退）**：
   - 根因：拉取重排 worker 中原默认 `_HETERO_NHD_SCATTER_MAX_TILE_ELEMS` 过大，生成的 Triton scatter 内核所需片上缓存超过 NPU Unified Buffer（UB）硬件上限，触发慢速 fallback 路径。
   - 修复：将该 tile 上限下调至硬件 UB 安全范围内，编译与运行完全走高速融合内核，实机达成 **`Triton scatter fallback = 0`**。
3. **协同补丁保障**：同步补齐了多 Token 预测（MTP）在多 DP 场景下的兼容适配、本地 DRAM KV 规划的 worker 参数透传、缩放块对齐以及主 KV 引用修复。

---

## 三、实机验证结果

> 说明：由于标准离线回放语料属于固定对话回放，Decode 实际生成的 token 不会出现在后续回放 prompt 中；因此 Decode Lending 的真实多轮生成收益通过**闭环多轮对话基准**严格量化。

| 实验场景 | 负载配置 | 实测核心指标 | Decode ITL 保护 |
|---|---|---|---|
| **32 卡闭环 5 轮对话** | 64 并发 × 5 轮，`gen = 2,560` tok/轮 | Direct Decode 命中率 **`91.4%`（`234/256`）**，跳过 `599,040` tok 重算（`20.25 MB/req`）；吞吐 **`+3.2%`**、TTFT **`-3.6%`**、E2E **`-4.0%`** | ITL P99 **`31.87 → 28.46 ms`（`-10.7%`，无劣化反而更稳）** |
| **32 卡长思维链（Long-CoT）** | 长输出 `gen = 8,192` tok/轮 | Direct Decode 命中率 **`57.0%`（`73/128`）**，跳过 **`2.05M` tok**（`27.91 MB/req`） | ITL P50 `13.19 vs 13.34 ms`（零回归） |
| **64 卡真权重闭环突发** | 真实权重自然生成，`P:DP4 + D:DP8` | Turn-2 闭环突发命中 **`98.4%`（`1,536 / 1,561` 块）**；Turn-1 `6/6`（100%）greedy 输出 **SHA-256 比特级一致** | `owner_rejections_domain = 0`，`Triton fallback = 0` |
| **64 卡全栈高并发叠加** | AgentX 基准 `c=240` + 本地 135 GiB DRAM | 每 Decode DP 稳定 `~41k–44k` staged/ready 块；全集群 Peer-L1 命中 **`8.69M` tok** | ITL P50 **`11.54 ms`（vs 基线 `11.64 ms`，`-0.9%`）** |

---

> 导航：[← 上一篇：03 · Session 感知驻留](03_session_aware_kv_retention.md) · [返回总览](README.md) · [打开交互原理图](interactive/04_decode_lending.html) · [下一篇：05 · Decode 四重过滤卸载 →](05_decode_eviction_offload_and_dl2_gc.md)
