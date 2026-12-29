# 01 · Router 前缀归位（Prefix-Home）、Soft Cell 与 `X-Peer-L1-Hint` 单播探测

> **定位**：HBM 池化全栈的第一道流量入口，横跨 **`vllm-router`**（Rust/PyO3）、**`vLLM V1 Core`**（OpenAI Entrypoint）以及 **`vLLM-Ascend`**（`PeerScheduler` 消费端）。

![Router Prefix-Home 与 X-Peer-L1-Hint 路由动效图](assets/01_router_hint_flow.svg)

> **[打开交互式原理图（切换 5 种调度与溢出场景）](interactive/01_router_hint.html)** · [返回总览](README.md)

---

## 一、背景与要解决的核心问题

在多 Prefill 节点（如 32 卡 2P、64 卡 4P、1024 卡 128P）部署下，如果不改造 Router 直接开启 HBM 池化，会出现三个严重问题：

1. **`missing_tokens` 导致前缀路由失效**：早期 `vllm-router` 的 `cache_aware` 策略通过 HTTP 调用 Prefill 的 `/v1/chat/completions/render` 获取 token 序列。当引擎未开启 `--enable-scale-out`（返回 `HTTP 403`）或高并发下渲染排队超过 `5000ms` 时，Router 会 100% 落入 `outcome="missing_tokens"`，退化为纯 `least_loaded` 盲路由（实测高并发基线 `missing_tokens` 高达 `45.6%`，未开启 scale-out 时甚至达 `100%`）。
2. **冷前缀散写加剧 HBM 重复**：当一个新的热点系统提示词首次进入集群时，多个并发请求若被随机分散到不同 Prefill 节点，同一段前缀会被重复计算并在多机 HBM 中留下多份副本，挤压池化有效容量。
3. **拥塞卸载后 Prefill 盲目广播 `probe`**：即便 Router 知道前缀在 `P0`，当 `P0` 队列过载而改派到空闲的 `P1` 时，`P1` 原本并不知道 `P0` 持有缓存，只能向集群内所有 Peer 广播 `probe`——在 128-Peer 规模下会造成严重的控制面延迟与带宽风暴。

---

## 二、核心机制与跨仓设计

### 2.1 `--local-prefix-keying`：零 RPC 本地前缀键 + 渲染容错

- **双路径协同**：
  1. 在引擎启动参数为 Prefill/Decode 显式开启 `--enable-scale-out` 并将 `--prefix-preparation-timeout-ms` 调宽至 `30000`；
  2. 更关键的是在 `vllm-router` 侧实现 **`--local-prefix-keying`**，直接基于请求体中的对话消息结构在 Router 本地零 RPC 提取确定性前缀哈希键，彻底消除 `/render` 往返延迟和高压超时风险。
- **效果**：实测 32 卡与 64 卡高并发压测下 `vllm_router_prefix_routing_decisions_total{outcome="missing_tokens"}` 从 `45.6%` 直接降至 **`0.0%`**。

### 2.2 Rendezvous `Prefix-Home`（冷前缀自然汇聚）

涉及模块：`router/src/policies/cache_aware.rs`、`router/src/policies/pd/stage.rs`

- 新增参数：`--prefix-home-tokens`（默认基于前 N 个 token/前缀块计算归属）与 `--prefix-home-load-slack`（允许向 Home 倾斜的负载宽容度）。
- **调度逻辑**：
  1. **有缓存命中（Radix Tree 或 `kv_aware` `credited_tokens > 0`）**：优先派发给命中最高且未过载的节点；若最高命中节点拥塞超阈值，则卸载到负载最低的空闲节点 `target`，并把最高命中节点（同分取负载最低）作为 **`prefill_peer_hint`** 返回。
  2. **纯冷未命中（`credited_tokens == 0`）**：通过 Rendezvous Hashing（最高随机权重哈希）算出该前缀唯一的 `Home` 节点：
     - 若 `load(home) <= min_load + prefix_home_load_slack`：直接归位至 `home`，使同类前缀自然汇聚，大幅压低跨节点重复副本；
     - 若 `home` 已超载：卸载至空闲节点 `target`，同时把 `home.url()` 作为 **`prefill_peer_hint`** 下发，因为前面归位到 `home` 的请求极可能正在或刚刚算完该前缀！
- **全策略覆盖**：不仅覆盖 `cache_aware`，也已补齐至 **`kv_aware`**（`src/policies/pd/stage.rs`）与 **Regular 混布模式**（`src/policies/regular.rs` + `src/routers/http/router/dispatch.rs` 中的 `SelectedWorker.peer_hint`）。

### 2.3 `Soft Cell` 软分域亲和与跨 Cell 溢出（面向 1024 卡超节点）

涉及模块：`router/src/config/types.rs`、`src/config/validation.rs`、`src/policies/pd/mod.rs`、`py_src/vllm_router/router_args.py`

- 传统 `--pd-pair` 属于**硬分域约束**，禁止跨 pair 溢出，一旦某个 Cell 突发流量爆满会导致队列死等而邻近 Cell 闲置。
- 新增可选软分域参数：`--cell-group CELL_ID=URL[,URL...]` 与 `--cross-cell-peer-l1-hint`（默认 `false`）：
  1. **两级 Rendezvous 路由**：`Prefix → Home Cell` → `Cell 内 Prefix-Home`；
  2. **Cell 内优先**：优先在同一超节点 HCCS 域内完成调度与拥塞卸载，**Cell 内允许附带 `X-Peer-L1-Hint`** 走高带宽 HCCS 借用；
  3. **全 Cell 拥塞时自动软溢出**：当 Home Cell 全部节点过载或不健康时，自动溢出到其它健康 Cell；跨 Cell 溢出时默认抑制跨 Cell Hint（避免争抢跨机 RoCE 带宽），仅在显式开启 `--cross-cell-peer-l1-hint` 且满足引擎侧 `remote_min_peer_blocks` 门槛与字节限流时才允许跨 Cell 借用。
- 所有新增配置字段均带 `#[serde(default)]` 并追加到 `RouterArgs` / PyO3 `Router::new` 末尾，保持 100% 位置参数向后兼容。

### 2.4 三端 `X-Peer-L1-Hint` 协议契约与 Hint-First 单播探测

1. **Router 发出层（`vllm-router`）**：
   - 在 `VllmPDRouter` 顺序/并发两条 Prefill 链路及 Regular 转发链路检查 `--enable-peer-l1-hint`：
   - 仅当 `peer_hint` 非空且 **`peer_hint != target_worker.url()`**（严格禁止自指）时附加 HTTP Header `X-Peer-L1-Hint: http://<host>:<port>[@<dp_rank>]`；
   - **绝不向 Decode 节点发送该 Header**。
2. **引擎入口透传层（`vLLM V1 Core`）**：
   - 在 `vllm/entrypoints/openai/{chat_completion,completion}/{api_router,serving}.py` 中读取 `raw_request.headers.get("x-peer-l1-hint")`，裁剪首尾空白并校验非空、长度 `<= 512`、无控制字符后注入 `request.kv_transfer_params["peer_l1_hint"]`（不覆盖已有键值；无该 Header 时零开销不创建 dict）。
3. **Peer-L1 消费层（`vLLM-Ascend`）**：
   - `PeerConfig` 支持静态 `peer_http_urls` 映射表及 `handshake` 自动通告本端 `http_url + dp_rank` 构建反向索引，`normalize_peer_http_url` 严格保留 `@dp_rank` 后缀确保 DP>1 精准命中。
   - `pool_scheduler.py` 提取 `request.kv_transfer_params.get("peer_l1_hint")` 传入 `PeerScheduler._probe(...)`：
     - 若 hint 解析为在线、未冷却且非本端的 ZMQ endpoint，**仅向该 peer 发起 1 次单播 `probe`**；
     - 若命中块数满足阈值（`>= min_peer_blocks`）且开启 `hint_skip_fanout=True`，**直接跳过其余全部 peers 的广播**进入 `_plan_uniform` / `_plan_hybrid` 发起 `reserve`；
     - 若 hint peer 不可达或未命中，无缝回退至常规探测，保证零失败风险。

---

## 三、可观测性指标

- **Router 侧（`RouterMetrics`，`:18000/metrics`）**：
  - `vllm_router_peer_l1_hint_emitted_total{stage, policy, reason}`（`reason` 区分 `load_imbalance` / `prefix_home_overload` / `kv_cost_shed`）
  - `vllm_router_prefix_home_decisions_total{stage, outcome}`
  - `vllm_router_prefix_routing_decisions_total{outcome}`
- **引擎侧（`PeerScheduler` + 跨进程 Prometheus）**：
  - `hint_probe_total`、`hint_probe_hit`、`hint_fanout_skipped`

---

## 四、实机验证结果

| 测试场景 | 关键指标 | 实测结果 |
|---|---|---|
| **32 卡长稳态对比**（AgentX 多轮基准 `c=240, 1200s`） | Router `missing_tokens` 比例 | `45.6% → 0.0%` |
| **32 卡长稳态对比** | `probe` 次数 & `probe P50` 延迟 | 探测总数 `4,326 (-53.4%)`，`probe P50 = 36.7ms (-57.7%)` |
| **64 卡 4P Peer-L1 组** | `hint_fanout_skipped / hint_probe_hit` | **`52 / 52`（100% 跳过全量广播）** |
| **64 卡全栈叠加组（4P + DRAM Tier + DLend）** | `hint_fanout_skipped / hint_probe_hit` | **`131 / 131`（100% 跳过全量广播）**，Peer-L1 命中 **`8.69M` tokens** |
| **Router Rust + PyO3 单测** | `cache_aware` / `peer_l1_hint` / `prefix_home` / `clippy -D warnings` / `test_arg_parser.py` | 100% 通过，零编译警告 |

---

> 导航：[← 返回总览](README.md) · [打开交互原理图](interactive/01_router_hint.html) · [下一篇：02 · Exclusive HBM-L2 与三层水位 →](02_exclusive_hbm_l2_and_three_tier_gc.md)
