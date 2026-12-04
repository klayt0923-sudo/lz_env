# 成本核算协议（v3.1.4）

> 适用：`exp_017_agent` v3.1.4。**纯规格文档**，本轮不执行任何基准测试（无 GPU、无前向、无延迟测量）。
> **v3.1.4 变更**：`ACT-STOP` 按 `same_call` / `extra_call` / `rule_only` **分路径计费**（不再无条件计入 Qwen 成本）；P3 计入 **Vision Encoder** 成本；
> **超预算动作直接拒绝并进入合法终态**；主对照预算点 `B*` 与 P1 实际成本匹配。

---

## 0. 三账原则

1. **单位可溯**：CV-A1 单次在线推理 = **1.0**；绝对值（ms/FLOPs）必须实测公示。
2. **三账分离**：`C_base` / `C_agent` / `C_total = C_base + C_agent`；离线成本 `C_offline` **单独成账**。
3. **实测优先**：未实测者标 `ESTIMATED`，且**不得**当作实测值报告。

---

## 1. 三账定义

| 账目 | 定义 | 随预算变化 | Table 4 列 |
|---|---|---|---|
| **`C_base`** | CV-A1 完成一次预测的在线开销：8 维证据计算（patch 缓存读取 + Chamfer）+ MLP 前向 + 分数读出 | 否 | Base |
| **`C_agent`** | Agent 在基线之外的额外开销：证据动作 + **Qwen 推理** + **终态执行** | 是 | Incremental |
| **`C_total`** | `C_base + C_agent` | 是 | Total |
| **`C_offline`** | DINO patch 缓存、3×3 训练、证据 MLP 训练、卡片预生成、**内层 12 轮嵌套重训** + 方案 B 重拟合 | — | 单独一节 |

**预算集** `B ∈ {1,2,4,6,8}` 指 **`C_agent` 的增量上限**（CV-A1 = 1.0），不是总成本。

---

## 2. 动作成本分量（v3.1.4，P0-8 更新）

| 动作 | 成本分量 | 备注 |
|---|---|---|
| `ACT-EXPAND` | `t_cache + t_tool` | 无模型 |
| `ACT-RETRIEVE` | `t_cache + t_tool` +（P4）`t_model` | |
| `ACT-LOCAL` | `t_cache + t_tool`（Chamfer）+ 卡片生成 +（P4）`t_model` | |
| `ACT-VERIFY` | `t_tool`（三路冲突）+（P4）`t_model` | |
| **`ACT-STOP`（`terminal_charge = same_call`）** | **`t_term` only** | 终态在**同一次**模型响应内产生，模型成本已计入上一事件；**不再重复计 Qwen 决策** |
| **`ACT-STOP`（`terminal_charge = extra_call`）** | `t_term + t_model(该次调用)` | 需要额外一次模型调用；必须新增一行 `call_ledger`（`purpose=terminal_extra`） |
| **`ACT-STOP`（`terminal_charge = rule_only`）** | **`t_term` only** | L4 直接构造，无模型调用、无 token 消耗 |

### 2.1 P3 的 Vision Encoder 成本

```
cost(P3 动作) = t_vision_encoder(该次调用的卡片图像，按 cache miss 计) + t_pool + t_tool(+t_cache)
```

- Vision Encoder 前向**必须计入**（P3 与 P4 共享同一视觉表示）；
- `t_pool` 为固定 `mean⊕max` 池化，量级可忽略但必须记录。

### 2.2 模型调用账本（v3.1.4，P0-5）

每个 episode 维护 **`call_ledger`**（`EpisodeLog.call_ledger`），**一行 = 一次真实模型调用**：

| 字段 | 含义 |
|---|---|
| `model_call_id` | 调用唯一 id（`MC` + 序号） |
| `step_id` | 所属决策步 |
| `attempt` | 1 = 首次；2 = 唯一一次重试 |
| `visual_tokens` | 该次调用的视觉 token（≤512） |
| `cost` | 该次调用成本（参考单位） |
| `purpose` | `decision` / `terminal_extra` / `retry` |

**计费规则**

1. **按 `model_call_id` 聚合成本**，不按事件条数累加（R-15）；
2. `same_call` 的 `ACT-STOP` **不新增账本行**；
3. `extra_call` 必须新增 `purpose=terminal_extra` 的一行；
4. 重试（`purpose=retry`, `attempt=2`）**单独成行、单独计费、单独计 token**。

## 3. 归一化单位 `T_A1` 的测量

| 项 | 规范 |
|---|---|
| 硬件 | lab-3090 GPU1，batch=1，固定 CPU |
| 预热 | ≥ 20 次 |
| 重复 | ≥ 100 次，报 P50/P95/P99 |
| 输入 | 200 条**内层**查询（禁用外层） |
| 计时 | `perf_counter` + `cuda.synchronize()` |
| 产物 | `preflight/cost_baseline.json`：`T_A1_ms`、分位、`flops_est`、`peak_vram_mb` |

---

## 4. 主对照预算点 `B*` 与视觉预算公平性（v3.1.4，P0-1 / P0-2）

### 4.1 `B*` 只是"上限 + F6 节点"，不是"已对齐"的证明

```
B* = min{ b ∈ B : b ≥ C_agent(P1)实测 }      # 向上取整到最近的预算点
```

- `B*` 写入 `preflight/cost_baseline.json` 后**冻结**；
- **C4（P4 vs P1）在 `B*` 上比较**，但 `B*` 本身**不保证**公平——必须逐条核对 §4.2 的四项；
- 其余 `B ∈ {1,2,4,6,8}` 只用于 **F6 曲线**，不参与主表显著性。

### 4.2 C4 的四项**实测**前置条件（缺一不可）

| # | 条件 | 判据 |
|---|---|---|
| 1 | `C_agent` 差异 | `|C_agent(P4) − C_agent(P1)| / C_agent(P1) ≤ 10%` |
| 2 | **同一视觉 Token 上限** | `v_max_episode` 相同（1536）、`v_max_per_call` 相同（512），且 **`v_used_total(P4) ≤ v_used_total(P1)`** |
| 3 | 同一初始证据与候选集 | 初始 `a1_top5` 完全一致；卡片**同一生成器、同一可见范围**；`truncated` 规则相同 |
| 4 | **同一停止规则**（P0-1 细化） | 三者全同：①**终态阈值** `τ_hi/τ_lo/δ`（内层冻结）；②**预算拒绝规则**（超额即 `REJECTED_BUDGET`，不执行）；③**终态决策政策**（§4.5 的 R1>R2>R3 优先级） |

### 4.2b P1 的**单次调用**定位（P0-1）

P1 定义为**一次** Qwen 调用。约束：

| 情形 | 处置 |
|---|---|
| 预登记静态证据集在 **512 token 内可容纳** | P1 合法，C4 按 §4.2 四项对齐 |
| 预登记静态证据集 **装不进 512 token** | **不得**隐式改为多轮；必须标 **`C4_INVALID`**，并**重新定义对照**（如限定 P1 只喂 Top-3 候选的证据，同时把 P4 的可见卡片集裁到同一范围），重新登记后才可比较 |
| 任何"P1 偷偷跑两次以上" | 违反定位，判 `C4_INVALID` |

### 4.2c 必须记录的图像 / Token 四项统计（P0-1 / F-5）

每个 episode（P1 与 P4 **都要**）在 `EpisodeLog.visual_budget` 中记录：

| 字段 | 含义 | 关系 |
|---|---|---|
| `n_image_unique` | 按 `sha256(image_png_bytes)` 去重后的实际引用图像数 | ≤ `3 × n_card` |
| `n_image_processed` | **视觉编码器真实前向次数** | 见下（缓存分支） |
| `v_used_total` | 全 episode 累计视觉 token | **= Σ `per_call_visual_tokens`** |
| `per_call_visual_tokens` | 每次调用的 token 数列表 | 每项 ≤ **512**；`len` = `n_model_calls` |

**计数公式（与 §4.5.3 同一套，禁止另立口径）**

```
n_card           = n_local_match_valid          # void LOCAL_MATCH 不产卡、不计数
cache off:  n_image_processed = 3 * n_card
cache on :  n_image_processed = 3 * n_card - image_cache_hits
恒有     :  n_image_processed + image_cache_hits = 3 * n_card
```

**硬断言**：`v_used_total ≤ 1536`；`per_call_visual_tokens[i] ≤ 512`；`n_card == n_local_match_valid`。

### 4.3 **P1 单次调用**：硬规则（v3.1.4，P0-1 清除旧多轮逻辑）

> **旧逻辑已作废**（v3.1.3 起）：P1 不再允许分散到多次调用；任何多次调用的实现一律判 `C4_INVALID`。

| 规则 | 内容 |
|---|---|
| **R-P1-1** | P1 **最多只能有 1 次** Qwen 调用（`n_model_calls(P1) = 1`） |
| **R-P1-2** | 若预登记静态证据集在 **512 token 内装不下** → 直接标 **`C4_INVALID`**，**不得**改为多轮 |
| **R-P1-3** | 任何"P1 跑两次及以上"的日志 → 判 `C4_INVALID`，不得进入主表 |
| **R-P1-4** | **`v_used_total(P4) ≤ v_used_total(P1)`**（P4 累计实际视觉 token 不得超过 P1） |
| **R-P1-5** | 若需重定义对照（例如把 P1/P4 的可见卡片集都裁到 Top-3），必须**重新登记** `preflight/cost_baseline.json` 与 `frozen_thresholds.json`，旧登记作废 |

**为什么不允许"P1 拆多次"**：P1 的定位是"**一次性静态证据**"参照。若允许它跑多次，
"多轮取证"的增益就与"更多证据/更多 token"混在一起，C4 失去意义。

### 4.4 停步红线（P0-2）

> **若 P1 实测 `C_agent` 超过 8 个 CV-A1 单位 → 立即停步重审预算**，
> 不得继续 E11-1，不得自行放大 `B` 网格。

---

## 4.5 终态优先级与成本路径（P0-4）

### 4.5.1 终态规则的唯一权威表

> **本协议与主规格 §6 共用同一张表，表在 §4.5.2**。
> 早期版本的"每条规则对应**唯一**终态"表（R1→COMMIT / R2→FALLBACK_CV / R3→ABSTAIN）**已作废**：
> 现行规则是"**规则决定允许集，模型在允许集内选择**"。
> 只允许存在一张终态表——若实现中出现第二张，视为规格冲突。

### 4.5.2 终态规则统一（v3.1.4，P0-3）

#### 规则表（**唯一权威表**，主规格 §6 与本协议共用）

| 优先级 | 规则 | 触发条件 | `allowed_terminals` | 终态归属 |
|---|---|---|---|---|
| **R1** | 高置信 | `p_cal ≥ τ_hi` ∧ `a1_margin ≥ δ` | {`COMMIT`, `FALLBACK_CV`} | 模型（掩码 argmax） |
| **R2** | 资源耗尽 | 预算 / 步数 / token 任一耗尽 | {`FALLBACK_CV`, `ABSTAIN`} | 有有效输出→模型；无→L4 确定性降级 |
| **R3** | 低置信 | `p_cal < τ_lo` ∧ 有效证据 ≥3 | {`ABSTAIN`, `FALLBACK_CV`} | 模型（掩码 argmax） |

**优先级全序 R1 > R2 > R3**；`priority_rule` 必落盘。

#### 终态决策归属

| 情形 | 决策者 | 结果 |
|---|---|---|
| 该步**有有效模型输出** | 模型 | `terminal = argmax_{t∈allowed} logits_terminal[t]`（**掩码 argmax**） |
| 该步**无有效模型输出**（耗尽/解析失败/预算拒绝） | **L4 确定性降级** | `FALLBACK_CV`（若 `a1_pred` 可用）否则 `ABSTAIN`；**绝不 `COMMIT`** |
| **R2 资源耗尽** | 若耗尽发生在模型调用**之后**且有有效输出 → 模型在 `{FALLBACK_CV, ABSTAIN}` 内选；<br>若耗尽发生在**无法调用**时 → L4 直接给 `FALLBACK_CV` | — |

#### `terminal_channel` ↔ `terminal_charge` 映射（硬绑定，R-16）

| `terminal_channel` | `terminal_charge` | `model_call_id` | 成本 |
|---|---|---|---|
| `model` | `same_call` | 非空（与上一动作同 id） | 不新增模型成本 |
| `model` | `extra_call` | 非空（新 id） | 新增一行 `terminal_extra` |
| `rule_override` | `rule_only` | **必须 `null`** | 仅 `t_term` |

> 其它组合（如 `rule_override` + `same_call`、`model` + `rule_only`）**一律判数据错误**。

### 4.5.3 计数、缓存与上限（v3.1.4，P0-6 / P0-7 重写）

#### 图像计数（P0-6）

| 字段 | 定义 |
|---|---|
| `n_card` | **= `n_local_match_valid`**（仅 valid LOCAL_MATCH 产卡） |
| `n_image_unique` | 按 `sha256(image_png_bytes)` 去重后的图像数（跨步复用只计一次） |
| `image_embedding_cache` | 是否启用**图像 embedding 缓存** |
| `image_cache_scope` | `"episode"`（缓存仅在本 episode 内有效）或 `"off"` |
| `image_cache_key` | 固定字符串 `sha256(image_png_bytes)` |
| `image_cache_hits` | 缓存命中次数 |
| `n_image_processed` | **视觉编码器真实前向次数** |

**计数规则**

```
cache off:  n_image_processed == 3 * n_card                        （R-3 特例）
cache on :  n_image_processed == 3*n_card − image_cache_hits       （只计 cache miss）
两者恒有 :  n_image_processed + image_cache_hits == 3 * n_card
```

> **旧定义已删除**：早期版本把 `n_image_processed` 与 `3×n_card` 写成**恒等式**，在启用缓存时不成立，故废除。

#### 模型调用与重试（P0-7）

| 规则 | 内容 |
|---|---|
| **C-1** | 最大**非终态动作数** = 6（`events` 中非 ACT-STOP 条数 ≤ 6） |
| **C-2** | 额外终态调用 ≤ **1**（`purpose=terminal_extra` 至多一行） |
| **C-3** | JSON 解析失败**至多重试 1 次**（`attempt=2`），重试**计入** `n_model_calls`、`per_call_visual_tokens`、`call_ledger` 与成本 |
| **C-4** | **`n_model_calls ≤ 7`**（6 次决策 + 1 次额外终态；重试占用该额度） |
| **C-5** | `len(per_call_visual_tokens) == n_model_calls == len(call_ledger)` |
| **C-6** | `events ≤ 7`；`ACT-STOP` 恰 1 条且仅作为最后一条 |
| **C-7** | **P1 特例**：`n_model_calls ≤ 1`，**解析失败不得重试**（重试即判 `C4_INVALID`） |
| **C-8** | 若重试会突破 `n_model_calls = 7` → 该动作判 `INVALID_MODEL_OUTPUT`，由 L4 直接进入 `rule_only` 终态 |

## 5. 预算执行的硬规则## 5. 预算执行的硬规则## 5. 预算执行的硬规则（v3.1，P0-7）

| 情形 | 处理 |
|---|---|
| 下一动作成本 > 剩余 `C_agent` | **拒绝**：`status = REJECTED_BUDGET`，**不执行**，立即进入合法终态 |
| 视觉 token 将超 `V_max_episode` | 同上（`REJECTED_BUDGET`） |
| 单次调用 > 512 token | 同上 |
| 去重命中 | 成本 0，但仍记 `latency_ms` |
| 模型重试（JSON 解析失败） | 成本**计入**，最多 1 次 |
| **禁止** | 超预算执行、事后追认成本、"先做再算" |

> E11-0 判据第 10 条：**超预算执行次数必须为 0**。

---

## 6. Table 4 结构

| 方法 | 预算 | **Base** | **Incremental** | **Total** | 平均动作数 | P50 (ms) | P95 (ms) | 峰值显存 (MB) | GFLOPs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P0 CV-A1 | — | 1.00 | 0.00 | 1.00 | 0 | 实测 | 实测 | 实测 | 实测 |
| P1 Static MLLM | `B*` | 1.00 | 实测 | 实测 | 1 | | | | |
| P2 Rule Agent | 1/2/4/6/8 | 1.00 | | | | | | | |
| **P3 Pooled-Visual** | 1/2/4/6/8 | 1.00 | **含 Vision Encoder** | | | | | | |
| **P4 MLLM Agent** | `B*` + 1/2/4/6/8 | 1.00 | **含 Qwen（ACT-STOP 按 same_call/extra_call/rule_only 分路径）** | | | | | | |
| P5 Random | 1/2/4/6/8 | 1.00 | | | | | | | |
| P6 Oracle（非方法） | — | 1.00 | | | | | | | |

**脚注强制**：`B` 为增量预算；`Total = Base + Incremental` 逐行对账；未实测标 `ESTIMATED`；离线成本单列。

---

## 7. 离线成本

| 项 | 内容 | 报告 |
|---|---|---|
| DINO patch 缓存 | 9,613 × 256×768 fp16 | GPU 小时 + 磁盘 |
| 3×3 增强器 | 4 折 × 400 步 | GPU 分钟/折 |
| 证据 MLP | 4 折 × 400 epoch | CPU 秒/折 |
| 卡片预生成 | 每 (query,candidate) 一次 | CPU 小时 + 磁盘 |
| **内层嵌套重训** | 4 外层 × 3 轮 = **12 次** + **4 次方案 B 重拟合** | GPU 小时（**必须单列**） |

> 嵌套 + 方案 B 使训练成本约为单次训练的 **4 倍**，须在正文写明。

---

## 8. FLOPs 估算

| 组件 | 估算 | 备注 |
|---|---|---|
| Chamfer | `2×256×256×768 ≈ 1.01e8` FLOPs/对 × 5 | 每 `ACT-LOCAL` |
| Vision Encoder | 按 Qwen ViT 配置估算，**ESTIMATED** | P3/P4 均计入 |
| Qwen LM 前向 | `2 × 参数量 × 序列长`，**ESTIMATED** | 视觉 token 与文本 token 分开计 |
| 8 维 MLP | 可忽略 | 在线 |

**视觉 token（P0-2）**：单次 ≤ **512**，episode ≤ **1536**；Table 4 报**实际累计量**。

---

## 9. GPU 恢复后 E11-0 的四阶段（v3.1）

| 阶段 | 内容 | 产物 |
|---|---|---|
| **S1 环境** | torch/transformers/CUDA、GPU 型号、显存、驱动 | `env.json` |
| **S2 模型与视觉通路** | Qwen 加载（eval、无梯度）；卡片→视觉编码器真实前向；单图 token 数实测 | `model_load.json`、`vision_path.json` |
| **S3 协议与重放** | JSON Schema 正反例；分层输出；120 排列等变；Q/S 互换；ActionEvent 重放；Evidence ID 去重；初始状态一致 | `schema_check.json`、`equivariance.json`、`replay.json` |
| **S4 成本与合规** | 四类证据动作 + Qwen 推理 + 终态开销；`Qwen/CV-A1` 比值；封存计数；SHA256 | `cost_baseline.json`、`compliance.json`、`sha256_manifest.json` |
| **汇总** | 四阶段结论、失败项、是否放行 E11-1 | **`REPORT.md`** |

**`preflight/` = 9 份 JSON + 1 份 `REPORT.md`**：
`env.json`、`model_load.json`、`vision_path.json`、`schema_check.json`、`equivariance.json`、
`replay.json`、`cost_baseline.json`、`compliance.json`、`sha256_manifest.json` + `REPORT.md`。

**第一优先判据**：`Qwen 单次决策成本 / CV-A1 单次推理成本` 是否落在 `B={1,2,4,6,8}` 的可行域。
若比值 > 8 → `B` 需重新标定并**在 E11-1 之前**提交修订，不得带病进入 Pilot。

---

## 10. 报告纪律

1. 任何"更快/更省"必须给 Base / Incremental / Total 三列 + 同预算对照；
2. 不得只报 Total 隐藏 Base；
3. 不得把"平均动作数"当"计算预算"；
4. 实测与估算视觉可分（`ESTIMATED` 标记）；
5. 离线成本必须在正文或附录出现。
