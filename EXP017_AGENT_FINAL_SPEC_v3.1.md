<!-- SUPERSEDED by EXP017_AGENT_FINAL_SPEC_v3.1.1.md -->

# EXP017_AGENT_FINAL_SPEC v3.1（**已被 v3.1.1 取代**）

> 本文件为 v3.1，已被 `EXP017_AGENT_FINAL_SPEC_v3.1.1.md` 取代，不得作为执行依据。保留留痕。

# EXP017_AGENT_FINAL_SPEC v3.1 — 证据条件化多模态智能体（第一版修订，待复审）

| 项 | 值 |
|---|---|
| 状态 | **v3.1（仅文档/Schema/协议修订；零 GPU、无权重加载、无前向/微基准）** |
| 取代 | v1 `EXP011_FINAL_SPEC.md`（作废）、v2 `EXP017_AGENT_FINAL_SPEC.md`（取代）、v3 `EXP017_AGENT_FINAL_SPEC_v3.md`（取代） |
| 实验编号 | `exp_017_agent` |
| 数据协议 | `CC_core` 118 类 / 9,331 OOF / 4 折 Source-LOSO / 原冻结 5-shot 支持集 |
| 封存 | `exp_017_agent` **全程零访问** `val_agent`、HUST-OBC `Y` 源、**`test_frozen`** |
| QLoRA | **全程不授权**（任何 LoRA/QLoRA/adapter 均禁止） |
| 配套规范 | `experiments/exp_017_agent/spec/`：`Agent_Action_Schema.json`、`evidence_card_generation.md`、`nested_validation_protocol.md`、`cost_accounting_protocol.md` |

> 本文件不含任何已完成的 Agent 结果。`exp_017_agent` **尚未运行**。

---

## 0. v3.1 修订索引（对应 GPT 复审意见）

| 编号 | 修订摘要 | 落点 |
|---|---|---|
| **P0-1** | P3 更名 **`Pooled-Visual Policy Baseline`**；保留冻结 Qwen Vision Encoder 表示 + 固定 `mean⊕max` 池化；**Vision Encoder 开销计入成本**；C2 明确为"完整视觉 token 推理 vs 池化视觉策略"的差异 | §3.2、§8.3、§11.1 |
| **P0-2** | **Episode 级单查询视觉 token 上限**；区分 Card 数 / 图像数 / 视觉 token 数；P1 与 P4 初始候选**完全一致**；**主静态对照取与 P1 实际单次成本匹配的预算点**，其余 `B` 点仅作曲线 | §4、§8.3 |
| **P0-3** | Patch 对改为 **`(support_id, q_idx, s_idx)`**；排序键冻结 `(-similarity, support_id, q_idx, s_idx)`；卡片图像/Token 计法明确；两项等变性独立检验 | `evidence_card_generation.md`、§4.3 |
| **P0-4** | `ACT-VERIFY` 首版仅同候选两条 `LOCAL_MATCH`；`mean_patch_vec` 与 `d_sc` 统计口径；`w` 的监督目标与正则/选参；`τ_c` 纳入内层 OOF | §5.3、`nested_validation_protocol.md` §5 |
| **P0-5** | 外层评测采用**方案 B**（冻结内层配置 → 在**全部三个内层来源**上重拟合最终模型/策略头）；每折**独立维护** inner OOF；Pilot ≥2,000 去重；H1a/H1b 的 `q25` 由内层分位数**分别冻结** | `nested_validation_protocol.md` §2、§3、§6 |
| **P0-6** | 新增 **`AgentDecision` 根对象**；动作参数 `oneOf`/`if-then` 约束；`tool_result_hashes`/`raw_model_response`/`normalized_output` 必填；非 Qwen 基线字段 `null`/`N/A` 规则；**分层输出 Action Head + Terminal Head** | `Agent_Action_Schema.json`、§5.5 |
| **P0-7** | `ACT-STOP` 计入 **Qwen 推理成本**；P3 计入 **Vision Encoder 成本**；**预算不足直接拒绝并进入合法终态（严禁超预算执行）**；GPU 恢复后 E11-0 优先实测 `Qwen 单次决策成本 / CV-A1 单次推理成本` 是否落在 `B` 可行域 | `cost_accounting_protocol.md`、§10 |
| **统计** | `SelectiveAccuracy(90% coverage)` 计算规则；C1–C5 **统一 Holm–Bonferroni**（或显式标注探索性）；90% Coverage 风险比较补配对 Group-Cluster Bootstrap CI | §8.1、§8.4、§11 |
| **合规** | 明确 `exp_017_agent` 全程零访问 `test_frozen`；E11-0 分四阶段并给出 `preflight/` **8 份审计文件**清单 | §10、§13 |

---

## 1. 研究问题与假设

**问题**：冻结 DINOv2 + 冻结 5-shot 支持集下，以**确定性视觉证据卡**为条件、受预算约束的智能体，
能否超过最强纯 CV 基线 **CV-A1 = 0.7945 / 0.7994（seed42）**，且增益可归因于**证据推理**而非容量？

**配对口径（硬规则）**：显著性检验一律用 **seed42 逐样本预测**做配对 bootstrap（**8,637** 个 OOF 簇）；
三种子均值（0.7948 ± 0.0004）仅作稳定性补充。

### 1.1 假设

| 编号 | 假设 | 子集 / 指标 |
|---|---|---|
| **H1a** | 纠错 | 子集 A = {CV-A1 错 ∧ 真类∈Top-5 ∧ A1 margin ≤ **`q25_A`**}；**Rescue Rate** |
| **H1b** | 保真 | 子集 B = {CV-A1 对 ∧ A1 margin ≤ **`q25_B`**}；**Preservation Rate**、**Damage Rate ≤ 5%** |
| **H2** | 预算化主动取证 > 静态单次 / 规则 / 池化视觉策略 | P4 vs P1/P2/P3，Δ ≥ +0.5 pp 且 CI 下界 > 0 |
| **H3** | 证据驱动弃权降低选择性风险 | 90% coverage 时 Selective Risk 显著低于内层校准的 A1 阈值策略 |

> `q25_A` 与 `q25_B` **分别**由内层经验分位数冻结（不是同一阈值）；见 `nested_validation_protocol.md` §3.3。
> H1a/H1b **必须同时报告**。

---

## 2. 架构

```
L4 执行层：状态机 / 预算 / 动作分发 / 分层输出（Action Head + Terminal Head）
      ▲ AgentDecision（受约束 JSON，见 Agent_Action_Schema.json）
L3 Qwen2.5-VL-7B-Instruct（冻结）：Vision Encoder + LM 头
      ▲ ①Visual Evidence Cards（真实图像） ②规范化文本字段
L2 证据记忆：Evidence（递归不可变）+ EvidenceAccessLog + ActionEvent
      ▲
L1 DINOv2-B/14（冻结）：z(512) / patch(256×768) / 双向互近邻匹配
```

---

## 3. 视觉输入接口

### 3.1 证据卡（详见 `evidence_card_generation.md`）

| 字段 | 内容 |
|---|---|
| `query_crop` / `support_crop` | 28×28 裁剪 → bicubic 3× → 84×84 |
| `overlay` | 查询裁剪 + 1 px 红线 + 5 px 十字 + **无文字** |
| `patch_pairs` | **`(support_id, query_patch_index, support_patch_index)`** 三元组，Top-5 |
| `scores` | `r_free`、`r_pos`、`a1_score`、`a1_margin`（12 位有效数字） |
| `sha256` | 卡片字节级哈希 |

### 3.2 **P3 = `Pooled-Visual Policy Baseline`**（P0-1 采纳方案一）

| 项 | P3 | P4 |
|---|---|---|
| 视觉来源 | **同一冻结 Qwen Vision Encoder** 输出的视觉 token 池 | 同左 |
| 池化 | **固定、无参数** `mean ⊕ max` → `2·d_v` | 不池化（token 直接进 LM） |
| 结构化输入 | 卡片 `scores` + `patch_pairs` 固定展平 | 同左 |
| 决策头 | `MLP(2d_v + d_struct → 128 → 6)`，**分层输出**（动作 3 类 × 终态 3 类，见 §5.5） | Qwen LM 头 + 受约束 JSON，**同样分层** |
| 可训练参数 | MLP 头（内层 train 拟合） | 无（Qwen 冻结） |
| **成本计入** | **必须计入 Vision Encoder 前向**（与 P4 同源） | 计入 |
| 动作空间 / 预算 / 停止规则 | 完全相同 | 同左 |

**"同信息"四条可审计判据**：同一 `card_id`/`sha256` 集合、同一数值 JSON、同一 `V_max`、差异仅在决策头。

**C2 的精确含义（P0-1）**：P4 vs P3 = **"完整视觉 token 序列 + LM 推理"** 与 **"同一视觉表示的池化 + MLP 策略"** 的差异。
因此 C2 通过 = 完整视觉推理有独立价值；C2 未过 = 增益来自信息与预算而非 LLM 的视觉推理。

### 3.3 内层训练隔离

- P3 头仅由内层 **train** 来源拟合；val 仅用于选正则；外层零参与；
- 视觉池化**无参数**（禁训练）；
- P3 与 P4 使用**同版本** Prompt 与展平模板。

---

## 4. Episode 级视觉预算（P0-2）

### 4.1 三种计量必须分开

| 计量 | 符号 | 上限 |
|---|---|---|
| **Card 数**（每张卡 3 图） | `N_card` | ≤ **6** / episode |
| **实际图像数** | `N_img` | ≤ **18** / episode，且 ≤ **3** / 单次调用 |
| **视觉 token 数** | `V_used` | ≤ **`V_max_episode = 1536`** / **episode**（**不是单次**） |

> v3 的 `V_max` 是"单次调用"上限；v3.1 改为 **Episode 级单查询上限**，并**同时**保留单次 ≤512 的限制（3 图 ≈ 512 token/次 × 3 次 = 1536）。

### 4.2 P1 与 P4 的初始候选一致性

- 两者初始候选**完全一致**：均为 CV-A1 的 Top-5（`ACT-EXPAND` 默认关闭，见 §7.2）；
- P1 单次调用若因 `V_max` 需截断候选，**截断规则对 P4 同样生效**（同 `a1_score` 降序、同 K）；
- 截断必须记录在 `AgentDecision.truncated`。

### 4.3 主静态对照的预算点（P0-2）

- **主对照（C4：P4 vs P1）取"与 P1 实际单次成本匹配"的预算点** `B*`，即 `B* = C_agent(P1)` 实测值（向上取整到最近的 `B` 元素）；
- 其余 `B ∈ {1,2,4,6,8}` 仅用于**曲线**（F6），不得用于主表显著性；
- `B*` 在 E11-0 实测后写入 `preflight/cost_baseline.json`，**冻结后不得更改**。

---

## 5. 动作、证据与事件

### 5.1 五类动作

| 动作 | 语义 | 产出证据 | 前置 |
|---|---|---|---|
| `ACT-EXPAND` | 候选扩展（**默认关闭**） | 无 | 仅当 `expand_enabled=True` |
| `ACT-RETRIEVE` | 检索 5 张支持样本 | `SUPPORT_RETRIEVAL` | 该候选未检索 |
| `ACT-LOCAL` | 局部匹配 | `LOCAL_MATCH` + 卡片 | 已 `ACT-RETRIEVE` |
| `ACT-VERIFY` | 冲突核验（仅 `LOCAL_MATCH` 对） | `CONFLICT` | 该候选 ≥2 条 `LOCAL_MATCH` |
| `ACT-STOP` | 终态 | **无** | 预算/步数耗尽或置信达标 |

### 5.2 Evidence ID 与去重（P0-6）

```
evidence_id = "E" + sha256(canonical({kind, candidate, query_id, sorted(support_ids),
                                      canonical_action_params, tool_version}))[:32]   # 128 bit
dedup_key   = (action, candidate, canonical_input_evidence_ids, canonical_action_params)
```

`canonical(x)` = `json.dumps(sort_keys=True, separators=(',',':'), ensure_ascii=False, allow_nan=False)`，浮点 **12 位有效数字**。
Payload **递归不可变**（frozen + MappingProxyType + tuple）。去重命中 → 返回既有 ID、写 `EvidenceAccessLog`、**成本计 0**。

### 5.3 `ACT-VERIFY`（P0-4 细化）

**范围**：仅同候选的两条 `LOCAL_MATCH` 证据。

**`mean_patch_vec` 定义**（从冻结 DINOv2 patch 缓存提取，不重算特征）：

```
对证据 e 的 patch_pairs P = {(support_id s_k, q_idx i_k, s_idx j_k)}：
    mean_patch_vec(e) = mean_k [ (F_q[i_k] ⊕ F_s{j_k}[j_k]) / 2 ]   ∈ R^768
其中 F_q、F_s 为 16×16×768 的 patch 特征（frozen cache），逐 patch L2 归一化后再平均。
```

**三路冲突**：

```
d_ch = 1 − cos(mean_patch_vec(e1), mean_patch_vec(e2))          # ∈ [0,2]
d_rk = |rank_{e1}(c) − rank_{e2}(c)| / 4                        # 候选内排名差，∈ [0,1]
d_sc = |z_inner(e1.scalar) − z_inner(e2.scalar)|                 # ★ 用内层 train 的均值/方差标准化
conflict = w1·d_ch + w2·d_rk + w3·d_sc
```

**`w` 的拟合（P0-4）**：

| 项 | 规范 |
|---|---|
| 监督目标 | **该候选是否错误**（binary：`c ≠ y`），标签只在**内层 train** 上可用 |
| 模型 | 逻辑回归（3 特征 + 截距）+ **L2 正则** |
| 正则强度 | `λ ∈ {1e-4, 1e-3, 1e-2}`，由内层 **val** 选择（按 log-loss） |
| 输出 | `w = (w1,w2,w3)` 冻结写入 `conflict_weights.json` |
| 禁止 | 用外层标签、用无监督拟合、跨折复用 |

**`τ_c`（P0-4）**：**纳入内层 OOF 选择**——候选值为内层 conflict 分的经验分位数 `{q50, q60, q70, q80, q90}`，
与 `τ_hi/τ_lo/δ` 一起在 §6 的同一目标函数下联合选择；若联合选择不稳定（跨内层轮次方差 > 0.1），
则退化为**固定规则** `τ_c = q70`（在内层冻结、不得再调）。

### 5.4 `ActionEvent` 重放字段（P0-6）

必填 18 项：`event_id`、`step_id`、`action`、`input_evidence_ids`、`output_evidence_ids`、`candidate_ids`、`action_params`、`cost`、`latency_ms`、`status`、
`input_state_hash`、`output_state_hash`、`visual_card_hashes`、`tool_result_hashes`、`feature_version`、`tool_version`、`model_version`、`prompt_hash`、`decoding_config`、`raw_model_response`、`normalized_output`。

**非 Qwen 基线（P2/P3/P5）的字段规则**：`model_version = "N/A"`、`prompt_hash = null`、`decoding_config = null`、
`raw_model_response = null`、`normalized_output = null`，但 **`tool_result_hashes` 与 `visual_card_hashes` 仍必填**。

### 5.5 **分层输出：Action Head + Terminal Head**（P0-6）

`AgentDecision` 是**单一**受约束 JSON，内含**两级决策**：

```json
{
  "action_head": { "action": "ACT-LOCAL", "params": {"candidate": 12, "support_ids": [1,3]} },
  "terminal_head": { "should_stop": false, "terminal": null, "decision": null, "p_cal": 0.42 }
}
```

- `terminal_head.should_stop = true` 时，`action` 必须为 `ACT-STOP`，且 `terminal ∈ {COMMIT, ABSTAIN, FALLBACK_CV}`；
- `should_stop = false` 时，`terminal` 与 `decision` 必须为 `null`；
- 该校验由 `Agent_Action_Schema.json` 的 `if-then` 强制。

---

## 6. 预算与停止

| 项 | 值 |
|---|---|
| 最大步数 | 6（不含终态） |
| 增量预算 `C_agent` | `B ∈ {1, 2, 4, 6, 8}`（CV-A1 = 1.0） |
| 置信停止 | `p_cal ≥ τ_hi` ∧ `a1_margin ≥ δ` → `COMMIT` |
| 低置信 | `p_cal < τ_lo` ∧ 证据数 ≥ 3 → `ABSTAIN` |
| 强制停止 | 预算/步数/token 耗尽 → `FALLBACK_CV` |
| **超预算动作** | **直接拒绝**（`status = REJECTED_BUDGET`）并进入合法终态，**严禁**超预算执行（P0-7） |
| 阈值 | 内层 OOF；`δ`、`τ_c` 用内层分位数 |

**校准置信度**：内层拟合的 5 参数线性模型 + sigmoid；输入 `[a1_margin, n_valid_evidence, conflict, logit(p_c3), rank_disagreement]`。
Qwen 自报 confidence **不得**直接当概率。

---

## 7. 对照矩阵

### 7.1 P0–P6

| 编号 | 方法 | 作用 |
|---|---|---|
| **P0** | CV-A1 | 主基线 |
| **P1** | Static-Evidence MLLM（单次调用） | 检验多轮必要性 |
| **P2** | Rule-based Agent（阈值驱动） | 检验 LLM 决策必要性 |
| **P3** | **`Pooled-Visual Policy Baseline`** | **最关键对照（C2）** |
| **P4** | Proposed MLLM Agent | 主方法 |
| **P5** | Random-Agent | 下界 |
| **P6** | **Oracle（上界，非方法）** | 可纠错空间；标注 `ORACLE — not a method` |

**命名纪律**：P3 为 **`Pooled-Visual Policy Baseline`**，不称"参数量匹配"。

### 7.2 `ACT-EXPAND`

**默认关闭**（候选固定 CV-A1 Top-5）。若保留：8 候选 A1 评分完整 + 静态 Top-8 对照 + Recall/Oracle + 证明非范围扩大，四者缺一不可。

---

## 8. 指标与统计

### 8.1 覆盖与选择性（P0-10 统一）

```
Coverage           = ( #COMMIT + #FALLBACK_CV ) / N
Selective Accuracy = 正确数 / ( #COMMIT + #FALLBACK_CV )
Selective Risk     = 1 − Selective Accuracy
Abstention Rate    = #ABSTAIN / N
Fallback Rate      = #FALLBACK_CV / N
Full Macro-F1      = 全 N 计算（ABSTAIN 一律计错）
```

**`SelectiveAccuracy(90% coverage)` 计算规则（P0-10 明确）**：
1. 按 `p_cal` **降序**排序全部询价；
2. 取前 `⌈0.9·N⌉` 个作为覆盖集；
3. 在该子集上计算准确率（`ABSTAIN` 不计入覆盖集，若覆盖内出现 `ABSTAIN` 则按 `p_cal` 顺延补足到 `⌈0.9·N⌉` 个非弃权样本）；
4. 若可用非弃权样本不足，则记为 `undefined` 并报告实际覆盖率。

### 8.2 Table 1 口径

| 列 | 定义 |
|---|---|
| Macro-F1 / Top-1 | 常规 |
| Top-5 Conditional Acc | 真类∈Top-5 子集准确率 |
| **Rescue** | `#(CV-A1 错 ∧ 本方法对)` —— **对照 CV-A1**（非 C3） |
| **Damage** | `#(CV-A1 对 ∧ 本方法错)`，含 `ABSTAIN` 计错 |
| **Net** | `Rescue − Damage` |
| ECE | 15 bin，基于 **`p_cal`**；未校准 confidence 不算 ECE |
| Coverage / Selective Risk | §8.1 |

> **口径纪律**：exp_010a/014 的 R/D 相对 **C3**；本表相对 **CV-A1**，不可混引。

### 8.3 成本（P0-5 / P0-7）

三账 `C_base / C_agent / C_total`，详见 `cost_accounting_protocol.md`：
- **P3 必须计入 Vision Encoder 前向**；
- **`ACT-STOP` 必须计入该步的 Qwen 推理成本**；
- `B` 为**增量**预算；`C_offline` 单列。

### 8.4 统计（P0-10）

| 项 | 规定 |
|---|---|
| 主检验 | 配对 Group-Cluster Bootstrap（`group_id` 聚类，2,000 次，**8,637** 簇） |
| 报告 | Δ + 95% CI |
| **多重比较** | **C1–C5 全部纳入 Holm–Bonferroni**（α=0.05）；若某比较为探索性，必须在表中**显式标注 `EXPLORATORY`** 且不参与主结论 |
| **90% Coverage 风险比较** | 必须给**配对 Group-Cluster Bootstrap 的 CI**（不是仅点估计） |
| 禁用 | 单种子 CI 代表多种子均值；三 seed 均值与单 seed 方法配对 |

---

## 9. 表与图（不扩张）

| 项 | 变更 |
|---|---|
| F2 | HUST 官方 G = **16,259**；第三方 5,019 单列 |
| F4 | **DINO-grounded Patch Evidence Map**；关键 vs 同面积随机遮挡配对比较 |
| F5 | 轨迹由 `ActionEvent` 重放生成 |
| F6 | 横轴 `B={1,2,4,6,8}`，并标出 `B*` 主对照点 |
| **Table 5** | 新增 **Text-only vs Visual Evidence Cards** 消融行 |

---

## 10. GATE E11-0（定义；本轮不执行）

### 10.1 四阶段（GPU 恢复后执行）

| 阶段 | 内容 | 产物 |
|---|---|---|
| **S1 环境与硬件** | Python/torch/transformers 版本、GPU 型号与显存、CUDA 可用性 | `preflight/env.json` |
| **S2 模型与视觉通路** | Qwen 加载（eval、无梯度）、卡片→视觉编码器真实前向、`V_max` 实测 token 数 | `preflight/model_load.json`、`preflight/vision_path.json` |
| **S3 协议与重放** | JSON Schema 校验、`AgentDecision` 分层输出、候选 120 排列等变、Q/S 互换、`ActionEvent` 重放、Evidence ID 去重、初始状态一致性 | `preflight/schema_check.json`、`preflight/equivariance.json`、`preflight/replay.json` |
| **S4 成本与合规** | 四类证据动作 + Qwen 推理 + 终态执行开销；**`Qwen 单次决策成本 / CV-A1 单次推理成本` 比值**；封存计数；SHA256 | `preflight/cost_baseline.json`、`preflight/compliance.json`、`preflight/sha256_manifest.json` |

### 10.2 `preflight/` 8 份审计文件清单

```
experiments/exp_017_agent/preflight/
├── env.json                  # S1
├── model_load.json           # S2
├── vision_path.json          # S2
├── schema_check.json         # S3
├── equivariance.json         # S3
├── replay.json               # S3
├── cost_baseline.json        # S4（含 T_A1、B* 与 Qwen/CV-A1 比值）
├── compliance.json           # S4（封存访问计数）
└── sha256_manifest.json      # S4（支持集/缓存/组件/清单）
```

### 10.3 判据

| # | 判据 |
|---|---|
| 1 | 视觉通路真实前向成功；单次 ≤512 token、episode ≤1536 |
| 2 | Text-only 与 Visual-Cards 双路可运行，字段与图像同源 |
| 3 | 候选 120 排列等变率 **≥0.99** |
| 4 | Query/Support Swap：`r_free` 双向差 **≤1e-6** |
| 5 | JSON Schema 解析成功率 ≥99.5%；非法引用 100% 拦截 |
| 6 | `AgentDecision` 分层输出：`should_stop=true` 时 `action` 必为 `ACT-STOP` 且 `terminal` 非空（100%） |
| 7 | `ActionEvent` 重放状态链一致率 **100%** |
| 8 | Evidence ID 去重 100%，重复请求成本 0 |
| 9 | `a1_pred` 与 CV-A1 逐条一致（9,331） |
| 10 | **超预算动作被拒绝（REJECTED_BUDGET）且进入合法终态，超预算执行为 0** |
| 11 | 封存访问计数 = 0（`Y`/`val_agent`/`test_frozen`） |
| 12 | SHA256 全部一致 |

> **GPU 恢复后第一优先**：实测 `Qwen 单次决策成本 / CV-A1 单次推理成本`，判断是否落在 `B={1,2,4,6,8}` 可行域；
> 若比值 > 8，则 `B` 需重新标定并**在 E11-1 前**提交修订，不得带病进入 Pilot。

---

## 11. GATE E11-1 / E11-2 / E11-3（预登记）

### 11.1 E11-1 内层 Pilot（≥2,000 独立 `query_id`）

| 编号 | 比较 | 阈值 | 校正 |
|---|---|---|---|
| **C1** | P4 vs P0 | Δ ≥ +1.0 pp，CI>0 | **Holm** |
| **C2** | **P4 vs P3（Pooled-Visual）** | Δ ≥ **+0.5 pp**，CI>0 | **Holm** |
| **C3** | P4 vs P2 | Δ ≥ +0.5 pp | **Holm** |
| **C4** | P4 vs P1（在 `B*` 点） | Δ ≥ +0.5 pp | **Holm** |
| **C5** | P4 vs P5 | Δ ≥ +1.0 pp | **Holm** |
| **C6** | H1b Damage Rate | ≤ 5% | — |
| **C7** | 预算对齐 | `C_agent` 差 ≤ 10% | — |
| **C8** | Tail | ≥ −0.5 pp | — |

### 11.2 E11-2 四折全量（外层只评一次）

C1 ≥ +1.0 pp（Holm 后）｜Top-1 ≥ −0.5 pp｜Tail ≥ −1.0 pp｜源正 ≥ 3/4｜Abstention ≤ 30%｜
90% Coverage 风险显著低于校准 A1（含 CI）｜高置信子集不下降。

### 11.3 E11-3 机制归因

**C2**（P4 vs P3）Δ ≥ +0.5 pp 且 CI>0（Holm 后）｜C5 Δ ≥ +1.0 pp｜F4 遮挡 `Δ_key−Δ_rand` CI>0｜F5 重放 100%。

**写作纪律**：C2 未过 → 只能报告"增益来自信息与预算，而非 LLM 的视觉推理"；不得宣称 MLLM 不可替代。

---

## 12. 止损（预登记）

| 条件 | 动作 |
|---|---|
| E11-0 任一项失败 | 停 |
| Pilot C1 ≤ 0 或 C2 ≤ 0 | 停 |
| Pilot Δ ∈ (0, +0.3 pp) | 允许 1 次协议修正，仍不达则停 |
| 全量 CI 跨 0 | 停 |
| Abstention > 30% 或 Tail 退化 > 1 pp | 停，回退 CV-A1 |

---

## 13. 合规声明

- `exp_017_agent` **全程零访问** `val_agent`、HUST-OBC `Y` 源、**`test_frozen`**；
- 不修改冻结支持集与 `exp_011`–`exp_016` 历史结果；
- 不扩张六图五表、不新增研究模块；
- **本轮零 GPU**：无 CUDA 初始化、无权重加载、无前向、无延迟测量。

---

## 附录 A：数字来源

| 数字 | 来源 |
|---|---|
| CV-A1 0.794501 / 0.799378；三种子 0.7948 ± 0.0004 | `experiments/exp_012/metrics/exp012_summary.json` |
| C3 0.713334 / 0.716108；分折 | `experiments/exp_009b/audit/baseline_recomputed.json` |
| B7b 0.767798 / 0.772157 | `experiments/exp_010b/audit/baseline_audit.json` |
| 归因 +8.12 pp、交互 +1.31 pp | `experiments/exp_014/metrics/exp014_attribution.json` |
| 142/129/118、443、8,949、6 组 SHA | `experiments/exp_007_crosscarrier_data_audit/gate_x1_summary.json` |
| **8,637** OOF 簇 | 复算 `experiments/exp_009b/pilot/c3_oof_predictions.npz` |
| HUST G = 16,259；总计 140,053 | `dataset_inventory/DATASET_INVENTORY.md` §1.2 |
| 第三方 5,019（不参与） | 同上 |

## 附录 B：版本关系

| 版本 | 文件 | 状态 |
|---|---|---|
| v1 | `EXP011_FINAL_SPEC.md` | 作废（保留） |
| v2 | `EXP017_AGENT_FINAL_SPEC.md` | 被取代（保留） |
| v3 | `EXP017_AGENT_FINAL_SPEC_v3.md` | 被取代（保留） |
| **v3.1** | **本文件** | **待复审** |
