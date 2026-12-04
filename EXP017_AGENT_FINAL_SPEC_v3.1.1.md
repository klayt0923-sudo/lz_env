<!-- SUPERSEDED by EXP017_AGENT_FINAL_SPEC_v3.1.2.md -->

# EXP017_AGENT_FINAL_SPEC v3.1.1（**已被 v3.1.2 取代**）

> 本文件为 v3.1.1，已被 `EXP017_AGENT_FINAL_SPEC_v3.1.2.md` 取代，不得作为执行依据。保留留痕。

# EXP017_AGENT_FINAL_SPEC v3.1.1 — 证据条件化多模态智能体（小幅修订，待复审）

| 项 | 值 |
|---|---|
| 状态 | **v3.1.1（仅文档/Schema/协议；零 GPU、无权重加载、无前向/微基准）** |
| 取代 | v1（作废）→ v2 → v3 → v3.1（均被取代，保留留痕） |
| 实验编号 | `exp_017_agent` |
| 数据协议 | `CC_core` 118 类 / 9,331 OOF / 4 折 Source-LOSO / 原冻结 5-shot 支持集 |
| 封存 | `exp_017_agent` **全程零访问** `val_agent`、HUST-OBC `Y` 源、**`test_frozen`** |
| QLoRA | **全程不授权** |
| 配套规范 | `experiments/exp_017_agent/spec/`：`Agent_Action_Schema.json`、`evidence_card_generation.md`、`nested_validation_protocol.md`、`cost_accounting_protocol.md` |

> 本文件不含任何已完成的 Agent 结果。`exp_017_agent` **尚未运行**；E11-0 **尚未执行**。

---

## 0. v3.1.1 修订索引

| 编号 | 修订 | 落点 |
|---|---|---|
| **P0-1** | P1/P4 **视觉预算公平性**：Card / 图像 / Token 三级计数；同初始候选、同可访问卡片集、同 Episode Token 总预算；双方记录累计量；Qwen 单次装不下时 P4 Episode 预算受限于 P1 单次实际 | §4、`evidence_card_generation.md` §5.2、`cost_accounting_protocol.md` §4.3 |
| **P0-2** | `B*` **仅为上限与 F6 节点**；C4 须实测满足四项前置（`C_agent` 差 ≤10%、同 Token 上限、同初始证据与候选、同停止规则）；**P1 实测 > 8 单位即停步重审** | `cost_accounting_protocol.md` §4.1–4.4、§11 |
| **P0-3** | Schema：`AgentDecision` 根对象；`oneOf` + `if-then-else` 强制**动作参数互斥**；**移除 `ActionParams` 中的 `terminal/decision`**；`ACT-STOP` 空参数；`decision_source` 约束三终态（`FALLBACK_CV → "a1"` 且必须等于 `a1_pred`）；**21 个必填字段**（正文已统一）；非 Qwen 基线 `null`/`N/A`；附正反例 | `Agent_Action_Schema.json`、§5.4–5.5 |
| **P0-4** | `q25_A` / `q25_B` **均取自各外层折专属 inner OOF**；列明四类禁用来源；写入 `frozen_thresholds.json` | `nested_validation_protocol.md` §3.3 |
| **P0-5** | P3 的 `MLP(…→128→6)` = **3 非终态 + 3 终态**；`should_stop` 由冻结校准置信度 + 阈值规则确定；`should_stop=true` 强制 `ACT-STOP`，否则三选一；P4 遵循**同一外部执行规则** | §3.2、§5.5 |
| **P1-1** | 区分 `Evidence` 与 `VisualEvidenceCard`（1 卡 = 3 图）；计数核对 | `evidence_card_generation.md` §5.2、Schema `VisualEvidenceCard` |
| **P1-2** | 统一向量加法与缓存索引；`d_sc` 内层 z-score；`w` 监督目标与 `τ_c` 规则 | §5.3、`evidence_card_generation.md` §2 |
| **P1-3** | E11-0 审计清单 = **9 份 JSON + `preflight/REPORT.md`**；**克制表述 C2** | §10、§11 |

---

## 1. 研究问题与假设

**问题**：冻结 DINOv2 + 冻结 5-shot 支持集下，以确定性视觉证据卡为条件、受预算约束的智能体，
能否超过 **CV-A1 = 0.7945 / 0.7994（seed42）**，且增益可归因于**证据推理**而非容量？

**配对口径**：一律用 **seed42 逐样本预测**做配对 bootstrap（**8,637** 个 OOF 簇）；三种子均值仅作稳定性补充。

| 编号 | 假设 | 子集 / 指标 |
|---|---|---|
| **H1a** | 纠错 | 子集 A = {CV-A1 错 ∧ 真类∈Top-5 ∧ margin ≤ **`q25_A`**}；**Rescue Rate** |
| **H1b** | 保真 | 子集 B = {CV-A1 对 ∧ margin ≤ **`q25_B`**}；**Preservation Rate**、**Damage Rate ≤5%** |
| **H2** | 预算化主动取证 > 静态/规则/池化策略 | C1–C5（见 §11） |
| **H3** | 弃权降低选择性风险 | 90% coverage 时 Selective Risk 显著低于内层校准的 A1 阈值策略 |

`q25_A ≠ q25_B`，**分别冻结**，来源见 §P0-4 规则。

---

## 2. 架构

```
L4 执行层：状态机 / 预算 / 动作分发 / 分层输出
      ▲ AgentDecision（action_head + terminal_head + truncated）
L3 Qwen2.5-VL-7B-Instruct（冻结）：Vision Encoder + LM
      ▲ ①Visual Evidence Cards（真实图像）②规范化文本字段
L2 证据记忆：Evidence / VisualEvidenceCard / EvidenceAccessLog / ActionEvent
      ▲
L1 DINOv2-B/14（冻结）：z(512) / patch(256×768) / 双向互近邻
```

---

## 3. 视觉输入

### 3.1 证据卡（`evidence_card_generation.md`）

`query_crop` / `support_crop` / `overlay` 三张 84×84 图 + `patch_pairs`（三元组）+ `scores` + `sha256`。

### 3.2 P3 = `Pooled-Visual Policy Baseline`（P0-1 / P0-5）

| 项 | P3 | P4 |
|---|---|---|
| 视觉来源 | **同一冻结 Qwen Vision Encoder** 的视觉 token 池 | 同左 |
| 池化 | 固定无参数 `mean ⊕ max` → `2·d_v` | 不池化 |
| 结构化输入 | 卡片 `scores` + `patch_pairs` 展平（同模板） | 同左 |
| 决策头 | `MLP(2d_v + d_struct → 128 → 6)` | Qwen LM 头 + 受约束 JSON |
| **6 维输出的语义（P0-5）** | 前 3 = 非终态动作 `ACT-RETRIEVE / ACT-LOCAL / ACT-VERIFY`；后 3 = 终态 `COMMIT / ABSTAIN / FALLBACK_CV` | 同一语义，同一结构 |
| 成本 | **含 Vision Encoder** | 含 |
| 动作空间 / 预算 / 停止 | 完全相同 | 同左 |

**`should_stop` 的确定（P0-5，对 P3/P4 统一）**：

```
should_stop = ( p_cal ≥ τ_hi 且 a1_margin ≥ δ )  或  ( p_cal < τ_lo 且 有效证据数 ≥ 3 )
          或  ( 预算/步数/token 耗尽 )
```

- `should_stop = true` → `action` 必须为 `ACT-STOP`，`terminal` 从 3 个终态中按规则选：
  `p_cal ≥ τ_hi` → `COMMIT`；`p_cal < τ_lo` → `ABSTAIN`；耗尽 → `FALLBACK_CV`；
- `should_stop = false` → `action` ∈ {`ACT-RETRIEVE`, `ACT-LOCAL`, `ACT-VERIFY`}，`terminal = null`；
- **P4 不得自行改变该外部规则**（rule 由 L4 执行，不由 LLM 决定）。

**C2 的克制表述（P1-3）**：

> C2 检验的是"**完整视觉 token 序列 + LM 推理**"与"**同一视觉表示的池化 + MLP 策略**"之间的差异。
> C2 通过只说明在**该对照**下完整视觉序列带来增益；C2 未过只说明**在该对照下**池化策略已足够。
> **两者都不构成"LLM 不可替代/可替代"的一般性结论**，论文不得如此表述。

---

## 4. Episode 级视觉预算与公平性（P0-1）

### 4.1 三级计数（必须同时记录）

| 计量 | 符号 | 定义 | 上限 |
|---|---|---|---|
| 证据数 | `N_evidence` | `Evidence` 记录数 | 受动作数 ≤6 约束 |
| **Card 数** | `N_card` | 1 条 `LOCAL_MATCH` → 恰好 1 张卡 | ≤ 6 |
| **图像数** | `N_img` | **每卡 3 图** | ≤ 18；单次 ≤ 3 |
| **视觉 token** | `V_used` | 每图 token × `N_img` | **≤ 1536 / episode**；单次 ≤ 512 |

`N_img = 3 × N_card` 为硬等式；`SUPPORT_RETRIEVAL` / `GLOBAL` / `CONFLICT` 证据**不产生卡片**。

### 4.2 P1 与 P4 的三项"相同"（公平性硬要求）

| # | 相同项 | 说明 |
|---|---|---|
| 1 | **同初始候选** | 均为 CV-A1 Top-5；若需截断，**同一规则**（`a1_score` 降序）并记 `truncated` |
| 2 | **同可访问 Evidence Card 集合** | 同一生成器、同一可见范围（不允许 P4 多看卡片） |
| 3 | **同 Episode Token 总预算** | `v_max_episode = 1536` 对两者相同 |

**记录要求**：P1 与 P4 的每个 episode 必须写 `visual_budget = {n_evidence, n_card, n_image, v_used, v_max_episode}`。

### 4.3 单次容量的现实约束

若 Qwen **单次调用**装不下与 P1 同量的证据（`V_used(P1) > 512`，被迫拆成多次）：

- **P4 的 Episode 预算受限于 P1 单次实际可用预算**：`V_used(P4) ≤ V_used(P1)`；
- 该受限预算点记为 `B*`；其余 `B ∈ {1,2,4,6,8}` 仅作 **F6 曲线**；
- 必须在报告中说明 `V_used(P1)` 的实测值与拆分次数。

---

## 5. 动作、证据与事件

### 5.1 五类动作与参数（互斥，P0-3）

| 动作 | 参数 | 说明 |
|---|---|---|
| `ACT-EXPAND` | `{k}` | **默认关闭**；`expand_enabled=false` 时 dispatcher 直接 `REJECTED_PRECONDITION` |
| `ACT-RETRIEVE` | `{candidate}` | |
| `ACT-LOCAL` | `{candidate, support_ids}` | |
| `ACT-VERIFY` | `{candidate, evidence_ids}`（长度 2） | 仅同候选两条 `LOCAL_MATCH` |
| `ACT-STOP` | `{}`（**空对象**） | 终态信息**只在** `terminal_head` |

> **v3.1.1 变更**：`ActionParams` 中**不再包含** `terminal` / `decision`（v3.1 的重复字段已移除）。

### 5.2 Evidence ID 与去重

```
evidence_id = "E" + sha256(canonical({kind,candidate,query_id,sorted(support_ids),
                                      canonical_action_params,tool_version}))[:32]
dedup_key   = (action, candidate, canonical_input_evidence_ids, canonical_action_params)
```

float 12 位有效数字；payload **递归不可变**；去重命中成本 0。

### 5.3 `ACT-VERIFY`（P0-4 / P1-2）

```
a_k = L2norm(F_q[i_k]);  b_k = L2norm(F_s^{(m_k)}[j_k])
pair_vec_k = (a_k + b_k)/2
mean_patch_vec(e) = mean_k pair_vec_k                        # 归一化后逐 patch 相加再平均
d_ch = 1 − cos(mean_patch_vec(e1), mean_patch_vec(e2))
d_rk = |rank_{e1}(c) − rank_{e2}(c)| / 4
d_sc = |z_inner(e1.scalar) − z_inner(e2.scalar)|             # z 仅来自内层 train
conflict = w1·d_ch + w2·d_rk + w3·d_sc
```

- `F_q` / `F_s` 一律**从冻结缓存索引**，不重算；
- `w`：内层 train 的 **L2 逻辑回归**拟合，监督目标 = **该候选是否错误**（`c ≠ y`）；λ ∈ {1e-4,1e-3,1e-2} 由内层 val 按 log-loss 选；
- `τ_c`：纳入内层联合选择（候选值 = 内层 conflict 分位数 q50–q90）；跨轮方差 > 0.1 则固定 `τ_c = q70`。

### 5.4 `ActionEvent`：**21 个必填字段**

`event_id`、`step_id`、`action`、`input_evidence_ids`、`output_evidence_ids`、`candidate_ids`、`action_params`、`cost`、`latency_ms`、`status`、
`input_state_hash`、`output_state_hash`、`visual_card_hashes`、`tool_result_hashes`、`feature_version`、`tool_version`、`model_version`、`prompt_hash`、`decoding_config`、`raw_model_response`、`normalized_output`。

**非 Qwen 基线（P0/P2/P3/P5）**：`model_version="N/A"`、`prompt_hash=null`、`decoding_config=null`、`raw_model_response=null`、`normalized_output=null`；
`visual_card_hashes` 与 `tool_result_hashes` **仍必填**。

### 5.5 `AgentDecision` 分层输出（P0-3 / P0-5）

```json
{
  "action_head":  {"action": "ACT-LOCAL", "params": {"candidate": 12, "support_ids": [1,3]}},
  "terminal_head": {"should_stop": false, "terminal": null, "decision": null,
                    "decision_source": null, "p_cal": 0.42},
  "truncated": false
}
```

**Schema 强制的 10 条规则**（`oneOf` + `if-then-else`）：

| # | 规则 |
|---|---|
| 1–5 | `action` 与 `params` 形状**一一绑定**（EXPAND→`{k}`；RETRIEVE→`{candidate}`；LOCAL→`{candidate,support_ids}`；VERIFY→`{candidate,evidence_ids}`；STOP→`{}`） |
| 6 | `should_stop=true` ⇒ `action=ACT-STOP` 且 `terminal` 非 null |
| 7 | `should_stop=false` ⇒ `action ∈ {RETRIEVE, LOCAL, VERIFY}` 且 `terminal/decision/decision_source` 均为 null |
| 8 | `terminal=COMMIT` ⇒ `decision` 为整数 且 `decision_source="agent"` |
| 9 | **`terminal=FALLBACK_CV` ⇒ `decision` 为整数 且 `decision_source="a1"`**，运行时断言 `decision == a1_pred` |
| 10 | `terminal=ABSTAIN` ⇒ `decision=null` 且 `decision_source=null` |

**正反例测试（E11-0 必跑）**

| 类型 | 用例 | 期望 |
|---|---|---|
| POS | COMMIT / FALLBACK_CV / ABSTAIN / ACT-LOCAL / ACT-VERIFY | 通过 |
| NEG | `ACT-STOP` 且 `params` 含 `terminal` | 拒绝 |
| NEG | `ACT-LOCAL` 缺 `support_ids` | 拒绝 |
| NEG | `should_stop=true` 但 `action=ACT-LOCAL` | 拒绝 |
| NEG | `terminal=FALLBACK_CV` 但 `decision_source="agent"` | 拒绝 |
| NEG | `terminal=ABSTAIN` 但 `decision` 为整数 | 拒绝 |

---

## 6. 预算与停止

| 项 | 值 |
|---|---|
| 最大步数 | 6（不含终态） |
| 增量预算 | `B ∈ {1,2,4,6,8}`（CV-A1 = 1.0） |
| 视觉预算 | episode ≤1536 token；单次 ≤512；Card ≤6；图像 ≤18 |
| 超预算 | **拒绝**（`REJECTED_BUDGET`）并进入合法终态；**超预算执行 = 0** |
| 阈值 | 内层 OOF；`δ`、`τ_c` 用内层分位数 |

**校准置信度** `p_cal`：内层拟合的 5 参数线性模型 + sigmoid；Qwen 自报 confidence 不作概率。

---

## 7. 对照矩阵

| 编号 | 方法 | 作用 |
|---|---|---|
| **P0** | CV-A1 | 主基线 |
| **P1** | Static-Evidence MLLM（单次） | 多轮必要性 |
| **P2** | Rule-based Agent | LLM 决策必要性 |
| **P3** | **`Pooled-Visual Policy Baseline`** | **C2 对照** |
| **P4** | Proposed MLLM Agent | 主方法 |
| **P5** | Random-Agent | 下界 |
| **P6** | **Oracle（上界，非方法）** | 标注 `ORACLE — not a method` |

`ACT-EXPAND` 默认关闭；若保留须满足 §7.2 四条件（8 候选 A1 评分完整、静态 Top-8 对照、Recall/Oracle、证明非范围扩大）。

---

## 8. 指标与统计

```
Coverage           = (#COMMIT + #FALLBACK_CV) / N
Selective Accuracy = 正确数 / (#COMMIT + #FALLBACK_CV)
Selective Risk     = 1 − Selective Accuracy
Abstention Rate    = #ABSTAIN / N
Fallback Rate      = #FALLBACK_CV / N
Full Macro-F1      = 全 N（ABSTAIN 计错）
```

`SelectiveAccuracy(90% coverage)`：按 `p_cal` 降序取前 `⌈0.9N⌉` 个**非弃权**样本；不足则 `undefined` 并报实际覆盖率。

**Table 1 口径**：Rescue/Damage **相对 CV-A1**（非 C3）；Net = Rescue − Damage；ECE 基于 `p_cal`。

**统计**：配对 Group-Cluster Bootstrap（2,000 次，**8,637** 簇）；**C1–C5 全部 Holm–Bonferroni**；
探索性比较须标 `EXPLORATORY`；90% Coverage 风险比较**必须给 CI**。

---

## 9. 表与图（不扩张）

F2（G=16,259；第三方 5,019 单列）｜F4 **DINO-grounded Patch Evidence Map**（关键 vs 随机遮挡配对）｜F5 轨迹由 `ActionEvent` 重放｜F6 横轴 `B`，标 `B*`｜**Table 5 含 Text-only vs Visual Cards**。

---

## 10. GATE E11-0（定义；本轮不执行）

### 10.1 四阶段

| 阶段 | 内容 | 产物 |
|---|---|---|
| **S1 环境** | torch/transformers/CUDA、GPU、显存 | `env.json` |
| **S2 模型与视觉通路** | Qwen 加载（eval、无梯度）；卡片→视觉编码器真实前向；单图 token 实测 | `model_load.json`、`vision_path.json` |
| **S3 协议与重放** | Schema 正反例；分层输出；120 排列等变；Q/S 互换；重放；ID 去重；初始状态一致 | `schema_check.json`、`equivariance.json`、`replay.json` |
| **S4 成本与合规** | 四类证据动作 + Qwen 推理 + 终态开销；`Qwen/CV-A1` 比值；封存计数；SHA256 | `cost_baseline.json`、`compliance.json`、`sha256_manifest.json` |
| **汇总** | 四阶段结论与放行判断 | **`preflight/REPORT.md`** |

**`preflight/` = 9 份 JSON + 1 份 `REPORT.md`**（P1-3）。

### 10.2 判据

| # | 判据 |
|---|---|
| 1 | 视觉通路真实前向；单次 ≤512、episode ≤1536 token |
| 2 | Text-only 与 Visual-Cards 双路可运行，字段与图像同源 |
| 3 | 候选 120 排列等变 ≥0.99 |
| 4 | Q/S 互换：`r_free` 双向差 ≤1e-6 |
| 5 | Schema 解析 ≥99.5%；**6 个 NEG 用例全部被拒绝** |
| 6 | 分层输出规则（§5.5 的 10 条）100% 生效 |
| 7 | 重放状态链一致率 100% |
| 8 | Evidence ID 去重 100%，重复请求成本 0 |
| 9 | `a1_pred` 与 CV-A1 逐条一致（9,331） |
| 10 | **超预算动作被拒绝，超预算执行 = 0** |
| 11 | 封存访问计数 = 0（`Y`/`val_agent`/`test_frozen`） |
| 12 | SHA256 全部一致 |

### 10.3 GPU 恢复后第一优先

实测 **`Qwen 单次决策成本 / CV-A1 单次推理成本`**：

- 若比值 **> 8** → **立即停步重审预算**（不得自行放大 `B` 网格），提交修订后再进 E11-1；
- 若比值 ≤ 8 → 标定 `B*` 并写入 `cost_baseline.json`（冻结）。

---

## 11. GATE E11-1 / E11-2 / E11-3（预登记）

### 11.1 E11-1 内层 Pilot（≥2,000 独立 `query_id`）

| 编号 | 比较 | 阈值 | 校正 |
|---|---|---|---|
| **C1** | P4 vs P0 | Δ ≥ +1.0 pp，CI>0 | Holm |
| **C2** | P4 vs P3 | Δ ≥ +0.5 pp，CI>0 | Holm |
| **C3** | P4 vs P2 | Δ ≥ +0.5 pp | Holm |
| **C4** | P4 vs P1（**仅在 §4.2 四项均满足时有效**，否则标 `C4_INVALID`） | Δ ≥ +0.5 pp | Holm |
| **C5** | P4 vs P5 | Δ ≥ +1.0 pp | Holm |
| **C6** | H1b Damage | ≤ 5% | — |
| **C7** | 预算对齐 | `C_agent` 差 ≤10%；`V_used(P4) ≤ V_used(P1)` | — |
| **C8** | Tail | ≥ −0.5 pp | — |

### 11.2 E11-2 四折全量

C1 ≥ +1.0 pp（Holm 后）｜Top-1 ≥ −0.5 pp｜Tail ≥ −1.0 pp｜源正 ≥3/4｜Abstention ≤30%｜
90% Coverage 风险显著低于校准 A1（含 CI）｜高置信子集不下降。

### 11.3 E11-3 机制归因

C2 Δ ≥ +0.5 pp 且 CI>0（Holm 后）｜C5 Δ ≥ +1.0 pp｜F4 遮挡 `Δ_key−Δ_rand` CI>0｜F5 重放 100%。

**写作纪律**：C2 未过 → 只能报告"**在该对照下**池化策略已足够"，不得写"LLM 不可替代/可替代"。

---

## 12. 止损

| 条件 | 动作 |
|---|---|
| E11-0 任一项失败 | 停 |
| **P1 实测 `C_agent` > 8 单位** | **停，重审预算** |
| Pilot C1 ≤0 或 C2 ≤0 | 停 |
| Pilot Δ ∈ (0,+0.3 pp) | 允许 1 次协议修正，仍不达则停 |
| 全量 CI 跨 0 | 停 |
| Abstention >30% 或 Tail 退化 >1 pp | 停，回退 CV-A1 |

---

## 13. 合规声明

- `exp_017_agent` **全程零访问** `val_agent`、HUST-OBC `Y` 源、**`test_frozen`**；
- 不修改冻结支持集与 `exp_011`–`exp_016` 历史结果；
- 不扩张六图五表、不新增研究模块；
- **本轮零 GPU**：无 CUDA 初始化、无权重加载、无前向、无延迟测量。

---

## 附录 A：版本关系

| 版本 | 文件 | 状态 |
|---|---|---|
| v1 | `EXP011_FINAL_SPEC.md` | 作废 |
| v2 | `EXP017_AGENT_FINAL_SPEC.md` | 被取代 |
| v3 | `EXP017_AGENT_FINAL_SPEC_v3.md` | 被取代 |
| v3.1 | `EXP017_AGENT_FINAL_SPEC_v3.1.md` | 被取代 |
| **v3.1.1** | **本文件** | **待复审** |

## 附录 B：数字来源

CV-A1 0.794501/0.799378（`exp_012/metrics/exp012_summary.json`）｜C3 0.713334/0.716108（`exp_009b/audit/baseline_recomputed.json`）｜B7b 0.767798/0.772157（`exp_010b/audit/baseline_audit.json`）｜142/129/118、443、8,949（`exp_007/gate_x1_summary.json`）｜8,637 簇（复算 `c3_oof_predictions.npz`）｜HUST G=16,259、总计 140,053（`dataset_inventory` §1.2）。
