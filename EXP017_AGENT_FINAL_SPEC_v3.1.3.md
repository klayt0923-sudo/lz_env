<!-- SUPERSEDED by EXP017_AGENT_FINAL_SPEC_v3.1.4.md -->

# EXP017_AGENT_FINAL_SPEC v3.1.3（**已被 v3.1.4 取代**）

> 本文件为 v3.1.3，已被 `EXP017_AGENT_FINAL_SPEC_v3.1.4.md` 取代，不得作为执行依据。保留留痕。

# EXP017_AGENT_FINAL_SPEC v3.1.3 — 证据条件化多模态智能体（跨文件一致性清理，待复审）

| 项 | 值 |
|---|---|
| 状态 | **v3.1.3（仅文档/Schema/协议；零 GPU、无权重加载、无前向/微基准）** |
| 取代 | v1（作废）→ v2 → v3 → v3.1 → v3.1.1 → v3.1.2（均被取代，保留留痕） |
| 实验编号 | `exp_017_agent` |
| 数据协议 | `CC_core` 118 类 / 9,331 OOF / 4 折 Source-LOSO / 原冻结 5-shot 支持集 |
| 封存 | `exp_017_agent` **全程零访问** `val_agent`、HUST-OBC `Y` 源、**`test_frozen`** |
| QLoRA | **全程不授权** |
| 配套规范 | `experiments/exp_017_agent/spec/`：`Agent_Action_Schema.json`、`evidence_card_generation.md`、`nested_validation_protocol.md`、`cost_accounting_protocol.md` |

> 本文件不含任何已完成的 Agent 结果。`exp_017_agent` **尚未运行**；E11-0 **尚未执行**。

---

## 0. v3.1.3 修订索引

| 编号 | 修订 | 落点 |
|---|---|---|
| **P0-1** | **清除 P1 多轮旧定义**（旧写法见 `SPEC_REVISION_DIFF_v3.1.3.md`）；写死 **P1 最多 1 次调用**、超 512 token 直接 `C4_INVALID`、**不得改多轮**、`v_used_total(P4) ≤ v_used_total(P1)`、重定义对照须**重新登记** | cost 协议 §4.3（R-P1-1~5） |
| **P0-2** | **ACT-STOP 成本路径统一**：`terminal_charge ∈ {none, same_call, extra_call, rule_only}`；同一 `model_call_id` 只计一次（R-15）；额外终态调用须写明次数与 token；四表（cost 表 / `AgentDecision` / `ActionEvent` / `EpisodeLog`）对齐 | cost 协议 §4.5.2、Schema `terminal_charge` |
| **P0-3** | **Evidence Card 方案 A 全文统一**；补**无有效 Patch Pair 的确定性降级链**（mutual → non_mutual_fallback → void）；`evidence_id` **1:1 绑定**；`primary_pair == patch_pairs[0]`、`attached_pairs == patch_pairs[1:]`（R-18） | `evidence_card_generation.md` §2.1/§5.2c、Schema `Evidence`/`VisualEvidenceCard` |
| **P0-4** | **Nested 公式统一**（`a_k`/`b_k`/`pair_vec_k`/`mean_patch_vec`，经 `support_id` 映射冻结缓存索引）；`q25` **删除 `≠` 判据**，改为对**排序后的 `(query_id, margin)`** 算 SHA256 + **子集 `query_id` 不相交**校验 | `nested_validation_protocol.md` §5、§3.3 |
| **P0-5** | **P3 六维损失闭合**：互斥标签 + 双 softmax（动作 CE + 终态 CE + λL2）；**终态 logits 的角色明确为"参与选择，但限于规则允许子集"**（R1→{COMMIT,FALLBACK_CV}；R2/R3→{FALLBACK_CV,ABSTAIN}），三种用法不得混用 | §6、`nested_validation_protocol.md` §4.1、Schema `allowed_terminals` |
| **P0-6** | **计数与上限对齐**：`n_image_processed ≤ 3·n_card`（`image_embedding_cache=false` 时取等）；`n_image_unique` 去重；`len(per_call_visual_tokens) = n_model_calls ≤ 7`；`events ≤ 7` 自洽 | cost 协议 §4.5.3、Schema `visual_budget`（12 字段） |
| **P0-7** | **P3 规范化输出**：P3 **保留** `normalized_output`（策略头输出 `AgentDecision`）与策略头权重 SHA256；仅 **Qwen 专属字段**（`raw_model_response`/`prompt_hash`/`decoding_config`）可空；P2/P5 无 `AgentDecision` 可空；R-7/R-8 覆盖**所有非空 `normalized_output`** 的事件 | Schema `$comment`（NON-QWEN 段） |

---

## 1. 研究问题与假设

**问题**：冻结 DINOv2 + 冻结 5-shot 支持集下，以确定性视觉证据卡为条件、受预算约束的智能体，
能否超过 **CV-A1 = 0.7945 / 0.7994（seed42）**，且增益可归因于**证据推理**而非容量？

**配对口径**：一律用 **seed42 逐样本预测**做配对 bootstrap（**8,637** 个 OOF 簇）；三种子均值仅作稳定性补充。

| 编号 | 假设 | 子集 / 指标 |
|---|---|---|
| **H1a** | 纠错 | 子集 A = {CV-A1 错 ∧ 真类∈Top-5 ∧ margin ≤ `q25_A`}；**Rescue Rate** |
| **H1b** | 保真 | 子集 B = {CV-A1 对 ∧ margin ≤ `q25_B`}；**Preservation Rate**、**Damage Rate ≤5%** |
| **H2** | 预算化主动取证 | C1–C5 |
| **H3** | 弃权降低选择性风险 | 90% coverage 的 Selective Risk |

`q25_A`/`q25_B` **独立计算**，各自记录 `(query_id, margin)` 排序哈希与 `query_id` 集合哈希，并校验**子集不相交**（§P0-4）。

---

## 2. 架构

```
L4 执行层：状态机 / 预算 / 动作分发 / 终态优先级（R1>R2>R3）+ allowed_terminals
      ▲ AgentDecision（action_head + terminal_head + truncated）
L3 Qwen2.5-VL-7B-Instruct（冻结）：Vision Encoder + LM
      ▲ Visual Evidence Cards（3 图/卡）+ 规范化文本字段
L2 证据记忆：Evidence / VisualEvidenceCard（1:1）/ EvidenceAccessLog / ActionEvent
      ▲
L1 DINOv2-B/14（冻结）
```

---

## 3. 视觉输入

### 3.1 证据卡（`evidence_card_generation.md`）

- **1 条 valid `LOCAL_MATCH` = 1 张卡 = 3 张图**；三图来源**只由 `primary_pair`**（冻结排序第 1 条）决定；
- `attached_pairs`（第 2..k 条）**仅元数据、不产图**；
- **无有效 patch pair 的降级链**：`mutual_nn` → `non_mutual_fallback`（k=1）→ **void**（`valid=false`、`card_id=null`、不产卡、`n_card` 不加、动作 `REJECTED_PRECONDITION`）。

### 3.2 P3 = `Pooled-Visual Policy Baseline`

同一冻结 Qwen Vision Encoder 表示 + 固定 `mean⊕max` 池化；**6 维输出 = 3 非终态 + 3 终态**（见 §6）。

---

## 4. Episode 级视觉预算（P0-6）

| 计量 | 字段 | 规则 |
|---|---|---|
| 证据 | `n_evidence` | 受动作数 ≤6 约束 |
| LOCAL_MATCH | `n_local_match` / `n_local_match_valid` | valid 才产卡 |
| 卡 | `n_card` | **= `n_local_match_valid`**；≤6 |
| 去重图像 | `n_image_unique` | 按 `sha256` 去重（可跨步复用） |
| 处理图像 | `n_image_processed` | **≤ 3×`n_card`**；仅 `image_embedding_cache=false` 时取等 |
| 累计 token | `v_used_total` | = Σ `per_call_visual_tokens`；≤ **1536** |
| 逐次 token | `per_call_visual_tokens` | 每项 ≤ **512**；**`len` = `n_model_calls` ≤ 7** |

**公平性**：同初始候选、同可访问卡片集、**`v_used_total(P4) ≤ v_used_total(P1)`**；
**P1 最多 1 次调用**，装不下即 `C4_INVALID`（见 §8）。

---

## 5. 动作、证据与事件

### 5.1 五类动作（参数互斥）

`ACT-EXPAND {k}`（默认关闭）/ `ACT-RETRIEVE {candidate}` / `ACT-LOCAL {candidate, support_ids}` /
`ACT-VERIFY {candidate, evidence_ids}` / `ACT-STOP {}`。

### 5.2 ID 与去重

```
evidence_id = "E" + sha256(canonical({kind,candidate,query_id,sorted(support_ids),
                                      canonical_action_params,tool_version}))[:32]
dedup_key   = (action, candidate, canonical_input_evidence_ids, canonical_action_params)
```

### 5.3 `ACT-VERIFY`（P0-4 公式）

```
a_k = L2norm(F_q[i_k]);  b_k = L2norm(F_s^{(m_k)}[j_k]);  pair_vec_k = (a_k+b_k)/2
mean_patch_vec(e) = mean_k pair_vec_k
d_ch = 1 − cos(mean_patch_vec(e1), mean_patch_vec(e2))
d_rk = |rank_{e1}(c) − rank_{e2}(c)| / 4
d_sc = |z_inner(e1.scalar) − z_inner(e2.scalar)|
conflict = w1·d_ch + w2·d_rk + w3·d_sc
```

`w` 内层 L2 逻辑回归（目标 = 候选是否错误）；`τ_c` 内层联合选择，不稳则固定 `q70`。

### 5.4 `ActionEvent`：21 必填 + 2 个成本归属字段

新增 `model_call_id`（同一响应的事件共享，**只计费一次**，R-15）与
`terminal_charge ∈ {none, same_call, extra_call, rule_only}`（P0-2）。

### 5.5 `AgentDecision`

`action_head` + `terminal_head`（含 **`allowed_terminals`**、`terminal`、`decision`、`decision_source`、`terminal_channel`、`priority_rule`、`p_cal`）+ `truncated`；
10 条 `if-then-else` 强制一致。

---

## 6. 终态：规则决定"允许集"，模型在集内选择（P0-5）

| 优先级 | 规则 | 条件 | `allowed_terminals` | `priority_rule` |
|---|---|---|---|---|
| **R1** | 高置信 | `p_cal ≥ τ_hi` ∧ `margin ≥ δ` | {`COMMIT`, `FALLBACK_CV`} | `R1_HIGH_CONF` |
| **R2** | 资源耗尽 | 预算/步数/token 耗尽 | {`FALLBACK_CV`, `ABSTAIN`} | `R2_EXHAUSTED` |
| **R3** | 低置信 | `p_cal < τ_lo` ∧ 证据 ≥3 | {`ABSTAIN`, `FALLBACK_CV`} | `R3_LOW_CONF` |

- 优先级 **R1 > R2 > R3**（全序）；`priority_rule` 必落盘；
- **终态 logits 的角色**：在 `allowed_terminals` 内 argmax（**参与选择但受规则约束**）；
  不得同时存在"仅辅助监督不用"或"完全剔除"的混用实现；
- **成本路径**（P0-2）：`same_call` 不重复计费；`extra_call` 必须追加一次调用记录；`rule_only` 只计 `t_term`。

**P3 训练**（`nested_validation_protocol.md` §4.1）：动作头 3 类 CE（标签 = rollout 平均正确率最高的动作）、
终态头 3 类 CE（标签 = 效用表 argmax），`L = CE_action + CE_terminal + λL2`，仅内层 train。

---

## 7. 对照矩阵

P0 CV-A1｜P1 Static MLLM（**单次**）｜P2 Rule｜**P3 Pooled-Visual**｜P4 Proposed MLLM｜P5 Random｜P6 Oracle（上界，非方法）。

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

`SelectiveAccuracy(90%)`：按 `p_cal` 降序取前 `⌈0.9N⌉` 个非弃权样本。
**统计**：配对 Group-Cluster Bootstrap（2,000 次，8,637 簇）；**C1–C5 全 Holm**；90% Coverage 风险比较**必须给 CI**。

**C4 有效性**：四项前置（`C_agent` 差 ≤10%、同 Token 上限、同初始证据与候选、同停止规则）+ **P1 单次**；
任一不满足 → `C4_INVALID`。

---

## 9. GATE E11-0（定义；本轮不执行）

四阶段 S1–S4，产物 **9 份 JSON + `REPORT.md`**；判据分 **Schema** 与**运行时（R-1~R-18）**两张表。
GPU 恢复后第一优先：实测 `Qwen 单次决策 / CV-A1 单次`，**>8 即停步重审预算**。

---

## 10. GATE E11-1 / E11-2 / E11-3（预登记）

C1 P4>P0 ≥+1.0pp｜**C2 P4>P3 ≥+0.5pp**｜C3 P4>P2 ≥+0.5pp｜C4 P4>P1 ≥+0.5pp（`C4_INVALID` 时不计）｜
C5 P4>P5 ≥+1.0pp｜C6 Damage ≤5%｜C7 预算与 token 对齐｜C8 Tail ≥−0.5pp；C1–C5 全部 Holm。

**写作纪律**：C2 未过 → 只能报"**在该对照下**池化策略已足够"，不得写"LLM 不可替代/可替代"。

---

## 11. 止损

E11-0 失败、P1 >8 单位、C1/C2 ≤0、Δ∈(0,+0.3pp)、全量 CI 跨 0、Abstention >30%、Tail 退化 >1pp → 停。

---

## 12. 合规声明

- `exp_017_agent` **全程零访问** `val_agent`、`Y` 源、**`test_frozen`**；
- 不修改冻结支持集与 `exp_011`–`exp_016`；
- 不扩张六图五表、不新增研究模块；
- **本轮零 GPU**。

---

## 附录：版本关系

v1（作废）→ v2 → v3 → v3.1 → v3.1.1 → v3.1.2 → **v3.1.3（本文件，待复审）**；历史版本全部保留留痕。
