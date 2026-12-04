# EXP017_AGENT_FINAL_SPEC v3.1.4 — 证据条件化多模态智能体（跨文件闭合，待复审）

| 项 | 值 |
|---|---|
| 状态 | **v3.1.4（仅文档/Schema/协议；零 GPU、无权重加载、无前向/微基准）** |
| 取代 | v1（作废）→ v2 → v3 → v3.1 → v3.1.1 → v3.1.2 → v3.1.3（均被取代，保留留痕） |
| 实验编号 | `exp_017_agent` |
| 数据协议 | `CC_core` 118 类 / 9,331 OOF / 4 折 Source-LOSO / 原冻结 5-shot 支持集 |
| 封存 | `exp_017_agent` **全程零访问** `val_agent`、HUST-OBC `Y` 源、**`test_frozen`** |
| QLoRA | **全程不授权** |
| 配套规范 | `experiments/exp_017_agent/spec/`：`Agent_Action_Schema.json`、`evidence_card_generation.md`、`nested_validation_protocol.md`、`cost_accounting_protocol.md` |

> 本文件不含任何已完成的 Agent 结果。`exp_017_agent` **尚未运行**；E11-0 **尚未执行**。

---

## 0. v3.1.4 修订索引（8 项 P0）

| 编号 | 修订 | 落点 |
|---|---|---|
| **P0-1** | 删除旧的 `q25` 数值不等判据（§8 审计钩子亦删）；只做独立计算 + `query_id_set_sha256` + `n_intersection == 0` + 分别可复现 `(query_id, margin)` 的 SHA256 | `nested_validation_protocol.md` §3.3、§8 |
| **P0-2** | 清理 §3/§5.2b/§5.3 旧定义与旧 dataclass，**只保留一个** 12 字段 `VisualEvidenceCard`；`patch_pair_source` 入 `required`；`valid`/`card_id`/`patch_pairs` 约束**仅限 `LOCAL_MATCH`**；`GLOBAL`/`SUPPORT_RETRIEVAL`/`CONFLICT` 不强制产卡；新增 Evidence↔Card 的 `query_id`/`candidate`/`support_ids` 一致性 | `evidence_card_generation.md` §2.2/§5.2b/§5.3、Schema |
| **P0-3** | 终态规则**统一表**（R1/R2/R3 + `allowed_terminals` + 归属 + 无模型输出时 L4 确定性降级 + `channel`↔`charge` 映射 + R2 归属） | 本文件 §6、`cost_accounting_protocol.md` §4.5.2 |
| **P0-4** | 重设终态效用与标签：`U(COMMIT)=±1`、`U(FALLBACK_CV)=±1`、`U(ABSTAIN)=0`；标签 = **`allowed_terminals` 内**效用 argmax；**masked CE**；推理同一掩码 → **ABSTAIN 有正样本** | `nested_validation_protocol.md` §4.1 |
| **P0-5** | `model_call_id` / `terminal_charge` **纳入 `required`（21 → 23 字段）**并加条件约束；新增 **`call_ledger`** 与 `EpisodeLog` 终态审计字段 | Schema `ActionEvent`/`EpisodeLog`、`cost_accounting_protocol.md` §2.2 |
| **P0-6** | 删除 `n_image_processed` 与 `3×n_card` 的恒等旧定义；改为 `n_card = n_local_match_valid` + 缓存开关分支（cache off 取等；cache on 按 cache miss 计）+ 缓存作用域/键/命中/上限 | `cost_accounting_protocol.md` §4.5.3、Schema `visual_budget`（15 字段） |
| **P0-7** | P1 最多 1 次且**解析失败不得重试**（否则 `C4_INVALID`）；P4 重试**计入** `n_model_calls`/token/账本；`n_model_calls ≤ 7`、`events ≤ 7`、非终态动作 ≤6、额外终态 ≤1 全部对齐 | `cost_accounting_protocol.md` §4.5.3（C-1~C-8） |
| **P0-8** | `ACT-STOP` 成本表按 `same_call` / `extra_call` / `rule_only` 分列，**不再无条件计一次 Qwen 决策** | `cost_accounting_protocol.md` §2 |

---

## 1. 研究问题与假设

**问题**：冻结 DINOv2 + 冻结 5-shot 支持集下，以确定性视觉证据卡为条件、受预算约束的智能体，
能否超过 **CV-A1 = 0.7945 / 0.7994（seed42）**，且增益可归因于**证据推理**而非容量？

**配对口径**：seed42 逐样本预测；配对 bootstrap（2,000 次，**8,637** 簇）；三种子均值仅作稳定性补充。

| 编号 | 假设 | 指标 |
|---|---|---|
| **H1a** | 纠错 | 子集 A（A1 错 ∧ 真类∈Top-5 ∧ margin ≤ `q25_A`）的 **Rescue Rate** |
| **H1b** | 保真 | 子集 B（A1 对 ∧ margin ≤ `q25_B`）的 **Preservation Rate**、**Damage ≤5%** |
| **H2** | 预算化取证 | C1–C5 |
| **H3** | 弃权降低选择性风险 | 90% coverage 的 Selective Risk |

---

## 2. 架构

```
L4 执行层：状态机 / 预算 / 动作分发 / 终态规则（R1>R2>R3）+ allowed_terminals + L4 降级
      ▲ AgentDecision（action_head + terminal_head[9 字段] + truncated）
L3 Qwen2.5-VL-7B-Instruct（冻结）
      ▲ Visual Evidence Cards（3 图/卡，仅 LOCAL_MATCH）
L2 Evidence / VisualEvidenceCard（1:1）/ EvidenceAccessLog / ActionEvent / call_ledger
      ▲
L1 DINOv2-B/14（冻结）
```

---

## 3. 视觉输入与卡片

- **仅 `LOCAL_MATCH`（valid）产卡**：1 证据 = 1 卡 = 3 图；`primary_pair` 唯一决定三图来源；`attached_pairs` 仅元数据。
- **void LOCAL_MATCH**：`valid=false`、`card_id=null`、`patch_pair_source="none"`、不产卡、不计 `n_card`。
- **`GLOBAL` / `SUPPORT_RETRIEVAL` / `CONFLICT`**：`card_id=null`、`patch_pairs=[]`、`patch_pair_source="not_applicable"`、`valid=true`（**不产卡**）。
- **唯一 dataclass**（12 字段）：`card_id, evidence_id, query_id, candidate, support_ids, primary_pair, attached_pairs, scores, sha256, params, n_images, image_sources`。
- **一致性**：`Card.query_id/candidate/support_ids` 必须与 `Evidence` 相同；`primary_pair == patch_pairs[0]`、`attached_pairs == patch_pairs[1:]`。

---

## 4. Episode 级预算与计数（P0-6）

| 字段 | 规则 |
|---|---|
| `n_card` | **= `n_local_match_valid`** |
| `n_image_unique` | 按 `sha256(image_png_bytes)` 去重 |
| `image_embedding_cache` / `image_cache_scope` / `image_cache_key` / `image_cache_hits` | 缓存开关、作用域（`episode`）、键（`sha256(image_png_bytes)`）、命中数 |
| `n_image_processed` | **cache off：`= 3·n_card`**；**cache on：`= 3·n_card − image_cache_hits`**；恒有 `processed + hits == 3·n_card` |
| `v_used_total` / `per_call_visual_tokens` | 累计 ≤1536；逐次 ≤512；`len == n_model_calls` |

---

## 5. 动作与事件（P0-5）

五类动作参数互斥（`ACT-STOP` 为空对象）。**`ActionEvent` 必填 23 项**（21 基础 + `model_call_id` + `terminal_charge`），并加**条件约束**：

| `terminal_charge` | 约束 |
|---|---|
| `none` | 仅非终态事件（`action != ACT-STOP`） |
| `same_call` | `action == ACT-STOP` 且 `model_call_id` 非空 |
| `extra_call` | 同上，且 `call_ledger` 新增 `purpose=terminal_extra` 一行 |
| `rule_only` | `action == ACT-STOP` 且 `model_call_id == null`、`raw_model_response/normalized_output/prompt_hash/decoding_config` 均为 `null` |

**`call_ledger`**（`EpisodeLog` 必填）：一行 = 一次真实模型调用（`model_call_id, step_id, attempt, visual_tokens, cost, purpose`），**成本按 `model_call_id` 聚合**（R-15）。

---

## 6. 终态规则（P0-3）——**唯一权威表**（成本协议 §4.5.2 与之逐字一致）

| 优先级 | 规则 | 触发条件 | `allowed_terminals` | 终态归属 |
|---|---|---|---|---|
| **R1** | 高置信 | `p_cal ≥ τ_hi` ∧ `a1_margin ≥ δ` | {`COMMIT`, `FALLBACK_CV`} | 模型（掩码 argmax） |
| **R2** | 资源耗尽 | 预算 / 步数 / token 任一耗尽 | {`FALLBACK_CV`, `ABSTAIN`} | 有有效输出→模型；无→L4 确定性降级 |
| **R3** | 低置信 | `p_cal < τ_lo` ∧ 有效证据 ≥3 | {`ABSTAIN`, `FALLBACK_CV`} | 模型（掩码 argmax） |

- 全序 **R1 > R2 > R3**；`priority_rule` 必落盘。
- **无有效模型输出时**：L4 **确定性降级** → `FALLBACK_CV`（若有 `a1_pred`）否则 `ABSTAIN`，**绝不 `COMMIT`**。
- **`channel` ↔ `charge`**：`model`+`same_call`（不新增成本）/ `model`+`extra_call`（新增一行）/ `rule_override`+`rule_only`（仅 `t_term`）；其它组合判数据错误。
- **P3 训练**（`nested_validation_protocol.md` §4.1）：`U(COMMIT)=±1`、`U(FALLBACK)=±1`、`U(ABSTAIN)=0`；标签 = **允许集内** argmax；**masked CE**；推理同掩码 → **ABSTAIN 可监督**。

---

## 7. 对照矩阵

P0 CV-A1｜P1 Static MLLM（**单次，无重试**）｜P2 Rule｜**P3 Pooled-Visual**｜P4 Proposed MLLM｜P5 Random｜P6 Oracle（上界）。

---

## 8. 指标与统计

```
Coverage = (#COMMIT + #FALLBACK_CV)/N ; Selective Accuracy = 正确/(#COMMIT+#FALLBACK_CV)
Selective Risk = 1 − Selective Accuracy ; Abstention Rate = #ABSTAIN/N ; Fallback Rate = #FALLBACK_CV/N
Full Macro-F1 = 全 N（ABSTAIN 计错）
```

`SelectiveAccuracy(90%)`：按 `p_cal` 降序取前 `⌈0.9N⌉` 个非弃权样本。
**统计**：配对 Group-Cluster Bootstrap（2,000 次，8,637 簇）；**C1–C5 全 Holm**；90% Coverage 风险比较必须给 CI。
**C4 有效性**：四项前置 + **P1 单次无重试**；任一不满足 → `C4_INVALID`。

---

## 9. GATE E11-0（定义；本轮不执行）

四阶段 S1–S4；产物 **9 份 JSON + `REPORT.md`**；判据分 **Schema** 与**运行时（R-1~R-20）**两张表。
GPU 恢复后第一优先：实测 `Qwen 单次决策 / CV-A1 单次`，**>8 即停步重审预算**。

---

## 10. GATE E11-1/2/3（预登记）

C1 P4>P0 ≥+1.0pp｜C2 P4>P3 ≥+0.5pp｜C3 P4>P2 ≥+0.5pp｜C4 P4>P1 ≥+0.5pp（`C4_INVALID` 不计）｜C5 P4>P5 ≥+1.0pp｜
C6 Damage ≤5%｜C7 预算与 token 对齐（含 `n_image_processed` 口径）｜C8 Tail ≥−0.5pp；C1–C5 全 Holm。

**写作纪律**：C2 未过 → 只能报"在该对照下池化策略已足够"。

---

## 11. 止损

E11-0 失败｜P1 >8 单位｜C1/C2 ≤0｜Δ∈(0,+0.3pp)｜全量 CI 跨 0｜Abstention >30%｜Tail 退化 >1pp → 停。

---

## 12. 合规声明

- `exp_017_agent` **全程零访问** `val_agent`、`Y` 源、**`test_frozen`**；
- 不修改冻结支持集与 `exp_011`–`exp_016`；
- 不扩张六图五表、不新增研究模块；
- **本轮零 GPU**。

---

## 附录：版本关系

v1（作废）→ v2 → v3 → v3.1 → v3.1.1 → v3.1.2 → v3.1.3 → **v3.1.4（本文件，待复审）**；历史版本全部保留留痕。
