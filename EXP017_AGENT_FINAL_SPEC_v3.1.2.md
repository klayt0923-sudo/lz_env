<!-- SUPERSEDED by EXP017_AGENT_FINAL_SPEC_v3.1.3.md -->

# EXP017_AGENT_FINAL_SPEC v3.1.2（**已被 v3.1.3 取代**）

> 本文件为 v3.1.2，已被 `EXP017_AGENT_FINAL_SPEC_v3.1.3.md` 取代，不得作为执行依据。保留留痕。

# EXP017_AGENT_FINAL_SPEC v3.1.2 — 证据条件化多模态智能体（小幅修订，待复审）

| 项 | 值 |
|---|---|
| 状态 | **v3.1.2（仅文档/Schema/协议；零 GPU、无权重加载、无前向/微基准）** |
| 取代 | v1（作废）→ v2 → v3 → v3.1 → v3.1.1（均被取代，保留留痕） |
| 实验编号 | `exp_017_agent` |
| 数据协议 | `CC_core` 118 类 / 9,331 OOF / 4 折 Source-LOSO / 原冻结 5-shot 支持集 |
| 封存 | `exp_017_agent` **全程零访问** `val_agent`、HUST-OBC `Y` 源、**`test_frozen`** |
| QLoRA | **全程不授权** |
| 配套规范 | `experiments/exp_017_agent/spec/`：`Agent_Action_Schema.json`、`evidence_card_generation.md`、`nested_validation_protocol.md`、`cost_accounting_protocol.md` |

> 本文件不含任何已完成的 Agent 结果。`exp_017_agent` **尚未运行**；E11-0 **尚未执行**。

---

## 0. v3.1.2 修订索引

| 编号 | 修订 | 落点 |
|---|---|---|
| **P0-1** | 保留 **P1 单次调用**定位；512 token 装不下预登记静态证据集 → 标 **`C4_INVALID`** 并重定义对照（**不得隐式改多轮**）；C4"同停止规则"= 同终态阈值 + 同预算拒绝 + 同终态政策；新增 **`n_image_unique` / `n_image_processed` / `v_used_total` / `per_call_visual_tokens`**；要求 **`v_used_total(P4) ≤ v_used_total(P1)`** | §4、§4.2b/4.2c（cost 协议）、Schema `visual_budget` |
| **P0-2** | 卡与 Patch Pair **唯一绑定**：1 条 `LOCAL_MATCH` = 1 卡 = 3 图，`primary_pair` **唯一决定**图像来源，其余对仅作元数据；Schema 与 dataclass 字段对齐 | `evidence_card_generation.md` §5.2b、Schema `VisualEvidenceCard` |
| **P0-3** | `ActionEvent` 增加 **`action` ↔ `action_params` 条件绑定**（5 条 if-then）；校验 `ActionEvent.action == normalized_output.action_head.action`；`EpisodeLog.visual_budget` 上限与 **R-1~R-14 运行时断言**；区分 Schema 校验与运行时验证器 | Schema `ActionEvent.allOf` + `$comment` R-1~R-14 |
| **P0-4** | P3 六维：**每维监督标签 / 损失 / 参与决策方式**；P4 终态由模型还是 L4 构造、**成本路径一致性**；补 **R1>R2>R3 全序优先级** | §3.2、§6、cost 协议 §4.5 |
| **P1-1** | `q25_A`/`q25_B` **删除 `q25_A ≠ q25_B` 硬性失败判定**；改为各自独立计算 + 记录 `n_samples/source/hash`，**禁止共享** | `nested_validation_protocol.md` §3.3 |
| **P1-2** | 统一 `mean_patch_vec` 索引与 L2 归一化公式；全套文件版本标识统一为 **v3.1.2** | §5.3、各协议文件头 |

---

## 1. 研究问题与假设

**问题**：冻结 DINOv2 + 冻结 5-shot 支持集下，以确定性视觉证据卡为条件、受预算约束的智能体，
能否超过 **CV-A1 = 0.7945 / 0.7994（seed42）**，且增益可归因于**证据推理**而非容量？

**配对口径**：一律用 **seed42 逐样本预测**做配对 bootstrap（**8,637** 个 OOF 簇）；三种子均值仅作稳定性补充。

| 编号 | 假设 | 子集 / 指标 |
|---|---|---|
| **H1a** | 纠错 | 子集 A = {CV-A1 错 ∧ 真类∈Top-5 ∧ margin ≤ `q25_A`}；**Rescue Rate** |
| **H1b** | 保真 | 子集 B = {CV-A1 对 ∧ margin ≤ `q25_B`}；**Preservation Rate**、**Damage Rate ≤5%** |
| **H2** | 预算化主动取证 > 静态/规则/池化策略 | C1–C5 |
| **H3** | 弃权降低选择性风险 | 90% coverage 时 Selective Risk 显著低于内层校准的 A1 阈值策略 |

`q25_A` 与 `q25_B` **各自独立计算与冻结**（不再要求两者数值不等），审计字段见 `nested_validation_protocol.md` §3.3。

---

## 2. 架构

```
L4 执行层：状态机 / 预算 / 动作分发 / 终态优先级 R1>R2>R3
      ▲ AgentDecision（action_head + terminal_head + truncated）
L3 Qwen2.5-VL-7B-Instruct（冻结）：Vision Encoder + LM
      ▲ Visual Evidence Cards（3 图/卡）+ 规范化文本字段
L2 证据记忆：Evidence / VisualEvidenceCard / EvidenceAccessLog / ActionEvent
      ▲
L1 DINOv2-B/14（冻结）：z(512) / patch(256×768) / 双向互近邻
```

---

## 3. 视觉输入与 P3

### 3.1 证据卡（`evidence_card_generation.md` §5.2b）

**唯一绑定**：1 条 `LOCAL_MATCH` → 1 张卡 → **3 张图**；三张图的来源**只由 `primary_pair`**（冻结排序第 1 条）决定；
其余 patch 对作为 `attached_pairs` 仅作元数据，**不产图**。

### 3.2 P3 = `Pooled-Visual Policy Baseline`（P0-4 细化）

#### 3.2.1 六维输出与监督（**只用内层 train**）

| 维度 | 语义 | **监督标签** | 参与决策 |
|---|---|---|---|
| 1 | `ACT-RETRIEVE` | 该状态下"先检索支持"是否使最终正确概率提升（rollout 标签，见下） | `should_stop=false` 时三选一 |
| 2 | `ACT-LOCAL` | 同上 | 同上 |
| 3 | `ACT-VERIFY` | 同上 | 同上 |
| 4 | `COMMIT` | 终态为 `COMMIT` 时最终是否正确（1/0） | `should_stop=true` 时终态选择 |
| 5 | `ABSTAIN` | 该样本"应当弃权"（A1 错且证据不足，或 A1 与证据冲突） | 同上 |
| 6 | `FALLBACK_CV` | 该样本"A1 已正确且无额外收益" | 同上 |

**Rollout 标签生成（内层 train，不使用外层）**：
对每个 (state, action) 组合执行 **k=3 次随机后续 rollout**（动作按冻结的规则策略采样，步数 ≤ 剩余预算），
标签 = `mean(final_correct)` 与"不做该动作"的差值 > 0 → 1，否则 0。

**损失（多任务）**：

```
L = CE(action_head_3, y_action) + CE(terminal_head_3, y_terminal) + λ·L2(θ)
```

- 仅用**内层 train** 拟合；`λ` 由内层 val 选；
- `should_stop` **不由**这 6 维决定，而由 L4 的冻结阈值规则决定（见 §6）。

#### 3.2.2 与 P4 的共同点

同一视觉表示（冻结 Qwen Vision Encoder + 固定 `mean⊕max` 池化）、同结构化字段、同 `V_max`、
同动作空间、同预算、同终态规则；**差异仅在决策头**。

---

## 4. Episode 级视觉预算（P0-1）

### 4.1 计数与上限

| 计量 | 字段 | 上限 / 关系 |
|---|---|---|
| 证据数 | `n_evidence` | 受动作数 ≤6 约束 |
| `LOCAL_MATCH` 数 | `n_local_match` | — |
| 卡数 | `n_card` | **= `n_local_match`**；≤ 6 |
| **去重图像数** | `n_image_unique` | ≤ `n_image_processed` |
| **处理图像数** | `n_image_processed` | **= 3 × `n_card`** |
| **累计 token** | `v_used_total` | **= Σ `per_call_visual_tokens`**；≤ **1536** |
| **逐次 token** | `per_call_visual_tokens` | 每项 ≤ **512**；`len` = 模型调用次数 |

### 4.2 P1 的**单次调用**定位（不可隐式多轮）

| 情形 | 处置 |
|---|---|
| 预登记静态证据集 ≤ 512 token | P1 合法 |
| 预登记集 > 512 token | **标 `C4_INVALID`** + 重定义对照（同范围裁剪 P1 与 P4 的可见卡片），**不得**让 P1 跑多次 |

### 4.3 公平性硬要求

- 同初始候选（`a1_top5`，同截断规则）；
- 同可访问卡片集（同生成器、同可见范围）；
- **`v_used_total(P4) ≤ v_used_total(P1)`**。

---

## 5. 动作、证据与事件

### 5.1 五类动作与参数（互斥）

| 动作 | 参数 |
|---|---|
| `ACT-EXPAND` | `{k}`（默认关闭；关闭时 `REJECTED_PRECONDITION`） |
| `ACT-RETRIEVE` | `{candidate}` |
| `ACT-LOCAL` | `{candidate, support_ids}` |
| `ACT-VERIFY` | `{candidate, evidence_ids}`（长度 2，同候选两条 `LOCAL_MATCH`） |
| `ACT-STOP` | `{}`（空对象） |

### 5.2 Evidence ID 与去重

```
evidence_id = "E" + sha256(canonical({kind,candidate,query_id,sorted(support_ids),
                                      canonical_action_params,tool_version}))[:32]
dedup_key   = (action, candidate, canonical_input_evidence_ids, canonical_action_params)
```

### 5.3 `ACT-VERIFY`（P1-2 统一索引与归一化）

```
a_k = F_q[i_k] / ||F_q[i_k]||₂
b_k = F_s^{(m_k)}[j_k] / ||F_s^{(m_k)}[j_k]||₂
pair_vec_k = (a_k + b_k) / 2
mean_patch_vec(e) = (1/|P|) · Σ_k pair_vec_k
```

- `F_q` / `F_s^{(m)}` **一律从冻结缓存索引**（`cache[query_index]` / `cache[support_global_index]`），不重算；
- `d_ch = 1 − cos(mean_patch_vec(e1), mean_patch_vec(e2))`；
- `d_rk = |rank_{e1}(c) − rank_{e2}(c)| / 4`；
- `d_sc = |z_inner(e1.scalar) − z_inner(e2.scalar)|`（z 的均值/方差**只来自内层 train**）；
- `conflict = w1·d_ch + w2·d_rk + w3·d_sc`；`w` 由内层 train 的 L2 逻辑回归拟合（目标 = 候选是否错误），λ 由内层 val 选；
- `τ_c` 纳入内层联合选择；跨轮方差 >0.1 则固定 `q70`。

### 5.4 `ActionEvent`：21 必填 + **action↔params 绑定**（P0-3）

必填 21 项（与 Schema 一致）；新增 **5 条 if-then**：`action` 决定 `action_params` 的合法形状。
运行时另需满足 **R-7**：`ActionEvent.action == normalized_output.action_head.action`，
**R-8**：`action_params` 与 `normalized_output.action_head.params` 深度相等。

### 5.5 `AgentDecision` 分层输出

```json
{"action_head": {"action": "ACT-LOCAL", "params": {"candidate": 12, "support_ids": [1,3]}},
 "terminal_head": {"should_stop": false, "terminal": null, "decision": null,
                   "decision_source": null, "terminal_channel": null, "p_cal": 0.42},
 "truncated": false}
```

Schema 的 **10 条 if-then-else** 强制：动作↔参数、`should_stop`↔`ACT-STOP`、`COMMIT→decision_source="agent"`、
**`FALLBACK_CV→decision_source="a1"`**、`ABSTAIN→decision=null`。

---

## 6. 终态优先级（P0-4）

| 优先级 | 规则 | 条件 | 终态 | `priority_rule` |
|---|---|---|---|---|
| **R1** | 高置信 | `p_cal ≥ τ_hi` ∧ `a1_margin ≥ δ` | `COMMIT`（**优先于 R2**） | `R1_HIGH_CONF` |
| **R2** | 资源耗尽 | 预算/步数/token 任一耗尽 | `FALLBACK_CV` | `R2_EXHAUSTED` |
| **R3** | 低置信 | `p_cal < τ_lo` ∧ 有效证据 ≥3 | `ABSTAIN` | `R3_LOW_CONF` |

**终态来源与成本路径**

| 场景 | `terminal_channel` | 成本 |
|---|---|---|
| R1/R3 在模型调用后判定 | `model` | 计入该次 Qwen/Vision 推理 |
| R2 由 L4 构造（无模型调用） | `rule_override` | 仅 `t_term` |
| 模型输出违反优先级 | `rule_override`（L4 覆盖） | 模型成本照计 + `INVALID_MODEL_OUTPUT` |

---

## 7. 对照矩阵

| 编号 | 方法 |
|---|---|
| **P0** | CV-A1 |
| **P1** | Static-Evidence MLLM（**单次**调用） |
| **P2** | Rule-based Agent |
| **P3** | `Pooled-Visual Policy Baseline` |
| **P4** | Proposed MLLM Agent |
| **P5** | Random-Agent |
| **P6** | Oracle（上界，非方法） |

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

**Table 1**：Rescue/Damage **相对 CV-A1**；ECE 基于 `p_cal`。
**统计**：配对 Group-Cluster Bootstrap（2,000 次，**8,637** 簇）；**C1–C5 全 Holm–Bonferroni**；探索性比较标 `EXPLORATORY`；90% Coverage 风险比较**必须给 CI**。

---

## 9. 表与图（不扩张）

F2（G=16,259）｜F4 **DINO-grounded Patch Evidence Map**（关键 vs 同面积随机遮挡）｜F5 轨迹由 `ActionEvent` 重放｜F6 `B` 曲线标 `B*`｜**Table 5 含 Text-only vs Visual Cards**。

---

## 10. GATE E11-0（定义；本轮不执行）

### 10.1 四阶段与产物（**9 份 JSON + `REPORT.md`**）

| 阶段 | 内容 | 产物 |
|---|---|---|
| **S1 环境** | torch/transformers/CUDA、GPU、显存 | `env.json` |
| **S2 模型与视觉** | Qwen 加载（eval、无梯度）；卡片→视觉编码器真实前向；单图 token 实测 | `model_load.json`、`vision_path.json` |
| **S3 协议与重放** | Schema 正反例；分层输出；120 排列等变；Q/S 互换；重放；ID 去重；初始状态一致 | `schema_check.json`、`equivariance.json`、`replay.json` |
| **S4 成本与合规** | 四类动作 + Qwen + 终态开销；`Qwen/CV-A1` 比值；封存计数；SHA256 | `cost_baseline.json`、`compliance.json`、`sha256_manifest.json` |
| 汇总 | 结论与放行判断 | **`REPORT.md`** |

### 10.2 判据（Schema 与运行时**分开报告**）

| # | 判据 | 类别 |
|---|---|---|
| 1 | 视觉通路真实前向；单次 ≤512、累计 ≤1536 | 运行时 |
| 2 | Text-only 与 Visual-Cards 双路可运行且同源 | 运行时 |
| 3 | 候选 120 排列等变 ≥0.99 | 运行时 |
| 4 | Q/S 互换：`r_free` 双向差 ≤1e-6 | 运行时 |
| 5 | **Schema** 解析 ≥99.5%，6 个 NEG 用例全部拒绝 | **Schema** |
| 6 | 分层输出 10 条规则 100% 生效 | Schema + 运行时 |
| 7 | **R-1~R-14 运行时断言**全部通过（含 `n_image=3·n_card`、`v_used_total=Σper_call`） | 运行时 |
| 8 | 重放状态链一致率 100% | 运行时 |
| 9 | Evidence ID 去重 100%，重复请求成本 0 | 运行时 |
| 10 | `a1_pred` 与 CV-A1 逐条一致（9,331） | 运行时 |
| 11 | 超预算动作被拒绝，超预算执行 = 0 | 运行时 |
| 12 | 封存访问计数 = 0 | 运行时 |
| 13 | SHA256 全部一致 | 运行时 |

> `schema_check.json` 必须**分别**列出"JSON Schema 校验结果"与"运行时验证器（R-1~R-14）结果"两张表，不得合并。

### 10.3 GPU 恢复后第一优先

实测 `Qwen 单次决策成本 / CV-A1 单次推理成本`：**> 8 即停步重审预算**，不得自行放大 `B`。

---

## 11. GATE E11-1 / E11-2 / E11-3（预登记）

| 编号 | 比较 | 阈值 | 校正 |
|---|---|---|---|
| **C1** | P4 vs P0 | Δ ≥ +1.0 pp，CI>0 | Holm |
| **C2** | P4 vs P3 | Δ ≥ +0.5 pp，CI>0 | Holm |
| **C3** | P4 vs P2 | Δ ≥ +0.5 pp | Holm |
| **C4** | P4 vs P1（仅 §4.2 四项满足时有效，否则 `C4_INVALID`） | Δ ≥ +0.5 pp | Holm |
| **C5** | P4 vs P5 | Δ ≥ +1.0 pp | Holm |
| **C6** | H1b Damage | ≤ 5% | — |
| **C7** | 预算对齐 | `C_agent` 差 ≤10%；`v_used_total(P4) ≤ v_used_total(P1)` | — |
| **C8** | Tail | ≥ −0.5 pp | — |

**E11-2**：C1 ≥ +1.0 pp（Holm 后）｜Top-1 ≥ −0.5 pp｜Tail ≥ −1.0 pp｜源正 ≥3/4｜Abstention ≤30%｜90% Coverage 风险（含 CI）｜高置信子集不下降。
**E11-3**：C2 Δ ≥ +0.5 pp（Holm 后）｜C5 ≥ +1.0 pp｜F4 遮挡 `Δ_key−Δ_rand` CI>0｜F5 重放 100%。

**写作纪律**：C2 未过 → 只能报"**在该对照下**池化策略已足够"，不得写"LLM 不可替代/可替代"。

---

## 12. 止损

| 条件 | 动作 |
|---|---|
| E11-0 任一项失败 | 停 |
| P1 实测 `C_agent` > 8 单位 | 停，重审预算 |
| Pilot C1 ≤0 或 C2 ≤0 | 停 |
| Pilot Δ ∈ (0,+0.3 pp) | 1 次协议修正，仍不达则停 |
| 全量 CI 跨 0 | 停 |
| Abstention >30% 或 Tail 退化 >1 pp | 停，回退 CV-A1 |

---

## 13. 合规声明

- `exp_017_agent` **全程零访问** `val_agent`、`Y` 源、**`test_frozen`**；
- 不修改冻结支持集与 `exp_011`–`exp_016`；
- 不扩张六图五表、不新增研究模块；
- **本轮零 GPU**：无 CUDA、无权重加载、无前向、无延迟测量。

---

## 附录：版本关系

| 版本 | 文件 | 状态 |
|---|---|---|
| v1 | `EXP011_FINAL_SPEC.md` | 作废 |
| v2 | `EXP017_AGENT_FINAL_SPEC.md` | 被取代 |
| v3 | `EXP017_AGENT_FINAL_SPEC_v3.md` | 被取代 |
| v3.1 | `EXP017_AGENT_FINAL_SPEC_v3.1.md` | 被取代 |
| v3.1.1 | `EXP017_AGENT_FINAL_SPEC_v3.1.1.md` | 被取代 |
| **v3.1.2** | **本文件** | **待复审** |
