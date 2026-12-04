<!-- SUPERSEDED by EXP017_AGENT_FINAL_SPEC_v3.1.md -->

# EXP017_AGENT_FINAL_SPEC v3（**已被 v3.1 取代**）

> 本文件为 v3，已被 `EXP017_AGENT_FINAL_SPEC_v3.1.md` 取代，不得作为执行依据。
> 保留原因：审计留痕，不删除。

# EXP017_AGENT_FINAL_SPEC v3 — 证据条件化多模态智能体（第三版，待复审）

| 项 | 值 |
|---|---|
| 状态 | **v3（本轮仅规格文档修订，无 GPU、无权重加载、无训练/推理）** |
| 取代 | `EXP011_FINAL_SPEC.md`（v1，作废）、`EXP017_AGENT_FINAL_SPEC.md`（v2，被本版取代） |
| 实验编号 | `exp_017_agent`（避让历史 `exp_011`–`exp_016`） |
| 数据协议 | `CC_core` 118 类 / 9,331 OOF / 4 折 Source-LOSO / 原冻结 5-shot 支持集 |
| 硬约束 | `Y` 源、`val_agent`、`test_frozen` **全程零访问**；**本轮零 GPU** |
| QLoRA | **不在本轮授权**（冲突的触发条件已从 v2 删除，见 §12.4） |
| 配套文件 | `experiments/exp_017_agent/spec/`：`Agent_Action_Schema.json`、`evidence_card_generation.md`、`nested_validation_protocol.md`、`cost_accounting_protocol.md` |

> **声明**：本文档不含任何已完成的 Agent 实验结果。`exp_017_agent` **尚未运行**。

---

## 0. v3 修订索引（对应 GPT 的 P0-1 … P0-11 与 P1）

| 编号 | 要求 | 本版落点 |
|---|---|---|
| **P0-1** | P3 与 P4 共享视觉输入接口 + 内层训练隔离 | §3.2、§7.1 |
| **P0-2** | P1 单次调用 + 共享视觉 token 预算 `V_max`；Text-only vs Cards 进 Table 5 | §4.2、§8.2、§9 |
| **P0-3** | 冻结确定性证据卡；拆两类等变性测试 | `evidence_card_generation.md` §1–§6；§4.3 |
| **P0-4** | `ACT-EXPAND` 优先关闭；若保留则冻结 A1 评分 + 静态 Top-8 | §5.1、§7.2 |
| **P0-5** | `C_base / C_agent / C_total` 三账；Table 4 补齐列 | `cost_accounting_protocol.md`；§8.3 |
| **P0-6** | 动作统一命名；SHA256≥128bit ID；统一 dedup_key；payload 递归不可变 | §5.1、`Agent_Action_Schema.json` §3–§4 |
| **P0-7** | `ActionEvent` 重放字段扩充 | `Agent_Action_Schema.json` `ActionEvent`；§5.4 |
| **P0-8** | 内层重训全部可学习组件；分位数阈值；ABSTAIN/FALLBACK 定义；≥2,000 独立 query | `nested_validation_protocol.md` §2、§3、§4、§6 |
| **P0-9** | 首版 `ACT-VERIFY` 限定 `LOCAL_MATCH` 三路冲突 | §5.3、`nested_validation_protocol.md` §5 |
| **P0-10** | Coverage 定义统一；校准 90% coverage；Holm 校正 | §8.1、§8.4 |
| **P0-11** | 删除 QLoRA 触发条件，本轮不授权 | §12.4 |
| **P1** | 修 diff（P0–P5 + P6 Oracle）、inventory §1.1/§1.2、Table 1 口径、E11-0 表述、E11-1/E11-3 预登记表 | `SPEC_REVISION_DIFF_v3.md`、`dataset_inventory/DATASET_INVENTORY.md`、§8.2、§10、§11 |

---

## 1. 研究问题与假设

**问题**：在冻结 DINOv2 与冻结 5-shot 支持集下，以**确定性视觉证据卡**为条件、受预算约束的智能体，
能否超过最强纯 CV 基线 **CV-A1 = 0.7945 / 0.7994（seed42）**，且增益可归因于**证据推理**而非容量？

**配对口径（硬规则）**：显著性检验一律使用 **seed42 逐样本预测**做配对 bootstrap；三种子均值（0.7948 ± 0.0004）仅作稳定性补充。

### 1.1 三个假设（均可检验）

| 编号 | 假设 | 子集 / 指标 |
|---|---|---|
| **H1a** | 纠错：Agent 能纠正 CV-A1 的高不确定性错误 | 子集 A = {A1 错 ∧ 真类∈Top-5 ∧ A1 margin ∈ 最低 25%}；**Rescue Rate**、Conditional Accuracy |
| **H1b** | 保真：Agent 不破坏 CV-A1 的正确判断 | 子集 B = {A1 对 ∧ margin ∈ 最低 25%}；**Preservation Rate**、**Damage Rate ≤ 5%** |
| **H2** | 固定增量预算下，主动取证 > 静态单次 / 规则 / 同信息 MLP | P4 vs P1/P2/P3，ΔMacro-F1 ≥ +0.5 pp 且 CI 下界 > 0 |
| **H3** | 证据驱动弃权在同等 coverage 下降低选择性风险 | 90% coverage 时 Selective Risk 显著低于**内层校准**的 A1 阈值策略 |

> H1a 与 H1b **必须同时报告**；只报纠错不报破坏 = 选择性报告。

---

## 2. 架构总览

```
L4 执行层：状态机 / 预算 / 动作分发 / 三终态
      ▲ 受约束 JSON（Agent_Action_Schema.json）
L3 Qwen2.5-VL-7B-Instruct（冻结）：视觉编码器 + LM 头
      ▲ ①Visual Evidence Cards（真实图像）  ②规范化文本字段
L2 证据记忆：Evidence（递归不可变）+ EvidenceAccessLog + ActionEvent
      ▲
L1 DINOv2-B/14（冻结）：z(512) / patch(256×768) / 双向互近邻匹配
```

---

## 3. 视觉输入接口（P0-1 核心）

### 3.1 证据卡（详见 `evidence_card_generation.md`）

每张卡 = **3 张真实图像** + 规范化字段：

| 字段 | 内容 |
|---|---|
| `query_crop` | 查询图在匹配 patch 处的 28×28 裁剪，bicubic 上采样至 84×84 |
| `support_crop` | 对应支持 patch 的同规格裁剪 |
| `overlay` | 查询裁剪 + 匹配区域框（1 px 红线、5 px 十字、**无文字**） |
| `patch_pairs` | Top-5 互近邻 patch 对（固定排序、固定含并列规则） |
| `scores` | `r_free`、`r_pos`、`a1_score`、`a1_margin`（12 位有效数字） |
| `sha256` | 卡片字节级哈希（写入 `ActionEvent.visual_card_hashes`） |

### 3.2 **P3 与 P4 的共享视觉接口**（P0-1）

> 关键设计：P3 与 P4 **必须消费同一份视觉表示**，否则"LLM 决策 vs 策略网络"的对照不成立。

| 项 | P3（MLP-based Agent） | P4（MLLM Agent） |
|---|---|---|
| 视觉来源 | **同一**冻结 Qwen Vision Encoder 输出的视觉 token 池（`V_max` 内）**+** 同一 DINO 证据卡字段 | 同左 |
| 视觉池化 | 对视觉 token 池做**固定、无参数**的池化（`mean + max` 拼接，维度 `2d_v`） | 不池化（token 直接进 LM） |
| 结构化输入 | 卡片 `scores` + `patch_pairs` 的固定展平（同 P4 的文本字段） | 同左 |
| 策略头 | `MLP(2d_v + d_struct → 128 → 5+1)` | Qwen LM 头 + 受约束 JSON 解码 |
| 动作空间 | 同一 5 个 `ACT-*` | 同左 |
| 预算 / 停止规则 | 同左 | 同左 |
| 可训练参数 | MLP 头（内层 train 拟合） | **无**（Qwen 冻结） |

**"同信息"的操作化定义**（可审计）：
1. 两者在每一步拿到的**证据卡集合完全相同**（同一 `card_id`、同一 `sha256`）；
2. 两者看到的**数值字段完全相同**（同一 JSON 序列化）；
3. 两者的**视觉 token 上限相同**（`V_max`）；
4. 差异**仅**在"如何把 (视觉池化 + 数值) 映射到动作"。

### 3.3 内层训练隔离（P0-1）

| 规则 | 说明 |
|---|---|
| P3 的 MLP 头 | **只在当前内层的 2 个 train 来源**上拟合；val 来源仅用于选正则强度；外层零参与 |
| P3 的视觉池化 | **无参数**，不允许训练（否则与 P4 的"冻结视觉"不再可比） |
| P3 的输入标准化 | 仅由 train 来源拟合 |
| P4 的 Prompt | 由内层 OOF 选择版本，**同版本**用于 P3 的数值字段展平模板（保证同信息） |
| 交叉污染禁令 | P3 与 P4 不得共享任何在外层数据上拟合的参数 |

---

## 4. 输入预算与对照（P0-2）

### 4.1 视觉 token 预算 `V_max`

| 项 | 值 |
|---|---|
| 单张卡片视觉 token | 84×84 图像 ≈ 由 Qwen 视觉编码器按 patch 划分，实测记录（E11-0） |
| 单次调用图像数上限 | **3**（1 查询卡 + ≤2 候选卡） |
| **`V_max`** | **1536 visual tokens / 单次调用**（P1 与 P4 **共享同一上限**） |
| P4 累计约束 | 累计视觉 token ≤ `V_max × 6`（步数上限），且 Table 4 报告实际累计量 |

### 4.2 P1（Static-Evidence MLLM）定义

- **单次** Qwen 调用：一次给出全部候选的证据卡（受 `V_max` 约束，超限则按 `a1_score` 降序截断到 5 个候选中的前若干）；
- 无多轮、无工具调用；
- 其 `Incremental` 成本即"一次调用"，作为 P4 多轮的成本**下界参照**。

---

## 5. 动作、证据与事件（P0-6 / P0-7 / P0-9）

### 5.1 五类动作（统一命名）

| 动作 | 语义 | 产出证据 | 前置条件 |
|---|---|---|---|
| **`ACT-EXPAND`** | 候选扩展（**默认关闭**，见 §7.2） | 无（仅更新候选集） | 仅当 `expand_enabled = True` |
| **`ACT-RETRIEVE`** | 检索候选类的 5 张支持样本 | `SUPPORT_RETRIEVAL` | 该候选未检索过 |
| **`ACT-LOCAL`** | 局部匹配比对 | `LOCAL_MATCH`（含卡片） | 已 `ACT-RETRIEVE` |
| **`ACT-VERIFY`** | 冲突核验（**首版限定 `LOCAL_MATCH` 对**） | `CONFLICT` | 该候选 ≥2 条 `LOCAL_MATCH` |
| **`ACT-STOP`** | 终态：`COMMIT` / `ABSTAIN` / `FALLBACK_CV` | **无**（终态不产生证据） | 预算/步数耗尽或置信达标 |

### 5.2 Evidence ID 与去重（P0-6）

```
evidence_id = "E" + sha256(canonical({kind, candidate, query_id, sorted(support_ids),
                                      canonical_action_params, tool_version}))[:32]   # 128 bit
dedup_key   = (action, candidate, canonical_input_evidence_ids, canonical_action_params)
```

- `canonical(x)` = `json.dumps(x, sort_keys=True, separators=(',',':'), ensure_ascii=False, allow_nan=False)`；
- 浮点先按 **12 位有效数字** 舍入，保证跨 float32/float64 稳定；
- **payload 递归不可变**：`frozen dataclass` + `MappingProxyType` + `tuple`；JSON 仅是序列化形式；
- 去重命中 → 返回既有 `evidence_id` + 写 `EvidenceAccessLog` + **成本计 0**。

### 5.3 `ACT-VERIFY` 首版范围（P0-9）

仅接受同一候选的两条 `LOCAL_MATCH` 证据（不同支持样本或不同裁剪），计算三路冲突：

```
d_ch = 1 − cos(mean_patch_vec(e1), mean_patch_vec(e2))
d_rk = |rank_{e1}(c) − rank_{e2}(c)| / 4
d_sc = |z(e1.scalar) − z(e2.scalar)|
conflict = w1·d_ch + w2·d_rk + w3·d_sc           # w 由内层 L2 正则线性模型拟合
```

`conflict > τ_c` → 强制再取证或 `ABSTAIN`。**首版禁止**跨候选证据对与 `PROTOTYPE` 参与。

### 5.4 `ActionEvent` 重放字段（P0-7）

必填：`event_id`、`step_id`、`action`、`input_evidence_ids`、`output_evidence_ids`、`candidate_ids`、`action_params`、`cost`、`latency_ms`、`status`、
**`input_state_hash`、`output_state_hash`、`visual_card_hashes`、`tool_result_hashes`、`feature_version`、`tool_version`、`model_version`、`prompt_hash`、`decoding_config`、`raw_model_response`、`normalized_output`**。

完整 JSON Schema 见 `Agent_Action_Schema.json`。重放要求：给定 `episode_{query_id}.json` 可**逐事件重建**状态链，
`output_state_hash` 与下一事件 `input_state_hash` 必须连续相等（E11-0 验证）。

---

## 6. 预算与停止

| 项 | 值 |
|---|---|
| 最大步数 | 6（不含终态） |
| 增量预算 `C_agent` | `B ∈ {1, 2, 4, 6, 8}`（单位：CV-A1 = 1.0） |
| 置信停止 | `p_cal ≥ τ_hi` 且 `a1_margin ≥ δ` → `COMMIT` |
| 低置信 | `p_cal < τ_lo` 且证据数 ≥ 3 → `ABSTAIN` |
| 强制停止 | 预算/步数耗尽 → `FALLBACK_CV` |
| 阈值来源 | 内层 OOF；`δ`、`τ_c` 用**内层经验分位数**（见 `nested_validation_protocol.md` §3） |

**校准置信度**（`p_cal`）：由内层拟合的 5 参数线性模型 + sigmoid，输入 `[a1_margin, n_valid_evidence, conflict, logit(p_c3), rank_disagreement]`。
Qwen 自报 confidence **不得**直接当概率。

---

## 7. 对照矩阵（P0-4 修订）

### 7.1 P0–P6

| 编号 | 方法 | 作用 |
|---|---|---|
| **P0** | **CV-A1** | 主基线（0.7945 / 0.7994） |
| **P1** | **Static-Evidence MLLM**（单次调用，§4.2） | 检验"多轮"是否必要 |
| **P2** | **Rule-based Agent**（阈值驱动，无学习） | 检验"LLM 决策"是否必要 |
| **P3** | **MLP-based Agent** = *Same-information Policy Baseline*（§3.2） | **最关键对照** |
| **P4** | **Proposed MLLM Agent** | 主方法 |
| **P5** | **Random-Agent**（随机合法动作，同预算） | 下界 |
| **P6** | **Oracle**（真标签选择动作/候选） | **上界，非方法**，标注 `ORACLE — not a method`，不入主表排名 |

**命名纪律**：P3 与 P4 **不得**称"参数量匹配"（7B vs 小型 MLP 无法匹配），统一称
**Same-information Policy Baseline**。

**对齐硬要求（P1–P5）**：同工具（同一 L1 证据函数/同一卡生成器）、同划分（同一 4 折、同一 group）、
同预算（`C_agent` 对齐 ≤10%）、同停止规则与同阈值来源（内层 OOF）。

### 7.2 `ACT-EXPAND` 策略（P0-4）

| 选项 | 规则 |
|---|---|
| **默认（推荐）** | **关闭**：候选固定为 CV-A1 的 Top-5，动作空间不含 `ACT-EXPAND` |
| 若保留 | 必须同时满足：(a) 扩展目标为 `c3_top8` 且**A1 评分对 8 个候选完整可用**；(b) **静态 Top-8 对照**并列一行（A1 分数在 Top-8 取 argmax，无 Agent）；(c) 报告 Top-8 的 Recall 与 Oracle 上界；(d) 证明增益不来自候选范围扩大 |

**若未做 (b)(c)(d)，`ACT-EXPAND` 必须关闭。**

---

## 8. 指标口径（P0-10 / P1）

### 8.1 覆盖与选择性（统一定义）

```
Coverage           = ( #COMMIT + #FALLBACK_CV ) / N
Selective Accuracy = 正确数 / ( #COMMIT + #FALLBACK_CV )
Selective Risk     = 1 − Selective Accuracy
Abstention Rate    = #ABSTAIN / N
Fallback Rate      = #FALLBACK_CV / N
Full Macro-F1      = 在全部 N 上计算（ABSTAIN 一律计错）
```

| 终态 | 输出 | Full 指标 | Coverage |
|---|---|---|---|
| `COMMIT` | 类别 | 正常 | ✅ |
| `FALLBACK_CV` | **原 A1 判断**（视为保留） | 正常 | ✅ |
| `ABSTAIN` | **不输出类别** | **计错**；且视为**未保留** | ❌ |

### 8.2 Table 1 指标口径（P1 清理）

| 列 | 定义（务必写进表注） |
|---|---|
| Macro-F1 | 118 类等权 F1 的算术平均 |
| Top-1 | 全量准确率 |
| Top-5 Conditional Acc | 真类在 Top-5 的子集上的准确率 |
| **Rescue** | `#(CV-A1 错 ∧ 本方法对)` —— **对照对象是 CV-A1**（不是 C3） |
| **Damage** | `#(CV-A1 对 ∧ 本方法错)` —— 含 `ABSTAIN` 计入错误的情形 |
| **Net** | `Rescue − Damage` |
| ECE | 15 bin，基于**校准后** `p_cal`；未校准的 Qwen confidence 不计算 ECE |
| Coverage / Selective Risk | 按 §8.1 |

> **口径纪律**：早期实验（exp_010a/014）的 R/D 是**相对 C3**；本表的 R/D 是**相对 CV-A1**。
> 两者不可混引，表注必须写明"vs. CV-A1"。

### 8.3 成本（P0-5）

见 `cost_accounting_protocol.md`：`C_base / C_agent / C_total` 三账，`B={1,2,4,6,8}` 为**增量**预算，离线成本单列。

### 8.4 统计检验（P0-10）

| 项 | 规定 |
|---|---|
| 主检验 | 配对 **Group-Cluster Bootstrap**（按 `group_id` 聚类，2,000 次，取 **8,637** 个 OOF 簇） |
| 报告 | Δ 点估计 + 95% CI（2.5 / 97.5 分位） |
| 多重比较 | E11-1/E11-3 中的 **≥3 组比较**必须做 **Holm–Bonferroni** 校正（α=0.05），并同时给出未校正与校正后的结论 |
| 禁用 | 用单种子 CI 代表多种子均值；把三 seed 均值与单 seed 方法配对 |

---

## 9. 表与图（不扩张）

六图五表结构不变；**唯一内容变更**：

| 项 | 变更 |
|---|---|
| F2 | HUST 官方 G = **16,259**；第三方 `GuoXueDaShi_1390` 5,019 单列"不参与实验" |
| **F4** | 名 **DINO-grounded Patch Evidence Map**（禁称 Qwen Attention）；遮挡检验改为**关键 vs 同面积随机**配对比较 |
| F5 | 轨迹必须由 `ActionEvent` **重放**生成 |
| F6 | 横轴为增量预算 `{1,2,4,6,8}` |
| **Table 5** | **新增消融行：Text-only Evidence vs Visual Evidence Cards**（P0-2） |

---

## 10. GATE E11-0（工程自检，本轮**不执行**，仅定义）

| # | 检查 | 判据 |
|---|---|---|
| 1 | 环境快照 | Python/PyTorch/Transformers 版本、GPU 型号与显存，落 `preflight/env.json` |
| 2 | Qwen 权重加载 | 可加载、`eval()`、无梯度；记录 `model_version` 哈希 |
| 3 | 视觉通路 | 证据卡 → 视觉编码器**真实前向**成功；记录 visual token 数 ≤ `V_max` |
| 4 | 双路输入 | Text-only 与 Visual-Cards 两套输入均可运行；字段与图像**同源校验** |
| 5 | 候选置换等变 | 120 排列，候选等变率 **≥ 0.99** |
| 6 | Query/Support 互换一致性 | `r_free` 双向差 ≤ 1e-6 |
| 7 | JSON Schema | 受约束输出解析成功率 ≥ **99.5%**；非法引用 100% 拦截 |
| 8 | ActionEvent 重放 | 落盘→重放状态链一致率 **100%** |
| 9 | Evidence ID | 去重 100%；重复请求成本计 0 |
| 10 | 初始状态一致性 | `a1_pred` 与 CV-A1 预测逐条一致（9,331 条） |
| 11 | **成本实测** | 四类证据动作 + **Qwen 推理** + **终态执行**各自的 latency / FLOPs / VRAM / 缓存读取，写入 `cost_baseline.json` |
| 12 | 终态合法性 | 三终态均可**在不产生新证据**的情况下完成 |
| 13 | 封存核验 | `Y` / `val_agent` / `test_frozen` 访问计数 == 0 |
| 14 | SHA256 | 支持集、patch 缓存、组件缓存、清单全部一致 |

> 第 11 项的表述按 P1 修订：必须覆盖 **"四类证据动作 + Qwen 推理 + 终态执行开销"**，
> 不得只测工具而漏掉模型推理与终态。

---

## 11. GATE E11-1 / E11-2 / E11-3（预登记比较表，P1）

### 11.1 E11-1 内层 Pilot（≥ 2,000 独立 `query_id`）

| 检验编号 | 比较 | 阈值 | 校正 |
|---|---|---|---|
| **C1** | P4 vs **P0** | Δ ≥ +1.0 pp，CI 下界 > 0 | Holm |
| **C2** | **P4 vs P3**（同信息策略） | Δ ≥ **+0.5 pp**，CI 下界 > 0 | Holm |
| **C3** | P4 vs **P2**（规则） | Δ ≥ +0.5 pp | Holm |
| **C4** | P4 vs **P1**（静态单次） | Δ ≥ +0.5 pp | Holm |
| **C5** | P4 vs **P5**（随机） | Δ ≥ +1.0 pp | — |
| **C6** | H1b **Damage Rate** | ≤ **5%** | — |
| **C7** | 预算对齐 | P1/P2/P3 与 P4 的 `C_agent` 差 ≤ 10% | — |
| **C8** | Tail 不退化 | ≥ −0.5 pp | — |

### 11.2 E11-2 四折全量（外层只评一次）

| 检验 | 阈值 |
|---|---|
| C1（P4 vs P0） | Δ ≥ +1.0 pp，CI 下界 > 0（Holm 校正后） |
| Top-1 | ≥ −0.5 pp |
| Tail-F1 | ≥ −1.0 pp |
| 源正数 | ≥ 3/4 |
| Abstention Rate | ≤ 30%（同时报 Fallback Rate） |
| 90% Coverage 选择性风险 | 显著低于内层校准的 A1 阈值策略 |
| 高置信子集 | 不低于 CV-A1 |

### 11.3 E11-3 机制归因

| 检验 | 阈值 |
|---|---|
| **C2（P4 vs P3）** | Δ ≥ **+0.5 pp** 且 CI 下界 > 0（Holm 校正后） |
| C5（P4 vs P5） | Δ ≥ +1.0 pp |
| F4 遮挡 | `Δ_key − Δ_rand` 的配对 CI 下界 > 0 |
| F5 重放 | 100% |

**写作纪律**：C2 未过 → 只能报告"策略增益来自信息与预算，而非 LLM"，**不得**宣称 MLLM 不可替代。

---

## 12. 止损、归因与 QLoRA（P0-11）

### 12.1 阶段推进（禁止跳阶、禁止同进程）

```
E11-0 工程自检 → 复审 → E11-1 内层 Pilot（≥2,000，独立进程） → 复审 → E11-2 外层一次性评测 + E11-3 归因
```

### 12.2 止损条件

| 条件 | 动作 |
|---|---|
| E11-0 任一项失败 | 停；只报工程结论 |
| Pilot C1 ≤ 0 | 停 |
| Pilot C2 ≤ 0 | 停，并记录"MLLM 决策未胜同信息策略" |
| Pilot Δ ∈ (0, +0.3 pp) | 允许 1 次协议修正（不得改数据），仍不达则停 |
| 全量 CI 跨 0 | 停，不进入组合 |
| Abstention > 30% 或 Tail 退化 > 1 pp | 停，回退 CV-A1 |

### 12.3 归因纪律

1. 必须同时报告 C1–C5；
2. P4 > P0 但 P4 ≈ P3 → 结论只能是**"增益来自信息与预算，而非 LLM"**；
3. 仅 Tail 提升 → 附 39 类的功效分析；
4. 全部负结果保留在仓库。

### 12.4 QLoRA（**本轮不授权**）

- v2 中"三条触发条件"**已删除**（与"QLoRA 不在本轮授权"存在冲突）；
- 本版明确：**`exp_017_agent` 全程不进行任何形式的 L3 微调**（含 LoRA/QLoRA/adapter）；
- 若未来需要，必须由主控单独开轮次并重新冻结规格。

---

## 附录 A：数字来源

| 数字 | 来源 |
|---|---|
| CV-A1 0.794501 / 0.799378；三种子 0.7948 ± 0.0004 | `experiments/exp_012/metrics/exp012_summary.json` |
| C3 0.713334 / 0.716108；分折 | `experiments/exp_009b/audit/baseline_recomputed.json` |
| B7b 0.767798 / 0.772157 | `experiments/exp_010b/audit/baseline_audit.json` |
| 归因 +8.12 pp、交互 +1.31 pp | `experiments/exp_014/metrics/exp014_attribution.json` |
| 142 / 129 / 118；443；8,949；6 组 SHA | `experiments/exp_007_crosscarrier_data_audit/gate_x1_summary.json` |
| **8,637** OOF 有效簇 | 复算 `experiments/exp_009b/pilot/c3_oof_predictions.npz` |
| HUST 官方 G = **16,259**；总计 140,053 | `dataset_inventory/DATASET_INVENTORY.md` §1.2 |
| 第三方 `GuoXueDaShi_1390` = 5,019（不参与实验） | 同上 |
| Pilot 偏差 6–8 pp | `experiments/mechanism_evidence/mechanism_screening_cn.md` §4 |

## 附录 B：本轮**未**做的事

- ❌ 无 GPU 调用、无权重加载、无前向测试
- ❌ 无训练 / QLoRA / 全量推理 / 阈值搜索 / Prompt 优化
- ❌ 未访问 `Y` / `val_agent` / `test_frozen`
- ❌ 未修改冻结支持集与 `exp_011`–`exp_016` 历史结果
