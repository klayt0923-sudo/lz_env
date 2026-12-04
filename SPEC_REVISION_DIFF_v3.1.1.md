# SPEC 修订差异（v3.1 `9bbc69c` → v3.1.1）

> 依据：GPT 对 v3.1 的复审（CONDITIONAL HOLD，暂不 FREEZE、暂不执行 E11-0）
> 范围：**纯文档 / JSON Schema / 协议**；零 GPU、无权重加载、无前向/微基准
> 状态：v3.1.1 待复审；v3.1 被取代（保留留痕）

---

## 0. 总览

| 类别 | 数量 | 状态 |
|---|---:|---|
| P0 修订 | 5 | 全部落实 |
| P1 修订 | 3 | 全部落实 |
| 文件 | 6 | 全部更新/新增 |
| 未变更 | — | 研究路线、数据协议、基线数值、六图五表、历史负结果、QLoRA 禁令 |

---

## 1. P0 级修订

| 编号 | v3.1 | v3.1.1 |
|---|---|---|
| **P0-1**（视觉预算公平性） | `V_max_episode=1536` 已定，但未把 **Card / 图像 / Token** 三者分开计数；未规定 P1/P4 的 token 记录义务；未处理"Qwen 单次装不下" | **三级计数**：`N_evidence` / `N_card`（1 条 LOCAL_MATCH = 1 卡）/ `N_img`（**=3×N_card**）/ `V_used`；P1 与 P4 **同初始候选、同可访问卡片集、同 Episode Token 预算**；双方 `EpisodeLog.visual_budget` 必记四项；若 `V_used(P1) > 512` 需拆分，则 **`V_used(P4) ≤ V_used(P1)`**，该点记 `B*`，其余预算仅作 F6 |
| **P0-2**（`B*` 与成本匹配） | `B*` 被当作"已对齐"的比较点 | **`B*` 只是上限 + F6 节点**；C4 必须实测满足**四项前置**（`C_agent` 差 ≤10%、同 Token 上限、同初始证据与候选、同停止规则），任一不满足标 **`C4_INVALID`**；**P1 实测 > 8 单位立即停步重审预算** |
| **P0-3**（Schema 与必填项） | `ActionParams` 同时含 `terminal/decision`（重复）；动作参数未互斥；`FALLBACK_CV` 未约束输出 A1 | **移除 `ActionParams` 中的 `terminal/decision`**；5 个动作参数各成独立 `$def`，用 `oneOf` + **10 条 `if-then-else`** 绑定；`ACT-STOP` = **空参数对象**；新增 `decision_source`（`COMMIT→"agent"`、**`FALLBACK_CV→"a1"` 且运行时断言 `decision==a1_pred`**、`ABSTAIN→null`）；**21 个必填字段**（正文统一，v3.1 正文误写 18）；附 **5 正例 + 6 反例**测试清单 |
| **P0-4**（`q25` 来源隔离） | 只说"内层经验分位数" | **`q25_A` / `q25_B` 均取自各外层折专属 inner OOF**；列明**四类禁用来源**（外层 held、外层 OOF、未交叉拟合的训练集预测、其他折 inner OOF）；写入 `frozen_thresholds.json` 并附 `n_A/n_B/source/rounds` |
| **P0-5**（P3 六维与状态机） | 只说 `MLP(…→6)` | 明确 6 维 = **3 非终态（RETRIEVE/LOCAL/VERIFY）+ 3 终态（COMMIT/ABSTAIN/FALLBACK_CV）**；`should_stop` 由**冻结校准置信度 + 阈值规则**确定（true→强制 `ACT-STOP`；false→三选一）；**P4 遵循同一外部执行规则**（规则在 L4，不由 LLM 决定） |

---

## 2. P1 级修订

| 编号 | 内容 |
|---|---|
| **P1-1** | 明确 **`Evidence` ≠ `VisualEvidenceCard`**：1 条 `LOCAL_MATCH` → 恰好 1 张卡 → **3 张图**；`SUPPORT_RETRIEVAL/GLOBAL/CONFLICT` **不产卡**；`N_img = 3×N_card` 为硬等式；Schema 新增 `VisualEvidenceCard` 定义（`n_images` const 3） |
| **P1-2** | 统一向量加法与缓存索引：`pair_vec = (L2(F_q[i]) + L2(F_s[j]))/2`，**先归一化再相加再平均**（不是先加后归一化）；`F` 一律从**冻结缓存索引**；`d_sc` 的 z 统计量**仅来自内层 train**；`w` 为内层 **L2 逻辑回归**（目标 = 候选是否错误）；`τ_c` 纳入内层联合选择，跨轮方差 >0.1 则固定 `q70` |
| **P1-3** | E11-0 审计清单改为 **9 份 JSON + `preflight/REPORT.md`**；`C2` 改为**克制表述**（只说明"在该对照下"的差异，不构成 LLM 可替代/不可替代的一般结论） |

---

## 3. 文件变更

| 文件 | 变更 |
|---|---|
| `EXP017_AGENT_FINAL_SPEC_v3.1.1.md` | **新增** |
| `SPEC_REVISION_DIFF_v3.1.1.md` | **新增**（本文件） |
| `spec/Agent_Action_Schema.json` | **重写**：5 个参数 `$def`、`AgentDecision` 10 条 `if-then-else`、`decision_source`、`VisualEvidenceCard`、`ActionEvent` 21 必填、`EpisodeLog.visual_budget` 加 `n_evidence` |
| `spec/evidence_card_generation.md` | 加 **§5.2 三级计数**；加 **特征索引与向量加法规范** |
| `spec/nested_validation_protocol.md` | §3.3 改为 **inner OOF 专属来源 + 四类禁用来源** |
| `spec/cost_accounting_protocol.md` | §4 重写为 **4.1 `B*` 仅上限/节点**、**4.2 C4 四项实测前置**、**4.3 视觉预算受限**、**4.4 P1>8 停步红线**；§9 改为 **9 JSON + REPORT.md** |

---

## 4. 未变更

- 研究路线、`CC_core` 协议（118 类 / 9,331 / 4 折 / 冻结支持集 / 443 / 8,949 与 8,637 分离）
- 基线数值（0.7945 / 0.7161 / 0.7678 / Oracle 0.8909）
- H1a/H1b 子集定义（仅细化 `q25` 来源）
- 六图五表（F4 名称、Table 5 的 Text-only vs Cards 消融）
- 历史 `exp_011`–`exp_016` 未改动
- **QLoRA 全程不授权**

---

## 5. 复审检查点

1. **P0-1**：三级计数是否足以防止"P4 看更多证据"？`N_img = 3×N_card` 是否在 `EpisodeLog` 中强制？
2. **P0-2**：C4 的四项前置是否可在 E11-1 之前实测？`C4_INVALID` 的处置是否明确？
3. **P0-3**：10 条 `if-then-else` 是否覆盖全部非法组合？`ACT-STOP` 空参数 + `FALLBACK_CV→decision_source="a1"` 是否闭环？
4. **P0-4**：四类禁用来源是否穷尽？`q25_A/q25_B` 的写入字段是否可审计？
5. **P0-5**：6 维输出语义与 `should_stop` 规则是否与 Schema 的 10 条一致？
6. **P1-2**：向量加法顺序（先归一化再相加）是否与 `d_ch` 实现一致？
7. **P1-3**：9 JSON + REPORT.md 是否与 `cost_accounting_protocol.md` §9 一致？

---

## 6. 合规声明（本轮）

- ❌ 无 GPU 调用、无 CUDA 初始化、无权重加载、无前向/延迟测量
- ❌ 无训练 / LoRA / QLoRA / 全量推理 / 阈值搜索 / Prompt 调优
- ❌ `exp_017_agent` 全程零访问 `val_agent`、`Y` 源、`test_frozen`
- ❌ 未修改冻结支持集与 `exp_011`–`exp_016`
- ❌ 未扩张六图五表、未新增研究模块
