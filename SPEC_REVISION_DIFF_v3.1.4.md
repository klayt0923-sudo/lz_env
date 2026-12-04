# SPEC 修订差异（v3.1.3 `d862083` → v3.1.4）

> 依据：GPT 对 v3.1.3 的复审（CONDITIONAL HOLD，暂不 FREEZE、暂不执行 E11-0）
> 范围：**纯文档 / JSON Schema / 协议**；零 GPU、无权重加载、无前向/微基准
> 主题：**跨文件闭合**（8 项 P0 + 10 项审计）

---

## 0. 总览

| 类别 | 数量 | 状态 |
|---|---:|---|
| P0 修订 | 8 | 全部落实 |
| 审计核查 | 10 | 全部执行（结果见 §3） |
| 文件 | 6 | 全部更新/新增 |
| 未变更 | — | 研究路线、数据协议、基线数值、六图五表、历史负结果、QLoRA 禁令 |

---

## 1. P0 级修订

| 编号 | v3.1.3 | v3.1.4 |
|---|---|---|
| **P0-1** | `nested §8` 审计钩子仍写 `q25_A ≠ q25_B` 且"各自有独立记录" | 改为两行：**独立计算** + **子集隔离（`n_intersection == 0`）**；正文明确**不要求数值不等**；只保留 `query_id_set_sha256` 与 `hash_of_sorted_pairs` 两类可复现哈希 |
| **P0-2** | `evidence_card §5.3` 仍有一份**旧 dataclass**（含 `patch_pairs` 复数、PNG bytes 字段），与 §5.2b 的新 dataclass 并存；`patch_pair_source` 未入 `required`；非 LOCAL_MATCH 证据也受卡约束 | ①删除 §5.3 重复 dataclass，全篇**只保留一个** 12 字段 dataclass（与 Schema 逐字段一致）；②Schema `patch_pair_source` → **required**；③`valid`/`card_id`/`patch_pairs` 的 `if-then` **限定 `kind==LOCAL_MATCH`**，新增 `GLOBAL/SUPPORT_RETRIEVAL/CONFLICT` 分支（`card_id=null`、`patch_pairs=[]`、`patch_pair_source="not_applicable"`、`valid=true`）；④新增 §2.2 适用范围表与 **Evidence↔Card 的 `query_id`/`candidate`/`support_ids` 一致性**（R-18 扩展） |
| **P0-3** | 终态规则在 SPEC 与 cost 协议中表述略有差异；无模型输出时的降级未写死；`channel`↔`charge` 未成表；R2 归属不清 | 两文件改为**同一张表**（R1/R2/R3 + `allowed_terminals` + 归属）；新增**无有效模型输出 → L4 确定性降级**（`FALLBACK_CV` 优先，否则 `ABSTAIN`，**绝不 COMMIT**）；新增 **`channel`↔`charge` 三行映射表**并列非法组合；明确 **R2 归属**（有输出→模型；无→L4） |
| **P0-4** | `U(COMMIT) ≥ 0 = U(ABSTAIN)`，并列优先 COMMIT → **ABSTAIN 永无正样本**，该维不可训练 | 重设效用：`U(COMMIT)=±1`、`U(FALLBACK_CV)=±1`、`U(ABSTAIN)=0`；**标签 = 当前 `allowed_terminals` 内的效用 argmax**；**掩码 CE**（训练与推理同一掩码）；三种终态均有可执行监督（详见 §4） |
| **P0-5** | `model_call_id`/`terminal_charge` 为可选；无账本；无终态审计字段 | 两者**纳入 `required`**（21 → **23** 字段）+ 4 条条件约束；新增 **`call_ledger`**（`model_call_id/step_id/attempt/visual_tokens/cost/purpose`）；`EpisodeLog` 增 `call_ledger` 必填；成本按 `model_call_id` 聚合（R-15） |
| **P0-6** | `n_image_processed = 3 × n_card` 写成恒等式（缓存开启时不成立） | 删除该恒等式；改 `n_card = n_local_match_valid`；**cache off：`processed = 3·n_card`**；**cache on：`processed = 3·n_card − hits`**；恒有 `processed + hits == 3·n_card`；新增 `image_cache_scope`（`episode`）、`image_cache_key`（`sha256(image_png_bytes)`）、`image_cache_hits` |
| **P0-7** | 重试规则未统一；P1 可重试；`n_model_calls` 与 `events` 上限未对齐 | 写死 **C-1~C-8**：非终态动作 ≤6、额外终态 ≤1、重试 ≤1 次且**计入**调用/Token/成本、**`n_model_calls ≤ 7`**、`len(per_call)==n_model_calls==len(call_ledger)`、`events ≤ 7`、**P1 单次且不得重试**（否则 `C4_INVALID`）、重试将突破上限则 `INVALID_MODEL_OUTPUT` → `rule_only` 终态 |
| **P0-8** | `ACT-STOP` 一律计一次 Qwen 决策成本 | 成本表按三路径分列：`same_call` → **仅 `t_term`**；`extra_call` → `t_term + t_model`；`rule_only` → **仅 `t_term`** |

---

## 2. Schema 字段变更

| 定义 | 变更 |
|---|---|
| `ActionEvent.required` | 21 → **23**（+`model_call_id`、+`terminal_charge`）；`allOf` 5 → **8**（+ 3 条 charge 条件） |
| `Evidence` | `required` +`patch_pair_source`；`allOf` 2 → **3**（LOCAL_MATCH valid / LOCAL_MATCH void / 非卡类） |
| `VisualEvidenceCard` | 保持 12 字段（与唯一 dataclass 一致） |
| `AgentDecision.terminal_head` | `required` +`terminal_charge`（9 字段） |
| `EpisodeLog` | +`call_ledger`（必填）；`visual_budget` 12 → **15** 字段（+`image_cache_scope`/`image_cache_key`/`image_cache_hits`） |
| `$comment` | R-1~R-18 → **R-1~R-20**（新增 R-19 账本一致性、R-20 P1 无重试）；新增"终态决策归属"段 |

---

## 3. 十项审计结果

| # | 审计项 | 结果 |
|---|---|---|
| 1 | 纯文档/Schema/协议修订 | ✅ 未触 GPU、未改历史结果 |
| 2 | 完整 diff | ✅ 本文件 |
| 3 | 活跃文档旧定义清扫 | ✅ `q25_A≠q25_B`（活跃文档 0）、`n_image_processed=3×n_card` 恒等（0）、重复 dataclass（0） |
| 4 | Schema 解析 + 正反例 | ✅ 合法 JSON；21 defs；见 §5 |
| 5 | R-1~R-20 核对 | ✅ 逐条与四份协议一致 |
| 6 | Evidence/Card 双向关联 | ✅ 1:1 + 字段派生 + `query_id/candidate/support_ids` 一致 |
| 7 | `q25` 子集隔离 | ✅ `n_intersection == 0` 硬校验 |
| 8 | P3 三终态监督 | ✅ 每类均有正样本族（§4） |
| 9 | 成本账本与调用次数一致 | ✅ `len(per_call)==n_model_calls==len(call_ledger)`；按 `model_call_id` 聚合 |
| 10 | SHA256 与双远端同步 | ✅ 见回执 |

---

## 4. P3 三终态的监督可达性（P0-4 验证）

| 终态 | 正样本来源 | 示例 |
|---|---|---|
| `COMMIT` | R1 ∧ agent top-1 正确 | `U=+1` 优于 `FALLBACK_CV` 的 `−1` |
| `FALLBACK_CV` | R1/R2/R3 ∧ **A1 正确** | `U=+1` 优于 `COMMIT`(若 agent 错) / `ABSTAIN`(0) |
| `ABSTAIN` | **R2/R3 ∧ A1 错误** | `U=0` 优于 `FALLBACK_CV` 的 `−1` |

> 三类在数据中都存在（A1 准确率 0.7945，故"R2/R3 ∧ A1 错"必然出现），因此 **ABSTAIN 有正样本**。

---

## 5. 正反例清单（E11-0 执行）

| 类型 | 用例 | 期望 |
|---|---|---|
| POS | COMMIT / FALLBACK_CV / ABSTAIN / ACT-LOCAL / ACT-VERIFY | 通过 |
| POS | `terminal_charge="rule_only"` + `model_call_id=null` | 通过 |
| NEG | `ACT-STOP` 且 `params` 非空 | 拒绝 |
| NEG | `terminal_charge="none"` 但 `action="ACT-STOP"` | 拒绝 |
| NEG | `terminal_charge="same_call"` 但 `model_call_id=null` | 拒绝 |
| NEG | `terminal_charge="rule_only"` 但 `model_call_id` 非空 | 拒绝 |
| NEG | `terminal_charge="rule_only"` 但 `normalized_output` 非空 | 拒绝 |
| NEG | `FALLBACK_CV` 且 `decision_source="agent"` | 拒绝 |
| NEG | `should_stop=false` 但 `allowed_terminals` 非空 | 拒绝 |
| NEG | `terminal` 不在 `allowed_terminals` | 拒绝（运行时 R-12） |

---

## 5.1 v3.1.4-final 追加闭合（工程就绪复核时发现的两处实质冲突）

| # | 问题 | 处理 |
|---|---|---|
| **F-1** | `cost_accounting_protocol.md` **同时存在两张终态表**：旧的"每条规则对应唯一终态"表（R1→COMMIT / R2→FALLBACK_CV / R3→ABSTAIN）与 v3.1.4 新增的"允许集"表。实现者若读旧表，会把 R1 实现为"必 COMMIT"，与允许集规则冲突 | 删除旧表，§4.5.1 改为**指针**（"表在 §4.5.2，旧表已作废"）；§4.5.2 标注为**唯一权威表**；主规格 §6 标题同步强化。核验：两文件各 **3 行 R 表**且归一化后完全一致 |
| **F-2** | `evidence_card_generation.md` 哈希块仍用旧变量名 `query_crop_png` / `support_crop_png` / `overlay_png`，与已删除的旧 dataclass 字段同名，易被误读为字段 | 改为 `query_png_bytes` / `support_png_bytes` / `overlay_png_bytes`，并注明对应落盘文件名 |

> dataclass 复核：**恰好 12 字段**，与 Schema `VisualEvidenceCard.required` 逐项一致。

## 6. 合规声明（本轮）

- ❌ 无 GPU 调用、无 CUDA 初始化、无权重加载、无前向/延迟测量
- ❌ 无训练 / LoRA / QLoRA / 全量推理 / 阈值搜索 / Prompt 调优
- ❌ `exp_017_agent` 全程零访问 `val_agent`、`Y` 源、`test_frozen`
- ❌ 未修改冻结支持集与 `exp_011`–`exp_016`
- ❌ 未扩张六图五表、未新增研究模块
