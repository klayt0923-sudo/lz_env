# SPEC 修订差异（v3.1.1 `fd79792` → v3.1.2）

> 依据：GPT 对 v3.1.1 的复审（CONDITIONAL HOLD，暂不 FREEZE、暂不执行 E11-0）
> 范围：**纯文档 / JSON Schema / 协议**；零 GPU、无权重加载、无前向/微基准
> 状态：v3.1.2 待复审；v3.1.1 被取代（保留留痕）

---

## 0. 总览

| 类别 | 数量 | 状态 |
|---|---:|---|
| P0 修订 | 4 | 全部落实 |
| P1 修订 | 2 | 全部落实 |
| 文件 | 6 | 全部更新/新增 |
| 未变更 | — | 研究路线、数据协议、基线数值、六图五表、历史负结果、QLoRA 禁令 |

---

## 1. P0 级修订

| 编号 | v3.1.1 | v3.1.2 |
|---|---|---|
| **P0-1**（P1 单次定位与 Token 统计） | P1 单次定位已写，但未规定"装不下怎么办"；`C4` 的"同停止规则"表述笼统；token 统计只有 3 个字段 | ①**明确处置**：预登记集 >512 token → 标 **`C4_INVALID`** + 重定义对照，**禁止隐式改多轮**，禁止 P1 跑 ≥2 次；②**"同停止规则"= 同终态阈值 + 同预算拒绝规则 + 同终态决策政策（R1>R2>R3）**；③新增 **`n_image_unique` / `n_image_processed` / `v_used_total` / `per_call_visual_tokens`**（单次 ≤512、累计 ≤1536）；④**硬约束 `v_used_total(P4) ≤ v_used_total(P1)`** |
| **P0-2**（卡与 Patch Pair 唯一化） | 卡含 `patch_pairs` 列表，但**未规定哪条 patch 对决定三张图** → 图像来源不唯一 | **选定方案 A**：1 条 `LOCAL_MATCH` = 1 卡 = 3 图；**`primary_pair`（冻结排序第 1 条）唯一决定** `query_crop` / `support_crop` / `overlay`；其余为 `attached_pairs`，**仅元数据不产图**；Schema 增 `primary_pair` + `attached_pairs` + `image_sources`（const 三键）；dataclass 字段与之逐一对齐 |
| **P0-3**（ActionEvent 绑定与断言） | `ActionEvent` 只有 21 必填，**未绑定 `action`↔`action_params`**；未要求与 `normalized_output` 一致；`visual_budget` 无上限断言；Schema 与运行时未区分 | ①`ActionEvent` 增 **5 条 `if-then`** 绑定动作与参数形状；②运行时 **R-7/R-8**：`action == normalized_output.action_head.action`、参数深度相等；③`visual_budget` 9 字段 + **R-1~R-6**（`n_card=n_local_match`、`n_image_processed=3·n_card`、`v_used_total=Σper_call`、逐项 ≤512、累计 ≤1536）；④**R-9~R-14**（终态/通道/状态链/卡片哈希子集）；⑤E11-0 明确 **`schema_check.json` 分两张表**：Schema 校验 vs 运行时验证器 |
| **P0-4**（P3 六维与终态优先级） | 只说 3 非终态 + 3 终态，**未给监督标签/损失**；终态来源与成本路径未定义；无优先级规则 | ①**六维逐维给监督标签**（动作维用 rollout 差值标签、终态维用正确性/应弃权标签），**损失 = 动作 CE + 终态 CE + λL2**，**仅内层 train**；②`should_stop` **由 L4 冻结规则决定**（不由 6 维 argmax）；③**R1>R2>R3 全序优先级** + `priority_rule` 落盘；④**终态来源与成本路径**：`terminal_channel ∈ {model, rule_override}`，R2 由 L4 构造时**不计模型成本**，模型违反优先级时 L4 覆盖并记 `INVALID_MODEL_OUTPUT` |

---

## 2. P1 级修订

| 编号 | 内容 |
|---|---|
| **P1-1** | **删除 `q25_A ≠ q25_B` 的硬性失败判定**（两子集 margin 分布可天然接近）；改为**各自独立计算**、分别记录 `value / n_samples / source / rounds / predictor / hash / computed_at`，并**禁止共享**同一次计算；若两者 `hash` 相同 → 判算子混淆（真失败） |
| **P1-2** | **统一 `mean_patch_vec`**：`a_k = F_q[i_k]/‖·‖₂`、`b_k = F_s^{(m_k)}[j_k]/‖·‖₂`、`pair_vec_k = (a_k+b_k)/2`、再取平均；`F` 一律**从冻结缓存索引**；全部文件版本标识统一为 **v3.1.2** |

---

## 3. 文件变更

| 文件 | 变更 |
|---|---|
| `EXP017_AGENT_FINAL_SPEC_v3.1.2.md` | **新增** |
| `SPEC_REVISION_DIFF_v3.1.2.md` | **新增**（本文件） |
| `spec/Agent_Action_Schema.json` | **重写**：`VisualEvidenceCard` 加 `primary_pair/attached_pairs/image_sources`；`ActionEvent` 加 5 条绑定；`visual_budget` 9 字段；`terminal` 加 `terminal_channel/priority_rule`；`$comment` 列 **R-1~R-14** |
| `spec/evidence_card_generation.md` | 新增 **§5.2b 唯一绑定**（方案 A）；哈希含 `primary_pair`/`attached_pairs`；版本 → v3.1.2 |
| `spec/nested_validation_protocol.md` | §3.3 删除 `≠` 硬判据，改为独立计算 + `hash` 审计；版本 → v3.1.2 |
| `spec/cost_accounting_protocol.md` | §4.2 细化四项；新增 **§4.2b P1 单次定位**、**§4.2c 四项统计**、**§4.5 终态优先级与成本路径**；版本 → v3.1.2 |

---

## 4. 未变更

- 研究路线、`CC_core` 协议（118 类 / 9,331 / 4 折 / 冻结支持集 / 443 / 8,949 与 8,637 分离）
- 基线数值（0.7945 / 0.7161 / 0.7678 / Oracle 0.8909）
- H1a/H1b 子集定义（仅调整 `q25` 的判定方式）
- 六图五表（F4 名称、Table 5 的 Text-only vs Cards）
- 历史 `exp_011`–`exp_016` 未改动
- **QLoRA 全程不授权**

---

## 5. 复审检查点

1. **P0-1**：`C4_INVALID` 的两种触发（P1 装不下 / P1 跑多次）是否清晰？`v_used_total(P4) ≤ v_used_total(P1)` 是否可自动校验？
2. **P0-2**：仅凭 `primary_pair` + 冻结缓存，能否**唯一**生成三张图？`attached_pairs` 不产图是否在 Schema 中体现？
3. **P0-3**：`ActionEvent` 的 5 条绑定 + R-7/R-8 是否覆盖"模型输出与事件不一致"的漏洞？`schema_check.json` 是否分两表？
4. **P0-4**：六维监督标签的定义（rollout 差值 / 正确性）是否可执行？R1>R2>R3 在"高置信 + 预算耗尽"时是否唯一确定？
5. **P1-1**：`hash` 相同即判失败，是否足以替代 `≠` 判据？
6. **P1-2**：`mean_patch_vec` 的归一化顺序是否与 `d_ch` 实现一致？版本标识是否全套统一？

---

## 6. 合规声明（本轮）

- ❌ 无 GPU 调用、无 CUDA 初始化、无权重加载、无前向/延迟测量
- ❌ 无训练 / LoRA / QLoRA / 全量推理 / 阈值搜索 / Prompt 调优
- ❌ `exp_017_agent` 全程零访问 `val_agent`、`Y` 源、`test_frozen`
- ❌ 未修改冻结支持集与 `exp_011`–`exp_016`
- ❌ 未扩张六图五表、未新增研究模块
