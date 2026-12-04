# SPEC 修订差异（v3 `d0d8cd9` → v3.1）

> 依据：GPT 对 v3 的复审（CONDITIONAL HOLD）与 Gemini `V3_1_SPEC_ONLY_NO_GPU` 任务书
> 范围：**纯文档 / JSON Schema / 协议**修订；零 GPU、无权重加载、无前向/微基准
> 状态：v3.1 待复审；v3 被取代（保留留痕）

---

## 0. 总览

| 类别 | 数量 | 处理 |
|---|---:|---|
| P0 修订 | 7 | 全部落实（§1） |
| 统计/合规微调 | 4 | 全部落实（§2） |
| 文档重写 | 4 份规范附录 | 全部重写为 v3.1 |
| 未变更 | — | 研究路线、CC_core 协议、基线数值、六图五表、历史负结果 |

---

## 1. P0 级修订

| 编号 | v3 | v3.1 | 文件 |
|---|---|---|---|
| **P0-1** | P3 名 "MLP-based Agent"，成本未计 Vision Encoder | **更名 `Pooled-Visual Policy Baseline`**；明确共享冻结 Qwen 视觉表示 + 固定 `mean⊕max` 池化；**Vision Encoder 开销必须计入成本**；**C2 = "完整视觉 token 序列 + LM" vs "同一视觉表示池化 + MLP"** 的差异 | SPEC §3.2、§8.3、§11.1；`cost_accounting_protocol.md` §2.1 |
| **P0-2** | `V_max=1536` 为**单次**上限；未区分 Card/图像/token | **Episode 级**上限：Card ≤6、图像 ≤18（单次 ≤3）、**token ≤1536/episode**（单次 ≤512）；P1/P4 **初始候选完全一致**（同截断规则、记 `truncated`）；**主静态对照取 `B*`（与 P1 实际单次成本匹配）**，其余 `B` 点仅作曲线 | SPEC §4；`evidence_card_generation.md` §5.2；`cost_accounting_protocol.md` §4 |
| **P0-3** | Patch 对为 `(i,j)` 二元组；排序键未冻结 | 改为**三元组 `(support_id, q_idx, s_idx)`**；排序键冻结 **`(-similarity, support_id, q_idx, s_idx)`**；明确卡片图像数=3/卡 与 token 计法；**120 排列等变（≥0.99）+ Q/S 互换（`r_free` ≤1e-6）两项独立检验** | `evidence_card_generation.md` §2、§5、§6；`Agent_Action_Schema.json` `PatchPair` |
| **P0-4** | ACT-VERIFY 算法笼统 | 明确 `mean_patch_vec` 从**冻结 patch 缓存**提取并逐 patch 归一化后平均；`d_sc` 的 z 统计量**只来自内层 train**；`w` 由**内层 train 的 L2 逻辑回归**拟合（监督目标 = 候选是否错误，λ 由 val 选）；`τ_c` **纳入内层联合选择**，不稳则固定 `q70` | SPEC §5.3；`nested_validation_protocol.md` §5 |
| **P0-5** | 外层直接用内层某轮模型 | **方案 B**：配置冻结后，在**全部 3 个内层来源**上**重拟合**最终模型/策略头再评外层；每折**独立维护** inner OOF（禁跨折取首次预测）；Pilot ≥2,000 去重；**`q25_A` 与 `q25_B` 分别冻结** | `nested_validation_protocol.md` §1、§2、§3.3 |
| **P0-6** | 无 `AgentDecision` 根对象；参数无 `oneOf/if-then` | 新增 **`AgentDecision`**（`action_head` + `terminal_head` + `truncated`），4 条 `if-then`（stop↔ACT-STOP、非 stop↔terminal=null、COMMIT 必带 decision、ABSTAIN 必 null）；`ActionEvent` 必填 **21 项**（含 `tool_result_hashes`/`raw_model_response`/`normalized_output`）；非 Qwen 基线 `N/A`/`null` 规则 | `Agent_Action_Schema.json`；SPEC §5.5 |
| **P0-7** | 未计 ACT-STOP 的 Qwen 成本；预算不足仍执行 | **`ACT-STOP` 计入该步 Qwen 推理成本**；**P3 计入 Vision Encoder 成本**；**超预算动作直接拒绝（`REJECTED_BUDGET`）并进入合法终态，超预算执行 = 0**；GPU 恢复后 E11-0 **优先实测 `Qwen/CV-A1` 成本比**并与 `B` 可行域对齐 | SPEC §6、§10；`cost_accounting_protocol.md` §5、§9 |

---

## 2. 统计与合规微调

| 项 | v3 | v3.1 |
|---|---|---|
| `SelectiveAccuracy(90% coverage)` | 未定义计算规则 | 明确：按 `p_cal` 降序取前 `⌈0.9N⌉` 个**非弃权**样本；不足则 `undefined` 并报实际覆盖率 |
| `q25` | 未区分 | **`q25_A` / `q25_B` 分别按内层经验分位数冻结**；样本 <100 记 `INSUFFICIENT` |
| 多重比较 | C1–C5 未统一 | **C1–C5 全部纳入 Holm–Bonferroni**；探索性比较须显式标 `EXPLORATORY` 且不入主结论 |
| 90% Coverage 风险比较 | 仅点估计 | **必须给配对 Group-Cluster Bootstrap 的 95% CI** |
| `test_frozen` | 已写零访问 | 合规声明中**再次明确** `exp_017_agent` 全程零访问 `test_frozen` |
| E11-0 | 单段描述 | **四阶段 S1–S4** + `preflight/` **8 份审计文件**清单（env / model_load / vision_path / schema_check / equivariance / replay / cost_baseline / compliance，外加 sha256_manifest） |

---

## 3. 文件变更清单

| 文件 | 变更 |
|---|---|
| `EXP017_AGENT_FINAL_SPEC_v3.1.md` | **新增**（412 → 本版 ~430 行） |
| `SPEC_REVISION_DIFF_v3.1.md` | **新增**（本文件） |
| `experiments/exp_017_agent/spec/Agent_Action_Schema.json` | **重写**：+`AgentDecision`、+`PatchPair`、+`CardId`、21 项必填、`oneOf`/`if-then`、`visual_budget` |
| `experiments/exp_017_agent/spec/evidence_card_generation.md` | **重写**：三元组 patch 对、冻结排序键、图像/token 计法、双等变检验 |
| `experiments/exp_017_agent/spec/nested_validation_protocol.md` | **重写**：方案 B、每折独立 inner OOF、`q25_A/B`、冲突模型细化 |
| `experiments/exp_017_agent/spec/cost_accounting_protocol.md` | **重写**：ACT-STOP Qwen 成本、P3 Vision Encoder 成本、预算拒绝、`B*`、四阶段 |

---

## 4. 未变更（明确保留）

- 研究路线（DINO 证据 → MLLM 判断 → Agent 取证 → COMMIT/ABSTAIN）
- `CC_core` 118 类 / 9,331 / 4 折 / 冻结支持集 / 443 去重 / 8,949 与 8,637 口径分离
- 基线数值（0.7945 / 0.7161 / 0.7678 / Oracle 0.8909）
- H1a/H1b 拆分子集（v2 已修，v3.1 仅细化 `q25`）
- 六图五表（F4 仍为 DINO-grounded Patch Evidence Map；Table 5 保留 Text-only vs Cards）
- 历史负结果 `exp_011`–`exp_016` 未改动
- QLoRA 全程不授权

---

## 5. 复审检查点（供 GPT 快速验收 v3.1）

1. **P0-1**：`Pooled-Visual Policy Baseline` 的成本是否真的含 Vision Encoder？C2 的表述是否与"完整视觉 token vs 池化"一致？
2. **P0-2**：`V_max_episode=1536` 与"单次 ≤512"是否自洽？`B*` 的定义是否唯一？
3. **P0-3**：`PatchPair` 三元组 + 排序键是否足以逐字节复现卡片？
4. **P0-4**：`w` 的监督目标（候选是否错误）与 `τ_c` 的选择路径是否闭环？
5. **P0-5**：方案 B 的"重拟合"是否与"外层只用一次"兼容？每折 inner OOF 是否真的独立？
6. **P0-6**：`AgentDecision` 的 4 条 `if-then` 是否穷尽（stop/非 stop/COMMIT/ABSTAIN）？
7. **P0-7**：超预算是否"拒绝而非执行"？`ACT-STOP` 的 Qwen 成本是否被计入？
8. **统计**：C1–C5 是否全部 Holm？90% coverage 是否有 CI？

---

## 6. 合规声明（本轮）

- ❌ 无 GPU 调用、无 CUDA 初始化、无权重加载、无前向/延迟测量
- ❌ 无训练 / LoRA / QLoRA / 全量推理 / 阈值搜索 / Prompt 调优
- ❌ `exp_017_agent` 全程零访问 `val_agent`、HUST-OBC `Y` 源、**`test_frozen`**
- ❌ 未修改冻结支持集与 `exp_011`–`exp_016`
- ❌ 未扩张六图五表、未新增研究模块
