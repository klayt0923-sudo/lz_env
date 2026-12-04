# SPEC 修订差异（v3.1.2 `00a4244` → v3.1.3）

> 依据：GPT 对 v3.1.2 的复审（CONDITIONAL HOLD，暂不 FREEZE、暂不执行 E11-0）
> 范围：**纯文档 / JSON Schema / 协议**；零 GPU、无权重加载、无前向/微基准
> 主题：**跨文件旧定义清扫 + 全文交叉核对**（不是新增研究内容）

---

## 0. 总览

| 类别 | 数量 | 状态 |
|---|---:|---|
| P0 修订 | 7 | 全部落实 |
| 文件 | 6 | 全部更新/新增 |
| 未变更 | — | 研究路线、数据协议、基线数值、六图五表、历史负结果、QLoRA 禁令 |

---

## 1. P0 级修订

| 编号 | v3.1.2 | v3.1.3 |
|---|---|---|
| **P0-1** | cost 协议 §4.3 仍写"若 `V_used(P1)>512` 则拆成多次调用"（**旧逻辑残留**，与 §4.2b 矛盾） | **删除该节并重写**为 R-P1-1~5：**P1 最多 1 次调用**；装不下 → **`C4_INVALID`**；**不得改多轮**；任何 P1 跑 ≥2 次判 `C4_INVALID`；**`v_used_total(P4) ≤ v_used_total(P1)`**；重定义对照必须**重新登记** 两个 json |
| **P0-2** | 终态成本只有 `terminal_channel`，未区分"同一次响应/额外调用"，未防重复计费 | 新增 **`terminal_charge ∈ {none, same_call, extra_call, rule_only}`** + **`model_call_id`**；**R-15**：同一 `model_call_id` 只计费一次；**R-16**：`same_call` 不加模型成本、`rule_only` 只计 `t_term`、`extra_call` 必须追加 token 与 `n_model_calls`；四表逐项对齐 |
| **P0-3** | 方案 A 已定，但**无"无有效 patch pair"的处理**；卡与证据未显式 1:1 绑定 | 新增 **§2.1 确定性降级链**（`mutual_nn` → `non_mutual_fallback` → **void**）；`Evidence` 增 `valid` / `card_id` / `patch_pair_source`（void 时 `card_id=null`、不产卡、不计 `n_card`）；`VisualEvidenceCard` 增 **`evidence_id`** 形成 1:1；**R-17/R-18**：双向互指、`primary_pair == patch_pairs[0]`、`attached_pairs == patch_pairs[1:]`、`support_ids` 由 pairs 推出 |
| **P0-4** | §5 公式用 `mean_k[(F_q[i]+F_s[j])/2]`（归一化位置含糊）；`q25` 只有 `hash` 字段 | §5 明确 **`a_k=L2norm(F_q[i_k])`、`b_k=L2norm(F_s^(m_k)[j_k])`、`pair_vec_k=(a_k+b_k)/2`**，并写明 `support_id → 冻结缓存全局行号` 的映射；`q25` 改为对**排序后的 `(query_id, margin)`** 算 SHA256 + `query_id_set_sha256` + **`n_intersection == 0` 校验**（替代 `≠` 判据） |
| **P0-5** | 六维只有"3 非终态 + 3 终态"的描述，**标签与损失未闭合**；终态 logits 角色未定义 | 明确**互斥标签 + 双 softmax**：动作头 3 类 CE（标签 = rollout 平均正确率最高者）、终态头 3 类 CE（标签 = 效用表 argmax：`U(COMMIT)=rollout正确`、`U(ABSTAIN)=0`、`U(FALLBACK_CV)=1[a1==y]`），`L = CE_a + CE_t + λL2`；**终态 logits 角色 = 在 `allowed_terminals` 内 argmax**（参与选择但受规则约束），三种用法不得混用 |
| **P0-6** | `n_image_processed = 3 × n_card` 被写成**恒等式**（若有跨步复用则不成立） | 改为 **`n_image_processed ≤ 3·n_card`**，**仅 `image_embedding_cache=false` 时取等**；新增 `image_embedding_cache` 字段与 `n_model_calls`；明确 `len(per_call_visual_tokens) = n_model_calls ≤ 7`、`events ≤ 7` 自洽；R-3/R-5/R-6 |
| **P0-7** | NON-QWEN 段把 P3 一并列为"字段全空"，与"P3 有策略头输出"矛盾 | 改为分法：**P3 保留 `normalized_output`（AgentDecision）+ `model_version='mlp_policy_head\|<sha256>'`**，仅 **Qwen 专属字段**（`raw_model_response`/`prompt_hash`/`decoding_config`）为空；P2/P5 无 `AgentDecision` 才空；**R-7/R-8 覆盖所有非空 `normalized_output`** 的事件 |

---

## 2. Schema 字段变更明细

| 定义 | 新增 / 变更 |
|---|---|
| `Evidence` | +`valid`、+`card_id`（可 null）、+`patch_pair_source`；2 条 `if-then`（void ↔ 有卡） |
| `VisualEvidenceCard` | +`evidence_id`（1:1） |
| `AgentDecision.terminal_head` | +`allowed_terminals`、+`priority_rule`；`allowed_terminals` 与 `should_stop` 联动 |
| `ActionEvent` | +`model_call_id`、+`terminal_charge`（不计入 21 必填，属可选成本归属字段） |
| `EpisodeLog.visual_budget` | 12 字段：+`n_local_match_valid`、+`n_image_unique`、+`image_embedding_cache`、+`n_model_calls` |
| `$comment` | 运行时断言扩至 **R-1~R-18**；NON-QWEN 段按 P0/P2/P3/P4/P5 分列 |

---

## 3. 本轮自查结果（详见回执）

| 检查 | 结果 |
|---|---|
| 旧规则全文检索（"拆成多次"`V_used(P1)`/`3 × n_card` 恒等/`q25_A != q25_B`/P3 字段全空） | 全部清除 |
| 主 SPEC / 四协议 / Schema 逐字段交叉核对 | 一致（版本标识全为 v3.1.3） |
| Schema 语法 + 正反例 | 合法 JSON；10 条 `AgentDecision` 规则 + 5 条 `ActionEvent` 绑定 + 2 条 `Evidence` 规则 |
| R-1~R-18 与文件表述一致性 | 一致 |
| Evidence ↔ Card 一对一映射 | 双向互指 + 字段派生关系已写死 |
| `q25_A`/`q25_B` `query_id` 隔离检查 | 已改为 `n_intersection == 0` 硬校验 |

---

## 4. 未变更

- 研究路线、`CC_core` 协议、基线数值、H1a/H1b 子集定义
- 六图五表（F4 名称、Table 5 消融）
- 历史 `exp_011`–`exp_016`
- **QLoRA 全程不授权**

---

## 5. 合规声明（本轮）

- ❌ 无 GPU 调用、无 CUDA 初始化、无权重加载、无前向/延迟测量
- ❌ 无训练 / LoRA / QLoRA / 全量推理 / 阈值搜索 / Prompt 调优
- ❌ `exp_017_agent` 全程零访问 `val_agent`、`Y` 源、`test_frozen`
- ❌ 未修改冻结支持集与 `exp_011`–`exp_016`
- ❌ 未扩张六图五表、未新增研究模块
