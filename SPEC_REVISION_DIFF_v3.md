# SPEC 修订差异（v2 `EXP017_AGENT_FINAL_SPEC.md` → v3 `EXP017_AGENT_FINAL_SPEC_v3.md`）

> 依据：Gemini `TASK: Produce EXP017_AGENT_FINAL_SPEC_v3`（P0-1 … P0-11 + P1）
> 范围：**纯文档/协议修订**；本轮零 GPU、零权重加载、零训练/推理
> 状态：v3 待复审；v2 被取代但保留（审计留痕）

---

## 0. 为什么要有 v3

v2 已完成 GPT 的 7 项 P0 修订，但复审暴露出**更深一层的可执行性缺口**：

| 缺口 | 后果 |
|---|---|
| P3/P4 未定义共享视觉接口 | "同信息策略基线"无法操作化 → E11-3 的 C2 检验不可信 |
| 证据卡生成未冻结 | 卡片不可逐像素复现 → F4 与哈希重放失效 |
| 成本只有单一标量 | 无法区分基线固有开销与 Agent 增量 → Table 4 无法对账 |
| `ActionEvent` 字段不足 | 无法确定性重放 |
| 内层只"确定阈值" | 未规定**重训**全部可学习组件 → 仍有泄漏路径 |
| QLoRA 条件自相矛盾 | 与"本轮不授权"冲突 |

---

## 1. P0 级修订（11 项）

| 编号 | v2 | v3 | 文件 |
|---|---|---|---|
| **P0-1** | 仅说"P3 与 P4 同信息"，未定义接口 | 新增 §3.2：**共享冻结 Qwen Vision Encoder 视觉 token 池 + 固定无参数池化**；"同信息"四条可审计判据；§3.3 内层训练隔离规则（P3 头仅内层 train 拟合、视觉池化禁训练、Prompt/模板同版本、禁共享外层拟合参数） | v3 §3.2–3.3 |
| **P0-2** | P1 未定义单次调用与 token 预算 | §4.1 定义 **`V_max = 1536` visual tokens/次**，P1/P4 共享；§4.2 定义 P1 单次调用与截断规则；**Text-only vs Visual-Cards 正式列入 Table 5**（§9） | v3 §4、§9 |
| **P0-3** | 只说"图像进视觉通路" | 新增独立协议 `evidence_card_generation.md`：冻结 DINOv2、双向互近邻+**最小索引并列规则**、固定排序 `(-score,i,j)`、固定 Top-5、裁剪 2×2 patch/28 px/**越界向图内平移**、bicubic 3×→84 px、Overlay 1 px 红线+5 px 十字+**无文字**、参数快照入哈希；**拆分为 Candidate Permutation Equivariance（≥0.99）与 Query/Support Swap Consistency（`r_free` 差 ≤1e-6）** | `spec/evidence_card_generation.md` |
| **P0-4** | 未规定 EXPAND 策略 | §7.2：**默认关闭**；若保留必须 (a) 8 候选 A1 评分完整 (b) **静态 Top-8 对照** (c) 报告 Recall/Oracle (d) 证明非范围扩大 | v3 §7.2 |
| **P0-5** | 成本单一标量 | 新增 `cost_accounting_protocol.md`：**`C_base` / `C_agent` / `C_total` 三账**，`B={1,2,4,6,8}` 为**增量**预算，`C_offline` 单列；Table 4 补 Base/Incremental/Total/动作数/P50/P95/显存/FLOPs | `spec/cost_accounting_protocol.md` |
| **P0-6** | 动作名 `A1`–`A5`；ID 用 sha1[:8] | 统一 **`ACT-EXPAND / ACT-RETRIEVE / ACT-LOCAL / ACT-VERIFY / ACT-STOP`**；`evidence_id = "E" + sha256(...)[:32]`（**128 bit 下限**）；`dedup_key = (action, candidate, canonical_input_evidence_ids, canonical_action_params)`；payload **递归不可变**（frozen + MappingProxyType + tuple） | v3 §5.1–5.2；`Agent_Action_Schema.json` §3–§4 |
| **P0-7** | `ActionEvent` 缺重放字段 | 补齐 **`input_state_hash`、`output_state_hash`、`visual_card_hashes`、`tool_result_hashes`、`feature_version`、`tool_version`、`model_version`、`prompt_hash`、`decoding_config`、`raw_model_response`、`normalized_output`**；新增状态链连续性断言 | `Agent_Action_Schema.json`；v3 §5.4 |
| **P0-8** | 只说"内层定阈值" | 新增 `nested_validation_protocol.md` §2：**每轮重训全部可学习组件**（标准化、3×3 增强器、8 维 MLP、评分/校准）；§3 `δ`/`τ_c` 用**内层经验分位数**冻结；§6 ABSTAIN/FALLBACK 精确定义；§4 **≥2,000 独立 `query_id`** + 去重规则 | `spec/nested_validation_protocol.md` |
| **P0-9** | A4 冲突算法泛化 | 首版 **仅接受同候选的两条 `LOCAL_MATCH`**；三路 `d_ch/d_rk/d_sc` + 内层 L2 正则线性权重 + `τ_c`；**禁止**跨候选与 `PROTOTYPE` 参与 | v3 §5.3；nested §5 |
| **P0-10** | 各指标分散 | §8.1 统一定义 `Coverage=(COMMIT+FALLBACK_CV)/N`、`Selective Accuracy/Risk`、ABSTAIN 不输出且计错；§8.4 内层校准 90% coverage + 配对 group-cluster bootstrap（**8,637 簇**）+ **Holm–Bonferroni** | v3 §8.1、§8.4 |
| **P0-11** | QLoRA 三条触发条件（与"本轮不授权"冲突） | **整节删除**，明确 `exp_017_agent` 全程不做任何 L3 微调（含 LoRA/QLoRA/adapter），未来需单独开轮次 | v3 §12.4 |

---

## 2. P1 级修订（6 项）

| 项 | v2 | v3 |
|---|---|---|
| **diff 文件** | `SPEC_REVISION_DIFF.md` 用 "B0–B6" | 改为 **P0–P5 六方法 + P6 Oracle 上界**（与本文件一致） |
| **inventory §1.1 标题** | "按来源首字母（**官方定义**…）" 但数字含第三方子集 | 改为"**本地副本**按来源首字母（含第三方子集）"，并在 §1.2 单列**官方口径** |
| **inventory §1.2** | 无 | 新增官方表：**G = 16,259**、总计 140,053、第三方 5,019 不参与实验 |
| **Table 1 口径** | R-D-Net 未定义对照对象 | 明确 **R/D 均相对 CV-A1**（非 C3），并注明与 exp_010a/014 的"C3 口径"不可混引 |
| **E11-0 表述** | "五工具实测" | 改为 **"四类证据动作 + Qwen 推理 + 终态执行开销"**（避免漏测模型与终态） |
| **E11-1 / E11-3** | 散落于文字 | 改为**预登记比较表**（C1–C8），含阈值、校正方法、预算对齐 |

---

## 3. 新增文件（4 个规范附录）

| 文件 | 内容 | 体量 |
|---|---|---|
| `experiments/exp_017_agent/spec/Agent_Action_Schema.json` | Action/Evidence/ActionEvent/EpisodeLog JSON Schema + 规范化序列化、去重键、ID 生成规范 | 结构完整，含 `$comment` 规范段 |
| `experiments/exp_017_agent/spec/evidence_card_generation.md` | 冻结确定性卡片生成：上游版本锁、互近邻算法、裁剪/上采样/边界、Overlay、哈希、**两类等变性测试** | 8 节 |
| `experiments/exp_017_agent/spec/nested_validation_protocol.md` | 三层嵌套结构、12 轮内层训练、可学习组件重训、分位数阈值、Pilot≥2000 去重、冲突模型、终态口径、产物与审计钩子 | 8 节 |
| `experiments/exp_017_agent/spec/cost_accounting_protocol.md` | 三账定义、动作成本分量、`T_A1` 测量规范、Table 4 结构、离线成本、FLOPs 估算、`V_max`、预算溢出处理 | 8 节 |

---

## 4. 未变更（明确保留）

| 项 | 原因 |
|---|---|
| 研究路线（DINO 证据 → MLLM 判断 → Agent 取证 → COMMIT/ABSTAIN） | 已认可 |
| `CC_core` 118 类 / 9,331 / 4 折 / 冻结支持集 | 已核实 |
| 基线数值与来源（0.7945 / 0.7161 / 0.7678 / Oracle 0.8909） | 已核实 |
| H1a/H1b 拆分子集（v2 已修） | 保持 |
| 六图五表结构（不扩张） | 明确要求 |
| 历史负结果（009b/009c/010b/011–016） | 必须保留 |
| 编号 `exp_017_agent` | v2 已改，v3 沿用 |

---

## 5. 与历史实验的编号边界

| 编号 | 内容 | 状态 |
|---|---|---|
| `exp_011` | DEGConv 方向边缘 | **已完成，未改动** |
| `exp_012` | 多尺度结构增强 | 已完成，未改动 |
| `exp_013` | 频域/空间机制 | 已完成，未改动 |
| `exp_014` | 证据聚合归因 | 已完成，未改动 |
| `exp_015` | 候选关系 SFD | 已完成，未改动 |
| `exp_016` | 2026 模块筛选 | 已完成，未改动 |
| **`exp_017_agent`** | **本规格** | **未运行（仅规格）** |

---

## 6. 复审检查点（供 GPT 快速验收）

1. **P0-1 可操作性**：§3.2 的四条"同信息"判据是否足以让人复现 P3/P4 的等价输入？
2. **P0-3 可复现性**：`evidence_card_generation.md` §2–§4 是否足以让人**从冻结缓存逐像素复现**卡片？
3. **P0-5 可对账**：`C_total = C_base + C_agent` 是否在 `cost_accounting_protocol.md` 中无歧义？
4. **P0-8 抗泄漏**：`nested_validation_protocol.md` §2 的"每轮重训"清单是否覆盖所有可学习量？
5. **P0-10 口径**：`Coverage` 是否把 `FALLBACK_CV` 计入而 `ABSTAIN` 排除？
6. **P1 一致性**：本文与 `SPEC_REVISION_DIFF.md`（v1→v2）是否都使用 **P0–P5 + P6 Oracle**？

---

## 7. 本轮未做的事（合规声明）

- ❌ 无 GPU 调用、无 CUDA 初始化、无权重加载
- ❌ 无训练 / QLoRA / 全量推理 / 阈值搜索 / Prompt 优化
- ❌ 未访问 `Y` / `val_agent` / `test_frozen`
- ❌ 未修改冻结支持集与 `exp_011`–`exp_016` 历史结果
- ❌ 未扩张六图五表、未新增研究模块
