# SPEC 修订差异对照（v1 `EXP011_FINAL_SPEC.md` → v2 `EXP017_AGENT_FINAL_SPEC.md`）

> 依据：GPT `ROUND: EXP011_SPEC_FINAL_REVIEW`（7 项 P0 + 5 项工程/指标 + 门控修改意见）
> 原则：**只改必要内容**，保留已核实正确的部分（研究路线、数据协议、基线数值、六图五表）
> 状态：v1 降级为历史草稿；v2 待复审，**尚未冻结**

---

## 0. 总览

| 类别 | 数量 | 处理 |
|---|---:|---|
| P0 级问题 | 7 | 全部修订（见 §1） |
| 工程/指标问题 | 5 | 全部修订（见 §2） |
| 门控修订 | 4 | 全部修订（见 §3） |
| 保持不变 | — | 研究路线、CC_core 协议、基线数值、六图五表、历史负结果 |

**保留未动的正确内容（GPT 已核实）**
- A1 基线选择（0.7945 / 0.7994；三种子 0.7948 ± 0.0004）
- CC_core 118 类 / 9,331 OOF / 4 折 LOSO / 冻结 5-shot
- L 源 888 查询单列低功效规则
- exp_009b / 009c / 010b / 011–016 的历史负结果

---

## 1. P0 级修订（7 项）

| 编号 | v1 原文 | v2 修订 | 影响面 |
|---|---|---|---|
| **P0-1** | §2.3「输入 8 维证据文本化表示 + Evidence ID + 指令；**不输入原始图像**」 | 引入 **Visual Evidence Cards**：`query_crop` / `support_crop` / `matched_region_overlay` / `patch_pairs` / `scores` / `structured_text`，**真实图像进入 Qwen 视觉编码器**；强制 **Text-only vs Visual-Cards** 对照 + Query/Support 换序 + 候选 5 排列（等变率 ≥ 0.99） | §2.3、§7、§9、E11-0 |
| **P0-2** | H1 定义在「A1 Top-1 正确但 margin 最低 20% 子集」上要求条件准确率提高（该子集准确率按定义为 100%，不可检验） | 拆为 **H1a 子集 A**（A1 错、真类在 Top-5、margin 最低 25%）→ Rescue Rate / Conditional Accuracy；**H1b 子集 B**（A1 对、margin 最低 25%）→ Preservation Rate / **Damage Rate ≤ 5%** | §1.2、E11-1 |
| **P0-3** | 「ABSTAIN 时输出 C3 原始 Top-1」（实为回退）；称"学习式弃权" | 三终态 **COMMIT / ABSTAIN / FALLBACK_CV**；**ABSTAIN 不输出类别**、转人工，全量指标**计错**；改名 **Evidence-conditioned Abstention**；必报 Coverage / Selective Accuracy / Selective Risk / Abstention Rate / Fallback Rate；90% coverage 下与**校准 A1 阈值**比较 | §5.2、§6、§8、E11-2 |
| **P0-4** | B0–B6 未定义 MLP-based Agent，但 E11-3 要求"参数匹配对照" | 改为 **P0–P5 六方法 + P6 Oracle 上界**：P0 CV-A1 / P1 Static-Evidence MLLM / P2 Rule-based / **P3 MLP-based Agent** / P4 Proposed / P5 Random / **P6 Oracle（上界，非方法）**；P3 命名 **Same-information Policy Baseline**（不称参数量匹配） | §7、E11-1、E11-3 |
| **P0-5** | 初始状态 `c3_top5 / c3_probs`（从较弱的 C3 起步） | 初始状态改为 **`a1_top5 / a1_scores / a1_margin / a1_pred`** + C3 辅助 + **`rank_disagreement`**；若用 `EXPAND_TOPK(c3_top8)` **强制**并列 **Static Top-8** 对照 + Recall/Oracle 上界 | §4.1、§7 |
| **P0-6** | 「在每个外层折的三个内层来源确定阈值」 | 写死**嵌套协议**：外层 4 折 → 内层 **3 轮 Source-LOSO** → 内层 OOF 定 Prompt/阈值/预算/停止/权重/校准；**禁止复用外层 A1 OOF 调参**，须重生成合法内层 A1 OOF；Pilot **≥2,000 独立查询**；query_id 不重复计数；外层只评一次 | §6.4、E11-1 |
| **P0-7** | 新研究占用 `exp_011` 编号（与历史 DEGConv 实验冲突） | 全部改为 **`exp_017_agent`** / `EXP017_AGENT_FINAL_SPEC.md`；历史 `exp_011`–`016` 不动 | 全文 |

---

## 2. 工程/指标修订（5 项）

| 编号 | v1 | v2 |
|---|---|---|
| **E-1** | HUST-OBC `G = 21,278`（把第三方 `GuoXueDaShi_1390` 的 5,019 并入） | **官方 G = 16,259**；第三方 **5,019 单列，不参与正式实验**；官方合计仍 **140,053** |
| **E-2** | `@dataclass(frozen=True)` 的 `Evidence` 却修改 `used_count`；§2.2 与 §4.2 去重键不一致；`history` 只记三元组 | `Evidence` **真不可变**（`payload` 用 `MappingProxyType`）；新增 **`EvidenceAccessLog`** 记录读取；统一去重键 `(action, candidate, sorted(input_evidence_ids))`；新增 **`ActionEvent`**（含 `input/output_evidence_ids`、`action_params`、`cost`、`latency_ms`、`status`、`model_version`、`prompt_version`、`card_ids`）保证 100% 可重放；ID 用**组合哈希** |
| **E-3** | 成本 A1=1.0 / A2=0.5 / A3=1.5 / A4=2.0 无实测依据；预算"平均调用次数" | 以 **CV-A1 在线推理 = 1.0 参考单位**；E11-0 **实测** latency/FLOPs/VRAM/缓存；预算集 **`B={1,2,4,6,8}`**；Table 4 同时报真实成本、动作数、P50/P95；**`A4` 给出可实现算法**（通道级/排名级/分数级三路冲突 + 内层线性权重） |
| **E-4** | `I[inv-valid]` 符号歧义；`confidence` 直接当概率 | 改 **`I[invalid_call]`**；明确奖励为**离线效用评价**（不产生梯度）；`confidence` 必须经**内层 OOF 校准**（5 参数线性 `p_cal`），ECE 才可解释 |
| **E-5** | `test_frozen` 允许使用（标记 `EXPOSED_BENCHMARK_SPLIT`）；8,949 与 8,637 混用 | **`test_frozen` 本轮零访问**（与 Y、val_agent 同等）；明确 **8,949 = 全量开发池组件数**、**8,637 = 9,331 OOF 查询的有效簇**，bootstrap 一律用 **8,637** |

---

## 3. 门控修订（4 道）

| 门 | v1 | v2 |
|---|---|---|
| **E11-0** | 动作接口 / JSON / 预算 / 显存 | 增加 **视觉通路真实前向**、**Text vs Cards 双路**、**换序等变 ≥0.99**、**ActionEvent 重放 100%**、**A1 初始状态逐条一致（9,331）**、**五工具实测成本**、封存计数为 0；并明确 **COMMIT/ABSTAIN 不产生新证据**，不得要求所有动作返回 Evidence |
| **E11-1** | vs A1 ≥ +1.0 pp | 增加 **vs P3（MLP Agent）≥ +0.5 pp**、vs P1（Static MLLM）≥ +0.5 pp、vs P2（Rule）≥ +0.5 pp；预算对齐 ≤10%；**H1b Damage Rate ≤ 5%**；Pilot **≥2,000** 查询 |
| **E11-2** | Macro-F1 / Top-1 / Tail / 源 / 弃权 ≤30% | 增加 **Coverage / Selective Risk**、**Fallback Rate**、ABSTAIN 计错口径、90% coverage 与校准 A1 阈值比较、延迟与计算成本 |
| **E11-3** | 「B3 超过参数匹配对照」；F4「遮挡下降 ≥30%」 | 明确 **P4 vs P3 Δ ≥ +0.5 pp 且 CI>0**；F4 改为 **关键遮挡 vs 同面积随机遮挡的配对比较**（`Δ_key − Δ_rand` CI 下界 > 0）；图名统一 **DINO-grounded Patch Evidence Map**（禁止称 Qwen Attention） |

---

## 4. 论文图表

**不变**：F1–F6、Table 1–5 数量与分工不变。

| 项 | 修订 |
|---|---|
| F1 | 补画 Visual Evidence Cards 进入 Qwen 视觉通路的箭线 |
| F2 | G 改 16,259；第三方 5,019 单列标注"不参与实验" |
| F3 | 阶梯改为 P0–P5 + P6 上界（含 CI） |
| **F4** | 改名 **DINO-grounded Patch Evidence Map**；遮挡验证改为随机对照 |
| F5 | 轨迹必须由 `ActionEvent` 重放生成 |
| F6 | 预算轴改为 `{1,2,4,6,8}` 参考单位 |

---

## 5. 编号与路径变更

| v1 | v2 |
|---|---|
| `EXP011_FINAL_SPEC.md` | **`EXP017_AGENT_FINAL_SPEC.md`** |
| `experiments/exp_011_agent/`（计划） | **`experiments/exp_017_agent/`** |
| 门控名 `E11-0…E11-3` | **保留**（E11 = Evidence-conditioned 第 11 号门，非实验编号） |

> 历史目录 `experiments/exp_011/`（DEGConv）**未改动**。

---

## 6. 未修订项（明确保留）

| 项 | 原因 |
|---|---|
| 研究路线（DINO 证据 → MLLM 判断 → Agent 取证 → COMMIT/ABSTAIN） | GPT 明确认可 |
| CC_core 118 类 / 9,331 / 4 折 / 冻结支持集 | 已核实正确 |
| 基线数值与来源 | 已核实正确 |
| 六图五表结构 | GPT 明确"总体不需要扩张" |
| 历史负结果（009b/009c/010b/011–016） | 必须保留 |
| 补充材料：Oracle 0.8909 只作上界 | 已明确标注非方法 |

---

## 7. 待办（v2 复审通过后才可执行）

1. 建 `experiments/exp_017_agent/` 骨架（`preflight/`、`spec/`、`logs/`、`metrics/`）；
2. 跑 **有限 E11-0 PRE-FLIGHT**（环境、Qwen 加载、GPU1、卡片前向、JSON Schema、Mock Dispatcher、重放、成本、SHA256）；
3. 提交 E11-0 回执 → 复审 → 才允许内层 Pilot。

**当前禁止**：新模型训练、QLoRA、9,331 全量推理、内层阈值搜索、`val_agent`/`Y`/`test_frozen` 访问、修改冻结支持集。
