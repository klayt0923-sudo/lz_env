# EXP011_FINAL_SPEC（**已作废，见 EXP017_AGENT_FINAL_SPEC.md**）

> ⚠️ **本文件已降级为历史草稿（v1），不再冻结，不得作为执行依据。**
> GPT 复审结论：**CONDITIONAL HOLD**，需按 SPEC_REVISION_DIFF.md 修订为 EXP017_AGENT_FINAL_SPEC.md（v2）。
> 主要缺陷：Qwen 未走视觉通路（P0-1）、H1 定义不可检验（P0-2）、ABSTAIN 实为回退（P0-3）、
> 缺 MLP Agent 对照（P0-4）、初始状态用较弱的 C3（P0-5）、嵌套验证不严（P0-6）、编号与 exp_011 冲突（P0-7）。
> 保留原因：作为修订过程的审计留痕，**不删除**。

# EXP011_FINAL_SPEC — 证据条件化多模态智能体：跨载体古文字识别的最终实验蓝图（v1，作废）

| 项 | 值 |
|---|---|
| 文档状态 | **SPEC_FREEZE（冻结蓝图）** — 第 3 轮论文实验的正式规格 |
| 冻结日期 | 2026-12-04（CST） |
| 适用阶段 | `exp_011` 起（**尚未执行**；本文档不包含任何已完成的实验结果） |
| 数据协议 | `CC_core` 118 类 / 9,331 OOF / 4 折 Source-LOSO / 原冻结 5-shot 支持集 |
| 硬约束 | `Y` 源、`val_agent` 物理封存；无 GPU 训练；不修改冻结支持集 |
| 基线（已冻结） | C3：0.7133 / 0.7161；B7b：0.7678 / 0.7722；A1：**0.7945 / 0.7994** |

> **重要声明**：本规格描述的是**待执行**的实验设计。`exp_011` 及之后的所有 Agent / MLLM 组件**均未运行**。
> 与之相关的历史负结果（exp_009b/009c/010b/011–016）已在各自 `REPORT.md` 中如实记录，本文件不重复、不修改。
> 本文件中的**每一个数字都标注了来源文件**；凡无来源者，一律标注为 `待测` 或 `目标值`。

---

## 1. 研究问题与三个核心假设

### 1.1 研究问题

> 在**冻结视觉表征**（DINOv2-B/14）与**冻结 5-shot 支持集**的条件下，一个**受预算约束、以显式视觉证据为条件**的多模态智能体，
> 能否在跨载体古文字识别上**稳定超过**同等条件下的最强纯 CV 基线（A1 = 0.7945 / 0.7994），
> 并且这种超越**来自证据推理**而非参数容量？

### 1.2 三个核心假设（**均为待验证假设，尚无任何实验支持**）

| 编号 | 假设 | 可falsify的判据 | 当前状态 |
|---|---|---|---|
| **H1** | **证据条件化**：当把**逐候选的局部 patch 对应证据**（而非仅标量相似度）作为条件输入冻结 LLM 时，模型能在"A1 已排序正确但置信不足"的样本上做出**可解释的**判别 | 在 A1 的 top-1 正确但 margin 最低的 20% 子集上，H1 方法的条件准确率显著高于随机/对照 | **未验证**（exp_010b X5-0 接口未收敛，见 `experiments/exp_010b/REPORT.md`） |
| **H2** | **预算化证据获取**：在**固定调用预算**下，按不确定性主动选择动作（扩展候选 / 检索支持 / 局部比对 / 冲突核验）优于固定流水线与固定比例调用 | 同等平均调用次数下，Agent 的 Macro-F1 显著高于固定顺序与阈值策略（配对 bootstrap CI 下界 > 0） | **未验证** |
| **H3** | **弃权收益**：学习式弃权（ABSTAIN）能在**不降低覆盖率收益**的前提下压低高风险错误 | 在目标覆盖率（如 90%）下，错误率显著低于无弃权的 A1 | **未验证** |

> **写作规范**：论文中必须写作 *"we hypothesise (H1)"*，在 GATE 通过前不得写成 *"we show"*。

---

## 2. 四层系统架构

```
                    ┌──────────────────────────────────────────────┐
                    │  L4  智能体执行层 (Agent Executor)            │
                    │  状态机 / 预算管理 / 动作分发 / 弃权决策        │
                    └───────────────▲──────────────────────────────┘
                                    │ 受约束 JSON（见 §2.3）
                    ┌───────────────┴──────────────────────────────┐
                    │  L3  多模态推理与规划层                        │
                    │  Qwen2.5-VL-7B-Instruct（**冻结**）           │
                    └───────────────▲──────────────────────────────┘
                                    │ 证据令牌（E001…, §4）
                    ┌───────────────┴──────────────────────────────┐
                    │  L2  证据记忆层 (Evidence Memory)              │
                    │  唯一 ID E001… / 来源 / 置信 / 使用计数        │
                    └───────────────▲──────────────────────────────┘
                                    │ patch 级特征与匹配
                    ┌───────────────┴──────────────────────────────┐
                    │  L1  视觉证据层                                │
                    │  DINOv2-B/14 Full（**冻结**，224px, 16×16/768d）│
                    └──────────────────────────────────────────────┘
```

### 2.1 L1 — 视觉证据层

| 项 | 规格 | 来源 |
|---|---|---|
| 骨干 | DINOv2-B/14 Full（`backbone_factory: dinov2_b14_full`），**全程冻结** | `models/backbone_factory.py` |
| 输入 | 224×224 灰度→3 通道，ImageNet 均值方差 | 同上 |
| 输出 | 全局 `z ∈ R^512`；patch `F ∈ R^{256×768}`（16×16） | `experiments/exp_010a/cache/dinov2_patches.npy`（9,613×256×768 fp16） |
| 复用 | **不重复提取**；直接使用 exp_010a 缓存 | 同上 |
| 证据派生 | 双向 Chamfer 局部匹配、medoid/proto 余弦、3×3 深度可分增强后的匹配（A1 的 8 维证据） | `experiments/exp_010a/pilot/components.npz`、`experiments/exp_012/pilot/local_ms_single_s42.npy` |

### 2.2 L2 — 证据记忆层（唯一证据 ID）

每条证据是一个**不可变记录**，带全局唯一 ID（`E001` 起，零填充 3 位，跨 episode 单调递增）：

```python
@dataclass(frozen=True)
class Evidence:
    evidence_id: str          # "E001" … 全局唯一，创建后不可变
    kind: Literal["GLOBAL", "LOCAL_MATCH", "PROTOTYPE", "CONFLICT", "SUPPORT_RETRIEVAL"]
    candidate: int            # 候选类别 id（118 类之一），与 candidate_slot 解耦
    query_id: int             # 9,331 OOF 查询的行号
    payload: dict             # kind 相关的结构化数值（不含图像）
    scalar: float             # 供排序的单标量（如 Chamfer 分 / 余弦）
    support_ids: tuple[int, ...]   # 参与的支持样本全局索引（可空）
    patch_pairs: tuple[tuple[int,int], ...]  # (query_patch, support_patch) 索引对，可空
    cost: float               # 该证据的获取代价（归一化调用单位）
    created_step: int         # 创建时的智能体步数
    used_count: int           # 被 L3/L4 引用的次数（防重复调用）
```

**约束**
1. 证据一经写入**不可修改**（追加式），只允许新增 `used_count` 与 `CONFLICT` 派生证据。
2. 同一 `(kind, candidate, query_id, support_ids)` 组合**只能存在一条**（哈希去重），重复请求直接返回既有 `evidence_id` 并 `used_count += 1`。
3. 记忆容量上限 `MAX_EVIDENCE = 512` 条/episode；超限时**拒绝新证据**并触发 `A5`（见 §5）。

### 2.3 L3 — 多模态推理与规划层

| 项 | 规格 |
|---|---|
| 模型 | `Qwen2.5-VL-7B-Instruct`（本地权重，**冻结**，不训练） |
| 输入 | **不输入原始图像**；输入 8 维证据的文本化表示 + 证据 ID 清单 + 任务指令 |
| 输出 | **受约束 JSON**（见下），禁止自由文本作为决策依据 |
| 解析 | 严格 JSON Schema 校验；解析失败计为一次无效调用并重试 ≤1 次 |

```json
{
  "action": "EXPAND_TOPK | RETRIEVE_SUPPORT | LOCAL_COMPARE | VERIFY_CONFLICT | COMMIT | ABSTAIN",
  "candidate": 0,
  "evidence_ids": ["E001", "E017"],
  "confidence": 0.0,
  "rationale_code": "STROKE_TOPOLOGY | COMPONENT_POSITION | CONTOUR | INSUFFICIENT | CONFLICT"
}
```

- `rationale_code` 只允许枚举值（受控词表），用于事后归因，不允许自由文本。
- `evidence_ids` 必须全部存在于 L2 记忆；引用不存在的 ID → 整次调用判为无效。

### 2.4 L4 — 智能体执行层

- **状态机**：`INIT → PROBE(C3) → [EVIDENCE_LOOP] → DECISION`
- **预算管理**：每个 episode 有 `budget_units`（证据调用单位，见 §6）；每次证据动作扣减，耗尽强制进入 `DECISION`
- **动作分发**：校验前置条件 → 扣预算 → 调 L2/L3 → 写记忆 → 更新状态
- **弃权决策**：`ABSTAIN` 时输出 C3 原始 top-1（**不允许**用 MLLM 结果替代）

---

## 3. 数据集与正式实验协议

### 3.1 数据集

| 数据集 | 规模 | 用途 | 封存规则 |
|---|---:|---|---|
| **Jiandu-254 v1.0** | **58,509 图 / 254 类** | 简牍侧来源；提供跨载体共享字的简牍样本 | `val_agent` **封存**，不参与训练/调参/评估 |
| **HUST-OBC** | **140,053 图**（已释读 77,064 / 未释读 62,989） | 甲骨文侧来源 | **`Y` 源 4,060 张物理封存，永久零访问** |
| HUST-OBC 来源字母 | X 24,103 / G 21,278 / H 81,578 / L 14,053 / **Y 4,060** | X/G/H/L 四源用于 LOSO | 见 `dataset_inventory/DATASET_INVENTORY.md` |

### 3.2 正式协议 `CC_core`

| 项 | 值 | 来源 |
|---|---:|---|
| 共同字 | 142 | `experiments/exp_007_crosscarrier_data_audit/RECEIPT.md` |
| `CC_unified_10shot` | 129 类 | 同上 |
| **`CC_core`（正式）** | **118 类**（129 中 11 类因支持集不足剔除） | `experiments/exp_009b/audit/CC_core_118_manifest.csv` |
| OOF 查询 | **9,331** | `experiments/exp_009b/audit/baseline_recomputed.json` |
| 折划分（Source-LOSO） | **X 2,728 / G 2,426 / H 3,289 / L 888** | 同上 |
| `group_id` 连通分量 | **8,949** | `experiments/exp_007_crosscarrier_data_audit/RECEIPT.md` |
| 跨源近重复剔除 | **443 张** | `gate_x1_summary.json: n_cross_source_duplicate_images_removed` |
| SHA256 重复组 | 6 | 同上 |
| 跨库（Jiandu↔HUST）重复 | **0** | 同上 |
| 冻结支持集 | 每折一套 5-shot，**不重采样** | `folds_5shot_cache.json` |

### 3.3 辅协议

- **group-disjoint 辅协议**：所有划分以 `group_id` 为单位切分；`support_groups ∩ query_groups = ∅` 为**硬断言**（exp_008 曾因违反此断言失败，见 `experiments/exp_008.../RECEIPT.md`）。
- **L 来源单独报告**：L 折仅 888 查询（Top-1 0.5833，四折最低），**必须单列并标注低统计功效**，不得只报四折平均。

### 3.4 冻结基线（**不得重算、不得调参**）

| 方法 | Macro-F1 | Top-1 | 说明 |
|---|---:|---:|---|
| C3（线性探针，官方 CV 基线） | **0.7133** | **0.7161** | 每折单独训练的逻辑回归（C=10, LBFGS 200） |
| B7b（6 维证据 MLP） | **0.7678** | **0.7722** | 严格逐折标准化；+5.45 pp vs C3 [CI +4.69, +6.22] |
| **A1（3×3 增强 + 8 维证据 MLP）** | **0.7945** | **0.7994** | +8.12 pp vs C3 [CI +7.38, +8.91]；三种子 0.7948 ± 0.0004 |
| Oracle Top-5（上界参照，**不是方法**） | 0.8909 | — | exp_009a 118 类复算；**仅用于定位可纠错空间** |

> 口径警告（历史事实）：`0.7945`（MLP 用全部内层查询训练）与 `0.7940`（MLP 用 3,000 条）都正确，
> 差异仅来自聚合器训练样本量；**正式数值统一采用 0.7945**（见 `dataset_inventory/` 与 `experiments/mechanism_evidence/history_audit.json`）。

---

## 4. Agent State / Action / Memory 形式化

### 4.1 State

```python
@dataclass
class AgentState:
    query_id: int
    fold: str                      # X | G | H | L
    c3_top5: tuple[int, ...]       # 固定 5 个候选类（顺序即 C3 概率降序）
    c3_probs: tuple[float, ...]    # 5 个候选概率
    evidence: list[Evidence]       # L2 记忆（追加式）
    step: int                      # 已执行动作数
    budget_left: float             # 剩余预算（单位见 §6）
    seen_actions: Counter          # (action, candidate) 调用计数 → 防重复
    history: list[tuple[str, int, str]]   # (action, candidate, evidence_id)
    decided: bool
    decision: int | None           # 最终类别 id
    abstained: bool
```

### 4.2 Action（接口签名）

| 动作 | 输入 | 输出 | 代价 | 前置条件 | 防重复约束 |
|---|---|---|---:|---|---|
| **A1** `EXPAND_TOPK` | `query_id` | 新增 Top-K 候选（K 由预算定，默认 +3） | 1.0 | 当前候选数 < 8 | 同一查询**最多 1 次** |
| **A2** `RETRIEVE_SUPPORT` | `candidate` | 该候选类 5 张支持样本的 `Evidence`（kind=`SUPPORT_RETRIEVAL`） | 0.5 | 该候选支持样本未入记忆 | 每个候选**最多 1 次** |
| **A3** `LOCAL_COMPARE` | `candidate`, `support_ids⊆5` | `LOCAL_MATCH` 证据（Chamfer 分 + patch 对） | 1.5 | 已执行 A2 或候选本就在 Top-5 | 每个 `(candidate, support_id)` 组合**最多 1 次** |
| **A4** `VERIFY_CONFLICT` | `candidate`, `evidence_ids` | `CONFLICT` 证据（两条证据的冲突度量） | 2.0 | 该候选至少有 2 条证据 | 每个 `(candidate, evidence_pair)` **最多 1 次** |
| **A5** `COMMIT` / `ABSTAIN` | `candidate` 或 null | 终态 | 0.0 | 预算耗尽或置信达标 | 只能调用一次（终态） |

**防重复调用的统一实现**：以 `(action, candidate, tuple(sorted(evidence_ids)))` 为键做哈希；命中则**复用已有证据**、`used_count += 1`，**不扣预算**。

### 4.3 Memory

- **写**：仅由动作产生（`A1/A2/A3/A4`），追加式；
- **读**：L3 只能通过显式 `evidence_ids` 引用；未引用即视为未使用（用于归因）；
- **淘汰**：容量达 `MAX_EVIDENCE=512` 时**不淘汰**，直接拒绝新写入（保证可复现）；
- **持久化**：每 episode 落盘 `episode_{query_id}.json`（含完整证据链与动作序列，供 Figure 5/6 使用）。

---

## 5. 五类动作的接口规范与约束

见 §4.2 表格。补充约束：

1. **顺序合法性**：`A3` 只能对已有支持样本执行；`A4` 只能在 ≥2 条证据后执行；违反顺序 → 动作无效、**扣 0.2 单位惩罚预算**（防试探性滥用）。
2. **预算单调性**：`budget_left` 只能减少；任何动作不得返还预算。
3. **候选守恒**：`A1` 扩展的候选**必须来自 C3 的 top-8**（不得引入 top-5 之外的任意类，避免"偷看答案"）。
4. **终态唯一**：进入 `DECISION` 后不再接受任何动作。
5. **可审计性**：每个动作必须产生 `(action, candidate, evidence_id)` 三元组并写入 `history`；缺失即判为无效 episode。

---

## 6. 奖励函数、预算上限与停止条件

### 6.1 奖励（仅用于评估与策略分析，**不用于训练冻结模型**）

$$
R = \underbrace{\mathbb{1}[\hat{y}=y]}_{\text{正确性}}
\;-\;\lambda_c \cdot \underbrace{\frac{C_{\text{used}}}{C_{\max}}}_{\text{成本}}
\;-\;\lambda_r \cdot \underbrace{\mathbb{1}[\text{abstain}\wedge y\in\text{Top-}5]}_{\text{不必要弃权}}
\;-\;\lambda_x \cdot \underbrace{\mathbb{1}[\text{inv-valid}]}_{\text{格式违规}}
$$

| 参数 | 默认 | 说明 |
|---|---|---|
| `C_max` | 8.0 单位 | 单 episode 预算上限 |
| `λ_c` | 0.10 | 成本权重 |
| `λ_r` | 0.05 | 不必要弃权惩罚 |
| `λ_x` | 0.50 | 无效调用惩罚 |

### 6.2 预算与停止条件

| 条件 | 值 |
|---|---|
| 最大步数 | **6 步**（不含终态） |
| 最大预算 | **8.0 单位** |
| 最大证据数 | 512 |
| 置信停止阈值 | L3 的 `confidence ≥ τ_hi` 且 top-2 分差 ≥ δ（`τ_hi`, `δ` 由**内层**验证集确定，禁止用外层） |
| 强制停止 | 预算耗尽 / 步数用尽 / 证据容量满 → 进入 `COMMIT`（取当前最高分候选）或 `ABSTAIN`（若 top-2 分差 < δ_lo） |

### 6.3 阈值确定规则

- `τ_hi, δ, δ_lo` **只在每个外层折的内层 3 个来源上**通过网格搜索确定；
- 外层留出源的分毫不得参与；
- 若内层最优落在网格边界，需在报告中标注并扩大网格重跑（不得直接采用边界值）。

---

## 7. 对照实验矩阵 B0–B6

| 编号 | 方法 | 目的 | 对齐要求 |
|---|---|---|---|
| **B0** | A1（纯 CV 基线） | 下界参照 | — |
| **B1** | C3 + 固定顺序流水线（A2→A3→A5） | 无预算决策的流水线 | 与 Agent **同工具、同划分** |
| **B2** | C3 + 阈值策略（entropy/margin 阈值触发 A3） | 经典不确定性路由 | 同上；阈值仅内层确定 |
| **B3** | **Agent（完整）** | 主方法 | 同工具、同划分、**同平均预算** |
| **B4** | Agent 去掉 `VERIFY_CONFLICT` | 消融冲突核验 | 同工具、同划分、同预算 |
| **B5** | Agent 去掉预算约束（无限预算，固定 6 步） | 检验"预算化"本身的价值 | **平均调用次数须与 B3 对齐后才可比** |
| **B6** | **Oracle 上界**（用真标签选择动作与候选） | 上界定位，**不是方法分数** | 仅作参照，禁止进入主表排名 |

**对齐硬要求（B3/B4/B5）**
1. **同工具**：调用同一套 L1 证据函数、同一 L2 记忆、同一 L3 模型（同一权重、同一解码参数）。
2. **同划分**：同一 4 折 LOSO、同一 group_id 隔离、同一 OOF 查询集。
3. **同预算**：B3/B4/B5 必须报告**平均调用次数与平均单位成本**；若不同（如 B5 无限预算），必须通过子采样对齐到相同平均成本后再比较，否则**不得**作显著性声明。
4. **B6 标签**：B6 使用真标签，只出现在"上界"一栏，且明确标注 `ORACLE — not a method`。

---

## 8. Table 1–5 运行清单与评估指标

### Table 1 — 主结果（四折 OOF，118 类）

| 行 | 列 |
|---|---|
| C3 / B7b / A1 / B1 / B2 / B3 / B4 / B5 / (B6 单列) | Macro-F1、Top-1、Top-5 条件准确率、Rescue、Damage、Net、ECE |

**必报**：配对 Group-Cluster Bootstrap（2,000 次，`group_id` 聚类）的 Δ 与 95% CI；每行标源正数（x/4）。

### Table 2 — 分来源（X/G/H/L）

| 行 | 列 |
|---|---|
| 上述所有方法 | 每源 Macro-F1、Δ vs A1、n_query |

**规范**：L 源（n=888）**单列并标注低功效**。

### Table 3 — 分桶（Head / Medium / Tail）

按 HUST 频次三分位（40/39/39 类）。报 Macro-F1 与 Top-1，并给 Tail 的 Δ。

### Table 4 — 预算-性能曲线

| 行 | 列 |
|---|---|
| B1/B2/B3/B4/B5 | 平均调用次数（0.5/1/2/4/6）× Macro-F1、覆盖率、平均延迟、平均 FLOPs |

**规范**：预算必须**真实**（来自实际执行记录），不得用理论上界代替。

### Table 5 — 消融与失败案例

| 项 | 内容 |
|---|---|
| 消融 | 去掉 `A2` / `A3` / `A4` / 预算 / 弃权（各一行） |
| 失败案例 | ≥20 例逐条列出：query_id、真类、C3 排序、Agent 动作序列、最终决策、失败原因码 |
| 弃权分析 | 弃权率、弃权样本的"本可正确"比例、弃权后覆盖率-风险曲线 |

**统一指标口径**：Macro-F1 为 118 类等权算术平均；ECE 用 15 bin；所有 CI 为 2,000 次 group-cluster bootstrap 的 2.5/97.5 分位。

---

## 9. Figure 1–6 生成方案

| 图 | 内容 | 生成方式 | 忠实性要求 |
|---|---|---|---|
| **F1** | 系统总览（L1–L4 + 数据流） | 手绘/矢量（matplotlib 或 drawio 导出） | 与 §2 一致，不得画未实现的组件 |
| **F2** | 协议示意（142→129→118；四折；443 去重） | 由 `CC_core_118_manifest.csv` + `gate_x1_summary.json` 生成 | 数字须与文件一致 |
| **F3** | 基线阶梯（C3→B7b→A1→Oracle） | 由既有 `metrics/*.json` 生成 | 每个点标来源文件与 CI |
| **F4** | **Patch 热力图（忠实性验证）** | 需**同时**给出：(a) 模型关注的 patch；(b) 该 patch 与支持图的最近邻对应；(c) 该对应是否被证据记忆实际引用 | **必须**做消融：把高亮 patch 遮挡后重算匹配分数，分数须显著下降（否则标注"可视化不可信"） |
| **F5** | **真实多轮轨迹** | 从 `episode_*.json` 的 `history` 直接渲染（动作-候选-证据 ID 时间轴） | **禁止手工编造**；轨迹必须可由日志重放 |
| **F6** | 预算-性能曲线 | 由 Table 4 数据生成 | 与表数据同源 |

**F4/F5 的硬性规则**：任何无法从日志重放的轨迹、任何未做遮挡验证的热力图，**不得**进入论文。

---

## 10. GATE E11-0 ~ E11-3

### GATE E11-0：接口与工程门（**先行，不通过不得训练任何组件**）

| 判据 | 阈值 |
|---|---|
| 动作接口可执行（5 类动作全部可调用并返回合法证据） | 100% |
| L3 受约束 JSON 解析成功率 | ≥ 99.5% |
| 证据 ID 唯一性与去重生效（重复请求返回同一 ID 且不扣预算） | 100% |
| 预算/步数上限生效 | 100% |
| 无效调用（越界/非法引用）被正确拦截并计罚 | 100% |
| 单 episode 峰值显存 | < 22 GB（若涉及 GPU） |
| 端到端延迟 P50/P95 | 记录，不设阈值（仅报告） |

### GATE E11-1：内层验证门（只用内层来源）

| 判据 | 阈值 |
|---|---|
| B3 相对 A1 的 Macro-F1 提升 | ≥ **+1.0 pp** |
| 配对 CI 下界 | > 0 |
| 相对 B1（固定流水线） | 必须 **≥ +0.5 pp** |
| 相对 B2（阈值策略） | 必须 **≥ +0.5 pp** |
| 平均预算对齐 | 与 B1/B2 的调用次数差 ≤ 10% |
| Tail 不退化 | ≥ −0.5 pp |

**未过则停止**，不进入四折全量。

### GATE E11-2：四折全量门

| 判据 | 阈值 |
|---|---|
| Macro-F1 相对 A1 | ≥ **+1.0 pp** |
| 配对 CI 下界 | > 0 |
| Top-1 | 不退化（≥ −0.5 pp） |
| Tail | 不退化（≥ −1.0 pp） |
| 源正数 | ≥ 3/4 |
| 弃权率 | ≤ 30% |
| 高置信子集 | A1 高置信子集上的表现不得下降 |

### GATE E11-3：机制归因门（**证明"不是参数容量"**）

| 判据 | 阈值 |
|---|---|
| 与参数匹配对照（同接口、无 LLM 决策，纯规则/小型分类器）比较 | B3 必须 **≥ +0.5 pp** |
| 与"随机动作 + 同预算"对照 | B3 必须 **≥ +1.0 pp** |
| F4 热力图遮挡消融 | 遮挡后匹配分下降 **≥ 30%** |
| F5 轨迹可重放率 | 100% |

> **E11-3 是关键**：若 B3 只赢在"用了更大的模型/更多参数"，则**只能报告为容量效应**，不得宣称"证据条件化推理"。

---

## 11. 数据泄漏与封存区隔离检查清单

每次实验**运行前**必须逐项勾选并落盘 `leakage_check.json`：

| # | 检查项 | 通过标准 | 自动化方式 |
|---|---|---|---|
| L-1 | 支持集 SHA256 未变 | 与 `folds_5shot_cache.json` 记录一致 | `sha256sum` |
| L-2 | `support_groups ∩ query_groups == ∅` | 每折每类为零 | 断言脚本 |
| L-3 | 训练折不含留出来源 | `tr_mask & (fold == held)` 为空 | 断言 |
| L-4 | 标准化统计量仅由训练分区拟合 | 代码审查 + 单元测试 | 单测 |
| L-5 | 阈值/超参仅由内层来源选择 | 搜索日志只含内层 source | 日志审计 |
| L-6 | `Y` 源零访问 | 所有 manifest 中 `source != Y` 计数 == 0 | grep + 断言 |
| L-7 | `val_agent` 零访问 | 同上 | 同上 |
| L-8 | `test_frozen` 不作为 pristine 确认集 | 若使用须显式标注 `EXPOSED_BENCHMARK_SPLIT` | 代码标记 |
| L-9 | 候选集合仅来自 C3 top-8 | 越界即报错 | 断言 |
| L-10 | 证据不含真标签 | 证据 payload 字段白名单 | Schema 校验 |

**任一失败 → 立即停止该实验，写入 `experiments/AUDIT_LOG.md` 并重跑。**

---

## 12. 止损与归因规则

### 12.1 三阶段推进（严格串行，禁止跳阶）

```
阶段 A（接口验证 E11-0）
   ↓ 通过
阶段 B（内层 Pilot E11-1）—— 必须在独立进程中跑，禁止与阶段 C 同进程
   ↓ 通过
阶段 C（四折全量 E11-2 + 归因 E11-3）
```

**历史教训（已记录，必须避免）**：exp_016 曾把 Pilot 与全量写在同一进程，导致全量在 Pilot 判定前已开跑；
且 Pilot 的 500 查询验证集标准差达 **6–8 pp**，使 +1.5 pp 的"通过"完全落在噪声内（见 `experiments/mechanism_evidence/mechanism_screening_cn.md` §4）。
**因此本规格要求：Pilot 必须包含 identity/参数匹配对照，且至少 2,000 验证查询。**

### 12.2 止损条件（任一触发即停）

| 条件 | 动作 |
|---|---|
| E11-0 未过 | 停止全部计划；只报告工程结论 |
| Pilot 相对 A1 增益 ≤ 0 | 停止该方向，不进入全量 |
| Pilot 增益 ∈ (0, +0.3 pp) | 允许 1 次协议修正（不得改数据），仍不达则停 |
| 全量 CI 跨 0 | 停止，不进入组合 |
| 与参数匹配对照无差异 | 只能报告为容量效应 |
| 弃权率 > 30% 或 Tail 退化 > 1 pp | 停止，回退到 A1 |

### 12.3 归因规则（结果出来前预先登记）

1. **必须**同时报告：B3 vs A1、B3 vs B1、B3 vs B2、B3 vs 参数匹配对照、B3 vs 随机动作。
2. 若 B3 > A1 但 B3 ≈ B1：**结论只能是"预算化决策无增益"**，不得写成"Agent 有效"。
3. 若 B3 > A1 但 B3 ≈ 参数匹配对照：**结论只能是"容量效应"**。
4. 若仅 Tail 提升而 Head/Medium 持平：需额外报告 Tail 的样本量（39 类）与统计功效。
5. 任何失败结果**必须保留**在 `experiments/` 中，不得删除或隐藏。

### 12.4 QLoRA 准入条件（**暂不启用**）

只有在**同时**满足以下三条时才允许考虑对 L3 做 QLoRA（r≤16）：

1. E11-0、E11-1、E11-2 **全部通过**；
2. E11-3 证明 B3 显著优于**参数匹配对照**（即增益不是容量）；
3. 内层验证显示"证据充分但 L3 输出不稳定"的具体证据（例如同一证据换序后决策不一致率 > 5%）。

不满足任一条 → **禁止**开启任何形式的 L3 微调。

---

## 附录 A：文件与数字来源对照

| 数字/事实 | 来源文件 |
|---|---|
| C3 0.7133 / 0.7161 / Top-5 0.8874 / ECE 0.5253 | `experiments/exp_009b/audit/baseline_recomputed.json` |
| 分折 X 0.6413/0.6884、G 0.6691/0.7424、H 0.7559/0.7555、L 0.5448/0.5833 | 同上 |
| B7b 0.7678 / 0.7722，+5.45 pp | `experiments/exp_010b/audit/baseline_audit.json` |
| A1 0.7945 / 0.7994；三种子 0.7948 ± 0.0004 | `experiments/exp_012/metrics/exp012_summary.json` |
| 归因 +8.12 pp、交互 +1.31 pp | `experiments/exp_014/metrics/exp014_attribution.json` |
| Oracle Top-5 0.8909 | `experiments/exp_009a/metrics/oracle_upper_bound.json`（118 类复算口径见 exp_009a REPORT） |
| 118 类清单、11 类剔除原因 | `experiments/exp_009b/audit/CC_core_118_manifest.csv` |
| 142 共同字、8,949 组件、443 近重复、6 个 SHA 重复组 | `experiments/exp_007_crosscarrier_data_audit/gate_x1_summary.json` |
| 9,331 OOF、折划分 | `experiments/exp_009b/audit/baseline_recomputed.json` |
| 数据集规模与封存规则 | `dataset_inventory/DATASET_INVENTORY.md` |
| Pilot 偏差 6–8 pp | `experiments/mechanism_evidence/mechanism_screening_cn.md` §4 |
| exp_010b X5-0 失败与根因 | `experiments/exp_010b/REPORT.md` |

## 附录 B：本规格**不**包含的内容（防止误读）

- ❌ 任何已完成的 Agent 实验结果（**尚未运行**）
- ❌ 任何 MLLM 参与决策的正面结果（历史结论均为负）
- ❌ 任何超出 A1 的新基线分数
- ❌ 任何对 `Y` 源 / `val_agent` 的访问

---

*SPEC 冻结 — 任何修改须以新版本号（`EXP011_FINAL_SPEC_v2.md`）提交，不得就地覆盖。*
