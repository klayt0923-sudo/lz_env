# 嵌套验证协议（v3.1.4）

> 适用：`exp_017_agent` v3.1.4。**纯规格文档**，本轮不执行任何训练/阈值搜索。
> **v3.1 变更**：外层评测采用**方案 B**（冻结内层配置 → 在全部三个内层来源上重拟合最终模型/策略头）；
> 每折**独立维护** inner OOF（不跨折取首次预测）；H1a/H1b 的 `q25` **分别**冻结。

---

## 0. 三层结构

```
外层：4 折 Source-LOSO，held ∈ {X, G, H, L}
  内层开发池 D_held = 其余 3 个来源
    内层 3 轮 Source-LOSO：每轮 2 源训练 / 1 源验证
       → 内层 OOF（3 轮验证预测拼接，按 query_id 去重）→ 用于**选择**配置
     外层评测前：用**内层选出的配置**，在**全部 3 个内层来源**上重拟合最终模型（方案 B）
  held：只在配置与模型冻结后评测**一次**
```

| 外层 held | 内层开发池 | 内层 3 轮 (train / val) |
|---|---|---|
| X | G, H, L | (G,H)/L · (H,L)/G · (L,G)/H |
| G | X, H, L | (X,H)/L · (H,L)/X · (L,X)/H |
| H | X, G, L | (X,G)/L · (G,L)/X · (L,X)/G |
| L | X, G, H | (X,G)/H · (G,H)/X · (H,X)/G |

---

## 1. **方案 B：外层评测前的重拟合**（v3.1，P0-5）

| 步骤 | 内容 |
|---|---|
| B-1 | 内层 3 轮完成后，用内层 OOF 选出**配置**：Prompt 版本、`τ_hi/τ_lo/δ/τ_c`、正则强度、预算 `B`、停止规则 |
| B-2 | 用**冻结的配置**，在**全部 3 个内层来源的并集**上**重新拟合**所有可学习组件（标准化参数、3×3 增强器、8 维证据 MLP、P3 策略头、校准系数、冲突权重 `w`） |
| B-3 | 记录重拟合后各组件 SHA256 → `model_hashes.json` |
| B-4 | 对 `held` 评测**一次**，写入 `OUTER_EVAL.json`（不可覆盖） |

**为什么是方案 B**：若只用内层某一轮的模型去评外层，模型会"少见"一个内层来源的数据，导致评测偏悲观且与 CV-A1 基线（用全部内层数据训练）不可比。方案 B 保证 **Agent 与 CV-A1 使用同样多的内层数据**。

**禁止**：
- B-2 的重拟合**不得**看 `held` 的任何样本（包括其标准化统计）；
- 不得用 `held` 的结果回调任何配置（一次评测）。

---

## 2. 内层 OOF 的每折独立性（v3.1，P0-5）

| 规则 | 说明 |
|---|---|
| 每折独立 | 每个外层折**各自**跑 3 轮内层，产生**该折专属**的 inner OOF |
| 不跨折合并 | 禁止把四个外层折的 inner OOF 拼成一个池；禁止"跨折取首次预测" |
| 去重 | 单折内同一 `query_id` 若出现在多轮验证中，**只保留首次出现**（按轮次 1→2→3） |
| 规模 | 每折 inner OOF 的**唯一 query_id 数 ≥ 2,000**（Pilot 门槛） |
| 报告 | 每折报告 `n_unique_query_id`、`n_clusters` |

---

## 3. 阈值与分位数（v3.1）

### 3.1 冻结网格（预登记）

| 参数 | 网格 |
|---|---|
| `τ_hi` | {0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90} |
| `τ_lo` | {0.30, 0.35, 0.40, 0.45, 0.50}（须 < `τ_hi`） |
| `δ` | A1 margin 的内层经验分位数 {q10, q20, q30, q40, q50} |
| `τ_c` | 内层 conflict 分位数 {q50, q60, q70, q80, q90} |

### 3.2 联合选择准则

```
objective = SelectiveAccuracy(90% coverage) − 0.01 × ActivationRate(ACT-VERIFY)
```

在 `(τ_hi, τ_lo, δ, τ_c)` 网格上取最大；并列取更保守（更大 `τ_hi`、更小 `τ_lo`、更大 `δ`、更大 `τ_c`）。
若最优落在网格边界 → 记录并**停止该折**，报告"阈值不可识别"，不得扩张网格重跑。

### 3.3 **H1a / H1b 的 `q25` 分别冻结**（v3.1，P0-5）

| 量 | 定义 | **计算域（v3.1.4 严格隔离，P0-4）** |
|---|---|---|---|
| **`q25_A`** | 子集 A（**CV-A1 错** ∧ 真类∈Top-5）的 A1 margin 的 25% 分位 | **该外层折专属的 inner OOF 预测**中属于子集 A 的样本 |
| **`q25_B`** | 子集 B（**CV-A1 对**）的 A1 margin 的 25% 分位 | **该外层折专属的 inner OOF 预测**中属于子集 B 的样本 |

**来源禁令（P0-4，必须逐条满足）**

| 禁止使用 | 原因 |
|---|---|
| 外层 `held` 折的任何预测（含其 A1 margin） | 直接泄漏 |
| **外层 OOF 预测**（`c3_oof_predictions.npz` 中 fold==held 的部分） | 该预测由"用全部其余 3 源训练"的模型产生，已含内层验证源信息 |
| 未经交叉拟合的训练集内预测 | 乐观偏移，会污染分位数 |
| 其他外层折的 inner OOF | 跨折混用（§2 已禁止） |

**允许使用**：当前外层折 **inner OOF**（3 轮内层验证预测拼接、按 `query_id` 去重后）里，
由**该轮内层模型**对其**验证来源**产生的 CV-A1 预测与 margin。

写入位置：`frozen_thresholds.json` 的 `q25_A`、`q25_B` 字段，并附
`{"n_A": …, "n_B": …, "source": "inner_oof_fold_<held>", "rounds": 3}`。

- 两者**独立计算、独立冻结、独立记录**，且**禁止共享同一次计算结果**（不得先算一个再复制给另一个）；
- **不要求两个 `q25` 数值不等**（数值不等判据已移除：两个子集的 margin 分布可以在数值上恰好接近，
  这本身不构成错误）；改为要求**各自可审计**；
- 若某个子集在内层样本 < 100，记录 `INSUFFICIENT` 并在报告中标注该折 H1 不可评估；
- **禁止**用外层 margin 分位数。

**每个分位数的审计记录（`frozen_thresholds.json`，v3.1.4 修订）**

对**排序后的 `(query_id, margin)` 序列**计算 SHA256（不是只对 margin 数组），并要求两子集的 `query_id` **不相交**：

```json
{
  "q25_A": {
    "value": 0.0123, "n_samples": 417,
    "source": "inner_oof_fold_X", "rounds": 3, "predictor": "cv_a1_inner",
    "subset_def": "cv_a1_wrong AND label_in_top5",
    "hash_of_sorted_pairs": "<sha256 over [(query_id, margin)] sorted by query_id>",
    "query_id_set_sha256": "<sha256 over sorted query_id list>",
    "computed_at": "<ISO8601>"
  },
  "q25_B": {
    "value": 0.0456, "n_samples": 1483,
    "source": "inner_oof_fold_X", "rounds": 3, "predictor": "cv_a1_inner",
    "subset_def": "cv_a1_correct",
    "hash_of_sorted_pairs": "<sha256>",
    "query_id_set_sha256": "<sha256>",
    "computed_at": "<ISO8601>"
  },
  "q25_disjoint_check": {"disjoint": true, "n_intersection": 0}
}
```

**判定规则（替代旧的数值不等判据）**

| 检查 | 判定 |
|---|---|
| `query_id_set_sha256(q25_A) != query_id_set_sha256(q25_B)` 且 `n_intersection == 0` | ✅ 通过（两子集互斥） |
| `n_intersection > 0` | ❌ **失败**（子集定义重叠，算子错误） |
| `hash_of_sorted_pairs` 相同 | ❌ **失败**（两次计算用了同一数组） |
| `q25_A == q25_B`（数值巧合） | ✅ **不算失败**（该硬判据自 v3.1.2 起已删除） |

> 注意：`q25_A` 与 `q25_B` 的样本集在定义上互斥（A = A1 错，B = A1 对），**理论上必不相交**；
> 该检查用于捕获实现错误（如把"真类是否在 Top-5"的条件漏掉）。

## 4. 可学习组件的重训清单（P0-8）

每轮内层（以及方案 B 的最终重拟合）必须**从零重训**：

| 组件 | 数据 | 配置 |
|---|---|---|
| 标准化（均值/方差） | 仅该轮 train（或 B-2 的三个内层来源） | 逐维 |
| 3×3 深度增强器 | 同上 | 400 步、lr 1e-3、α warmup 80 |
| 8 维证据 MLP | 同上 | Linear(8→32)-GELU-Linear(32→1)，400 epoch，Adam lr 0.02 |
| P3 策略头 | 同上 | `MLP(2d_v+d_struct → 128 → 6)`（分层输出） |
| 校准系数 `a`（5 参数） | 该轮 **train** 拟合；**val** 仅选正则 | 线性 + sigmoid |
| 冲突权重 `w`（3 参数） | 同上；监督目标 = 候选是否错误 | L2 逻辑回归，λ ∈ {1e-4,1e-3,1e-2} 由 val 选 |

> 禁止在 val 来源上**拟合参数**（选超参可以）。

---

### 4.1 P3 六维输出的标签与损失（**v3.1.4 重设：masked loss，ABSTAIN 可监督**）

> **v3.1.3 的缺陷**：终态标签取全 3 类 argmax，而 `U(COMMIT) ≥ 0 = U(ABSTAIN)` 且并列优先 COMMIT →
> **`ABSTAIN` 永远拿不到正样本**，该维实际不可训练。v3.1.4 改为**在当前状态的 `allowed_terminals` 内定标签**，
> 并对同一掩码计算损失与推理。

#### 4.1.1 终态效用（重设）

| 终态 | 效用 `U` | 含义 |
|---|---|---|
| `COMMIT` | `+1` if agent top-1 == y else `−1` | 提交错误有代价 |
| `FALLBACK_CV` | `+1` if a1_pred == y else `−1` | 回退也可能错 |
| `ABSTAIN` | `0` | 不表态：不赚不赔（转人工） |

> 这样在"**A1 也错**"的样本上 `ABSTAIN(0) > FALLBACK_CV(−1)`，`ABSTAIN` 能成为最优 → **有正样本**。

#### 4.1.2 标签 = 在当前 `allowed_terminals` 内的效用 argmax

```
allowed = RULE(state)                    # R1->{COMMIT,FALLBACK_CV} ; R2/R3->{FALLBACK_CV,ABSTAIN}
label   = argmax_{t in allowed} U(t)     # 并列按 COMMIT > FALLBACK_CV > ABSTAIN
```

| 规则 | 允许集 | 典型标签 |
|---|---|---|
| R1 高置信 | {COMMIT, FALLBACK_CV} | agent 对 → COMMIT；agent 错但 A1 对 → FALLBACK_CV |
| R2 耗尽 | {FALLBACK_CV, ABSTAIN} | A1 对 → FALLBACK_CV；A1 错 → **ABSTAIN** |
| R3 低置信 | {ABSTAIN, FALLBACK_CV} | A1 对 → FALLBACK_CV；A1 错 → **ABSTAIN** |

> 三种终态在所有状态上**都至少存在一个能取到正标签的样本族**：
> COMMIT（R1 且 agent 对）、FALLBACK_CV（R1/R2/R3 且 A1 对）、ABSTAIN（R2/R3 且 A1 错）。

#### 4.1.3 掩码损失（训练与推理用同一掩码）

```
logits_masked[t] = logits[t]              if t in allowed
                 = -inf                   otherwise
loss_terminal    = CE( logits_masked , label )
loss_action      = CE( logits_action_3, a* )      # a* = rollout 平均正确率最高的非终态动作
L = loss_action + loss_terminal + λ·L2(θ)
```

- 掩码在**训练与推理都必须应用**（同一实现、同一 `tool_version`）；
- 若某状态 `allowed` 只有 1 个元素（理论上不出现，R1/R2/R3 均为 2 元素），该样本对终态损失贡献 0（跳过并计数）；
- 仅用**内层 train** 拟合；`λ` 由内层 val 选。

#### 4.1.4 推理时的终态选择（与主规格 §6 一致）

```
should_stop 由 L4 规则决定（p_cal / margin / 预算）
if should_stop:
    allowed = RULE(state)
    if 有有效模型输出:  terminal = argmax_{t in allowed} logits_terminal[t]      # masked argmax
    else:              terminal = L4 确定性降级（FALLBACK_CV 若 a1 可用，否则 ABSTAIN；绝不 COMMIT）
```

**禁止**：训练用全 3 类 softmax、推理用掩码（或反之）——会造成训练/推理分布不一致，判为数据错误。

## 5. 冲突模型（v3.1.4 公式统一，P0-4）

**范围**：仅同候选的两条 `LOCAL_MATCH` 证据。

### 5.1 `mean_patch_vec` 的规范形式

设冻结缓存给出 `F_q ∈ R^{256×768}`（查询 patch）与 `F_s^{(m)} ∈ R^{256×768}`（第 `m` 张支持样本，`m ∈ [0,5)`）。
对证据 `e` 的 patch 对集合 `P = {(m_k, i_k, j_k)}`：

```
a_k = L2norm( F_q[i_k] )                 # 行向量先做 L2 归一化
b_k = L2norm( F_s^{(m_k)}[j_k] )         # 经 support_id 对应到冻结缓存索引
pair_vec_k = (a_k + b_k) / 2             # 先归一化 → 再平均
mean_patch_vec(e) = (1/|P|) * Σ_k pair_vec_k
```

- 索引映射：`support_id = m_k` → 该候选类第 `m_k` 张支持样本在冻结缓存中的**全局行号**（来自 `folds_5shot_cache.json`）；
- **禁止**先相加再归一化；**禁止**使用未归一化的 patch 向量；
- 同一 `tool_version` 必须覆盖该实现。

### 5.2 三路冲突

```
d_ch = 1 - cos( mean_patch_vec(e1), mean_patch_vec(e2) )
d_rk = |rank_{e1}(c) - rank_{e2}(c)| / 4
d_sc = |z_inner(e1.scalar) - z_inner(e2.scalar)|        # z 的均值/方差只来自内层 train
conflict = w1*d_ch + w2*d_rk + w3*d_sc
```

- `w`：内层 **train** 的 L2 逻辑回归拟合，监督目标 = 该候选是否错误（`c != y`）；λ ∈ {1e-4,1e-3,1e-2} 由内层 **val** 按 log-loss 选；
- `τ_c`：参与内层联合选择；跨轮方差 > 0.1 则固定 `q70`。

## 6. 终态与指标口径

| 终态 | 输出 | Full 指标 | Coverage |
|---|---|---|---|
| `COMMIT` | 类别 | 正常 | ✅ |
| `FALLBACK_CV` | **原 A1 判断**（视为保留） | 正常 | ✅ |
| `ABSTAIN` | **不输出类别** | **计错**；视为**未保留** | ❌ |

```
Coverage            = (#COMMIT + #FALLBACK_CV) / N
Selective Accuracy  = 正确数 / (#COMMIT + #FALLBACK_CV)
Selective Risk      = 1 − Selective Accuracy
Abstention Rate     = #ABSTAIN / N
Fallback Rate       = #FALLBACK_CV / N
Full Macro-F1       = 全 N（ABSTAIN 计错）
```

**`SelectiveAccuracy(90% coverage)`**：按 `p_cal` 降序取前 `⌈0.9N⌉` 个**非弃权**样本计算准确率；
若非弃权样本不足则记 `undefined` 并报告实际覆盖率。

---

## 7. 产物（每折）

```
metrics/nested/held_X/
├── inner_rounds.json          # 3 轮的来源、样本数、聚类数
├── inner_oof_predictions.npz  # 该折专属 inner OOF（去重后）
├── frozen_thresholds.json     # 网格、选定值、objective、q25_A、q25_B
├── calibration.json           # 系数 a、正则、内层 ECE
├── conflict_weights.json      # w1..w3、λ、τ_c
├── refit_hashes.json          # 方案 B 重拟合后各组件 SHA256
└── OUTER_EVAL.json            # 外层一次性评测（不可覆盖）
```

---

## 8. 审计钩子

| 检查 | 判据 |
|---|---|
| 阈值来源 | `frozen_thresholds.json` 中只出现内层 source |
| `q25` 独立计算 | `q25_A` 与 `q25_B` **各自独立计算**，均有 `query_id_set_sha256` 与 `hash_of_sorted_pairs` |
| `q25` 子集隔离 | `n_intersection == 0`（两子集 `query_id` 不相交）；**不要求 `q25_A` 与 `q25_B` 数值不等** |
| 每折独立 | 四折的 inner OOF 文件互不共享 query_id 集合（除来源重叠的合法情况外，须说明） |
| 方案 B | `refit_hashes.json` 的时间戳晚于 `frozen_thresholds.json` |
| 独立计数 | `len(unique query_id) >= 2000` / 折 |
| 一次性 | `OUTER_EVAL.json` 的 `revisions` 为空 |
| 泄漏 | `held` 的 query_id 不出现在任何内层 train/val |
