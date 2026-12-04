# 嵌套验证协议（Nested Source-LOSO Validation）

> 适用：`exp_017_agent` v3。**纯规格文档**，本轮不执行任何训练/阈值搜索。
> 目标：保证**任何**用到外层留出来源的数据（阈值、Prompt、校准系数、可学习组件）都在内层产生。

---

## 0. 为什么必须嵌套

外层 4 折 Source-LOSO 中，"留出来源"是评测对象。但 Agent 需要：

- 动作阈值 `τ_hi, τ_lo, δ, τ_c`
- 校准系数 `a`
- 冲突权重 `w`
- Prompt 版本
- 可学习组件（3×3 增强器、8 维证据 MLP、标准化参数、评分/校准头）

**若这些直接在外层 OOF 上拟合，或复用 exp_012 的外层 A1 预测做内层调参，则外层评测被污染。**

> **P0-6 硬规则**：**禁止复用现有外层 CV-A1 的 OOF 预测做内层策略调参**。
> 外层 A1 模型在训练时可能已见过内层验证来源的数据（外层折的训练集 = 其余 3 源），
> 用它来选阈值 = 让内层验证信息"经由 A1 模型"泄漏进外层评测。

---

## 1. 三层结构

```
第 0 层：全量 OOF 查询集 Q = {q | 9,331 条, 118 类, 4 折}
│
├─ 外层折 held ∈ {X, G, H, L}          ← 只用于**最终一次性评测**
│   内层开发池 D_held = Q \ {fold == held}   （3 个来源）
│   │
│   └─ 内层 3 轮 Source-LOSO：
│        round 1: train={G,H}  val={L}
│        round 2: train={H,L}  val={G}
│        round 3: train={L,G}  val={H}
│        （对 held=X 而言）
│   │
│   └─ 内层 OOF = round1 ∪ round2 ∪ round3 的验证预测（按 query_id 去重）
│        → 用于确定：阈值、校准、权重、Prompt、可学习组件
│
└─ held 折：仅在**全部超参冻结后**评测一次
```

**每折对应的内层轮次**（共 4×3 = 12 次内层训练轮）：

| 外层 held | 内层开发池 | 内层 3 轮 (train / val) |
|---|---|---|
| X | G, H, L | (G,H)/L · (H,L)/G · (L,G)/H |
| G | X, H, L | (X,H)/L · (H,L)/X · (L,X)/H |
| H | X, G, L | (X,G)/L · (G,L)/X · (L,X)/G |
| L | X, G, H | (X,G)/H · (G,H)/X · (H,X)/G |

---

## 2. 内层重训的可学习组件（P0-8）

**每一轮内层训练必须从零重训以下全部组件**，不得复用外层已训练的权重：

| 组件 | 训练数据 | 说明 |
|---|---|---|
| 标准化参数（均值/方差） | **仅该轮的 2 个 train 来源** | 逐维、逐折独立 |
| 3×3 深度可分离增强器 | 仅该轮 train 来源 | 配置与 exp_012 一致（400 步、lr 1e-3、α 先 warmup 80 步） |
| 8 维证据 MLP（CV-A1 的聚合器） | 仅该轮 train 来源的查询 | Linear(8→32)-GELU-Linear(32→1)，400 epoch、Adam lr 0.02 |
| 评分/校准组件 | 该轮 train 的预测 + val 的**不参与**拟合 | 校准系数只在 train 上拟合，val 仅用于**选择**超参（如正则强度） |
| 冲突权重 `w` | 该轮 train | 3 参数线性模型 + L2（见 §5） |

> **禁止**：任何组件在 val 来源上拟合参数（选择超参可以，拟合参数不行）。

---

## 3. 阈值的确定（内层 OOF）

### 3.1 冻结候选网格（预先登记，不得事后扩张）

| 阈值 | 网格 | 含义 |
|---|---|---|
| `τ_hi` | {0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90} | 高置信 → `COMMIT` |
| `τ_lo` | {0.30, 0.35, 0.40, 0.45, 0.50} | 低置信 → `ABSTAIN`（要求 `τ_lo < τ_hi`） |
| `δ` | A1 margin 的**内层经验分位数** {q10, q20, q30, q40, q50} | margin 下限 |
| `τ_c` | 冲突分的**内层经验分位数** {q50, q60, q70, q80, q90} | `ACT-VERIFY` 触发/升级线 |

> **P0-8**：`δ` 与 `τ_c` **必须用内层分位数冻结**（不用绝对值），避免不同来源的分数尺度差异导致阈值失效。

### 3.2 选择准则（预登记，单一准则）

在所有 (τ_hi, τ_lo, δ) 组合上，按内层 OOF 计算：

```
objective = SelectiveAccuracy(90% coverage) − 0.01 × ActivationRate(ACT-VERIFY)
```

取 objective 最大者；**并列时取更保守的组合**（更大的 τ_hi、更小的 τ_lo、更大的 δ）。

- 若最优解落在网格边界 → 记录并**停止该折**，报告"阈值不可识别"，不得扩张网格重跑。
- 一旦选定，写入 `frozen_thresholds.json`（含网格、选定值、内层 objective），**外层不得再改**。

---

## 4. Pilot 规模与独立性（P0-6 / P0-8）

| 要求 | 值 |
|---|---|
| 内层 Pilot 最少独立查询 | **≥ 2,000**（按 `query_id` 去重后计数） |
| 重复计数禁令 | 同一 `query_id` 出现在多轮内层验证中时，**只计一次**（取首次出现的预测） |
| 聚类 | 按 `group_id` 聚类做 bootstrap；报告 `n_clusters` |
| 每折最小样本 | L 折仅 888 查询 → 内层若涉及 L，需在报告中标注**低功效** |

---

## 5. 冲突模型（P0-9，首版限定）

`ACT-VERIFY` 首版**只接受 `LOCAL_MATCH` 类型的证据对**（同一候选的两张不同支持样本，或同一支持样本的两次不同裁剪），三路冲突：

```
d_ch = 1 − cos( mean_patch_vec(e1.patch_pairs), mean_patch_vec(e2.patch_pairs) )   # 通道级
d_rk = |rank_{e1}(c) − rank_{e2}(c)| / (K−1)                                       # 排名级（K=5）
d_sc = |z(e1.scalar) − z(e2.scalar)|                                               # 分数级（候选内 z）
conflict = w1·d_ch + w2·d_rk + w3·d_sc
```

- `w` 由**内层 train** 用 **L2 正则线性最小二乘**拟合（3 参数，正则强度 ∈ {1e-4, 1e-3, 1e-2} 由内层 val 选择）；
- `conflict > τ_c` → 强制再取证或转 `ABSTAIN`；
- **首版禁止**引入 `PROTOTYPE` 或跨候选证据对（留给后续版本，避免范围蔓延）。

---

## 6. 终态与指标口径（P0-8 / P0-10）

| 终态 | 输出 | 在全量指标中 | 在 Coverage 中 |
|---|---|---|---|
| `COMMIT` | 类别 | 正常计分 | ✅ 计入 |
| `FALLBACK_CV` | **原 A1 判断** | 正常计分（视为**保留**了 A1 的判断） | ✅ 计入 |
| `ABSTAIN` | **不输出类别** | **计为未正确分类（错误）**；同时视为**未保留** A1 的正确判断 | ❌ 不计入 |

**定义（规范）**

```
Coverage            = ( #COMMIT + #FALLBACK_CV ) / N
Selective Accuracy  = 正确数 / ( #COMMIT + #FALLBACK_CV )
Selective Risk      = 1 − Selective Accuracy
Abstention Rate     = #ABSTAIN / N
Fallback Rate       = #FALLBACK_CV / N
Full Macro-F1       = 在全部 N 上计算（ABSTAIN 一律计错）
```

**仿射一致**：
- 若 `ABSTAIN` 的样本原本 A1 判断正确 → 记为 **Damage**（未保留）；
- 若原本 A1 判断错误 → 记为**中性**（既未纠错也未破坏），但仍在 Full Macro-F1 中**计错**。

---

## 7. 输出产物（每折一份，只读）

```
experiments/exp_017_agent/metrics/nested/
├── held_X/
│   ├── inner_rounds.json        # 3 轮的训练/验证来源、样本数、聚类数
│   ├── inner_oof_predictions.npz# 内层 OOF 预测（去重后）
│   ├── frozen_thresholds.json   # 网格、选定值、objective
│   ├── calibration.json         # 系数 a、正则强度、ECE（内层）
│   ├── conflict_weights.json    # w1..w3、正则强度
│   ├── model_hashes.json        # 4 个组件的 SHA256
│   └── OUTER_EVAL.json          # 外层一次性评测结果（只写一次）
├── held_G/ … held_H/ … held_L/ …
└── summary.json
```

> **`OUTER_EVAL.json` 一旦写入即不可变**；任何后续修改必须在文件内追加 `"revisions"` 数组并说明原因，不得覆盖原值。

---

## 8. 审计钩子

| 检查 | 判据 |
|---|---|
| 阈值来源 | `frozen_thresholds.json` 中只出现内层 source |
| 组件哈希 | 外层使用的模型哈希 == 内层冻结时的哈希 |
| 泄漏 | 外层 held 的 query_id 不出现在任何内层 train/val 中 |
| 独立计数 | `len(unique query_id in inner_oof) >= 2000` |
| 一次性评测 | `OUTER_EVAL.json` 的 `revisions` 为空 |
