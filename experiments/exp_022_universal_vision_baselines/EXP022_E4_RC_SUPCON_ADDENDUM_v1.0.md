# EXP022 E4 · RC-SupCon 附录（v1.0 / prep）

> 状态：**prototype / prep**（纯 CPU，零 GPU）。本附录锁定 `e4_psrg_rc_supcon` 臂的**唯一新增数学**：
> Stream B 辅助损失从等权 `SupCon`（冻结的 `exp022_optionb_runner.l_supcon()`）换成
> **RC-SupCon（Reliability-Calibrated SupCon，双层可靠性归一化）**。
> 冻结文件**零改动**：RC 实现在新模块 `exp022_e4_rc_supcon.py`，
> `OB.l_supcon()` 原样保留并继续服务于 `e4_*_supcon` 三臂。

## 1. 动机：等权 SupCon 的"对齐偏差"

标准 SupCon（`OB.l_supcon`）对**所有**合法 Anchor 等权平均：

```
L = (1/|A|) Σ_{i∈A} ( − Σ_{p∈P(i)} (1/|P(i)|) · log softmax_{P∪N}(sim_ip) )
```

在跨载体 source-LOCO 场景下，Anchor 的**结构支撑度**并不相同：若某 Anchor 的 patch 上边缘证据
稀疏、或几乎被邻域"抹平"（φ 小、甚至 φ ≈ m），它的正样本对在像素层几乎没有共享证据，属于
**弱对齐**；等权平均会把这些弱对齐样本与强对齐样本等量计入，使梯度被大量弱对齐样本摊薄
（本文档称之为 **常量退化的对齐偏差**：把结构可信度不同的样本当成同质样本处理）。
反过来，**硬筛**（只保留高可信度样本）会引入选择偏差并缩小有效批量。
RC-SupCon 用**软归一化权重**折中：权重只改"计入多少"，不改"对齐几何"。

## 2. 可靠性代理：Structure-Support Reliability Proxy

对 Stream B 的每个样本（`q_b = q[na:]`，Stream A 的 BS 主损失**完全不变**）：

```
q_i = Σ_j w_ij · (φ_j − η_j) = Σ_j w_ij · min(φ_j, m_j)          ∈ [0, 1)
ρ_i = ε_q + (1 − ε_q) · sg(q_i),     sg = stop-gradient,  ε_q = 0.1
```

- `w = Softmax(r/τ_p)` 为 PSRG 汇聚权重；`φ` 为像素边缘先验；`η = max(0, φ − m)` 为孤立惩罚；
- 恒等式 `φ − η = min(φ, m)`（RC-01 逐点核验）：孤立单元只保留局部支撑 `m`，非孤立单元保留 `φ`；
  因此 `q` 度量的是「**有局部结构支撑的边缘证据**总量」，而不是"边缘强度总和"；
- 数值性质：`φ < 1`、`Σ_j w_j = 1`、各项非负 ⇒ `q ∈ [0,1)` 且有限（RC-02）；
  `ρ ∈ [ε_q, 1]` 恒正，保证归一化分母非零；
- **stop-grad**：可靠性只作权重，不接收梯度（RC-04：`q` 分支梯度被阻断，
  PSRG/Metric 的梯度照常回传），避免"为了降权而压低自身证据"的退化博弈。

## 3. 双层归一化

```
正样本层：π_ip = sqrt(ρ_p) / Σ_{k∈P(i)} sqrt(ρ_k)          # 低 ρ 正样本降权（RC-06）
Anchor 层：κ_i  = ρ_i / Σ_{j∈A} ρ_j                        # 低 ρ Anchor 降权（RC-05/07）
损失：    L_rc = Σ_{i∈A} κ_i · ( − Σ_{p∈P(i)} π_ip · log softmax_{P∪N}(sim_ip) )
```

冻结掩码与 `l_supcon` **完全一致**（同 Group 永远排除，RC-09）：

```
pos = (y_i = y_j) ∧ (g_i ≠ g_j) ∧ (i ≠ j)
neg = (y_i ≠ y_j) ∧ (g_i ≠ g_j) ∧ (i ≠ j)
valid = pos ∨ neg
```

无合法正样本的 Anchor：`κ_i = 0` ⇒ 该项贡献 **可微 0**（返回仍可 `backward()`，RC-08）。

派生量（写入 diag，均为有限 float）：

```
ESS_anchor = (Σ_{i∈A} ρ_i)² / Σ_{i∈A} ρ_i²,     ESS_anchor/|A| ∈ (0,1]
```

`anchor_weight=False` / `positive_weight=False` 可分别退化为等权（消融）。

## 4. 退化性与等价性（可核验）

| 条件 | 结论 | 测试 |
|---|---|---|
| `q` 为常量 | `ρ` 恒定 ⇒ `π = 1/|P(i)|`、`κ = 1/|A|` ⇒ **与冻结 `OB.l_supcon()` 等价**（损失与梯度） | RC-03 |
| 常量像素输入 | `φ = η = 0` ⇒ `q = 0` ⇒ 权重退化为"最低但均匀"，非 NaN/Inf | RC-02 |
| 全部样本同组 | `pos = neg = ∅` ⇒ 可微 0 | RC-08/09 |
| 单正样本 | `π = 1`（正样本层无效），**Anchor 层仍生效** | RC-07 |
| 无像素分支（PSRG→SimpleAttn） | RC 仍可用（`q` 只由 `φ−η` 决定；SimpleAttn 无 `φ` ⇒ 该臂不接 RC） | — |

## 5. 运行矩阵（288 runs）

`e4_psrg_rc_supcon` 与其它臂同规模：**36 Inner（4 折 × 3 种子 × 3 轮 × 1 继承超参）+ 12 Outer
（4 折 × 3 种子）= 48 runs**。E4 总计 6 臂 × 48 = **288 runs**
（核心 5 臂 240 + Edge-only 48；Inner 216 + Outer 72）。

- **参数量**：RC 是**损失权重口径**，不新增任何可训练参数；PSRG 汇聚头仍 **771**
  （`u(768) + θ_a(1) + θ_c(1) + θ_α(1)`，RC-11）；
- **命名空间**：与其它 E4 臂一致 `runs_e4/`、`runs_e4_smoke/`（与 `runs_optionb*` 物理隔离）；
- **配对基准**：`e4_psrg_rc_supcon` ↔ Option B 的 `e3_supcon`（同 fold、同 seed），
  同时与 `e4_psrg_supcon`（等权 SupCon）构成**同汇聚头、仅损失权重不同**的干净对照。

## 6. A+ 边界

- **继承**：`lr_head`、`tau` 继承 Option B 的 `selection.json`（映射见 config `inherit_map`）；
- **独立**：epoch 选择（3-round Inner 曲线）与可靠性权重（`ε_q`、双层开关）**完全独立**；
- **禁止**：E4 的选参/权重不得反向影响 Option B 的选参产物；`selection.json` 只读。

## 7. 统计口径（与主规格一致）

Head/Medium/Tail 三桶冻结（`stage1_v2.frozen_buckets`）；来源覆盖度按**当前 Outer Train**统计；
`Single-source ∩ Tail` 单独报告；Unseen 单独报告；**Group-Cluster 配对 Bootstrap B=10000**
（cluster = `qgrp`）+ **Holm** 校正 family = 全部 `(arm × bucket)`；`Δmacro-F1` **逐种子独立**计算，
**禁止跨种子拼接**。

## 8. 验收（本 prep 轮）

- `test_exp022_e4_cpu.py`：原 14 项 + **RC-01..RC-12** = **26/26 PASS**；
- `--stage dry-run`：**288 runs**、不变量全 PASS（含 `rc_arm_locked`、`stats_10000_group_cluster_holm`）；
- 所有 JSON 落盘 `allow_nan=False`；SimpleAttn 的 `a/c` 为 `null`；
- 冻结文件（`exp022_optionb_runner.py` / `exp022_runner.py` / `exp022_pixel_augment.py` /
  `exp022_optionb_config.json`）**零修改**，`OB.l_supcon()` 原样保留。
