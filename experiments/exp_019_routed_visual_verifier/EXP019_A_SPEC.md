# EXP019-A 规格书 —— 安全接受式残差验证器（Nested LOCO 严格协议）

> 状态：**规格冻结候选**（v1.0）｜撰写于 2026-12-07，**纯 CPU**，未启动任何 GPU 训练，
> 未集成 223/231/256 行相关改动（见 §12 代码审计）。
> 上游：`exp_017`（`5133a05`）、`exp_018` Phase1（`6db80b9`）、`exp_019` Track1/2（`629f48c`）全部零改动。
> 本文件只定义**下一轮**（EXP019-A）的协议、判据与证据链映射，不含任何实跑结果。

---

## 0. 一页纸摘要

| 项 | 结论 |
|---|---|
| 目标 | 在 **CV-A1（0.7994 / F1 0.7945）** 之上，用「残差验证器 + 安全接受」取得**统计显著**的 Macro-F1 增益 |
| 硬门槛 | 全集 9,331 上 **Macro-F1 配对 group-cluster bootstrap 95% CI 下界 > 0**（不是 Rescue>Damage） |
| 协议 | **外层 4 折 Source-LOCO × 内层 3 轮 Source-LOCO**，外层留出折只做**一次**冻结评价 |
| 安全阈值 | 只由内层 OOF 确定；外层零参与 |
| 若失败 | 按 §10 判据**如实记录并停止**，不得调参重跑到"过线"为止 |

---

## 1. 任务与数据

| 项 | 值 |
|---|---|
| 数据集 | 真实 dev OOF **9,331** 题，118 类，4 个来源（载体）分层 |
| 来源与样本量 | **X 2,728** ／ **G 2,426** ／ **H 3,289** ／ **L 888** |
| 类别分组 | **8,637** 个 group-cluster（min 1 / median 1 / max 24 题） |
| 候选集 | `C3 Top-5`（`eval_exp012.py` 构造；CV-A1 只在其中重排） |
| CV-A1 Top-5 Recall | 全集 **0.8874**（= 候选集上限） |
| 每组支撑 | 每类每折 **5** 张，group-disjoint（`folds_5shot_cache.json` 的 `sup`） |
| 封存区 | `val_agent` / `HUST-OBC Y` / `test_frozen` **零访问** |

### 1.1 基线（固定，不得在本轮重算或调参）

| 系统 | Top-1 | Macro-F1 | Tail-F1¹ |
|---|---:|---:|---:|
| C3 | 0.7161 | 0.7133 | — |
| **CV-A1** | **0.7994** | **0.7945** | **0.7634** |

¹ Tail-F1 = 按类频次取**最低 25%** 的 30 个类（freq ≤ 49）上的 macro-F1。

### 1.2 各来源的 CV-A1 现状（判据 §10 的"独立增益"基准）

| 来源 | n | CV-A1 Top-1 | 错误数 | Top-5 Recall | **可救回错误数** |
|---|---:|---:|---:|---:|---:|
| X | 2,728 | 0.7632 | 646 | 0.8636 | **274** |
| G | 2,426 | 0.8236 | 428 | 0.8994 | **184** |
| H | 3,289 | 0.8410 | 523 | 0.9203 | **261** |
| L | 888 | 0.6903 | 275 | 0.8052 | **102** |
| 合计 | 9,331 | 0.7994 | 1,872 | 0.8874 | **821** |

> **关键约束**：可救回上限 821 题 = **+8.80 pp**（0.7994 → 0.8874）。
> 任何超过该上限的声明都是不可能的，规格中一律以 0.8874 为**绝对天花板**。

---

## 2. 记号

| 记号 | 含义 |
|---|---|
| $S$ | 来源集合 $\{X,G,H,L\}$ |
| $s_{\text{out}}$ | 外层留出来源（1 个） |
| $D_{\text{dev}} = S \setminus \{s_{\text{out}}\}$ | 开发池（3 个来源） |
| $\mathcal{M}(s)$ | 用来源 $s$ 的样本组成的一折 |
| $f_{\text{CV}}$ | 冻结的 CV-A1 打分函数（**本轮不再训练**） |
| $v_\theta$ | 残差验证器（待训） |
| $\alpha$ | 残差融合系数（**仅内层确定**） |
| $\tau_{\text{safe}}$ | 安全接受阈值（**仅内层确定**） |
| $r$ | 路由比例（仅对最难的 $r$ 比例样本启用验证器） |

---

## 3. 为什么必须做嵌套（失败教训）

`exp_019` Track1 直接在外层折上选 $\alpha$（内层只用了 3 个来源中的留一折），
导致报告口径与实际拟合口径一致但**外层统计不足**：Δ = +0.09 pp，95% CI **[−0.19, +0.36]** 跨 0。

本规格的强制改动：
1. $\alpha$、$\tau_{\text{safe}}$、$r$ 全部在**内层 OOF** 上选，且内层 OOF 必须由**三轮内层 Source-LOCO**产生（§5）；
2. 外层只做**一次** `predict`，不许再回头调任何超参；
3. 判据从"点估计为正"改为"**配对 bootstrap CI 下界 > 0**"（§10）。

---

## 4. 安全接受机制（Safety Acceptance）

### 4.1 定义

验证器对每题输出 $(\Delta s, c)$：残差修正向量 $\Delta s \in \mathbb{R}^5$ 与置信度 $c \in [0,1]$。

```
s_final = s_CV + α · Δs
î_new   = argmax_k s_final[k]
î_CV    = argmax_k s_CV[k]

接受规则（三条件同时满足才改写原预测）：
  (a) î_new ≠ î_CV
  (b) s_final[î_new] − s_final[î_CV] ≥ τ_margin     ← 残差必须"足够大"
  (c) c ≥ τ_conf                                    ← 验证器自评置信度足够
否则 保持 î_CV 不变（安全拒绝修改）
```

**三个阈值（$\tau_{\text{margin}}, \tau_{\text{conf}}, \alpha$）只由内层 OOF 网格搜索确定**，
网格在 §4.4 预先固定，不允许按外层结果增删。

### 4.2 三路反事实统计表（必须逐折报告）

对每个外层折 $s_{\text{out}}$，把测试样本按 **CV-A1 原本对/错** 分成两路，加第三路"安全拒绝"：

| 路 | 定义 | 统计量 | 期望方向 |
|---|---|---|---|
| **A. Preservation** | CV-A1 原本**正确**的样本 | $\text{Preservation} = 1 - \dfrac{\#\{î_{\text{CV}}=y,\ \hat{y}_{\text{final}} \ne y\}}{\#\{î_{\text{CV}}=y\}}$ | 越接近 1 越好 |
| **B. Rescue** | CV-A1 原本**错误**的样本 | $\text{RescueRate} = \dfrac{\#\{î_{\text{CV}} \ne y,\ \hat{y}_{\text{final}} = y\}}{\#\{î_{\text{CV}} \ne y\}}$ | 越大越好 |
| **C. Safe-Reject** | 触发安全拒绝（$a \land \lnot(b \land c)$）的样本 | $\text{RejectRate} = \dfrac{\#\{\text{rejected}\}}{n}$，并拆分 CV-A1 对/错两条 | 拒绝应**偏向**原本会改错的样本 |

**必须给出三路的 2×2 混淆**（改 / 不改 × 原本对 / 原本错），否则无法验证"安全"：

|  | 原本正确 (n) | 原本错误 (n) |
|---|---:|---:|
| **改了** | Damaged | Rescue |
| **没改** | Preserved | Missed（可救未救） |

恒等式（用于自检，必须成立）：
$$\text{Damage} = \#\{î_{CV}=y\} \times (1-\text{Preservation}),\quad
\text{Rescue} = \#\{î_{CV}\ne y\}\times \text{RescueRate},\quad
\text{Net} = \text{Rescue} - \text{Damage}$$

### 4.3 泄漏防线（写死）

| 量 | 确定数据 | 外层参与 |
|---|---|---|
| $\alpha$ | 内层 OOF | ❌ 零参与 |
| $\tau_{\text{margin}}, \tau_{\text{conf}}$ | 内层 OOF | ❌ 零参与 |
| $r$（路由比例） | 内层 OOF | ❌ 零参与 |
| 标准化均值/方差 | 内层训练部分 | ❌ 零参与 |
| 验证器权重 $\theta$ | 内层训练部分 | ❌ 零参与 |
| 外层评价 | — | ✅ **只执行一次** |

**违规即作废**：若任何超参在看过外层结果后被修改，该折结果作废并在报告中标注 `VIOLATION`。

### 4.4 固定的搜索网格（预先注册，不得扩容）

| 超参 | 网格 |
|---|---|
| $\alpha$ | {0.1, 0.2, 0.3, 0.5, 1.0} |
| $\tau_{\text{margin}}$ | {0.0, 0.05, 0.1, 0.2, 0.3}（对 `s_final` 的 z 分数尺度） |
| $\tau_{\text{conf}}$ | {0.0, 0.3, 0.5, 0.7} |
| $r$ | {0.10, 0.15, 0.20, 0.30, 1.00} |

选择准则（**只在内层**）：最大化内层 Net Rescue，且满足内层 Preservation ≥ 0.95
（若不满足则退化为"不修改"，即 $\alpha=0$，如实记录）。

---

## 5. 内层三轮 Source-LOCO（核心）

### 5.1 目的

在外层留出来源**完全不可见**的前提下，为开发池 $D_{\text{dev}}$（3 个来源）生成
**无泄漏的 CV-A1 风格 OOF 预测**与验证器 OOF 预测，用于选阈值。

> **为什么不能直接用现成的 CV-A1 OOF**：现有 `cva1_margin.npz` 的 CV-A1 是**在 4 折上训练的**，
> 其 $D_{\text{dev}}$ 部分的预测包含了外层折的信息（因为其中一个模型训练时用过外层数据）。
> 用它选阈值 = **阈值泄漏**。必须重训。

### 5.2 协议（对每个外层折 $s_{\text{out}}$ 各执行一次）

设 $D_{\text{dev}} = \{A,B,C\}$（3 个来源）。

```
外层留出：s_out
开发池：  D_dev = {A, B, C}

内层第 1 轮：留出 A → 用 {B, C} 训练 CV-A1' 与验证器 → 预测 A
内层第 2 轮：留出 B → 用 {A, C} 训练 CV-A1' 与验证器 → 预测 B
内层第 3 轮：留出 C → 用 {A, B} 训练 CV-A1' 与验证器 → 预测 C

拼起来 = D_dev 的"内层 OOF"（n = |A|+|B|+|C|，零泄漏）
在其上：选 α / τ_margin / τ_conf / r（§4.4 网格）
```

### 5.3 数据流表（外层 = X 为例）

| 集合 | 组成 | n | 用途 |
|---|---|---:|---|
| 外层测试 | $X$ | **2,728** | 冻结评价，**只跑一次** |
| 开发池 | $G + H + L$ | **6,603** | 内层一切 |
| ├ 内层第 1 轮 train | $H + L$ | 4,177 | 训 CV-A1' + 验证器 |
| ├ 内层第 1 轮 val | $G$ | 2,426 | 产 OOF 预测 |
| ├ 内层第 2 轮 train | $G + L$ | 3,314 | 同上 |
| ├ 内层第 2 轮 val | $H$ | 3,289 | 产 OOF 预测 |
| ├ 内层第 3 轮 train | $G + H$ | 5,715 | 同上 |
| └ 内层第 3 轮 val | $L$ | 888 | 产 OOF 预测 |
| **内层 OOF 合计** | $G+H+L$ | **6,603** | 选超参 |

### 5.4 四个外层折的规模一览

| 外层留出 | 外层 n | 开发池 | 内层三轮 val 规模 |
|---|---:|---:|---|
| **X** | 2,728 | 6,603（G 2426 / H 3289 / L 888） | 2426 / 3289 / 888 |
| **G** | 2,426 | 6,905（X 2728 / H 3289 / L 888） | 2728 / 3289 / 888 |
| **H** | 3,289 | 6,042（X 2728 / G 2426 / L 888） | 2728 / 2426 / 888 |
| **L** | 888 | 8,443（X 2728 / G 2426 / H 3289） | 2728 / 2426 / 3289 |

### 5.5 计算成本（已实测，可行）

| 项 | 单轮耗时 | 4 外层 × 3 内层 | 说明 |
|---|---:|---:|---|
| DINOv2 patch 特征（已缓存） | 0 | 0 | `dinov2_patches.npy` 复用 |
| 墨水/几何特征 | ~12 min | **一次性** | `features_v1.npz` 已缓存，**零重算** |
| CV-A1' 重训（MLP，4 折结构） | ~1.5 min | 18 次 ≈ **27 min** | CPU 可跑 |
| 验证器训练（5 token Transformer） | ~40 s | 18 次 ≈ **12 min** | GPU 可选，CPU 亦可行 |
| 外层冻结评价 | ~20 s | 4 次 | — |
| **合计** | — | **≈ 45–60 min** | 远低于上次 4 折的 80 min |

---

## 6. 嵌套 LOCO 的完整伪代码

```python
for s_out in [X, G, H, L]:
    D_dev = [s for s in [X,G,H,L] if s != s_out]

    # ---------- 内层三轮 Source-LOCO ----------
    oof = []
    for s_in in D_dev:
        train_src = [s for s in D_dev if s != s_in]
        cv_model = fit_cv_a1(train_src)            # 重训 CV-A1'，只用 train_src
        verifier = fit_verifier(train_src)         # 只用 train_src
        d = {
            "cv_score": cv_model.score(M[s_in]),   # (n, 5)
            "ds":       verifier.predict(M[s_in]), # (n, 5)
            "y":        Y[s_in], "fold": s_in,
        }
        oof.append(d)
    oof = concat(oof)                              # 6,603 行，零泄漏

    # ---------- 内层选超参（§4.4 网格） ----------
    alpha, tau_m, tau_c, r = grid_search(oof)      # 目标：Net Rescue↑，Preservation≥0.95

    # ---------- 外层：训练一次、评价一次 ----------
    cv_model = fit_cv_a1(D_dev)
    verifier = fit_verifier(D_dev)
    pred_final = safe_accept(cv_model.score(M[s_out]),
                             verifier.predict(M[s_out]),
                             alpha, tau_m, tau_c, r)
    report(s_out, pred_final, Y[s_out])            # 只此一次
```

**严禁**：外层 `report` 之后再回到 `grid_search`；若发生，整份结果作废。

---

## 7. 特征与模型（沿用 Track1，不新增复杂度）

### 7.1 每个 (query, candidate) 的 7 维几何特征（墨水掩码）

1. `masked_r_free`：双向 Chamfer（仅含墨 patch）
2. `mnn_n`：互近邻匹配数
3. `mnn_mean` / `mnn_max`：匹配相似度均值 / 最大
4. `disp_std`：匹配对坐标差的标准差（局部刚性畸变）
5. `q_ink_cov` / `s_ink_cov`：双向笔画覆盖率（区分"多一笔/少一笔"）

### 7.2 基础分数（4 维）

`c3_prob`、`c3_logit`、`cva1_score`、`cva1_margin`（均为内层模型产出，非历史缓存）

### 7.3 网络（5 token 跨候选）

`Linear(d→64) → 2×TransformerEncoderLayer(d=64, heads=4, dropout=0.3) → Linear(64→1)`
损失：`listwise CE + 难例加权`；输出残差 $Δs$ 与置信度 $c$（由 softmax 熵导出）。

---

## 8. 评测指标（全集 + 分来源 + 分难例）

| 指标 | 定义 |
|---|---|
| Top-1 | 全集 / 每来源 |
| **Macro-F1** | 118 类宏平均（**主判据**） |
| **Tail-F1** | 最低 25% 频次的 30 类宏平均 |
| Rescue / Damage / Net | 按 §4.2 的 2×2 定义 |
| **配对 Group-Cluster Bootstrap 95% CI** | 见 §9 |
| AURC / Risk–Coverage | 难例集，按 `c` 排序 |
| 单题延迟 | (i) 有缓存（特征复用）(ii) 无缓存（含特征提取）(iii) 端到端 |

---

## 9. 统计检验（必须执行）

**配对 Group-Cluster Bootstrap**（9,331 题 / 8,637 个 cluster）：

```
for b in 1..10000:
    以 group_id 为单位有放回重采样 8,637 个 cluster → 得索引 I_b
    Δ_b^F1  = MacroF1(final[I_b], y[I_b]) − MacroF1(cv_a1[I_b], y[I_b])
    Δ_b^Acc = Acc(final[I_b]) − Acc(cv_a1[I_b])
报告 Δ^F1 与 Δ^Acc 的 2.5% / 97.5% 分位
```

**同时报告**：每来源独立 Δ（4 个数）与"4 折全部为正"的计数（一致性检验）。

---

## 10. 失败判据与停止条件（M0 成功判据）

### 10.1 必须报告的全部量（缺一即不完整）

| # | 量 | 口径 |
|---|---|---|
| 1 | Top-1 | 全集 |
| 2 | **Macro-F1** | 全集（**主指标**） |
| 3 | Tail-F1 | 最低 25% 频次 30 类 |
| 4 | Rescue | 全集 |
| 5 | Damage | 全集 |
| 6 | Net Rescue = Rescue − Damage | 全集 |
| 7 | **配对 Group-Cluster Bootstrap 95% CI** | Macro-F1 与 Top-1 各一份 |
| 8 | 四个来源独立增益 | X / G / H / L 各自 ΔMacro-F1 与 ΔTop-1 |
| 9 | 三路反事实 | Preservation / RescueRate / RejectRate（§4.2） |

### 10.2 硬过关门槛（M0）

> **M0 PASS** 当且仅当：
> 1. 全集 **Macro-F1 配对 bootstrap 95% CI 下界 > 0**（`ΔF1_lower > 0`）；**且**
> 2. 全集 Top-1 不显著下降（`ΔAcc_lower > −0.5 pp`）；**且**
> 3. 四个来源中**至少 3 个** ΔMacro-F1 > 0。

**明确禁止**的过关方式：

| 禁止 | 原因 |
|---|---|
| ❌ 只用 `Rescue > Damage` 判胜 | 忽略样本量与类别不均衡；`exp_019` Track1 正是 Rescue 83 > Damage 75 却不显著 |
| ❌ 只在难例子集上报正增益 | §10.2 要求**全集**；难例子集只能作为副表 |
| ❌ 用点估计代替 CI | 单点 +0.09 pp 已在 CI [−0.19, +0.36] 内 |
| ❌ 挑最好的 α / 路由比例报 | 超参由内层定，外层只评一次 |

### 10.3 停止条件

| 触发 | 动作 |
|---|---|
| 内层网格全部使 Preservation < 0.95 | 退化 $\alpha=0$，报告"安全机制无法在保真前提下改写"，**停止** |
| 外层 ΔF1 CI 下界 ≤ 0 | 判定 **M0 FAIL**，如实记录，**不得**再调参重跑 |
| 四个来源中 ≥2 个为负 | 判定**跨来源不稳定**，即使全集为正也不得称"稳定增益" |
| 任意外层折出现 `VIOLATION`（§4.3） | 该折作废，整体标记不可用于论文主表 |

---

## 11. 六问证据链映射表（论文）

| 问题 | 数据来源 | 论文位置 | 具体表格/图 | 预期判据 |
|---|---|---|---|---|
| **Q1**：CV-A1 的错误是否集中在**可识别的难例区域**？ | `cva1_margin.npz` + §1.2 | 主表前导 | **图 1**：margin 分位 vs 错误率曲线；**表 1**：10/15/20/30% 难例的路由精度（0.648/0.624/0.585/0.509） | 难例集错误率 ≥ 2× 基础错误率 |
| **Q2**：局部 Query–Support 差异是否提供**额外信息**？ | Track1 的 7 维几何特征 | 消融表 | **表 2**：单特征 AUC / 与 CV-A1 margin 的偏相关；`w/o Ink-Mask` 对照 | 至少 2 个特征在控制 margin 后仍有增量 |
| **Q3**：残差验证器能否**纠正**原模型错误？ | §4.2 的 Rescue 路 | 主表 | **主表**：Rescue / RescueRate；`no_residual` 消融（已测 0.8009） | RescueRate 显著 > 0 且 Net > 0 |
| **Q4**：安全接受能否**减少对原本正确预测的破坏**？ | §4.2 的 Preservation 路 | 主表 + 消融 | **表 3**：2×2 反事实表；`w/o Safe-Accept`（$\tau=0$）对照 | Preservation ≥ 0.95 且 Damage 显著低于无安全机制 |
| **Q5**：收益能否**跨 X/G/H/L 稳定**？ | §10.1 第 8 项 | 主表 | **表 4**：四来源独立 Δ 与 CI；一致性计数（≥3/4 为正） | 至少 3/4 来源为正 |
| **Q6**：相比 **1.65 ms** 的 CV-A1，成本是否值得？ | 延迟测量三口径 | **效率图** | **图 2**：ΔF1 vs 单题延迟（含/不含缓存/端到端）；CU 换算（1 CU = 1.6471 ms） | 增益/CU 优于 MLLM 路线（~725 CU/题 vs 本方法 ~48 CU/题） |

### 11.1 主表 / 消融表 / 效率图的最终形态

**主表（Table 1）**

| 系统 | Top-1 | Macro-F1 | Tail-F1 | ΔF1 [CI] | Rescue | Damage | Net | ms/题 |
|---|---|---|---|---|---|---|---|---|

行：C3 / CV-A1 / **EXP019-A（本方法）** / 参照（Qwen 冻结、Qwen QLoRA、Track1、Track2）

**消融表（Table 2）**

| 变体 | Macro-F1 | ΔF1 | Preservation | RescueRate |
|---|---|---|---|---|

行：full / w/o Ink-Mask / w/o Cross-Candidate / w/o Residual / w/o Safe-Accept

**效率图（Figure 2）**：横轴 log(ms/题)，纵轴 Macro-F1；标注四个点：
CV-A1 (1.65 ms) → EXP019-A 有缓存 (~2 ms) → EXP019-A 无缓存 (~80 ms) → Qwen-QLoRA (~1600 ms)

---

## 12. 代码审计（223 / 231 / 256）

审计对象：`experiments/exp_019_routed_visual_verifier/track1_ink_geo_ccv.py`
（`629f48c` 版本，**本轮不修改**，仅在规格中登记问题与 EXP019-A 的修正要求）

| 行 | 代码 | 审计结论 | EXP019-A 要求 |
|---|---|---|---|
| **223** | `n = int(fold_mask.sum())` | 口径正确（在 `hard_thr` 过滤后统计子集规模）。**但** `hard_thr` 由全集 `cv_margin` 分位算出（见 `main()` 的 `np.quantile(cv_margin, frac)`），属于**报告期泄漏**：用到了留出折的 margin 分布 | 难例阈值必须用**训练折/内层 OOF** 分位；全集分位只能作为描述性副表并显式标注 |
| **231** | `dmg = int(((c == t) & (p != t)).sum())` | Damage 定义正确（原本对、改后错）。**但**它与 `resc` 都只在子集上算，未与 §4.2 的 Preservation 分母绑定，读者无法判断"改错率"相对**原本正确总数**的比例 | 必须同时输出 §4.2 的 2×2 四格与 Preservation/RescueRate 两个比率 |
| **256** | `if len(w): pos[i] = w[0]` | 取首次出现正确（候选类唯一，至多一次）。**但**真类不在 Top-5 时 `pos=-1` 被排除出训练却在评测中保留，导致**可达上限被锁死在 Top-5 Recall 0.8874**；规格未显式声明 | 规格 §1.2 已写明 0.8874 天花板；EXP019-A 须在结果表脚注注明"错误中 43.9% 不可救回" |

**额外发现（不在 223/231/256 但同源）**：`main()` 中 `hard_thr` 与 `alpha` 的选择混用了
"训练折分位"与"全集分位"两种口径，是 Track1 结果不可尽信的直接原因之一。
EXP019-A 通过 §5 的嵌套协议彻底消除。

---

## 13. 数据路径核查（CPU，只读）

| 资源 | 路径 | 状态 |
|---|---|---|
| DINOv2 patch 缓存 | `/home/lhdx/data/LZ/repo/experiments/exp_010a/cache/dinov2_patches.npy`（3.78 GB） | ✅ 存在 |
| 图像路径表 + y + source | `.../exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz` | ✅ |
| 5-shot 支撑 | `.../exp_008.../results/folds_5shot_cache.json`（71 KB） | ✅ |
| C3 OOF | `.../exp_009b/pilot/c3_oof_predictions.npz`（4.0 MB） | ✅ |
| CV-A1 分数/margin | `exp_018_routed_lora/cva1_margin.npz`（1.09 MB，本轮 `lab-3090` 重算） | ✅ |
| 几何特征缓存 | `/home/lhdx/r08/exp019/features_v1.npz` | ✅ 可零重算复用 |
| 墨水表 | `/home/lhdx/r08/exp019/ink_table.npy` | ✅ |
| 封存区 | 未出现在任何路径中 | ✅ 零访问 |

**一致性核对**：`cva1_margin.npz` 的 `pred` 在 9,331 上 Top-1 = **0.79938**，
Macro-F1 = **0.794501**，与历史冻结值逐位一致 ✅

---

## 14. 与既往实验的关系（本规格的定位）

| 实验 | 结论 | 本规格如何回应 |
|---|---|---|
| `exp_017`（7B 冻结） | −28.8 / −32.3 pp | 放弃 MLLM 生成式路线 |
| `exp_018`（7B QLoRA） | 格式修好（1.00）但 −18.9 / −10.5 pp | 放弃 MLLM 微调路线 |
| `exp_019` Track1 | +0.09 pp，CI 跨 0 | **保留方法，修正协议**（嵌套 + 安全接受 + CI 判据） |
| `exp_019` Track2 | −0.49 pp | 放弃特征空间适配；若重做须真 ViT-LoRA |

**本规格不承诺正结果**。若 §10.2 的 M0 失败，论文照实报告"CV-A1 已是 5-shot 跨载体的强基线，
残差验证器无法取得统计显著增益"，并以 Q1/Q6 的证据支撑"成本-收益不划算"的结论。

---

## 15. 待 GPT / Gemini 审定的开放点

1. **Tail-F1 定义**：本规格用"最低 25% 频次（30 类）"，是否需要改为固定阈值（如 freq ≤ 30）？
2. **内层网格规模**：5×5×4×5 = 500 组，内层 OOF 6,603 题上评估一次约 0.3 s → 150 s/外层折，可接受；是否需缩减？
3. **安全接受的 $c$ 定义**：本规格用 softmax 熵导出，是否改为独立的 second-head 输出？
4. **M0 的多重比较**：4 个外层折各自出 CI，是否需要对 4 次检验做 Bonferroni 校正（α=0.0125）？
