# EXP019-A 规格书 v1.1 —— 安全接受式残差验证器（Nested LOCO）

> 状态：**v1.1（终审条款合并完成）｜Stage 1 审计结果：P0-1 硬门控 FAIL → Stage 2 阻断**
> 撰写环境：纯 CPU（`CUDA_VISIBLE_DEVICES=""`），**未开卡、未训练、未启动 223/231/256 模块、未启动 B3**
> 上游冻结：`v3.1.4`、`exp_017`(5133a05)、`exp_018`(6db80b9)、`exp_019`(629f48c) —— 全部零改动
> 变更：v1.0 → v1.1 合并 Gemini×GPT 联合终审 4 项 P0 条款；**并新增 §16 Stage 1 审计实测结果**

---

## 0. 结论先行（供联合裁判）

| 项 | 结果 |
|---|---|
| **P0-1 来源追溯审计** | ❌ **FAIL（STOP）** —— 12 个内层轮次中 **4 轮**存在「某类在仅剩的 2 个训练来源里一张支撑图都没有」 |
| 受影响类别 | **类 98**（outer=X/G, inner_val=G/X）、**类 108**（outer=X/H, inner_val=H/X） |
| 影响是否实质 | ✅ 实质 —— 类 98 在 G 折作为候选出现 **68 次**；类 108 在 H 折出现 **307 次**，不是边角情形 |
| P0-2 指标恒等式 | ✅ PASS（4,559 + 0 + 0 + 1,872 = 9,331，恒等式成立，与规格声明逐位一致） |
| P0-3 M0 冻结与单测 | ✅ PASS（**67,777** 参数；Δs≡0 at init；排列等变误差 **9.54e-7**） |
| **Stage 2** | 🚫 **不得启动**（按终审令「不过即停」） |

---

## 1. 任务与数据

| 项 | 值 |
|---|---|
| 数据集 | 真实 dev OOF **9,331** 题，118 类，4 来源 |
| 来源样本量 | X **2,728** ／ G **2,426** ／ H **3,289** ／ L **888** |
| group-cluster | **8,637** 个（min 1 / median 1 / max 24） |
| 候选集 | `C3 Top-5`（构造见 `eval_exp012.py`） |
| Top-5 Recall | **0.8874** = 绝对天花板 |
| 每折支撑 | 每类 5 张，group-disjoint（`folds_5shot_cache.json`） |
| 封存区 | 零访问 |

### 1.1 基线（固定）

| 系统 | Top-1 | Macro-F1 | Tail-F1 |
|---|---:|---:|---:|
| C3 | 0.7161 | 0.713334 | — |
| **Historical CV-A1** | **0.799378** | **0.794501** | **0.763422** |

### 1.2 各来源现状

| 来源 | n | CV-A1 Top-1 | 错误 | Top-5 Recall | 可救回 |
|---|---:|---:|---:|---:|---:|
| X | 2,728 | 0.7632 | 646 | 0.8636 | **274** |
| G | 2,426 | 0.8236 | 428 | 0.8994 | **184** |
| H | 3,289 | 0.8410 | 523 | 0.9203 | **261** |
| L | 888 | 0.6903 | 275 | 0.8052 | **102** |
| 合计 | 9,331 | 0.7994 | 1,872 | 0.8874 | **821** |

> **P0-2 修正后的口径（已实测验证）**：1,872 错题中可救回 **821（43.86%）**，不可救回 **1,051（56.14%）**，
> Top-1 Oracle = **0.887365（+8.80 pp）**；`matches_spec = true`。

---

## 2. 记号

| 记号 | 含义 |
|---|---|
| $s_{\text{out}}$ | 外层留出来源 |
| $D_{\text{dev}} = S \setminus \{s_{\text{out}}\}$ | 开发池（3 来源） |
| $f_{\text{A1}}$ | CV-A1 打分器（**必须按协议重训**，见 §5） |
| $v_\theta$ | M0 残差验证器 |
| $\alpha$ | 残差融合系数（内层定） |
| $\tau_{\text{route}}$ | 路由阈值 = `Quantile(margin_inner, r)`（内层定，外层只套用数值） |
| $\tau_{\text{safe}}$ | 安全接受阈值（内层定） |
| $c_{\text{gain}}$ | 安全接受分数（§4.3） |

---

## 3. 为什么必须嵌套（历史教训）

`exp_019` Track1 的 +0.09 pp 与 CI **[−0.19, +0.36]** 跨 0，根因是：
1. 超参 $\alpha$ 的搜索与外层评价口径混用；
2. 难例阈值用了**全集分位**（报告期泄漏）；
3. 候选池与 A1 分数直接复用了**全折训练**的缓存。

**Track1 的结果自此仅作历史诊断记录，禁止作为任何增益证据引用。**

---

## 4. 安全接受机制（P0-2 / §15 锁死）

### 4.1 接受规则

```
b = argmax(s_A1)                         # 原预测
s_final = s_A1 + α · Δs
j = argmax(s_final)                      # 候选新预测
p_final = Softmax(calibrate_inner(s_final))
c_gain  = p_final[j] − p_final[b]        # 无 second-head，纯概率差

路由：  routed  ⇔  margin ≤ τ_route
接受：  accepted ⇔ routed ∧ (j ≠ b) ∧ (c_gain ≥ τ_safe)
最终：  ŷ = j if accepted else b
```

### 4.2 修正后的 2×2 四格（**禁止**用"改/没改"计数）

|  | 最终正确 | 最终错误 |
|---|---:|---:|
| **A1 原本正确** | **Preserved** | **Damage** |
| **A1 原本错误** | **Rescue** | **Missed** |

**强制恒等式**（`metric_identity_check.json` 已实测验证）：
$$\text{Preserved}+\text{Damage}+\text{Rescue}+\text{Missed}=N,\qquad
\Delta\text{Top1}=\frac{\text{Rescue}-\text{Damage}}{N}$$

**`Missed` 必须拆分**：① 真类**不在候选池**（不可救）② 真类在池但未被救回（可救未救）。
**另需独立统计**：`Changed`、`Unchanged`、`Wrong-to-Wrong`、`Rejected Change`、`Routed`、`Accepted Change`。

**实测基线（final ≡ CV-A1 的退化情形）**：Preserved **7,459** / Damage **0** / Rescue **0** / Missed **1,872**
（其中不在池 1,051、池内未救 821），恒等式成立 ✅

### 4.3 泄漏防线（写死）

| 量 | 确定数据 | 外层参与 |
|---|---|---|
| $\alpha,\tau_{\text{route}},\tau_{\text{safe}},r$ | 内层 OOF | ❌ |
| 标准化均值/方差 | 内层训练分区 | ❌ |
| 候选池 / A1 分数 | **每轮重训** | ❌ |
| 外层评价 | — | ✅ **仅一次** |

违规即标记 `VIOLATION`，该折作废且不得进入论文主表。

### 4.4 36 组内层网格（锁定，不得扩容）

$r \in \{0.10, 0.20, 0.30\}$ × $\alpha \in \{0.1, 0.3, 0.5, 1.0\}$ × $\tau_{\text{safe}} \in \{0.00, 0.10, 0.20\}$ = **36 组**
＋ 独立 $\alpha=0$ 的 Identity/Fallback 对照。

**内层选参目标**：在满足内层保真约束（Preservation ≥ 0.95）下最大化 **Macro-F1**；
平局依次选：更低 Damage → 更低实际路由成本 → 更小 $\alpha$。
若某折无合法配置 → 用 $\alpha=0$ fallback 完成该折，**绝不丢折**。

**外层只套用内层冻结的数值阈值** `τ_route = Quantile(margin_inner, r)`，
**严禁在外层重算分位数**；如实记录实际外层触发率。

---

## 5. 嵌套 LOCO 协议（P0-1 的落点）

### 5.1 协议

```
for s_out in [X,G,H,L]:
    D_dev = S \ {s_out}
    for s_in in D_dev:                       # 内层三轮
        train = D_dev \ {s_in}
        A1' = fit_A1(train)                  # 重训，禁止复用 cva1_margin.npz
        C3' = fit_C3(train)                  # 候选池也要重训
        m0  = fit_M0(train)
        oof[s_in] = predict(A1', C3', m0, M[s_in])
    θ* = grid_search_36(oof)                 # α, r, τ_safe
    A1  = fit_A1(D_dev); C3 = fit_C3(D_dev); m0 = fit_M0(D_dev)
    pred = safe_accept(A1, m0, M[s_out], θ*)  # 冻结评价，仅一次
```

### 5.2 数据流（外层 = X）

| 集合 | 组成 | n | 用途 |
|---|---|---:|---|
| 外层测试 | X | **2,728** | 冻结评价（一次） |
| 开发池 | G+H+L | **6,603** | 内层全部 |
| 内层 1 | train H+L=4,177 / val G=2,426 | | 产 OOF |
| 内层 2 | train G+L=3,314 / val H=3,289 | | 产 OOF |
| 内层 3 | train G+H=5,715 / val L=888 | | 产 OOF |

四外层折开发池规模：**6,603 / 6,905 / 6,042 / 8,443**。

### 5.3 ⛔ P0-1 实测结果（硬门控未过）

**判据**：内层每轮只剩 2 个训练来源时，118 类是否都能构建合法支撑集（来源 ∈ 训练来源，且 group-disjoint）。

| outer | inner_val | 训练来源 | 缺任何支撑的类 | 缺 5-shot 的类数 |
|---|---|---|---|---:|
| X | G | H, L | **98** | 7 |
| X | H | G, L | **108** | 30 |
| X | L | G, H | — | 1 |
| G | X | H, L | **98** | 7 |
| G | H | X, L | — | 13 |
| G | L | X, H | — | **0** |
| H | X | G, L | **108** | 30 |
| H | G | X, L | — | 13 |
| H | L | X, G | — | 5 |
| L | X | G, H | — | 1 |
| L | G | X, H | — | **0** |
| L | H | X, G | — | 5 |

**受影响类别的支撑来源分布**：

| 类 | X | G | H | L | 说明 |
|---|---:|---:|---:|---:|---|
| **98** | 10 | 10 | **0** | **0** | 支撑只在 X/G → 训练来源为 {H,L} 时完全不可用 |
| **108** | 9 | 9 | **0** | **0** | 同上 |

**是否实质影响**（已核查候选池）：
- 类 98 在 **G 折**作为候选出现 **68 次**、作为查询 8 次；
- 类 108 在 **H 折**作为候选出现 **307 次**、作为查询 42 次；
→ 不是边角情形，**不可忽略**。

**处置（按终审令「不过即停」）**：**Stage 2 阻断**，等待 §16 的三选一决议。

---

## 6. 特征与模型（P0-3 冻结）

### 6.1 特征（11 维，复用 `features_v1.npz` 需先解决 §5.3）

7 维几何（`masked_r_free`, `mnn_n`, `mnn_mean`, `mnn_max`, `disp_std`, `q_ink_cov`, `s_ink_cov`）
＋ 4 维基础分（`c3_prob`, `c3_logit`, `a1_score`, `a1_margin`，**必须内层 OOF**）。

### 6.2 架构（锁定，不得加编码器/second-head/外部注意力）

```
e_c = Transformer(candidate_features_c)     # 无位置编码，5 token
Δs_c = Linear(e_c)                          # 零初始化
```

### 6.3 损失（锁定）

$$\mathcal{L}=\frac{\sum_i w_i\cdot \mathrm{CE}\big(\mathrm{sg}(s_{A1,i})+\Delta s_i,\ y_i\big)}{\sum_i w_i}$$

- $\mathrm{sg}$ = stop-gradient；
- 标准化仅在对应训练分区拟合；
- $w_i$ 只由合法训练 OOF 产生；
- **真类不在候选池的样本不参与 5 分类 CE，但保留在全部评测与安全阈值评估中**。

### 6.4 实测单测（`m0_unit_test.json`）

| 项 | 值 |
|---|---|
| 精确参数量 | **67,777** |
| 可训练参数量 | 67,777 |
| Δs 在零初始化时是否恒为 0 | ✅ true（等价于 CV-A1） |
| 候选排列等变最大误差 | **9.54e-7**（容差 1e-5，6 组随机排列） |
| 判定 | ✅ **PASS**（消灭候选槽位偏置） |

> 注：首轮测试因 `dropout=0.3` 未切 `eval()` 误报 4.81，已修正并记录，属测试实现缺陷而非模型缺陷。

---

## 7. 指标（§15 锁定）

| 指标 | 定义 |
|---|---|
| **主终点** | 全集 **Macro-F1**（118 类宏平均，由完整 118×118 混淆矩阵算 per-class F1 后平均，**严禁先筛样本**） |
| **Tail-F1** | dev 频次**最低 25%**（**30/118** 类），类别 ID 与并列规则冻结；同样先算全混淆矩阵再切片 |
| Top-1 | 全集 / 每来源 |
| 四格 | Preserved / Damage / Rescue / Missed（§4.2） |

**禁止**：把全集频次用于训练权重 / 路由 / 选参。
**双基线**：`Historical CV-A1`（0.794501 / 0.799378）与 `Protocol-matched CV-A1`（新协议重训）
必须并列报告；**正式配对比较强制使用 Protocol-matched**。

---

## 8. 统计检验（§15 锁定）

| 项 | 规格 |
|---|---|
| 主检验 | 全集 Macro-F1 双侧配对 **Group-Cluster Bootstrap**，**10,000** 次（按 `group_id` 重采样 8,637 个 cluster） |
| Top-1 非劣效 | $\Delta\text{Acc}_{\text{lower}} > -0.5$ pp |
| 来源级 | X/G/H/L 各自效应量 + 常规 95% CI + **Holm-Bonferroni** 校正 |

---

## 9. 成本实测口径（Stage 2）

1. `CV-A1` 缓存条件延迟；2. `M0` 增量延迟；3. 路由后平均实际延迟；
4. 无缓存端到端延迟（含 DINOv2 提特征）；5. 峰值显存与精确参数量。
同硬件、同 batch、同精度与同步规则（1 CU = 1.6471 ms）。

---

## 10. M0 最终五重硬门槛（Stage 2 四折全跑完后统一裁决）

| # | 门槛 |
|---|---|
| 1 | 全集 **ΔMacro-F1 配对 95% CI 下界 > 0** |
| 2 | 全集 **ΔTop-1 配对 95% CI 下界 > −0.5 pp** |
| 3 | **≥3/4** 来源 ΔMacro-F1 > 0 |
| 4 | **Rescue > Damage** |
| 5 | **零**候选池 / 支撑集 / 嵌套验证违规 |

**禁止**：仅 `Rescue>Damage` 判胜、只在难例报正、点估计代替 CI、挑最好 α、调参重跑刷过线。

---

## 11. 六问证据链映射

| 问 | 数据 | 位置 | 判据 |
|---|---|---|---|
| Q1 错误是否集中在难例 | margin vs 错误率 | 图 1 / 表 1 | 难例错误率 ≥2× 基础 |
| Q2 局部差异是否有额外信息 | 7 维几何特征 | 表 2 | 控制 margin 后仍有增量 |
| Q3 能否纠正错误 | RescueRate | 主表 | 显著 >0 |
| Q4 安全接受是否减少破坏 | Preservation | 表 3 | ≥0.95 |
| Q5 是否跨来源稳定 | 四来源 Δ | 表 4 | ≥3/4 为正 |
| Q6 成本是否值得 | 三口径延迟 | 图 2 | 增益/CU 优于 MLLM（~48 vs 725 CU） |

---

## 12. 代码审计（223 / 231 / 256 —— 指 **2026 模块库编号**，非行号）

> 按终审令：这三项**外部模块**在 M0 正式 PASS 前**严禁引入或启动**。
> 本规格仅登记其**能力缺口**，不实现、不调用。

| 模块 | 能力 | M0 前状态 |
|---|---|---|
| 223 | （外部模块，编号见模块库） | 🚫 冻结 |
| 231 | 同上 | 🚫 冻结 |
| 256 | 同上 | 🚫 冻结 |

同时 **B3（DINOv2 last-block FT/LoRA）** 在 M0 PASS 前亦冻结。

---

## 13. 数据路径核查（纯 CPU，只读，已实测）

| 资源 | 状态 |
|---|---|
| `dinov2_patches.npy`（3.6 G） | ✅ |
| `dinov2.npz`（13 M） | ✅ |
| `folds_5shot_cache.json`（72 K） | ✅ |
| `c3_oof_predictions.npz`（3.9 M） | ⚠️ 存在但**禁止**直接用于外层 |
| `cva1_margin.npz`（1.1 M） | ⚠️ 同上 |
| `features_v1.npz`（3.3 M） | ⚠️ 条件可用（依赖 §5.3 决议） |
| `ink_table.npy`（9.4 M） | ✅ 可直接复用 |
| 封存区 grep | **零命中** ✅ |

---

## 14. 与既往实验的关系

| 实验 | 结论 | 本规格处置 |
|---|---|---|
| `exp_017` | −28.8 / −32.3 pp | 放弃 MLLM 生成式 |
| `exp_018` | 格式 1.00 但 −18.9 / −10.5 pp | 放弃 MLLM 微调 |
| `exp_019` Track1 | +0.09 pp，CI 跨 0 | **仅历史诊断**，禁止引用为增益 |
| `exp_019` Track2 | −0.49 pp | 放弃特征空间适配 |

---

## 15. §15 四项开放点 —— 已锁定

| 原开放点 | 锁定结论 |
|---|---|
| Tail-F1 定义 | 最低 dev 频次 **25%（30/118 类）**，冻结类别 ID 与并列规则，全混淆矩阵后切片 |
| 网格规模 | **36 组**（3×4×3）+ α=0 对照；不扩容 |
| 置信度 $c$ | **无 second-head**：`c_gain = p_final[j] − p_final[b]`，内层校准 |
| 多重比较 | 主终点单一（Macro-F1）；来源级用 **Holm-Bonferroni** |

---

## 16. Stage 1 审计交付物与决议请求

### 16.1 六项交付物（全部已落盘）

| # | 文件 | 结论 |
|---|---|---|
| 1 | `EXP019_A_SPEC.md`（本文件 v1.1） | ✅ |
| 2 | `candidate_support_provenance.json` | ❌ **P0-1 FAIL** |
| 3 | `nested_split_audit.json` | ❌ 4 轮 blocked |
| 4 | `feature_cache_dependency.json` | 3 可复用 / 2 条件 / 2 禁止 |
| 5 | `metric_identity_check.json` | ✅ PASS |
| 6 | `m0_unit_test.json` | ✅ PASS（67,777 参数 / 9.54e-7） |

### 16.2 P0-1 的三个解法（需联合裁判选定其一，我方可立即实现）

| 选项 | 做法 | 代价 / 风险 | 我的建议 |
|---|---|---|---|
| **O1** | 把 5-shot 支撑集视为**冻结评测资产**（exp_008 协议），内层只重训 A1/C3/M0，**不重建支撑** | 支撑图中可能含内层验证来源的图像，但支撑集是评测定义、不参与拟合；需在论文中明确声明 | ⭐ **推荐** |
| **O2** | 支撑不足 5 张的类改用该轮可用的 ≥1 张（有放回补齐） | 改变 5-shot 定义，与历史 CV-A1 不可比；须同时报两套数字 | 次选 |
| **O3** | 内层不做 Source-LOCO，改 group-based 3 折 | 失去跨载体不变性检验，违背 LOCO 初衷 | 不推荐 |

**在选定前，Stage 2 一律不启动**（严格遵守「不过即停」）。

---

## 17. 复现命令（纯 CPU，已验证可跑）

```bash
PY=/home/lhdx/miniconda3/envs/lz_env/bin/python
cd /home/lhdx/r08/experiments/exp_019_routed_visual_verifier
CUDA_VISIBLE_DEVICES="" $PY stage1_provenance_audit.py   # → candidate_support_provenance.json（exit 2 = STOP）
CUDA_VISIBLE_DEVICES="" $PY stage1_audits.py             # → metric_identity_check.json + m0_unit_test.json
```
