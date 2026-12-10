# EXP020 Stage 2 规格书 —— 双流解耦采样 + 覆盖对齐双口径评测（v1.0）

> 状态：**Phase A 7 项门控全过 → Phase B 全量已完成（3 种子 × 4 外层折 × 3 内层轮）**
> 红线：零访问 `val_agent` / `HUST-OBC Y` / `test_frozen`；`v3.1.4` / `exp_017` / `exp_018` / `exp_019` 与 **Stage 1 v2 旧产物零改动**；
> 外部模块 `223/231/256` 全程未引入；共享实验室节点零 `shutdown`/`reboot`。

---

## 0. 本轮要解决的问题（Stage 1 v2 的两处遗留）

| # | 问题 | 证据 | 本轮对策 |
|---|---|---|---|
| 1 | `SourceClassSampler` **单来源类丢弃 bug** | `sampler_coverage_audit.json`：全部 12 个内层划分 + 3/4 外层划分存在单来源类；最坏 **17 个类零 CE 梯度**；内层平均每 epoch 仅覆盖 **90.7%** 的类 | **双流解耦**：Stream A 走全部 `train_pos` 自然频次（CE），Stream B 才用多来源类（对比损失） |
| 2 | 零/近零训练查询类无法被参数化头覆盖 | `h_carrier_anatomy.json` + `h_support_provenance.json`：H 折 `廣/斤/解` 训练查询 = 0（support 各 5 张、5 个 group）；`會/具/守` 仅 1–2 张且单来源 | **双口径评测**：口径 A 参数化头（同预算可归因）+ 口径 B support-assisted 闭式头（覆盖对齐） |

> Stage 1 v2 旧产物按裁决**原样保留**。其 E 臂指标受 bug 影响偏低约 11–13 pp（同折 X/G 的 C_eval：0.7041→0.8157 / 0.7066→0.8258 / 0.7066→0.8378）。

---

## 1. 双流解耦采样器（P0-3）

```
Stream A（CE 分类流）  : 从全部 train_pos 均匀随机采样（自然频次，n_c 与训练折真实频次严格匹配），
                         保证 C_train **100% 类别**均获得 CE 梯度
Stream B（对比学习流）  : 来源-类别配对采样（每批 8 类 × 2 来源 × 2 张），仅多来源类参与
                         单来源类不进对比损失，但**正常进 CE**
```

**公平预算锁定**：两流各 `bs=32`；每 epoch 步数 = `ceil(n_train/32)`（与 Stage 1 一致）；两流在**同一 forward** 内以 `cat` 前向（ViT 无跨样本交互 ⇒ 数学等价），再切分做各自损失。五种臂共享 batch size、步数、`lr_head 1e-3`、`lr_lora 5e-4`、`wd 0.01`、warmup 5%、cosine、grad-clip 1.0、增强白名单与 **8 epoch 预算**。

| 臂 | 流 | 损失 |
|---|---|---|
| `E0` | A | `CE`（冻结 backbone + 线性头） |
| `E1` | A | `CE`（Last-Block LoRA r=8） |
| `E2` | A+B | `CE + 1.0·L_CC`（τ_sim=0.07） |
| `E2-SupCon` | A+B | `CE + 1.0·L_SupCon` |
| `E3` | A+B | `L_BS^(τ*) + 1.0·L_CC`，τ ∈ {0, 0.5, 1.0, 1.5} |

---

## 2. 锁定公式（P0-4，严禁外扩）

### 2.1 `L_CC`（跨载体监督对比，E2 / E3）

$$P_{CC}(i)=\{j: y_j=y_i \wedge s_j\neq s_i \wedge g_j\neq g_i \wedge j\neq i\},\quad
N(i)=\{j: y_j\neq y_i \wedge g_j\neq g_i \wedge j\neq i\}$$

分母 **只取** $P_{CC}(i)\cup N(i)$；仅对 $|P_{CC}(i)|>0$ 的 Anchor 计算并按有效 Anchor 数归一；整批无正样本则 $L_{CC}=0$。

### 2.2 `L_SupCon`（Group-Excluded Source-Agnostic SupCon，E2-SupCon）

$$P_{Sup}(i)=\{j: y_j=y_i \wedge g_j\neq g_i \wedge j\neq i\},\quad N(i)\ \text{同上}$$

与 `L_CC` 的**唯一差别**是正样本允许同来源；分母集合与回退规则完全一致。论文表述：`E2 vs E1` = 跨载体对比学习分支整体贡献；`E2 vs E2-SupCon` = 跨来源正样本约束的独立机制贡献。

### 2.3 `L_BS^(τ)`（Balanced Softmax，E3）

$$L_{BS}^{(\tau)}=-\frac{1}{B}\sum_i \log\frac{n_{y_i}^{\tau}\exp(z_{i,y_i})}{\sum_{c\in C_{train}} n_c^{\tau}\exp(z_{i,c})}
=\mathrm{CE}\big(z+\tau\log n\big)_{\,y}$$

- $n_c$ **严格只统计当前 CE 训练折**（内层用内层 Train_Query，外层用外层 Train_Query），**绝不**统计 support / val / outer query；零训练样本类取 $\log n=0$（既不抬也不压）且在内层按 C+ 规则屏蔽；
- **推理时直接用原始 logits**，严禁叠加二次先验校正；
- $\tau$ 严格由内层 `C_eval` Macro-F1 选择，**严禁看外层 Tail-F1**；网格锁死 {0, 0.5, 1.0, 1.5}，**不外扩**（τ=0 即双流 E2 对照）。

---

## 3. 嵌套协议（每种子独立）

- **4 外层折**（Source-LOCO：X/G/H/L）× **3 内层轮**（内层只用 2 个训练来源，C+）；
- **seed 42/43/44 各自独立**跑内层 + 外层，各自锁定 5 个臂的最优停止轮数与 `E3` 的 `τ*`；
- 外层训练期**完全不做验证**（`val_pos=None`），rank/λ/τ/轮数 100% 由内层产出，**零窥探**；
- 外层评测：完整 9,331 题 × 118 类，**不屏蔽类别、不截断 Top-5**；
- **保存 seed 42 外层 4 折 checkpoint**（`ckpt_stage2/s42_{arm}_{fold}.pt`）。

---

## 4. 双口径评测框架

### 口径 A：Train_Query-only 参数化分类头（同预算可归因）

`E0 → E1 → E2-SupCon → E2 → E3`，pooled 9,331 题；**完全不用 support**。归因链：`E1 vs E0`（LoRA 净效应）、`E2 vs E1`（对比分支）、`E2-SupCon vs E2`（跨来源正样本约束）、`E3 vs E2`（Balanced Softmax）。另按**训练样本量三层分桶**（n=0 / 1–2 / 3–9 / ≥10）独立报告，界定 E3 的真实生效区间。

### 口径 B：support-assisted classification（覆盖对齐，零梯度）

768-d Patch-Mean 特征（**严禁 128-d metric head**）+ 闭式头：
- **5-shot Ridge**：正则化候选集 `{1e-4,1e-3,1e-2,1e-1,1.0}`，内层选参；
- **0 超参余弦原型**（对齐 B0 机制）。

> **口径澄清（本轮核实的关键事实）**：`C1` 与 `B2(C3)` 的 Ridge 是**用训练折查询拟合**的（`exp_019/stage2_full.py:ridge_scores`，`tr_mask` = dev 查询），**不是** support 拟合。因此口径 B 必须同时报两套拟合集：**B-support**（参照 `C1-support`）与 **B-query**（参照 `C1/B2`）。混用会得出相反结论。

---

## 5. 红线与门控清单

| 红线 | 本轮落地 |
|---|---|
| support 零梯度 | support 只进闭式头（`np.linalg.solve`），不进任何反向图/早停/超参选择 |
| outer query 零参与选参 | 内层选参只用内层 `Train_Query`；闭式头的 alpha 由 support 内 3 折选（不看 outer query） |
| 先验统计范围 | `class_prior_log()` 只吃当前折 `Train_Query` |
| 冻结范围 | LoRA 仅 `blocks.11.attn.{qkv,proj}`；final LayerNorm 冻结；每 run 断言 `frozen_with_grad = 0` |
| 外部模块 | 223/231/256 全程未引入 |

| 门控 | 产物 | 结果 |
|---|---|---|
| P0-1 sampler 覆盖审计 + 6 类 support 溯源 | `sampler_coverage_audit.json` / `h_support_provenance.json` | ✅ 审计完成；support 四项隔离全零、5 张齐、5 group 互异 |
| P0-2 全量 SHA256 复核 | `exp001c_full_sha256_audit.json` | ✅ 37,182 vs 9,458，精确交集 **0**；旧 caveat 已关闭 |
| P0-3 双流采样器 | `stage2_dualstream.py` | ✅ |
| P0-4 公式锁定 | 同上 `l_cc` / `l_supcon` / `l_bs` | ✅ |
| P0-5 本 SPEC | `EXP020_STAGE2_SPEC.md` | ✅ |
| P0-6 集合单测 | `set_unit_tests.json` | ✅ 11/11（分母=P∪N 用扰动法证明） |
| P0-7 5 臂 smoke | `stage2_smoke.json` | ✅ 覆盖 117/117、参数量精确、VRAM 1,169 MB |

---

## 6. 复现

```bash
PY=/home/lhdx/miniconda3/envs/lz_env/bin/python
cd /home/lhdx/r08/exp020
CUDA_VISIBLE_DEVICES=0 $PY stage2_dualstream.py --stage smoke
for S in 42 43 44; do CUDA_VISIBLE_DEVICES=0 $PY stage2_dualstream.py --stage inner --seed $S; done
CUDA_VISIBLE_DEVICES=0 $PY stage2_dualstream.py --stage outer --seed 42 --save-ckpt
CUDA_VISIBLE_DEVICES=0 $PY stage2_dualstream.py --stage outer --seed 43
CUDA_VISIBLE_DEVICES=0 $PY stage2_dualstream.py --stage outer --seed 44
for S in 42 43 44; do CUDA_VISIBLE_DEVICES=0 $PY stage2_dualstream.py --stage closedform --seed $S; done
CUDA_VISIBLE_DEVICES=0 $PY stage2_closedform_extra.py      # C1-support 与 B-query 参照
python experiments/exp_020_cross_carrier_repr/stage2_report.py      # 本地纯 CPU
python experiments/exp_020_cross_carrier_repr/stage2_report_md.py
```

**实测卡时**：22:46:02 → 08:44:19 = **9 h 58 min**（GPU0 单卡）。
