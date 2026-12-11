# EXP021 规格书 —— 计算量对齐的 2×3 匹配双流因子消融（v1.0）

> 状态：**门控 1–4 全过 → Part 3 全量执行中**
> 红线：`223 / 231 / 256`、`HUST-OBC Y`、`val_agent`、`test_frozen`、support 原型回退机制
> 以及 `v3.1.4 / exp_017 / exp_018 / exp_019 / exp_020` 全部历史产物 **严禁修改或覆盖**。
> 独立存档目录：`experiments/exp_021_matched_factorial/`（远端 `/home/lhdx/r08/exp021/`），**零写入 exp_020**。

---

## 1. 科学问题

Stage 2 得到两个互相纠缠的结论：`E3`（Balanced Softmax + `L_CC`）比 `E2`（CE + `L_CC`）高 **+0.62~+3.06 pp Macro-F1**；`E2 vs E1`（CE 单独）却是 **2/3 为负**。但 Stage 2 的 E1 只有 Stream A、E2/E3 用 Stream A+B —— **辅助目标与「多一个 Stream B」这两件事被混在一起**，无法归因。

EXP021 用 **2×3 因子设计**把两件事彻底拆开：主损失（CE vs Balanced Softmax）× 辅助目标（CE vs L_CC vs L_SupCon），**六臂共享同一批样本、同一算力、同一优化步数**。

---

## 2. 2×3 因子矩阵（λ 固定 1.0，不搜 λ）

| 主分类损失（Stream A） | 辅助目标（Stream B） | 臂名 | 总损失（λ = 1.0） |
|---|---|---|---|
| `CE(A)` | `CE(B)` | **`E1-DualCE`** | `CE(A) + 1.0·CE(B)` |
| `CE(A)` | `L_CC(B)` | **`E2`** | `CE(A) + 1.0·L_CC(B)` |
| `CE(A)` | `L_SupCon(B)` | **`E2-SupCon`** | `CE(A) + 1.0·L_SupCon(B)` |
| `Balanced Softmax(A)` | `CE(B)` | **`E3-noContrast`** | `L_BS^(τ*)(A) + 1.0·CE(B)` |
| `Balanced Softmax(A)` | `L_CC(B)` | **`E3`** | `L_BS^(τ*)(A) + 1.0·L_CC(B)` |
| `Balanced Softmax(A)` | `L_SupCon(B)` | **`E3-SupCon`** | `L_BS^(τ*)(A) + 1.0·L_SupCon(B)` |

- `CE(B)`：与 `L_CC(B) / L_SupCon(B)` **共享完全相同**的 Stream B 配对样本与增强的标准交叉熵（按 C+ 规则屏蔽零训练样本类）。
- `L_BS^(τ)(A) = CE(z + τ·log n, y)`，`n_c` **严格仅统计当前折 Stream A 训练查询**；推理用原始 logits，**不叠加二次先验校正**。
- **τ 网格冻结为 `{0, 0.5, 1.0, 1.5}`，严禁扩展到 2.0**；每个 BS 臂**各自独立**在内层 `C_eval` Macro-F1 上选 `τ*` 与最佳轮数，**严禁跨臂沿用 τ\***。

---

### 2.1 网格冻结声明（终审再确认）

**不扩展** `τ ∈ {2.0, 3.0}`，**不增加** Epoch 搜索范围。`τ*` 在 **5/9** 个 (臂,种子) 上命中上界 1.5，该事实如实披露但不据此扩网格。

## 3. 计算量对齐的**准确**表述（本轮更正）

> **正式口径（GPT 规定原文）**：
> *"Same batch-generation protocol and maximum training budget, with nested arm-specific early stopping and outer training schedules."*

| 我们做了什么 | 我们**没有**主张什么 |
|---|---|
| 同一 `(seed, split)` 下**只生成一次** Stream A/B 批次序列，六臂共用（`batch_id_hash` 一致） | ❌ 不主张「实际总 FLOPs 与优化步数完全相等」 |
| 六臂共享 batch size（每流 32）、最大 epoch 预算（8）、LoRA r=8、学习率、优化器、wd、增强白名单 | ❌ 不主张「严格 compute-matched」 |
| 三种辅助目标消费同一份 Stream B 样本（数据预算对齐） | ❌ 不主张「单步 FLOPs 恒等」 |

**为什么不能说「严格 compute-matched」**（本轮如实更正）：
1. **内层早停逐臂不同**——六臂的 `best_epoch` 由各自的 `C_eval` 独立选出（patience=3），实际训练 epoch 数不同，故实际优化步数不同；
2. **外层 Epoch 逐臂不同**——外层用的是各臂内层选出的 `epochs[k]`，六臂不一致；
3. **`CE(B)` 与对比损失路由不同头部**——`CE(B)` 走 cls 头，`L_CC(B)/L_SupCon(B)` 走 metric 头，且 `Heads.forward()` 被调用两次，故单步 FLOPs 并不严格相等（量级相近但非恒等）；
4. **`batch_id_hash` 只证明「计划批次序列」对齐**——即同一 `(seed, split)` 下六臂读到的图像序列与批次划分相同，不证明实际执行的步数相同；
5. **门控 2 的 40 条审计记录不等于 72 次外层独立证明**——其中 36 条为内层 (3 种子 × 12 轮)，4 条为外层 seed 42 的 4 折；seed 43/44 的外层未单独留哈希存证。

### 方法定位（终审口径）

| 项 | 定位 | 允许的表述 |
|---|---|---|
| `E3-noContrast` | **Balanced Softmax 的核心简化方案** | 作为「只加 BS、不加对比项」的最小改动模型推荐 |
| `E3-SupCon` | **最高性能候选** | 作为性能上限候选报告，不宣称已确认的机制 |
| `L_CC` | **从默认模型移除，仅保留负向消融** | 只作为「不采用」的反例 |
| `SupCon`（+0.699 pp） | **方向性增益** | 只能说「方向一致、量级 +0.7 pp」，**不得宣称确认性显著** |
| `Balanced Softmax`（+1.297 pp） | **最稳定的观察性主效应** | 属**主要因子对比**，须与 SPEC 预登记的 6 项 Holm 机制比较**分开报告** |

> **严禁**把 Balanced Softmax 的主效应包装成「Holm 校正后的结论」——它不在预登记的 6 项 Holm 族内。
> 正确表述：「BS 主效应在 3/3 种子上 CI 下界 > 0（观察性主效应）；预登记的 6 项机制比较经 Holm 校正后 0/6 显著（确认性检验）。」

> 因此本实验的准确定位是：**批次生成协议与最大训练预算相同，差异来自逐臂嵌套早停与外层训练日程**。

## 4. 嵌套协议（3 种子各自独立）

- **4 外层折**（Source-LOCO）× **3 内层轮**（C+，内层只用 2 个训练来源）；
- `seed 42 / 43 / 44` **各自独立**跑内层 + 外层，各自选 `τ*` 与停止轮数；
- 外层训练期 `val_pos=None`，**零验证零窥探**；外层评测完整 9,331 题 × 118 类，不屏蔽、不截断；
- **保存 seed 42 外层 6 臂 checkpoint**（`ckpt/s42_{arm}_{fold}.pt`，权重不入 git）；
- 全程 JSONL 断点续训（`exp021_runs.jsonl`，`ARCH_TAG=exp021_factorial_v1`）。

---

## 5. 预登记主终点与统计族

**主终点**：`Macro-F1`（pooled 9,331）。**次要终点**：`Top-1`。**重点诊断**：`Tail-F1`。

**预登记确认性比较族（9 项）** 与 **Holm-Bonferroni 校正**（族内 6 项机制比较）：

| # | 类型 | 比较 | 回答的问题 |
|---|---|---|---|
| ① | 核心机制 | `E3-noContrast vs E3` | `L_CC` 是否优于匹配的 `CE(B)` |
| ② | 核心机制 | `E3-SupCon vs E3-noContrast` | `SupCon` 是否有独立收益 |
| ③ | 核心机制 | `E3-SupCon vs E3` | `SupCon` 是否优于严格跨源 `L_CC` |
| ④ | CE 侧机制 | `E2 vs E1-DualCE` | `L_CC` 在 CE 主损失下是否有益 |
| ⑤ | CE 侧机制 | `E2-SupCon vs E1-DualCE` | `SupCon` 在 CE 主损失下是否有益 |
| ⑥ | CE 侧机制 | `E2-SupCon vs E2` | 两种辅助目标谁更好（CE 侧） |
| ⑦ | 外部参照 | 最佳 `E3-*` vs `B0` | 对 few-shot 主对照（**预算/口径不同**） |
| ⑧ | 外部参照 | 最佳 `E3-*` vs `B2` | 对 C3 Ridge（**候选池判决，上限 95.76%**） |
| ⑨ | 诊断 | 各臂 vs `B0` 的逐来源（X/G/H/L） | 来源一致性 |

统计口径：每种子独立 **10,000 次 Group-Cluster Bootstrap**（cluster = `group_id`，8,637 个）；p 值用 **add-one correction** `p = min(1, 2·(k+1)/(B+1))`，`p < 1e-4` 一律写作 `p<0.0001`，**严禁出现精确零值 p**；Holm 校正族 = ①–⑥。

---

## 6. 门控结果（Part 2）

| 门控 | 产物 | 结论 |
|---|---|---|
| 1 SPEC | 本文件 | ✅ |
| 2 批次对齐审计 | `exp021_batch_alignment_audit.json` | ✅ **40 个 (seed, split) 全部有 `batch_id_hash`**；六臂共用同一序列（结构性对齐） |
| 3 损失单测 + 六臂 smoke | `exp021_loss_unit_tests.json` / `exp021_smoke.json` | ✅ 单测 11/11（含 τ=0 前向**与梯度**等价、`L_CC`/`L_SupCon` 集合与数值对照）；smoke 12 配置 **覆盖 117/117**、六臂 `batch_id_hash` 全同、冻结梯度 0、峰值显存 1.17 GB |
| 4 输出隔离 | `exp021_output_isolation.json` | ✅ exp_020 零新写入，全部输出在 `exp021/` 下（另有 `_guard_path()` 代码层强制） |

---

## 7. 复现

```bash
PY=/home/lhdx/miniconda3/envs/lz_env/bin/python
cd /home/lhdx/r08/exp021
$PY exp021_loss_unit_tests.py
$PY exp021_factorial.py --stage batchaudit
CUDA_VISIBLE_DEVICES=0 $PY exp021_factorial.py --stage smoke
for S in 42 43 44; do CUDA_VISIBLE_DEVICES=0 $PY exp021_factorial.py --stage inner --seed $S; done
CUDA_VISIBLE_DEVICES=0 $PY exp021_factorial.py --stage outer --seed 42 --save-ckpt
CUDA_VISIBLE_DEVICES=0 $PY exp021_factorial.py --stage outer --seed 43
CUDA_VISIBLE_DEVICES=0 $PY exp021_factorial.py --stage outer --seed 44
$PY exp021_gate4_isolation.py
```
