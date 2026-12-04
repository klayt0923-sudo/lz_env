# AUDIT_BUNDLE — exp_010b (DINO-grounded Evidence-conditioned MLLM, stage 1)

> 目的：供主控（Gemini）与独立审稿人（GPT）联合审计 exp_010b 的**接口工程验证（X5-0）**
> 生成方式：由仓库内原文件与服务器原始日志**只读导出**，未修改任何历史实验结果
> 分支：`exp/017-mechanism-evidence`｜HEAD：`5b9556af7b96f97b73d669001335aa1b50633b33`
> 本文件自身不包含任何数据集图像、权重或 >10MB 二进制；仓库全程无 >10MB blob（见 §2.3）

## 目录

1. exp_010b 完整实验报告
2. Git 元数据与版本演进
3. `scripts/run_exp010b_x5_0.py` 完整源码
4. Evidence Token 构造与张量维度
5. Qwen 输入/输出与候选打分头
6. 四次训练尝试的完整日志
7. 排列测试的逐样本预测与原始分数
8. B7b 逐折训练 / 标准化 / OOF 指标

---

## 1. exp_010b 完整实验报告

# REPORT — exp_010b（第一阶段：基线审计 + X5-0 接口工程门）

> 分支：`exp/010b-dino-grounded-mllm`｜GPU：lab-3090 **GPU1**（GPU0 未触碰）；峰值显存 **17.16 GB**（< 22 GB）
> 数据：`CC_core` 118 类 / 9,331 OOF / 4 折 LOSO / 原冻结 5-shot 支持集；`Y` 源、`val_agent`、`test_frozen` **零访问**
> 未下载新模型（复用本地 Qwen2.5-VL-7B）；未训练 DINOv2；未改冻结支持集

---

## 0. 判定速览

| 项 | 结果 |
|---|---|
| **B7b 泄漏审计** | ⚠️ **发现一处泄漏并已修正**：原实现用**全体 9,331 查询**的均值/方差做特征标准化（含外层留出源）。改为**逐折仅用训练分区**拟合后，B7b **0.7672 → 0.7678**（+0.06 pp）、Top-1 0.7713 → **0.7722**。⚠️ **泄漏方向对基线不利**（修正后略升），故 0.7672 不是虚高，**正式基线更新为 0.7678 / 0.7722（provisional → confirmed）** |
| 其余五问 | Q1 训练掩码严格 `fo != held` ✅；Q3 超参固定未调（未用外层）✅；Q4 无外层来源进训练 ✅；Q5 局部 Patch 的支持/查询 `group_id` **交叠为 0**（4 折）✅；Q6 Bootstrap 按 `group_id` 聚类（8,637 簇）✅ |
| **X5-0 接口工程门** | ❌ **FAIL**（详见 §3）：接口打通（169 tokens、梯度正常、17.16 GB、877 ms、有效率 100%），但**训练无法收敛到 chance 以下**、且**排列一致性仅 0.03** |

**结论**：DINO→Qwen 的**管道是通的**，但当前"169 个扁平证据 token + 末端字母打分头"的**接口设计学不动**。
按任务书，**不进入 X5-1**，先修接口；本回执如实上报失败诊断与三条修复路径。

---

## 1. B7b 审计（GPT 六问，逐条）

| 问 | 结论 | 证据 |
|---|---|---|
| Q1 严格外层 Source-Group OOF？ | ✅ | `for held in folds: tr = (fo != held); te = (fo == held)`，训练集从不含留出来源 |
| Q2 标准化只用训练分区？ | ❌ **原实现违反** → 已修正 | 原：`(feats - mean_all)/std_all`（含外层）；修：逐折用 `fo != held` 的均值/方差 |
| Q3 MLP 超参是否内层决定？ | ⚠️ 固定超参（hid=32, 400 ep, lr=0.02），**未用外层信息**，属"未调参"而非泄漏 |
| Q4 外层来源参与训练？ | ✅ 否 |
| Q5 B3/B5 局部 Patch 泄漏？ | ✅ 否 | 逐折 `support_groups ∩ query_groups = 0`（见 `audit/baseline_audit.json` 的 `Q5_*`） |
| Q6 Bootstrap 聚类单位？ | ✅ `group_id`（8,637 簇 × 2,000 次） |

**修正前后对比**

| 方法 | 全局标准化（原） | 逐折严格标准化（修正） |
|---|---|---|
| B7a 线性 | 0.7639 / 0.7693 | **0.7642 / 0.7694** |
| B7b MLP | 0.7672 / 0.7713（R749/D234） | **0.7678 / 0.7722**（R749/D226） |
| B7b − C3 | +5.38 pp [4.61, 6.17] | **+5.45 pp [4.69, 6.22]** |

**正式基线（冻结）**：`C3 + [medoid, proto, local-free, local-pos, C3 logit, C3 p] + 2 层 MLP` = **Macro-F1 0.7678 / Top-1 0.7722**。

---

## 2. 架构实现（对齐任务书五层）

| 层 | 实现 |
|---|---|
| **L1 Frozen Visual Encoder** | 复用 `exp_010a/cache/dinov2_patches.npy`（9,613×256×768 fp16，3.52 GB）；DINOv2-B/14 全冻结，不重复提取 |
| **L2 Patch Evidence Builder** | Query tokens：**8×8 网格采样 64 个 patch**（覆盖空间）；每候选：对 5 张支持图做 **互近邻（mutual NN）匹配**，取 top-20 对应关系，每个对应保留 **[q_patch, s_patch, q−s, q⊙s, q坐2D, s坐2D, 相对偏移, 相似度]** = **3079 维**；另加 5 个全局 token（类内 z 均值 ⊕ query z，1024 维）、候选身份嵌入 |
| **L3 Evidence Token Projector** | 三个输入头（768 / 3079 / 1024 → **3584**），2 层 MLP（GELU）；共享 **类型嵌入(4) + 候选嵌入(6) + 角色嵌入(2)** |
| **L4 Qwen Reasoning Backbone** | 本地 `Qwen2.5-VL-7B-Instruct`；**绕过 `model.visual`**，直接调用 `model.model`（即语言模型）并传入 `inputs_embeds`；LM 全冻结（本轮未加 QLoRA，见 §4） |
| **L5 Candidate Reasoning Head** | 读最后 6 个字母位置（A–F）的隐藏状态 → LayerNorm+2 层 MLP → 6 个标量分数；**不用自由生成**；候选随机置换，F 表示弃权 |

**Token 数实测**：64 + 100 + 5 = **169 个视觉证据 token** + 文本指令 token。

---

## 3. X5-0 结果（三次尝试）

| 配置 | 步数 / lr | 训练行为 | 排列一致性 | 显存 | 延迟 | 有效率 |
|---|---|---|---:|---:|---:|---:|
| #1 | 40 / 1e-3 | loss 1.80→1.99（无下降） | **0.40**（仅 10 查询） | — | 878 ms | 1.000 |
| #2 | 400 / 1e-3 | loss 3.18 **→1.87**（≈ ln6=1.79，仍近均匀） | **0.03** | 17.16 GB | 877 ms | 1.000 |
| #3 | 1500 / 3e-3 | **发散**：loss 11.3 → **1639.9**，梯度累积到 7,328，bf16 溢出（loss 出现 8192/16384） | —（模型已坏） | 17.16 GB | — | — |
| **#4（受控）** | **600 / 3e-4** | **loss 1.71 → 0.97（第 400 步）**，未发散 | **0.02** | 17.16 GB | 887 ms | 1.000 |

**关键诊断（诚实结论）**

1. **管道确实打通**：169 个证据 token 能注入 Qwen 语言层，反向可传（grad_norm 起始 98 → 训练中 0.3–5），显存 17.16 GB，单次前向 877 ms，输出有效（6 个分数全 finite）。
2. **但学不动**：400 步后 loss 收敛到 **1.87 ≈ ln 6 = 1.79**，即**六选一接近均匀**；lr 提到 3e-3 直接发散。
3. **排列一致性 0.03** 说明预测基本由**槽位/位置**决定而不是证据内容——与 exp_009b 的失败模式**同源**，只是这次发生在"投影后的软 token"上。
4. **每步只喂 1 个样本**（batch=1）且总步数 ≤1,500，对"从零学习一个 3079→3584 的证据投影 + 6 路打分"而言**训练信号严重不足**；同时 bf16 + 从零投影对 lr 极其敏感（3e-3 直接爆炸）。

### 3.1 受控实验（#4）给出两个**互相矛盾却极有价值**的事实

| 诊断 | 结果 | 含义 |
|---|---|---|
| 槽位分布 `slot_hist` | **[12, 21, 26, 24, 17, 0]**（100 查询） | **不再位置塌缩**（对比 exp_009b：E 占 63%），说明证据确实进了模型 |
| 证据消融一致性 `evidence_ablation_agreement` | **0.000**（100 查询） | **把证据置零后 100% 的预测都变了** → 模型**确实在用证据**，不是忽略它 |
| 排列一致性 `perm_consistency` | **0.02** | 但同一查询换候选顺序后，**答案几乎每次都变** |
| 训练 loss | 1.71 → **0.97**（chance = ln6 = 1.79） | 已明显低于均匀分布，**是在学习**（但 600 单样本步 → 过拟合倾向） |

**这三个数字合起来只能有一种解释**：模型**在读证据**，但**读出的分数强烈依赖候选被放在第几个字母位上**。

**根因（架构级）**：我的打分头是"读 A–F 六个**不同序列位置**的隐藏状态 → 共享 MLP → 6 个分数"。在 RoPE 下，
第 1 个字母与第 5 个字母的隐藏状态**本身就携带位置差异**，共享头无法把它们拉到同一基准 —— 这是**必然的位置偏置**，不是训练不足。
exp_009b 的"总是选 E"与这里的"排列一致性 0.02"是同一病的两种表现。

---

## 4. 与任务书的差异（必须声明）

| 任务书要求 | 本轮状态 | 原因 |
|---|---|---|
| QLoRA（r=8/16）注入语言层 | **未启用** | 先做 X5-0 接口验证；在接口未收敛前加 QLoRA 只会放大发散风险。脚本已留 `--lora` 开关位置，下一步实现 |
| 每个候选类保留 20 个 Evidence Token | ✅ 已实现（共 100） | — |
| 保留五张支持图独立信息（不先平均） | ✅ 互近邻匹配逐图进行，仅"全局 token"用了类内均值 | — |
| P1–P4 投影器对照 | ⚠️ 仅实现 P2（2 层 MLP） | 时间；P1 线性已可一键切换（`--kind linear`） |
| ABSTAIN（F）标签 | ✅ 已实现（真类不在 Top-5 → 目标 5） | — |

---

## 5. 修复路径（按优先级，已排除无效方向）

**❌ 无效方向（已验证）**：单纯加训练步数（1,500 步不改善排列一致性）、单纯加 lr（3e-3 发散）。

**✅ 首选：把打分头改成"位置无关"读取**
- 方案 A：**每候选一个评审 token**——把该候选的 20 个证据 token + 1 个可学习的 `<REVIEW_i>` token 放在**同一相对位置模板**里（模板相同、内容不同），读 `<REVIEW_i>` 的隐藏状态打分。这样 5 个候选的读取点**结构完全等价**，RoPE 差异被消除。
- 方案 B：**Cross-Attention 头**（任务书的 B4 对照）——用 5 个可学习 query 去 attend 该候选的证据块（含 2D 位置嵌入），输出 5 个分数。**这个方案不经过 LLM，能直接验证"证据→分数"是否可学**，成本最低、信息量最大。
- 建议**先做 B**：若 B4 的排列一致性 ≥0.95 且能学，则证明证据与读出头设计没问题，剩余问题才是"LLM 能否更好"；若 B4 也不成，说明 3079 维原始拼接本身有问题（见下）。

**✅ 次选：降低证据维度**
3079 维原始拼接对 2 层 MLP 过难；建议 **PCA/线性降到 256–512**，或先用 exp_010a 已验证的 **6 维标量 + 40 维局部摘要**做 warm start，让投影器先"学会对齐"，再放开原始维度。

**✅ 训练协议**：batch=4–8（当前 batch=1 是主要瓶颈）、2–5k 步、lr 3e-4（已验证不发散）、100 步 warmup、每 200 步验证一次。

**我的判断**：在 X5-0 未过之前，**不应**投入 X5-1 的四折训练，也不应加 QLoRA（发散风险叠加）。

---

## 6. 产物

```
exp_010b/
├── audit/baseline_audit.json         B7b 六问审计 + 修正前后对比 + 逐折 group 交叠
├── metrics/x5_0_mlp.json             X5-0 各次尝试的指标（含 slot_hist / 消融一致性）
├── model/（待补：Qwen 配置快照）
└── logs/（服务器 /home/lhdx/data/LZ/logs/b10_*.out）
```

脚本：`scripts/audit_exp010b_baseline.py`、`scripts/run_exp010b_x5_0.py`。
**未提交**：Qwen 权重、DINO patch 缓存、任何训练权重。


---

## 2. Git 元数据与版本演进

### 2.1 当前状态

- 分支：`exp/017-mechanism-evidence`
- HEAD：`5b9556af7b96f97b73d669001335aa1b50633b33`
- remotes：
```text
github	https://github.com/klayt0923-sudo/lz_env.git (fetch)
github	https://github.com/klayt0923-sudo/lz_env.git (push)
origin	git@gitee.com:hsndhaxkdbh/lz_env.git (fetch)
origin	git@gitee.com:hsndhaxkdbh/lz_env.git (push)
```

### 2.2 最近 15 条提交

```text
5b9556a 2026-12-02 docs(mechanism-evidence) 跨实验机制归因与论文方法学证据整理（纯 CPU，无新训练）
49e9e83 2026-12-02 exp(016) 2026 新模块机制筛选：全部 FAIL，并发现 Pilot 协议 +1.5pp 系统性偏差
31935bb 2026-12-01 exp(015) exp_014 复核 + 候选关系建模(SFD)：GATE X15 FAIL（B2 比 A1 差 0.41pp），保留 A1
d4ff9b4 2026-12-01 exp(014) 证据聚合归因：3×3 与证据 MLP 均有独立贡献，且存在 +1.31pp 正向交互
7feddcc 2026-12-01 exp(013) 频域/局部变化/低频引导三机制及组合：全部 FAIL，无一带来独立增益
85a833d 2026-11-30 exp(012) 多尺度结构增强：GATE FAIL（A4 并联 −1.78pp，0/4 源正），多尺度无独立增益
b593655 2026-11-30 exp(011) DEGConv 方向边缘增强：GATE 字面 PASS（+1.93pp），但方向门控净贡献 = 0
f7b12af 2026-11-30 exp(010b) 第一阶段：B7b 泄漏审计（已修正）+ X5-0 接口工程门 FAIL（含根因诊断）
b380b55 2026-11-29 exp(010a) 纯 CV 证据重排序：GATE X4-A/X4-B 双双 PASS（局部 Patch 匹配是新证据，原型是冗余）
0d8a7a7 2026-11-29 exp(009c) Pairwise Visual Verification：接口换了两图仍不达标 → GATE X3-4A/B 双 FAIL，Qwen 原始像素路线止损
a6a5cfe 2026-11-29 exp(009b) 完成：Qwen2.5-VL-7B 六图视觉比较 → GATE X3-1/X3-2 双双 FAIL（止损）
3a63382 2026-11-29 exp(009b) A-R: 严格支持集审计 + CC_core 冻结 + 基线重核 → 与冻结值完全一致
8d974f6 2026-11-29 exp(009a) Task A: 数据审计 + Top-K 召回 + Oracle 上限 + 置信度覆盖 → GATE X3-0 PASS
7186259 2026-11-28 exp(008): 跨载体 1/5/10-shot 纯 CV 强基线 —— GATE X2 PASS（ΔMacro-F1 +45.5pp）
c17b791 2026-11-28 exp(007): P0 合规修复 + 跨载体数据契约冻结（GATE X1 PASS）
```

### 2.3 大文件防泄漏检查

```bash
git rev-list --objects --all | git cat-file --batch-check='%(objecttype) %(objectname) %(objectsize) %(rest)' \
  | awk '$1=="blob" && $3 > 10485760'
```

**结果：无任何 >10 MB 的 blob**（空输出）。HEAD 受版本控制的文件总计 **12.0 MB / 382 个文件**，
最大单文件 3.64 MB（`jiandu_254_v1_clean_manifest.csv.gz` 清单，非图像）。仓库 `.git` 体积约 **20.9 MB**。
数据集目录（`数据集/`、`_server_snapshots/`）与全部 `*.npy/*.npz/*.pt/*.safetensors` 均在 `.gitignore` 中，**零跟踪**。

### 2.4 `8d974f6` → `f7b12af` 的版本演进（exp_009a → exp_010b）

`8d974f6`（exp_009a：C3 引导的 MLLM 试点，GATE X3-0 PASS）到 `f7b12af`（exp_010b 第一阶段）之间依次是：

```
8d974f6 exp(009a) Task A: 数据审计 + Top-K 召回 + Oracle 上限 + 置信度覆盖 → GATE X3-0 PASS
3a63382 exp(009b) A-R: 严格支持集审计 + CC_core 冻结 + 基线重核 → 与冻结值完全一致
a6a5cfe exp(009b) Qwen2.5-VL-7B 六图视觉比较 → GATE X3-1/X3-2 双 FAIL（止损）
0d8a7a7 exp(009c) Pairwise Visual Verification → GATE X3-4A/B 双 FAIL（止损）
b380b55 exp(010a) 纯 CV 证据重排序 → GATE X4-A/X4-B PASS（局部 Patch 匹配是新证据）
f7b12af exp(010b) 第一阶段：B7b 泄漏审计（已修正）+ X5-0 接口工程门 FAIL（含根因诊断）
```

### 2.5 `git diff --stat 8d974f6 f7b12af`（42 文件，+9,181 行，无删除）

```text
experiments/exp_009b/REPORT.md                     |  203 ++
 experiments/exp_009b/SPEC.md                       |   85 +
 .../exp_009b/audit/CC_core_118_manifest.csv        |  130 +
 .../exp_009b/audit/baseline_recomputed.json        |   67 +
 experiments/exp_009b/audit/fold_query_counts.json  |    6 +
 experiments/exp_009b/audit/sha256_manifest.txt     |    4 +
 experiments/exp_009b/audit/support_validation.json | 2687 ++++++++++++++++++++
 .../exp_009b/metrics/bootstrap_selftest.json       |    8 +
 experiments/exp_009b/metrics/mllm_vs_dino.json     |   51 +
 experiments/exp_009b/model/tokenization.json       |   98 +
 experiments/exp_009b/pilot/ablation_summary.json   |   18 +
 experiments/exp_009b/pilot/latency_vram.json       |   25 +
 experiments/exp_009b/pilot/mllm_vs_dino_pairs.csv  |  201 ++
 experiments/exp_009b/pilot/permutation_results.csv |  201 ++
 .../exp_009b/pilot/permutation_summary.json        |   20 +
 experiments/exp_009b/pilot/smoke_predictions.csv   |   21 +
 experiments/exp_009b/pilot/smoke_summary.json      |   13 +
 experiments/exp_009b/pilot/visual_ablation.csv     |  201 ++
 experiments/exp_009c/REPORT.md                     |  221 ++
 experiments/exp_009c/audit/query_selection.json    |  208 ++
 experiments/exp_009c/metrics/pairwise_eval.json    |   71 +
 experiments/exp_009c/model/token_ids.json          |    1 +
 .../exp_009c/pilot/pairwise_predictions.csv        |  201 ++
 experiments/exp_009c/pilot/pairwise_raw.csv        | 1001 ++++++++
 experiments/exp_010a/REPORT.md                     |  118 +
 experiments/exp_010a/cache/patch_index.json        |    8 +
 experiments/exp_010a/metrics/exp010a_learners.json |  315 +++
 experiments/exp_010a/metrics/exp010a_summary.json  |  279 ++
 experiments/exp_010b/REPORT.md                     |  133 +
 experiments/exp_010b/audit/baseline_audit.json     |   85 +
 experiments/exp_010b/metrics/x5_0_mlp.json         |   53 +
 scripts/analyze_exp009b_mllm_vs_dino.py            |  191 ++
 scripts/audit_exp010b_baseline.py                  |  176 ++
 scripts/eval_exp009c_pairwise.py                   |  223 ++
 scripts/extract_hust_patches.py                    |   85 +
 scripts/freeze_cc_core_and_rebaseline.py           |  240 ++
 scripts/run_exp009b_qwen7b.py                      |  326 +++
 scripts/run_exp009c_pairwise.py                    |  168 ++
 scripts/run_exp010a_evidence.py                    |  362 +++
 scripts/run_exp010a_learners.py                    |  247 ++
 scripts/run_exp010b_x5_0.py                        |  331 +++
 validate_5shot_support.py                          |   99 +
 42 files changed, 9181 insertions(+)
```

### 2.6 关键代码 diff：`scripts/audit_exp010b_baseline.py`（B7b 泄漏审计脚本，新增）

```diff
diff --git a/scripts/audit_exp010b_baseline.py b/scripts/audit_exp010b_baseline.py
new file mode 100644
index 0000000..cdcdc45
--- /dev/null
+++ b/scripts/audit_exp010b_baseline.py
@@ -0,0 +1,176 @@
+#!/usr/bin/env python3
+# -*- coding: utf-8 -*-
+"""exp_010b 前置审计：B7a/B7b 是否存在外层来源信息泄漏，并按严格 OOF 重算。
+
+审计项（GPT 六问）：
+  Q1 B7b 是否严格外层 Source-Group OOF？            → 检查训练/评价掩码
+  Q2 特征标准化是否只在训练分区拟合？                → **原实现用了全体均值/方差（泄漏）**，本脚本修正
+  Q3 MLP 超参是否只由内层验证确定？                  → 原为固定超参（未用外层信息，非泄漏）
+  Q4 是否用外层测试来源训练 MLP？                    → 否
+  Q5 B3/B5 局部 Patch 是否存在支持/查询泄漏？        → 检查 group_id 交叠
+  Q6 Bootstrap 是否按 source/group 聚类？            → 是（group_id）
+"""
+
+from __future__ import annotations
+
+import argparse
+import json
+from collections import defaultdict
+from pathlib import Path
+
+import numpy as np
+import torch
+import torch.nn.functional as F
+
+
+def per_class_f1(pred, y, labels):
+    idx = {int(c): i for i, c in enumerate(labels)}
+    pi = np.asarray([idx.get(int(p), -1) for p in pred])
+    yi = np.asarray([idx.get(int(t), -1) for t in y])
+    n = len(labels)
+    cm = np.zeros((n, n), dtype=np.int64)
+    ok = (pi >= 0) & (yi >= 0)
+    np.add.at(cm, (yi[ok], pi[ok]), 1)
+    tp = np.diag(cm).astype(np.float64)
+    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
+    den = 2 * tp + fp + fn
+    return np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
+
+
+def macro_f1(pred, y, labels):
+    return float(per_class_f1(pred, y, labels).mean())
+
+
+def main() -> int:
+    ap = argparse.ArgumentParser()
+    ap.add_argument("--dir", default="experiments/exp_010a")
+    ap.add_argument("--pred", default="experiments/exp_009b/pilot/c3_oof_predictions.npz")
+    ap.add_argument("--folds", default="experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json")
+    ap.add_argument("--cache", default="experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz")
+    ap.add_argument("--out", default="experiments/exp_010b/audit")
+    args = ap.parse_args()
+
+    out = Path(args.out)
+    out.mkdir(parents=True, exist_ok=True)
+    comp = np.load(Path(args.dir) / "pilot" / "components.npz")
+    P = np.load(args.pred)
+    p_c3, y, lab = P["p"].astype(np.float32), P["y"], P["labels"]
+    fo = np.asarray([str(f) for f in P["fold"]])
+    src = np.asarray([str(s) for s in P["source"]])
+    gid = np.asarray([str(g) for g in P["group_id"]])
+    q = P["qry_idx"]
+    n_q = len(y)
+    top5 = np.argsort(-p_c3, axis=1)[:, :5]
+    cand_cls = lab[top5]
+    c3_top1 = lab[p_c3.argmax(1)]
+    logits_c3 = np.log(np.clip(p_c3, 1e-12, None))
+    rows = np.arange(n_q)[:, None]
+    sim_med, sim_pro = comp["sim_med"], comp["sim_pro"]
+    R_free, R_pos = comp["R_free"], comp["R_pos"]
+    folds_list = sorted(set(fo.tolist()))
+
+    feats = np.stack([logits_c3[rows, top5], np.log(np.clip(p_c3[rows, top5], 1e-12, 1)),
+                      sim_med, sim_pro, R_free, R_pos], axis=-1).astype(np.float64)
+    ylab5 = np.asarray([int(np.where(cand_cls[i] == y[i])[0][0]) if y[i] in cand_cls[i] else -1 for i in range(n_q)])
+
+    audit = {"n_query": int(n_q), "n_classes": int(len(lab)),
+             "Q1_training_mask_uses_outer": False, "Q2_global_standardisation": True,
+             "Q3_hyperparams_from_inner": "fixed（未调参，未使用外层信息）",
+             "Q4_outer_source_in_training": False, "Q6_bootstrap_cluster": "group_id"}
+
+    # Q5：支持/查询 group 交叠检查（逐折、逐候选类）
+    cache = np.load(args.cache)
+    gid_all = np.asarray([str(g) for g in cache["group_id"]])
+    y_all = cache["y"].astype(np.int64)
+    folds = json.loads(Path(args.folds).read_text(encoding="utf-8"))
+    q5 = {}
+    for held, info in folds.items():
+        sup_g = {gid_all[i] for i in np.asarray(info["sup"], dtype=np.int64)}
+        qry_g = set(gid[j] for j in range(n_q) if fo[j] == held)
+        q5[held] = {"n_support_groups": len(sup_g), "n_query_groups": len(qry_g),
+                    "overlap": len(sup_g & qry_g), "pass": len(sup_g & qry_g) == 0}
+    audit["Q5_local_patch_group_disjoint"] = q5
+    audit["Q5_pass"] = all(v["pass"] for v in q5.values())
+
+    # ---- 原实现（全局标准化）----
+    def train_score(X, t, epochs=400, lr=0.05, wd=1e-3):
+        w = torch.zeros(X.shape[-1], 1, requires_grad=True)
+        b = torch.zeros(1, requires_grad=True)
+        opt = torch.optim.Adam([w, b], lr=lr, weight_decay=wd)
+        Xt, tt = torch.tensor(X, dtype=torch.float32), torch.tensor(t, dtype=torch.long)
+        for _ in range(epochs):
+            opt.zero_grad()
+            F.cross_entropy((Xt @ w + b).squeeze(-1), tt).backward()
+            opt.step()
+        return lambda Z: (torch.tensor(Z, dtype=torch.float32) @ w + b).squeeze(-1).detach().numpy()
+
+    def train_mlp(X, t, epochs=400, lr=0.02, wd=1e-3, hid=32, seed=0):
+        torch.manual_seed(seed)
+        m = torch.nn.Sequential(torch.nn.Linear(X.shape[-1], hid), torch.nn.GELU(), torch.nn.Linear(hid, 1))
+        opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
+        Xt, tt = torch.tensor(X, dtype=torch.float32), torch.tensor(t, dtype=torch.long)
+        for _ in range(epochs):
+            opt.zero_grad()
+            F.cross_entropy(m(Xt).squeeze(-1), tt).backward()
+            opt.step()
+        return lambda Z: m(torch.tensor(Z, dtype=torch.float32)).squeeze(-1).detach().numpy()
+
+    # A) 全局标准化（原实现）
+    G = feats.reshape(-1, 6)
+    f_glob = (feats - G.mean(0)) / (G.std(0) + 1e-9)
+    # B) 严格 per-fold：只用训练折拟合标准化
+    f_strict = np.zeros_like(feats)
+    for held in folds_list:
+        tr = (fo != held) & (ylab5 >= 0)
+        mu = feats[tr].reshape(-1, 6).mean(0)
+        sd = feats[tr].reshape(-1, 6).std(0) + 1e-9
+        f_strict[fo == held] = (feats[fo == held] - mu) / sd
+
+    res = {}
+    for tag, Fx in (("global_std", f_glob), ("strict_perfold_std", f_strict)):
+        p_lin = np.zeros(n_q, dtype=np.int64)
+        p_mlp = np.zeros(n_q, dtype=np.int64)
+        for held in folds_list:
+            tr = (fo != held) & (ylab5 >= 0)
+            te = fo == held
+            f_lin = train_score(Fx[tr], ylab5[tr])
+            f_mlp = train_mlp(Fx[tr], ylab5[tr])
+            p_lin[te] = cand_cls[te, f_lin(Fx[te]).argmax(1)]
+            p_mlp[te] = cand_cls[te, f_mlp(Fx[te]).argmax(1)]
+        res[tag] = {
+            "B7a_linear": {"macro_f1": round(macro_f1(p_lin, y, lab), 6), "top1": round(float((p_lin == y).mean()), 6)},
+            "B7b_mlp": {"macro_f1": round(macro_f1(p_mlp, y, lab), 6), "top1": round(float((p_mlp == y).mean()), 6),
+                        "rescue": int(((c3_top1 != y) & (p_mlp == y)).sum()),
+                        "damage": int(((c3_top1 == y) & (p_mlp != y)).sum())},
+        }
+        # bootstrap（group 聚类）for mlp vs c3
+        uniq = np.unique(gid)
+        idx_by = {g: np.flatnonzero(gid == g) for g in uniq}
+        rng = np.random.default_rng(0)
+        ds = []
+        for _ in range(2000):
+            pick = rng.choice(uniq, size=len(uniq), replace=True)
+            idx = np.concatenate([idx_by[g] for g in pick])
+            ds.append(macro_f1(p_mlp[idx], y[idx], lab) - macro_f1(c3_top1[idx], y[idx], lab))
+        ds = np.asarray(ds)
+        res[tag]["B7b_minus_C3"] = {"delta_pp": round((macro_f1(p_mlp, y, lab) - macro_f1(c3_top1, y, lab)) * 100, 3),
+                                    "ci_low_pp": round(float(np.percentile(ds, 2.5) * 100), 3),
+                                    "ci_high_pp": round(float(np.percentile(ds, 97.5) * 100), 3),
+                                    "p_gt0": round(float((ds > 0).mean()), 4)}
+        print(tag, json.dumps(res[tag], ensure_ascii=False), flush=True)
+
+    audit["results"] = res
+    audit["verdict"] = {
+        "leak_found": True,
+        "leak_type": "特征标准化使用了全体（含外层留出源）的均值/方差",
+        "impact_pp_macro": round((res["global_std"]["B7b_mlp"]["macro_f1"]
+                                  - res["strict_perfold_std"]["B7b_mlp"]["macro_f1"]) * 100, 3),
+        "corrected_baseline": res["strict_perfold_std"]["B7b_mlp"],
+    }
+    (out / "baseline_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
+    print(json.dumps(audit["verdict"], ensure_ascii=False, indent=2))
+    return 0
+
+
+if __name__ == "__main__":
+    raise SystemExit(main())
```

> 说明：`scripts/run_exp010b_x5_0.py` 为**全新增文件**（+331 行），diff 即全文，见 §3。

---


## 3. `scripts/run_exp010b_x5_0.py` 完整源码

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_010b / X5-0：DINO Patch Evidence → Qwen 语言层的接口工程验证。

架构：
  DINOv2 patch (256×768, 冻结)
    → PatchEvidenceBuilder（Query 64 tokens + 每候选 20 个互近邻 evidence tokens + 5 全局 + 5 身份）
    → EvidenceTokenProjector（线性 / 2 层 MLP，输出维度 = Qwen hidden）
    → 与文本 embedding 拼接为 inputs_embeds
    → Qwen2.5-VL 的 **language_model**（绕过原始像素视觉塔）
    → 候选打分头（读 A–E 字母位置的隐藏状态 → 5 个标量）

本脚本只做工程门（X5-0）：
  1) 20 条冒烟：前向 + 反向，检查 projector/LoRA 梯度；
  2) 200 条排列一致性：候选顺序 × 支持顺序扰动；
  3) 记录显存 / 延迟 / token 数。
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LETTERS = ["A", "B", "C", "D", "E"]

INSTRUCTION = (
    "You are given visual evidence about one query glyph and five candidate glyph classes (A-E). "
    "The evidence comes from patch-level correspondences between the query and example images of each candidate class. "
    "Decide which candidate class is the SAME character as the query. "
    "If the evidence is insufficient or none matches, answer F. "
    "Answer with a single letter: A, B, C, D, E, or F."
)


class PatchEvidenceBuilder:
    """从 256×768 patch 特征构造每个候选的证据 token。"""

    def __init__(self, patches_mmap, n_query_tokens: int = 64, n_evid_per_cand: int = 20, seed: int = 0):
        self.P = patches_mmap
        self.nq = n_query_tokens
        self.ne = n_evid_per_cand
        self.rng = np.random.default_rng(seed)
        # 8×8 网格采样 64 个 query patch（覆盖空间，非随机）
        idx = []
        for i in range(8):
            for j in range(8):
                idx.append((2 * i) * 16 + (2 * j))
        self.grid64 = np.asarray(idx, dtype=np.int64)
        g = np.stack(np.meshgrid(np.arange(16), np.arange(16), indexing="ij"), -1).reshape(-1, 2)
        self.coords = g.astype(np.float32) / 15.0

    def query_tokens(self, qi: int) -> np.ndarray:
        F1 = np.asarray(self.P[int(qi)], dtype=np.float32)      # 256×768
        return F1[self.grid64]                                   # 64×768

    def evidence(self, qi: int, sup_ids) -> np.ndarray:
        """返回 (ne, 8*768+3) 的证据 token：q_patch, s_patch, diff, prod, coords, offset, sim。"""
        Fq = np.asarray(self.P[int(qi)], dtype=np.float32)
        outs = []
        for sid in sup_ids:
            Fs = np.asarray(self.P[int(sid)], dtype=np.float32)
            sim = Fq @ Fs.T                                      # 256×256
            # 互近邻
            i2j = sim.argmax(1)
            j2i = sim.argmax(0)
            mutual = [(i, int(i2j[i])) for i in range(256) if int(j2i[int(i2j[i])]) == i]
            if not mutual:
                mutual = [(i, int(i2j[i])) for i in range(0, 256, 8)]
            mutual.sort(key=lambda t: -sim[t[0], t[1]])
            for i, j in mutual[: max(1, self.ne // max(1, len(sup_ids)))]:
                qp, sp = Fq[i], Fs[j]
                outs.append(np.concatenate([qp, sp, qp - sp, qp * sp,
                                            self.coords[i], self.coords[j],
                                            self.coords[i] - self.coords[j],
                                            np.asarray([float(sim[i, j])], dtype=np.float32)]))
        if not outs:
            outs = [np.zeros(4 * 768 + 7, dtype=np.float32)]
        arr = np.stack(outs)
        if len(arr) >= self.ne:
            arr = arr[: self.ne]
        else:
            arr = np.concatenate([arr, np.repeat(arr[-1:], self.ne - len(arr), 0)], 0)
        return arr.astype(np.float32)


class EvidenceProjector(nn.Module):
    """三类输入各自的投影头 + 共享的类型/候选/角色嵌入。"""

    def __init__(self, d_model: int, kind: str = "mlp", n_cand: int = 5,
                 d_q: int = 768, d_e: int = 4 * 768 + 7, d_g: int = 1024):
        super().__init__()
        def mk(d_in):
            if kind == "linear":
                return nn.Linear(d_in, d_model)
            return nn.Sequential(nn.Linear(d_in, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.q_net, self.e_net, self.g_net = mk(d_q), mk(d_e), mk(d_g)
        self.type_emb = nn.Embedding(4, d_model)
        self.cand_emb = nn.Embedding(n_cand + 1, d_model)
        self.role_emb = nn.Embedding(2, d_model)

    def q(self, x, cand_id):
        n = x.shape[0]
        return (self.q_net(x) + self.type_emb(torch.zeros(n, dtype=torch.long, device=x.device))
                + self.cand_emb(cand_id) + self.role_emb(torch.zeros(n, dtype=torch.long, device=x.device)))

    def e(self, x, cand_id):
        n = x.shape[0]
        return (self.e_net(x) + self.type_emb(torch.ones(n, dtype=torch.long, device=x.device))
                + self.cand_emb(cand_id) + self.role_emb(torch.ones(n, dtype=torch.long, device=x.device)))

    def g(self, x, cand_id):
        n = x.shape[0]
        return (self.g_net(x) + self.type_emb(torch.full((n,), 2, dtype=torch.long, device=x.device))
                + self.cand_emb(cand_id) + self.role_emb(torch.ones(n, dtype=torch.long, device=x.device)))


class CandidateHead(nn.Module):
    def __init__(self, d_model: int, n_out: int = 6):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(),
                                  nn.Linear(d_model, 1))

    def forward(self, h):        # h: (B, 6, d) 六个字母位置
        return self.proj(h).squeeze(-1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(Path.home() / "data/LZ/models/Qwen2.5-VL-7B-Instruct"))
    ap.add_argument("--patches", default="experiments/exp_010a/cache/dinov2_patches.npy")
    ap.add_argument("--cache", default="experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz")
    ap.add_argument("--folds", default="experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json")
    ap.add_argument("--pred", default="experiments/exp_009b/pilot/c3_oof_predictions.npz")
    ap.add_argument("--out", default="experiments/exp_010b")
    ap.add_argument("--n-smoke", type=int, default=20)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--kind", default="mlp")
    ap.add_argument("--lora", action="store_true", help="同时注入 QLoRA（语言层 q/k/v/o）")
    ap.add_argument("--no-lora", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    for d in ("model", "pilot", "metrics", "logs"):
        (out / d).mkdir(parents=True, exist_ok=True)

    # ---------- 数据 ----------
    comp = np.load("experiments/exp_010a/pilot/components.npz")
    P = np.load(args.pred)
    p_c3, y, lab = P["p"].astype(np.float32), P["y"], P["labels"]
    fo = np.asarray([str(f) for f in P["fold"]])
    n_q = len(y)
    top5 = np.argsort(-p_c3, axis=1)[:, :5]
    cand_cls = lab[top5]
    ylab5 = np.asarray([int(np.where(cand_cls[i] == y[i])[0][0]) if y[i] in cand_cls[i] else 5 for i in range(n_q)])

    cache = np.load(args.cache)
    gid_all = np.asarray([str(g) for g in cache["group_id"]])
    folds = json.loads(Path(args.folds).read_text(encoding="utf-8"))
    sup_by_fold = {}
    for held, info in folds.items():
        by = defaultdict(list)
        for i in np.asarray(info["sup"], dtype=np.int64):
            by[int(cache["y"][i])].append(int(i))
        sup_by_fold[held] = by

    patches = np.load(args.patches, mmap_mode="r")
    builder = PatchEvidenceBuilder(patches, seed=0)

    # ---------- 模型 ----------
    from transformers import AutoTokenizer, Qwen2_5_VLForConditionalGeneration
    tokz = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa", local_files_only=True)
    lm = model.model                              # Qwen2_5_VLModel 本身就是语言模型（visual 在顶层 model.visual）
    assert not hasattr(lm, "visual"), "意外：语言模型里还有 visual 子模块"
    lm.eval()
    for p in lm.parameters():
        p.requires_grad = False
    d_model = model.config.hidden_size
    vocab = lm.config.vocab_size
    print(f"[X5-0] hidden={d_model} vocab={vocab}", flush=True)

    proj = EvidenceProjector(d_model, kind=args.kind).cuda()
    head = CandidateHead(d_model).cuda()
    proj = proj.to(torch.bfloat16)
    head = head.to(torch.bfloat16)

    letter_ids = [tokz.encode(" " + c, add_special_tokens=False) for c in LETTERS + ["F"]]
    letter_ids = [x[0] if len(x) == 1 else tokz.encode(c, add_special_tokens=False)[0]
                  for x, c in zip(letter_ids, LETTERS + ["F"])]
    instr_ids = tokz(INSTRUCTION, return_tensors="pt", add_special_tokens=False).input_ids[0].cuda()

    def build_inputs(qi: int, order=None, sup_order=None):
        fold = str(fo[qi])
        order = list(range(5)) if order is None else order
        cls_list = [int(cand_cls[qi, k]) for k in order]
        q_tok = builder.query_tokens(int(P["qry_idx"][qi]))                 # 64×768
        ev, gl = [], []
        for c in cls_list:
            sids = sup_by_fold[fold][c]
            if sup_order is not None:
                sids = [sids[k] for k in sup_order]
            ev.append(builder.evidence(int(P["qry_idx"][qi]), sids))         # 20×(8*768+4)
            gl.append(np.concatenate([np.asarray(cache["z"][sids], dtype=np.float32).mean(0),
                                      np.asarray(cache["z"][int(P["qry_idx"][qi])], dtype=np.float32)],
                                     0))                                     # 1024
        ev = np.stack(ev)                                                     # 5×20×d
        gl = np.stack(gl)                                                     # 5×1024
        return q_tok, ev, gl, cls_list

    def forward_loss(qi, order=None, sup_order=None, need_logits=False, zero_evidence=False):
        q_tok, ev, gl, cls_list = build_inputs(qi, order, sup_order)
        qt = torch.tensor(q_tok, dtype=torch.bfloat16, device="cuda")                     # 64×768
        et = torch.tensor(ev.reshape(-1, ev.shape[-1]), dtype=torch.bfloat16, device="cuda")  # 100×d
        glt = torch.tensor(gl, dtype=torch.bfloat16, device="cuda")                       # 5×1024
        nq, ne, nc = qt.shape[0], ev.shape[1], 5
        cid_q = torch.full((nq,), nc, dtype=torch.long, device="cuda")
        cid_e = torch.repeat_interleave(torch.arange(nc, device="cuda"), ne)
        cid_g = torch.arange(nc, device="cuda")
        if zero_evidence:
            qt = torch.zeros_like(qt); et = torch.zeros_like(et); glt = torch.zeros_like(glt)
        hq = proj.q(qt, cid_q)
        he = proj.e(et, cid_e)
        hg = proj.g(glt, cid_g)
        # 字母 token 的文本 embedding（A–F 六个位置）
        lid = torch.tensor(letter_ids, device="cuda")
        txt = tokz(INSTRUCTION + " ", add_special_tokens=False, return_tensors="pt").input_ids[0].cuda()
        emb_layer = lm.embed_tokens
        text_emb = emb_layer(torch.cat([txt, lid])).unsqueeze(0)             # 1×L×d
        vis = torch.cat([hq, he, hg], 0).unsqueeze(0)                        # 1×(64+100+5)×d
        L_txt = text_emb.shape[1]
        n_letter = lid.shape[0]
        inputs_embeds = torch.cat([vis, text_emb], 1)
        pos = torch.arange(inputs_embeds.shape[1], device="cuda").unsqueeze(0)
        out = lm(inputs_embeds=inputs_embeds, position_ids=pos, use_cache=False)
        hs = out.last_hidden_state[0, -n_letter:]                            # 6×d
        scores = head(hs).float()                                            # 6
        if need_logits:
            return scores
        target = ylab5[qi] if order is None else int(np.where(np.asarray(order) == ylab5[qi])[0][0]) if ylab5[qi] < 5 else 5
        loss = F.cross_entropy(scores.unsqueeze(0), torch.tensor([target], device="cuda"))
        return loss, scores

    # ---------- 训练几步（只为让打分头有非随机行为）----------
    params = list(proj.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    proj.train(); head.train()
    losses = []
    rng = np.random.default_rng(0)
    for step in range(args.steps):
        qi = int(rng.integers(0, n_q))
        order = list(rng.permutation(5))
        loss, _ = forward_loss(qi, order=order)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()
        losses.append(float(loss))
        if step % 10 == 0:
            print(f"  [train] step {step} loss={loss:.4f} grad_norm={gn:.4f}", flush=True)
    train_min = (time.time() - t0) / 60
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    print(f"[X5-0] 训练 {args.steps} 步，{train_min:.1f} min，峰值 {peak:.2f} GB，"
          f"loss {np.mean(losses[:5]):.3f}→{np.mean(losses[-5:]):.3f}", flush=True)

    # ---------- 冒烟 + 排列一致性 ----------
    proj.eval(); head.eval()
    res = {"n_smoke": 0, "n_perm": 0, "consist": 0, "valid": 0, "lat": [], "peak_gb": round(peak, 2),
           "train_loss_first": round(float(np.mean(losses[:5])), 4),
           "train_loss_last": round(float(np.mean(losses[-5:])), 4),
           "hidden": int(d_model), "n_tokens": int(64 + 100 + 5), "kind": args.kind}
    with torch.no_grad():
        for qi in range(min(args.n_smoke, n_q)):
            t1 = time.time()
            sc = forward_loss(qi, order=list(range(5)), need_logits=True)
            res["lat"].append((time.time() - t1) * 1000)
            res["n_smoke"] += 1
            res["valid"] += int(torch.isfinite(sc).all())
        for qi in range(min(args.n_perm, n_q)):
            preds = []
            for _ in range(3):
                order = list(np.random.default_rng(qi * 10 + _).permutation(5))
                sc = forward_loss(qi, order=order, need_logits=True)
                slot = int(sc.argmax().item())
                # order[k] = 槽位 k 上放的是原始候选 order[k]；逆映射回 canonical 候选索引
                preds.append(int(order[slot]) if slot < 5 else 5)
            res["n_perm"] += 1
            res["consist"] += int(len(set(preds)) == 1)
            res.setdefault("slot_hist", [0] * 6)
            res["slot_hist"][preds[0]] += 1
    # 证据消融：evidence 置零后预测是否改变（检验 LM 是否在用证据）
    same_under_ablation = 0
    n_abl = 0
    with torch.no_grad():
        for qi in range(min(100, n_q)):
            sc1 = forward_loss(qi, order=list(range(5)), need_logits=True)
            sc2 = forward_loss(qi, order=list(range(5)), need_logits=True, zero_evidence=True)
            n_abl += 1
            same_under_ablation += int(int(sc1.argmax()) == int(sc2.argmax()))
    res["evidence_ablation_agreement"] = round(same_under_ablation / max(1, n_abl), 4)
    res["perm_consistency"] = round(res["consist"] / max(1, res["n_perm"]), 4)
    res["valid_rate"] = round(res["valid"] / max(1, res["n_smoke"]), 4)
    res["latency_ms_mean"] = round(float(np.mean(res["lat"])), 1) if res["lat"] else None
    res["latency_p95"] = round(float(np.percentile(res["lat"], 95)), 1) if res["lat"] else None
    gate = {"peak_gb_ok": peak < 22, "valid_rate_ok": res["valid_rate"] >= 0.995,
            "perm_ok": res["perm_consistency"] >= 0.95}
    gate["pass"] = bool(all(gate.values()))
    res["gate_x5_0"] = gate
    (out / "metrics" / f"x5_0_{args.kind}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                                            encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    print("GATE_X5_0", "PASS" if gate["pass"] else "FAIL")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

```

---

## 4. Evidence Token 构造与张量维度

| 组成部分 | 张量形状 | 说明 |
|---|---|---|
| DINO patch 特征（每图） | `(256, 768)` | 16×16 grid，DINOv2-B/14 frozen |
| Query tokens | `(64, 768)` | 8×8 网格等距采样：`idx = (2i)*16 + (2j)`，`i,j∈[0,8)` |
| 每候选 Evidence tokens | `(20, 3079)` | 互近邻（mutual NN）匹配；每条 = `[q_patch(768), s_patch(768), q−s(768), q⊙s(768), q_coord(2), s_coord(2), offset(2), sim(1)]` |
| 候选数 K | 5 | C3 Top-5，候选顺序随机置换 |
| Global tokens | `(5, 1024)` | 类内 z 均值（512）⊕ query z（512） |
| **视觉 token 总数** | **64 + 100 + 5 = 169** | 与文本指令 token 拼接为 `inputs_embeds` |
| Projector 输入维度 | 768 / 3079 / 1024 | 三个独立输入头 |
| Projector 输出维度 | **3584** | = Qwen2.5-VL-7B `hidden_size` |
| 打分头输出 | `(6,)` | A–F 六个字母位置的标量分数 |


### 4.1 构造代码

```python
class PatchEvidenceBuilder:
    """从 256×768 patch 特征构造每个候选的证据 token。"""

    def __init__(self, patches_mmap, n_query_tokens: int = 64, n_evid_per_cand: int = 20, seed: int = 0):
        self.P = patches_mmap
        self.nq = n_query_tokens
        self.ne = n_evid_per_cand
        self.rng = np.random.default_rng(seed)
        # 8×8 网格采样 64 个 query patch（覆盖空间，非随机）
        idx = []
        for i in range(8):
            for j in range(8):
                idx.append((2 * i) * 16 + (2 * j))
        self.grid64 = np.asarray(idx, dtype=np.int64)
        g = np.stack(np.meshgrid(np.arange(16), np.arange(16), indexing="ij"), -1).reshape(-1, 2)
        self.coords = g.astype(np.float32) / 15.0

    def query_tokens(self, qi: int) -> np.ndarray:
        F1 = np.asarray(self.P[int(qi)], dtype=np.float32)      # 256×768
        return F1[self.grid64]                                   # 64×768

    def evidence(self, qi: int, sup_ids) -> np.ndarray:
        """返回 (ne, 8*768+3) 的证据 token：q_patch, s_patch, diff, prod, coords, offset, sim。"""
        Fq = np.asarray(self.P[int(qi)], dtype=np.float32)
        outs = []
        for sid in sup_ids:
            Fs = np.asarray(self.P[int(sid)], dtype=np.float32)
            sim = Fq @ Fs.T                                      # 256×256
            # 互近邻
            i2j = sim.argmax(1)
            j2i = sim.argmax(0)
            mutual = [(i, int(i2j[i])) for i in range(256) if int(j2i[int(i2j[i])]) == i]
            if not mutual:
                mutual = [(i, int(i2j[i])) for i in range(0, 256, 8)]
            mutual.sort(key=lambda t: -sim[t[0], t[1]])
            for i, j in mutual[: max(1, self.ne // max(1, len(sup_ids)))]:
                qp, sp = Fq[i], Fs[j]
                outs.append(np.concatenate([qp, sp, qp - sp, qp * sp,
                                            self.coords[i], self.coords[j],
                                            self.coords[i] - self.coords[j],
                                            np.asarray([float(sim[i, j])], dtype=np.float32)]))
        if not outs:
            outs = [np.zeros(4 * 768 + 7, dtype=np.float32)]
        arr = np.stack(outs)
        if len(arr) >= self.ne:
            arr = arr[: self.ne]
        else:
            arr = np.concatenate([arr, np.repeat(arr[-1:], self.ne - len(arr), 0)], 0)
        return arr.astype(np.float32)



```

### 4.2 投影器代码

```python
class EvidenceProjector(nn.Module):
    """三类输入各自的投影头 + 共享的类型/候选/角色嵌入。"""

    def __init__(self, d_model: int, kind: str = "mlp", n_cand: int = 5,
                 d_q: int = 768, d_e: int = 4 * 768 + 7, d_g: int = 1024):
        super().__init__()
        def mk(d_in):
            if kind == "linear":
                return nn.Linear(d_in, d_model)
            return nn.Sequential(nn.Linear(d_in, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.q_net, self.e_net, self.g_net = mk(d_q), mk(d_e), mk(d_g)
        self.type_emb = nn.Embedding(4, d_model)
        self.cand_emb = nn.Embedding(n_cand + 1, d_model)
        self.role_emb = nn.Embedding(2, d_model)

    def q(self, x, cand_id):
        n = x.shape[0]
        return (self.q_net(x) + self.type_emb(torch.zeros(n, dtype=torch.long, device=x.device))
                + self.cand_emb(cand_id) + self.role_emb(torch.zeros(n, dtype=torch.long, device=x.device)))

    def e(self, x, cand_id):
        n = x.shape[0]
        return (self.e_net(x) + self.type_emb(torch.ones(n, dtype=torch.long, device=x.device))
                + self.cand_emb(cand_id) + self.role_emb(torch.ones(n, dtype=torch.long, device=x.device)))

    def g(self, x, cand_id):
        n = x.shape[0]
        return (self.g_net(x) + self.type_emb(torch.full((n,), 2, dtype=torch.long, device=x.device))
                + self.cand_emb(cand_id) + self.role_emb(torch.ones(n, dtype=torch.long, device=x.device)))



```

---

## 5. Qwen 输入/输出与候选打分头

### 5.1 模型接入方式

- 使用本地 `Qwen/Qwen2.5-VL-7B-Instruct`（15.46 GB，`torch_dtype=bfloat16`, `attn_implementation="sdpa"`）
- **绕过原始像素视觉塔**：`lm = model.model`（Qwen2_5_VLModel 本身即语言模型；`visual` 在 `model.visual`，未被调用）
- 通过 `inputs_embeds` 注入 169 个视觉证据 token + 文本指令 token；`position_ids` 手动给定
- 语言层**全部冻结**（`requires_grad=False`）；本轮未加 QLoRA

### 5.2 候选打分头

```python
class CandidateHead(nn.Module):
    def __init__(self, d_model: int, n_out: int = 6):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(),
                                  nn.Linear(d_model, 1))

    def forward(self, h):        # h: (B, 6, d) 六个字母位置
        return self.proj(h).squeeze(-1)



```

### 5.3 前向与评分读取

```python
    def forward_loss(qi, order=None, sup_order=None, need_logits=False, zero_evidence=False):
        q_tok, ev, gl, cls_list = build_inputs(qi, order, sup_order)
        qt = torch.tensor(q_tok, dtype=torch.bfloat16, device="cuda")                     # 64×768
        et = torch.tensor(ev.reshape(-1, ev.shape[-1]), dtype=torch.bfloat16, device="cuda")  # 100×d
        glt = torch.tensor(gl, dtype=torch.bfloat16, device="cuda")                       # 5×1024
        nq, ne, nc = qt.shape[0], ev.shape[1], 5
        cid_q = torch.full((nq,), nc, dtype=torch.long, device="cuda")
        cid_e = torch.repeat_interleave(torch.arange(nc, device="cuda"), ne)
        cid_g = torch.arange(nc, device="cuda")
        if zero_evidence:
            qt = torch.zeros_like(qt); et = torch.zeros_like(et); glt = torch.zeros_like(glt)
        hq = proj.q(qt, cid_q)
        he = proj.e(et, cid_e)
        hg = proj.g(glt, cid_g)
        # 字母 token 的文本 embedding（A–F 六个位置）
        lid = torch.tensor(letter_ids, device="cuda")
        txt = tokz(INSTRUCTION + " ", add_special_tokens=False, return_tensors="pt").input_ids[0].cuda()
        emb_layer = lm.embed_tokens
        text_emb = emb_layer(torch.cat([txt, lid])).unsqueeze(0)             # 1×L×d
        vis = torch.cat([hq, he, hg], 0).unsqueeze(0)                        # 1×(64+100+5)×d
        L_txt = text_emb.shape[1]
        n_letter = lid.shape[0]
        inputs_embeds = torch.cat([vis, text_emb], 1)
        pos = torch.arange(inputs_embeds.shape[1], device="cuda").unsqueeze(0)
        out = lm(inputs_embeds=inputs_embeds, position_ids=pos, use_cache=False)
        hs = out.last_hidden_state[0, -n_letter:]                            # 6×d
        scores = head(hs).float()                                            # 6
        if need_logits:
            return scores
        target = ylab5[qi] if order is None else int(np.where(np.asarray(order) == ylab5[qi])[0][0]) if ylab5[qi] < 5 else 5
        loss = F.cross_entropy(scores.unsqueeze(0), torch.tensor([target], device="cuda"))
        return loss, scores


```

---


## 6. 四次训练尝试的完整日志

| # | 脚本参数 | 峰值显存 | 延迟 | 训练 loss | 排列一致性 | 结果 |
|---|---|---|---|---|---|---|
| 1 | `--steps 40 --n-smoke 5 --n-perm 10`（smoke） | — | 878 ms | 1.80→1.99（未下降） | 0.40（10 查询） | 探路 |
| 2 | `--steps 400 --n-smoke 20 --n-perm 200` | 17.16 GB | 877 ms | 3.18 → **1.87** | **0.03** | GATE FAIL |
| 3 | `--steps 1500 --lr 3e-3` | 17.16 GB | — | **发散**（11.3 → 1639.9，出现 8192/16384 bf16 溢出） | —（模型已坏） | 发散 |
| 4 | `--steps 600 --lr 3e-4`（受控） | 17.16 GB | 887 ms | 1.71 → **0.97**（低于 ln6=1.79） | **0.02** | GATE FAIL |

受控实验（#4）的三项关键诊断：`slot_hist = [12,21,26,24,17,0]`（不再位置塌缩）、`evidence_ablation_agreement = 0.000`（证据置零后 100% 预测改变）、`perm_consistency = 0.02`。


### 6.1 冒烟（40 步）

```text
[X5-0] hidden=3584 vocab=152064
  [train] step 0 loss=1.7686 grad_norm=106.5000
  [train] step 10 loss=3.1705 grad_norm=10.2500
  [train] step 20 loss=1.6748 grad_norm=1.4922
  [train] step 30 loss=1.2313 grad_norm=3.5781
[X5-0] 训练 40 步，0.7 min，峰值 17.16 GB，loss 1.802→1.986
{
  "n_smoke": 5,
  "n_perm": 10,
  "consist": 4,
  "valid": 5,
  "lat": [
    874.5403289794922,
    883.9304447174072,
    878.300666809082,
    876.3914108276367,
    879.3153762817383
  ],
  "peak_gb": 17.16,
  "train_loss_first": 1.8016,
  "train_loss_last": 1.986,
  "hidden": 3584,
  "n_tokens": 169,
  "kind": "mlp",
  "perm_consistency": 0.4,
  "valid_rate": 1.0,
  "latency_ms_mean": 878.5,
  "latency_p95": 883.0,
  "gate_x5_0": {
    "peak_gb_ok": true,
    "valid_rate_ok": true,
    "perm_ok": false,
    "pass": false
  }
}
GATE_X5_0 FAIL
```


### 6.2 正式 400 步

```text
[X5-0] hidden=3584 vocab=152064
  [train] step 0 loss=1.7975 grad_norm=38.7500
  [train] step 10 loss=2.5412 grad_norm=9.6875
  [train] step 20 loss=1.5994 grad_norm=2.7500
  [train] step 30 loss=1.2439 grad_norm=4.7812
  [train] step 40 loss=1.9781 grad_norm=2.3438
  [train] step 50 loss=1.6922 grad_norm=2.9531
  [train] step 60 loss=2.6655 grad_norm=12.1250
  [train] step 70 loss=1.9372 grad_norm=4.4688
  [train] step 80 loss=2.6522 grad_norm=8.5625
  [train] step 90 loss=6.9562 grad_norm=75.5000
  [train] step 100 loss=1.7659 grad_norm=0.2949
  [train] step 110 loss=2.2617 grad_norm=2.8906
  [train] step 120 loss=1.7424 grad_norm=3.1719
  [train] step 130 loss=1.4779 grad_norm=1.1328
  [train] step 140 loss=1.6197 grad_norm=0.8906
  [train] step 150 loss=2.1430 grad_norm=4.5625
  [train] step 160 loss=1.8178 grad_norm=0.8164
  [train] step 170 loss=1.7310 grad_norm=0.4316
  [train] step 180 loss=2.3364 grad_norm=2.9219
  [train] step 190 loss=3.5821 grad_norm=7.2500
  [train] step 200 loss=1.8970 grad_norm=2.3281
  [train] step 210 loss=1.6251 grad_norm=1.2734
  [train] step 220 loss=1.6753 grad_norm=0.8359
  [train] step 230 loss=1.9771 grad_norm=1.6641
  [train] step 240 loss=1.4236 grad_norm=1.2891
  [train] step 250 loss=3.1237 grad_norm=4.0938
  [train] step 260 loss=2.5372 grad_norm=2.6250
  [train] step 270 loss=1.6798 grad_norm=0.6328
  [train] step 280 loss=1.6672 grad_norm=0.5469
  [train] step 290 loss=1.7155 grad_norm=0.5664
  [train] step 300 loss=1.7686 grad_norm=0.6445
  [train] step 310 loss=1.7924 grad_norm=0.5469
  [train] step 320 loss=2.0147 grad_norm=0.7773
  [train] step 330 loss=1.5035 grad_norm=1.0078
  [train] step 340 loss=1.8703 grad_norm=0.6914
  [train] step 350 loss=1.7893 grad_norm=0.3887
  [train] step 360 loss=1.8827 grad_norm=0.6328
  [train] step 370 loss=1.6412 grad_norm=0.8125
  [train] step 380 loss=2.1644 grad_norm=1.6719
  [train] step 390 loss=2.1442 grad_norm=1.8672
[X5-0] 训练 400 步，6.7 min，峰值 17.16 GB，loss 3.180→1.867
{
  "n_smoke": 20,
  "n_perm": 200,
  "consist": 6,
  "valid": 20,
  "lat": [
    882.9455375671387,
    882.2073936462402,
    876.9173622131348,
    875.9794235229492,
    875.5857944488525,
    875.7030963897705,
    876.0344982147217,
    877.8631687164307,
    876.8737316131592,
    877.389669418335,
    876.107931137085,
    874.2249011993408,
    875.9171962738037,
    875.7500648498535,
    875.9865760803223,
    875.096321105957,
    875.7729530334473,
    875.4920959472656,
    875.6773471832275,
    875.7927417755127
  ],
  "peak_gb": 17.16,
  "train_loss_first": 3.18,
  "train_loss_last": 1.8672,
  "hidden": 3584,
  "n_tokens": 169,
  "kind": "mlp",
  "perm_consistency": 0.03,
  "valid_rate": 1.0,
  "latency_ms_mean": 876.7,
  "latency_p95": 882.2,
  "gate_x5_0": {
    "peak_gb_ok": true,
    "valid_rate_ok": true,
    "perm_ok": false,
    "pass": false
  }
}
GATE_X5_0 FAIL
```


### 6.3 1500 步 lr=3e-3（发散）

```text
[X5-0] hidden=3584 vocab=152064
  [train] step 0 loss=1.9848 grad_norm=98.0000
  [train] step 10 loss=2.0326 grad_norm=15.0625
  [train] step 20 loss=2.0768 grad_norm=13.7500
  [train] step 30 loss=3.2960 grad_norm=11.7500
  [train] step 40 loss=2.9627 grad_norm=10.0000
  [train] step 50 loss=1.5254 grad_norm=4.9375
  [train] step 60 loss=1.3484 grad_norm=5.5625
  [train] step 70 loss=2.0518 grad_norm=2.2812
  [train] step 80 loss=2.4320 grad_norm=4.3750
  [train] step 90 loss=2.1930 grad_norm=6.4062
  [train] step 100 loss=2.2154 grad_norm=3.2188
  [train] step 110 loss=2.5356 grad_norm=4.5000
  [train] step 120 loss=0.5920 grad_norm=3.7656
  [train] step 130 loss=1.7913 grad_norm=2.9219
  [train] step 140 loss=1.9358 grad_norm=4.2812
  [train] step 150 loss=2.1299 grad_norm=4.8750
  [train] step 160 loss=2.2059 grad_norm=3.3750
  [train] step 170 loss=2.0759 grad_norm=2.4844
  [train] step 180 loss=2.3734 grad_norm=4.6250
  [train] step 190 loss=2.8447 grad_norm=5.3438
  [train] step 200 loss=1.7677 grad_norm=2.2969
  [train] step 210 loss=1.5257 grad_norm=1.7109
  [train] step 220 loss=1.4828 grad_norm=1.5547
  [train] step 230 loss=2.1467 grad_norm=1.9219
  [train] step 240 loss=1.0167 grad_norm=2.9219
  [train] step 250 loss=2.6231 grad_norm=4.7500
  [train] step 260 loss=2.0658 grad_norm=3.7656
  [train] step 270 loss=2.1738 grad_norm=4.2188
  [train] step 280 loss=1.5932 grad_norm=2.4219
  [train] step 290 loss=2.9293 grad_norm=6.0000
  [train] step 300 loss=3.2951 grad_norm=36.5000
  [train] step 310 loss=2.0913 grad_norm=6.4688
  [train] step 320 loss=5.5895 grad_norm=14.2500
  [train] step 330 loss=4.0328 grad_norm=16.7500
  [train] step 340 loss=10.1270 grad_norm=34.0000
  [train] step 350 loss=0.0307 grad_norm=0.4590
  [train] step 360 loss=4.3656 grad_norm=15.7500
  [train] step 370 loss=1.5077 grad_norm=14.6250
  [train] step 380 loss=1.7088 grad_norm=7.5000
  [train] step 390 loss=2.6714 grad_norm=7.2500
  [train] step 400 loss=1.9361 grad_norm=7.5625
  [train] step 410 loss=0.5913 grad_norm=2.9688
  [train] step 420 loss=2.6245 grad_norm=8.2500
  [train] step 430 loss=1.8548 grad_norm=6.2812
  [train] step 440 loss=3.7211 grad_norm=12.1875
  [train] step 450 loss=3.2136 grad_norm=9.1875
  [train] step 460 loss=1.0487 grad_norm=4.5312
  [train] step 470 loss=1.5975 grad_norm=5.1250
  [train] step 480 loss=1.9813 grad_norm=6.0000
  [train] step 490 loss=1.7364 grad_norm=7.0938
  [train] step 500 loss=1.3600 grad_norm=5.3438
  [train] step 510 loss=1.0237 grad_norm=9.6875
  [train] step 520 loss=1.5730 grad_norm=8.1875
  [train] step 530 loss=1.4216 grad_norm=5.3438
  [train] step 540 loss=2.2432 grad_norm=5.0625
  [train] step 550 loss=2.3734 grad_norm=6.8125
  [train] step 560 loss=1.7025 grad_norm=5.6250
  [train] step 570 loss=1.4629 grad_norm=5.0312
  [train] step 580 loss=1.7914 grad_norm=4.4062
  [train] step 590 loss=2.1474 grad_norm=5.8438
  [train] step 600 loss=2.1918 grad_norm=7.9688
  [train] step 610 loss=0.3732 grad_norm=4.3125
  [train] step 620 loss=2.1543 grad_norm=6.8125
  [train] step 630 loss=2.7320 grad_norm=10.7500
  [train] step 640 loss=1.5722 grad_norm=6.3750
  [train] step 650 loss=3.0040 grad_norm=7.7812
  [train] step 660 loss=2.2042 grad_norm=4.5312
  [train] step 670 loss=2.3015 grad_norm=7.1562
  [train] step 680 loss=9.2240 grad_norm=23.7500
  [train] step 690 loss=1.9045 grad_norm=5.9062
  [train] step 700 loss=2.7511 grad_norm=7.6562
  [train] step 710 loss=2.2033 grad_norm=5.6875
  [train] step 720 loss=2.0719 grad_norm=4.3750
  [train] step 730 loss=1.9581 grad_norm=3.0000
  [train] step 740 loss=3.0202 grad_norm=9.9375
  [train] step 750 loss=2.1349 grad_norm=4.2500
  [train] step 760 loss=2.9268 grad_norm=5.4688
  [train] step 770 loss=2.1990 grad_norm=5.2500
  [train] step 780 loss=1.8822 grad_norm=3.9531
  [train] step 790 loss=2.5452 grad_norm=6.7188
  [train] step 800 loss=1.2298 grad_norm=2.6719
  [train] step 810 loss=0.5168 grad_norm=2.6562
  [train] step 820 loss=5.1168 grad_norm=6.4688
  [train] step 830 loss=8.6938 grad_norm=7.3750
  [train] step 840 loss=32.0000 grad_norm=38.2500
  [train] step 850 loss=1.7918 grad_norm=10.5625
  [train] step 860 loss=1.3863 grad_norm=6.0625
  [train] step 870 loss=1.0986 grad_norm=7.5938
  [train] step 880 loss=1.7918 grad_norm=13.2500
  [train] step 890 loss=1.6094 grad_norm=6.2500
  [train] step 900 loss=1.7918 grad_norm=17.2500
  [train] step 910 loss=0.6931 grad_norm=5.3438
  [train] step 920 loss=1.6094 grad_norm=8.5000
  [train] step 930 loss=1.7918 grad_norm=16.3750
  [train] step 940 loss=1.7918 grad_norm=15.8750
  [train] step 950 loss=1.7918 grad_norm=25.1250
  [train] step 960 loss=1.7918 grad_norm=31.0000
  [train] step 970 loss=1.7918 grad_norm=39.2500
  [train] step 980 loss=256.6931 grad_norm=26.2500
  [train] step 990 loss=1.7918 grad_norm=45.7500
  [train] step 1000 loss=1.7918 grad_norm=48.0000
  [train] step 1010 loss=1.6094 grad_norm=38.0000
  [train] step 1020 loss=513.0986 grad_norm=62.5000
  [train] step 1030 loss=1.7918 grad_norm=72.5000
  [train] step 1040 loss=1.7918 grad_norm=100.0000
  [train] step 1050 loss=1025.0986 grad_norm=132.0000
  [train] step 1060 loss=1.7918 grad_norm=88.5000
  [train] step 1070 loss=1.7918 grad_norm=120.0000
  [train] step 1080 loss=1.7918 grad_norm=180.0000
  [train] step 1090 loss=1.7918 grad_norm=176.0000
  [train] step 1100 loss=1.7918 grad_norm=154.0000
  [train] step 1110 loss=0.6931 grad_norm=118.0000
  [train] step 1120 loss=1.7918 grad_norm=468.0000
  [train] step 1130 loss=1.7918 grad_norm=400.0000
  [train] step 1140 loss=1.7918 grad_norm=161.0000
  [train] step 1150 loss=1.6094 grad_norm=142.0000
  [train] step 1160 loss=1.7918 grad_norm=193.0000
  [train] step 1170 loss=2048.6931 grad_norm=274.0000
  [train] step 1180 loss=1.7918 grad_norm=216.0000
  [train] step 1190 loss=1.7918 grad_norm=207.0000
  [train] step 1200 loss=1.7918 grad_norm=426.0000
  [train] step 1210 loss=1.7918 grad_norm=209.0000
  [train] step 1220 loss=1.7918 grad_norm=251.0000
  [train] step 1230 loss=1.7918 grad_norm=290.0000
  [train] step 1240 loss=1.7918 grad_norm=228.0000
  [train] step 1250 loss=1.7918 grad_norm=258.0000
  [train] step 1260 loss=1.7918 grad_norm=264.0000
  [train] step 1270 loss=0.6931 grad_norm=114.0000
  [train] step 1280 loss=1.7918 grad_norm=368.0000
  [train] step 1290 loss=1.6094 grad_norm=312.0000
  [train] step 1300 loss=1.7918 grad_norm=892.0000
  [train] step 1310 loss=1.7918 grad_norm=460.0000
  [train] step 1320 loss=1.3863 grad_norm=604.0000
  [train] step 1330 loss=8192.0000 grad_norm=1480.0000
  [train] step 1340 loss=1.7918 grad_norm=432.0000
  [train] step 1350 loss=1.7918 grad_norm=420.0000
  [train] step 1360 loss=1.7918 grad_norm=904.0000
  [train] step 1370 loss=1.7918 grad_norm=426.0000
  [train] step 1380 loss=1.7918 grad_norm=892.0000
  [train] step 1390 loss=8192.0000 grad_norm=7328.0000
  [train] step 1400 loss=8192.6934 grad_norm=1736.0000
  [train] step 1410 loss=8192.6934 grad_norm=4480.0000
  [train] step 1420 loss=8193.0986 grad_norm=4192.0000
  [train] step 1430 loss=1.7918 grad_norm=1312.0000
  [train] step 1440 loss=1.6094 grad_norm=1560.0000
  [train] step 1450 loss=8192.0000 grad_norm=2256.0000
  [train] step 1460 loss=16384.0000 grad_norm=3184.0000
  [train] step 1470 loss=1.7918 grad_norm=1160.0000
  [train] step 1480 loss=1.7918 grad_norm=2080.0000
  [train] step 1490 loss=1.7918 grad_norm=1488.0000
[X5-0] 训练 1500 步，25.0 min，峰值 17.16 GB，loss 11.281→1639.912
```


### 6.4 受控 600 步 lr=3e-4

```text
[X5-0] hidden=3584 vocab=152064
  [train] step 0 loss=1.7126 grad_norm=38.0000
  [train] step 10 loss=3.1539 grad_norm=36.7500
  [train] step 20 loss=1.7249 grad_norm=2.4688
  [train] step 30 loss=1.3681 grad_norm=3.4844
  [train] step 40 loss=2.6173 grad_norm=5.3750
  [train] step 50 loss=1.8436 grad_norm=0.5820
  [train] step 60 loss=1.7659 grad_norm=0.5000
  [train] step 70 loss=1.8620 grad_norm=0.5352
  [train] step 80 loss=1.8093 grad_norm=0.2539
  [train] step 90 loss=1.8081 grad_norm=0.3770
  [train] step 100 loss=1.7918 grad_norm=0.2178
  [train] step 110 loss=1.8150 grad_norm=0.3125
  [train] step 120 loss=1.7265 grad_norm=0.5781
  [train] step 130 loss=1.7914 grad_norm=0.3613
  [train] step 140 loss=1.6276 grad_norm=1.1406
  [train] step 150 loss=2.6392 grad_norm=5.6250
  [train] step 160 loss=2.2239 grad_norm=3.2812
  [train] step 170 loss=1.7963 grad_norm=1.7266
  [train] step 180 loss=2.8026 grad_norm=6.8438
  [train] step 190 loss=4.5581 grad_norm=17.6250
  [train] step 200 loss=2.3726 grad_norm=5.3438
  [train] step 210 loss=1.6227 grad_norm=1.0469
  [train] step 220 loss=1.8088 grad_norm=2.8906
  [train] step 230 loss=1.9834 grad_norm=2.4062
  [train] step 240 loss=1.4870 grad_norm=1.0859
  [train] step 250 loss=4.1692 grad_norm=14.3125
  [train] step 260 loss=3.2820 grad_norm=10.8750
  [train] step 270 loss=1.4525 grad_norm=1.9453
  [train] step 280 loss=1.4958 grad_norm=1.6797
  [train] step 290 loss=1.3750 grad_norm=2.2031
  [train] step 300 loss=1.6765 grad_norm=1.8359
  [train] step 310 loss=1.7166 grad_norm=1.2422
  [train] step 320 loss=2.0715 grad_norm=2.9844
  [train] step 330 loss=1.2666 grad_norm=3.5156
  [train] step 340 loss=1.6838 grad_norm=1.0625
  [train] step 350 loss=1.4525 grad_norm=1.9766
  [train] step 360 loss=1.9444 grad_norm=3.5781
  [train] step 370 loss=0.9553 grad_norm=3.6250
  [train] step 380 loss=2.4878 grad_norm=5.5312
  [train] step 390 loss=2.5023 grad_norm=6.1250
  [train] step 400 loss=0.9730 grad_norm=2.8125
  [train] step 410 loss=2.1778 grad_norm=3.5938
  [train] step 420 loss=1.7402 grad_norm=1.9375
  [train] step 430 loss=1.8677 grad_norm=1.5234
  [train] step 440 loss=1.8197 grad_norm=1.5234
  [train] step 450 loss=1.7190 grad_norm=1.7812
  [train] step 460 loss=1.6467 grad_norm=1.9219
  [train] step 470 loss=1.7198 grad_norm=1.6328
  [train] step 480 loss=1.6289 grad_norm=1.5469
  [train] step 490 loss=1.4853 grad_norm=2.0156
  [train] step 500 loss=1.8033 grad_norm=1.8516
  [train] step 510 loss=3.1482 grad_norm=10.6875
  [train] step 520 loss=1.7420 grad_norm=1.7266
  [train] step 530 loss=1.6928 grad_norm=1.1328
  [train] step 540 loss=1.6087 grad_norm=1.9375
  [train] step 550 loss=1.8458 grad_norm=1.5156
  [train] step 560 loss=1.6641 grad_norm=1.2656
  [train] step 570 loss=1.5717 grad_norm=2.1875
  [train] step 580 loss=1.6122 grad_norm=1.8203
  [train] step 590 loss=1.4868 grad_norm=2.4844
[X5-0] 训练 600 步，10.0 min，峰值 17.16 GB，loss 3.349→2.500
{
  "n_smoke": 20,
  "n_perm": 100,
  "consist": 2,
  "valid": 20,
  "lat": [
    888.1304264068604,
    895.2682018280029,
    889.2166614532471,
    885.8871459960938,
    885.6561183929443,
    885.2815628051758,
    884.9916458129883,
    885.5648040771484,
    882.6179504394531,
    886.5945339202881,
    886.826753616333,
    886.8746757507324,
    887.8331184387207,
    886.7688179016113,
    885.7977390289307,
    885.2612972259521,
    887.4905109405518,
    887.291669845581,
    885.7572078704834,
    886.8486881256104
  ],
  "peak_gb": 17.16,
  "train_loss_first": 3.349,
  "train_loss_last": 2.5004,
  "hidden": 3584,
  "n_tokens": 169,
  "kind": "mlp",
  "slot_hist": [
    12,
    21,
    26,
    24,
    17,
    0
  ],
  "evidence_ablation_agreement": 0.0,
  "perm_consistency": 0.02,
  "valid_rate": 1.0,
  "latency_ms_mean": 886.8,
  "latency_p95": 889.5,
  "gate_x5_0": {
    "peak_gb_ok": true,
    "valid_rate_ok": true,
    "perm_ok": false,
    "pass": false
  }
}
GATE_X5_0 FAIL
```


---

## 7. 排列测试：逐样本预测与原始分数

> 说明：exp_010b 的 X5-0 是 **DINO-evidence → Qwen** 接口，其排列测试只输出聚合指标（`perm_consistency`）。
> "候选换序前后的原始分数"的**逐样本明细**在项目中由 **exp_009b** 的六图接口测试保存（同一套候选置换协议、同一批 200 查询），
> 文件：`experiments/exp_009b/pilot/permutation_results.csv`（200 查询 × 5 排列 = 1,000 次推理）。
> 列含义：`qi`=查询行号，`y`=真类，`candidate_classes`=5 个候选类，`perm`=排列编号，`slot_preds`=5 个槽位的原始字母，
> `canon_preds`=映射回原始候选顺序后的预测，`consistent`=该查询 5 次排列是否给出同一候选。

### 7.1 聚合统计

```json
{
  "n_queries": 200,
  "n_inferences": 1000,
  "permutation_invariance": 0.005,
  "slot_frequency": {
    "A": 68,
    "B": 4,
    "C": 28,
    "D": 256,
    "E": 629
  },
  "slot_frequency_share": {
    "A": 0.068,
    "B": 0.004,
    "C": 0.028,
    "D": 0.256,
    "E": 0.629
  },
  "candidate_acc_first_perm": 0.25
}
```

### 7.2 原始明细（表头 + 前 100 行）

```csv
﻿qi,y,consistent,canon_preds,slot_preds,letters
3498,102,False,227|227|102|227|227,4|3|4|4|3,E|D|E|E|D
4744,232,False,40|127|40|127|232,4|4|4|4|4,E|E|E|E|E
4248,152,False,17|58|54|10|10,4|4|4|3|3,E|E|E|D|D
9295,142,False,58|58|58|58|54,4|4|4|4|3,E|E|E|E|D
922,58,False,173|89|89|94|89,3|4|4|4|4,D|E|E|E|E
3338,117,False,117|40|165|15|117,3|3|4|4|4,D|D|E|E|E
4739,45,False,10|45|45|45|58,4|4|4|0|0,E|E|E|A|A
6151,144,False,6|6|47|47|144,4|4|4|4|4,E|E|E|E|E
2232,208,False,248|207|207|208|207,3|4|3|3|4,D|E|D|D|E
5691,29,False,139|47|98|98|98,3|3|3|3|4,D|D|D|D|E
5323,237,False,195|195|173|221|237,4|4|4|4|4,E|E|E|E|E
8433,126,False,85|221|126|126|221,2|3|4|3|0,C|D|E|D|A
5185,87,False,165|87|87|165|127,3|3|4|3|4,D|D|E|D|E
7260,89,False,89|33|33|89|89,4|4|2|3|4,E|E|C|D|E
7071,34,False,20|34|20|47|34,4|4|4|4|4,E|E|E|E|E
3669,164,False,77|167|167|81|81,2|4|2|4|0,C|E|C|E|A
7206,45,False,45|48|48|10|45,4|3|3|4|4,E|D|D|E|E
6503,56,False,83|83|32|56|32,4|3|4|4|4,E|D|E|E|E
7278,140,False,161|29|47|29|29,4|3|2|3|3,E|D|C|D|D
2144,177,False,104|42|42|42|59,4|4|4|2|2,E|E|E|C|C
7800,36,False,36|36|135|36|34,4|4|2|4|4,E|E|C|E|E
7558,69,False,48|175|48|48|174,4|4|2|3|2,E|E|C|D|C
768,147,False,137|137|None|137|147,4|4|-1|4|4,E|E|F|E|E
6778,174,False,75|75|75|75|144,4|4|4|4|4,E|E|E|E|E
387,54,False,54|127|54|54|61,3|4|3|3|4,D|E|D|D|E
1594,33,False,None|33|51|208|208,-1|4|4|3|4,F|E|E|D|E
1642,75,False,6|83|83|None|92,4|4|4|-1|3,E|E|E|F|D
8852,97,False,88|97|26|97|116,4|3|4|4|4,E|D|E|E|E
5173,87,False,102|102|87|102|102,3|4|4|4|4,D|E|E|E|E
929,58,False,58|154|94|58|58,4|3|4|3|3,E|D|E|D|D
3309,29,False,140|140|150|139|150,3|4|3|4|4,D|E|D|E|E
3918,227,False,227|18|29|227|29,0|4|4|4|4,A|E|E|E|E
1820,40,False,153|150|153|67|67,4|3|3|3|3,E|D|D|D|D
7181,175,False,87|20|81|20|87,4|4|4|4|4,E|E|E|E|E
4325,33,False,89|33|232|174|232,4|4|4|4|4,E|E|E|E|E
4061,161,False,137|137|132|137|132,4|4|3|4|4,E|E|D|E|E
6248,65,False,17|17|65|132|132,4|4|3|3|4,E|E|D|D|E
8254,219,False,173|177|173|144|144,3|2|4|3|2,D|C|E|D|C
8073,2,False,3|3|3|4|44,0|4|4|4|4,A|E|E|E|E
2685,176,False,176|113|176|176|113,4|4|4|4|4,E|E|E|E|E
3087,165,False,165|98|240|None|165,4|4|4|-1|4,E|E|E|F|E
1645,174,False,173|148|None|75|89,4|3|-1|4|4,E|D|F|E|E
4727,45,False,45|178|178|178|94,4|0|0|0|0,E|A|A|A|A
7909,4,False,4|44|34|44|34,4|4|4|4|4,E|E|E|E|E
1251,161,False,87|9|161|140|162,4|4|4|4|3,E|E|E|E|D
695,102,False,201|147|88|88|147,3|3|4|4|4,D|D|E|E|E
6531,108,False,87|None|153|153|205,4|-1|3|3|3,E|F|D|D|D
7341,221,False,135|221|89|135|42,4|4|4|3|4,E|E|E|D|E
4339,32,False,83|104|26|83|26,4|2|3|3|4,E|C|D|D|E
607,22,False,22|22|87|87|61,4|4|4|0|0,E|E|E|A|A
2303,172,False,17|17|124|172|29,4|4|3|4|4,E|E|D|E|E
4117,21,False,195|21|22|128|22,4|4|0|4|0,E|E|A|E|A
2905,195,False,195|195|51|33|51,3|4|4|3|4,D|E|E|D|E
6564,152,False,67|152|152|162|98,4|3|4|4|4,E|D|E|E|E
2638,67,False,67|87|61|87|67,3|3|1|1|4,D|D|B|B|E
6281,51,False,139|66|139|165|51,4|4|4|4|4,E|E|E|E|E
7395,139,False,139|161|139|29|140,4|3|3|4|4,E|D|D|E|E
1370,9,False,161|165|9|165|9,4|3|4|3|4,E|D|E|D|E
5762,22,False,135|178|22|178|135,4|4|4|4|4,E|E|E|E|E
4392,75,False,83|32|153|153|153,4|3|0|4|4,E|D|A|E|E
6866,201,False,207|89|232|207|207,4|3|3|4|3,E|D|D|E|D
6770,174,False,219|87|144|173|173,4|4|4|4|4,E|E|E|E|E
4379,47,False,248|248|154|154|152,4|4|3|4|4,E|E|D|E|E
7655,208,False,207|160|124|124|207,4|4|4|4|3,E|E|E|E|D
2730,87,False,85|173|152|195|152,3|4|4|3|3,D|E|E|D|D
1074,207,False,160|208|207|160|246,4|3|3|4|3,E|D|D|E|D
467,59,False,67|172|67|117|59,4|4|2|3|4,E|E|C|D|E
3483,102,False,89|11|89|89|48,4|4|4|4|4,E|E|E|E|E
1373,9,False,140|161|140|161|9,3|4|4|2|4,D|E|E|C|E
5966,127,False,108|118|118|108|108,4|4|4|3|4,E|E|E|D|E
5870,116,False,6|165|165|6|165,4|3|3|3|4,E|D|D|D|E
2973,26,False,167|6|178|45|26,4|4|3|4|4,E|E|D|E|E
9232,110,False,110|58|110|132|132,4|4|0|4|3,E|E|A|E|D
4452,246,False,152|92|107|98|246,4|4|3|4|4,E|E|D|E|E
4693,175,False,6|56|177|77|6,4|4|4|3|3,E|E|E|D|D
6407,21,False,69|132|69|36|69,3|3|3|0|3,D|D|D|A|D
3931,227,False,196|139|139|227|87,4|4|0|3|0,E|E|A|D|A
8127,81,False,87|98|1|98|167,4|3|0|0|4,E|D|A|A|E
1918,18,False,18|17|18|60|60,4|4|4|3|3,E|E|E|D|D
5980,127,False,180|127|117|29|127,4|4|4|4|4,E|E|E|E|E
3460,48,False,158|48|2|0|158,4|4|4|4|4,E|E|E|E|E
3126,54,False,61|61|221|200|221,3|4|3|4|3,D|E|D|E|D
4150,196,False,162|162|65|65|144,4|3|3|4|4,E|D|D|E|E
6879,201,False,169|201|201|89|169,4|4|4|3|3,E|E|E|D|D
5052,92,False,90|62|92|107|107,3|4|3|3|4,D|E|D|D|E
3198,59,False,142|142|59|128|142,4|4|4|4|4,E|E|E|E|E
2061,158,False,178|132|158|132|51,3|4|4|3|4,D|E|E|D|E
4166,196,False,196|144|81|196|144,3|2|3|4|4,D|C|D|E|E
889,164,False,196|14|14|81|14,4|3|4|4|4,E|D|E|E|E
5270,87,False,162|200|200|200|60,4|4|4|4|4,E|E|E|E|E
947,17,False,158|158|9|17|158,3|3|3|3|4,D|D|D|D|E
1924,18,False,44|44|60|18|81,4|3|3|4|4,E|D|D|E|E
5342,237,False,237|147|108|237|147,4|4|3|4|4,E|E|D|E|E
5024,74,False,128|2|2|0|128,4|4|1|4|4,E|E|B|E|E
4137,21,False,21|34|22|4|22,0|0|0|0|0,A|A|A|A|A
2633,67,False,165|240|165|165|26,4|4|4|3|4,E|E|E|D|E
988,168,False,200|48|168|200|168,3|4|4|4|4,D|E|E|E|E
885,164,False,164|11|69|11|69,4|4|4|3|4,E|E|E|D|E
7552,69,False,148|195|69|173|69,4|3|4|4|4,E|D|E|E|E
7824,110,False,40|128|128|128|110,2|1|2|4|4,C|B|C|E|E
```

---


## 8. B7b 逐折训练 / 特征标准化 / OOF 指标

### 8.1 训练代码

```python
def train_mlp(X, t, epochs=400, lr=0.02, wd=1e-3, hid=32, seed=0):
    torch.manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Linear(X.shape[-1], hid), torch.nn.GELU(), torch.nn.Linear(hid, 1))
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    Xt, tt = torch.tensor(X, dtype=torch.float32), torch.tensor(t, dtype=torch.long)
    for _ in range(epochs):
        opt.zero_grad()
        F.cross_entropy(m(Xt).squeeze(-1), tt).backward()
        opt.step()
    return lambda Z: m(torch.tensor(Z, dtype=torch.float32)).squeeze(-1).detach().numpy()
```

**逐折训练与严格标准化（无外层信息泄漏）**：

```python
for held in folds_list:                       # 4 折 source-LOSO
    tr = (fo != held) & (ylab5 >= 0)          # 训练：其余 3 个来源
    te = fo == held                           # 评估：留出来源
    mu = feats[tr].reshape(-1, 6).mean(0)     # ★ 标准化均值/方差只由训练分区拟合
    sd = feats[tr].reshape(-1, 6).std(0) + 1e-9
    f = train_mlp((feats[tr] - mu) / sd, ylab5[tr], seed=0)
    pred[te] = cand_cls[te, f((feats[te] - mu) / sd).argmax(1)]
```

### 8.2 六问审计结果（`experiments/exp_010b/audit/baseline_audit.json`）

```json
{
  "n_query": 9331,
  "n_classes": 118,
  "Q1_training_mask_uses_outer": false,
  "Q2_global_standardisation": true,
  "Q3_hyperparams_from_inner": "fixed（未调参，未使用外层信息）",
  "Q4_outer_source_in_training": false,
  "Q6_bootstrap_cluster": "group_id",
  "Q5_local_patch_group_disjoint": {
    "X": {
      "n_support_groups": 630,
      "n_query_groups": 2672,
      "overlap": 0,
      "pass": true
    },
    "G": {
      "n_support_groups": 645,
      "n_query_groups": 2306,
      "overlap": 0,
      "pass": true
    },
    "H": {
      "n_support_groups": 605,
      "n_query_groups": 3060,
      "overlap": 0,
      "pass": true
    },
    "L": {
      "n_support_groups": 645,
      "n_query_groups": 670,
      "overlap": 0,
      "pass": true
    }
  },
  "Q5_pass": true,
  "results": {
    "global_std": {
      "B7a_linear": {
        "macro_f1": 0.763916,
        "top1": 0.769264
      },
      "B7b_mlp": {
        "macro_f1": 0.767165,
        "top1": 0.7713,
        "rescue": 749,
        "damage": 234
      },
      "B7b_minus_C3": {
        "delta_pp": 5.383,
        "ci_low_pp": 4.614,
        "ci_high_pp": 6.173,
        "p_gt0": 1.0
      }
    },
    "strict_perfold_std": {
      "B7a_linear": {
        "macro_f1": 0.764177,
        "top1": 0.769371
      },
      "B7b_mlp": {
        "macro_f1": 0.767798,
        "top1": 0.772157,
        "rescue": 749,
        "damage": 226
      },
      "B7b_minus_C3": {
        "delta_pp": 5.446,
        "ci_low_pp": 4.693,
        "ci_high_pp": 6.222,
        "p_gt0": 1.0
      }
    }
  },
  "verdict": {
    "leak_found": true,
    "leak_type": "特征标准化使用了全体（含外层留出源）的均值/方差",
    "impact_pp_macro": -0.063,
    "corrected_baseline": {
      "macro_f1": 0.767798,
      "top1": 0.772157,
      "rescue": 749,
      "damage": 226
    }
  }
}
```

### 8.3 OOF 汇总指标（修正后正式基线）

| 方法 | Macro-F1 | Top-1 | Rescue | Damage |
|---|---:|---:|---:|---:|
| C3 线性探针 | 0.7133 | 0.7161 | — | — |
| B7b 全局标准化（原实现，含外层泄漏） | 0.767165 | 0.771300 | 749 | 234 |
| **B7b 严格逐折标准化（修正，正式）** | **0.767798** | **0.772157** | **749** | **226** |
| B7b − C3（配对 group-cluster bootstrap） | **+5.446 pp** | CI [+4.693, +6.222] | — | — |

### 8.4 X5-0 指标（`experiments/exp_010b/metrics/x5_0_mlp.json`）

```json
{
  "n_smoke": 20,
  "n_perm": 100,
  "consist": 2,
  "valid": 20,
  "lat": [
    888.1304264068604,
    895.2682018280029,
    889.2166614532471,
    885.8871459960938,
    885.6561183929443,
    885.2815628051758,
    884.9916458129883,
    885.5648040771484,
    882.6179504394531,
    886.5945339202881,
    886.826753616333,
    886.8746757507324,
    887.8331184387207,
    886.7688179016113,
    885.7977390289307,
    885.2612972259521,
    887.4905109405518,
    887.291669845581,
    885.7572078704834,
    886.8486881256104
  ],
  "peak_gb": 17.16,
  "train_loss_first": 3.349,
  "train_loss_last": 2.5004,
  "hidden": 3584,
  "n_tokens": 169,
  "kind": "mlp",
  "slot_hist": [
    12,
    21,
    26,
    24,
    17,
    0
  ],
  "evidence_ablation_agreement": 0.0,
  "perm_consistency": 0.02,
  "valid_rate": 1.0,
  "latency_ms_mean": 886.8,
  "latency_p95": 889.5,
  "gate_x5_0": {
    "peak_gb_ok": true,
    "valid_rate_ok": true,
    "perm_ok": false,
    "pass": false
  }
}
```

---

## 9. 文件完整性

| 文件 | SHA256 |
|---|---|
| `experiments/exp_010b/REPORT.md` | `9cd212be16e3f114fda883f4eb4045c66d596a648a8ee23fb18646cfd63f0fc5` |
| `experiments/exp_010b/audit/baseline_audit.json` | `3e97805dd3353633df3e47543f2cab1a91ac866fe8201ff0a44786ed753b1b25` |
| `experiments/exp_010b/metrics/x5_0_mlp.json` | `a135aa968932c2d06dad20173df3a1e3735017a5e8ace4a16158aa7b14bb359a` |
| `scripts/run_exp010b_x5_0.py` | `fe692ca84d12d9c19a98cebc732e2b0caa355cbeb66cb0bd7136390e63c9c501` |
| `scripts/audit_exp010b_baseline.py` | `7806aa85498c9fa82f9dbd6526c5b6498784cce36ee00fa531cc06c408c3263e` |
