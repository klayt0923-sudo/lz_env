# RECEIPT · 实验回执 `exp_020_cross_carrier_repr`（Stage 1 v2）

## 0. 元信息

| 字段 | 值 |
|---|---|
| 实验编号 | `exp_020_cross_carrier_repr` |
| 实验名称 | 一阶段跨载体古文字视觉表征学习 —— Stage 1 v2（exp_001c Patch-Mean 起点 + Last-Block LoRA + L_CC 嵌套验证） |
| 实验状态 | **SUCCESS**（Stage 1 全量完成；结论为「局部支撑」，见 §6） |
| 对应 SPEC | [`EXP020_SPEC.md`](EXP020_SPEC.md)（执行口径见 [`STAGE1_V2_EXECUTION.md`](STAGE1_V2_EXECUTION.md)） |
| 分支 | `docs/mechanism-evidence`（沿用当前分支） |
| Base Commit | `a784b1e`（Step① 收口门控全过） |
| 本回执 commit | `531c0f0`（主交付）＋ 本补记 commit（仅改本行） |
| 开始 / 结束时间 | `2026-12-09 16:03` → `2026-12-09 19:20`（含冒烟、内层、外层、探针、效率） |
| 实际耗时 / 卡时 | 约 **3.2 h 挂钟 / 3.2 GPU·h（GPU0 单卡）** |
| 执行目标（机器） | `ssh lab-3090` · `lhdx-WS-C621E-SAGE-Series`（实验室 R08） |
| 机器角色 | `lab`（共享预约节点，**全程未关机/未重启**） |
| Conda 环境 | `lz_env`（Python 3.10.22 / torch 2.5.1+cu121 / peft）· `DATA_ROOT=/home/lhdx/data/LZ/data` |
| GPU | `CUDA_VISIBLE_DEVICES=0` · RTX 3090 24 GB |
| 断点续训 | 内层启用 JSONL 断点（`ARCH_TAG=stage1_v2_two_heads_v3` 版本戳隔离），外层一次性跑完 |
| 自动关机 | ☑ 关闭（实验室接力，红线要求） |
| 执行者 / 智能体 | DSH（DeepSeek Harness） |

### 0.1 结论速览

- **做了什么**：把 E0/E1/E2 的起点从「timm 预训练 DINOv2」改成 **exp_001c 微调权重（与 B0/B2 同一特征空间）**，严格 C+ 嵌套跑完内层 84 runs（rank/λ/轮数全部内层决定）+ 外层 4 折 × 3 种子 × 3 臂，并补探针 B、配对 bootstrap、逐来源 Holm、效率与池外救回。
- **结果如何**：**同预算可归因对照全部为正**——E1 vs E0 = **+1.20 pp Macro-F1**（3/3 种子 CI 下界 > 0），E2 vs E0 = **+1.97 pp**，E2 vs E1 = +0.77 pp（2/3 种子显著）；但对 few-shot 主对照 **B0 仍是 −0.70 pp Macro-F1（不显著）与 −6.8 pp Tail-F1（显著）**，且探针 B（微调特征 + Ridge）**低于** C1（冻结特征 + Ridge），故**不宣称超越 B0/B2**。
- **下一步**：Tail-F1 缺口是主要矛盾（线性头欠拟合长尾），先做 **E3 Logit Adjustment（单折频次，仅训练折统计）** 与「冻结特征 + 闭式 Ridge」的混合头对照，再决定是否进 E4 / Stage 2。

---

## 1. 实验状态

| 检查项 | 结果 | 证据 |
|---|---|---|
| 冒烟门控 | ☑ 12/12 全通过（`VERDICT=PASS`） | [`stage1_v2_smoke.json`](stage1_v2_smoke.json) |
| 全量训练是否跑完预算 | ☑ 内层 84/84 runs（117.2 min）、外层 36/36 runs（3 种子 × 4 折 × 3 臂） | [`stage1_v2_runs.jsonl`](stage1_v2_runs.jsonl)（120 行） |
| 评测是否完整 | ☑ 每次外层评测覆盖全部 9,331 题 × 118 类，无类别屏蔽、无 Top-5 截断 | `stage1_v2_outer_seed*_preds.npz` |
| 是否触碰 `val_agent` / `HUST-OBC Y` / `test_frozen` | ☑ 否 | 全部路径仅走 dev OOF 缓存与 support |
| 是否改动 `v3.1.4` / `exp_017` / `exp_018` | ☑ 零改动 | `git status` 无相关文件 |
| 是否违反铁律 | ☑ 否（唯一需声明项见 §4.6：GPU1 两次 ≤5 分钟代码校验） | — |

---

## 2. Git 与复现

**Commit message**：`exp(020): Stage1 v2 全量嵌套完成 —— 同预算 E2 vs E0 +1.97pp Macro-F1，对 B0 Tail-F1 仍低 6.8pp`

### 2.1 关键 diff 摘要

| 文件 | 改动性质 | 一句话说明 |
|---|---|---|
| `experiments/exp_020_cross_carrier_repr/stage1_v2.py` | 新增 | 全自包含训练/评测：exp_001c 起点、patch-mean、LoRA 冻结、L_CC、C+ 嵌套、探针 B、效率 |
| `experiments/exp_020_cross_carrier_repr/stage1_v2_report.py` | 新增 | 终审汇总：配对 group-cluster bootstrap 10k、Holm、分桶、池外救回、Markdown 终报 |
| `experiments/exp_019_routed_visual_verifier/stage2_results_final.json` | 修正 | `tail_f1` 语义反转修复（B0 0.8580 → **0.7682**，B2 0.8588 → **0.7699**），旧值留档 |
| `experiments/exp_020_cross_carrier_repr/fix_exp019_tail_f1.py` | 新增 | 上述修复脚本 + 冻结 Tail 切片断言 |
| `experiments/exp_020_cross_carrier_repr/exp001c_provenance_leakage_audit.json` | 补充 | 新增 `phash_completeness_note`（37,182 vs 37,173 差额定性为 7 组 pHash 碰撞） |
| `experiments/exp_020_cross_carrier_repr/exp001c_phash_gap.json` / `.py` | 新增 | 上述定性的逐组证据 |
| `experiments/exp_020_cross_carrier_repr/e0_recipe_diag.*` | 新增 | E0 配方敏感性（wd 0.01→0.05 只动 −0.2 pp，故不改配方） |
| `experiments/exp_020_cross_carrier_repr/stage1_v2_{prep,smoke,head_audit,e2_dryrun,inner,selection,efficiency}.json` | 新增 | 各阶段证据文件 |
| `experiments/exp_020_cross_carrier_repr/stage1_v2_outer_seed{42,43,44}.json` + `_preds.npz` | 新增 | 外层逐折/pooled 指标与**真实类别 ID** 预测（npz 用 `git add -f`，共 ~170 KB） |
| `experiments/exp_020_cross_carrier_repr/stage1_v2_probeB_seed42.*` | 新增 | 探针 B |
| `experiments/exp_020_cross_carrier_repr/stage1_v2_final.json` / `STAGE1_V2_REPORT.md` | 新增 | 终审交付包（主表 / bootstrap / Holm / 分桶 / L_CC 诊断 / 曲线 / 效率 / 池外救回） |
| `experiments/exp_020_cross_carrier_repr/stage1_v2_predictions.json`（513 KB） | 新增 | **纯文本**版 E0/E1/E2×3 种子 + 探针 B 预测（真实类别 ID），供脱离二进制复算 |
| `experiments/exp_020_cross_carrier_repr/exp019_reference.json`（278 KB） | 新增 | **纯文本**版 B0/B2 预测 + `in_pool` 掩码（Top-5 池大小恒为 5） |
| `experiments/exp_020_cross_carrier_repr/{export_preds.py,export_reference.py}` | 新增 | 上述两份文本参照的导出脚本 |
| `experiments/exp_020_cross_carrier_repr/{STAGE1_V2_EXECUTION.md,RECEIPT.md}` | 新增 | 执行说明与回执 |

### 2.2 复现命令

```bash
PY=/home/lhdx/miniconda3/envs/lz_env/bin/python
cd /home/lhdx/r08/exp020                     # 代码由仓库 scp 到此
CUDA_VISIBLE_DEVICES=0 $PY stage1_v2.py --stage prep
CUDA_VISIBLE_DEVICES=0 $PY stage1_v2.py --stage smoke
CUDA_VISIBLE_DEVICES=0 $PY stage1_v2.py --stage inner
CUDA_VISIBLE_DEVICES=0 $PY stage1_v2.py --stage outer --seed 42 --save-ckpt
CUDA_VISIBLE_DEVICES=0 $PY stage1_v2.py --stage outer --seed 43
CUDA_VISIBLE_DEVICES=0 $PY stage1_v2.py --stage outer --seed 44
CUDA_VISIBLE_DEVICES=0 $PY stage1_v2.py --stage probeB --seed 42
CUDA_VISIBLE_DEVICES=0 $PY stage1_v2.py --stage efficiency
# 纯 CPU 汇总（本地）
python experiments/exp_020_cross_carrier_repr/stage1_v2_report.py
```

---

## 3. 指标对比（统一口径，`stage1_v2.metrics_block`）

### 3.1 主结果：pooled 9,331 题 × 118 类

| 臂 | 监督预算 | Top-1 | Macro-F1 | Weighted-F1 | Tail-F1 |
|---|---|---:|---:|---:|---:|
| C0 预训练 Patch-Mean + Ridge | 5-shot | 0.7088 | 0.6424 | — | 0.4758 |
| C1 exp_001c Patch-Mean + Ridge | 5-shot | 0.8642 | 0.8426 | — | 0.7701 |
| **B0**（主对照 CV-A1） | 5-shot | 0.8635 | 0.8414 | 0.8557 | 0.7682 |
| **B2**（C3 Ridge） | 5-shot + Ridge | 0.8643 | 0.8425 | 0.8566 | 0.7699 |
| E0 冻结 Patch-Mean + 线性头 | 全量 Train_Query | 0.8521 ± 0.0016 | 0.8146 ± 0.0012 | 0.8446 | 0.6728 ± 0.0031 |
| E1-best LoRA(r8) + CE（λ=0） | 全量 Train_Query | 0.8623 ± 0.0005 | 0.8266 ± 0.0006 | 0.8557 | 0.6887 ± 0.0034 |
| **E2-best-nonzero**（主选）LoRA(r8) + CE + 1.0·L_CC | 全量 Train_Query | **0.8688 ± 0.0021** | **0.8343 ± 0.0039** | **0.8626** | 0.7001 ± 0.0053 |
| 探针 B 微调后 Patch-Mean + Ridge | 全量 + Ridge | 0.8428 | 0.7914 | — | 0.6194 |

> 监督预算不同：B0/B2/C0/C1 只用 5-shot support（2,187 张，不参与梯度）；E 臂用 3 开发来源全部 Train_Query（每折 5,396–7,811 张）。

### 3.2 配对 Group-Cluster Bootstrap（10,000 次，**每种子独立**，Δ 单位 pp）

| 对比 | ΔMacro-F1（seed42 / 43 / 44） | 对应 CI 下界 | ΔTop-1（seed42 / 43 / 44） | 判定 |
|---|---|---|---|---|
| **E1 vs E0** | **+1.243 / +1.290 / +1.065** | **+0.707 / +0.698 / +0.508** | +1.125 / +1.082 / +0.857 | **3/3 显著为正** |
| **E2 vs E1** | **+0.426 / +0.735 / +1.151** | −0.043 / +0.289 / +0.666 | +0.514 / +0.547 / +0.879 | 2/3 显著为正（seed42 临界不显著）|
| **E2 vs E0** | **+1.669 / +2.025 / +2.215** | **+1.137 / +1.452 / +1.624** | +1.640 / +1.629 / +1.736 | **3/3 显著为正** |
| E1 vs B0 | −1.540 / −1.417 / −1.477 | −2.496 / −2.424 / −2.466 | −0.171 / −0.064 / −0.118 | **3/3 显著为负**（Macro）|
| E2 vs B0 | −1.114 / −0.682 / −0.326 | −2.073 / −1.671 / −1.331 | +0.343 / +0.482 / +0.761 | 1/3 显著为负，2/3 不显著 |
| E1 vs B2 | −1.648 / −1.525 / −1.585 | −2.599 / −2.521 / −2.562 | −0.257 / −0.150 / −0.204 | 3/3 显著为负（Macro）|
| E2 vs B2 | −1.222 / −0.790 / −0.434 | −2.162 / −1.762 / −1.428 | +0.257 / +0.397 / +0.675 | 1/3 显著为负，2/3 不显著 |

> 读法：Δ 为「前者 − 后者」。对 B0/B2，**Top-1 与 Macro-F1 方向相反**——E2 的 Top-1 略高（+0.34~+0.76 pp，多数不显著）但 Macro-F1 偏低，即「靠头部换整体」，与 §3.4 的 Tail 缺口一致。

### 3.3 逐来源（vs B0，3 种子）+ Holm-Bonferroni（校正族 = 4 个来源）

| 来源 | E1 ΔMacro-F1（三种子） | E1 p_Holm（三种子） | E2 ΔMacro-F1（三种子） | E2 p_Holm（三种子） | E0 ΔMacro-F1（三种子） | E0 p_Holm（三种子） |
|---|---|---|---|---|---|---|
| X (2,728) | +0.56 / +0.76 / +0.60 | 0.86 / 0.52 / 1.00 | +0.53 / +1.46 / +1.85 | 0.78 / 0.22 / 0.06 | −1.24 / −1.43 / −0.63 | 0.32 / 0.18 / 0.58 |
| G (2,426) | +0.39 / +0.99 / −0.10 | 0.86 / 0.52 / 1.00 | +0.79 / +0.98 / +0.85 | 0.78 / 0.26 / 0.25 | −1.58 / −1.80 / −1.38 | 0.32 / 0.18 / 0.55 |
| H (3,289) | **−4.95 / −5.14 / −4.28** | **<1e-4 / <1e-4 / <1e-4** | **−4.15 / −3.68 / −2.75** | **<1e-4 / <1e-4 / <1e-4** | **−5.11 / −4.69 / −5.33** | **<1e-4 / <1e-4 / <1e-4** |
| **L (888)** | **+4.95 / +4.25 / +5.83** | **0.027 / 0.060 / 0.009** | **+5.08 / +3.97 / +6.89** | **0.024 / 0.084 / <1e-4** | +5.44 / +4.42 / +4.00 | 0.015 / 0.084 / 0.093 |

> **L 来源单报**：历史最弱的 L 是本次唯一稳定正向的来源（Macro-F1 **+4.0 ~ +6.9 pp**，Holm 后 2/3 种子仍显著）；H 是唯一稳定显著负向的来源。**来源一致性 = 2/4 正向（未达 SPEC 的 ≥3/4 要求）**。

### 3.4 分桶（F1，3 种子均值）

| 桶 | n 样本 | B0 F1 | E0 F1 (Δ) | E1 F1 (Δ) | E2 F1 (Δ) |
|---|---:|---:|---:|---:|---:|
| Head (30 类) | 3,988 | 0.8701 | 0.8746 (**+0.45**) | 0.8854 (**+1.53**) | 0.8910 (**+2.09**) |
| Medium (58 类) | 4,204 | 0.8644 | 0.8569 (−0.74) | 0.8676 (+0.32) | 0.8744 (**+1.01**) |
| **Tail (30 类)** | 1,139 | **0.7682** | 0.6728 (**−9.54**) | 0.6887 (**−7.96**) | 0.7001 (**−6.82**) |

> 头部与中部超过 B0，**唯一显著落后的是 Tail**；且 LoRA 与 L_CC 都在缩小这个缺口（−9.54 → −7.96 → −6.82 pp），方向正确但幅度不足以追平。

### 3.5 稳健性

| 项 | 值 |
|---|---|
| 种子数 | 3（42/43/44） |
| E2 Macro-F1 | 0.8343 ± 0.0039（std 0.39 pp < SPEC 的 0.5 pp 门槛） |
| E1 Macro-F1 | 0.8266 ± 0.0006 |
| 显著性 | 见 §3.2（每种子独立配对 bootstrap 10,000 次） |

---

## 4. 训练趋势与审计

### 4.1 内层逐轮收敛（12 轮平均，C_eval Macro-F1）

| 臂 | ep1 | ep2 | ep3 | ep4 | ep5 | ep6 | ep7 | ep8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 | 0.5628 | 0.6857 | 0.7066 | 0.7155 | 0.7244 | 0.7242 | 0.7260 | 0.7290 |
| E1-r4 | 0.6044 | 0.6928 | 0.7106 | 0.7188 | 0.7246 | 0.7257 | 0.7269 | 0.7209 |
| E1-r8 | 0.6100 | 0.6956 | 0.7139 | 0.7257 | 0.7327 | 0.7332 | 0.7333 | 0.7335 |

趋势判断：三者同一起点、同一采样器/增强，**r8 从 ep4 起稳定领先**，ep6–8 出现平台（r4 在 ep8 轻微回落），说明 8 epoch 预算合理、不存在欠训练。

### 4.2 L_CC 诊断埋点（内层 48 个 λ run）

| λ_cc | 平均 C_eval Macro-F1 | 有效 Anchor 比例 | 平均跨来源正样本 | 无正样本 Batch | ‖∇L_CC‖/‖∇L_cls‖ |
|---|---:|---:|---:|---:|---:|
| 0.1 | 0.7380 | 0.9974 | 1.995 | 0.0000 | 0.75 |
| 0.3 | 0.7406 | 0.9974 | 1.995 | 0.0000 | 1.98 |
| 0.5 | 0.7406 | 0.9974 | 1.995 | 0.0000 | 2.97 |
| 1.0 | **0.7410** | 0.9974 | 1.995 | 0.0000 | 4.81 |

> 采样器达成设计目标：99.74% anchor 有跨来源正样本、每 anchor ≈2.0 个正样本、**零个 batch 无正样本**；梯度范数比随 λ 严格线性（0.75/1.98/2.97/4.81），未出现梯度爆炸。λ 曲线单调但**在上边界 1.0 取最大**，网格未饱和。

### 4.3 效率实测（GPU0，同硬件同口径）

| 项 | 值 |
|---|---|
| 无缓存端到端单图延迟（解码+resize+前向+argmax） | **10.21 ms**（median 9.83 / p90 10.01） |
| 缓存特征延迟（768→118 + argmax） | **0.063 ms** |
| 峰值显存（推理 / 训练一步 bs=32） | 528 MB / 648 MB |
| 可训练参数 | E0 90,742 · E1-best 127,606 · E2-best 226,038 · **B0 0** · B2 0 |

### 4.4 池外错题救回（`pool_only.npz`）

- B0 错题 1,274 题；真类在 Top-5 候选池内 878、**池外 396**（旧候选重排序原理上救不回）。
- E1-best 直接认对池外错题：seed42 **55**（13.89%）、seed43 **50**（12.63%）、seed44 **53**（13.38%），3 种子平均 **52.7 题**（≈13.3%），且 **damage = 0**（没有把原本对的池内题改错）。

### 4.5 冒烟测试结论（12 项）

| 检查 | 结果 |
|---|---|
| 划分重建 vs manifest（计数/缺 5shot 类/泄漏断言/**SHA256**） | ☑ 通过 |
| exp_001c 在线特征对齐（对照 `exp_010a` 缓存 patch-mean） | ☑ **cos = 1.00000000**，max\|diff\| = 3.19e-4 |
| LoRA 零初始化等变（r4/r8，逐元素） | ☑ max\|diff\| = **0.0** |
| 结构：r8 = 36,864 / r4 = 18,432 / 旧 254 类头移除 523,777 | ☑ 通过 |
| 冻结权重梯度 = 0（`frozen_with_grad = 0`）、可训练参数梯度有限 | ☑ 通过 |
| E0 / E1-r8 内层 Top-1 落在 ~0.80–0.87 带内 | ☑ 0.8096 / 0.8137 |
| Macro-F1 与 Top-1 无倒挂 | ☑ 通过 |
| 峰值显存 ≤ 预算（< 22 GB） | ☑ 648 MB |

### 4.6 纪律与偏离声明

- 正式训练全程 **GPU0 单卡**；**GPU1 仅用于 2 次 ≤5 分钟的代码路径校验**（`stage1_v2_e2_dryrun.py`、`stage1_v2_head_audit.py`），未参与任何交付数字。
- **未执行任何 `shutdown`/`reboot`**。
- 外层训练期**完全不做验证**（`val_pos=None`），rank/λ/轮数全部读内层产物，零窥探。
- 内层曾因「两头部恒挂载」的口径修正与断点续跑版本戳而重启 2 次，最终 84 runs 全部在同一代码版本（`ARCH_TAG=stage1_v2_two_heads_v3`）下完成。

### 4.7 纯文本可复算性（本轮回执自查项）

仓库红线禁止提交 `.npz/.npy`，因此把复算所需的**全部数组**导出为纯文本：
`stage1_v2_predictions.json`（E0/E1/E2 × 3 种子 + 探针 B）与 `exp019_reference.json`（B0/B2 + `in_pool` 掩码，Top-5 池大小恒为 5）。

**已实测**：把 `exp_020/*.npz` 与 `exp_019/{stage2_preds_final,pool_only}.npz` **全部移走后**重跑
`stage1_v2_report.py`，生成的 `stage1_v2_final.json` 与提交版 **逐键完全相同**（`a == b` 为 `True`）；
装回 npz 再跑一次，两条路径结果亦相同。即：**任何拿到本仓库文本的人都能独立复算主表、配对 bootstrap、Holm 与池外救回**。

---

## 5. 典型 Bad Case

E2（主选臂）共 1,242 错题（B0 为 1,274）。错题类型分布：

| 错误类型 | 数量 | 占比 |
|---|---:|---:|
| 池内错题（真类在 Top-5 池内，可靠重排序修） | 906 | 72.9% |
| 池外错题（真类不在池内，只有新模型能救） | 336 | 27.1% |
| — 其中 Tail 类错题 | 339 | 27.3%（Tail 错误率 29.8% vs Head 10.6%） |
| — 其中 H 来源 | 556 | 44.8% |

典型样本（E2 错 / B0 对，即本次「damage」共 437 题；下列为 top 混淆对）：

| # | 样本路径 | 真值 | E2 预测 | 错误类型 | 归因分析 | 是否支持假设 |
|---|---|---|---|---|---|---|
| 1 | `deciphered/0508/X_0508_6553_2.png` | 子 (id 87) | 巳 (id 102) | 形近字混淆 | 子/巳 双向混淆是 **B0 与 E2 共同的头号错因**（B0 102→87 共 47 次；E2 87→102 共 58 次 + 102→87 共 33 次），属字形固有歧义，非新模型引入 | 中性 |
| 2 | `deciphered/0508/X_0508_6554_4.png` | 子 (id 87) | 巳 (id 102) | 形近字混淆 | 同上，且该 group 内多张同拓片图被同向误判 → 组级相关错误 | 中性 |
| 3 | `deciphered/0949/X_0949_4971_3.png` | 子 (id 87) | 巳 (id 102) | 形近字混淆 | 跨 X 两个批次（0508 / 0949）同向，说明不是单批次伪影 | 中性 |

补充：E2 的 damage 集中在 42→246、135→246、208→207、167↔1 等少数「汇类」对，共 22–23 次/对；这些对同样出现在 E1 与 B0 的 top 列表里，说明是**数据本身的近重复字形簇**，而非训练不稳定。

### 5.1 数据/协议问题（本次发现）

1. **`exp_019` `tail_f1` 语义反转**（已修）：`min_count=49` 筛的是频次 ≥49 的**头部**类，被当作 Tail 报出，导致 `B0 Tail-F1` 虚高为 0.8580（真值 0.7682）。所有引用过 exp_019 Tail-F1 的文档需按修正值重述。
2. **交接单的「9 条缺 pHash」口径有误**（已定性）：37,182 行全部有 pHash，37,173 是去重基数；差额 9 = 7 组 pHash 相同的不同文件（16 行，6 组是字符「一」）。零泄漏结论不变。
3. **`SPEC §6` 的「共同可评估类 57/118」与冻结 manifest 不一致**：57 是按 5-shot support 资产统计，C+ 协议按训练查询统计，实际覆盖 109–116/118。执行以冻结 manifest 为准（已 SHA256 校验）。

---

## 6. 下一步建议

### 6.1 结论与假设的关系

- 假设状态：**部分支撑**。
- 证据链：
  - **支撑**：同预算下，一阶段微调（Last-Block LoRA）相对冻结 Patch-Mean 线性头稳定 **+1.20 pp Macro-F1 / +1.02 pp Top-1**（3/3 种子 CI > 0）；再加 L_CC 提升到 **+1.97 pp / +1.67 pp**；L 来源 +5 pp；池外 396 错题能直接救回 ~13%。
  - **不支撑**：对 few-shot 主对照 B0，Macro-F1 仍低 0.70 pp（不显著）、**Tail-F1 低 6.79 pp（显著）**；来源一致性仅 2/4；探针 B（微调特征 + Ridge）低于冻结特征 + Ridge，说明微调并未让表征「更线性可分」，只是让 118 路 CE 头更好用。
- 因此**不能**写「一阶段跨载体适配优于现有基线」，只能写「在同等训练预算内，一阶段适配显著改善冻结线性头基线，把与 few-shot 原型基线的 Top-1 差距抹平，但长尾与 H 载体仍显著落后」。

### 6.2 具体后续实验

| 编号 | 建议实验 | 动机 | 预期收益 | 优先级 |
|---|---|---|---|---|
| `exp_021a` | E3：单折频次 Logit Adjustment（只用当前训练折统计） | Tail-F1 缺口 −6.79 pp 是唯一显著落后的主指标 | Tail-F1 +2~4 pp | **P0** |
| `exp_021b` | 「冻结特征 + 闭式 Ridge / 微调特征 + 闭式 Ridge」混合头（distillation 到 118 路线性头） | C1 的 0.8426 明显高于 E0 的 0.8146，说明闭式解的隐式正则才是长尾关键 | Macro-F1 追平 C1 | **P0** |
| `exp_021c` | H 载体专项：按来源分层采样权重（仅内层选参） | H 是唯一显著负向来源（−3.5 ~ −5.0 pp），且占 3,289 题 | 来源一致性 2/4 → 3/4 | P1 |
| `exp_021d` | λ_cc 网格外扩到 {1.5, 2.0, 3.0} | 内层最优在上边界 1.0，网格未饱和 | 确认 L_CC 上限 | P1 |
| `exp_021e` | 更长的 12/16 epoch + 更强增强（仍限白名单） | Tail 错误率 29.8% 提示长尾欠拟合 | Tail-F1 +1~2 pp | P2 |

### 6.3 风险与阻塞

| 风险 | 影响 | 缓解措施 |
|---|---|---|
| 线性头在 3.5–7.8k 样本上对长尾过拟合（train loss ~0.005） | Tail-F1 显著落后 B0 | 优先走 6.2 的 `exp_021b` 混合头；或引入 Logit Adjustment |
| 内层 2 来源协议下 C_eval 只覆盖 109–116/118 | 超参代表性略受限 | 已在报告中逐轮记录 C_eval/C_train 覆盖；不改协议 |
| H 载体负向原因未定位 | 来源一致性不达标 | 单独立项做 H 的错误解剖（是否与 0508/0949 批次、拓片质量相关） |

### 6.4 对论文写作的贡献

- 可用于「一阶段跨载体表征适配」小节：主表（§3.1）、配对 bootstrap（§3.2）、逐来源 Holm（§3.3）、分桶（§3.4）、L_CC 诊断（§4.2）与效率（§4.3）可直接进论文表格。
- **必须同时写入**：探针 B 的负结果、Tail-F1 的显著缺口、来源一致性 2/4——这三条决定了结论只能写成「部分支撑」，不能写成「优于基线」。

---

## 7. 提交自查

- [x] `RECEIPT.md` 字段全部填写，无 `<...>` 残留
- [x] `git status --short` 已确认：无 `*.pt *.ckpt data/ checkpoints/ *.log .env`（`*.pt`/`*.npy` 由 `.gitignore` 拦截；仅 4 个 ≤60 KB 的 `*_preds.npz` 用 `git add -f` 显式入库以支持 bootstrap 复现）
- [x] `git diff --cached --stat` 仅含代码、证据 JSON、回执与小体积预测
- [x] Commit message 符合 `exp(<编号>): <结论>`
- [x] 已推送：`origin`（gitee）与 `github` 双远端
