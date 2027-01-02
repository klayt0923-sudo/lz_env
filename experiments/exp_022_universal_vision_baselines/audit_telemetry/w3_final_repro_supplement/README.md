# EXP022 Option B · 统计复现补档（Tail-27 / Tail-30 双口径 + 10,000 次配对 Group-Cluster Bootstrap）

> 只读补档：**零源码修改**（本目录仅新增文件；`runs_optionb/`、既有 `w3_final/` 未动）。
> 运行环境：`/home/lhdx/miniconda3/envs/lz_env/bin/python`（Python 3.10.22 / NumPy 1.26.4 / SciPy 1.14.1 / torch 2.5.1+cu121），纯 CPU（`CUDA_VISIBLE_DEVICES=""`），只读冻结资产。

## 文件

| 文件 | 说明 |
|---|---|
| `repro_tail27_tail30_bootstrap.py` | 可独立复现脚本：读取冻结 Option B / Batch1 `runs.jsonl` 所引用的 36 份 outer preds + 冻结 `split`（`stage1_v2.load_split_raw`）→ 计算 Tail-30/Tail-27 指标、Δ、10,000 次配对 Group-Cluster Bootstrap 95% CI 与 Holm 校正，写严格 JSON |
| `tail27_tail30_bootstrap_report.json` | 结果（`allow_nan=False`）：3 臂 × 2 口径的 per-seed/sandwich、3 个配对对比的逐 seed Δ、95% CI、p_raw、p_holm、Holm 族 |
| `env_and_seeds.json` | Python/NumPy/SciPy/torch 版本、Bootstrap 参数与随机种子说明 |
| `preds_manifest.json` | 受控预测原件清单：**24 份 Option B outer preds**（2 臂×3 种子×4 折）+ 12 份 Batch1 `lora_bs@exp_001c` outer preds（对照），含绝对路径、字节数、**完整 SHA256**、行数 |
| `qgrp_anon_mapping.json` | **匿名化** `qgrp` 簇映射表（8,637 组 / 9,331 样本）：`g00001..` 由 `sha256(raw_qgrp)` 排序后编号；含 `group_sizes` 与 `sample_group`（按冻结 `qy` 数组下标）；**不含任何图像/路径** |

## 口径（与 `audit_telemetry/w3_final/` 完全一致）

- **Tail-30** = `stage1_v2.frozen_buckets(full_qy)["tail"]`（30 类，频次 15–49）；
- **Tail-27** = Tail-30 剔除三个零查询类 `FOCUS_ZERO = [107, 126, 209]`（覆盖对齐，EXP021 规格）；
- 逐 run（`arm, seed, fold`）在 fold 测试集上用冻结 `metrics_block` 口径：集合内 `den>0` 类的 F1 宏平均；
- 每 seed 值 = 4 个 Outer fold 折内指标均值；sandwich = 3 seeds 均值 ± 标准差（ddof0；`std_sample` 为 ddof1）；
- 配对对比：`supcon−nocontrast`、`supcon−batch1(lora_bs@exp_001c)`、`nocontrast−batch1`；
- Bootstrap：**逐 seed 独立** B=10,000，cluster=`qgrp`（8,637 组；seed 内 9,331 样本），两臂共享重采样权重（配对），`rng = np.random.default_rng(20261231 + seed)`；95% CI = 2.5%/97.5% 分位；add-one 双侧 p = `min(1, 2(k+1)/(B+1))`；**不拼接 3 种子**；
- Holm 校正族（每对比）= {`tail30_f1`, `tail27_f1`} × {s42,s43,s44} = **6 检验**（step-down）。

## 核心数值（sandwich 均值 ± std；Δ = 前者 − 后者）

| 臂 | Tail-30 | Tail-27 |
|---|---|---|
| e3_nocontrast | 0.7835 ± 0.0121 | 0.7940 ± 0.0137 |
| e3_supcon | 0.7735 ± 0.0116 | 0.7829 ± 0.0116 |
| batch1 lora_bs@exp_001c | 0.7796 ± 0.0154 | 0.7908 ± 0.0169 |

| 对比 | 指标 | Δ (mean ± std) | 逐 seed Δ / 95% CI / p_raw / p_holm |
|---|---|---|---|
| supcon − nocontrast | Tail-30 | **−0.0100 ± 0.0179** | s42 −0.0342 [−0.0507,+0.0002] p=0.0520 holm=0.3024；s43 +0.0087 [−0.0221,+0.0294] p=0.7833 holm=1；s44 −0.0046 [−0.0253,+0.0198] p=0.7975 holm=1 |
| | Tail-27 | **−0.0110 ± 0.0190** | s42 −0.0372 [−0.0543,+0.0000] p=0.0504 holm=0.3024；s43 +0.0073 [−0.0259,+0.0294] p=0.9055 holm=1；s44 −0.0032 [−0.0248,+0.0235] p=0.9207 holm=1 |
| supcon − batch1 | Tail-30 | −0.0061 ± 0.0051 | s42 −0.0040 [−0.0241,+0.0209] p=0.8803 holm=1；s43 −0.0011 [−0.0302,+0.0152] p=0.5519 holm=1；s44 −0.0131 [−0.0356,+0.0067] p=0.1914 holm=1 |
| | Tail-27 | −0.0079 ± 0.0053 | s42 −0.0010 [−0.0215,+0.0249] p=1 holm=1；s43 −0.0086 [−0.0370,+0.0114] p=0.3198 holm=1；s44 −0.0140 [−0.0375,+0.0075] p=0.1958 holm=1 |
| nocontrast − batch1 | Tail-30 | +0.0040 ± 0.0185 | s42 +0.0302 [+0.0027,+0.0444] p=0.0242 holm=0.1210；s43 −0.0098 [−0.0368,+0.0149] p=0.4230 holm=0.9191；s44 −0.0085 [−0.0339,+0.0097] p=0.3062 holm=0.9191 |
| | Tail-27 | +0.0032 ± 0.0235 | s42 +0.0362 [+0.0067,+0.0513] p=0.0106 holm=0.0636；s43 −0.0159 [−0.0420,+0.0139] p=0.3204 holm=0.9191；s44 −0.0108 [−0.0374,+0.0088] p=0.2298 holm=0.9191 |

**结论要点**：Tail-30 → Tail-27 覆盖对齐后，e3_supcon 仍低于 e3_nocontrast ~1.0–1.1 pp（n.s.，Holm 后不显著；s42 原始 p≈0.05）；e3_supcon 与 Batch1 lora_bs 几乎持平（Δ −0.6/−0.8 pp，n.s.）；e3_nocontrast 略高于 Batch1（+0.4/+0.3 pp，s42 单 seed 显著 p=0.024/0.011，Holm 后 0.121/0.064 不显著）。三者对 Tail 的差异全部落在「无显著差异」区间。

## 复现命令（只读；需在 lab-3090 上）

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 \
  /home/lhdx/miniconda3/envs/lz_env/bin/python -B \
  experiments/exp_022_universal_vision_baselines/audit_telemetry/w3_final_repro_supplement/repro_tail27_tail30_bootstrap.py \
  --out /tmp/suppl_out/tail27_tail30_bootstrap_report.json
```
（脚本依赖服务器上的冻结路径：`/home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines/`、`/home/lhdx/r08/exp022/runs_batch1/`、`exp_020_cross_carrier_repr/stage1_v2.py`；`preds_manifest.json` 给出 36 份 preds 的完整 SHA256 以便校验原件。）
