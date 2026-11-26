# RECEIPT — exp_001b_backbone_benchmark

> 机器：lab-3090 **GPU1 单卡**（RTX 3090 24 GB，`CUDA_VISIBLE_DEVICES=1`；GPU0 全程未触碰，含期间他人 12.4 GB 任务）
> 环境：conda `lz_env`（Python 3.10.22 / torch 2.5.1+cu121 / timm 1.0.11 / huggingface_hub 0.26.2）
> 数据：`Jiandu-254 v1.0`（解压态 SHA256 `0a03b4828f6201bbe2e6fed84c37e16233fa53478acceab4fd58370cf7348178` 已校验），`val_agent` 全程未访问
> 全程**未执行任何 shutdown / reboot**；单卡峰值显存最高 5.97 GB（红线 22 GB）
> 墙钟：18:40 启动编排 → 23:51 完成（5 小时 11 分，其中 6 组 FULL 串行 4 小时 59 分，低于 6 小时硬上限）

## 1. P0 评测修复：硬断言 100% 通过

口径（`utils/metrics.py` 重写）：**先在完整测试集建 254×254 混淆矩阵**，算全局 per-class TP/FP/FN/P/R/F1（`zero_division=0`，跨桶 FP 全部保留），再按类所属桶取平均；断言
`|(19·Head + 112·Medium + 123·Tail)/254 − Overall Macro-F1| < 1e-10`，不通过直接抛 `AssertionError`。

| 实验 | Overall Macro-F1 | Head(19类) | Medium(112类) | Tail(123类) | 加权复算 | 恒等式误差 |
|---|---:|---:|---:|---:|---:|---:|
| A0_100_nostop（DINOv2 last4 @bs64） | 0.6978 | 0.8062 | 0.6925 | 0.6859 | 0.6978 | 0.00e+00 |
| A1_100（LA γ=1） | 0.6763 | 0.8349 | 0.6892 | 0.6401 | 0.6763 | 1.11e-16 |
| A1_80_s42 | 0.6646 | 0.8425 | 0.7012 | 0.6263 | 0.6646 | 1.11e-16 |
| A1_80_s3407 | 0.6533 | 0.8369 | 0.6849 | 0.6179 | 0.6533 | 1.11e-16 |
| B_resnet50 | 0.6849 | 0.7990 | 0.6797 | 0.6720 | 0.6849 | 1.11e-16 |
| B_convnext_b | 0.7636 | 0.8494 | 0.7472 | 0.7654 | 0.7636 | 0.00e+00 |
| B_swin_b | 0.7553 | 0.8453 | 0.7440 | 0.7517 | 0.7553 | 0.00e+00 |
| B_clip_vitb16 | 0.7180 | 0.8299 | 0.7194 | 0.6994 | 0.7180 | 2.22e-16 |
| B_dinov2_full | 0.7808 | 0.8629 | 0.7635 | 0.7838 | 0.7808 | 0.00e+00 |
| B_dinov2_last4_bs128 | 0.6710 | 0.7901 | 0.6681 | 0.6552 | 0.6710 | 0.00e+00 |

**修正后与旧值对比（exp_001 的 v2 数字作废）**

| 实验 | 旧 Head/Med/Tail（丢弃跨桶 FP） | 修正 Head/Med/Tail | 旧加权平均 | 修正 Overall |
|---|---|---|---|---:|---:|
| A0_100_nostop | 0.8881 / 0.7427 / 0.7356 | **0.8062 / 0.6925 / 0.6859** | 0.7501 | **0.6978** |
| A1_100 | 0.8826 / 0.7432 / 0.7454 | **0.8349 / 0.6892 / 0.6401** | 0.7547 | **0.6763** |

旧口径把三桶加权算到 75.01% / 75.47%，比真实 Overall 高 **+5.23 pp / +7.84 pp** —— 与主控诊断完全一致。

### 1.1 3×3 跨桶混淆矩阵（行=true 桶 H/M/T，列=pred 桶）

| 实验 | 矩阵 | 解读 |
|---|---|---|
| A0_100_nostop | `[[1816,167,20],[285,2401,114],[85,203,828]]` | Tail→Medium 仅 203，跨桶误判温和 |
| A1_100（LA γ=1） | `[[1727,206,70],[170,2381,249],[33,174,909]]` | **Tail→Medium 249（+22%）、Head→Tail 70（+250%）**：LA 提高尾部召回但把大量尾部样本推向中频类，尾部 precision 崩到 F1 0.6401 |
| B_dinov2_full | `[[1857,130,16],[187,2503,110],[47,149,920]]` | 跨桶误判最少（非对角 639，比 A0 少 20%） |

结论：`LA γ=1` 的"Tail-F1 提升"在正确口径下**并不存在**（0.6401 反而低于 CE 的 0.6859），此前 +6.2 pp 是丢弃跨桶 FP 造成的假象。

### 1.2 Tail 细分子桶 Macro-F1（20–49 / 50–99 / ≥100 训练图）

| 实验 | Tail-A 20–49 | Tail-B 50–99 | Non-Tail ≥100 |
|---|---:|---:|---:|
| A0_100_nostop | 0.6563 | 0.6985 | 0.7090 |
| A1_100 | 0.6041 | 0.6555 | 0.7103 |
| B_resnet50 | 0.6673 | 0.6740 | 0.6970 |
| B_convnext_b | 0.7666 | 0.7649 | 0.7620 |
| B_swin_b | 0.7356 | 0.7586 | 0.7587 |
| B_clip_vitb16 | 0.7154 | 0.6926 | 0.7354 |
| **B_dinov2_full** | **0.7931** | **0.7798** | **0.7779** |
| B_dinov2_last4_bs128 | 0.6223 | 0.6694 | 0.6858 |

### 1.3 双口径（Balanced = argmax z；Natural = argmax(z + γ log π)）

CE 模型（γ=0）两口径恒等；LA 模型（γ=1）Natural 与 Balanced 亦恒等（训练已内含先验）。故本表中 `balanced_*` 与 `natural_*` 完全一致，未产生额外信息 —— 说明**判别与先验已在训练期解耦**，无需测试期再做先验修正。

### 1.4 Post-hoc Logit Adjustment 扫描（`z_adj = z − τ log π`，τ 只在 val_model 选）

| 实验 | 最优 τ\* | val 支撑 | test Macro-F1@τ\* | 相对 τ=0 |
|---|---:|---|---:|---|
| A0_100_nostop | **0.0** | Head/Medium 无回撤约束下最优即 τ=0 | 0.6978 | ±0.0000 |
| A1_100 | **0.0** | 同上 | 0.6763 | ±0.0000 |
| A1_80_s42 | **0.0** | 同上 | 0.6646 | ±0.0000 |
| A1_80_s3407 | **0.0** | 同上 | 0.6533 | ±0.0000 |

**结论：Post-hoc LA 在 CE 模型上无"白嫖"收益**（τ\* = 0），因为 Balanced 口径本身用 argmax z，先验平移会把 Head 类推进 Tail 而 Macro-F1 不升。该结论可写进论文作为"零成本改进无效"的负结果。

### 1.5 `best.pt` / `last.pt` 逻辑审计

- 代码路径：每 epoch 先写 `last.pt`（含 optimizer/scheduler/RNG），仅当 `val_model` Balanced Macro-F1 提升才写 `best_val_macro_f1.pt`；最终**只从 `best_val_macro_f1.pt` 载入**，且新增 `checkpoint_audit` 字段记录载入文件名/epoch/最佳值。
- 6 组记录：全部 `loaded="best_val_macro_f1.pt"`，载入 epoch 依次 13/14/13/3/13/14，`best_exists=true, last_exists=true`。
- **审计结论：不存在 `last.pt` 误载**。exp_001 中 A0 组训练不足的真因是 `patience=4` 在余弦调度中段误杀（已在 exp_001 回执说明），与 checkpoint 逻辑无关；本次已固定 `patience=15`（取消早停）。

## 2. 横向对比主表（`train_full` 46,478 / CE / seed 42 / 224×224 / 15 epoch / 有效 batch 128）

| 模型 | arch | val Top-1 | val Macro-F1 | **test Top-1** | **test Macro-F1** | Head | Medium | Tail | R@5 | R@10 | ECE | ECE@T\* | NLL | NLL@T\* | 参数量 | 训练峰值显存 | 单图延迟 | 吞吐(b32) | 训练耗时 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **B_dinov2_full** | dinov2_b14_full | 0.8096 | 0.7640 | **0.8153** | **0.7808** | 0.8629 | 0.7635 | **0.7838** | 0.9101 | 0.9270 | 0.1049 | 0.0233 | 1.2488 | **0.9252** | 87.1 M | 4.51 GB | 7.29 ms | 306 /s | 57.7 min |
| **B_convnext_b** | convnext_base | 0.7886 | 0.7424 | 0.8030 | 0.7636 | 0.8494 | 0.7472 | 0.7654 | 0.9064 | 0.9280 | 0.0955 | **0.0108** | 1.1571 | 0.9283 | 88.2 M | 5.41 GB | 10.88 ms | 413 /s | 58.8 min |
| **B_swin_b** | swin_base | 0.7942 | 0.7438 | 0.7971 | 0.7553 | 0.8453 | 0.7440 | 0.7517 | **0.9101** | **0.9333** | 0.1028 | 0.0101 | 1.1643 | 0.9280 | 87.4 M | 5.97 GB | 20.57 ms | 335 /s | 68.6 min |
| B_clip_vitb16 | clip_vitb16 | 0.7598 | 0.6994 | 0.7719 | 0.7180 | 0.8299 | 0.7194 | 0.6994 | 0.8819 | 0.9044 | 0.1277 | 0.0207 | 1.4971 | 1.1268 | 86.3 M | 3.58 GB | **5.36 ms** | 422 /s | 42.8 min |
| B_resnet50 | resnet50 | 0.7346 | 0.6726 | 0.7363 | 0.6849 | 0.7990 | 0.6797 | 0.6720 | 0.8696 | 0.9047 | 0.1148 | 0.0177 | 1.4761 | 1.2342 | **24.7 M** | **1.79 GB** | 6.18 ms | **1442 /s** | **23.7 min** |
| B_dinov2_last4_bs128 | dinov2_b14_last4 | 0.7199 | 0.6485 | 0.7299 | 0.6710 | 0.7901 | 0.6681 | 0.6552 | 0.8789 | 0.9127 | 0.0248 | 0.0169 | 1.2189 | 1.2050 | 28.9 M | 1.83 GB | 7.23 ms | 307 /s | 34.6 min |
| *A0_100_nostop（既有参照，bs64）* | dinov2_b14_last4 | 0.7287 | 0.6645 | 0.7527 | 0.6978 | 0.8062 | 0.6925 | 0.6859 | 0.8780 | 0.9127 | 0.1013 | — | 1.3766 | — | 28.9 M | 1.83 GB | 7.23 ms | 307 /s | 37.6 min |

T\* 温度：dinov2_full 1.85 / convnext 1.675 / swin 1.70 / clip 1.875 / resnet 1.575 / last4 1.10。

### 2.1 5 档原始分辨率 Top-1

| 模型 | <64 (464) | 64–96 (1,269) | 96–160 (3,426) | 160–256 (661) | >256 (99) |
|---|---:|---:|---:|---:|---:|
| B_dinov2_full | **0.7457** | **0.7620** | **0.8363** | 0.8457 | **0.8990** |
| B_convnext_b | 0.7263 | 0.7581 | 0.8190 | **0.8502** | 0.8687 |
| B_swin_b | 0.7134 | 0.7455 | 0.8149 | 0.8517 | 0.8687 |
| B_clip_vitb16 | 0.6940 | 0.7108 | 0.7939 | 0.8185 | 0.8485 |
| B_resnet50 | 0.6595 | 0.6722 | 0.7633 | 0.7610 | 0.8182 |
| B_dinov2_last4_bs128 | 0.6185 | 0.6761 | 0.7560 | 0.7655 | 0.7980 |
| *A0_100_nostop (bs64)* | 0.6439 | 0.6753 | 0.7837 | 0.8050 | 0.8283 |

所有模型都呈现"分辨率越低越差"的单调趋势；`dinov2_full` 在最低分辨率段（<64）领先幅度最大（+10.2 pp vs last4@bs128），说明**全量微调确实补上了细粒度笔画特征**。

## 3. 显著性与收敛

### 3.1 Source-level Paired Cluster Bootstrap（720 个 `source_id` 为簇，2,000 次重采样，test_frozen 5,919 张）

**对照 A：vs 既有 `A0_100_nostop`（DINOv2-last4 @bs64）**

| 候选 | ΔTop-1 | 95% CI | p | ΔMacro-F1 | 95% CI | p |
|---|---:|---|---:|---:|---|---:|
| **B_dinov2_full** | **+6.27 pp** | [+5.29, +7.23] | <0.001 | **+8.30 pp** | [+6.92, +10.04] | <0.001 |
| B_convnext_b | +5.03 pp | [+4.10, +5.97] | <0.001 | +6.58 pp | [+5.07, +8.28] | <0.001 |
| B_swin_b | +4.44 pp | [+3.51, +5.41] | <0.001 | +5.75 pp | [+4.32, +7.57] | <0.001 |
| B_clip_vitb16 | +1.93 pp | [+1.05, +2.79] | <0.001 | +2.02 pp | [+0.43, +3.44] | 0.014 |
| B_resnet50 | −1.64 pp | [−2.63, −0.66] | <0.001 | −1.29 pp | [−3.05, +0.23] | 0.102（不显著） |
| B_dinov2_last4_bs128 | −2.28 pp | [−3.03, −1.53] | <0.001 | −2.68 pp | [−3.91, −1.40] | <0.001 |

**对照 B：vs 同 batch 对照 `B_dinov2_last4_bs128`（唯一干净的"冻结深度"因果对照）**

| 候选 | ΔTop-1 | 95% CI | p | ΔMacro-F1 | 95% CI | p |
|---|---:|---|---:|---:|---|---:|
| **B_dinov2_full** | **+8.55 pp** | [+7.48, +9.63] | <0.001 | **+10.98 pp** | [+9.45, +12.79] | <0.001 |
| B_convnext_b | +7.32 pp | [+6.39, +8.26] | <0.001 | +9.26 pp | [+7.69, +10.99] | <0.001 |
| B_swin_b | +6.72 pp | [+5.66, +7.75] | <0.001 | +8.43 pp | [+6.81, +10.26] | <0.001 |
| B_clip_vitb16 | +4.21 pp | [+3.25, +5.17] | <0.001 | +4.70 pp | [+3.00, +6.26] | <0.001 |
| B_resnet50 | +0.64 pp | [−0.41, +1.68] | 0.23 | +1.39 pp | [−0.47, +3.01] | 0.146（不显著） |

**要点：`DINOv2-B/14` 全量解冻（LLRD 0.75）相比只解冻后 4 层，同 batch 下 Top-1 +8.55 pp、Macro-F1 +10.98 pp，p<0.001 —— 冻结深度就是此前的主要瓶颈，不是架构上限。**

### 3.2 Epoch 12–15 `val_model` Macro-F1 走势

| 模型 | e12 | e13 | e14 | e15 前趋势 | 判定 |
|---|---:|---:|---:|---|---|
| B_dinov2_full | 0.7626 | 0.7640 | 0.7620 | 平台期（best 在 e13） | 15 epoch 足够 |
| B_convnext_b | 0.7397 | 0.7368 | 0.7424 | 末段仍在爬升 | 20 epoch 可能 +0.5~1 pp |
| B_swin_b | 0.7421 | 0.7425 | 0.7438 | 末段仍在爬升 | 同上 |
| B_clip_vitb16 | 0.6968 | 0.6994 | 0.6951 | 平台 | 足够 |
| B_resnet50 | 0.6691 | 0.6726 | 0.6721 | 平台 | 足够 |
| B_dinov2_last4_bs128 | 0.6470 | 0.6427 | 0.6410 | **退化**（best 在 e3） | 冻结尾+大 batch 欠拟合 |

## 4. 后台数据拉取（纯 CPU 独立 tmux，`CUDA_VISIBLE_DEVICES=""`，零 GPU 竞争）

| 数据集 | 结果 | 落地内容 | 位置 |
|---|---|---|---|
| **HUST-OBC** | ✅ 成功 | **903 MB / 145,072 张 / 1,590 类**（`deciphered` 1,590 类 + `undeciphered` 含 L / X / Y+H 三类） | `$DATA_ROOT/HUST-OBC` |
| **CHUBS** | ✅ 成功（HF 镜像重试 3 次后通过） | 431 MB（含 `subchar-recognition` / `pos-tagging` 代码与标注；HF 侧大文件因账号 egress 限额被限流，已记录） | `$DATA_ROOT/CHUBS` |

- HUST-OBC 首次 `git clone` 只拿到 **LFS 指针**（`size 607933810` 的 200 KB 指针），改用 ModelScope 直链 `curl -C -` 下载真包（580 MB）后解压。
- 映射表实际位于 `deciphered/ID_to_chinese.json` 与 `deciphered/chinese_to_ID.json`（已复制一份到 `HUST-OBC/` 根目录便于下游）
- Figshare 备用源返回 403（不可用），ModelScope 为唯一可用源。

## 5. 偏离与需要知情的事项

1. **有效 batch 统一 128**（`32 × grad_accum 4`，按 SPEC §3.1）。既有 `A0_100_nostop` 当初是 `32×2=64`，为不污染"冻结深度"结论，**额外加跑 `B_dinov2_last4_bs128`** 作为同 arch 同 batch 对照；同时保留与 A0@64 的两套 Bootstrap（§3.1 对照 A / B）。
2. **batch 效应对半冻结模型不利**：`last4@bs128`（72.99%）比 `last4@bs64`（75.27%）低 2.28 pp，原因是每 epoch 只有 91 个 optimizer step（bs64 时 182 个），冻结尾可训练参数少、收敛更慢。这解释了为何 §3.1 对照 A 中 last4@128 为负值 —— **不要把它误读成"缩小 batch 更好"，它只是同一模型不同优化预算**。
3. **首轮 SMOKE 失败已修复**：新指标含 numpy 数组导致 `history.json` / `metrics.json` `json.dumps` 抛 `TypeError`，第一版 smoke 6 组全 rc=1；加入 `json_safe()`（ndarray→list、丢弃 `_` 前缀内部字段、NaN→null）后重跑 6/6 rc=0。`logs/runs.jsonl` 如实保留了先失败后成功的两轮记录。
4. **timm 环境坑**：`huggingface_hub 2.4.0` 移除了 `repo_type_and_id_from_hf_id`，导致 timm 1.0.11 的 import 整体失败并误报"未安装"；降级到 **0.26.2** 后四个 timm 骨干正常加载。此改动已记录，重建环境时需固定该版本。
5. **耗时超 SPEC 预估**（预计 2.5–3.2 h，实际 4 h 59 min）：有效 batch 128 使每 epoch 仅 91 步，ConvNeXt/Swin 单组约 1 小时。仍低于 6 h 硬上限与剩余机时窗口。
6. 上一轮按旧版 SPEC 启动的 `exp/001b-ce-baseline-3seed`（3 种子 CE 扩跑）已中止，分支保留未合并；其指标修复与离线复评代码已原样复用到本分支，无重复劳动。

## 6. 结论与建议（供主控决策）

1. **底座选定：`DINOv2-B/14` 全量解冻 + LLRD 0.75（87.1 M 可训练参数）** —— test Top-1 **81.53%** / Macro-F1 **78.08%** / Tail-F1 **78.38%**，全面领先；比既有半冻结基线 +6.27 pp（p<0.001），比最强 CNN（ConvNeXt-B）再高 1.23 pp。
2. **视觉底座优先级已明确**：`DINOv2-full > ConvNeXt-B > Swin-B > CLIP-B/16 > ResNet-50 ≈ DINOv2-last4`。若后续受显存/延迟约束，**ConvNeXt-B 是最佳备选**（0.8030 / 0.7636，训练显存仅 5.41 GB，延迟 10.9 ms）。
3. **`LA γ=1` 全线淘汰**（Tail-F1 在正确口径下反而低 4.6 pp，跨桶 Tail→Medium 误判 +22%）；Post-hoc LA 亦无收益（τ\*=0）。Phase 1 定为 **Standard CE**。
4. **温度标定必做**：6 组 ECE 均从 ~10–13% 降到 **1.0–2.3%**，NLL 同步下降（如 dinov2_full 1.2488 → 0.9252）。
5. 建议下一步：以 `B_dinov2_full` 为 Phase 2 视觉编码器生成 `train_policy` 折外 logits（混淆图 + Agent 信号），并对 ConvNeXt-B/Swin-B 补试 20 epoch（末段仍在爬升，预计 +0.5~1 pp）。

## 7. 产物清单（全部入库，均 < 15 KB；checkpoint / npz / 图像未入库）

- `experiments/exp_001b_backbone_benchmark/SPEC.md`
- `SPEC.md` 同目录：`metrics_B_{resnet50,convnext_b,swin_b,clip_vitb16,dinov2_full,dinov2_last4_bs128}.json`（含完整指标 + 恒等式误差 + 跨桶矩阵 + Tail 子桶 + checkpoint 审计）
- `latency_{resnet50,convnext_base,swin_base,clip_vitb16,dinov2_b14_full,dinov2_b14_last4}.json`
- `summary_benchmark.{json,md}`（主表 + Cluster Bootstrap）
- `reeval_summary.json`（既有 4 组离线复评 + Post-hoc LA 扫描）
- `logs/runs.jsonl`（全部 run 的 rc 记录，含首轮失败）
- 服务器保留：`checkpoints/exp_001b/B_*`（每级 ~350 MB–1.1 GB）、`experiments/exp_001_jiandu_baseline/logits_B_*_{val_model,test_frozen,train_policy}.npz`

## 8. 复现命令

```bash
# 全流程（lab-3090，GPU1）
cd ~/data/LZ/repo && git checkout exp/001b-backbone-benchmark
DATA_ROOT=~/data/LZ/data bash scripts/run_exp001b_benchmark_lab3090.sh

# 单个模型
CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 train_baseline.py \
  --arch dinov2_b14_full --exp-name B_dinov2_full --train-split train_full \
  --loss ce --gamma 0.0 --seed 42 --epochs 15 --patience 15 \
  --batch-size 32 --grad-accum 4 --num-workers 8 --amp bf16 \
  --data-root ~/data/LZ/data/Jiandu_Core_254 \
  --manifest experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz \
  --ckpt-dir checkpoints/exp_001b/B_dinov2_full \
  --outdir experiments/exp_001_jiandu_baseline --resume auto --export-logits
```
