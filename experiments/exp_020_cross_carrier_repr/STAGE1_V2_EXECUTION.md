# EXP020 Stage 1 v2 执行说明（实现 ↔ 硬约束对照 + 决策留痕）

> 本文件记录 `stage1_v2.py` 的落地口径、每轮门控证据与所有偏离/裁决，供联合审定逐条核对。
> 结果数字见 `STAGE1_V2_REPORT.md` / `stage1_v2_final.json`。

## 0. 环境与纪律

| 项 | 值 |
|---|---|
| 节点 | `lhdx-WS-C621E-SAGE-Series`（实验室 R08，2×RTX 3090 24 GB） |
| 正式训练 | **`CUDA_VISIBLE_DEVICES=0` 全程单卡**；显存峰值见 §6 |
| GPU1 使用声明 | 仅在**代码路径校验**阶段用了 2 次、每次 ≤5 分钟（`stage1_v2_e2_dryrun.py`、`stage1_v2_head_audit.py`），**未参与任何正式训练或交付数字** |
| 关机/重启 | **零**（共享预约节点，全程未执行 `shutdown`/`reboot`） |
| 环境 | conda `lz_env`（Python 3.10.22 / torch 2.5.1+cu121 / peft） |
| 代码位置 | 本地 `experiments/exp_020_cross_carrier_repr/stage1_v2.py` → scp 至远端 `/home/lhdx/r08/exp020/` |

## 1. 六条硬约束 → 实现位置 → 断言证据

| # | 约束 | 实现 | 证据（断言输出） |
|---|---|---|---|
| 1 | 统一起点 + 精确特征 | `base_model()` 用项目内 `build_model("dinov2_b14_full", num_classes=254)` 载入 `exp_001c/A0_80_full_s42/best_val_macro_f1.pt`（**无 timm 原版路径**）；`patch_mean()` 严格 `o = model(x, return_patches=True)` → `o["patches"].mean(1)`，**不额外套 norm**；`to_input()` 复刻 `convert("L")→resize(224,BICUBIC)→/255→复制3通道→ImageNet mean/std` | 对齐门控：**`cos_mean = 1.00000000`**，`max_abs_diff = 3.19e-4`（32 张，bf16，对照 `exp_010a/cache/dinov2_patches.npy` 的 `.mean(0)`）→ `stage1_v2_smoke.json > alignment` |
| 1b | 移除原 254 类头、挂新头 | `strip_legacy_head()`：`proj → Identity`、`classifier_weight → 冻结 (1,768) 全零占位`、`log_scale → 冻结标量`，共移除 **523,777** 参数；新头 `Heads(768→118)` = **90,742**、`Heads(768→128)` = **98,432**，均独立随机初始化 | `structure.legacy_head_removed = {proj_shape:[512,768], classifier_weight_shape:[254,512], n_params_removed:523777}` |
| 2 | LoRA 只挂两处 + 严格冻结 | peft `LoraConfig(target_modules=["blocks.11.attn.qkv","blocks.11.attn.proj"], r, alpha=16, dropout=0.05)`；`audit_frozen()` 断言：可训练集 ⊆ LoRA、`patch_embed`/`blocks.0`/`blocks.10`/`norm.weight`/`norm.bias` 全冻结 | `r8=36,864` / `r4=18,432`（与 8·(768+2304)+8·(768+768) 精确相符）；`lora_shapes = {qkv/A:[r,768], qkv/B:[2304,r], proj/A:[r,768], proj/B:[768,r]}`；**零初始化等变误差 = 0.0（r4/r8 逐元素）** |
| 2b | 冻结权重梯度严格为零 | `verify_grad_freeze()` 在训练后遍历全部参数：`requires_grad=False` 的 `p.grad` 必须为 `None`；可训练参数必须有有限梯度 | 每次训练均记录 `frozen_with_grad = 0`、`n_trainable_missing_grad = 0` → `grad_audit.pass = True`（84 内层 + 36 外层 run 全 True） |
| 3 | 位置索引 → 真实类别 ID | `predict()` 末行 `pred = labels[argmax]`，并断言 `set(unique(pred)) ⊆ set(labels)`；`metrics_block()` 入口再断言一次；`allpred` 落盘前断言全 ≥0 且覆盖 9,331 | `stage1_v2_outer_seed*_preds.npz` 里 E0/E1/E2 均为真实类别 ID（0–253 稀疏取值），非 0–117 位置索引 |
| 3b | 统一评测函数 | `metrics_block()` 一套代码同时服务 B0/B2/E0/E1/E2/探针B：118×118 混淆矩阵 → Top-1 / Macro-F1 / Weighted-F1 / Tail-F1（冻结 30 类）+ Head/Medium/Tail 分桶 | B0 复算 = **0.863466 / 0.841391 / 0.855707 / 0.768248**，与 `exp_019` 修正后文件、`P0_metric_audit.json` 逐位一致 |
| 4 | 严格 C+ 嵌套 | `reconstruct_splits()` 逐行复刻 `stage1_manifest.py`，并用 manifest 的计数 / 缺 5shot 类 / 泄漏断言 / **外层划分 SHA256** 硬校验 | 16 项全部一致（`stage1_v2_prep.json > checks`，外层 SHA256 如 X = `3762717…2eaa`）；内层 C_eval 覆盖 **109–116/118**，不可训练类 `classes_untrainable_but_in_val` 按规格记错判 |
| 4b | 内层屏蔽 | `mask_classes=C_train` 做 `-inf` 屏蔽（**只屏蔽零训练样本类**），`subset=C_eval` 用于选参 Macro-F1 | 每轮 `n_C_train` / `n_C_eval` / `untrainable_in_val` 落盘于 `stage1_v2_prep.json` |
| 4c | 外层零窥探 | `train_run(val_pos=None)`：外层训练**完全不建验证集**、不早停、不存 best，直接取最后一个 epoch；rank/λ/轮数全部读 `stage1_v2_selection.json` | `stage1_v2_selection.json` 由内层阶段写出；外层脚本只读不写 |
| 5 | 损失与公平控制 | `l_cc()`：`pos = same_y ∧ ¬same_s ∧ ¬same_g ∧ ¬eye`、`neg = ¬same_y ∧ ¬same_g ∧ ¬eye`、`log_softmax(masked_fill(¬(pos∨neg), -1e4))` → **分母仅 P∪N**；只对 `|P(i)|>0` 的 anchor 求均值；整批无正样本返回 `z.sum()*0`（L_CC=0） | 实测 `valid_anchor_ratio = 1.000`、`mean_pos_per_anchor ≈ 2.00`、`no_pos_batch = 0.0`；`grad_norm_ratio_cc_over_cls` 随 λ 线性变化（λ=0.3 → 0.220，λ=1.0 → 0.743）→ `stage1_v2_e2_dryrun.json` |
| 5b | 同预处理/同增强/同采样器/同预算 | 三臂共用 `to_input` + `augment`（亮度/对比度抖动 + 轻高斯噪声；**无翻转/旋转/弹性/CutMix**）+ `SourceClassSampler`（每批 8 类 × 2 来源 × 2 张）+ 8 epoch + AdamW(lr_head 1e-3, lr_lora 5e-4, wd 0.01) + warmup 5% + cosine + grad_clip 1.0 | E0/E1/E2 只在 `rank`/`λ_cc` 上不同；两头部**恒挂载**（λ=0 时冻结度量头）→ 参数量 E0 90,742 / E1 109,174 / E2 207,606（`stage1_v2_head_audit.json` PASS） |
| 6 | 先冒烟后全量 | `--stage smoke`：① 划分重建 ② 特征对齐 ③ 零初始化等变 ④ 结构/参数 ⑤ 冻结梯度 ⑥ E0 与 E1-r8 真跑（8 epoch，比规格的 1 epoch 更严）⑦ 指标无倒挂 | **12/12 PASS**（`stage1_v2_smoke.json > checks`）：E0 内层 Top-1 0.8096 / E1-r8 0.8137 均落在规格 ~0.80–0.87 带内；`macro_f1 ≤ top1 + 0.02` 两侧均满足（无倒挂） |

## 2. 本次一并清掉的两项 CPU 欠账

1. **`exp_019` `tail_f1` 语义反转**：根因 `stage2_full.py:387` 的 `macro_f1(..., min_count=49)` 筛的是 `support >= 49`，即**头部 30 类（最低频 96）**，却被当作 Tail。
   修正脚本 `fix_exp019_tail_f1.py` 从完整 118×118 混淆矩阵切**冻结 30 类 Tail**（频次 15–49，与 `{count ≤ 49}` 集完全等价，已断言），full 与 per-fold 同步重算，旧值留档到 `tail_f1_legacy_min_count49`。
   **B0 0.858037 → 0.768248**、**B2 0.858802 → 0.769864**（与交接单预期 0.7682 / 0.7699 一致）；top1/macro/weighted/gates/bootstrap 未受影响（不读该列）。
   审计明细：`exp019_tail_f1_fix.json`。
2. **pHash 差额定性（交接单口径需修正）**：交接单称「37,182 条 SHA256、37,173 条 pHash，请记录缺失 pHash 的 9 条路径」。
   实际复算：`train_backbone` **37,182 行全部有可解析 pHash，无缺失**；37,173 是 `set(phash)` 的**去重基数**，差额 9 = **7 组 pHash 完全相同的不同文件（16 行）**（md5 各异），其中 6 组集中在字符「一」（单横笔画，64-bit pHash 必然碰撞），1 组跨「五/士」。
   对零泄漏结论无影响（门控是 HUST 侧现算 pHash 对 Jiandu 集合做 Hamming≤5 比对，采集侧用去重集合；实测 dist0=0 / dist≤5=0）。
   证据：`exp001c_phash_gap.json`；结论已写入 `exp001c_provenance_leakage_audit.json > phash_completeness_note`。

## 3. 偏离与裁决（全部留痕）

| 项 | 规格/交接单 | 实际 | 理由 |
|---|---|---|---|
| 冒烟轮数 | 1 epoch | **8 epoch（完整预算）** | 1 epoch 时随机初始化头尚未收敛，Top-1 落点无法用于判断「起点是否正确」；8 epoch 单轮只需 ~1 分钟，门控更严 |
| epoch 预算 | `exp020_stage1_config.json` 写 12 / patience 3 | **8** | 交接单明确「8 epoch 训练预算」，且为更晚指令；patience 3 保留（内层早停，外层不用） |
| 度量头挂载 | 硬约束 #1 要求挂 90,742 + 98,432 两头 | **两臂恒挂载**，λ=0 时冻结度量头 | 满足「两头部都挂」的字面要求，同时不给 E1 引入无用梯度/权重衰减；参数量断言见 `stage1_v2_head_audit.json` |
| 配方敏感性 | — | wd 0.01 → 0.05 只让 E0 变 −0.2 pp、E1 变 +0.0 pp | 说明冻结配方不是瓶颈，**故不改**（避免事后调参）；E0 的弱来自「118 路 CE 线性头 vs 闭式 Ridge」，同特征 Ridge（C1）0.8642 / 0.8426 明显更高 |
| SPEC §6 阻塞项 | 「共同可评估类 57/118」 | 冻结 manifest 的内层 C_eval 覆盖 **109–116/118** | SPEC §6 的 57 类是**按 5-shot support 资产**统计；C+ 协议按**训练查询**统计可训练类，两者口径不同。以冻结 manifest 为准（已 SHA256 校验） |
| GPU1 | 只允许 GPU0 | 2 次 ≤5 分钟代码校验 | 见 §0 声明；正式训练与交付数字全部来自 GPU0 |

## 4. 复现命令

```bash
PY=/home/lhdx/miniconda3/envs/lz_env/bin/python
cd /home/lhdx/r08/exp020
CUDA_VISIBLE_DEVICES=0 $PY stage1_v2.py --stage prep      # 图像缓存 + 划分重建(含 SHA256 校验)
CUDA_VISIBLE_DEVICES=0 $PY stage1_v2.py --stage smoke     # 12 项门控
CUDA_VISIBLE_DEVICES=0 $PY stage1_v2.py --stage inner     # 84 runs（E0×12 + r4×12 + r8×12 + λ网格×48）
CUDA_VISIBLE_DEVICES=0 $PY stage1_v2.py --stage outer --seed 42 --save-ckpt
CUDA_VISIBLE_DEVICES=0 $PY stage1_v2.py --stage outer --seed 43
CUDA_VISIBLE_DEVICES=0 $PY stage1_v2.py --stage outer --seed 44
CUDA_VISIBLE_DEVICES=0 $PY stage1_v2.py --stage probeB    # 探针 B（用 seed42 四折 checkpoint）
CUDA_VISIBLE_DEVICES=0 $PY stage1_v2.py --stage efficiency
# 本地（纯 CPU）汇总：
python experiments/exp_020_cross_carrier_repr/stage1_v2_report.py
```

## 5. 产物清单（远端 `/home/lhdx/r08/exp020/` → 回传仓库）

| 文件 | 内容 |
|---|---|
| `stage1_v2_prep.json` | 划分重建校验、分桶冻结、每轮 C_train/C_eval 覆盖 |
| `stage1_v2_smoke.json` | 12 项冒烟门控 + 逐轮曲线 |
| `stage1_v2_head_audit.json` | 两头部挂载 / 参数量 / 冻结口径断言 |
| `stage1_v2_e2_dryrun.json` | L_CC 路径校验（anchor 比例、正样本数、梯度比） |
| `stage1_v2_runs.jsonl` | 每个 run 一行（含完整逐轮曲线与诊断） |
| `stage1_v2_inner.json` / `stage1_v2_selection.json` | 内层 84 runs 结果 / 冻结选参（rank、λ、轮数） |
| `stage1_v2_outer_seed{42,43,44}.json` + `_preds.npz` | 外层 4 折 × 3 臂逐折与 pooled 指标、真实类别 ID 预测 |
| `ckpt_v2/outer_seed42_fold{ X,G,H,L }_{E0,E1,E2}.pt` | seed 42 外层 4 折 checkpoint（探针 B 与效率实测复用） |
| `stage1_v2_probeB_seed42.json` + `_preds.npz` | 探针 B |
| `stage1_v2_efficiency.json` | 延迟 / 峰值显存 / 精确可训练参数量 |
| `stage1_v2_final.json` / `STAGE1_V2_REPORT.md` | 终审交付包（本地汇总生成） |
