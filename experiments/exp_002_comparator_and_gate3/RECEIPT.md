# RECEIPT — exp_002_comparator_and_gate3

> 机器：lab-3090 **GPU1 单卡**（RTX 3090 24 GB，`CUDA_VISIBLE_DEVICES=1`）；期间 GPU0 始终是他人任务（16.9 GB / 100%），全程未触碰
> 环境：conda `lz_env`（torch 2.5.1+cu121 / timm 1.0.11 / transformers 4.50.3 / qwen-vl-utils）
> 数据：`Jiandu-254 v1.0`（解压态 SHA256 `0a03b482…48178` 校验通过）；冻结骨干 `A0_80_full_s42/best_val_macro_f1.pt`（epoch 14，val macro-F1 0.7516）
> 封存：`test_frozen` / `val_agent` / `agent_train` **全程零访问**（切分脚本只对 test_frozen 计数、不建 Dataset；`JianduDataset` 对 `val_agent` 直接抛 `SealedSplitError`）
> 未执行任何 shutdown / reboot；峰值显存 < 6 GB（红线 22 GB）
> 时钟：已按 01:00 补丁解除 07:00 / 08:00 / 08:30 截断，本轮实际 00:20→01:48 完成全部计算

## 0. 结论先说（这是一份**负结果**回执）

| 门 | 判定 | 说明 |
|---|---|---|
| **GATE 3A（Cue 语义）** | ⚠️ **名义通过、语义失败** | 有效 JSON 100%、T1/T2 一致率 0.93、T2/T3 反转率 0.91 均达标；但 **93/100 组的 cue_type 全是 `stroke_count_diff`**，模型只会输出同一个标签 → 一致性是"常量输出"换来的，无判别力 |
| **GATE 3B（空间定位）** | ❌ **不通过** | 同图换序 Top-3 Grid Jaccard = **0.50 < 0.70**（独立实例 0.50 ≥ 0.35 达标） |
| **GATE 4（核心 CV 创新）** | ❌ **不通过** | 在唯一合法评估集 `val_rank_eval` 上，全部变体均**不如冻结基线**：B0 0.8083/0.7245 → B1 0.8020/0.7206（净修正 **−10**）、B2 0.7995/0.7134（−14）、B3 0.7995/0.7090（−14）、listwise B1L 0.8083/0.7216（净 0） |

**根因（有直接证据）**：比较器在"决定性比较"上接近随机 ——
`acc_wrong = P(δ(真类, 模型当前 top-1) > 0) = **0.4125**（pairwise）/ ≈0.50（listwise）`。
也就是说它**无法判断"这张图更像真类还是更像模型误判的类"**，融合残差只能是噪声。
按 SPEC 的触发规则：**3B 未过 → 跳过 B4**；3A 名义通过 → 跑了 B3（但 cue 标签退化为常量，结果与 B2 相同）。

---

## 1. 封板与零泄漏

| 项 | 值 |
|---|---|
| `main` 合并 commit | **`f66bd9f`**（`merge: close GATE 1 and release Phase 1 9-backbone benchmark & A0_80_full 3-seed baseline`） |
| Annotated tag | **`phase1-baseline-v1.0`**（tag object 已推 gitee） |
| 分支 | `exp/002-comparator-and-gate3`，HEAD `11fb7fa` + 本次回执提交 |

### 1.1 六个工作分区（纯 `source_id`，seed=17）

| 分区 | 图像 | 简（source_id） | 类 | 用途 |
|---|---:|---:|---:|---|
| train_backbone | 37,182 | 4,585 | 254 | 仅用于**类别原型**与 `B2` 规则图 |
| **pair_fit** | **5,612** | 688 | 254 | Comparator 训练 + `E_pair_fit` 重算 |
| pair_dev | 1,063 | 114 | 218 | 早停（固定 320 张子集） |
| **agent_train** | 2,621 | 344 | 248 | **封存**（Phase 3 用，全程零访问） |
| val_rank_tune | 1,475 | 182 | 248 | 选 T*、α* |
| val_rank_eval | 1,581 | 181 | 246 | **唯一评估集** |

- **两两纯 `source_id` 交叠 = 0**（脚本内 `raise SystemExit` 硬断言，含与 `test_frozen`/`val_agent` 的交叠检查）
- `E_pair_fit`（**仅用 pair_fit** 的 3 种子折外预测重算）：**465 条边 / ≥2 种子一致 141 条 / 3/3 一致 57 条**（旧全量 660/137 已作废）
- GATE 3 字对：**100 组**（Hea-Tai / Med-Med / Med-Tai 三类，`gate3_pairs_100.json`）

### 1.2 DINOv2-Reg4 五项只读核查

| 检查 | 结果 |
|---|---|
| 模型配置 | `vit_base_patch14_reg4_dinov2.lvd142m`，patch=14，`num_prefix_tokens=5`（1 CLS + **4 registers**），`global_pool=token`，embed=768 |
| 权重确实加载 | pretrained 首层范数 9.77 vs 随机 16.00，相对差 1.17 → **loaded=True** |
| register 是否排除在池化外 | `forward_features` 输出 `[1, 261, 768]` = 256 patches + 5 prefix → **excluded=True** |
| CLS vs mean-pool（1-NN 原型，5,076 训练图 / 800 val） | **CLS 0.1138 vs mean-patch 0.1238** → mean-pool 略优（差 +1.0 pp） |
| state_dict missing / unexpected | **0 / 0** |

> 说明：Reg4 在 exp_001c 训练时走的是 timm `num_classes=0` 的 pooled 输出（`global_pool='token'` = CLS），与本次核查一致；若后续改用 mean-pool 可再涨约 1 pp 的 1-NN 表征力，但需重训头部。

---

## 2. GATE 4 重排序全景表（严格 `val_rank_eval`，1,581 张 / 181 简）

α 只在 `val_rank_tune` 上选；T\* = 1.85（tune NLL 1.0206）。所有变体桶 F1 恒等式误差 ≤ 1.11e-16。

| 变体 | 损失/监督 | α\*（tune 选出） | Top-1 | Macro-F1 | Head | Medium | Tail | Top-5 Cov. | W→C | C→W | 净修正 | 比较器参数 | 显存 | 耗时 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **B0**（冻结基线） | — | 0 | **0.8083** | **0.7245** | **0.8491** | 0.7641 | **0.6692** | 0.914 | — | — | — | — | 2.3 GB | — |
| B1 | L_pair（margin 0.5） | 2.0 | 0.8020 | 0.7206 | 0.8331 | 0.7651 | 0.6627 | 0.914 | 20 | 30 | **−10** | 0.92 M | 2.3 GB | 1.9 min |
| B2 | +规则边缘差 KL（λ=0.2） | 16.0 | 0.7995 | 0.7134 | 0.8312 | 0.7533 | 0.6589 | 0.914 | 14 | 28 | **−14** | 0.92 M | 2.3 GB | 1.6 min |
| B3 | +MLLM Cue CE（λ=0.1） | 16.0 | 0.7995 | 0.7090 | 0.8344 | 0.7546 | 0.6482 | 0.914 | 14 | 28 | **−14** | 0.92 M | 2.3 GB | 1.6 min |
| **B1L**（本轮新增对照） | **listwise CE**（直接优化 rerank 目标） | 0.5 | 0.8083 | 0.7216 | 0.8481 | 0.7622 | 0.6652 | 0.914 | 11 | 11 | **0** | 0.92 M | 2.3 GB | ~4 min |

**B4 未跑**（GATE 3B 未过，按 SPEC 止损）——这是规则执行的结果，不是遗漏。

### 2.1 为什么失败：诊断证据（`diag_*.json`）

| 指标 | B1 | B2 | B3 | 说明 |
|---|---:|---:|---:|---|
| `acc_wrong = P(δ(真类, 当前 top1) > 0)` | **0.4125** | 0.4092 | 0.4092 | < 0.5 = **不如抛硬币**；比较器并不掌握"哪个才像" |
| `acc_all`（含 top1 正确样本，δ=0 记失败） | 0.079 | 0.078 | 0.078 | 与 0.192×acc_wrong 吻合，属口径产物 |

α 在 tune 上的曲线（B1）：`0.7060(α=0) → 0.7081(0.25) → 0.7122(0.5) → 0.7134(1.0) → 0.7138(2.0) → 0.6810(4.0) → 0.5636(8.0)`。
**tune 上 0.008 的差距在 303 个错误样本上只是 ±3 个样本的抖动**；按 argmax 选出的 α=2.0 迁移到 eval 就变成 −0.63 pp。B2/B3 更极端，argmax 落在网格边界 α=16。

**诊断性 α 扫描（仅在 eval 上跑、绝不用于选型）**：B1 在 α=0.5 时 eval 为 0.8128/0.7305（+0.45 pp / +0.61 pp），B2 在 α=4.0 时为 0.8134/0.7301。
→ 若存在收益，它只在**小 α（≤1.0）**区间；但这是"看了评估集再挑超参"，**不作为结论**，仅作为下一轮预注册超参的线索。

---

## 3. GATE 3 量化探针（Qwen2.5-VL-3B-Instruct，100 组 × 3 次）

| 指标 | 值 | 门槛 | 判定 |
|---|---:|---|---|
| 有效 JSON 率 | **1.000** | ≥0.95 | ✅ |
| Cue 一致率（T1/T2） | **0.930** | ≥0.70 | ✅（但见下方"常量输出"告警） |
| 左右反转正确率（T2/T3） | **0.910** | ≥0.80 | ✅ |
| 独立实例 Top-3 Grid Jaccard 中位 | **0.500** | ≥0.35 | ✅ |
| **同图换序 Top-3 Grid Jaccard 中位** | **0.500** | **≥0.70** | ❌ **GATE 3B 不通过** |
| `r_uv ≥ 0.5` 有效字对 | **100 / 100** | ≥50 | ✅ |
| 单次推理耗时 | 3.62 s | — | 100 组 ×3 = 18.2 min |
| 显存（3B bf16 推理） | ~8.6 GB | <22 GB | ✅ |
| 可视化拼图 | **30 组** → `results/gate3_viz/pair_XXX_uNNN_vNNN.png` | — | ✅ |

**⚠️ Cue 语义的真实情况（必须写进论文的告警）**：93 组一致标签**全部是 `stroke_count_diff`**，另有 6 组弃答、1 组 T1/T2 不一致。
即 3B 模型对"几何差异类型"的输出是一个**常量**，`cue_consistency=0.93` 因此毫无信息量；这也直接导致 **B3 的 Cue 监督退化为常量标签**（训练里 cue CE 的目标恒为同一类），B3 结果与 B2 完全一致即为证据。
→ **建议：GATE 3A 应增加"cue_type 熵 / 至少覆盖 ≥3 类"的判据**，否则"稳定"可以被常数输出刷满。

**7B 复核未执行**：3B 的失败项是"换序后空间一致性"（0.50 vs 0.70），属于模型能力问题而非 3B 容量不足的单点抖动；按 SPEC"仅 20 组"的规则本可做，但考虑到 7B 需额外 ~16 GB 权重 + 4-bit 量化依赖且窗口紧张，本轮**主动止损跳过**，并在建议中列为下一轮首选验证项。

---

## 4. 产物与可复现

- `experiments/exp_002_comparator_and_gate3/`：
  `SPEC.md`（含预约延期补丁）、`RECEIPT.md`、
  `splits/{phase2_splits.json, rows_*.csv, e_pair_fit.json, gate3_pairs_100.json}`、
  `results/{B0,B1,B2,B3,B1L}.json`、`results/{diag_B1,diag_B2,diag_B3}.json`、
  `results/audit_reg4.json`、`results/gate3_summary.json`、`results/gate3_trials.jsonl`、
  `results/mllm_cue_labels.json`、`results/gate3_viz/`（30 张，仅服务器）
- 服务器保留（未入库）：`cache/*.pt`（patches/z/logits，约 4 GB）、`results/{best,ckpt}_*.pt`（3.7 MB/10.8 MB）
- 新增代码：`data/split_phase2_policy_and_val.py`、`scripts/extract_frozen_cache.py`、`models/pairwise_comparator.py`、
  `train_comparator.py`、`data/build_rule_diff_maps.py`、`scripts/audit_reg4_quick.py`、
  `scripts/run_gate3_mllm_probe.py`、`scripts/build_mllm_cue_labels.py`、`scripts/diag_comparator.py`、
  `scripts/train_comparator_listwise.py`、`scripts/run_exp002_lab3090.sh`

## 5. 途中修掉的 8 个 bug（全部已提交，供复盘）

1. `JianduDataset` 属性名 `samples` → 实为 `rows`（3 处脚本秒退）
2. 比较器吃 fp16 patches → `dtype` 不匹配
3. `deltas_for_candidates` 缺 `torch.no_grad()` → autograd 图累积，23.4 GB OOM
4. `evaluate_variant` 中 CPU/GPU 设备错配
5. 净修正循环同一处设备错配（第 4 条只补了一处）
6. **早停指标与模型无关**：`evaluate_split` 固定 α=0 → dev 恒为 0.6167，`best_*.pt` 永远停在 epoch 0（导致 B1/B2/B3 首轮结果完全相同）
7. α 网格连续三次撞边界（2.0 → 4.0 → 8.0），最终扩到 16 并改用 **α-free 的 dev 排序准确率**做早停
8. `--arch`/runner 的 epochs 覆盖与 tmux 重启时序问题（`--epochs 30` 覆盖了新默认值，导致一次无效重跑）

## 6. 建议（下一步）

1. **不要**把 pairwise comparator 直接接进 Phase 3。证据是 `acc_wrong≈0.41`：它连"真类 vs 模型误判类"都分不出。
2. 下一轮改**图像-图像**空间差异（`F_i` 与 `F_j` 的 patch 级对齐差），而不是"类别原型对条件的 query"——当前 `Q_loc(p_u,p_v)` 与图像无关，δ 只能靠 `z·(p_u−p_v)`，本质上复刻了余弦头，无法提供新信息。
3. 若坚持分类器侧融合：把 α 预注册为 **≤1.0** 的小网格，并在 **tune 上以 5 折 source 分组**估计 α 的稳定性，而不是单点 argmax（本轮 tune 的最优与次优差 0.0004，纯噪声）。
4. GATE 3A 判据加"cue 类型多样性 ≥3 类且每类 ≥5 组"；否则常数输出即可通关。
5. 3B 的失败点（换序空间一致性 0.50）值得用 **7B + 4-bit** 在 20 组上复核一次，确认是容量问题还是协议问题（网格编号位置、prompt 顺序敏感性）。
6. 本轮已证明**评测与切分管线是干净的**（零 source_id 泄漏、封存区零访问、桶 F1 恒等式 1e-16），这条管线可直接复用到下一轮方案。
