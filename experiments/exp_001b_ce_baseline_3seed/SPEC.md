# SPEC: exp_001b_ce_baseline_3seed (GATE 1 Closure: Metric Fix, Offline Audit, 3-Seed CE & OOF Confusion Graph)

## 1. 算力路由与运行控制
- **运行模式**：先离线复评 + `SMOKE`（20 steps + 断点恢复校验），通过后 `FULL`（5 组训练 + 混淆图 + Level 3 近重复审计）；独立纯 CPU 后台拉取 `preset p0`（`HUST-OBC`, `CHUBS`）
- **目标机器**：`ssh lab-3090`（conda 环境 `lz_env`）
- **显卡配置**：`CUDA_VISIBLE_DEVICES=1`（单卡 RTX 3090 24 GB，严禁触碰 GPU0；CPU 拉库任务强制 `CUDA_VISIBLE_DEVICES=""`）
- **数据路径**：读取 `$DATA_ROOT`（当前 `$DATA_ROOT/Jiandu_Core_254`），强制校验 `Jiandu-254 v1.0` 清单解压态 SHA256 `0a03b4828f6201bbe2e6fed84c37e16233fa53478acceab4fd58370cf7348178` 与 254 类 / 58,509 张一致；**`val_agent` 继续物理封存严禁访问**
- **断点续训**：`--resume auto`（强制开启，每 Epoch 保存 `last.pt` 与 `best_val_macro_f1.pt`）
- **自动关机**：`OFF`（`lab-3090` 严禁执行任何 `shutdown` / `reboot` 命令）
- **最长耗时与早停止损红线**：
  - 5 组训练预计总计 ~3.0 小时，硬上限 6.0 小时；
  - 固定 `epochs = 15`、取消早停（`patience = 15`），**按 `val_model` Balanced Macro-F1 选择 `best_val_macro_f1.pt` 评估 `test_frozen`**（同时记录 epoch 12–15 的 `val_model` 走势，判断后续是否有必要试探 20 epoch）；
  - 异常立即中止：Loss NaN/Inf、峰值显存 >= 22 GB、恒等式断言失败、或 Epoch 2 `val_model` Top-1 < 5%。

## 2. 科学假设与改动目标
- **对应基线分支**：`exp/001-jiandu-baseline`（commit `466c28c`）
- **核心目标（彻底闭环 GATE 1，满足主控与 GPT 全部硬性验收项）**：
  1. **根治桶内 Macro-F1 虚高 Bug**：修正为全局 254×254 混淆矩阵切分，并以 `abs((19*Head + 112*Med + 123*Tail)/254 - Overall) < 1e-10` 恒等式断言锁死，重算已有 4 组实验真实指标并揭示 `LA γ=1` 跨桶 FP 行为；
  2. **统一先验决策双口径 + 零成本 Post-hoc LA 探索**：区分训练损失偏置与测试先验偏置，在不重训前提下于 `A0_100_nostop` 扫描 Post-hoc $\tau \in [0, 1.0]$（严格在 `val_model` 选 $\tau^*$ 与 $T_\tau$）；
  3. **夯实 3 种子 Standard CE 底座（`A0_80` × 3 & `A0_100` × 3）**：消除单种子 ~1 pp 方差隐患，用 3 种子 `A0_80` 在 `train_policy`（9,296 张）上的集成折外预测生成高置信度混淆图（要求 $\ge 2$ 种子一致），作为 Phase 2 MLLM 100 组可靠性探针的纯净入口；
  4. **零 GPU 竞争推进前置基础设施**：纯 CPU 后台拉取 `HUST-OBC` + `CHUBS`，并在 5 组训练结束后利用 GPU1 补完 `Jiandu-254` Level 3 DINOv2 近重复审计。

## 3. 核心架构、统一数学口径与代码接口

### 3.1 涉及新增/修改的文件路径
- `utils/metrics.py`（修复与增强）：
  - **全局桶内 F1（硬断言）**：全量 5,919 样本算 254 类 `TP/FP/FN/P/R/F1`（`zero_division=0`），按类 ID 切片求 Head(19)/Medium(112)/Tail(123) 均值，断言加权平均与全局 `Overall Macro-F1` 差 `< 1e-10`。
  - **深度诊断包**：3×3 跨桶混淆矩阵（True Bucket × Pred Bucket）、预测类别频率统计、Tail 细分子桶（`Tail-A: 20–49`, `Tail-B: 50–99`, `Non-Tail: >=100`）、`原始分辨率(5档) × 频率桶(3档)` 二维分层 Top-1 与样本数矩阵、以及 **Source-level Paired Cluster Bootstrap**（以 `test_frozen` 720 条独立 `source_id` 为整簇重采样 2,000 次，与图像级分层 Bootstrap 并列报告）。
- `train_baseline.py`（审计与锁定）：
  - 确认早停/最佳权重逻辑无 `last.pt` 误覆盖；默认 `--epochs 15 --patience 15`；确保 3 种子共享**完全相同的冻结五分区清单**，种子仅控制权重初始化、DataLoader shuffle 与轻度随机旋转。
  - 评估结束时在 `val_model` 上拟合标定温度 $T^*$，并记录 `epoch 1..15` 每轮 `val_model` Top-1 / Macro-F1 曲线。
- `scripts/reeval_exp001b_offline.py`（新增）：读取既有 4 组 `.npz`，按统一双口径重算全量修正指标 + Post-hoc LA 扫描。
- `scripts/build_oof_confusion_graph.py`（新增）：汇总 `A0_80` 三个种子（42, 3407, 2026）在 `train_policy` 上的温度标定后平均概率，构建 Group-held-out 混淆矩阵，为每类提取 Top-3 易混负类，并标记**跨种子一致性**（至少 2/3 种子均命中该类 Top-3 混淆负类），导出 `oof_confusion_graph_A0_80.json` 及拟供 GATE 3 抽检的 **100 组平衡代表性易混字对清单**（覆盖 Head-Med / Head-Tail / Med-Tail / 简单与复杂形近字）。
- `scripts/run_exp001b_lab3090.sh`（新增）：一键串行调度（离线复评 → SMOKE → 5 组 FULL → 3 种子汇总与 Bootstrap → 混淆图 → Level 3 DINOv2 近重复审计，**严禁含关机指令**）。

### 3.2 统一双口径与 Post-hoc LA 数学公式
设 $\pi_c = N_c^{\text{active\_train}} / N_{\text{active\_train}}$ 为当前模型实际训练子集的真实类别频率。对于以 $L = \text{CE}(z + \gamma \log \pi, y)$ 训练出的模型原始输出 logits $z$：
- **Natural Prior Score**：$z_{\text{nat}} = z + \gamma \log \pi$（CE $\gamma=0$ 时为 $z$；LA $\gamma=1$ 时为 $z + \log \pi$）
- **Balanced Prior Score**：$z_{\text{bal}} = z - (1 - \gamma)\log \pi$（CE $\gamma=0$ 时为 $z - \log \pi$；LA $\gamma=1$ 时为 $z$）
- **Post-hoc Logit Adjustment（仅在 `A0_100_nostop` 与 3 种子 `A0_100` / `A0_80` 上零成本离线验证）**：
  $$z_{\text{adj}}(c; \tau) = z(c) - \tau \log \pi_c, \quad P(c \mid x) = \operatorname{softmax}\!\left(\frac{z_{\text{adj}}(\cdot; \tau)}{T_\tau}\right), \quad \tau \in \{0.0, 0.1, \dots, 1.0\}$$
  规则：$T_\tau$ 与最优 $\tau^*$ **仅在 `val_model` 上拟合与选择**（要求提升 Overall Macro-F1 且 Head/Medium 无明显回撤、ECE 无恶化），最后在 `test_frozen` 一次性报告。

### 3.3 核心修复参考原型代码（全局桶 F1 恒等式 + Cluster Bootstrap）
```python
import numpy as np

def compute_strict_bucket_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_buckets: np.ndarray, num_classes: int = 254):
    """class_buckets: shape [254], values in {0: Head, 1: Medium, 2: Tail}."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(2.0 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)

    overall_macro_f1 = float(f1.mean())
    names = ["Head", "Medium", "Tail"]
    bucket_f1, bucket_cnt = {}, {}
    for b_id, name in enumerate(names):
        mask = (class_buckets == b_id)
        bucket_f1[name] = float(f1[mask].mean())
        bucket_cnt[name] = int(mask.sum())

    # 强制恒等式断言：杜绝丢弃跨桶 FP
    weighted = sum(bucket_cnt[n] * bucket_f1[n] for n in names) / float(num_classes)
    assert abs(weighted - overall_macro_f1) < 1e-10, f"Bucket F1 identity broken: {weighted} vs {overall_macro_f1}"

    # 3x3 跨桶混淆矩阵 (row=true_bucket, col=pred_bucket)
    b_true, b_pred = class_buckets[y_true], class_buckets[y_pred]
    cross_bucket_cm = np.zeros((3, 3), dtype=np.int64)
    np.add.at(cross_bucket_cm, (b_true, b_pred), 1)
    return {
        "overall_macro_f1": overall_macro_f1,
        "bucket_f1": bucket_f1,
        "cross_bucket_cm": cross_bucket_cm.tolist(),
        "per_class_f1": f1,
        "pred_counts": cm.sum(axis=0).astype(int),
        "true_counts": cm.sum(axis=1).astype(int),
    }

def paired_source_cluster_bootstrap(y_true, pred_a, pred_b, source_ids, num_classes=254, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    uniq_sids = np.unique(source_ids)
    sid_to_idx = {s: np.where(source_ids == s)[0] for s in uniq_sids}
    n_sids = len(uniq_sids)
    d_top1, d_mf1 = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        sampled = rng.choice(uniq_sids, size=n_sids, replace=True)
        idx = np.concatenate([sid_to_idx[s] for s in sampled])
        yt, pa, pb = y_true[idx], pred_a[idx], pred_b[idx]
        d_top1[i] = (pa == yt).mean() - (pb == yt).mean()
        # 固定 254 类口径计算 Macro-F1 (zero_division=0)
        f1s = []
        for pred in (pa, pb):
            cm = np.zeros((num_classes, num_classes), dtype=np.int64)
            np.add.at(cm, (yt, pred), 1)
            tp = np.diag(cm).astype(np.float64)
            denom = cm.sum(axis=0) + cm.sum(axis=1)
            f1 = np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
            f1s.append(f1.mean())
        d_mf1[i] = f1s[0] - f1s[1]
    return {
        "delta_top1_ci95": [float(np.quantile(d_top1, 0.025)), float(np.quantile(d_top1, 0.975))],
        "delta_mf1_ci95": [float(np.quantile(d_mf1, 0.025)), float(np.quantile(d_mf1, 0.975))],
        "p_mf1_two_sided": float(2.0 * min((d_mf1 <= 0).mean(), (d_mf1 >= 0).mean())),
    }
```

## 4. 实验矩阵与验收标准

### 4.1 `exp_001b` 执行矩阵
| 编号 | 任务内容 | GPU/CPU | 种子 | 预计耗时 | 核心产出 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **R0** | 离线复评既有 4 组 `.npz`（修正桶 F1 + 双口径 + 3×3 跨桶矩阵 + Post-hoc LA 扫描 + 分辨率×频率表 + Cluster Bootstrap） | CPU | — | ~2 min | 彻底修正历史数字，验证 Post-hoc LA 是否有白嫖收益 |
| **R1** | `SMOKE` 自检（20 steps + `best.pt` 核查 + `--resume auto`） | GPU1 | 42 | ~3 min | 确认 15-epoch 无早停代码零 Bug |
| **R2** | `A0_80`（Standard CE, `train_backbone` 37,182） | GPU1 | `42, 3407, 2026` | ~95 min | 3 种子 Phase 1 同口径底座 + `train_policy` 折外 logits |
| **R3** | `A0_100` 补跑（Standard CE, `train_full` 46,478，配既有 `seed=42`） | GPU1 | `3407, 2026` | ~80 min | 3 种子 100% 全数据强视觉基线（Mean ± Std） |
| **R4** | 3 种子 `A0_80` 集成 `train_policy` 混淆图 + 100 组 GATE 3 抽检字对表 | CPU | — | ~1 min | 跨种子一致混淆边（$\ge 2/3$ 种子），严禁碰 `test` |
| **R5** | Level 3 DINOv2 近重复审计（`audit_dinov2_neardup.py`） | GPU1（R2/R3 完后） | — | ~5–10 min | 跨 split Top-1000 近邻 + SSIM 候选表（不删图） |
| **R6** | 后台拉取免审批主战库 `HUST-OBC` + `CHUBS`（`--preset p0`） | 纯 CPU 独立 tmux | — | 后台并行 | 报告网络连通性、落盘文件数、映射表完整性 |

### 4.2 GATE 1 终审验收标准（全部写入 `RECEIPT.md`）
1. **恒等式断言 100% 通过**：所有新旧实验的 `(19*Head + 112*Med + 123*Tail)/254 == Overall Macro-F1` 误差 `< 1e-10`；
2. **修正对比表齐全**：报告 `A0_100` (3 种子 Mean±Std)、`A0_80` (3 种子 Mean±Std)、`A1_100/A1_80` 修正后真实桶 F1、3×3 跨桶混淆矩阵、Natural vs Balanced 双口径、Post-hoc LA（`val_model` 选出最优 $\tau^*$ 及 `test_frozen` 表现）、`分辨率×频率` 5×3 二维表、以及 Source-level Cluster Bootstrap 95% CI；
3. **Checkpoint 与收敛审计**：汇报 `train_baseline.py` 原始早停 `best.pt` 核查结果，并报告 3 种子 `A0_80` / `A0_100` 在 Epoch 12–15 的 `val_model` Macro-F1 走势（判定是否需增试 20 Epoch）；
4. **混淆图与辅助产物就绪**：汇报 `A0_80` 3 种子集成 `train_policy` 混淆图的有效高置信边数量、Top-15 折外易混字对、Level 3 近重复高危候选数、以及 `HUST-OBC` / `CHUBS` 后台拉取状态。
5. **暂不合并 `main`**，待主控审核本回执通过 GATE 1 后统一下达合并与 `exp_002` 指令。

## 5. 回传格式要求（严禁省略校验表与断言结果，必须单代码块包裹）

完成上述任务并推送分支 `exp/001b-ce-baseline-3seed` 后，请将完整 `RECEIPT.md` 包裹在单个独立代码块中回传，第一行严格使用以下路由头：
[FROM: DSH -> TO: Gemini | 阶段: 阶段3-实验回执 | 实验: exp_001b]
