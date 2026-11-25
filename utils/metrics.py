#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_001b：评测指标（numpy 实现，无 sklearn 依赖）——桶内 Macro-F1 口径已修正。

## 为什么重写（P0 Bug）

exp_001 的 v2 实现是「先按桶切子集，再在子集上算 macro-F1」，这会**丢掉跨桶 False Positive**：
某 Head 类被误判成 Tail 类时，那个 Tail 类在子集里只吃到 FP、拿不到 TP，其 F1 记为 0 或被排除，
于是桶内 F1 系统性偏高（实测 Head 0.88，加权后 75.01% > 全局 69.78%，差 5.23 pp）。

正确做法（本文件）：**先在完整测试集上建 254×254 混淆矩阵**，算每个类的 TP/FP/FN/P/R/F1
（zero_division=0），再按类所属桶取平均。恒等式
    (19*Head + 112*Medium + 123*Tail) / 254 == Overall Macro-F1
必须成立（误差 < 1e-10），否则直接抛 AssertionError —— 这条断言把"某一层偷偷丢样本/丢 FP"彻底堵死。

## 口径约定

- Balanced 预测：ŷ = argmax z
- Natural 预测：ŷ = argmax(z + γ·log π)（CE γ=0 时等于 Balanced）
- 全部 F1 用 zero_division=0
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

NUM_CLASSES = 254
BUCKET_NAMES = ("Head", "Medium", "Tail")
RESOLUTION_BUCKETS = ("lt64", "64_96", "96_160", "160_256", "gt256")
FREQ_BUCKETS = BUCKET_NAMES
HEAD_MIN, MEDIUM_MIN = 500, 100
IDENTITY_TOL = 1e-10


# --------------------------------------------------------------------------- #
# 基础
# --------------------------------------------------------------------------- #
def softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def balanced_predictions(logits: np.ndarray) -> np.ndarray:
    return np.asarray(logits).argmax(axis=1)


def natural_predictions(logits: np.ndarray, log_prior: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    if gamma == 0.0:
        return balanced_predictions(logits)
    return np.asarray(logits + gamma * log_prior[None, :]).argmax(axis=1)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64)), 1)
    return cm


def per_class_f1_from_cm(cm: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (f1, precision, recall)，均按 zero_division=0。"""
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(2.0 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return f1, prec, rec


def per_class_f1(y_pred: np.ndarray, y_true: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """兼容旧接口（参数顺序沿用 metrics 早期版本：pred, true）。"""
    f1, _p, _r = per_class_f1_from_cm(confusion_matrix(y_true, y_pred, num_classes))
    return f1


def accuracy(pred: np.ndarray, true: np.ndarray) -> float:
    return float((pred == true).mean()) if true.size else float("nan")


def macro_f1_from_cm(cm: np.ndarray) -> float:
    f1, _p, _r = per_class_f1_from_cm(cm)
    return float(f1.mean())


# --------------------------------------------------------------------------- #
# 桶内指标（修正口径 + 恒等式断言）
# --------------------------------------------------------------------------- #
def compute_strict_bucket_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                                  class_buckets: np.ndarray,
                                  num_classes: int = NUM_CLASSES) -> Dict[str, object]:
    """class_buckets: [num_classes] 取值 {0:Head, 1:Medium, 2:Tail}。"""
    class_buckets = np.asarray(class_buckets, dtype=np.int64)
    if class_buckets.shape[0] != num_classes:
        raise ValueError(f"class_buckets 长度 {class_buckets.shape[0]} != {num_classes}")

    cm = confusion_matrix(y_true, y_pred, num_classes)
    f1, prec, rec = per_class_f1_from_cm(cm)
    overall = float(f1.mean())

    bucket_f1: Dict[str, float] = {}
    bucket_cnt: Dict[str, int] = {}
    for b_id, name in enumerate(BUCKET_NAMES):
        mask = class_buckets == b_id
        bucket_f1[name] = float(f1[mask].mean()) if mask.any() else float("nan")
        bucket_cnt[name] = int(mask.sum())

    weighted = sum(bucket_cnt[n] * bucket_f1[n] for n in BUCKET_NAMES) / float(num_classes)
    err = abs(weighted - overall)
    if err >= IDENTITY_TOL:
        raise AssertionError(
            f"Bucket-F1 identity broken: weighted={weighted:.12f} vs overall={overall:.12f} (err={err:.3e})")

    b_true = class_buckets[np.asarray(y_true, dtype=np.int64)]
    b_pred = class_buckets[np.asarray(y_pred, dtype=np.int64)]
    cross = np.zeros((3, 3), dtype=np.int64)
    np.add.at(cross, (b_true, b_pred), 1)

    return {
        "overall_macro_f1": overall,
        "bucket_f1": bucket_f1,
        "bucket_class_counts": bucket_cnt,
        "bucket_identity_error": float(err),
        "cross_bucket_cm": cross.tolist(),
        "per_class_f1": f1,
        "per_class_precision": prec,
        "per_class_recall": rec,
        "pred_counts": cm.sum(axis=0).astype(int),
        "true_counts": cm.sum(axis=1).astype(int),
    }


def class_buckets_from_train_counts(train_counts: Sequence[int], num_classes: int = NUM_CLASSES) -> np.ndarray:
    c = np.asarray(list(train_counts), dtype=np.int64)
    if c.shape[0] != num_classes:
        raise ValueError(f"train_counts 长度 {c.shape[0]} != {num_classes}")
    buckets = np.full(num_classes, 2, dtype=np.int64)     # Tail
    buckets[c >= MEDIUM_MIN] = 1                          # Medium
    buckets[c >= HEAD_MIN] = 0                            # Head
    return buckets


def class_buckets_from_freq(freq_per_sample: Sequence[str], targets: np.ndarray,
                            num_classes: int = NUM_CLASSES) -> np.ndarray:
    """从样本级 freq_bucket（与 class_id 对应）反推"每个类"的桶。"""
    name_to_id = {n: i for i, n in enumerate(BUCKET_NAMES)}
    out = np.full(num_classes, -1, dtype=np.int64)
    for f, t in zip(freq_per_sample, targets):
        b = name_to_id[str(f)]
        if out[int(t)] == -1:
            out[int(t)] = b
        elif out[int(t)] != b:
            raise AssertionError(f"class {t} 的 freq_bucket 不一致：{out[int(t)]} vs {b}")
    missing = np.flatnonzero(out < 0)
    if missing.size:
        raise AssertionError(f"以下类没有样本覆盖，无法推断桶：{missing[:10].tolist()}")
    return out


def tail_sub_bucket_metrics(class_train_counts: Sequence[int], f1_by_class: np.ndarray,
                            tail_a=(20, 49), tail_b=(50, 99)) -> Dict[str, object]:
    c = np.asarray(list(class_train_counts), dtype=np.int64)
    out: Dict[str, object] = {}
    for name, (lo, hi) in (("Tail_A_20_49", tail_a), ("Tail_B_50_99", tail_b),
                           ("NonTail_ge100", (100, 10 ** 9))):
        mask = (c >= lo) & (c <= hi)
        out[name] = {
            "classes": int(mask.sum()),
            "macro_f1": float(f1_by_class[mask].mean()) if mask.any() else float("nan"),
        }
    return out


def resolution_freq_table(y_true: np.ndarray, y_pred: np.ndarray,
                          resolution_buckets: Sequence[str], freq_per_sample: Sequence[str],
                          num_classes: int = NUM_CLASSES) -> Dict[str, object]:
    """5(分辨率) × 3(频率桶) 的 Top-1 与样本数矩阵。"""
    res = np.asarray([str(x) for x in resolution_buckets])
    fr = np.asarray([str(x) for x in freq_per_sample])
    top1 = np.full((len(RESOLUTION_BUCKETS), len(FREQ_BUCKETS)), np.nan)
    cnt = np.zeros((len(RESOLUTION_BUCKETS), len(FREQ_BUCKETS)), dtype=np.int64)
    correct = (np.asarray(y_pred) == np.asarray(y_true))
    for i, r in enumerate(RESOLUTION_BUCKETS):
        for j, f in enumerate(FREQ_BUCKETS):
            m = (res == r) & (fr == f)
            cnt[i, j] = int(m.sum())
            if m.any():
                top1[i, j] = float(correct[m].mean())
    return {"top1": top1.tolist(), "counts": cnt.tolist(),
            "rows": list(RESOLUTION_BUCKETS), "cols": list(FREQ_BUCKETS)}


# --------------------------------------------------------------------------- #
# 校准
# --------------------------------------------------------------------------- #
def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    correct = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.any():
            ece += (m.sum() / n) * abs(conf[m].mean() - correct[m].mean())
    return float(ece)


def adaptive_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """按置信度分位切箱（每箱样本数尽量相等），对长尾置信度分布更稳。"""
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    correct = (pred == y_true).astype(np.float64)
    order = np.argsort(conf)
    ece = 0.0
    n = len(conf)
    for chunk in np.array_split(order, n_bins):
        if chunk.size == 0:
            continue
        ece += (chunk.size / n) * abs(conf[chunk].mean() - correct[chunk].mean())
    return float(ece)


def bucket_ece(probs: np.ndarray, y_true: np.ndarray, class_buckets: np.ndarray,
               n_bins: int = 15) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for b_id, name in enumerate(BUCKET_NAMES):
        mask = class_buckets[np.asarray(y_true, dtype=np.int64)] == b_id
        out[name] = expected_calibration_error(probs[mask], y_true[mask], n_bins) if mask.any() else float("nan")
    return out


def negative_log_likelihood(probs: np.ndarray, y_true: np.ndarray) -> float:
    if y_true.size == 0:
        return float("nan")
    p = probs[np.arange(len(y_true)), y_true]
    return float(-np.log(np.clip(p, 1e-12, 1.0)).mean())


def brier_score(probs: np.ndarray, y_true: np.ndarray, num_classes: int = NUM_CLASSES) -> float:
    if y_true.size == 0:
        return float("nan")
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y_true)), y_true] = 1.0
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def recall_at_k(logits: np.ndarray, y_true: np.ndarray, k: int) -> float:
    if y_true.size == 0:
        return float("nan")
    k = min(k, logits.shape[1])
    topk = np.argpartition(-np.asarray(logits), kth=k - 1, axis=1)[:, :k]
    return float((topk == y_true[:, None]).any(axis=1).mean())


# --------------------------------------------------------------------------- #
# Source-level Paired Cluster Bootstrap
# --------------------------------------------------------------------------- #
def _macro_f1_fixed(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    cm = confusion_matrix(y_true, y_pred, num_classes)
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    f1 = np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(f1.mean())


def paired_source_cluster_bootstrap(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
                                    source_ids: Sequence[str], num_classes: int = NUM_CLASSES,
                                    n_boot: int = 2000, seed: int = 42) -> Dict[str, object]:
    """以 source_id 为整簇重采样（同简所有切片同进同出），给 ΔTop-1 / ΔMacro-F1 的 95% CI。"""
    y_true = np.asarray(y_true, dtype=np.int64)
    pred_a = np.asarray(pred_a, dtype=np.int64)
    pred_b = np.asarray(pred_b, dtype=np.int64)
    sids = np.asarray([str(x) for x in source_ids])
    uniq = np.unique(sids)
    idx_of = {s: np.flatnonzero(sids == s) for s in uniq}
    rng = np.random.default_rng(seed)

    base_a_top1 = accuracy(pred_a, y_true)
    base_b_top1 = accuracy(pred_b, y_true)
    base_a_f1 = _macro_f1_fixed(y_true, pred_a, num_classes)
    base_b_f1 = _macro_f1_fixed(y_true, pred_b, num_classes)

    d_top1 = np.empty(n_boot)
    d_f1 = np.empty(n_boot)
    for i in range(n_boot):
        sample = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_of[s] for s in sample])
        yt = y_true[idx]
        pa, pb = pred_a[idx], pred_b[idx]
        # 统一为 b - a，保证 CI / p 与 delta_b_minus_a 同向
        d_top1[i] = (pb == yt).mean() - (pa == yt).mean()
        d_f1[i] = _macro_f1_fixed(yt, pb, num_classes) - _macro_f1_fixed(yt, pa, num_classes)

    def pack(base_a, base_b, d):
        lo, hi = np.quantile(d, [0.025, 0.975])
        p = 2.0 * min((d <= 0).mean(), (d >= 0).mean())
        return {"a": round(base_a, 4), "b": round(base_b, 4),
                "delta_b_minus_a": round(base_b - base_a, 4),
                "ci95": [round(float(lo), 4), round(float(hi), 4)],
                "p_two_sided": round(float(min(1.0, p)), 4)}

    return {"n_clusters": int(len(uniq)), "n_boot": n_boot, "seed": seed,
            "top1": pack(base_a_top1, base_b_top1, d_top1),
            "macro_f1": pack(base_a_f1, base_b_f1, d_f1)}


# --------------------------------------------------------------------------- #
# 汇总入口（保持向后兼容）
# --------------------------------------------------------------------------- #
def compute_all_metrics(logits: np.ndarray, targets: np.ndarray, class_names: Sequence[str],
                        freq_buckets: Sequence[str], resolution_buckets: Sequence[str],
                        log_prior: Optional[np.ndarray] = None, gamma: float = 1.0,
                        num_classes: Optional[int] = None,
                        class_buckets: Optional[np.ndarray] = None,
                        class_train_counts: Optional[Sequence[int]] = None) -> Dict[str, object]:
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    n_cls = num_classes or logits.shape[1]
    probs = softmax(logits)

    if class_buckets is None:
        class_buckets = (class_buckets_from_train_counts(class_train_counts, n_cls)
                         if class_train_counts is not None
                         else class_buckets_from_freq(freq_buckets, targets, n_cls))

    pred_bal = balanced_predictions(logits)
    pred_nat = natural_predictions(logits, log_prior, gamma) if log_prior is not None else pred_bal

    strict_bal = compute_strict_bucket_metrics(targets, pred_bal, class_buckets, n_cls)
    strict_nat = compute_strict_bucket_metrics(targets, pred_nat, class_buckets, n_cls)

    eces = bucket_ece(probs, targets, class_buckets)
    out: Dict[str, object] = {
        "n": float(targets.size),
        "balanced_top1": accuracy(pred_bal, targets),
        "balanced_macro_f1": strict_bal["overall_macro_f1"],
        "natural_top1": accuracy(pred_nat, targets),
        "natural_macro_f1": strict_nat["overall_macro_f1"],
        "f1_head": strict_bal["bucket_f1"]["Head"],
        "f1_medium": strict_bal["bucket_f1"]["Medium"],
        "f1_tail": strict_bal["bucket_f1"]["Tail"],
        "f1_head_natural": strict_nat["bucket_f1"]["Head"],
        "f1_medium_natural": strict_nat["bucket_f1"]["Medium"],
        "f1_tail_natural": strict_nat["bucket_f1"]["Tail"],
        "bucket_class_counts": strict_bal["bucket_class_counts"],
        "bucket_identity_error": strict_bal["bucket_identity_error"],
        "cross_bucket_cm": strict_bal["cross_bucket_cm"],
        "ece": expected_calibration_error(probs, targets),
        "ece_adaptive": adaptive_ece(probs, targets),
        "ece_head": eces["Head"],
        "ece_medium": eces["Medium"],
        "ece_tail": eces["Tail"],
        "nll": negative_log_likelihood(probs, targets),
        "brier": brier_score(probs, targets, n_cls),
        "recall_at_5": recall_at_k(logits, targets, 5),
        "recall_at_10": recall_at_k(logits, targets, 10),
    }

    fr = np.asarray([str(x) for x in freq_buckets])
    correct = pred_bal == targets
    for name in BUCKET_NAMES:
        m = fr == name
        out[f"top1_{name.lower()}"] = float(correct[m].mean()) if m.any() else float("nan")
        out[f"n_{name.lower()}"] = float(m.sum())

    rs = np.asarray([str(x) for x in resolution_buckets])
    for name in RESOLUTION_BUCKETS:
        m = rs == name
        out[f"top1_res_{name}"] = float(correct[m].mean()) if m.any() else float("nan")
        out[f"n_res_{name}"] = float(m.sum())

    out["resolution_freq"] = resolution_freq_table(targets, pred_bal, resolution_buckets,
                                                   freq_buckets, n_cls)

    if class_train_counts is not None:
        out["tail_sub_buckets"] = tail_sub_bucket_metrics(class_train_counts,
                                                          strict_bal["per_class_f1"])

    out["_pred_balanced"] = pred_bal
    out["_pred_natural"] = pred_nat
    out["_per_class_f1"] = strict_bal["per_class_f1"]
    return out


def format_metrics(metrics: Dict[str, object], prefix: str = "") -> str:
    keys = ["balanced_top1", "balanced_macro_f1", "natural_top1", "natural_macro_f1",
            "f1_head", "f1_medium", "f1_tail", "ece", "nll", "brier", "recall_at_5", "recall_at_10"]
    parts = []
    for k in keys:
        v = metrics.get(k)
        if isinstance(v, float) and not np.isnan(v):
            parts.append(f"{k}={v:.4f}")
    return f"{prefix}" + " ".join(parts)
