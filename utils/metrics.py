#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_001：评测指标（numpy 实现，无 sklearn 依赖）。

双口径（SPEC §3.1）：
    Balanced（主评价）：  ŷ = argmax_c l_c
    Natural-Prior：       ŷ = argmax_c (l_c + γ·log π_c)

指标：Top-1、Macro-F1、Head/Medium/Tail Macro-F1、5 档原始分辨率分桶准确率、
      ECE / NLL / Brier、Recall@k。

约定：所有输入都是 numpy.ndarray，targets 为 int64 的一维数组。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

RESOLUTION_BUCKETS = ("lt64", "64_96", "96_160", "160_256", "gt256")
FREQ_BUCKETS = ("Head", "Medium", "Tail")


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def balanced_predictions(logits: np.ndarray) -> np.ndarray:
    return np.asarray(logits).argmax(axis=1)


def natural_predictions(logits: np.ndarray, log_prior: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    if gamma == 0.0:
        return balanced_predictions(logits)
    return np.asarray(logits + gamma * log_prior[None, :]).argmax(axis=1)


def accuracy(preds: np.ndarray, targets: np.ndarray) -> float:
    if targets.size == 0:
        return float("nan")
    return float((preds == targets).mean())


def per_class_f1(preds: np.ndarray, targets: np.ndarray, num_classes: int) -> np.ndarray:
    tp = np.bincount(targets[preds == targets], minlength=num_classes).astype(np.float64)
    fp = np.bincount(preds[preds != targets], minlength=num_classes).astype(np.float64)
    fn = np.bincount(targets[preds != targets], minlength=num_classes).astype(np.float64)
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), np.nan)
    return f1


def macro_f1(preds: np.ndarray, targets: np.ndarray, num_classes: int, *,
             classes: Optional[Sequence[int]] = None) -> float:
    f1 = per_class_f1(preds, targets, num_classes)
    if classes is not None:
        idx = np.asarray(list(classes), dtype=int)
        if idx.size == 0:
            return float("nan")
        f1 = f1[idx]
    valid = ~np.isnan(f1)
    return float(f1[valid].mean()) if valid.any() else float("nan")


def recall_at_k(logits: np.ndarray, targets: np.ndarray, k: int) -> float:
    if targets.size == 0:
        return float("nan")
    k = min(k, logits.shape[1])
    topk = np.argpartition(-logits, kth=k - 1, axis=1)[:, :k]
    hit = (topk == targets[:, None]).any(axis=1)
    return float(hit.mean())


def expected_calibration_error(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == targets).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(targets)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi)
        if not mask.any():
            continue
        ece += (mask.sum() / n) * abs(conf[mask].mean() - correct[mask].mean())
    return float(ece)


def negative_log_likelihood(probs: np.ndarray, targets: np.ndarray) -> float:
    if targets.size == 0:
        return float("nan")
    p = probs[np.arange(len(targets)), targets]
    return float(-np.log(np.clip(p, 1e-12, 1.0)).mean())


def brier_score(probs: np.ndarray, targets: np.ndarray, num_classes: int) -> float:
    if targets.size == 0:
        return float("nan")
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(targets)), targets] = 1.0
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def _bucket_macro_f1(preds: np.ndarray, targets: np.ndarray, mask: np.ndarray,
                     num_classes: int) -> float:
    """桶内 Macro-F1。

    注意：必须只对「该桶真实出现过的类别」取平均。v1 直接对 254 类取平均时，
    模型误预测到桶外类会制造大量 tp=0/fp>0 的零 F1 类，把 Head 的 0.88 稀释成 0.11
    （服务器实测暴露的 bug）。
    """
    if not mask.any():
        return float("nan")
    present = np.unique(targets[mask])
    return macro_f1(preds[mask], targets[mask], num_classes, classes=present)


def compute_all_metrics(logits: np.ndarray, targets: np.ndarray, class_names: Sequence[str],
                        freq_buckets: Sequence[str], resolution_buckets: Sequence[str],
                        log_prior: Optional[np.ndarray] = None, gamma: float = 1.0,
                        num_classes: Optional[int] = None) -> Dict[str, float]:
    """一次性算出全部指标；返回扁平 dict，便于直接写 JSON。"""
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    num_classes = num_classes or logits.shape[1]
    probs = softmax(logits)

    pred_bal = balanced_predictions(logits)
    pred_nat = natural_predictions(logits, log_prior, gamma) if log_prior is not None else pred_bal

    out: Dict[str, float] = {
        "n": float(targets.size),
        "balanced_top1": accuracy(pred_bal, targets),
        "balanced_macro_f1": macro_f1(pred_bal, targets, num_classes),
        "natural_top1": accuracy(pred_nat, targets),
        "natural_macro_f1": macro_f1(pred_nat, targets, num_classes),
        "ece": expected_calibration_error(probs, targets),
        "nll": negative_log_likelihood(probs, targets),
        "brier": brier_score(probs, targets, num_classes),
        "recall_at_5": recall_at_k(logits, targets, 5),
        "recall_at_10": recall_at_k(logits, targets, 10),
    }

    freq_arr = np.asarray(list(freq_buckets))
    for name in FREQ_BUCKETS:
        mask = freq_arr == name
        out[f"f1_{name.lower()}"] = _bucket_macro_f1(pred_bal, targets, mask, num_classes)
        out[f"top1_{name.lower()}"] = float(accuracy(pred_bal[mask], targets[mask])) if mask.any() else float("nan")
        out[f"n_{name.lower()}"] = float(mask.sum())

    res_arr = np.asarray(list(resolution_buckets))
    for name in RESOLUTION_BUCKETS:
        mask = res_arr == name
        out[f"top1_res_{name}"] = float(accuracy(pred_bal[mask], targets[mask])) if mask.any() else float("nan")
        out[f"n_res_{name}"] = float(mask.sum())

    return out


def format_metrics(metrics: Dict[str, float], prefix: str = "") -> str:
    keys = ["balanced_top1", "balanced_macro_f1", "natural_top1", "natural_macro_f1",
            "f1_head", "f1_medium", "f1_tail", "ece", "nll", "brier", "recall_at_5", "recall_at_10"]
    parts = []
    for k in keys:
        if k in metrics and not (isinstance(metrics[k], float) and np.isnan(metrics[k])):
            parts.append(f"{k}={metrics[k]:.4f}")
    return f"{prefix}" + " ".join(parts)
