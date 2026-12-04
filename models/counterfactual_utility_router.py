#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_005：反事实效用路由器（Counterfactual Utility Router）。

核心约束（因果严格）：
  * `s_pre` 只由 B0 的预测分布与**原图像本身**计算，绝不涉及其他专家的输出；
  * 每次动作后才允许把该动作的输出并入状态 `s_post`；
  * 目标 `U(a|s) = P(correct | a, s) - P(correct | curr, s) - λ·c(a)`。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

NUM_CLASSES = 254

ACTIONS = {
    "A1_S1": {"tool": "S1", "cost": 1.0, "name": "S1_gray224"},
    "A2_S3": {"tool": "S3", "cost": 1.1, "name": "S3_struct224"},
    "A3_HR336": {"tool": "HR2-336", "cost": 2.1, "name": "HR2_336"},
    "A4_s3407": {"tool": "s3407", "cost": 1.0, "name": "A0_s3407"},
    "A5_s2026": {"tool": "s2026", "cost": 1.0, "name": "A0_s2026"},
}


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def entropy_norm(p: np.ndarray) -> np.ndarray:
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(1) / np.log(p.shape[1])


@dataclass
class Probs:
    """所有专家的概率表（对齐到同一行序）。"""
    tables: Dict[str, np.ndarray]
    y: np.ndarray
    sids: np.ndarray
    sources: np.ndarray


class LogisticModel:
    """torch 实现的 L2 正则 Logistic 回归（无需 sklearn）。"""

    def __init__(self, l2: float = 1e-2, epochs: int = 300, lr: float = 0.1, seed: int = 0):
        self.l2, self.epochs, self.lr = l2, epochs, lr
        self.w = None
        self.b = None
        self.mu = None
        self.sd = None
        torch.manual_seed(seed)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticModel":
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        Z = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        t = torch.tensor(y, dtype=torch.float32)
        self.w = torch.zeros(Z.shape[1], requires_grad=True)
        self.b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([self.w, self.b], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            logit = Z @ self.w + self.b
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, t) + self.l2 * (self.w ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Z = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        with torch.no_grad():
            return torch.sigmoid(Z @ self.w + self.b).numpy()


def build_pre_features(probs_b0: np.ndarray, img_stats: np.ndarray, cls_counts: np.ndarray,
                       buckets: np.ndarray) -> np.ndarray:
    """调用前状态：只用 B0 分布 + 原图统计 + 预测类频次/桶。"""
    srt = np.sort(probs_b0, axis=1)[:, ::-1]
    p1, p2, p3 = srt[:, 0], srt[:, 1], srt[:, 2]
    margin = p1 - p2
    ent = entropy_norm(probs_b0)
    top5 = srt[:, :5].sum(1)
    top1_cls = probs_b0.argmax(1)
    ccount = np.log1p(cls_counts[top1_cls].astype(np.float64))
    b = buckets[top1_cls].astype(np.float64)
    feats = np.stack([p1, p2, p3, margin, ent, top5, ccount, b] + [img_stats[:, i] for i in range(img_stats.shape[1])],
                     axis=1)
    return feats.astype(np.float64)


def greedy_policy(u: Dict[str, np.ndarray], costs: Dict[str, float], lam: float,
                  max_actions: int = 2) -> List[List[str]]:
    """对每个样本贪心选择动作序列（U - λc > 0 才执行）。"""
    n = len(next(iter(u.values())))
    out: List[List[str]] = []
    remaining = list(u.keys())
    for i in range(n):
        chosen: List[str] = []
        spent = 0.0
        cand = list(remaining)
        while len(chosen) < max_actions and cand:
            best, best_score = None, 1e-9
            for a in cand:
                sc = float(u[a][i] - lam * costs[a])
                if sc > best_score:
                    best, best_score = a, sc
            if best is None:
                break
            chosen.append(best)
            spent += costs[best]
            cand.remove(best)
        out.append(chosen)
    return out


def fuse(probs: Probs, idx: int, actions: List[str]) -> np.ndarray:
    p = probs.tables["B0"][idx].copy()
    acc = [p]
    for a in actions:
        acc.append(probs.tables[ACTIONS[a]["tool"]][idx])
    return np.mean(acc, axis=0)
