#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_001：Logit-Adjusted Balanced Classification Loss（及其他辅助损失）。

核心公式（SPEC §3.2）：
    L_bal(x, y) = -log exp(l_y + γ·log π_y) / Σ_c exp(l_c + γ·log π_c)

其中 π_c 必须由**当前实际训练子集**统计（自然采样，不叠加重采样器），
γ=0 退化为标准交叉熵（用于 A0 对照组）。
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_log_prior(class_counts: Sequence[int], num_classes: Optional[int] = None,
                    device: Optional[torch.device] = None) -> torch.Tensor:
    """由真实样本数构造 log 先验；0 样本类用极小值兜底，保证数值稳定。"""
    counts = torch.as_tensor(list(class_counts), dtype=torch.float64)
    if num_classes is not None and counts.numel() != num_classes:
        raise ValueError(f"class_counts 长度 {counts.numel()} != num_classes {num_classes}")
    if torch.any(counts < 0):
        raise ValueError("class_counts 不能为负")
    if counts.sum() <= 0:
        raise ValueError("class_counts 全为 0，无法构造先验")
    priors = counts.clamp(min=1.0)
    priors = priors / priors.sum()
    log_prior = priors.log()
    return log_prior.to(device=device, dtype=torch.float32) if device is not None else log_prior.float()


class LogitAdjustedLoss(nn.Module):
    """γ=0 → 标准 CE；γ=1 → 长尾均衡（Balanced Softmax）。

    注意：该损失只调整**损失**，不改预测规则。评估时的 Balanced / Natural 双口径
    由 `utils/metrics.py` 负责（Balanced 直接 argmax，Natural 再加 γ·logπ）。
    """

    def __init__(self, class_counts: Sequence[int], gamma: float = 1.0,
                 num_classes: int = 254, label_smoothing: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= gamma <= 3.0:
            raise ValueError(f"gamma={gamma} 超出合理范围 [0,3]")
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        self.register_buffer("log_prior", build_log_prior(class_counts, num_classes))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.dim() != 2 or logits.size(0) != targets.numel():
            raise ValueError(f"logits {tuple(logits.shape)} 与 targets {tuple(targets.shape)} 不匹配")
        adjusted = logits + self.gamma * self.log_prior.unsqueeze(0).to(logits.dtype)
        return F.cross_entropy(adjusted, targets, label_smoothing=self.label_smoothing)


class StandardCE(nn.Module):
    """A0 对照组：标准交叉熵（可选 label smoothing）。"""

    def __init__(self, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, targets, label_smoothing=self.label_smoothing)


def build_criterion(name: str, class_counts: Sequence[int], gamma: float = 1.0,
                    num_classes: int = 254, label_smoothing: float = 0.0) -> nn.Module:
    """name: "ce" | "logit_adjusted"（简写 la）。"""
    key = name.lower().replace("-", "_")
    if key in ("ce", "standard_ce", "cross_entropy"):
        return StandardCE(label_smoothing=label_smoothing)
    if key in ("la", "logit_adjusted", "balanced"):
        return LogitAdjustedLoss(class_counts, gamma=gamma, num_classes=num_classes,
                                 label_smoothing=label_smoothing)
    raise ValueError(f"未知损失：{name}")
