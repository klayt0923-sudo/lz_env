#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_003 Stage 3：结构视图（Structure View）+ 零初始化残差 1×1 Adapter。

x_struct = [gray_norm, sauvola_binary, dist_transform] ∈ [0,1]^{3×H×W}
x' = repeat(gray_norm, 3) + α_a · Conv1×1(x_struct)，α_a 初始为 0（恒等：等价于纯灰度）
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualStructureAdapter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=1, bias=True)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)
        self.alpha = nn.Parameter(torch.zeros(1))     # 零初始化 → 初始等价 repeat(gray,3)

    def forward(self, x_struct: torch.Tensor) -> torch.Tensor:
        base_gray = x_struct[:, 0:1].expand(-1, 3, -1, -1)
        return (base_gray + self.alpha * self.conv(x_struct)).clamp(0.0, 1.0)


# --------------------------------------------------------------------------- #
def _sauvola(gray: np.ndarray, k: float = 0.2, r: float = 0.5, win: int = 15) -> np.ndarray:
    """Sauvola 二值化（积分图实现，O(HW)）。输出尺寸严格等于输入。"""
    h, w = gray.shape
    pad = win // 2
    g = np.pad(gray, pad, mode="reflect")
    ii = np.zeros((g.shape[0] + 1, g.shape[1] + 1), dtype=np.float64)
    ii[1:, 1:] = g.cumsum(0).cumsum(1)
    ii2 = np.zeros_like(ii)
    ii2[1:, 1:] = (g ** 2).cumsum(0).cumsum(1)

    def box(a: np.ndarray) -> np.ndarray:
        # 对每个像素 (y,x) 取以它为中心的 win×win 窗口（含边界），输出 h×w
        return (a[win:win + h, win:win + w] - a[0:h, win:win + w]
                - a[win:win + h, 0:w] + a[0:h, 0:w])

    n = float(win * win)
    s = box(ii)
    s2 = box(ii2)
    mean = s / n
    var = np.maximum(s2 / n - mean ** 2, 0.0)
    std = np.sqrt(var)
    thr = mean * (1.0 + k * (std / max(r, 1e-6) - 1.0))
    out = (gray < thr).astype(np.float32)
    if out.shape != gray.shape:
        raise AssertionError(f"sauvola 尺寸不一致 {out.shape} vs {gray.shape}")
    return out


def _dist_transform(mask: np.ndarray, iters: int = 6) -> np.ndarray:
    """前景 mask 的近似距离变换（迭代 max-pool），归一化到 [0,1]。"""
    t = torch.from_numpy(mask)[None, None]
    d = t.clone()
    for _ in range(iters):
        d = F.max_pool2d(d, kernel_size=3, stride=1, padding=1)
        d = torch.maximum(d, t)
    d = d[0, 0].numpy()
    return (d - d.min()) / (d.max() - d.min() + 1e-8)


def build_struct_view(gray: np.ndarray) -> np.ndarray:
    """返回 [3,H,W] 结构视图：gray_norm / sauvola / dist。"""
    g = gray.astype(np.float32)
    if g.max() > 1.5:
        g = g / 255.0
    sau = _sauvola(g)
    dist = _dist_transform(sau)
    assert sau.shape == g.shape and dist.shape == g.shape, (sau.shape, dist.shape, g.shape)
    return np.stack([g, sau, dist], axis=0).astype(np.float32)


def self_test() -> dict:
    """零初始化恒等性：α=0 时输出必须严格等于 repeat(gray,3)。"""
    torch.manual_seed(0)
    m = ResidualStructureAdapter()
    x = torch.rand(2, 3, 32, 32)
    y = m(x)
    base = x[:, 0:1].expand(-1, 3, -1, -1).clamp(0, 1)
    err = float((y - base).abs().max())
    assert err < 1e-7, err
    # α 变化后应偏离
    m.alpha.data.fill_(1.0)
    m.conv.weight.data.normal_(0, 0.1)
    y2 = m(x)
    delta = float((y2 - base).abs().max())
    assert delta > 1e-4, delta
    return {"identity_err_at_alpha0": err, "delta_after_alpha1": delta}


if __name__ == "__main__":
    print(self_test())
