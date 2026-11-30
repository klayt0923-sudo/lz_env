#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_012：多尺度结构增强（Scale-Adaptive Structural Enhancement）。

参考 `222 Structure-Aware Multi-Context Block` 的结构（1×1 扩维 → 并行 depthwise 1/3/5 → 融合 → 1×1 投影 → 残差），
按任务书做三处适配：
  1. 输入是 DINO patch 网格（B,256,768），先投影到 128 瓶颈；
  2. 融合方式增加**自适应尺度权重**：concat(3 分支) → 1×1 conv → softmax(3) → 空间位置相关的加权和；
  3. 残差增强系数 α 初始化为 0（恒等启动），与 exp_011 保持一致。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleEnhancer(nn.Module):
    """mode: single(仅 3×3) | equal(1/3/5 等权) | adaptive(1/3/5 + 空间自适应 softmax 权重)。"""

    def __init__(self, d_in: int = 768, d_bottleneck: int = 128, mode: str = "adaptive",
                 expansion: int = 1, alpha_init: float = 0.0):
        super().__init__()
        assert mode in ("single", "equal", "adaptive")
        self.mode = mode
        c = d_bottleneck
        e = int(c * expansion)
        self.proj_in = nn.Sequential(nn.Conv2d(d_in, e, 1, bias=False), nn.GroupNorm(max(1, e // 8), e),
                                     nn.GELU())
        self.dw1 = nn.Conv2d(e, e, 1, groups=e, bias=False)
        self.dw3 = nn.Conv2d(e, e, 3, padding=1, groups=e, bias=False)
        self.dw5 = nn.Conv2d(e, e, 5, padding=2, groups=e, bias=False)
        self.norm = nn.GroupNorm(max(1, e // 8), e)
        if mode == "adaptive":
            self.weight_gen = nn.Sequential(nn.Conv2d(3 * e, e, 1, bias=False),
                                            nn.GroupNorm(max(1, e // 8), e), nn.GELU(),
                                            nn.Conv2d(e, 3, 1))
        self.proj_out = nn.Conv2d(e, d_in, 1, bias=False)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

    def forward(self, patches: torch.Tensor):
        B = patches.shape[0]
        x = patches.transpose(1, 2).reshape(B, -1, 16, 16)
        f = self.proj_in(x)
        if self.mode == "single":
            y = self.dw3(f)
        else:
            b1, b3, b5 = self.dw1(f), self.dw3(f), self.dw5(f)
            if self.mode == "equal":
                y = (b1 + b3 + b5) / 3.0
            else:
                w = torch.softmax(self.weight_gen(torch.cat([b1, b3, b5], 1)), dim=1)   # B×3×16×16
                y = w[:, 0:1] * b1 + w[:, 1:2] * b3 + w[:, 2:3] * b5
        y = F.gelu(self.norm(y) + f)
        out = self.proj_out(y).flatten(2).transpose(1, 2)
        return patches + self.alpha * out, out


if __name__ == "__main__":
    for mode in ("single", "equal", "adaptive"):
        m = MultiScaleEnhancer(mode=mode)
        x = torch.randn(2, 256, 768)
        y0, _ = m(x)
        ident = float((y0 - x).abs().max())
        with torch.no_grad():
            m.alpha.fill_(1.0)
        y1, _ = m(x)
        print(f"{mode:9s} params={sum(p.numel() for p in m.parameters()):>7d} "
              f"identity_err={ident:.2e} alpha1_delta={float((y1 - x).abs().max()):.3f}")
