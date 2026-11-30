#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_011 / DEGConv：方向引导边缘门控卷积（适配 DINO Patch 网格 16×16）。

参考 `234 Direction-guided Edge Gated Convolution(CVPR 2026).py` 的结构：
  DirectionalStripEdgeConv（1×1 降维 → 水平 1×k 深度卷积 + 垂直 k×1 深度卷积 → 1×1 融合）
  → 作为 gate 生成器；
  HOG 方向先验（Sobel → 角度 → 9 bin 直方图 → 角度加权）→ 方向嵌入 → 与特征相加 → Sigmoid 门控。
本实现按任务书做了三点适配：
  1. 输入是 16×16 patch 网格（不是像素图），通道 768 先投影到 128 瓶颈；
  2. HOG 方向先验由**原始灰度图**预先算好并直接对齐到 16×16 网格（不再从特征通道均值反推）；
  3. 残差增强系数 α 初始化为 0（恒等启动），输出回投到 768 维后 `patches + α·Δ`。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DirectionalStripEdgeConv(nn.Module):
    def __init__(self, in_ch: int, hidden_ch: int, out_ch: int, k: int = 3, bias: bool = True):
        super().__init__()
        self.reduce = nn.Conv2d(in_ch, hidden_ch, 1, bias=bias)
        self.h = nn.Conv2d(hidden_ch, hidden_ch, (1, k), padding=(0, k // 2), groups=hidden_ch)
        self.v = nn.Conv2d(hidden_ch, hidden_ch, (k, 1), padding=(k // 2, 0), groups=hidden_ch)
        self.fuse = nn.Conv2d(hidden_ch * 2, out_ch, 1, bias=True)

    def forward(self, x):
        r = self.reduce(x)
        return self.fuse(torch.cat([self.h(r), self.v(r)], dim=1))


class DEGConv(nn.Module):
    """方向边缘门控卷积（patch 网格版）。"""

    def __init__(self, d_in: int = 768, d_bottleneck: int = 128, n_bins: int = 9,
                 use_hog: bool = True, alpha_init: float = 0.0):
        super().__init__()
        self.use_hog = use_hog
        c = d_bottleneck
        self.proj_in = nn.Conv2d(d_in, c, 1)
        self.dir_encoder = nn.Sequential(
            nn.Conv2d(n_bins, c, 1),
            nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False),
            nn.GroupNorm(max(1, c // 8), c),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.gate = nn.Sequential(
            DirectionalStripEdgeConv(c, c // 2, c),
            nn.GroupNorm(max(1, c // 8), c),
        )
        self.feat = nn.Sequential(nn.Conv2d(c, c, 1), nn.GroupNorm(max(1, c // 8), c))
        self.post = nn.Sequential(
            DirectionalStripEdgeConv(c, c // 2, c),
            nn.GroupNorm(max(1, c // 8), c),
        )
        self.proj_out = nn.Conv2d(c, d_in, 1)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

    def forward(self, patches: torch.Tensor, hog: torch.Tensor | None = None):
        """patches: (B,256,768) → 返回增强后的 (B,256,768)，α=0 时严格恒等。"""
        B = patches.shape[0]
        x = patches.transpose(1, 2).reshape(B, -1, 16, 16)          # (B,768,16,16)
        f = self.proj_in(x)                                          # (B,c,16,16)
        if self.use_hog and hog is not None:
            emb = self.dir_encoder(hog)                              # (B,c,1,1)
            f_in = f + emb
        else:
            f_in = f
        g = torch.sigmoid(self.gate(f_in))
        p = self.feat(f)
        y = self.post(g * p + f)                                     # 残差在瓶颈空间
        out = self.proj_out(y).flatten(2).transpose(1, 2)            # (B,256,768)
        return patches + self.alpha * out, out


def hog9_from_gray(gray: np.ndarray, grid: int = 16, n_bins: int = 9) -> np.ndarray:
    """从 [0,1] 灰度图（任意分辨率）算 9 方向 HOG，并按 grid×grid 单元对齐（角度加权）。"""
    import torch as _t
    g = _t.from_numpy(gray.astype(np.float32))[None, None]
    kx = _t.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
    ky = _t.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3)
    gx = F.conv2d(g, kx, padding=1)
    gy = F.conv2d(g, ky, padding=1)
    ang = _t.abs(_t.atan2(gy, gx))                                  # [0, π)
    mag = _t.sqrt(gx ** 2 + gy ** 2 + 1e-8)
    H, W = ang.shape[-2:]
    ch, cw = H // grid, W // grid
    a = ang[0, 0, :ch * grid, :cw * grid].reshape(grid, ch, grid, cw).permute(0, 2, 1, 3).reshape(grid, grid, -1)
    m = mag[0, 0, :ch * grid, :cw * grid].reshape(grid, ch, grid, cw).permute(0, 2, 1, 3).reshape(grid, grid, -1)
    bw = np.pi / n_bins
    idx = (a / bw).floor().long().clamp(0, n_bins - 1)
    hist = _t.zeros(grid, grid, n_bins)
    hist.scatter_add_(2, idx, m)
    hist = hist / (hist.sum(-1, keepdim=True) + 1e-8)
    centers = _t.linspace(bw / 2, np.pi - bw / 2, n_bins)
    prior = (hist * centers).sum(-1) * 2.0                          # [0,1] 区间
    return prior.numpy().astype(np.float32)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    torch.manual_seed(0)
    m = DEGConv()
    x = torch.randn(2, 256, 768)
    h = torch.rand(2, 9, 16, 16)
    y0, d0 = m(x, h)
    print("alpha=0 identity:", float((y0 - x).abs().max()))
    with torch.no_grad():
        m.alpha.fill_(1.0)
    y1, _ = m(x, h)
    print("alpha=1 delta:", float((y1 - x).abs().max()))
    print("params:", count_params(m))
    m2 = DEGConv(use_hog=False)
    with torch.no_grad():
        m2.alpha.fill_(1.0)
    print("no-HOG delta:", float((m2(x, h)[0] - x).abs().max()))
