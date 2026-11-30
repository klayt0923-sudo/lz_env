#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_013：频域 / 局部变化 / 低频引导 三种机制（适配 DINO 16×16 patch 网格）。

B1  freq   : Frequency-Band-Guided Weighting（232）
             rfft2 → 径向频带位置编码 → 可学习频带权重 → irfft2 → 残差
B2  sdev   : Spatial-Deviation-Guided Weighting（233）
             局部窗口标准差 → 1×1 conv → sigmoid 空间门控 → 残差
B3  lfp    : Low-Frequency-Guided Purification（231）
             Haar 小波（avg_pool2d 2×2 得低频，x−上采样低频得高频）→ 低频引导的高频净化门 → 重构 → 残差
             ★ 原代码用**固定高频阈值**；本实现对 DINO 特征改用**可学习门**，并在报告里给出数值审计
comb3      : A1(3×3) + freq + sdev 三分支并行 + AdaptiveFusion(248) 空间 softmax 权重
所有模块 α=0 恒等启动，输出与输入同形状 (B,256,768)。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrequencyBandGuided(nn.Module):
    """B1：径向频带加权的频域增强。"""

    def __init__(self, c: int = 128, n_bands: int = 8):
        super().__init__()
        self.n_bands = n_bands
        # 16×16 rfft2 → 16×9；构造每个 (u,v) 的归一化径向频率索引
        u = torch.arange(16).view(16, 1).float()
        v = torch.arange(9).view(1, 9).float()
        r = torch.sqrt((u / 16.0) ** 2 + (v / 16.0) ** 2)          # 0 ~ ~0.73
        idx = (r / (r.max() + 1e-8) * n_bands).floor().clamp(0, n_bands - 1).long()
        self.register_buffer("band_idx", idx)
        self.band_weight = nn.Parameter(torch.zeros(n_bands))
        self.channel_gain = nn.Conv2d(c, c, 1, bias=False)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        spec = torch.fft.rfft2(f.float(), norm="ortho")             # B,C,16,9 complex
        mag = spec.abs()
        w = torch.softmax(self.band_weight, dim=0) * self.n_bands   # 归一化到均值≈1
        gain = w[self.band_idx].view(1, 1, 16, 9)                   # 频带增益图
        spec2 = spec * gain
        out = torch.fft.irfft2(spec2, s=(16, 16), norm="ortho")
        return self.channel_gain(out.to(f.dtype))


class SpatialDeviationGuided(nn.Module):
    """B2：局部窗口标准差引导的空间门控。"""

    def __init__(self, c: int = 128, k: int = 3):
        super().__init__()
        self.k = k
        self.gate = nn.Sequential(nn.Conv2d(c * 2, c, 1, bias=False), nn.GroupNorm(max(1, c // 8), c),
                                  nn.GELU(), nn.Conv2d(c, c, 1))

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        mu = F.avg_pool2d(f, self.k, 1, self.k // 2)
        var = F.avg_pool2d(f * f, self.k, 1, self.k // 2) - mu * mu
        std = torch.sqrt(var.clamp_min(1e-6))
        g = torch.sigmoid(self.gate(torch.cat([f, std], 1)))
        return f * g


class LowFreqGuidedPurification(nn.Module):
    """B3：Haar 小波低频引导的高频净化（可学习门，替代原代码固定阈值）。"""

    def __init__(self, c: int = 128):
        super().__init__()
        self.thr = nn.Parameter(torch.tensor(0.5))          # 初始阈值（可学习，非固定）
        self.gate = nn.Sequential(nn.Conv2d(c * 2, c, 1, bias=False), nn.GroupNorm(max(1, c // 8), c),
                                  nn.GELU(), nn.Conv2d(c, c, 1))

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        low = F.avg_pool2d(f, 2)                             # B,C,8,8
        low_up = F.interpolate(low, size=f.shape[-2:], mode="nearest")
        high = f - low_up
        g = torch.sigmoid(self.gate(torch.cat([low_up, high], 1)))
        # 可学习软阈值（对高频幅度做净化），温度化以便梯度稳定
        mag = high.abs()
        soft = torch.sigmoid((mag - self.thr) * 8.0)
        return low_up + high * g * soft


class AdaptiveFusion(nn.Module):
    """248（ICME 2026）AdaptiveFusion 原样结构：Conv(3c→c) → LeakyReLU(0.2) → Conv(c→3) → Softmax(dim=1)。"""

    def __init__(self, c: int = 128, n: int = 3):
        super().__init__()
        self.score = nn.Sequential(nn.Conv2d(c * n, c, 1), nn.LeakyReLU(0.2, inplace=True), nn.Conv2d(c, n, 1))

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        w = torch.softmax(self.score(torch.cat(feats, 1)), dim=1)
        out = 0
        for i, f in enumerate(feats):
            out = out + w[:, i:i + 1] * f
        return out


class FreqStructEnhancer(nn.Module):
    def __init__(self, d_in: int = 768, c: int = 128, mode: str = "freq", alpha_init: float = 0.0):
        super().__init__()
        assert mode in ("freq", "sdev", "lfp", "comb3")
        self.mode = mode
        self.proj_in = nn.Sequential(nn.Conv2d(d_in, c, 1, bias=False), nn.GroupNorm(max(1, c // 8), c), nn.GELU())
        if mode == "freq":
            self.branch = FrequencyBandGuided(c)
        elif mode == "sdev":
            self.branch = SpatialDeviationGuided(c)
        elif mode == "lfp":
            self.branch = LowFreqGuidedPurification(c)
        else:
            self.b1 = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False),
                                    nn.GroupNorm(max(1, c // 8), c), nn.GELU())
            self.b2 = FrequencyBandGuided(c)
            self.b3 = SpatialDeviationGuided(c)
            self.fuse = AdaptiveFusion(c, 3)
        self.norm = nn.GroupNorm(max(1, c // 8), c)
        self.proj_out = nn.Conv2d(c, d_in, 1, bias=False)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

    def forward(self, patches: torch.Tensor):
        B = patches.shape[0]
        x = patches.transpose(1, 2).reshape(B, -1, 16, 16)
        f = self.proj_in(x)
        if self.mode == "comb3":
            y = self.fuse([self.b1(f), self.b2(f), self.b3(f)])
        else:
            y = self.branch(f)
        y = F.gelu(self.norm(y) + f)
        out = self.proj_out(y).flatten(2).transpose(1, 2)
        return patches + self.alpha * out, out


if __name__ == "__main__":
    torch.manual_seed(0)
    for mode in ("freq", "sdev", "lfp", "comb3"):
        m = FreqStructEnhancer(mode=mode)
        x = torch.randn(2, 256, 768)
        y0, _ = m(x)
        ident = float((y0 - x).abs().max())
        with torch.no_grad():
            m.alpha.fill_(1.0)
        y1, _ = m(x)
        ok = bool(torch.isfinite(y1).all())
        print(f"{mode:6s} params={sum(p.numel() for p in m.parameters()):>7d} identity_err={ident:.2e} "
              f"alpha1_delta={float((y1 - x).abs().max()):.3f} finite={ok}")
