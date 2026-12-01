#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_015：候选关系建模（254 SFD 适配版）+ 参数量匹配对照。

SFD 原结构（ICME 2026, ORSIFlow）：
    x1 = conv1(x).mean(-2), x2 = conv2(x).mean(-2), x3 = conv3(x)
    rel = tanh(x1[...,None] - x2[...,None,:])          # 两两差异
    rel = conv4(rel) * alpha                            # (B, C, W, W)
    out = einsum('ncuv,nctv->nctu', rel, x3)            # 用关系矩阵聚合

本适配：
    8 维证据 → Linear(8→32) → [B,32,1,5]（H=1, W=5=候选集合维）
    → SFD(32→32, A=None) → 残差 + LayerNorm → 共享评分头 Linear(32→1) → 5 个分数
    无位置编码、无槽位先验、无类别 ID；A 参数保持 None。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

REL_REDUCTION = 4


class SFDBlock(nn.Module):
    """254 SalientFeatureDiscriminator 的最小适配（仅改为可配置 rel 通道）。"""

    def __init__(self, in_channels: int, rel_channels: int = 4, alpha: float = 1.0):
        super().__init__()
        self.rel_channels = rel_channels
        self.alpha = alpha
        self.conv1 = nn.Conv2d(in_channels, rel_channels, 1)
        self.conv2 = nn.Conv2d(in_channels, rel_channels, 1)
        self.conv3 = nn.Conv2d(in_channels, in_channels, 1)
        self.conv4 = nn.Conv2d(rel_channels, in_channels, 1)
        self.tanh = nn.Tanh()

    def forward(self, x, A=None):
        x1 = self.conv1(x).mean(-2)                       # (B,rel,W)
        x2 = self.conv2(x).mean(-2)
        x3 = self.conv3(x)                                # (B,C,1,W)
        rel = self.tanh(x1.unsqueeze(-1) - x2.unsqueeze(-2))   # (B,rel,W,W)
        rel = self.conv4(rel) * self.alpha
        if A is not None:
            rel = rel + A.unsqueeze(0).unsqueeze(0)
        return torch.einsum("ncuv,nctv->nctu", rel, x3)


class SFDAdapter(nn.Module):
    """B2：候选关系建模。"""

    def __init__(self, d_in: int = 8, d: int = 32, n_cand: int = 5, use_sfd: bool = True):
        super().__init__()
        self.n_cand = n_cand
        self.use_sfd = use_sfd
        self.proj = nn.Linear(d_in, d)
        if use_sfd:
            self.sfd = SFDBlock(d)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """feats: (B,5,8) → (B,5) 分数。"""
        B, K, _ = feats.shape
        h = self.proj(feats)                              # (B,5,d)
        x = h.transpose(1, 2).reshape(B, -1, 1, K)        # (B,d,1,5)
        if self.use_sfd:
            o = self.sfd(x)                               # (B,d,1,5)
            y = self.norm((x + o).transpose(1, 3).reshape(B, K, -1))
        else:
            y = self.norm(h)
        return self.head(y).squeeze(-1)


class IndepCandMLP(nn.Module):
    """B1：参数量匹配的独立候选 MLP（逐候选独立打分，无任何候选间交互）。"""

    def __init__(self, d_in: int = 8, hid: int = 38):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU(),
                                 nn.Linear(hid, 1))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.net(feats).squeeze(-1)


class A1MLP(nn.Module):
    """B0：原始 A1 的 8 维独立 MLP（Linear(8,32)-GELU-Linear(32,1)）。"""

    def __init__(self, d_in: int = 8, hid: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hid), nn.GELU(), nn.Linear(hid, 1))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.net(feats).squeeze(-1)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(4, 5, 8)
    for name, m in (("B0_A1MLP", A1MLP()), ("B1_IndepMLP", IndepCandMLP()),
                    ("B2_SFD", SFDAdapter())):
        y = m(x)
        print(f"{name:12s} params={count_params(m):>6d} out={tuple(y.shape)} finite={bool(torch.isfinite(y).all())}")
    # 排列等变检验（120 种排列，2 个查询）
    import itertools
    m = SFDAdapter().eval()
    with torch.no_grad():
        base = m(x)
        ok = 0
        tot = 0
        for perm in itertools.permutations(range(5)):
            y = m(x[:, list(perm), :])
            back = torch.empty_like(y)
            for i, p in enumerate(perm):
                back[:, p] = y[:, i]
            ok += int(torch.allclose(back, base, atol=1e-5))
            tot += 1
    print(f"permutation equivariance: {ok}/{tot}")
