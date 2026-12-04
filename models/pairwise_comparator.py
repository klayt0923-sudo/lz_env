#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_002：成对空间比较器（严格对称定位 + 严格反对称打分 + 零和残差融合）。

数学性质（训练前/推理时都断言）：
    A_uv == A_vu        （定位与类对顺序无关）
    f_uv == f_vu
    δ_uv == −δ_vu       （共享 MLP 反对称化）
    δ_uu == 0
    |qᵀ r| < 1e-6       （候选概率加权零和残差）
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PairwiseSpatialComparator(nn.Module):
    def __init__(self, patch_dim: int = 768, z_dim: int = 512, hidden_dim: int = 256,
                 num_cues: int = 6, dropout_loc: float = 0.1, dropout_score: float = 0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_patches = 256
        self.patch_proj = nn.Sequential(nn.Linear(patch_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.loc_mlp = nn.Sequential(
            nn.Linear(z_dim * 2, hidden_dim), nn.GELU(), nn.Dropout(dropout_loc),
            nn.Linear(hidden_dim, hidden_dim))
        self.score_mlp = nn.Sequential(
            nn.Linear(hidden_dim + z_dim * 2, hidden_dim), nn.GELU(), nn.Dropout(dropout_score),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, 1))
        self.cue_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(),
                                      nn.Linear(hidden_dim // 2, num_cues))

    # ------------------------------------------------------------------ #
    def forward(self, patches: torch.Tensor, z: torch.Tensor,
                p_u: torch.Tensor, p_v: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        patches: [B, 256, 768]（非 CLS 空间 patch，已 L2 归一化或原始）
        z:       [B, 512]（全局归一化特征）
        p_u,p_v: [B, 512]（类别原型）
        """
        f_tilde = self.patch_proj(patches)                          # [B,256,256]
        q_loc = self.loc_mlp(torch.cat([(p_u - p_v).abs(), p_u * p_v], dim=-1))  # [B,256]
        attn_logits = torch.bmm(f_tilde, q_loc.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.hidden_dim)
        attn_256 = F.softmax(attn_logits, dim=-1)                   # [B,256]
        f_uv = torch.bmm(attn_256.unsqueeze(1), f_tilde).squeeze(1)  # [B,256]

        attn_4x4 = attn_256.view(-1, 16, 16).view(-1, 4, 4, 4, 4).sum(dim=(2, 4)).flatten(1)
        attn_4x4 = attn_4x4 / attn_4x4.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        g_uv = self.score_mlp(torch.cat([f_uv, z, p_u - p_v], dim=-1)).squeeze(-1)
        g_vu = self.score_mlp(torch.cat([f_uv, z, p_v - p_u], dim=-1)).squeeze(-1)
        delta = 0.5 * (g_uv - g_vu)
        return {"delta": delta, "attn_256": attn_256, "attn_4x4": attn_4x4,
                "cue_logits": self.cue_head(f_uv), "f_uv": f_uv}


# ---------------------------------------------------------------------- #
def zero_sum_candidate_rerank(z_cand: torch.Tensor, delta_mat: torch.Tensor, T_star: float,
                              alpha: float, tau_d: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """z_cand [K]; delta_mat [K,K] 严格反对称且对角为 0 → 返回 (scores, residual)。"""
    logits_cal = z_cand / T_star
    q = F.softmax(logits_cal, dim=-1)
    D = torch.tanh(delta_mat / tau_d)
    D = D - torch.diag(torch.diag(D))
    r = D @ q
    if abs(float(torch.dot(q, r))) >= 1e-5:
        raise AssertionError("Zero-sum residual violated!")
    return logits_cal + alpha * r, r


# ---------------------------------------------------------------------- #
def self_test(device: str = "cpu") -> Dict[str, float]:
    """数学性质自检（对称/反对称/零和/对角），返回各项误差。"""
    torch.manual_seed(0)
    B, P, D, Z = 4, 256, 768, 512
    m = PairwiseSpatialComparator().to(device).eval()
    patches = torch.randn(B, P, D, device=device)
    z = F.normalize(torch.randn(B, Z, device=device), dim=-1)
    p_u = F.normalize(torch.randn(B, Z, device=device), dim=-1)
    p_v = F.normalize(torch.randn(B, Z, device=device), dim=-1)

    with torch.no_grad():
        a = m(patches, z, p_u, p_v)
        b = m(patches, z, p_v, p_u)          # 交换类对顺序
        same = m(patches, z, p_u, p_u)       # 同一类

    err_sym_attn = float((a["attn_256"] - b["attn_256"]).abs().max())
    err_sym_4x4 = float((a["attn_4x4"] - b["attn_4x4"]).abs().max())
    err_fuv = float((a["f_uv"] - b["f_uv"]).abs().max())
    err_anti = float((a["delta"] + b["delta"]).abs().max())
    err_diag = float(same["delta"].abs().max())

    K = 6
    zc = torch.randn(K, device=device)
    d = torch.randn(K, K, device=device)
    d = torch.triu(d, 1)
    d = d - d.t()                              # 严格反对称
    _, r = zero_sum_candidate_rerank(zc, d, 1.0, 1.0)
    q = F.softmax(zc, dim=-1)
    err_zero = abs(float(torch.dot(q, r)))

    out = {"attn_sym_err": err_sym_attn, "attn4x4_sym_err": err_sym_4x4, "fuv_sym_err": err_fuv,
           "delta_antisym_err": err_anti, "delta_diag_err": err_diag, "zero_sum_err": err_zero}
    assert err_sym_attn < 1e-6 and err_sym_4x4 < 1e-6 and err_fuv < 1e-6, f"对称性失败 {out}"
    assert err_anti < 1e-6, f"反对称失败 {out}"
    assert err_diag < 1e-6, f"对角失败 {out}"
    assert err_zero < 1e-6, f"零和失败 {out}"
    return out


if __name__ == "__main__":
    print(self_test())
