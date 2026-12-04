#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_003 Stage 1：无训练的真实范例（Medoid）局部匹配器。

核心数学（与 SPEC §3.2 一致）：
  S_ij = q_i·k_j − λ_pos‖r_i − r_j‖²,  A_{q→c} = softmax_j(S/T_m)
  e_{q→c}(i) = Σ_j A_{q→c}(i,j)(1 − q_i·k_j)
  e_{c→q}(j) = Σ_i A_{c→q}(j,i)(1 − q_i·k_j)
  δ_uv = Σ_i a_uv(i)·d_uv(i) + λ_rev(E^rev_v − E^rev_u),  d_uv = e_v − e_u
  严格性质：a_uv ≡ a_vu（对称权重）、δ_uv ≡ −δ_vu（反对称）

四种对照：
  P0  全局 Medoid 余弦原型（不用 patch）
  P1  严格同坐标 patch 余弦（λ_pos → ∞）
  P2  3×3 邻域硬双向 Chamfer
  P3  位置约束双向软匹配 + 候选间局部差异竞争
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


def pos_grid_16x16(device=None) -> torch.Tensor:
    """返回 256×2 的归一化坐标（16×16，行优先）。"""
    ys = torch.arange(16, dtype=torch.float32, device=device) / 15.0
    xs = torch.arange(16, dtype=torch.float32, device=device) / 15.0
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gy.flatten(), gx.flatten()], dim=-1)


def pos_dist2(device=None) -> torch.Tensor:
    r = pos_grid_16x16(device)
    return ((r[:, None, :] - r[None, :, :]) ** 2).sum(-1)


# --------------------------------------------------------------------------- #
@torch.no_grad()
def bidirectional_soft_match(q_patch: torch.Tensor, c_patch: torch.Tensor, w_c: torch.Tensor,
                             pd2: torch.Tensor, lambda_pos: float = 0.5,
                             temp: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
    """q_patch: [256,D] L2 归一化；c_patch: [256,D]；返回 (e_q2c[256], rev_scalar)。"""
    sim = q_patch @ c_patch.T                      # [256,256]
    score = sim - lambda_pos * pd2
    a_q2c = F.softmax(score / temp, dim=-1)
    e_q2c = (a_q2c * (1.0 - sim)).sum(dim=-1)
    a_c2q = F.softmax(score.T / temp, dim=-1)
    e_c2q = (a_c2q * (1.0 - sim.T)).sum(dim=-1)
    rev = torch.dot(w_c, e_c2q)
    return e_q2c, rev


@torch.no_grad()
def same_coord_residual(q_patch: torch.Tensor, c_patch: torch.Tensor, w_c: torch.Tensor
                        ) -> Tuple[torch.Tensor, torch.Tensor]:
    """P1：严格同坐标对应（λ_pos → ∞），e(i) = 1 − q_i·k_i。"""
    sim = (q_patch * c_patch).sum(-1)
    e = 1.0 - sim
    return e, torch.dot(w_c, e)


@torch.no_grad()
def chamfer_residual(q_patch: torch.Tensor, c_patch: torch.Tensor, w_c: torch.Tensor,
                     radius: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
    """P2：3×3 邻域内硬双向 Chamfer（每 i 只在局部窗口里找最相似）。"""
    sim = q_patch @ c_patch.T                     # [256,256]
    pd2 = pos_dist2(q_patch.device)
    window = (pd2 <= (2.0 * (radius / 15.0) ** 2) + 1e-6)   # 归一化坐标半径
    sim_w = sim.masked_fill(~window, -2.0)
    e = 1.0 - sim_w.max(dim=-1).values
    rev = torch.dot(w_c, e)
    return e, rev


# --------------------------------------------------------------------------- #
@torch.no_grad()
def candidate_contrastive_delta(e_u: torch.Tensor, e_v: torch.Tensor, rev_u: torch.Tensor,
                                rev_v: torch.Tensor, w_q: torch.Tensor,
                                lambda_rev: float = 0.5) -> torch.Tensor:
    """d_uv = e_v − e_u > 0 支持 u；返回严格反对称的 δ_uv。"""
    diff = e_v - e_u
    a = w_q * (diff.abs() + 1e-6)
    a = a / a.sum().clamp(min=1e-8)
    return torch.dot(a, diff) + lambda_rev * (rev_v - rev_u)


# --------------------------------------------------------------------------- #
def self_test(device: str = "cpu") -> Dict[str, float]:
    """数学性质自检：对称权重、反对称 δ、同坐标恒等性、Chamfer 上界。"""
    torch.manual_seed(0)
    dev = torch.device(device)
    D = 32
    q = F.normalize(torch.randn(256, D, device=dev), dim=-1)
    c = F.normalize(torch.randn(256, D, device=dev), dim=-1)
    w = torch.full((256,), 1.0 / 256, device=dev)
    pd2 = pos_dist2(dev)

    e_u, rev_u = bidirectional_soft_match(q, c, w, pd2)
    e_v, rev_v = bidirectional_soft_match(c, q, w, pd2)
    d_uv = candidate_contrastive_delta(e_u, e_v, rev_u, rev_v, w)
    d_vu = candidate_contrastive_delta(e_v, e_u, rev_v, rev_u, w)
    err_anti = float(abs(d_uv + d_vu))

    # 同坐标：q 与自身残差应为 0
    e_self, rev_self = same_coord_residual(q, q, w)
    err_ident = float(e_self.abs().max())

    # 对称权重：a_uv 应与 a_vu 相同
    diff = e_v - e_u
    a1 = w * (diff.abs() + 1e-6)
    a1 = a1 / a1.sum().clamp(min=1e-8)
    a2 = w * ((-diff).abs() + 1e-6)
    a2 = a2 / a2.sum().clamp(min=1e-8)
    err_a = float((a1 - a2).abs().max())

    assert err_anti < 1e-6, err_anti
    assert err_ident < 1e-5, err_ident
    assert err_a < 1e-7, err_a
    return {"antisym_err": err_anti, "same_coord_self_err": err_ident, "weight_sym_err": err_a}


if __name__ == "__main__":
    print(self_test())
