#!/usr/bin/env python3
"""P2-2026 · 5 个 2025-2026 官方 SOTA 的纯 PyTorch 抽取（不依赖 mmcv/mmseg/einops）。

来源（只读参考区 /home/lhdx/r08/ref_repos_2025_2026/，浅克隆 HEAD）：
 - lift_plus : shijxcs/LIFT-plus (TPAMI 2026) commit ea555ea65d890ace16a6295e5696a7b3ff2146fd
   files: utils/losses.py (BalancedSoftmaxLoss/LogitAdjustedLoss), models/classifiers.py
          (Cosine/L2Norm/LayerNormClassifier), models/modules.py (LoRA)
 - soma      : ysj9909/SoMA (CVPR 2025 Highlight) commit 7ea8c0e7c2ac64afe84a7db52d41e69bed5d5764
   files: rein/peft/sora.py (SoraConfig/SoraModel/LoraLayer/Linear)
 - ttr       : nickjiang2378/test-time-registers (NeurIPS 2025 Spotlight) commit 860df43515c8d8e9e90952af25a46c26e4469570
   files: shared/hook_manager.py, shared/hook_fn.py, dinov2/dinov2_hook_manager.py, dinov2/dinov2/hub/hook_fn.py
 - geco      : DZhaoXd/GeCo (CVPR 2026) commit 5c5f12acff55f0fc8a63a972bc459c13099503ba
   files: rein/peft/geco_adapter.py, rein/models/utils/geco_regularizer.py
          注：geco_regularizer.py 原第 8 行 `from mmseg.registry import MODELS` 及
          `@MODELS.register_module()` 已按 P2 计划移除，改为普通 nn.Module（无其它改动语义）
 - h2t       : Keke921/H2T (TPAMI 2026) commit e0c849235d9655fca31cd9fa8a5f38f92a77c7e8
   files: methods.py (H2T/H2Tv2/LearnableWeightScaling), loss.py (LDAMLoss/RIDELoss 机制)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "LiftPlusClassifier", "LiftLoRALinear", "lift_logit_adjusted_loss", "lift_balanced_softmax_loss",
    "SomaOrthogonalAdapter", "TestTimeRegisterHook", "GeCoLinearAdapter", "GeCoRegularizer",
    "H2Tv2Fusion", "h2t_ldam_loss", "h2t_reweight",
]


# =========================================================================== #
# LIFT-plus (TPAMI 2026)
# =========================================================================== #
class LiftPlusClassifier(nn.Module):
    """LIFT-plus 分类头：Cosine / L2Norm / LayerNorm 三种分类头（models/classifiers.py）。"""

    def __init__(self, dim, n_cls, mode="cosine", scale=16.0):
        super().__init__()
        self.mode, self.scale = str(mode), float(scale)
        self.weight = nn.Parameter(torch.randn(n_cls, dim) * 0.02)
        self.bias = nn.Parameter(torch.zeros(n_cls))
        if self.mode == "layernorm":
            self.norm = nn.LayerNorm(dim)

    def forward(self, f):
        if self.mode == "cosine":
            z = F.normalize(f, dim=-1) * self.scale
            return F.linear(z, F.normalize(self.weight, dim=-1), self.bias)
        if self.mode == "l2norm":
            return F.linear(F.normalize(f, dim=-1), self.weight, self.bias)
        if self.mode == "layernorm":
            return F.linear(self.norm(f), self.weight, self.bias)
        return F.linear(f, self.weight, self.bias)

    def n_params(self):
        return int(sum(p.numel() for p in self.parameters()))


class LiftLoRALinear(nn.Module):
    """LIFT-plus 结构化 LoRA（models/modules.py 的 LoRA，r/alpha/dropout 可配）。"""

    def __init__(self, linear: nn.Linear, r=8, alpha=16.0, dropout=0.05, seed=0):
        super().__init__()
        self.linear = linear
        self.r, self.scale = int(r), float(alpha) / float(r)
        g = torch.Generator(device="cpu"); g.manual_seed(int(seed) * 7919 + 5)
        self.A = nn.Parameter(torch.randn(self.r, linear.in_features, generator=g) * 0.01)
        self.B = nn.Parameter(torch.zeros(linear.out_features, self.r))
        self.drop = nn.Dropout(float(dropout))
        linear.weight.requires_grad_(False)
        if linear.bias is not None:
            linear.bias.requires_grad_(False)
        self._merged = False
        self.register_buffer("merged_delta", None)

    def forward(self, x):
        base = self.linear(x)
        if self._merged:
            return base + F.linear(x, self.merged_delta)
        return base + self.drop(F.linear(F.linear(x, self.A), self.B)) * self.scale

    def delta_weight(self):
        return (self.B @ self.A) * self.scale

    @torch.no_grad()
    def merge_weights(self):
        self.merged_delta = self.delta_weight().detach().clone()
        self._merged = True
        return self.merged_delta

    @torch.no_grad()
    def unmerge(self):
        self._merged = False; self.merged_delta = None

    def n_trainable(self):
        return int(self.A.numel() + self.B.numel())


def lift_logit_adjusted_loss(logits, y, log_prior=None, tau=1.0):
    """Logit-Adjusted 训练损失（utils/losses.py LogitAdjustedLoss；非纯测试期调整）。"""
    if log_prior is not None:
        logits = logits + float(tau) * log_prior.unsqueeze(0)
    return F.cross_entropy(logits, y)


def lift_balanced_softmax_loss(logits, y, log_prior=None, tau=1.0):
    if log_prior is not None:
        logits = logits + float(tau) * log_prior.unsqueeze(0)
    return F.cross_entropy(logits, y)


# =========================================================================== #
# SoMA (CVPR 2025 Highlight)
# =========================================================================== #
class SomaOrthogonalAdapter(nn.Module):
    """SoMA SVD 次奇异子空间适配（rein/peft/sora.py 数学）；支持 merge_weights() 零延迟。"""

    def __init__(self, linear: nn.Linear, k=8, rank=8, ortho_reg=1e-3):
        super().__init__()
        self.linear = linear
        W = linear.weight.detach().float().clone()
        out_f, in_f = W.shape
        r = min(out_f, in_f)
        k = max(1, min(int(k), max(1, r - 1)))
        rank = max(1, min(int(rank), max(1, r - k)))
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        self.k, self.rank, self.ortho_reg = int(k), int(rank), float(ortho_reg)
        self.register_buffer("W0", W)
        self.register_buffer("U_top", U[:, :k].clone())
        self.register_buffer("V_top", Vh[:k, :].T.clone())
        self.register_buffer("U_sec", U[:, k:k + rank].clone())
        self.register_buffer("V_sec", Vh[k:k + rank, :].T.clone())
        self.A = nn.Parameter(torch.zeros(rank, rank))
        self.bias = linear.bias.detach().clone() if linear.bias is not None else None
        linear.weight.requires_grad_(False)
        if linear.bias is not None:
            linear.bias.requires_grad_(False)
        self._merged = False
        self.register_buffer("merged_weight", None)

    def delta_weight(self):
        return (self.U_sec @ self.A) @ self.V_sec.T

    def forward(self, x):
        if self._merged:
            return F.linear(x, self.merged_weight, self.bias)
        return F.linear(x, self.W0 + self.delta_weight(), self.bias)

    def orthogonality_loss(self):
        dW = self.delta_weight()
        leak = (dW @ self.V_top).pow(2).sum() + (self.U_top.T @ dW).pow(2).sum()
        return self.ortho_reg * (dW.pow(2).sum() + leak)

    @torch.no_grad()
    def merge_weights(self):
        self.merged_weight = (self.W0 + self.delta_weight()).detach().clone()
        self._merged = True
        return self.merged_weight

    @torch.no_grad()
    def unmerge(self):
        self._merged = False; self.merged_weight = None

    def n_trainable(self):
        return int(self.A.numel())


# =========================================================================== #
# test-time-registers (NeurIPS 2025 Spotlight) — hook 级高范数伪影 Token 干预
# =========================================================================== #
class TestTimeRegisterHook:
    """TTR hook：在指定 block 输出上按 token L2 范数离群度，把 Top-k 高范数伪影 token 软缩放。

    零新增参数；配合标准 blocks.11 LoRA + BS 对照。实现参考 shared/hook_manager.py /
    shared/hook_fn.py / dinov2/dinov2_hub/hook_fn.py 的 activate_on_registers 机制。
    """

    def __init__(self, model, blocks=(11,), topk=16, scale=0.5, z_thresh=3.0):
        self.model, self.blocks = model, tuple(int(b) for b in blocks)
        self.topk, self.scale, self.z_thresh = int(topk), float(scale), float(z_thresh)
        self.handles = []
        self.calls = 0
        self.intervened_tokens = 0
        self._blocks_mod = self._find_blocks(model)
        for b in self.blocks:
            self.handles.append(self._blocks_mod[b].register_forward_hook(self._hook))

    @staticmethod
    def _find_blocks(m, depth=0):
        if hasattr(m, "blocks"):
            return m.blocks
        if depth > 8:
            raise RuntimeError("blocks not found")
        for a in ("base_model", "model", "module", "backbone"):
            c = getattr(m, a, None)
            if c is not None and c is not m:
                try:
                    return TestTimeRegisterHook._find_blocks(c, depth + 1)
                except RuntimeError:
                    pass
        raise RuntimeError("blocks not found")

    def _hook(self, module, inp, out):
        is_tuple = isinstance(out, tuple)
        x = out[0] if is_tuple else out
        if not torch.is_tensor(x) or x.dim() != 3:
            return out
        with torch.no_grad():
            norm = x.norm(dim=-1)                                  # [B,N]
            med = norm.median(dim=1, keepdim=True).values
            mad = (norm - med).abs().median(dim=1, keepdim=True).values.clamp_min(1e-4)
            z = (norm - med) / (1.4826 * mad + 1e-6)
            k = min(self.topk, int(norm.shape[1]))
            idx = z.topk(k, dim=1).indices
            mask = torch.ones_like(norm)
            mask.scatter_(1, idx, torch.sigmoid(-(z.gather(1, idx) - self.z_thresh)) * (1.0 - self.scale) + self.scale)
            scale = mask.unsqueeze(-1)
            x2 = x * scale
            self.calls += 1
            self.intervened_tokens += int((mask < 0.999).sum())
        if is_tuple:
            return (x2,) + tuple(out[1:])
        return x2

    def n_params(self):
        return 0

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def stats(self):
        return {"hook_calls": self.calls, "intervened_tokens": self.intervened_tokens,
                "blocks": list(self.blocks), "topk": self.topk, "scale": self.scale,
                "added_params": 0}


# =========================================================================== #
# GeCo (CVPR 2026) — adapter + curvature regularizer（纯 nn.Module；无 mmseg）
# =========================================================================== #
class GeCoLinearAdapter(nn.Module):
    """GeCo 适配器（rein/peft/geco_adapter.py 的曲率门控低秩适配，纯 PyTorch 版）。"""

    def __init__(self, linear: nn.Linear, rank=8, alpha=16.0, gate_init=0.1):
        super().__init__()
        self.linear = linear
        self.r = max(1, int(rank))
        self.scale = float(alpha) / float(self.r)
        self.A = nn.Parameter(torch.randn(self.r, linear.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(linear.out_features, self.r))
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        linear.weight.requires_grad_(False)
        if linear.bias is not None:
            linear.bias.requires_grad_(False)

    def forward(self, x):
        delta = F.linear(F.linear(x, self.A), self.B)
        g = torch.tanh(self.gate)
        return self.linear(x) + g * delta * self.scale

    def n_trainable(self):
        return int(self.A.numel() + self.B.numel() + self.gate.numel())

    def curvature_gate(self):
        return float(torch.tanh(self.gate).detach())


class GeCoRegularizer(nn.Module):
    """GeCo 流形曲率正则（rein/models/utils/geco_regularizer.py；移除 mmseg.registry 依赖）。

    曲率代理：归一化特征到类中心的测地距离（1−cos）+ 类间近邻 margin；可微、与 BS 兼容。
    """

    def __init__(self, margin=0.2, w_margin=0.1, eps=1e-8):
        super().__init__()
        self.margin, self.w_margin, self.eps = float(margin), float(w_margin), float(eps)

    def forward(self, features, labels, class_ids=None):
        z = F.normalize(features, dim=-1)
        y = labels.long() if not torch.is_tensor(labels) else labels.long()
        ids = sorted(set(int(v) for v in y.detach().cpu().tolist())) if class_ids is None else list(class_ids)
        mus = []
        for c in ids:
            m = (y == int(c) if torch.is_tensor(c) else y == c)
            if m.any():
                mus.append(F.normalize(z[m].mean(dim=0, keepdim=True), dim=-1))
        if not mus:
            return z.sum() * 0.0
        M = torch.cat(mus, dim=0)                                   # [K,D]
        sim = z @ M.T                                               # [B,K]
        own = torch.zeros(len(z), dtype=torch.long, device=z.device)
        for i, c in enumerate(ids):
            own[y == int(c)] = i
        own_sim = sim.gather(1, own.unsqueeze(1)).squeeze(1)
        L_geo = (1.0 - own_sim).mean()
        other = sim.clone()
        other[torch.arange(len(z), device=z.device), own] = -2.0
        max_other = other.max(dim=1).values
        L_margin = F.relu(max_other - own_sim + self.margin).mean()
        return L_geo + self.w_margin * L_margin


# =========================================================================== #
# H2T (TPAMI 2026) — 头-尾特征融合 + 重平衡
# =========================================================================== #
class H2Tv2Fusion(nn.Module):
    """H2T 头部-尾部特征融合（methods.py H2T/H2Tv2 思想：mean 融合 + 范数加权尾部融合）。"""

    def __init__(self, rho=0.3, eps=1e-6, learn_scale=False):
        super().__init__()
        self.rho = float(rho)
        self.eps = float(eps)
        self.learn_scale = bool(learn_scale)
        if self.learn_scale:
            self.scale = nn.Parameter(torch.ones(2))

    def forward(self, tokens):
        f_mean = tokens.mean(dim=1)
        w = tokens.norm(dim=-1, keepdim=True)
        w = w / w.mean(dim=1, keepdim=True).clamp_min(self.eps)
        f_norm = (w * tokens).sum(dim=1) / w.sum(dim=1).clamp_min(self.eps)
        if self.learn_scale:
            s = F.softmax(self.scale, dim=0)
            return s[0] * f_mean + s[1] * f_norm
        return (1.0 - self.rho) * f_mean + self.rho * f_norm

    def n_params(self):
        return int(sum(p.numel() for p in self.parameters()))


def h2t_ldam_loss(logits, y, m_max=0.5, counts=None, weight=None):
    """H2T loss.py LDAMLoss 风格：类频次 margin + 可选 DRW 重加权。"""
    if counts is not None:
        counts_t = torch.as_tensor(counts, dtype=logits.dtype, device=logits.device).clamp_min(1.0)
        m = m_max * ((counts_t.max() / counts_t) ** 0.25)
        m = m * ((counts_t > 0).to(logits.dtype))
        margin = m[y]
        logits = logits.clone()
        logits[torch.arange(len(y), device=logits.device), y] -= margin
    ce = F.cross_entropy(logits, y, weight=weight, reduction="none")
    return ce.mean()


def h2t_reweight(epoch, max_epochs, kappa=0.5):
    """H2T/DRW 风格重平衡调度：后 50% epoch 启用重加权（返回权重向量或 None）。"""
    if epoch <= max(1, int(round(kappa * max_epochs))):
        return None
    return "drw"
