#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_016：四类机制模块的最小忠实适配（全部以 128×16×16 为工作空间，768↔128 投影，α=0 恒等启动）。

210 GAM  : 支持条件仿射调制（Query 被候选类支持原型调制）——**双输入、候选条件**
216 SMMM : 结构感知多尺度掩码（Query=encoder, Support 原型=decoder）——**双输入**
220 DIFF : 动态交互前馈（PixelShuffle + 5×5 DW + 空洞 3×3 DW + 动态门控 + 特征分解）——单输入
235 BIM  : 仿脑高阶交互（local 3×3 / context 9×9 + 通道相似度 + 一/二/三阶交互）——单输入
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------- 210 GAM ----------------
class GeometricAffineModulation(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.global_descriptor = nn.AdaptiveAvgPool2d(1)
        self.affine_predictor = nn.Sequential(nn.Conv2d(c, c, 1), nn.ReLU(inplace=True), nn.Conv2d(c, 2 * c, 1))

    def forward(self, target_feat, reference_feat):
        desc = self.global_descriptor(reference_feat)
        params = self.affine_predictor(desc)
        scale, shift = torch.chunk(params, 2, dim=1)
        return target_feat * (1.0 + scale) + shift


# ---------------- 216 SMMM ----------------
class _BasicConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, padding=0, dilation=1, groups=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation,
                              groups=groups, bias=False)
        self.bn = nn.GroupNorm(max(1, out_ch // 8), out_ch)
        self.act = act

    def forward(self, x):
        x = self.bn(self.conv(x))
        return F.gelu(x) if self.act else x


class _MultiScaleExtractor(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.b3 = _BasicConv(ch, ch, 3, padding=1, groups=ch)
        self.b5 = _BasicConv(ch, ch, 5, padding=2, groups=ch)
        self.b7 = _BasicConv(ch, ch, 7, padding=3, groups=ch)
        self.fuse = nn.Conv2d(ch * 3, ch, 1, bias=False)

    def forward(self, x):
        return F.gelu(self.fuse(torch.cat([self.b3(x), self.b5(x), self.b7(x)], 1)))


class _MaskLayer(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.k1 = nn.Conv2d(ch, ch, 1, groups=ch)
        self.k3 = nn.Conv2d(ch, ch, 3, padding=1, groups=ch)
        self.k5 = nn.Conv2d(ch, ch, 5, padding=2, groups=ch)

    def forward(self, x):
        mask = torch.softmax(self.k1(x) + self.k3(x) + self.k5(x), dim=1)
        return x * mask


class SMMM(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.enc_proj = nn.Conv2d(ch, ch, 1, bias=False)
        self.dec_proj = nn.Conv2d(ch, ch, 1, bias=False)
        self.ms = _MultiScaleExtractor(ch)
        self.mask = _MaskLayer(ch)
        self.fuse = nn.Conv2d(ch, ch, 3, padding=2, dilation=2, bias=False)
        self.norm = nn.GroupNorm(max(1, ch // 8), ch)
        self.out = nn.Conv2d(ch, ch, 1, bias=False)

    def forward(self, encoder_feature, decoder_feature):
        e = self.ms(self.enc_proj(encoder_feature))
        d = self.ms(self.dec_proj(decoder_feature))
        m = self.mask(e) + self.mask(d)
        y = self.out(F.gelu(self.norm(self.fuse(m))))
        return y


# ---------------- 220 DIFF ----------------
class DynamicInteractionFFN(nn.Module):
    def __init__(self, c: int, r: int = 2):
        super().__init__()
        self.r = r
        ce = c * r * r
        self.inp = nn.Conv2d(c, ce, 1, bias=False)
        self.shuffle = nn.PixelShuffle(r)
        half = c // 2                      # PixelShuffle 后通道回到 c，再对半分
        self.local = nn.Conv2d(half, half, 5, padding=2, groups=half, bias=False)
        self.ctx = nn.Conv2d(half, half, 3, padding=2, dilation=2, groups=half, bias=False)
        self.decomp = nn.Conv2d(half, half, 1, bias=False)
        self.res_scale = nn.Parameter(torch.zeros(1))
        self.unshuffle = nn.PixelUnshuffle(r)
        self.outp = nn.Conv2d(half * r * r, c, 1, bias=False)

    def forward(self, x):
        h = self.inp(x)
        h = self.shuffle(h)                       # H*r, W*r
        local, ctx = h.chunk(2, dim=1)
        local = self.local(local)
        ctx = self.ctx(ctx)
        g = F.mish(ctx) * local
        resp = F.gelu(self.decomp(g))
        g = g + self.res_scale * (g - resp)
        y = self.outp(self.unshuffle(g))
        return y


# ---------------- 235 BIM ----------------
class BrainInspiredModule(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        hid = int(1.2 * 2 * ch)
        self.local_proj = nn.Conv2d(ch, ch, 1)
        self.local_dw = nn.Conv2d(ch, ch, 3, padding=1, groups=ch)
        self.ctx_proj = nn.Conv2d(ch, ch, 1)
        self.ctx_dw = nn.Conv2d(ch, ch, 9, padding=4, groups=ch)
        self.sim_mlp = nn.Sequential(nn.Linear(2 * ch, hid), nn.LeakyReLU(inplace=True), nn.Linear(hid, 1))
        self.ho_dw1 = nn.Conv2d(ch, ch, 3, padding=1, groups=ch)
        self.ho_dw2 = nn.Conv2d(ch, ch, 3, padding=1, groups=ch)
        self.out = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        local = self.local_dw(self.local_proj(x))
        ctx = self.ctx_dw(self.ctx_proj(x))
        ms = torch.cat([local, ctx], 1)                       # B,2C,H,W
        flat = ms.view(B, 2 * C, -1)
        norm = F.normalize(flat, p=2, dim=-1)
        sim = torch.bmm(norm, norm.transpose(1, 2))           # B,2C,2C
        att = torch.sigmoid(self.sim_mlp(sim)).view(B, 2 * C, 1, 1)
        la, ca = torch.split(att, C, dim=1)
        wl, wc = local * la, ctx * ca
        f1 = wl * wc
        f2 = self.ho_dw1(f1) * wc
        f3 = self.ho_dw2(f2) * wl
        return self.out(f3)


# ---------------- 统一封装 ----------------
class ModuleEnhancer(nn.Module):
    """把上述模块包装成 patch 级增强：768 → 128 → 模块 → 128 → 768，α·(Δ) 残差（α=0 恒等）。

    dual=True 的模块（GAM/SMMM）需要候选类支持原型作为 reference。
    """

    def __init__(self, kind: str, d_in: int = 768, c: int = 128, alpha_init: float = 0.0):
        super().__init__()
        self.kind = kind
        self.proj_in = nn.Sequential(nn.Conv2d(d_in, c, 1, bias=False), nn.GroupNorm(max(1, c // 8), c), nn.GELU())
        self.dual = kind in ("gam", "smmm")
        if kind == "gam":
            self.mod = GeometricAffineModulation(c)
        elif kind == "smmm":
            self.mod = SMMM(c)
        elif kind == "diff":
            self.mod = DynamicInteractionFFN(c)
        elif kind == "bim":
            self.mod = BrainInspiredModule(c)
        elif kind == "none":
            self.mod = None   # 参数量匹配对照：只有 768→128→768 适配，无机制模块
        else:
            raise SystemExit(kind)
        self.norm = nn.GroupNorm(max(1, c // 8), c)
        self.proj_out = nn.Conv2d(c, d_in, 1, bias=False)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

    def forward(self, patches: torch.Tensor, ref_patches: torch.Tensor | None = None):
        """patches: (B,256,768) query；ref_patches: (B,256,768) 该候选类的支持原型（dual 模块必需）。"""
        B = patches.shape[0]
        x = patches.transpose(1, 2).reshape(B, -1, 16, 16)
        f = self.proj_in(x)
        if self.dual:
            assert ref_patches is not None
            r = self.proj_in(ref_patches.transpose(1, 2).reshape(B, -1, 16, 16))
            y = self.mod(f, r)
        elif self.mod is None:
            y = f
        else:
            y = self.mod(f)
        y = F.gelu(self.norm(y) + f)
        out = self.proj_out(y).flatten(2).transpose(1, 2)
        return patches + self.alpha * out, out


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2, 256, 768)
    ref = torch.randn(2, 256, 768)
    for kind in ("gam", "smmm", "diff", "bim"):
        m = ModuleEnhancer(kind)
        y0, _ = m(x, ref)
        ident = float((y0 - x).abs().max())
        with torch.no_grad():
            m.alpha.fill_(1.0)
        y1, _ = m(x, ref)
        ok = bool(torch.isfinite(y1).all())
        print(f"{kind:5s} params={count_params(m):>7d} identity_err={ident:.2e} "
              f"alpha1_delta={float((y1 - x).abs().max()):.3f} finite={ok} shape={tuple(y1.shape)}")
