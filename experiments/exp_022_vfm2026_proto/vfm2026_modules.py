#!/usr/bin/env python3
"""EXP022 VFM-2026 双创新点纯 CPU 原型（模块化、解耦、可组合）。

模块 1（频率-伪影感知 Token 净化 + 载体正交子空间微调）
  - OrthogonalSubspaceAdapter：参考 SoMA（SVD 次奇异子空间）——冻结 W 的主奇异子空间（Top-k），
    仅在与之正交的次奇异子空间中学习残差 ΔW；提供 merge_weights()（推理期零额外延迟）。
  - FreqArtifactTokenPurifier：参考 LAST-ViT（频域前景选择性聚合）+ Test-Time Registers
    （高范数伪影 token 干预）+ 轻量差分注意力：
      输入 [B,256,D] (16×16 token)，不依赖像素 Sobel：
      (a) token L2 范数离群度软抑制（高范数背景伪影）；
      (b) 16×16 token 网格 2D 频域 低通/高通 能量比门控（抑制缺乏低频空间连贯性的高频底纹/噪声）；
      (c) 差分注意力汇聚（DIFF-style：softmax(s)−λ softmax(s')，λ 可学习）。
模块 2（面向单来源尾类的跨载体风险有界分布校准 + 混淆谱正则）
  - CrossCarrierRiskBoundedCalibrator：参考 RBDR（风险有界协方差重构）——
      仅从当前折 Inner Train 多来源类估计跨载体类内偏移协方差 Σ_shift（禁止访问 Outer），
      对稀缺/单来源尾类沿 Σ_shift 采样跨载体反事实；采样前把指向 Top-K 近形异类中心连线方向的
      方差分量投影压制；推理期零额外参数、零延迟。
  - ConfusionSpectralProtoLoss：参考 CAR（频率加权混淆矩阵谱范数近似正则）+ GPA（超球面几何原型对齐）；
      可微、与 Balanced Softmax 兼容。
所有模块均纯 PyTorch 实现（CPU 可运行，无外部新依赖）。
"""
from __future__ import annotations

import hashlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["OuterGuard", "OrthogonalSubspaceAdapter", "FreqArtifactTokenPurifier",
           "CrossCarrierRiskBoundedCalibrator", "ConfusionSpectralProtoLoss"]


class OuterGuard:
    """真实 OuterGuard：Inner 访问中若出现任何被禁 Outer 测试索引，立即 RuntimeError（并计数）。"""

    def __init__(self, forbidden_ids=None):
        self.forbidden = set(int(x) for x in (forbidden_ids or []))
        self.checked = 0
        self.violations = 0

    def check(self, ids):
        self.checked += 1
        bad = sorted(set(int(x) for x in ids) & self.forbidden)
        if bad:
            self.violations += len(bad)
            raise RuntimeError(f"OUTER GUARD VIOLATION: forbidden ids accessed: {bad[:8]}")
        return True


# =========================================================================== #
# 模块 1a：载体正交子空间微调（SoMA 风格 SVD 次奇异子空间 PEFT）
# =========================================================================== #
class OrthogonalSubspaceAdapter(nn.Module):
    """冻结 W 的主奇异子空间（Top-k），仅在与之正交的次奇异子空间中学习残差 ΔW。

    ΔW = U_sec @ A @ V_sec^T（A ∈ R^{rank×rank}，初始化 0）
    其中 U_sec ⟂ U_top、V_sec ⟂ V_top（SVD 正交基），因此 ΔW 与主奇异子空间严格正交；
    可不引入新的推理延迟：merge_weights() 把 ΔW 合并进冻结权重后，forward 直接用合并权重。
    """

    def __init__(self, linear: nn.Linear, k: int = 8, rank: int = 8, ortho_reg: float = 1e-3,
                 zero_init: bool = True) -> None:
        super().__init__()
        if not isinstance(linear, nn.Linear):
            raise TypeError("OrthogonalSubspaceAdapter 仅包装 nn.Linear")
        W = linear.weight.detach().float().clone()
        out_f, in_f = W.shape
        r = min(out_f, in_f)
        k = max(1, min(int(k), max(1, r - 1)))
        rank = max(1, min(int(rank), max(1, r - k)))
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        self.k, self.rank = int(k), int(rank)
        self.ortho_reg = float(ortho_reg)
        self.register_buffer("W0", W)
        self.register_buffer("U_top", U[:, :k].clone())
        self.register_buffer("S_top", S[:k].clone())
        self.register_buffer("V_top", Vh[:k, :].T.clone())       # in×k
        self.register_buffer("U_sec", U[:, k:k + rank].clone())   # out×rank
        self.register_buffer("V_sec", Vh[k:k + rank, :].T.clone())  # in×rank
        self.A = nn.Parameter(torch.zeros(rank, rank) if zero_init else torch.randn(rank, rank) * 0.01)
        self.register_buffer("bias_buf", linear.bias.detach().clone() if linear.bias is not None else None)
        self.bias = linear.bias if linear.bias is not None else None
        if linear.bias is not None and linear.weight.requires_grad:
            pass
        linear.weight.requires_grad_(False)
        if linear.bias is not None:
            linear.bias.requires_grad_(False)
        self.register_buffer("merged_weight", None)
        self.register_buffer("merged_bias", None)
        self._merged = False

    def delta_weight(self) -> torch.Tensor:
        return (self.U_sec @ self.A) @ self.V_sec.T

    def effective_weight(self) -> torch.Tensor:
        return self.W0 + self.delta_weight()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._merged:
            w = self.merged_weight
            b = self.merged_bias
        else:
            w = self.effective_weight()
            b = self.bias
        return F.linear(x, w, b)

    def orthogonality_loss(self) -> torch.Tensor:
        """正交保持正则：ΔW 在 Top-k 主奇异子空间中的投影能量（按构造≈0）+ 残差 Frobenius 正则。"""
        dW = self.delta_weight()
        leak = (dW @ self.V_top).pow(2).sum() + (self.U_top.T @ dW).pow(2).sum()
        return self.ortho_reg * (dW.pow(2).sum() + leak)

    @torch.no_grad()
    def merge_weights(self) -> torch.Tensor:
        """合并 ΔW 到权重（推理期零额外延迟）；返回合并权重 [out,in]。"""
        wm = self.effective_weight().detach().clone()
        self.merged_weight = wm
        self.merged_bias = (self.bias.detach().clone() if self.bias is not None else None)
        self._merged = True
        return wm

    @torch.no_grad()
    def unmerge(self) -> None:
        self._merged = False
        self.merged_weight = None
        self.merged_bias = None

    def n_trainable(self) -> int:
        return int(self.A.numel())

    def state_sha256(self) -> str:
        """初始化状态 SHA256（SVD 基 + 冻结权重 + A 初值）：用于种子/构建顺序无关的逐字节复现校验。"""
        h = hashlib.sha256()
        for name in ("W0", "U_top", "S_top", "V_top", "U_sec", "V_sec"):
            t = getattr(self, name)
            h.update(name.encode("utf-8"))
            h.update(t.detach().cpu().float().contiguous().numpy().tobytes())
        h.update(b"A")
        h.update(self.A.detach().cpu().float().contiguous().numpy().tobytes())
        if self.bias is not None:
            h.update(b"bias")
            h.update(self.bias.detach().cpu().float().contiguous().numpy().tobytes())
        return h.hexdigest()

    def param_report(self) -> dict:
        return {"k": self.k, "rank": self.rank, "n_trainable_residual": self.n_trainable(),
                "frozen_weight_numel": int(self.W0.numel()), "merged": bool(self._merged),
                "ortho_reg": self.ortho_reg}


# =========================================================================== #
# 模块 1b：频率-伪影感知 Token 净化 + 差分注意力汇聚
# =========================================================================== #
class FreqArtifactTokenPurifier(nn.Module):
    """频率-伪影感知 Token 净化（逐 Token 2D FFT 空间频域分离；彻底废除全图共享标量门控）。

    - X_low = IFFT2(M_low * FFT2(X)).real（低通掩码重构低频分量），X_high = X − X_low；
    - 逐 Token 低频能量比 r_i = ||X_low,i||² / (||X_low,i||² + ||X_high,i||² + eps)；
    - 逐 Token 频域门控 g_i = sigmoid(alpha * (r_i − tau_f))，shape [B,256]（alpha/tau_f 可训练）；
    - 双重生效：X_pur = X_low + g_i.unsqueeze(-1) * X_high；空间池化权重
      w_i = (a_i * n_i * g_i) / (Σ_j a_j n_j g_j + eps)（a_i=差分注意力，n_i=范数离群软门控），
      pooled = Σ_i w_i * X_pur,i；gate_mean = g_i.mean(dim=1)。
    输入 DINOv2 16×16 patch tokens [B,256,D]（不含 CLS），不依赖像素 Sobel。
    """

    def __init__(self, dim: int = 768, grid: int = 16, low_radius: float = 4.0,
                 norm_z0: float = 9.0, norm_tau: float = 1.5,
                 alpha0: float = 20.0, tau_f0: float = 0.3,
                 diff_lambda0: float = 0.5, seed: int = 0) -> None:
        super().__init__()
        self.dim, self.grid = int(dim), int(grid)
        self.low_radius = float(low_radius)
        self.norm_z0, self.norm_tau = float(norm_z0), float(norm_tau)
        self.alpha = nn.Parameter(torch.tensor(float(alpha0)))
        self.tau_f = nn.Parameter(torch.tensor(float(tau_f0)))
        g = torch.Generator(device="cpu"); g.manual_seed(int(seed) * 7919 + 13)
        self.u = nn.Parameter(torch.randn(int(dim), generator=g) * 0.02)
        self.v = nn.Parameter(torch.randn(int(dim), generator=g) * 0.02)
        lam = float(diff_lambda0)
        self.theta_lam = nn.Parameter(torch.tensor(math.log(lam / (1.0 - lam))))
        freqs = torch.fft.fftfreq(self.grid) * self.grid
        fy, fx = torch.meshgrid(freqs, freqs, indexing="ij")
        rad = torch.sqrt(fx * fx + fy * fy)
        low = (rad <= self.low_radius).float()
        self.register_buffer("low_mask", low)
        self.register_buffer("high_mask", 1.0 - low)

    @torch.no_grad()
    def gate_stats(self, tokens: torch.Tensor) -> dict:
        return self._gates(tokens)

    def freq_ratio(self, tokens: torch.Tensor):
        B, N, D = tokens.shape
        g = self.grid
        if N != g * g:
            raise ValueError(f"token 数 {N} != {g*g}（禁 CLS / 禁截断）")
        X = tokens.view(B, g, g, D)
        F = torch.fft.fft2(X, dim=(1, 2))
        low = torch.fft.ifft2(F * self.low_mask.view(1, g, g, 1), dim=(1, 2)).real
        high = X - low
        el = low.pow(2).sum(dim=-1)
        eh = high.pow(2).sum(dim=-1)
        r = el / (el + eh + 1e-8)
        return r.view(B, N), low.view(B, N, D), high.view(B, N, D)

    def _gates(self, tokens: torch.Tensor) -> dict:
        B, N, D = tokens.shape
        g = self.grid
        if N != g * g:
            raise ValueError(f"token 数 {N} != {g*g}（禁 CLS / 禁截断）")
        norm = tokens.norm(dim=-1)
        med = norm.median(dim=1, keepdim=True).values
        mad = (norm - med).abs().median(dim=1, keepdim=True).values.clamp_min(1e-4)
        z = (norm - med) / (1.4826 * mad + 1e-6)
        gate_norm = torch.sigmoid((self.norm_z0 - z) / self.norm_tau)
        r, low, high = self.freq_ratio(tokens)
        g_tok = torch.sigmoid(self.alpha * (r - self.tau_f))     # [B,N] 逐 Token 频域门控
        gate = gate_norm * g_tok
        return {"gate": gate, "gate_norm": gate_norm, "gate_freq": g_tok,
                "low_ratio": r, "X_low": low, "X_high": high}

    def forward(self, tokens: torch.Tensor, return_aux: bool = True):
        B, N, D = tokens.shape
        if D != self.dim:
            raise ValueError(f"dim 不匹配：{D} != {self.dim}")
        gs = self._gates(tokens)
        gate = gs["gate"]
        X_pur = gs["X_low"] + gs["gate_freq"].unsqueeze(-1) * gs["X_high"]
        t_ln = F.layer_norm(tokens, (D,))
        s1 = t_ln @ self.u
        s2 = t_ln @ self.v
        a1 = torch.softmax(s1, dim=-1)
        a2 = torch.softmax(s2, dim=-1)
        lam = torch.sigmoid(self.theta_lam)
        diff = torch.clamp(a1 - lam * a2, min=0.0)
        diff = diff / diff.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        w = diff * gate
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        pooled = (w.unsqueeze(-1) * X_pur).sum(dim=1)
        if not return_aux:
            return pooled
        return pooled, {"gate_mean": gs["gate_freq"].mean(dim=-1),
                        "combined_gate_mean": gate.mean(dim=-1),
                        "gate_norm_mean": gs["gate_norm"].mean(dim=-1),
                        "gate_norm": gs["gate_norm"], "gate_freq": gs["gate_freq"],
                        "low_ratio": gs["low_ratio"], "gate": gate, "attn": w,
                        "lambda": lam.detach(), "n_tokens": int(N)}

    def n_trainable(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


# =========================================================================== #
# 模块 2a：跨载体风险有界分布校准（RBDR 风格，零推理参数）
# =========================================================================== #
class CrossCarrierRiskBoundedCalibrator:
    """仅从 Inner Train 多来源类估计跨载体类内偏移协方差 Σ_shift；对尾类做风险有界反事实增广。

    风险有界：在采样前先把 Σ_shift 沿「指向 Top-K 最高余弦相似度异类中心连线方向」的方差分量
    投影压制：Σ' = (I − P) Σ_shift (I − P)^T，P 为这些方向张成子空间的正交投影。
    推理期完全零参数、零延迟：__call__(x) 恒等。
    """

    def __init__(self, top_k: int = 3, shrink: float = 0.1, eps: float = 1e-6,
                 forbidden_ids=None, guard=None) -> None:
        self.top_k = int(top_k)
        self.shrink = float(shrink)
        self.eps = float(eps)
        self.forbidden_ids = set(int(x) for x in (forbidden_ids or []))
        self.outer_guard = guard if guard is not None else (
            OuterGuard(self.forbidden_ids) if self.forbidden_ids else OuterGuard(set()))
        self.centroids = None
        self.class_sources = None
        self.sigma_shift = None
        self.suppressed_sigma = {}
        self.suppress_info = {}
        self.meta = {}

    # ---------- guard ----------
    def _guard(self, ids) -> None:
        self.outer_guard.check(ids)

    @staticmethod
    def _l2(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)

    # ---------- fit（仅 Inner Train） ----------
    def fit(self, features: torch.Tensor, labels: torch.Tensor, sources, sample_ids,
            forbidden_ids=None, guard=None, fold=None, round=None) -> dict:
        """仅当前折/当前轮 Inner Train：guard 越权即报错；meta 记录作用域 fold/round。"""
        if guard is not None:
            self.outer_guard = guard
        if forbidden_ids is not None:
            self.forbidden_ids = set(int(x) for x in forbidden_ids)
            self.outer_guard = OuterGuard(self.forbidden_ids)
        self._guard(sample_ids)
        feats = torch.as_tensor(features).detach().float()
        y = torch.as_tensor(labels).detach().long()
        src = [str(s) for s in sources]
        N, D = feats.shape
        classes = sorted(set(int(c) for c in y.tolist()))
        centroids = {}
        src_mus = {}
        class_sources = {}
        for c in classes:
            m = (y == c)
            centroids[c] = feats[m].mean(dim=0)
            ss = sorted(set(src[i] for i in torch.nonzero(m, as_tuple=False).view(-1).tolist()))
            class_sources[c] = ss
            per = {}
            for s in ss:
                idx = [i for i in torch.nonzero(m, as_tuple=False).view(-1).tolist() if src[i] == s]
                per[s] = feats[idx].mean(dim=0)
            src_mus[c] = per
        # Σ_shift: 多来源类内 跨载体 质心差 的外积均值
        acc = torch.zeros(D, D); cnt = 0
        for c in classes:
            ss = sorted(src_mus[c].keys())
            for i in range(len(ss)):
                for j in range(i + 1, len(ss)):
                    d = src_mus[c][ss[i]] - src_mus[c][ss[j]]
                    acc += torch.outer(d, d); cnt += 1
        sigma = acc / max(cnt, 1) if cnt > 0 else torch.eye(D) * 0.01
        tr = float(torch.trace(sigma)) / D
        sigma = sigma + self.shrink * max(tr, 1e-6) * torch.eye(D)
        self.centroids = centroids
        self.class_sources = class_sources
        self.sigma_shift = sigma
        self.suppressed_sigma = {}
        self.suppress_info = {}
        self.meta = {"n_samples": int(N), "n_classes": len(classes),
                     "n_multi_source_pairs": int(cnt), "dim": int(D),
                     "scope_fold": fold, "scope_round": round,
                     "outer_guard_checked": int(self.outer_guard.checked),
                     "outer_guard_forbidden_n": len(self.outer_guard.forbidden),
                     "scope_note": "Inner Train only (当前折/当前轮)；startive: no global cross-fold scan"}
        return self.meta

    # ---------- 风险有界：压制近形异类方向方差 ----------
    def _suppressed_for(self, class_id: int, feat_dim: int | None = None) -> torch.Tensor:
        if class_id in self.suppressed_sigma:
            return self.suppressed_sigma[class_id]
        if self.sigma_shift is None:
            raise RuntimeError("calibrator 未 fit")
        D = self.sigma_shift.shape[0]
        mu = self.centroids[class_id]
        others = [c for c in self.centroids if c != class_id]
        sims = []
        for c in others:
            sim = float(F.cosine_similarity(mu.unsqueeze(0), self.centroids[c].unsqueeze(0))[0])
            sims.append((sim, c))
        sims.sort(reverse=True)
        top = [c for _, c in sims[:self.top_k]] if self.top_k > 0 else []
        if top:
            dirs = []
            for c in top:
                v = self.centroids[c] - mu
                nv = float(v.norm())
                if nv > 1e-8:
                    dirs.append(v / nv)
            if dirs:
                S = torch.stack(dirs, dim=0)                     # K×D
                # 正交投影 P = S^T (S S^T + eps I)^{-1} S
                gram = S @ S.T + 1e-6 * torch.eye(S.shape[0])
                P = S.T @ torch.linalg.solve(gram, S)
                I = torch.eye(D)
                Q = I - P
                sig = Q @ self.sigma_shift @ Q.T
            else:
                sig = self.sigma_shift.clone()
        else:
            sig = self.sigma_shift.clone()
        sig = 0.5 * (sig + sig.T)
        self.suppressed_sigma[class_id] = sig
        self.suppress_info[class_id] = {"top_k_neighbors": [int(c) for c in top],
                                        "top_k_cos": [round(s, 4) for s, _ in sims[:self.top_k]]}
        return sig

    def variance_along(self, class_id: int, direction: torch.Tensor) -> dict:
        """诊断：沿 direction 的方差（原 Σ 与压制后 Σ'）。"""
        d = self._l2(torch.as_tensor(direction).float().view(1, -1)).view(-1)
        if self.sigma_shift is None:
            raise RuntimeError("calibrator 未 fit")
        orig = float(d @ self.sigma_shift @ d)
        sig = self._suppressed_for(class_id)
        try:
            sup = float(d @ sig @ d)
        except Exception:                                         # noqa: BLE001
            sup = float(d @ sig @ d)
        return {"orig": orig, "suppressed": sup}

    # ---------- 采样跨载体反事实 ----------
    def sample_counterfactual(self, class_id: int, n: int = 4, seed: int = 0) -> dict:
        if self.sigma_shift is None:
            raise RuntimeError("calibrator 未 fit")
        sig = self._suppressed_for(class_id)
        # 对称正定化
        evals, evecs = torch.linalg.eigh(sig)
        evals = evals.clamp_min(self.eps)
        L = evecs @ torch.diag(torch.sqrt(evals))
        g = torch.Generator(device="cpu"); g.manual_seed(int(seed) * 1009 + int(class_id))
        z = torch.randn(int(n), sig.shape[0], generator=g)
        eps = z @ L.T
        mu = self.centroids[class_id]
        feats = mu.unsqueeze(0) + eps
        return {"class_id": int(class_id), "features": feats,
                "sources_present": list(self.class_sources.get(int(class_id), [])),
                "single_source": len(self.class_sources.get(int(class_id), [])) <= 1,
                "top_k_neighbors": self.suppress_info.get(class_id, {}).get("top_k_neighbors", []),
                "n": int(n), "zero_inference_params": True}

    def fit_and_expand(self, features, labels, sources, sample_ids, tail_classes,
                       n_per_class: int = 4, seed: int = 0, forbidden_ids=None,
                       guard=None, fold=None, round=None) -> dict:
        meta = self.fit(features, labels, sources, sample_ids, forbidden_ids=forbidden_ids,
                        guard=guard, fold=fold, round=round)
        out = {}
        for c in sorted(set(int(x) for x in tail_classes)):
            out[c] = self.sample_counterfactual(c, n=n_per_class, seed=seed)
        return {"meta": meta, "expanded": out}

    # ---------- 推理期：零参数、零延迟 ----------
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def calibrate_inference(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def n_inference_params(self) -> int:
        return 0


# =========================================================================== #
# 模块 2b：混淆谱正则 + 超球面几何原型对齐（与 Balanced Softmax 兼容）
# =========================================================================== #
class ConfusionSpectralProtoLoss(nn.Module):
    """类条件错误混淆矩阵谱正则 + 超球面几何原型对齐（与 Balanced Softmax 兼容）。

    - 按批内真实类聚合预测概率均值 → 类条件软混淆矩阵 C_bar [C,C]（未出现类行置 0）；
    - 错误混淆矩阵 E = C_bar * (1 − I)（严格清零对角线）；
    - class_freq（当前折 Inner Train 类别频次，必需）反频次行加权：
      w_c = (freq_c + eps)^(-gamma)，批内出现类上归一化均值为 1；E_w = diag(w) @ E；
    - 平滑谱范数：幂迭代（更新步 detach）估计主右奇异向量 v，保留 E_w @ v 对 E_w 梯度，
      spec_loss = sqrt(||E_w v||_2^2 + 1e-8) − 1e-4（E_w == 0 时前向=0、梯度有限无 NaN）；
    - 原型对齐：z=normalize(features)、p=normalize(prototypes)，L_align=CE(z p^T/τ, y)，
      L_sphere = mean(offdiag(p p^T)^2)。
    """

    def __init__(self, n_cls: int, dim: int = 128, tau: float = 0.1,
                 conf_w: float = 0.1, align_w: float = 1.0, sphere_w: float = 0.1,
                 freq_power: float = 0.5, n_power_iter: int = 5, eps: float = 1e-8,
                 seed: int = 0) -> None:
        super().__init__()
        self.n_cls, self.dim = int(n_cls), int(dim)
        self.tau, self.conf_w, self.align_w, self.sphere_w = float(tau), float(conf_w), float(align_w), float(sphere_w)
        self.freq_power, self.n_power_iter, self.eps = float(freq_power), int(n_power_iter), float(eps)
        g = torch.Generator(device="cpu"); g.manual_seed(int(seed) * 7919 + 17)
        self.prototypes = nn.Parameter(torch.randn(self.n_cls, self.dim, generator=g) * 0.02)

    def spectral_norm_smooth(self, Ew: torch.Tensor) -> torch.Tensor:
        C = int(Ew.shape[0])
        v = torch.ones(C, dtype=Ew.dtype, device=Ew.device) / math.sqrt(float(max(C, 1)))
        for _ in range(max(1, self.n_power_iter)):
            u = Ew @ v
            u = u / u.norm().clamp_min(self.eps)
            u = u.detach()
            v = Ew.T @ u
            v = v / v.norm().clamp_min(self.eps)
            v = v.detach()
        Ev = Ew @ v
        return torch.sqrt(Ev.pow(2).sum() + 1e-8) - 1e-4

    def forward(self, logits: torch.Tensor, features: torch.Tensor, labels: torch.Tensor,
                class_freq: torch.Tensor) -> dict:
        if class_freq is None:
            raise ValueError("ConfusionSpectralProtoLoss 需要显式传入当前折 Inner Train 的 class_freq")
        B, C = int(logits.shape[0]), int(logits.shape[1])
        P = torch.softmax(logits, dim=-1)
        lab = labels.long()
        rows = sorted(set(int(v) for v in lab.detach().cpu().tolist()))
        E = torch.zeros(C, C, dtype=P.dtype, device=P.device)
        for c in rows:
            m = (lab == c)
            row = P[m].mean(dim=0).clone()
            row[c] = 0.0
            E[c] = row
        cf = torch.as_tensor(class_freq, dtype=P.dtype, device=P.device).clamp_min(0.0)
        w = (cf + self.eps).pow(-self.freq_power)
        wr = w[rows]
        wr = wr / wr.mean().clamp_min(self.eps)
        Ew = torch.zeros_like(E)
        Ew[rows] = wr.unsqueeze(1) * E[rows]
        spec_loss = self.spectral_norm_smooth(Ew)
        z = F.normalize(features, dim=-1)
        p = F.normalize(self.prototypes, dim=-1)
        proto_logits = z @ p.T / self.tau
        L_align = F.cross_entropy(proto_logits, lab)
        sim = p @ p.T
        off = sim - torch.diag(torch.diagonal(sim))
        L_sphere = off.pow(2).mean()
        loss = self.conf_w * spec_loss + self.align_w * L_align + self.sphere_w * L_sphere
        return {"loss": loss, "spec_loss": spec_loss, "conf_spec": spec_loss,
                "align": L_align, "sphere": L_sphere, "proto_logits": proto_logits}

    def n_trainable(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))
