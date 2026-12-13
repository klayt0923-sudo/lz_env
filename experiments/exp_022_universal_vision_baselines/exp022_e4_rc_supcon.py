"""EXP022 E4 · **RC-SupCon**（Reliability-Calibrated SupCon，双层可靠性归一化）—— 冻结数学 v1.0。

本模块**只新增**损失实现，**绝不修改** `exp022_optionb_runner.l_supcon()`（Option B 冻结件）。

## 动机：常量退化的"对齐偏差"

SupCon 的标准形式对**所有**合法 Anchor 取等权平均：

    L = (1/|A|) Σ_{i∈A} ( − Σ_{p∈P(i)} (1/|P(i)|) log softmax_{P∪N}(sim_{ip}) )

在跨载体（source-LOCO）场景里这有一个结构性偏差：Anchor 的**结构支撑度**并不相同——
一个 Anchor 若其 patch 上的边缘证据稀疏/孤立（φ 小、甚至 φ≈m），它的正样本对在像素层
几乎没有共享证据，属于"弱对齐"；但等权平均会把它与强对齐 Anchor 等量计入，使梯度被
大量弱对齐样本摊薄。反之，完全按可靠性硬筛会引入选择偏差（只留"好样本"）。

**RC-SupCon** 用**双层**（Anchor 层 κ + 正样本层 π）软归一化替代等权平均，且可靠性
**只作为权重、不参与梯度**（stop-grad），因此不改变对齐目标的几何，只重分配其权重。

## 可靠性代理（Structure-Support Reliability Proxy）

    q_i   = Σ_j w_ij · (φ_j − η_j) = Σ_j w_ij · min(φ_j, m_j)          ∈ [0, 1)
    ρ_i   = ε_q + (1 − ε_q) · sg(q_i),        sg = stop-gradient, ε_q = 0.1

* `w = Softmax(r/τ_p)` 为 PSRG 汇聚权重，`φ` 为像素边缘先验、`η` 为孤立惩罚；
* `φ_j − η_j = min(φ_j, m_j)`（恒等式）：孤立单元（`φ>m`）只保留局部支撑 `m`，
  非孤立单元保留 `φ` 本身——因此 `q` 度量的是"**有局部结构支撑的边缘证据**总量"；
* `q ∈ [0,1)` 且有限（`φ < 1`、`Σw = 1`、各项非负）；`ρ > 0` 恒成立；
* `q` 仅取 **Stream B**（`q_b = q[na:]`）；Stream A 的 BS 主损失不变。

## 双层归一化

    π_ip = sqrt(ρ_p) / Σ_{k∈P(i)} sqrt(ρ_k)                     # 正样本层（低 ρ 正样本降权）
    κ_i  = ρ_i / Σ_{j∈A} ρ_j                                     # Anchor 层（低 ρ Anchor 降权）
    L_rc = Σ_{i∈A} κ_i · ( − Σ_{p∈P(i)} π_ip · log softmax_{P∪N}(sim_ip) )

冻结掩码（与 `l_supcon` 完全一致，**同 Group 永远排除**）：

    pos = (y_i == y_j) & (g_i != g_j) & (i != j)
    neg = (y_i != y_j) & (g_i != g_j) & (i != j)
    valid = pos | neg

* 无合法正样本的 Anchor 贡献 **可微 0**（`κ_i = 0`，返回 `Σ 0`，仍可反传）；
* `anchor_weight=False` / `positive_weight=False` 可分别退化为等权（消融用）；
* 常量 `q` 时 `ρ` 恒定 ⇒ `π` 与 `κ` 退化为均匀 ⇒ **与冻结 `OB.l_supcon()` 等价**。

## 诊断

返回 `(loss, diag)`，diag 含：有效 Anchor 数、正/负对数、`ESS_anchor` 与 `ESS_anchor/|A|`、
以及 `q / ρ / κ / π` 的分布统计与 `no_pos_batch` 标记（全部为有限 float，可安全
`json.dumps(..., allow_nan=False)`）。
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

RC_VERSION = "exp022_e4_rc_supcon_v1.0"
RC_LOCK = {"temperature": 0.07, "eps_q": 0.1, "anchor_weight": True, "positive_weight": True}


def structure_support_reliability(attn: torch.Tensor, phi: torch.Tensor,
                                  eta: torch.Tensor) -> torch.Tensor:
    """`q = Σ_j w_j (φ_j − η_j)`（= `Σ_j w_j min(φ_j, m_j)`），返回 `[B]`。"""
    if attn.shape != phi.shape or phi.shape != eta.shape:
        raise ValueError(f"attn/phi/eta 形状不一致：{tuple(attn.shape)} "
                         f"{tuple(phi.shape)} {tuple(eta.shape)}")
    q = (attn * (phi - eta)).sum(dim=-1)
    # 数值净化：只有非负项参与求和，理论范围 [0,1)；clamp 只吸收浮点误差
    return q.clamp(min=0.0, max=1.0 - 1e-7)


def _stats(x: torch.Tensor) -> dict:
    if x.numel() == 0:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
    xf = x.detach().float()
    return {"min": float(xf.min()), "max": float(xf.max()),
            "mean": float(xf.mean()), "std": float(xf.std(unbiased=False))}


def rc_supcon(z: torch.Tensor, y: torch.Tensor, g: torch.Tensor, q: torch.Tensor, *,
              temperature: float = 0.07, eps_q: float = 0.1,
              anchor_weight: bool = True, positive_weight: bool = True) -> tuple:
    """双层可靠性归一化的 SupCon。返回 `(loss, diag)`；无合法正样本 ⇒ 可微 0。"""
    if z.dim() != 2:
        raise ValueError(f"z 需为 [B,D]，实得 {tuple(z.shape)}")
    n = int(z.shape[0])
    z = z.float()
    y = y.reshape(-1)
    g = g.reshape(-1)
    qv = q.reshape(-1).float()
    if y.numel() != n or g.numel() != n or qv.numel() != n:
        raise ValueError(f"批次不一致：z={n} y={y.numel()} g={g.numel()} q={qv.numel()}")
    if not (0.0 <= float(eps_q) < 1.0):
        raise ValueError(f"eps_q 必须 ∈ [0,1)：{eps_q}")
    same_y = y[:, None] == y[None, :]
    same_g = g[:, None] == g[None, :]
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    pos = same_y & (~same_g) & (~eye)
    neg = (~same_y) & (~same_g) & (~eye)
    valid = pos | neg
    # ---- 可靠性：仅在权重里出现，且**永远 stop-grad** ----
    rho = float(eps_q) + (1.0 - float(eps_q)) * qv.detach().clamp(0.0, 1.0)      # [n]
    sim = (z @ z.t()) / float(temperature)
    logp = F.log_softmax(sim.masked_fill(~valid, -1e4), dim=-1)
    n_pos = pos.sum(1)
    has_pos = n_pos > 0
    # ---- 正样本层 π_ip = sqrt(ρ_p) / Σ_{k∈P(i)} sqrt(ρ_k) ----
    sq = torch.sqrt(rho)
    if positive_weight:
        pnum = pos.float() * sq.unsqueeze(0)                       # [n,n]
        pden = pnum.sum(1).clamp_min(1e-12)                        # Σ_{k∈P(i)} sqrt(ρ_k)
        pi = pnum / pden.unsqueeze(1)
    else:
        pi = pos.float() / n_pos.clamp_min(1).unsqueeze(1)
    li = -(pi * logp).sum(1)                                       # 每 Anchor 的对齐损失 ℓ_i
    # ---- Anchor 层 κ_i = ρ_i / Σ_{j∈A} ρ_j ----
    hp = has_pos.float()
    if anchor_weight:
        kappa_raw = rho * hp
    else:
        kappa_raw = hp.clone()
    k_sum = kappa_raw.sum()
    if float(k_sum) > 0.0:
        kappa = kappa_raw / k_sum
    else:                                                          # 无合法正样本：可微 0
        kappa = kappa_raw * 0.0
    loss = (kappa * li).sum()
    with torch.no_grad():
        k_valid = kappa_raw[has_pos]
        rho_valid = rho[has_pos]
        ess = (float((k_valid.sum() ** 2) / (k_valid ** 2).sum())
               if int(has_pos.sum()) > 0 and float((k_valid ** 2).sum()) > 0 else 0.0)
        n_anchor = int(has_pos.sum())
        pi_valid = pi[has_pos] if n_anchor else pi[:0]
        ks = _stats(kappa[has_pos])
        diag = {"rc_version": RC_VERSION, "temperature": float(temperature),
                "eps_q": float(eps_q), "anchor_weight": bool(anchor_weight),
                "positive_weight": bool(positive_weight),
                "n_anchors": int(n), "n_valid_anchors": n_anchor,
                "valid_anchor_ratio": round(float(hp.mean()), 6) if n else 0.0,
                "n_pos_pairs": int(pos.sum()), "n_neg_pairs": int(neg.sum()),
                "n_pos_per_anchor_mean": round(float(n_pos.float().mean()), 6) if n else 0.0,
                "ess_anchor": round(ess, 6),
                "ess_anchor_ratio": round(ess / max(n_anchor, 1), 6),
                "kappa": {"min": round(ks["min"], 8), "max": round(ks["max"], 8),
                          "mean": round(ks["mean"], 8), "std": round(ks["std"], 8)},
                "kappa_max_min_ratio": round(ks["max"] / ks["min"], 6) if ks["min"] > 0 else None,
                "rho": {k: round(v, 8) for k, v in _stats(rho_valid).items()},
                "q": {k: round(v, 8) for k, v in _stats(qv.detach()[has_pos]).items()},
                "pi": {k: round(v, 8) for k, v in
                       _stats(pi_valid[pi_valid > 0] if pi_valid.numel() else pi_valid).items()},
                "no_pos_batch": 0.0 if n_anchor else 1.0,
                "loss": round(float(loss.detach()), 8),
                "stop_grad_on_reliability": True,
                "same_group_excluded": True}
    return loss, diag
