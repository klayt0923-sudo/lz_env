"""EXP022 E4 · PSRG / SimpleAttn / Edge-only 汇聚头（**冻结数学**，纯 CPU 可测）。

本模块只实现 spec `EXP022_E4_PSRG_SPEC_v1.0.md` 锁定的数学，不含调度/事务/IO：

## 像素先验（输入 = 同次增强后、Normalize 前的 `[0,1]` 图像，**不消耗额外 RNG**）

    gray  = mean_c x01[b, c]                                  # [B, 224, 224]
    Gx,Gy = conv2d(reflect_pad(gray,1), Sobel_x/8), (…, Sobel_y/8)
    E_i   = sqrt( (1/196) Σ_{p∈patch_i}(Gx²+Gy²) + ε² ) − ε     # 16×16 = 256 patch，每 patch 14×14=196 像素
    φ_i   = E_i / (E_i + Ē + ε),      Ē = mean_i E_i
    m_i   = (Σ_{j∈N8_valid(i)} φ_j) / |N8_valid(i)|             # 16×16 网格，边界只算有效邻居（非周期）
    η_i   = max(0, φ_i − m_i)

## 语义显著性与打分

    ψ_i = uᵀ LN₀(h_i),  u ∈ R^768 ~ N(0, 0.01²),  LN₀ 无仿射
    PSRG        : r_i = ψ_i + a·φ_i − c·η_i,  a = softplus(θ_a), c = softplus(θ_c)   # a₀=1.0, c₀=0.5
    SimpleAttn  : r_i = ψ_i
    Edge-only   : r_i = a·φ_i
    h_out = (1−α)·mean_i(h_i) + α·Σ_i Softmax(r/τ_p)_i · h_i,   α = sigmoid(θ_α)      # α₀=0.1, τ_p=1.0

## 新增参数量（严格）

    Mean = 0 · SimpleAttn = 768+1 = 769 · PSRG = 768+2+1 = 771 · Edge-only = 1+1 = 2

Mean 基线**禁用 CLS**：只对 patch token 取均值（`assert` token 数 == grid²，绝不读取 CLS）。
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np                                                # noqa: E402
import torch                                                      # noqa: E402
import torch.nn.functional as F                                    # noqa: E402

import exp022_runner as R                                          # noqa: E402
import exp022_pixel_augment as PA                                  # noqa: E402
import exp022_optionb_runner as OB                                 # noqa: E402

SPEC_VERSION = "exp022_e4_psrg_v1.0"
DIM = 768
GRID = 16
PATCH = 14
N_TOKENS = GRID * GRID                    # 256 = 16×16（**禁 CLS**）
PATCH_PIXELS = PATCH * PATCH              # 196 = 每 patch 像素数（E 的分母）
IMG = GRID * PATCH                        # 224
EPS_PRIOR = 1e-6
POOL_MODES = ("mean", "simple", "psrg", "edge")
# 臂 → (汇聚模式, Stream B 辅助损失)
# `rc_supcon` = 双层可靠性归一化 SupCon（exp022_e4_rc_supcon.py；**不改** OB.l_supcon）
ARM_SPECS = {"e4_attn_ce": ("simple", "ce"),
             "e4_attn_supcon": ("simple", "supcon"),
             "e4_psrg_ce": ("psrg", "ce"),
             "e4_psrg_supcon": ("psrg", "supcon"),
             "e4_psrg_rc_supcon": ("psrg", "rc_supcon"),
             "e4_edge_supcon": ("edge", "supcon")}
E4_ARMS = tuple(ARM_SPECS)
POOL_LOCK = {"tau_p": 1.0, "a0": 1.0, "c0": 0.5, "alpha0": 0.1,
             "eps": EPS_PRIOR, "grid": GRID, "patch": PATCH, "u_init_std": 0.01}
# 各模式**新增参数量**（锁定值，测试逐项精确核对）
POOL_PARAM_COUNTS = {"mean": 0, "simple": 769, "psrg": 771, "edge": 2}

_SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                        dtype=torch.float32) / 8.0
_SOBEL_Y = _SOBEL_X.t().contiguous()


def _kernels(dev):
    return (_SOBEL_X.to(dev).view(1, 1, 3, 3), _SOBEL_Y.to(dev).view(1, 1, 3, 3))


def gray_from_x01(x01: torch.Tensor) -> torch.Tensor:
    """三通道取均值构造灰度图（**不消耗 RNG**）；输入必须是 Normalize 前的 `[0,1]`。"""
    if x01.dim() != 4 or int(x01.shape[1]) != 3:
        raise ValueError(f"像素先验要求 [B,3,H,W]，实得 {tuple(x01.shape)}")
    return x01.mean(dim=1, keepdim=True)


def gradient_energy_map(gray: torch.Tensor, *, patch: int = PATCH, grid: int = GRID,
                        eps: float = EPS_PRIOR) -> torch.Tensor:
    """Sobel/8 + reflect pad → 每 patch 梯度能量 E（`sqrt(mean+ε²)−ε`）。"""
    B, C, H, W = gray.shape
    if C != 1 or H != grid * patch or W != grid * patch:
        raise ValueError(f"灰度图尺寸非法：{tuple(gray.shape)}（期望 1×{grid*patch}×{grid*patch}）")
    kx, ky = _kernels(gray.device)
    pad = F.pad(gray, (1, 1, 1, 1), mode="reflect")
    gx = F.conv2d(pad, kx.to(gray.dtype))
    gy = F.conv2d(pad, ky.to(gray.dtype))
    e2 = gx * gx + gy * gy
    e2 = e2.view(B, 1, grid, patch, grid, patch).mean(dim=(3, 5))       # 每 patch 196 像素
    return torch.sqrt(e2 + eps * eps) - eps                              # [B,1,grid,grid]


def phi_from_energy(E: torch.Tensor, *, eps: float = EPS_PRIOR) -> torch.Tensor:
    """φ_i = E_i / (E_i + Ē + ε)，返回 [B, grid²]。"""
    B = int(E.shape[0])
    flat = E.reshape(B, 1, -1)
    ebar = flat.mean(dim=2, keepdim=True)
    return (flat / (flat + ebar + eps)).reshape(B, -1)


def isolation_from_phi(phi: torch.Tensor, *, grid: int = GRID) -> tuple:
    """η = max(0, φ − m)；m 为 16×16 网格上**有效** 8 邻域均值（非周期）。"""
    B = int(phi.shape[0])
    p = phi.view(B, 1, grid, grid)
    ones = torch.ones(1, 1, 3, 3, device=phi.device, dtype=phi.dtype)
    cnt = F.conv2d(torch.ones_like(p), ones, padding=1)                  # 含自身的有效单元数
    tot = F.conv2d(p, ones, padding=1)                                   # 含自身的邻域和
    m = (tot - p) / (cnt - 1.0)
    return torch.clamp(p - m, min=0.0).view(B, grid * grid), m.view(B, grid * grid)


def pixel_prior(x01: torch.Tensor, *, grid: int = GRID, patch: int = PATCH,
                eps: float = EPS_PRIOR) -> dict:
    """像素先验总入口：返回 gray / energy / phi / eta / local_mean（**零 RNG**）。"""
    gray = gray_from_x01(x01)
    E = gradient_energy_map(gray, patch=patch, grid=grid, eps=eps)
    phi = phi_from_energy(E, eps=eps)
    eta, m = isolation_from_phi(phi, grid=grid)
    return {"gray": gray, "energy": E.reshape(-1, grid * grid), "phi": phi, "eta": eta,
            "local_mean": m, "grid": int(grid), "patch": int(patch), "eps": float(eps)}


def _inv_softplus(y: float) -> float:
    return float(math.log(math.expm1(float(y))))


def _inv_sigmoid(p: float) -> float:
    p = float(p)
    return float(math.log(p / (1.0 - p)))


class PoolingHead(torch.nn.Module):
    """E4 汇聚头（Mean / SimpleAttn / PSRG / Edge-only），参数严格按 spec 布置。"""

    def __init__(self, mode: str, dim: int = DIM, *, u_init_std: float = 0.01,
                 a0: float = 1.0, c0: float = 0.5, alpha0: float = 0.1, tau_p: float = 1.0,
                 eps: float = EPS_PRIOR, grid: int = GRID, patch: int = PATCH,
                 seed: int = 0, use_pixel: bool = True) -> None:
        super().__init__()
        if mode not in POOL_MODES:
            raise ValueError(f"未知汇聚模式：{mode!r}（合法：{POOL_MODES}）")
        self.mode, self.dim, self.grid, self.patch = mode, int(dim), int(grid), int(patch)
        self.eps, self.tau_p = float(eps), float(tau_p)
        self.use_pixel = bool(use_pixel)
        self.spec = dict(POOL_LOCK, mode=mode, use_pixel=self.use_pixel)
        if mode in ("simple", "psrg"):
            g = torch.Generator(device="cpu")
            g.manual_seed(int(seed) * 100003 + 7)
            self.u = torch.nn.Parameter(torch.randn(int(dim), generator=g) * float(u_init_std))
        if mode in ("psrg", "edge"):
            self.theta_a = torch.nn.Parameter(torch.tensor(_inv_softplus(a0), dtype=torch.float32))
        if mode == "psrg":
            self.theta_c = torch.nn.Parameter(torch.tensor(_inv_softplus(c0), dtype=torch.float32))
        if mode in ("simple", "psrg", "edge"):
            self.theta_alpha = torch.nn.Parameter(
                torch.tensor(_inv_sigmoid(alpha0), dtype=torch.float32))

    # ---------------- 参数化：**张量**用于前向（保梯度），float 仅用于遥测/审计 ----------------
    def a_tensor(self):
        return F.softplus(self.theta_a) if hasattr(self, "theta_a") else None

    def c_tensor(self):
        return F.softplus(self.theta_c) if hasattr(self, "theta_c") else None

    def alpha_tensor(self):
        return torch.sigmoid(self.theta_alpha) if hasattr(self, "theta_alpha") else None

    # 缺失即 `None`（JSON `null`）；**绝不返回 NaN**（落盘统一 allow_nan=False）
    def a_value(self):
        t = self.a_tensor()
        return None if t is None else float(t.detach())

    def c_value(self):
        t = self.c_tensor()
        return None if t is None else float(t.detach())

    def alpha_value(self) -> float:
        t = self.alpha_tensor()
        return 0.0 if t is None else float(t.detach())

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    # ---------------- 打分 ----------------
    def scores(self, tokens: torch.Tensor, x01: torch.Tensor | None = None) -> tuple:
        """返回 (r, aux)。Mean 模式返回 (None, aux)。"""
        if tokens.dim() != 3 or int(tokens.shape[1]) != self.grid * self.grid:
            raise ValueError(f"token 形状非法：{tuple(tokens.shape)}（要求 [B,{self.grid**2},D]，禁 CLS）")
        b = int(tokens.shape[0])
        aux = {"mode": self.mode, "n_tokens": int(tokens.shape[1])}
        if self.mode == "mean":
            return None, aux
        psi = None
        if self.mode in ("simple", "psrg"):
            psi = F.layer_norm(tokens, (self.dim,), weight=None, bias=None) @ self.u       # [B,256]
            aux["psi"] = psi
        phi = eta = None
        if self.mode in ("psrg", "edge"):
            if x01 is None:
                raise ValueError(f"{self.mode} 模式必须提供 Normalize 前的像素输入")
            pri = pixel_prior(x01, grid=self.grid, patch=self.patch, eps=self.eps)
            phi, eta = pri["phi"], pri["eta"]
            aux.update({"phi": phi, "eta": eta, "energy": pri["energy"],
                        "gray": pri["gray"]})
        if self.mode == "simple":
            r = psi
        elif self.mode == "psrg":
            r = psi if (phi is None or not self.use_pixel) else psi + self.a_tensor() * phi \
                - self.c_tensor() * eta
        else:                                            # edge-only
            r = self.a_tensor() * phi
        if r.dim() == 1:
            r = r.unsqueeze(0).expand(b, -1)
        aux.update({"a": self.a_value(), "c": self.c_value()})
        return r, aux

    def forward(self, tokens: torch.Tensor, x01: torch.Tensor | None = None) -> tuple:
        """返回 (pooled [B,D], aux)。"""
        if self.mode == "mean":
            return tokens.mean(dim=1), {"mode": "mean", "alpha": 0.0,
                                        "n_tokens": int(tokens.shape[1])}
        r, aux = self.scores(tokens, x01)
        attn = torch.softmax(r / self.tau_p, dim=-1)
        alpha = self.alpha_tensor()
        h_mean = tokens.mean(dim=1)
        pooled = (1.0 - alpha) * h_mean + alpha * (attn.unsqueeze(-1) * tokens).sum(dim=1)
        aux.update({"alpha": float(alpha.detach()), "alpha_tensor": alpha,
                    "attn": attn, "r": r})
        return pooled, aux


class E4Heads(torch.nn.Module):
    """分类头 +（可选）度量头 + E4 汇聚头；`forward` 一次完成汇聚与两边输出。"""

    def __init__(self, arm: str, n_cls: int = 118, use_metric: bool = True, *,
                 dim: int = DIM, seed: int = 0, **pool_kw) -> None:
        super().__init__()
        if arm not in ARM_SPECS:
            raise ValueError(f"未知 E4 臂：{arm!r}")
        self.arm = arm
        self.pool_mode, self.aux_kind = ARM_SPECS[arm]
        self.cls = torch.nn.Linear(int(dim), int(n_cls))
        self.metric = torch.nn.Linear(int(dim), 128) if use_metric else None
        self.pool = PoolingHead(self.pool_mode, dim=dim, seed=seed, **pool_kw)

    def forward(self, tokens: torch.Tensor, x01: torch.Tensor | None = None) -> tuple:
        f, aux = self.pool(tokens, x01)
        lg = self.cls(f)
        z = None if self.metric is None else F.normalize(self.metric(f), dim=-1)
        return lg, z, aux

    def n_pooling_params(self) -> int:
        return int(sum(p.numel() for p in self.pool.parameters()))


class TinyBackboneE4(torch.nn.Module):
    """纯 CPU 测试用主干：14×14 patch → 16×16=256 token（与真实 DINOv2 的 token 数一致）。"""

    def __init__(self, dim: int = DIM, grid: int = GRID, patch: int = PATCH) -> None:
        super().__init__()
        self.grid, self.patch, self.dim = int(grid), int(patch), int(dim)
        self.project = torch.nn.Linear(3, self.dim)
        blocks = []
        for i in range(12):
            blk = torch.nn.Module()
            if i == 11:
                attn = torch.nn.Module()
                attn.qkv = torch.nn.Linear(self.dim, self.dim)
                attn.proj = torch.nn.Linear(self.dim, self.dim)
                blk.attn = attn
            blocks.append(blk)
        self.blocks = torch.nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor, return_patches: bool = True) -> dict:
        B = int(x.shape[0])
        p = x.view(B, 3, self.grid, self.patch, self.grid, self.patch).mean(dim=(3, 5))
        h = self.project(p.permute(0, 2, 3, 1).reshape(B, self.grid * self.grid, 3))
        blk = self.blocks[11]
        h = blk.attn.proj(torch.tanh(blk.attn.qkv(h))) + h
        return {"patches": h}


def assert_no_cls(tokens: torch.Tensor, *, grid: int = GRID) -> torch.Tensor:
    """Mean 基线纪律：token 数必须恰为 grid²（**不存在 CLS token**，绝不静默切掉首 token）。"""
    if tokens.dim() != 3 or int(tokens.shape[1]) != int(grid) * int(grid):
        raise ValueError(f"token 数 {tuple(tokens.shape)} != {int(grid) * int(grid)}（禁 CLS / 禁截断）")
    return tokens


def count_params(mode: str, *, dim: int = DIM, seed: int = 0) -> int:
    """各模式**新增**参数量（mean 0 / simple 769 / psrg 771 / edge 2）。"""
    return PoolingHead(mode, dim=dim, seed=seed).n_params()


def param_report() -> dict:
    out = {m: count_params(m) for m in POOL_MODES}
    out["locked"] = dict(POOL_PARAM_COUNTS)
    out["match"] = all(out[m] == POOL_PARAM_COUNTS[m] for m in POOL_MODES)
    return out


# --------------------------------------------------------------------------- #
# 模型装配与双流 token 提取（复用 Option B 的调度/增强/隔离组件，不改原文件）
# --------------------------------------------------------------------------- #
def build_model_e4(init: str, dev: str, arm: str, *, backbone_kind: str = "real",
                   seed: int = 0, n_cls: int | None = None, **pool_kw) -> tuple:
    """构建 (backbone, heads, meta)；`backbone_kind="tiny"` 为纯 CPU 测试主干。"""
    import stage1_v2 as S1
    R.set_global_seed(int(seed))
    if backbone_kind == "tiny":
        from peft import LoraConfig, inject_adapter_in_model
        bb = inject_adapter_in_model(LoraConfig(
            r=OB.LOCK_OB["lora_r"], lora_alpha=OB.LOCK_OB["lora_alpha"],
            lora_dropout=OB.LOCK_OB["lora_dropout"], target_modules=["qkv", "proj"],
            bias="none"), TinyBackboneE4())
        info = {"init": "tiny_synthetic", "note": "E4 测试注入主干（非生产路径）"}
    else:
        bb, info = R.build_backbone(init, OB.LOCK_OB["lora_r"], dev=dev)
    mount = R.assert_lora_mount(bb)
    heads = E4Heads(arm, n_cls=int(n_cls or S1.N_CLS), use_metric=True,
                    seed=int(seed), **pool_kw).to(dev)
    return bb, heads, {"init": init, "backbone": backbone_kind, "mount": mount,
                       "weight_info": info, "pool_mode": heads.pool_mode,
                       "aux_kind": heads.aux_kind, "n_pooling_params": heads.n_pooling_params(),
                       "pool_spec": dict(heads.pool.spec), "spec_version": SPEC_VERSION}


def stream_input(u8: torch.Tensor, dev: str, gen=None) -> tuple:
    """u8 → (`x01` 增强后 [0,1], `x_norm`)；**增强只在此处消耗一次 RNG**。"""
    x01 = PA.u8_to_pixels(u8, dev)
    if gen is not None:
        x01 = PA.pixel_augment(x01, gen)
    return x01, PA.normalize(x01, dev)


def tokenized_features(backbone, provider, pos_a, pos_b, dev, gen_a=None, gen_b=None,
                       counter: dict | None = None) -> dict:
    """双流：两路独立增强 → **单次 concat 前向** → 切分为 (tokens, x01)。"""
    pos_a = np.asarray(pos_a, dtype=np.int64)
    a01, an = stream_input(provider(pos_a), dev, gen_a)
    xs_n, xs_01 = [an], [a01]
    pos_b = None if pos_b is None else np.asarray(pos_b, dtype=np.int64)
    if pos_b is not None and len(pos_b):
        b01, bn = stream_input(provider(pos_b), dev, gen_b)
        xs_n.append(bn)
        xs_01.append(b01)
    x = torch.cat(xs_n, 0) if len(xs_n) > 1 else xs_n[0]
    if counter is not None:
        counter["backbone_forward_calls"] = int(counter.get("backbone_forward_calls", 0)) + 1
    o = backbone(x, return_patches=True)
    tokens = o["patches"] if isinstance(o, dict) else o
    assert_no_cls(tokens)
    x01 = torch.cat(xs_01, 0) if len(xs_01) > 1 else xs_01[0]
    na = int(len(pos_a))
    return {"tokens_a": tokens[:na], "tokens_b": (tokens[na:] if tokens.shape[0] > na else None),
            "x01_a": x01[:na], "x01_b": (x01[na:] if x01.shape[0] > na else None),
            "n_a": na, "n_b": int(0 if pos_b is None else len(pos_b))}


def predict_positions_e4(backbone, heads, provider, positions, labels, device: str = "cpu",
                         bs: int = 32) -> dict:
    """推理（无增强、无随机）：逐批 tokenize → 汇聚 → 分类 argmax。"""
    positions = np.asarray(positions, dtype=np.int64)
    backbone.eval()
    heads.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(positions), int(bs)):
            chunk = positions[i:i + int(bs)]
            u8 = provider(chunk)
            x01 = PA.u8_to_pixels(u8, device)
            x = PA.normalize(x01, device)
            o = backbone(x, return_patches=True)
            tokens = o["patches"] if isinstance(o, dict) else o
            assert_no_cls(tokens)
            lg, _z, _aux = heads(tokens, x01)
            preds.extend(int(v) for v in lg.argmax(dim=1).tolist())
    return {"n": int(len(preds)), "pred_index": preds,
            "pred_real_ids": [int(labels[int(i)]) for i in preds],
            "provider_aware": True, "augment": False}
