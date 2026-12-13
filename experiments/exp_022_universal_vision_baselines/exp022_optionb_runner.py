"""EXP022 Option B（`E3-SupCon` / `E3-noContrast` 匹配对照）生产 runner —— 独立模块，零侵入。

## 数学定义（只读核对自 EXP021：`exp020/stage2_dualstream.py` L173–217、`exp021_factorial.py` L65–71/193–216）

    Stream A（自然频次）：L_main = L_BS^(τ)(logits_A) = CE(logits_A + τ·log n_c, y_A)；τ=0 ⇒ 纯 CE
    Stream B（跨来源类配对）：
        e3_supcon    : L_aux = L_SupCon(z_B)，sim=(z_B z_Bᵀ)/T，T=0.07，
                       z_B = L2Norm(metric_head(f_B)) ∈ R^128，
                       正样本 P_i={j: y_j=y_i ∧ g_j≠g_i ∧ j≠i}，负样本 N_i={j: y_j≠y_i ∧ g_j≠g_i ∧ j≠i}，
                       分母 = P∪N；无正样本 batch ⇒ 返回 sim.sum()*0（零值可反传，无 NaN/Inf）
        e3_nocontrast: L_aux = CE(cls_head(f_B), y_B)
    loss = L_main + λ·L_aux,  λ = 1.0

## 双流对齐（P0-2）
两臂共用**同一份预生成采样日程**（Stream A/B 索引队列、同一增强 RNG 日程），逐 epoch 落盘
`batch_id_hash`、run 级 `schedule_hash`；两臂各自独立早停与选参。

## 硬约束
输出仅 `runs_optionb/`、`runs_optionb_smoke/` 或 CPU-CI 沙箱；路径门禁统一
`Path.resolve().is_relative_to(root)`；FP32 ONLY；12 元 `resume_key` + 协议指纹；6 个 CLI 阶段全部真实实现。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np                                                # noqa: E402
import torch                                                      # noqa: E402
import torch.nn.functional as F                                   # noqa: E402

import exp022_runner as R                                         # noqa: E402
import exp022_pixel_augment as PA                                 # noqa: E402

ARCH_TAG_OB = "exp022_optionb_e3supcon_v1"
CONFIG_PATH = HERE / "exp022_optionb_config.json"
OUT_ROOT = HERE / "runs_optionb"
SMOKE_ROOT = HERE / "runs_optionb_smoke"
SEALED = [HERE.parent / "exp_020_cross_carrier_repr", HERE.parent / "exp_021_matched_factorial",
          HERE / "runs_batch1", HERE / "runs_smoke", HERE / "runs_smoke_failed_63df76f"]

LOCK_OB = dict(bs=32, epochs=8, weight_decay=0.01, warmup_ratio=0.05, grad_clip=1.0,
               lora_r=8, lora_alpha=16, lora_dropout=0.05, lam=1.0, tau_sim=0.07,
               metric_dim=128, n_cls_per_batch=8, per_src_per_class=2)
ARMS = ("e3_nocontrast", "e3_supcon")
ARM_AUX = {"e3_nocontrast": "ce", "e3_supcon": "supcon"}
LORA_TENSORS = ("blocks.11.attn.qkv.lora_A", "blocks.11.attn.qkv.lora_B",
                "blocks.11.attn.proj.lora_A", "blocks.11.attn.proj.lora_B")


class OptionBError(RuntimeError):
    pass


class SmokeLockErrorOB(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# 路径安全（P0-6：is_relative_to，拒绝同名前缀/../符号链接/封存区）
# --------------------------------------------------------------------------- #
def is_within(p, root) -> bool:
    pr, rt = Path(p).resolve(), Path(root).resolve()
    return pr == rt or pr.is_relative_to(rt)


def is_hex64(s) -> bool:
    s = str(s or "")
    return len(s) == 64 and all(c in "0123456789abcdefABCDEF" for c in s)


def assert_not_sealed_ob(p) -> None:
    pr = Path(p).resolve()
    for s in SEALED:
        sr = Path(s).resolve()
        if pr == sr or pr.is_relative_to(sr):
            raise OptionBError(f"写入封存目录被拒绝：{pr} ⊂ {sr}")
    for pat in ("runs_batch1", "runs_smoke"):
        if pat in pr.parts:
            raise OptionBError(f"写入 Batch1/Smoke 区被拒绝：{pr}")


def guard_ob(p, root) -> Path:
    pr = Path(p).resolve()
    if ".." in Path(p).parts:
        raise OptionBError(f"路径含 '..'：{p}")
    if not is_within(pr, root):
        raise OptionBError(f"输出路径逃逸：{pr} 不在 {Path(root).resolve()} 之内")
    assert_not_sealed_ob(pr)
    return pr


def _check_root(r: Path) -> Path:
    """P0-5 #4：权威绝对路径白名单（删除 basename 判断）。"""
    rp = Path(r).resolve()
    allowed = {Path(OUT_ROOT).resolve(), Path(SMOKE_ROOT).resolve()}
    sandbox = os.environ.get("EXP022_OB_SANDBOX_ROOT")
    in_sandbox = False
    if sandbox:
        sb = Path(sandbox).resolve()
        if is_within(sb, Path(HERE).resolve()) and sb not in allowed:
            in_sandbox = is_within(rp, sb)
            allowed.add(sb)
    if rp not in allowed and not in_sandbox:
        raise OptionBError(
            f"非法输出根（不在权威白名单内）：{rp}；允许 {sorted(str(a) for a in allowed)}")
    assert_not_sealed_ob(rp)
    return rp


def ob_dirs(root=None) -> dict:
    r = _check_root(root if root is not None else OUT_ROOT)
    return {"root": r, "jsonl": r / "runs.jsonl", "ckpt": r / "ckpt", "preds": r / "preds",
            "logs": r / "logs", "selection": r / "selection.json",
            "isolation": r / "isolation_audit.json", "stage_meta": r / "stage_meta.json"}


def ensure_dirs(dirs: dict) -> dict:
    for k in ("root", "ckpt", "preds", "logs"):
        guard_ob(dirs[k], dirs["root"]).mkdir(parents=True, exist_ok=True)
    return dirs


def ci_root(is_ci: bool) -> Path:
    """CPU-CI 沙箱路由（Wave4/P0-7）：`--cpu-ci-micro-slice` 时 inner/select/outer 的输出根
    切到 `EXP022_OB_SANDBOX_ROOT`（该值已由 `assert_mode_entry` 校验为 HERE 内独立沙箱，
    且 `_check_root` 再次走权威白名单）。**生产路径（is_ci=False）永远 OUT_ROOT，零行为变化**。
    """
    if is_ci:
        sb = os.environ.get("EXP022_OB_SANDBOX_ROOT")
        if sb:
            return Path(sb).resolve()
    return OUT_ROOT


# --------------------------------------------------------------------------- #
# 协议指纹（P1-5）
# --------------------------------------------------------------------------- #
def protocol_fingerprint() -> dict:
    return {"config_sha256": R.sha256_file(active_config_path()),
            "runner_sha256": R.sha256_file(Path(__file__).resolve()),
            "augment_sha256": R.sha256_file(HERE / "exp022_pixel_augment.py"),
            "augment_version": PA.AUG_SPEC["version"],
            "augment_post_norm_clamp": bool(PA.AUG_SPEC["post_normalize_clamp"])}


def protocol_hash() -> str:
    return hashlib.sha256(json.dumps(protocol_fingerprint(), sort_keys=True).encode()).hexdigest()[:32]


# --------------------------------------------------------------------------- #
# 配置 / 枚举 / 预算
# --------------------------------------------------------------------------- #
def active_config_path() -> Path:
    return Path(os.environ.get("EXP022_OB_CONFIG") or CONFIG_PATH)


def load_config(path=None) -> dict:
    return json.loads(Path(path or active_config_path()).read_text(encoding="utf-8"))


def enumerate_runs_ob(cfg=None) -> list:
    cfg = cfg or load_config()
    runs = []
    for arm in cfg["arms"]:
        for seed in cfg["seeds"]:
            for fold in cfg["sources"]:
                for rnd in cfg["inner_rounds"]:
                    for lr in cfg["grid"]["hyperparams"]["lr_head"]:
                        for tau in cfg["grid"]["hyperparams"]["tau"]:
                            runs.append({"stage": "inner", "arm": arm, "init": cfg["init"],
                                         "seed": int(seed), "outer_fold": fold,
                                         "inner_round": int(rnd),
                                         "hyperparams": {"lr_head": float(lr), "tau": float(tau)},
                                         "max_epochs": int(cfg["protocol"]["max_epochs"])})
                runs.append({"stage": "outer", "arm": arm, "init": cfg["init"], "seed": int(seed),
                             "outer_fold": fold, "inner_round": -1,
                             "hyperparams": {"from_inner_selection": True}, "max_epochs": 0})
    return runs


def budget_of_ob(runs, per_min: float) -> dict:
    by = Counter(r["stage"] for r in runs)
    mins = {k: round(v * float(per_min), 3) for k, v in by.items()}
    tot = round(sum(mins.values()), 3)
    return {"by_stage": dict(by), "per_min_minutes": float(per_min),
            "minutes_by_stage": mins, "total_minutes": tot,
            "total_hours": round(tot / 60.0, 3), "n_runs": len(runs)}


def smoke_runs_ob(cfg=None) -> list:
    cfg = cfg or load_config()
    return [{"stage": "smoke", "arm": a, "init": cfg["init"], "seed": 42, "outer_fold": "X",
             "inner_round": 0, "hyperparams": {"lr_head": 1e-3, "tau": 1.0}, "max_epochs": 1}
            for a in cfg["arms"]]


# --------------------------------------------------------------------------- #
# group 编码（P0-3：S1.group_code 语义，缺失即 Fail-Closed）
# --------------------------------------------------------------------------- #
def group_codes(sd) -> np.ndarray:
    import stage1_v2 as S1
    if not isinstance(sd, dict) or sd.get("qgrp") is None:
        raise OptionBError("划分数据缺少 qgrp（group_id）：拒绝静默退化")
    g = np.asarray(sd["qgrp"])
    if g.size == 0:
        raise OptionBError("qgrp 为空：无法构造 SupCon group 掩码")
    return np.array([int(S1.group_code(str(v))) for v in g.tolist()], dtype=np.int64)


# --------------------------------------------------------------------------- #
# 数据（real / synthetic，零真实读取可断言）
# --------------------------------------------------------------------------- #
SYNTH: dict = {}
REAL_READ_COUNTER = {"calls": 0}


def load_dataset(fixture: str = "real", n_synth: int = 0, seed: int = 0) -> dict:
    if fixture == "real":
        import stage1_v2 as S1
        sd = dict(S1.load_split_raw())
        sd["qgrp"], sd["qsrc"] = np.asarray(sd["qgrp"]), np.asarray(sd["qsrc"])
        return sd
    key = (int(n_synth), int(seed))
    if key in SYNTH:
        return SYNTH[key]
    n = int(n_synth)
    if n < 24:
        raise OptionBError("合成样本数过少（>=24）")
    rng = np.random.default_rng(int(seed))
    srcs = list(R.SOURCES)
    fo = np.array([srcs[(i // 6) % 4] for i in range(n)])      # 每个类覆盖全部 4 个来源
    n_cls = 6
    qy = np.array([int(i % n_cls) for i in range(n)], dtype=np.int64)
    qgrp = np.array([f"oracle_{fo[i]}_{qy[i]}_g{(i // 4) % 5}" for i in range(n)])
    qsrc = np.array([f"src-{fo[i]}" for i in range(n)])
    sd = {"qy": qy, "fo": fo, "qgrp": qgrp, "qsrc": qsrc, "qry": np.arange(n, dtype=np.int64),
          "labels": list(range(n_cls)), "y_img": qy.copy(), "n": n, "fixture": "synthetic",
          "synthetic_probe": float(rng.random())}
    SYNTH[key] = sd
    return sd


OUTER_TRAIN_ANCHOR = {"X": 5957, "G": 6268, "H": 5396, "L": 7811}


def _synthetic_split(sd) -> dict:
    """合成 fixture 构造与 `reconstruct_splits` 同构的 split（Outer 含全部 3 个非测试来源）。"""
    fo, qy = np.asarray(sd["fo"]), np.asarray(sd["qy"])
    split = {"outer": {}, "inner": []}
    for fold in R.SOURCES:
        dev = [s for s in R.SOURCES if s != fold]
        split["outer"][fold] = {"train_ids": np.where(fo != fold)[0],
                                "outer_ids": np.where(fo == fold)[0]}
        for rnd, iv in enumerate(dev):
            tr = np.where((fo != fold) & (fo != iv))[0]
            va = np.where(fo == iv)[0]
            c_tr = sorted({int(qy[i]) for i in tr.tolist()})
            split["inner"].append({"outer_fold": fold, "inner_round": rnd, "inner_val": iv,
                                   "train_ids": tr, "val_ids": va, "C_train": c_tr,
                                   "C_eval": sorted({int(qy[i]) for i in va.tolist()} & set(c_tr))})
    return split


def make_split_ob(sd, fixture: str = "real") -> tuple:
    """真实模式复用冻结划分（`stage1_v2.reconstruct_splits`）；合成模式用同构自建 split。

    返回 `(split, idx)`，其中 `idx` 由 `R.inner_index(split)` 统一构造（4 折 × 3 轮 = 12 组）。
    **M1 修复**：旧实现误调 `R.reconstruct_splits`（该函数在 `exp022_runner` 中并不存在），
    真实数据入口因此 `AttributeError` 必崩；现改为调用 `stage1_v2.reconstruct_splits` 并在
    入口缺失时 Fail-Closed。
    """
    if fixture == "real":
        import stage1_v2 as S1
        fn = getattr(S1, "reconstruct_splits", None)
        if fn is None or not callable(fn):
            raise OptionBError("stage1_v2.reconstruct_splits 缺失或不可调用：真实划分重建入口不可用")
        split = fn(sd)
        idx = R.inner_index(split)                      # 4 折齐全（12 组）
    else:
        split = _synthetic_split(sd)
        idx = {(e["outer_fold"], e["inner_round"]): e for e in split["inner"]}
    return split, idx


def validate_entry_ob(ent: dict, fold: str, sd, *, kind: str, fixture: str) -> dict:
    """划分硬校验：来源覆盖（Outer 必须恰好 3 个非测试来源）、n_val==0、互斥、真实规模锚定。"""
    fo = np.asarray(sd["fo"])
    fold = str(fold)
    dev = [s for s in R.SOURCES if s != fold]
    tr = np.asarray(ent["train_ids"], dtype=np.int64)
    if tr.size == 0:
        raise OptionBError(f"{kind} 训练集为空：fold={fold}")
    srcs = sorted({str(fo[int(i)]) for i in tr.tolist()})
    if kind == "outer":
        want_srcs = sorted(dev)                       # Outer：全部 3 个非测试来源
    else:
        want_srcs = sorted(set(dev) - {str(ent.get("inner_val"))})   # Inner：dev 去掉 inner_val
    if srcs != want_srcs:
        raise OptionBError(f"{kind} 训练来源覆盖不全：fold={fold} 实得 {srcs} != {want_srcs}")
    if kind == "outer":
        if "val_ids" in ent and len(np.asarray(ent["val_ids"])) > 0:
            raise OptionBError(f"Outer 必须零验证集（实际 n_val={len(np.asarray(ent['val_ids']))}）")
        te = np.asarray(ent["outer_ids"], dtype=np.int64)
        if set(tr.tolist()) & set(te.tolist()):
            raise OptionBError(f"Outer train/outer 位置重叠：fold={fold}")
        if fixture == "real":
            want = OUTER_TRAIN_ANCHOR.get(fold)
            if want is not None and int(tr.size) != int(want):
                raise OptionBError(f"Outer {fold} Train_Query 规模 {tr.size} != 冻结锚定 {want}")
        else:
            if len(srcs) != 3:
                raise OptionBError(f"合成 Outer 必须覆盖 3 个非测试来源，实得 {len(srcs)}")
    else:
        va = np.asarray(ent["val_ids"], dtype=np.int64)
        if va.size == 0:
            raise OptionBError(f"Inner 验证集为空：fold={fold}")
        if set(tr.tolist()) & set(va.tolist()):
            raise OptionBError(f"Inner train/val 位置重叠：fold={fold}")
        if not list(ent.get("C_train") or []) or not list(ent.get("C_eval") or []):
            raise OptionBError(f"Inner C_train/C_eval 为空：fold={fold}")
    return {"kind": kind, "fold": fold, "n_train": int(tr.size), "train_sources": srcs,
            "n_val": int(0 if kind == "outer" else len(np.asarray(ent["val_ids"]))),
            "fixture": fixture}


def build_entries_ob(sd, fold: str, inner_round: int = 0, fixture: str = "real",
                     idx: dict | None = None, split: dict | None = None) -> dict:
    """**统一入口**：真实复用冻结划分，合成用同构 split；任一违约立即 Fail-Closed。"""
    if (split is None) != (idx is None):
        raise OptionBError("split 与 idx 必须同时提供（禁止半注入导致静默重建全折划分）")
    if split is None or idx is None:
        split, idx = make_split_ob(sd, fixture)
    fold = str(fold)
    if int(inner_round) < 0:                                   # Outer：绝不做 -1 % 3 取模
        ent = R.outer_entry(split, fold) if fixture == "real" else dict(split["outer"][fold])
        ent = dict(ent)
        ent["inner_val"] = None
        ent["C_train"] = sorted({int(np.asarray(sd["qy"])[i]) for i in
                                 np.asarray(ent["train_ids"]).tolist()})
        ent["C_eval"] = []
        meta = validate_entry_ob(ent, fold, sd, kind="outer", fixture=fixture)
        return {"outer": ent, "inner": None, "meta": meta}
    ent = dict(R.inner_entry(split, idx, fold, int(inner_round))) if fixture == "real" else \
        dict(idx[(fold, int(inner_round))])
    meta = validate_entry_ob(ent, fold, sd, kind="inner", fixture=fixture)
    return {"outer": None, "inner": ent, "meta": meta}


class RealImageProvider:
    def __call__(self, positions) -> np.ndarray:
        REAL_READ_COUNTER["calls"] += 1
        return PA.load_real_u8(np.asarray(positions, dtype=np.int64))


class SyntheticImageProvider:
    def __init__(self, n: int, seed: int = 0, size: int = 224) -> None:
        self.n, self.seed, self.size, self.cache = int(n), int(seed), int(size), {}

    def __call__(self, positions) -> np.ndarray:
        out = []
        for p in np.asarray(positions, dtype=np.int64).tolist():
            if p not in self.cache:
                rng = np.random.default_rng(self.seed * 100003 + int(p))
                self.cache[p] = rng.integers(0, 256, size=(self.size, self.size), dtype=np.uint8)
            out.append(self.cache[p])
        return torch.from_numpy(np.stack(out, 0))          # (B,H,W) uint8，匹配 PA.to_model_input


def make_provider(kind: str, sd, seed: int = 0):
    return SyntheticImageProvider(int(sd.get("n", len(sd["qy"]))), seed) if kind == "synthetic" \
        else RealImageProvider()


def dual_view_features(backbone, provider, pos_a, pos_b, dev, gen_a=None, gen_b=None):
    """两路独立增强 → concat **单次前向** → 按 stream 切分。"""
    xa = PA.to_model_input(provider(np.asarray(pos_a, dtype=np.int64)), dev, gen_a)
    parts = [xa]
    if pos_b is not None and len(pos_b):
        parts.append(PA.to_model_input(provider(np.asarray(pos_b, dtype=np.int64)), dev, gen_b))
    f = backbone(torch.cat(parts, 0) if len(parts) > 1 else xa, return_patches=True)["patches"].mean(1)
    na = len(np.asarray(pos_a))
    return f[:na], (f[na:] if f.shape[0] > na else None)


# --------------------------------------------------------------------------- #
# 损失
# --------------------------------------------------------------------------- #
def l_bs_ob(logits, y, prior_log, tau: float):
    if float(tau) == 0.0:
        return F.cross_entropy(logits, y)
    return F.cross_entropy(R.bsm_logits(logits, prior_log, float(tau)), y)


def _contrast(sim, pos, neg):
    valid = pos | neg
    n_pos = pos.sum(1)
    has = n_pos > 0
    d = {"valid_anchor_ratio": float(has.float().mean()),
         "mean_pos_per_anchor": float(n_pos[has].float().mean()) if bool(has.any()) else 0.0,
         "n_pos_pairs": int(pos.sum()), "n_neg_pairs": int(neg.sum()),
         "no_pos_batch": float(0.0 if bool(has.any()) else 1.0)}
    if not bool(has.any()):
        return sim.sum() * 0.0, d
    logp = F.log_softmax(sim.masked_fill(~valid, -1e4), dim=-1)
    return -((logp * pos).sum(1) / n_pos.clamp_min(1))[has].mean(), d


def l_supcon(z, y, g, tau: float = LOCK_OB["tau_sim"]):
    z = z.float()
    sim = z @ z.t() / float(tau)
    same_y, same_g = y[:, None] == y[None, :], g[:, None] == g[None, :]
    eye = torch.eye(z.shape[0], dtype=torch.bool, device=z.device)
    return _contrast(sim, same_y & (~same_g) & (~eye), (~same_y) & (~same_g) & (~eye))


# --------------------------------------------------------------------------- #
# 双流采样日程（两臂共享，P0-2）
# --------------------------------------------------------------------------- #
class DualStreamSamplerOB:
    def __init__(self, train_pos, qy, qsrc, seed, bs=LOCK_OB["bs"],
                 n_cls=LOCK_OB["n_cls_per_batch"], per_src=LOCK_OB["per_src_per_class"]) -> None:
        self.train = np.asarray(train_pos, dtype=np.int64)
        self.bs, self.n_cls, self.per_src = int(bs), int(n_cls), int(per_src)
        self.n_batch = max(1, int(math.ceil(len(self.train) / self.bs)))
        pool = defaultdict(lambda: defaultdict(list))
        for i in self.train:
            pool[int(qy[i])][str(qsrc[i])].append(int(i))
        self.pool = {c: dict(d) for c, d in pool.items()}
        self.multi = sorted(c for c, d in self.pool.items() if len(d) >= 2)
        self.rng = np.random.default_rng(int(seed))

    def stream_a(self):
        order = self.rng.permutation(len(self.train))
        return [self.train[order[s:s + self.bs]].tolist() for s in range(0, len(order), self.bs)]

    def stream_b(self):
        if not self.multi:                                   # ★ P1-6 Fail-Closed
            raise OptionBError("训练折无多来源类别：Stream B 无法构造")
        out = []
        for _ in range(self.n_batch):
            batch = []
            for c in self.rng.choice(self.multi, size=self.n_cls,
                                     replace=len(self.multi) < self.n_cls):
                srcs = list(self.pool[int(c)].keys())
                take = self.rng.choice(len(srcs), size=min(2, len(srcs)), replace=False)
                per = max(1, self.per_src * 2 // max(len(take), 1))
                for si in take:
                    cand = self.pool[int(c)][srcs[int(si)]]
                    batch.extend(int(v) for v in self.rng.choice(cand, size=per, replace=len(cand) < per))
            self.rng.shuffle(batch)
            out.append(batch)
        return out

    def epoch(self):
        return list(zip(self.stream_a(), self.stream_b()))


def batch_id_hash(a_batches, b_batches) -> str:
    h = hashlib.sha256()
    for a, b in zip(a_batches, b_batches):
        h.update(np.asarray(a, dtype=np.int64).tobytes())
        h.update(np.asarray(b, dtype=np.int64).tobytes())
    return h.hexdigest()


def build_schedule(tr_pos, qy, qsrc, seed, epochs, bs=LOCK_OB["bs"]) -> dict:
    s = DualStreamSamplerOB(tr_pos, qy, qsrc, seed, bs=bs)
    per = []
    for _ in range(int(epochs)):
        pairs = s.epoch()
        per.append({"pairs": pairs,
                    "batch_id_hash": batch_id_hash([p[0] for p in pairs], [p[1] for p in pairs]),
                    "n_batches": len(pairs)})
    return {"epochs": per, "bs": int(bs), "seed": int(seed), "train_pos": np.asarray(tr_pos, dtype=np.int64),
            "schedule_hash": hashlib.sha256("".join(e["batch_id_hash"] for e in per).encode()).hexdigest()}


# --------------------------------------------------------------------------- #
# 模型构建（P0-4：先设全部种子，再解包二元组）
# --------------------------------------------------------------------------- #
class _TinyBackbone(torch.nn.Module):
    def __init__(self, dim: int = 768) -> None:
        super().__init__()
        self.project = torch.nn.Linear(3, dim)
        blocks = []
        for i in range(12):
            blk = torch.nn.Module()
            if i == 11:
                attn = torch.nn.Module()
                attn.qkv, attn.proj = torch.nn.Linear(dim, dim), torch.nn.Linear(dim, dim)
                blk.attn = attn
            blocks.append(blk)
        self.blocks = torch.nn.ModuleList(blocks)

    def forward(self, x, return_patches: bool = True):
        h = self.project(x.mean(dim=(2, 3)))
        blk = self.blocks[11]
        return {"patches": (blk.attn.proj(torch.tanh(blk.attn.qkv(h))) + h).unsqueeze(1)}


def build_model_ob(init: str, dev: str, backbone_kind: str = "real", seed: int = 0,
                   n_cls: int | None = None) -> tuple:
    import stage1_v2 as S1
    R.set_global_seed(int(seed))                                  # ★ P0-4 种子前置
    if backbone_kind == "tiny":
        from peft import LoraConfig, inject_adapter_in_model
        bb = inject_adapter_in_model(LoraConfig(
            r=LOCK_OB["lora_r"], lora_alpha=LOCK_OB["lora_alpha"],
            lora_dropout=LOCK_OB["lora_dropout"], target_modules=["qkv", "proj"],
            bias="none"), _TinyBackbone())
        info = {"init": "tiny_synthetic", "note": "测试注入主干（非生产路径）"}
    else:
        bb, info = R.build_backbone(init, LOCK_OB["lora_r"], dev=dev)      # ★ 解包二元组
    mount = R.assert_lora_mount(bb)
    heads = S1.Heads(n_cls=int(n_cls or S1.N_CLS), use_metric=True).to(dev)
    return bb, heads, {"init": init, "backbone": backbone_kind, "mount": mount, "weight_info": info}



class OuterGuardOB:
    """外层标签零窥探闸门：Stream A / Stream B / 验证集分别校验并留证。"""

    def __init__(self, forbidden, tag: str = "") -> None:
        self.forbidden = set() if forbidden is None else set(int(v) for v in list(forbidden))
        self.tag = tag
        self.seen = {"A": 0, "B": 0, "VAL": 0}
        self.violations = 0
        self.checked_batches = 0

    def check(self, stream: str, positions) -> None:
        pos = [int(v) for v in list(positions)]
        self.checked_batches += 1
        self.seen[stream] = self.seen.get(stream, 0) + len(pos)
        if self.forbidden and any(p in self.forbidden for p in pos):
            self.violations += 1
            raise OptionBError(f"外层标签窥探：stream={stream} 命中含 Outer 位置")

    def report(self) -> dict:
        return {"forbidden_n": len(self.forbidden), "checked_batches": self.checked_batches,
                "violations": self.violations, "positions_by_stream": dict(self.seen),
                "forbidden_streams": sorted(k for k, v in self.seen.items() if v > 0 and k != "VAL")}


# --------------------------------------------------------------------------- #
# 训练（双臂共用，差异仅在 Stream B 辅助损失）
# --------------------------------------------------------------------------- #
def train_arm(cfg, backbone, heads, schedule, provider, sd, gcodes, labels, *,
              guard=None, va_pos=None, buckets=None, c_eval=None) -> dict:
    ta = float(cfg["hyperparams"].get("tau", 0.0))
    lr = float(cfg["hyperparams"]["lr_head"])
    lam, tau_sim = float(cfg.get("lam", LOCK_OB["lam"])), float(cfg.get("tau_sim", LOCK_OB["tau_sim"]))
    max_epochs = int(cfg.get("max_epochs") or LOCK_OB["epochs"])
    patience = int(cfg.get("patience", R.EARLY_STOP["patience"]))
    min_delta = float(cfg.get("min_delta", R.EARLY_STOP["min_delta"]))
    arm, dev = cfg["arm"], str(cfg.get("device", "cpu"))
    do_aug = bool(cfg.get("augment", True))
    qy = np.asarray(sd["qy"])
    if not buckets or "head" not in buckets:          # metrics_block 需要 head/medium/tail 三桶键
        buckets = {"head": np.asarray(labels, dtype=np.int64),
                   "medium": np.asarray([], dtype=np.int64),
                   "tail": np.asarray([], dtype=np.int64)}
    R.set_global_seed(int(cfg["seed"]))
    prior = torch.as_tensor(np.asarray(
        R.fold_prior_log([int(qy[i]) for i in schedule["train_pos"]], labels),
        dtype=np.float32), device=dev)
    params = [p for p in backbone.parameters() if p.requires_grad] + \
             [p for p in heads.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=float(LOCK_OB["weight_decay"]))
    n_batches = int(schedule["epochs"][0]["n_batches"]) if schedule["epochs"] else 1
    total_steps = max(1, max_epochs * max(1, n_batches))
    warm = max(1, int(round(LOCK_OB["warmup_ratio"] * total_steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: (st + 1) / warm if st < warm else
        0.5 * (1 + math.cos(math.pi * (st - warm) / max(1, total_steps - warm))))
    before = {n: p.detach().clone() for n, p in backbone.named_parameters() if p.requires_grad}
    gnorm, hgrad = defaultdict(list), defaultdict(list)
    gen_a, gen_b = R.make_generator(int(cfg["seed"]) + 9001, dev), R.make_generator(int(cfg["seed"]) + 9002, dev)
    es = R.EarlyStopper(patience, min_delta)
    _val_sec = {"sec": 0.0}                     # F2 分段时间遥测（仅计时，不改任何数学）
    best_state, best_epoch, stopped = None, 0, False
    curve, ep_hashes = [], []
    agg = {"n_pos": 0, "n_neg": 0, "ratio": 0.0, "n_aux": 0, "no_pos": 0}
    for ep in range(1, max_epochs + 1):
        if ep > len(schedule["epochs"]):
            break
        backbone.train(); heads.train()
        hashes, tot = [], [0.0, 0.0, 0.0]
        nb = n_aux = 0
        for pa_, pb_ in schedule["epochs"][ep - 1]["pairs"]:
            if guard is not None:
                guard.check("A", list(pa_)); guard.check("B", list(pb_))
            f_a, f_b = dual_view_features(backbone, provider, pa_, pb_, dev,
                                          gen_a if do_aug else None, gen_b if do_aug else None)
            logits_a, _ = heads(f_a)
            y_a = torch.as_tensor(R.pos_to_index([int(qy[p]) for p in pa_], labels), device=logits_a.device)
            l_main = l_bs_ob(logits_a.float(), y_a, prior, ta)
            l_aux = torch.zeros((), device=logits_a.device)
            if f_b is not None and len(pb_) > 1:
                lg_b, z_b = heads(f_b)
                y_b = torch.as_tensor(R.pos_to_index([int(qy[p]) for p in pb_], labels), device=lg_b.device)
                if ARM_AUX[arm] == "supcon":
                    g_b = torch.as_tensor([int(gcodes[p]) for p in pb_], device=lg_b.device)
                    l_aux, d = l_supcon(z_b, y_b, g_b, tau_sim)
                    agg["n_pos"] += int(d["n_pos_pairs"]); agg["n_neg"] += int(d["n_neg_pairs"])
                    agg["ratio"] += float(d["valid_anchor_ratio"])
                    agg["no_pos"] += int(d["no_pos_batch"] > 0)
                else:
                    l_aux = F.cross_entropy(lg_b.float(), y_b)
                agg["n_aux"] += 1
                n_aux += 1
            loss = l_main + lam * l_aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for n, p in backbone.named_parameters():
                if p.requires_grad and p.grad is not None:
                    gnorm[n].append(float(p.grad.detach().norm()))
            for n, p in heads.named_parameters():
                if p.grad is not None:
                    hgrad[n].append(float(p.grad.detach().norm()))
            torch.nn.utils.clip_grad_norm_(params, float(LOCK_OB["grad_clip"]))
            opt.step(); sched.step()
            tot[0] += float(loss.detach()); tot[1] += float(l_main.detach())
            tot[2] += float(l_aux.detach()); nb += 1
            hashes.append(batch_id_hash([pa_], [pb_]))
        score = mb = None
        _tv0 = time.perf_counter()
        if va_pos is not None and len(va_pos):
            if guard is not None:
                guard.check("VAL", list(va_pos))
            pv = predict_positions_ob(backbone, heads, provider, va_pos, labels, dev)
            score, mb = R._score_block(pv["pred_real_ids"], qy[va_pos], np.asarray(labels),
                                       buckets or {}, c_eval)
        _val_sec["sec"] += time.perf_counter() - _tv0
        curve.append({"epoch": ep, "loss": round(tot[0] / max(nb, 1), 6),
                      "l_main": round(tot[1] / max(nb, 1), 6),
                      "l_aux": round(tot[2] / max(nb, 1), 6), "score": score,
                      **({"c_eval": mb} if mb is not None else {})})
        ep_hashes.append(hashlib.sha256("".join(hashes).encode()).hexdigest())
        if va_pos is not None and len(va_pos):
            if es.step(ep, score):
                stopped = True
            if ep == es.best_epoch:
                best_state, best_epoch = R._clone_state(backbone, heads), ep
            if stopped:
                break
    if va_pos is not None and len(va_pos) and best_state is not None:
        R._restore_state(backbone, heads, best_state)
        best_epoch = int(es.best_epoch)
    else:
        best_state, best_epoch = R._clone_state(backbone, heads), len(curve)
    delta = {n: float((p.detach() - before[n]).norm())
             for n, p in backbone.named_parameters() if p.requires_grad}
    frozen = [n for n, p in backbone.named_parameters() if (not p.requires_grad) and p.grad is not None]
    present = {}
    for tag in LORA_TENSORS:                                               # ★ P1-3 显式 4 张量
        hit = [n for n in gnorm if tag in n]
        if not hit:
            raise OptionBError(f"LoRA 张量缺失：{tag}")
        g, dn = float(np.mean(gnorm[hit[0]])), float(delta[hit[0]])
        if not (g > 0 and dn > 0 and math.isfinite(g)):
            raise OptionBError(f"LoRA 张量未有效更新：{tag} grad={g} delta={dn}")
        present[tag] = {"param": hit[0], "grad_mean": round(g, 6), "delta_norm": round(dn, 8)}
    need_heads = ("cls.weight", "metric.weight") if ARM_AUX[arm] == "supcon" \
        else ("cls.weight",)          # nocontrast 臂 Stream B 走 CE，metric 头按设计不参与反传
    for need in need_heads:
        if need not in hgrad or not (float(np.mean(hgrad[need])) > 0):
            raise OptionBError(f"头部张量梯度缺失/为零：{need}")
    if frozen:
        raise OptionBError(f"冻结层出现梯度：{frozen}")
    diag = {"n_lora_tensors": len(present), "lora_tensors": present,
            "n_trainable_tensors": len(delta),
            "grad_norm_mean_per_tensor": {k: round(float(np.mean(v)), 6) for k, v in gnorm.items()},
            "head_grad_norm_mean": {k: round(float(np.mean(v)), 6) for k, v in hgrad.items()},
            "param_delta_norm": {k: round(v, 8) for k, v in delta.items()},
            "all_tensors_updated": all(v > 0 for v in delta.values()),
            "frozen_with_grad": 0, "tau": ta, "lambda": lam, "tau_sim": tau_sim,
            "arm_aux": ARM_AUX[arm], "augment": do_aug,
            "augment_impl": "exp022_pixel_augment.pixel_augment" if do_aug else None,
            "dual_view_independent_generators": True,
            "n_train_batches_per_epoch": n_batches, "n_aux_batches": int(n_aux)}
    aux = {"n_pos_pairs": int(agg["n_pos"]), "n_neg_pairs": int(agg["n_neg"]),
           "n_aux_batches": int(agg["n_aux"]), "no_pos_batches": int(agg["no_pos"]),
           "no_pos_batch_ratio": round(agg["no_pos"] / max(agg["n_aux"], 1), 6),
           "valid_anchor_ratio_mean": round(agg["ratio"] / max(agg["n_aux"], 1), 6)}
    return {"curve": curve, "best_score": es.report()["best_score"], "best_epoch": int(best_epoch),
            "epochs_run": len(curve), "epochs_budget": max_epochs, "early_stop": es.report(),
            "restored_best": bool(va_pos is not None and len(va_pos) and best_state is not None),
            "monitor": R.EARLY_STOP["monitor"] if va_pos is not None else "none(outer_fixed_rounds)",
            "n_train": int(len(schedule["train_pos"])),
            "n_val": int(0 if va_pos is None else len(va_pos)),
            "state": best_state, "lora_diag": diag, "aux_diag": aux, "val_sec": round(_val_sec["sec"], 3),
            "batch_id_hashes": ep_hashes, "schedule_hash": schedule["schedule_hash"],
            "stopped_early": bool(stopped),
            "outer_guard": guard.report() if guard is not None else None}


# --------------------------------------------------------------------------- #
# 恢复键 / 断点续跑（P0-5、P1-5）
# --------------------------------------------------------------------------- #
def resume_key_ob(rec: dict) -> tuple:
    return R.resume_key(rec) + (str(rec.get("protocol_hash") or ""),)


def record_base(cfg_like: dict, *, stage: str, arm: str, seed: int, fold: str, rnd: int,
                hyper: dict, mode: dict, device: str) -> dict:
    return {"arch": ARCH_TAG_OB, "stage": stage, "arm": arm, "init": cfg_like["init"],
            "seed": int(seed), "outer_fold": str(fold), "inner_round": int(rnd),
            "hyperparams": dict(hyper), "max_epochs": int(mode.get("max_epochs", 0)),
            "weight_sha256": mode["weight_sha256"], "split_version": R.SPLIT_VERSION,
            "device": device, "is_cpu_ci_micro": bool(mode.get("is_cpu_ci_micro", False)),
            "protocol_hash": protocol_hash(), "fixture": mode.get("fixture", "real"),
            "backbone": mode.get("backbone", "real"), "precision": "fp32"}


def canonical_run_identity(rec: dict) -> str:
    """run 的 canonical 身份锚点（64 位十六进制）。

    同一 run 的 ckpt / preds / record 共用该锚点（Wave5a/F1），替代旧 `_hyper_key[:8]`
    以避免不同 hyperparams 但同前缀导致的文件名碰撞。
    """
    payload = {
        "stage": str(rec.get("stage")), "arm": str(rec.get("arm")),
        "init": str(rec.get("init")), "seed": int(rec.get("seed", -1)),
        "outer_fold": str(rec.get("outer_fold")), "inner_round": int(rec.get("inner_round", -1)),
        "hyperparams": json.dumps(rec.get("hyperparams") or {}, sort_keys=True, ensure_ascii=False),
        "max_epochs": int(rec.get("max_epochs", 0)),
        "weight_sha256": str(rec.get("weight_sha256") or ""),
        "split_version": str(rec.get("split_version") or ""),
        "device": str(rec.get("device") or ""),
        "is_cpu_ci_micro": bool(rec.get("is_cpu_ci_micro") or False),
        "protocol_hash": str(rec.get("protocol_hash") or ""),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


IDENTITY_HEX = 16


def task_identity(rec: dict) -> str:
    """**任务身份**（预登记矩阵用）：stage/arm/init/seed/fold/round(+inner 的 hyperparams)。

    不含运行期派生字段：`max_epochs`（Outer 由 Inner 选参的 best_epoch 派生）与
    Outer 的 `lr_head/tau`（同样由选参派生）——否则 Outer 记录永远无法与预登记矩阵对齐。
    """
    st = str(rec.get("stage"))
    hp = dict(rec.get("hyperparams") or {})
    if st == "outer":
        hp = {}
    payload = {
        "stage": st, "arm": str(rec.get("arm")), "init": str(rec.get("init")),
        "seed": int(rec.get("seed", -1)), "outer_fold": str(rec.get("outer_fold")),
        "inner_round": int(rec.get("inner_round", -1)),
        "hyperparams": json.dumps(hp, sort_keys=True, ensure_ascii=False),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def task_matrix_fingerprint(cfg: dict, stage: str | None = None) -> str:
    """预登记任务矩阵指纹（可按 stage 限定）。"""
    ids = sorted(task_identity(r) for r in enumerate_runs_ob(cfg)
                 if stage is None or str(r.get("stage")) == str(stage))
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def artifact_ckpt_name(rec: dict) -> str:
    return (f"ob_{rec['stage']}_{rec['arm']}_{rec['init']}_s{int(rec['seed'])}_"
            f"{rec['outer_fold']}_r{int(rec['inner_round'])}_"
            f"{canonical_run_identity(rec)[:IDENTITY_HEX]}.pt")


def artifact_preds_name(rec: dict) -> str:
    return (f"ob_outer_{rec['arm']}_s{int(rec['seed'])}_"
            f"{rec['outer_fold']}_{canonical_run_identity(rec)[:IDENTITY_HEX]}.tsv")


def artifact_spec(stage: str) -> dict:
    """逐记录 stage 判定必需产物（F1）：inner 默认无；outer 必须 ckpt+preds；smoke 必须 ckpt。"""
    st = str(stage)
    return {"ckpt_required": st in ("outer", "smoke"), "preds_required": st == "outer"}


def verify_record_artifacts(rec: dict, root=None) -> dict:
    """统一产物核验：存在 / 非空 / 字节数 / SHA256 / 根目录内（防逃逸）/ ckpt 身份一致。"""
    st = str(rec.get("stage"))
    spec = artifact_spec(st)
    out = {"stage": st, "ok": True, "errors": [],
           "ckpt_required": spec["ckpt_required"], "preds_required": spec["preds_required"],
           "ckpt": {}, "preds": {}}
    root_p = None
    if root is not None:
        try:
            root_p = Path(root).resolve()
        except OSError:
            root_p = None
    for key, required in (("ckpt", spec["ckpt_required"]), ("preds", spec["preds_required"])):
        d = rec.get(key)
        d = d if isinstance(d, dict) else {}
        alt = key.rstrip("s")
        path = d.get("path") or rec.get(f"{key}_path") or rec.get(f"{alt}_path")
        sha = d.get("sha256") or rec.get(f"{key}_sha256") or rec.get(f"{alt}_sha256")
        info = {"declared": bool(path or sha), "required": bool(required),
                "path": str(path) if path else None, "sha256": str(sha) if sha else None}
        if not path and not sha:
            if required:
                out["errors"].append(f"{st}: 缺少必需的 {key} 产物")
                out["ok"] = False
            out[key] = info
            continue
        ok = True
        if not path or not sha:
            out["errors"].append(f"{st}: {key} 声明不完整（path 与 sha256 必须同时提供）")
            out[key] = dict(info, ok=False)
            out["ok"] = False
            continue
        p = Path(str(path))
        if not p.is_file():
            out["errors"].append(f"{st}: {key} 文件不存在 {path}")
            ok = False
        else:
            size = p.stat().st_size
            info["bytes_on_disk"] = int(size)
            info["present"] = bool(size > 0)
            decl_bytes = d.get("bytes") or rec.get(f"{key}_bytes")
            if size <= 0:
                out["errors"].append(f"{st}: {key} 为空文件 {path}")
                ok = False
            if decl_bytes is not None and int(decl_bytes) != int(size):
                out["errors"].append(f"{st}: {key} 字节数不符 {size} != {decl_bytes}")
                ok = False
            got = R.sha256_file(p)
            info["sha256_recomputed"] = got
            info["sha_ok"] = bool(got == str(sha))
            if got != str(sha):
                out["errors"].append(f"{st}: {key} SHA256 不匹配 {path}")
                ok = False
            if root_p is not None:
                rp = p.resolve()
                if not (rp == root_p or rp.is_relative_to(root_p)):
                    out["errors"].append(f"{st}: {key} 越出运行根目录 {rp}")
                    ok = False
        info["ok"] = bool(ok)
        out[key] = info
        out["ok"] = out["ok"] and ok
    if st == "outer" and out.get("ckpt", {}).get("ok"):
        try:
            payload = R.load_ckpt(Path(str(out["ckpt"]["path"])))
            cfg_in = payload.get("config") or {}
            for k in ("stage", "arm", "init", "seed", "outer_fold", "inner_round"):
                if k in cfg_in and str(cfg_in[k]) != str(rec.get(k)):
                    out["errors"].append(f"ckpt 内嵌配置 {k} 不一致：{cfg_in[k]} != {rec.get(k)}")
            if isinstance(cfg_in.get("hyperparams"), dict) and \
                    json.dumps(cfg_in["hyperparams"], sort_keys=True) != \
                    json.dumps(rec.get("hyperparams") or {}, sort_keys=True):
                out["errors"].append("ckpt 内嵌 hyperparams 与记录不一致")
        except Exception as e:                                        # noqa: BLE001
            out["errors"].append(f"ckpt 反序列化失败：{type(e).__name__}: {e}")
    if out["errors"]:
        out["ok"] = False
    return out


def _artifacts_ok(r: dict, root=None) -> bool:
    """记录声明的 ckpt / preds 必须存在、非空、字节数/SHA256 匹配且不越界（F1 统一内核）。"""
    return bool(verify_record_artifacts(dict(r), root).get("ok"))


def load_done_ob(jsonl: Path, root=None) -> set:
    """P0-4.5 / F1：全产物校验（按 stage 判定必需产物）+ 同一 13 元键重复 ok 立即 Fail-Closed。"""
    if not Path(jsonl).exists():
        return set()
    seen, out = {}, set()
    for r in R.load_records(jsonl):
        if r.get("status") != "ok" or r.get("arch") != ARCH_TAG_OB:
            continue
        if str(r.get("protocol_hash") or "") != protocol_hash():
            continue
        try:
            k = resume_key_ob(dict(r))
        except (KeyError, TypeError, ValueError):
            continue
        if k in seen:
            raise OptionBError(f"重复 status=ok 记录（同一 13 元恢复键）：{str(k)[:120]}")
        seen[k] = r
        if _artifacts_ok(r, root):
            out.add(k)
    return out


# --------------------------------------------------------------------------- #
# Wave5a · F2：原子提交 / 隔离区 / 单写入者锁 / 双层预算 / 正式 stage_meta
# --------------------------------------------------------------------------- #
CUMULATIVE_BUDGET_SEC = 306000.0      # 85h
WINDOW_BUFFER_SEC = 1800.0            # 30min 缓冲
BUDGET_WARN_SEC = 270000.0            # 75h 预警
STOP_WINDOW = "window_budget"
STOP_CUMULATIVE = "cumulative_budget"
LOCK_NAME = ".optionb_write.lock"
WINDOW_HISTORY = "window_history.jsonl"
STAGE_META_VERSION = "exp022_optionb_stage_meta_v2"


def atomic_write_bytes(dst: Path, data: bytes) -> dict:
    """原子落盘：写临时文件 → 校验非空与 SHA256 → `os.replace` 重命名。"""
    dst = Path(dst)
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.write_bytes(data)
    size = int(tmp.stat().st_size)
    if size <= 0:
        tmp.unlink(missing_ok=True)
        raise OptionBError(f"原子写产物为空：{dst}")
    sha = hashlib.sha256(data).hexdigest()
    os.replace(tmp, dst)
    return {"bytes": size, "sha256": sha}


def quarantine_orphans(dirs: dict) -> list:
    """恢复时把孤立临时文件/未完成事务移入 quarantine/（绝不覆盖、绝不追加第二条同键 ok）。"""
    qroot = Path(dirs["root"]) / "quarantine"
    moved = []
    for sub in ("ckpt", "preds"):
        d = Path(dirs[sub])
        if not d.is_dir():
            continue
        for f in sorted(list(d.glob("*.tmp")) + list(d.glob("*.partial"))):
            qroot.mkdir(parents=True, exist_ok=True)
            tgt = qroot / f"{time.strftime('%Y%m%dT%H%M%S')}__{f.name}"
            try:
                os.replace(f, tgt)
                moved.append(str(tgt))
            except OSError:
                continue
    return moved


class single_writer_lock:
    """正式输出根的单写入者文件锁（fcntl.flock，非阻塞；第二写入者立即失败）。"""

    def __init__(self, root) -> None:
        self.root = Path(root)
        self.path = self.root / LOCK_NAME
        self.fh = None
        self.acquired = False

    def __enter__(self):
        self.root.mkdir(parents=True, exist_ok=True)
        self.fh = self.path.open("a+", encoding="utf-8")
        try:
            import fcntl
            fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.acquired = True
        except ImportError:                                            # 非 POSIX：退化为无锁
            self.acquired = False
        except OSError as e:
            self.fh.close()
            self.fh = None
            raise OptionBError(f"输出根已被另一写入进程锁定：{self.path}（{e}）")
        if self.fh is not None:
            self.fh.seek(0)
            self.fh.truncate()
            self.fh.write(json.dumps({"pid": os.getpid(), "at": time.strftime("%F %T"),
                                      "acquired": self.acquired}, ensure_ascii=False) + "\n")
            self.fh.flush()
        return self

    def __exit__(self, *exc) -> None:
        if self.fh is None:
            return
        try:
            if self.acquired:
                import fcntl
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
        except Exception:                                              # noqa: BLE001
            pass
        self.fh.close()
        self.fh = None


def cumulative_used_sec(records: list) -> float:
    """累计实际运行耗时（含失败/中断；不含自然日等待）——取 record.timing_breakdown.wall_sec。"""
    total = 0.0
    for r in records:
        tb = r.get("timing_breakdown") or {}
        v = tb.get("wall_sec")
        if v is None:
            v = r.get("seconds")
        if v is not None and math.isfinite(float(v)):
            total += max(0.0, float(v))
    return total


def estimate_run_sec(records: list, stage: str, default: float = 900.0) -> float:
    """保守单 run 耗时估计：取同阶段已成功记录 wall_sec 的中位数，缺省 900s。"""
    vals = []
    for r in records:
        if str(r.get("stage")) != str(stage) or r.get("status") != "ok":
            continue
        tb = r.get("timing_breakdown") or {}
        v = tb.get("wall_sec", r.get("seconds"))
        if v is not None and math.isfinite(float(v)) and float(v) > 0:
            vals.append(float(v))
    if not vals:
        return float(default)
    vals.sort()
    return float(vals[len(vals) // 2])


def budget_decision(*, cumulative_used: float, window_start_ts: float,
                    window_deadline_ts: float | None, window_max_sec: float | None,
                    buffer_sec: float, budget_sec: float, est_next_sec: float) -> tuple:
    """双层预算门禁：返回 (可以继续?, stop_reason, 诊断)。"""
    now = time.time()
    deadline = None
    if window_deadline_ts:
        deadline = float(window_deadline_ts)
    elif window_max_sec:
        deadline = float(window_start_ts) + float(window_max_sec)
    diag = {"now": now, "window_deadline": deadline, "buffer_sec": float(buffer_sec),
            "est_next_sec": float(est_next_sec), "cumulative_used": float(cumulative_used),
            "budget_sec": float(budget_sec)}
    if deadline is not None and now + float(buffer_sec) + float(est_next_sec) > deadline:
        diag["remaining_window"] = round(deadline - now, 1)
        return False, STOP_WINDOW, diag
    if float(cumulative_used) + float(est_next_sec) > float(budget_sec):
        diag["remaining_budget"] = round(float(budget_sec) - float(cumulative_used), 1)
        return False, STOP_CUMULATIVE, diag
    return True, "", diag


def _dep_versions() -> dict:
    import platform
    v = {"python": platform.python_version(), "torch": str(torch.__version__),
         "cuda_torch": str(torch.version.cuda)}
    for m in ("peft", "numpy", "transformers"):
        try:
            v[m] = str(getattr(__import__(m), "__version__", "?"))
        except Exception:                                              # noqa: BLE001
            v[m] = "MISSING"
    return v


def _stage1_v2_sha() -> str:
    """实际生产 `stage1_v2.py` 原始字节 SHA256（不做 BOM 规范化）。"""
    import stage1_v2 as S1
    return R.sha256_file(Path(S1.__file__).resolve())


def build_formal_stage_meta(cfg: dict, mode: dict, window_id: str) -> dict:
    """F2：首次正式启动时冻结的 stage_meta（跨窗口绝不覆盖）。"""
    man = json.loads((HERE / "exp022_weights_manifest.json").read_text(encoding="utf-8"))
    wb = R.weight_binding(man, cfg["init"])
    split_manifest = Path(getattr(R, "E20", HERE)) / "exp020_split_manifest.json"
    return {
        "meta": {"arch": STAGE_META_VERSION, "mode": "batch_optionb_formal",
                 "frozen_at": time.strftime("%F %T"), "window_id": str(window_id),
                 "note": "首次正式启动冻结；跨窗口只校验不覆盖（F2）"},
        "runner": {"sha256": R.sha256_file(Path(__file__).resolve()),
                   "base_runner_sha256": R.sha256_file(HERE / "exp022_runner.py"),
                   "pixel_augment_sha256": R.sha256_file(HERE / "exp022_pixel_augment.py"),
                   "stage1_v2_sha256_raw": _stage1_v2_sha()},
        "config": {"path": str(active_config_path()),
                   "sha256": R.sha256_file(active_config_path()),
                   "task_matrix_inner": task_matrix_fingerprint(cfg, "inner"),
                   "task_matrix_outer": task_matrix_fingerprint(cfg, "outer"),
                   "n_inner_runs": len([r for r in enumerate_runs_ob(cfg) if r["stage"] == "inner"]),
                   "n_outer_runs": len([r for r in enumerate_runs_ob(cfg) if r["stage"] == "outer"])},
        "assets": {"split_manifest_sha256": R.sha256_file(split_manifest)
                   if Path(split_manifest).is_file() else None,
                   "weight_name": str(wb.get("weight_name")),
                   "weight_sha256": str(wb.get("weight_sha256")),
                   "split_version": str(R.SPLIT_VERSION)},
        "env": {"deps": _dep_versions(),
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                "device_map": {"runner_device": mode.get("device"),
                               "cuda_device_count": int(torch.cuda.device_count())
                               if torch.cuda.is_available() else 0},
                "precision": "fp32",
                "bs": int(mode.get("bs") or LOCK_OB["bs"]),
                "max_epochs": int(mode.get("max_epochs") or LOCK_OB["epochs"]),
                "patience": int(mode.get("patience") or 3)},
        "protocol": {"hash": protocol_hash(), "fingerprint": protocol_fingerprint(),
                     "resume_key_arity": 13},
        "budget": {"cumulative_budget_sec": float(CUMULATIVE_BUDGET_SEC),
                   "cumulative_budget_h": round(CUMULATIVE_BUDGET_SEC / 3600, 2),
                   "warn_sec": float(BUDGET_WARN_SEC)},
    }


def assert_stage_meta_frozen(doc: dict, cfg: dict, mode: dict) -> None:
    """F2 Fail-Closed：恢复时核验 stage_meta 与当前代码/配置/权重/环境逐位一致。"""
    cur = build_formal_stage_meta(cfg, mode, doc.get("meta", {}).get("window_id", ""))
    errs = []
    for sec, keys in (("runner", ("sha256", "base_runner_sha256", "pixel_augment_sha256",
                                  "stage1_v2_sha256_raw")),
                      ("config", ("sha256", "task_matrix_inner", "task_matrix_outer",
                                  "n_inner_runs", "n_outer_runs")),
                      ("assets", ("weight_sha256", "split_version", "split_manifest_sha256")),
                      ("protocol", ("hash",))):
        old, new = doc.get(sec) or {}, cur.get(sec) or {}
        for k in keys:
            if str(old.get(k)) != str(new.get(k)):
                errs.append(f"{sec}.{k}: {str(old.get(k))[:16]}!={str(new.get(k))[:16]}")
    if errs:
        raise OptionBError("stage_meta 与当前代码/配置/权重/环境不一致（拒绝恢复）：" + "; ".join(errs[:6]))


def ensure_formal_stage_meta(dirs: dict, cfg: dict, mode: dict, window_id: str) -> dict:
    """首次创建（原子写）；已存在则只校验、绝不覆盖。"""
    p = Path(dirs["stage_meta"])
    if p.exists():
        doc = json.loads(p.read_text(encoding="utf-8"))
        if str((doc.get("meta") or {}).get("arch")) != STAGE_META_VERSION:
            raise OptionBError(f"stage_meta 版本不符（拒绝复用旧格式）：{p}")
        assert_stage_meta_frozen(doc, cfg, mode)
        return doc
    doc = build_formal_stage_meta(cfg, mode, window_id)
    atomic_write_bytes(p, (json.dumps(doc, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
    return doc


def append_window_history(dirs: dict, entry: dict) -> None:
    """F2：只追加的 window_history.jsonl。"""
    p = Path(dirs["root"]) / WINDOW_HISTORY
    line = json.dumps(entry, ensure_ascii=False, sort_keys=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_window_history(dirs: dict) -> list:
    p = Path(dirs["root"]) / WINDOW_HISTORY
    if not p.exists():
        return []
    out = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s:
            continue
        try:
            out.append(json.loads(s))
        except json.JSONDecodeError:
            continue
    return out


def resume_preflight(dirs: dict, cfg: dict, mode: dict, stage: str) -> dict:
    """F2 Fail-Closed 恢复预检：矩阵归属 / 13 元键 / 产物完整 / 无重复 / 无 CI-Smoke 混入 / 设备一致。"""
    jsonl = Path(dirs["jsonl"])
    recs = R.load_records(jsonl) if jsonl.exists() else []
    ok = [r for r in recs if r.get("status") == "ok" and r.get("arch") == ARCH_TAG_OB]
    expected = {task_identity(r) for r in enumerate_runs_ob(cfg) if str(r["stage"]) == str(stage)}
    errs = []
    seen = set()
    for r in ok:
        if bool(r.get("is_cpu_ci_micro")):
            errs.append(f"CPU-CI 记录混入正式账本：{r.get('arm')}")
        if str(r.get("stage")) not in ("inner", "outer"):
            continue
        k = resume_key_ob(dict(r))
        if k in seen:
            errs.append(f"重复 ok 记录：{str(k)[:80]}")
        seen.add(k)
        if task_identity(dict(r)) not in expected:
            errs.append(f"记录不属于预登记矩阵：{r.get('stage')}/{r.get('arm')}/s{r.get('seed')}"
                        f"/{r.get('outer_fold')}/r{r.get('inner_round')}")
        v = verify_record_artifacts(dict(r), dirs["root"])
        if not v["ok"]:
            errs.append(f"产物不完整：{v['errors'][:2]}")
        if str(r.get("device")) != str(mode.get("device")):
            errs.append(f"设备不一致：{r.get('device')} != {mode.get('device')}")
    if errs:
        raise OptionBError("恢复预检失败（Fail-Closed）：" + "; ".join(errs[:6]))
    return {"n_records": len(recs), "n_ok": len(ok), "n_expected_for_stage": len(expected),
            "quarantined": quarantine_orphans(dirs)}


def _grid_expect(cfg: dict, n_rounds: int = 3) -> set:
    lrs = [float(v) for v in cfg["grid"]["hyperparams"]["lr_head"]]
    taus = [float(v) for v in cfg["grid"]["hyperparams"]["tau"]]
    return {(round(lr, 10), round(ta, 10), int(r)) for lr in lrs for ta in taus
            for r in range(int(n_rounds))}


def _check_global_consistency(own: list, mode: str) -> dict:
    """P0-4.3：24 条**全局**统一属性（严禁按组各自判断）。"""
    if not own:
        raise R.InnerSelectionError("内层记录为空")
    want_dev = {"cuda:0"} if mode == "production" else {"cpu", "cuda:0"}
    devs = {str(r.get("device")) for r in own}
    if mode == "production" and devs != {"cuda:0"}:
        raise R.InnerSelectionError(f"正式选参要求全部 device=cuda:0，实得 {sorted(devs)}")
    if devs - want_dev:
        raise R.InnerSelectionError(f"非法设备集合：{sorted(devs)}")
    fix = {str(r.get("fixture")) for r in own}
    bck = {str(r.get("backbone")) for r in own}
    ph = {str(r.get("protocol_hash")) for r in own}
    sv = {str(r.get("split_version")) for r in own}
    me = {int(r.get("max_epochs", 0)) for r in own}
    micro = {bool(r.get("is_cpu_ci_micro")) for r in own}
    sha = {str(r.get("weight_sha256")) for r in own}
    if mode == "production":
        if fix != {"real"} or bck != {"real"}:
            raise R.InnerSelectionError(f"正式选参要求 real 数据/主干，实得 {fix}/{bck}")
        if micro != {False}:
            raise R.InnerSelectionError("正式选参禁止 CPU-CI 微切片记录")
        if me != {int(LOCK_OB["epochs"])}:
            raise R.InnerSelectionError(f"正式选参要求 max_epochs={LOCK_OB['epochs']}，实得 {me}")
        for v in sha:
            if not (len(v) == 64 and all(c in "0123456789abcdef" for c in v.lower())):
                raise R.InnerSelectionError(f"weight_sha256 非法：{v!r}")
    if len(ph) != 1 or ph != {protocol_hash()}:
        raise R.InnerSelectionError(f"协议指纹不一致：{sorted(ph)[:3]}")
    if len(sv) != 1:
        raise R.InnerSelectionError(f"split_version 不一致：{sv}")
    return {"devices": sorted(devs), "fixtures": sorted(fix), "backbones": sorted(bck),
            "max_epochs": sorted(me), "protocol_hash": sorted(ph)[0], "n_global_checked": len(own)}


def selection_mode(cfg: dict) -> str:
    """F3：选参执行模式由**当前配置**决定（sources>=4 且 seeds>=3 ⇒ production），
    不再信任 selection.json 里记录的 mode 字段。"""
    return "production" if (len(cfg.get("sources", [])) >= 4
                            and len(cfg.get("seeds", [])) >= 3) else "cpu_ci"


def select_inner_params_ob(records, arm, seed, init, fold, n_rounds=3, cfg=None,
                           mode: str | None = None) -> dict:
    """P0-4.2/4.3：精确 8×3 候选矩阵 + inner_val 映射 + 24 条全局一致性。"""
    cfg = cfg or load_config()
    mode = mode or selection_mode(cfg)
    own = [r for r in records
           if r.get("status") == "ok" and r.get("stage") == "inner"
           and r.get("arch") == ARCH_TAG_OB and r.get("arm") == arm
           and str(r.get("init")) == str(init) and int(r.get("seed", -1)) == int(seed)
           and str(r.get("outer_fold")) == str(fold)]
    if not own:
        raise R.InnerSelectionError(f"内层记录缺失：{arm} s{seed} fold={fold}")
    cons = _check_global_consistency(own, mode)
    dev = [s for s in R.SOURCES if s != str(fold)]
    want = _grid_expect(cfg, n_rounds)
    got = {(round(float(r["hyperparams"]["lr_head"]), 10), round(float(r["hyperparams"]["tau"]), 10),
            int(r["inner_round"])) for r in own}
    if got != want:
        miss, extra = sorted(want - got)[:3], sorted(got - want)[:3]
        raise R.InnerSelectionError(f"候选矩阵不符：缺 {miss} 多 {extra}")
    for r in own:
        exp_iv = dev[int(r["inner_round"]) % len(dev)]
        if str(r.get("inner_val")) != str(exp_iv):
            raise R.InnerSelectionError(
                f"inner_val 映射错误：round={r['inner_round']} 应 {exp_iv} 实得 {r.get('inner_val')}")
        if r.get("score") is None:
            raise R.InnerSelectionError("存在缺 score 的内层记录")
    keys = [resume_key_ob(r) for r in own]
    if len(set(keys)) != len(keys):
        raise R.InnerSelectionError("内层记录存在重复 13 元恢复键")
    if len(own) != len(want):
        raise R.InnerSelectionError(f"内层记录数 {len(own)} != {len(want)}")
    by_h = defaultdict(list)
    for r in own:
        by_h[R._hyper_key(r["hyperparams"])].append(r)
    means = {k: float(np.mean([float(r["score"]) for r in rs])) for k, rs in by_h.items()}
    h_star = max(means, key=lambda k: (means[k], -float(json.loads(k).get("lr_head", 0.0)),
                                       -float(json.loads(k).get("tau", 0.0))))
    sel = sorted(by_h[h_star], key=lambda r: int(r["inner_round"]))
    ep = defaultdict(list)
    for r in sel:
        for c in (r.get("curve") or []):
            if c.get("score") is not None:
                ep[int(c["epoch"])].append(float(c["score"]))
    mean_ep = {e: float(np.mean(v)) for e, v in ep.items()}
    best_epoch = max(mean_ep, key=lambda e: (mean_ep[e], -e)) if mean_ep \
        else int(round(float(np.mean([int(r["best_epoch"]) for r in sel]))))
    hp = json.loads(h_star)
    return {"arm": arm, "init": init, "seed": int(seed), "outer_fold": str(fold),
            "lr_head": float(hp["lr_head"]), "tau": float(hp.get("tau", 0.0)),
            "best_epoch": int(best_epoch), "hyperparams": hp,
            "mean_score": round(means[h_star], 6),
            "combo_means": {k: round(v, 6) for k, v in means.items()},
            "epoch_means": {str(k): round(v, 6) for k, v in sorted(mean_ep.items())},
            "n_records": len(own), "n_rounds_required": int(n_rounds),
            "n_combos_required": len({k[:2] for k in want}), "source": "inner_jsonl",
            "protocol_hash": protocol_hash(), "fail_closed": True, "mode": mode,
            "global_consistency": cons}


def inner_jsonl_digest(dirs: dict) -> str | None:
    """P0-4.4/P0-7：**Inner 记录摘要**（只取 `stage=inner` 的 JSONL 行，规范化后 sha256）。

    不用整文件 sha256：Outer 阶段会往同一个 `runs.jsonl` 追加自己的记录，整文件哈希在
    「Outer 第一条记录落盘后」即自我失效，导致第二条 Outer 起全部被判「陈旧」而崩溃
    （Wave4 实跑复现：`selection.json 与当前 Inner runs.jsonl 哈希不符`）。
    只摘要 Inner 记录后：Inner 的任何新增/改写/删除仍会改变摘要（防陈旧/防篡改），
    而 Outer 的正常追加不再误伤。
    """
    p = Path(dirs["jsonl"])
    if not p.exists():
        return None
    h, n = hashlib.sha256(), 0
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
        except json.JSONDecodeError:
            continue
        if str(rec.get("stage")) != "inner":
            continue
        h.update(json.dumps(rec, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        h.update(b"\n")
        n += 1
    return h.hexdigest() if n else None


def write_selection_ob(dirs: dict, records: list, cfg: dict, mode: str | None = None) -> dict:
    """P0-4.4：selection.json 绑定协议指纹 + 当前 Inner 记录摘要。"""
    sels = {}
    for arm in cfg["arms"]:
        for seed in cfg["seeds"]:
            for fold in cfg["sources"]:
                k = f"{arm}|s{seed}|{fold}"
                try:
                    sels[k] = select_inner_params_ob(records, arm, seed, cfg["init"], fold,
                                                     mode=mode)
                except R.InnerSelectionError as e:
                    sels[k] = {"error": str(e)}
    doc = {"meta": {"arch": ARCH_TAG_OB + "_selection", "at": time.strftime("%F %T"),
                    "n_entries": len(sels), "protocol_fingerprint": protocol_fingerprint(),
                    "protocol_hash": protocol_hash(),
                    "inner_jsonl_digest_scheme": "inner_records_v2",
                    "inner_jsonl_sha256": inner_jsonl_digest(dirs),
                    "mode": selection_mode(cfg), "resume_key_arity": 13,
                    "task_matrix_inner": task_matrix_fingerprint(cfg, "inner"),
                    "task_matrix_outer": task_matrix_fingerprint(cfg, "outer")},
           "selections": sels}
    guard_ob(dirs["selection"], dirs["root"]).write_text(
        json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return doc


def resolve_outer_selection_ob(dirs: dict, arm: str, seed: int, fold: str,
                               mode: str | None = None) -> dict:
    """P0-4.4 / F3：Outer 启动前重验 selection.json（哈希 + 重推导逐一比对）。

    `mode` 由**当前调用参数**决定（`stage_outer` 传入自身的正式/CI 模式）；
    缺省时才退回 `selection_mode(cfg)`——**绝不**采用 selection.json 自述的 mode。
    """
    p = Path(dirs["selection"])
    if not p.exists():
        raise R.InnerSelectionError(f"selection.json 不存在（须先跑 --stage select）：{p}")
    doc = json.loads(p.read_text(encoding="utf-8"))
    meta = doc.get("meta") or {}
    if meta.get("protocol_hash") != protocol_hash() or \
            (meta.get("protocol_fingerprint") or {}) != protocol_fingerprint():
        raise R.InnerSelectionError("selection.json 协议指纹与当前不一致（陈旧或被篡改）")
    cur = inner_jsonl_digest(dirs)
    if not cur or meta.get("inner_jsonl_sha256") != cur:
        raise R.InnerSelectionError("selection.json 与当前 Inner 记录摘要不符（陈旧）")
    cfg = load_config()
    if str(meta.get("task_matrix_inner")) != task_matrix_fingerprint(cfg, "inner"):
        raise R.InnerSelectionError("selection.json 任务矩阵指纹与当前 Inner 矩阵不一致（陈旧）")
    k = f"{arm}|s{seed}|{fold}"
    stored = (doc.get("selections") or {}).get(k)
    if not stored:
        raise R.InnerSelectionError(f"selection 缺条目：{k}")
    if "error" in stored:
        raise R.InnerSelectionError(f"selection 条目为错误：{k} -> {stored['error']}")
    recs = R.load_records(dirs["jsonl"])
    # F3：重推导模式由**当前调用参数**决定，**不再信任** selection.json 声明的 mode
    use_mode = str(mode or selection_mode(cfg))
    fresh = select_inner_params_ob(recs, arm, seed, cfg["init"], fold, mode=use_mode)
    for kk in ("lr_head", "tau", "best_epoch"):
        if abs(float(fresh[kk]) - float(stored[kk])) > 1e-12:
            raise R.InnerSelectionError(
                f"selection.json 与重推导不一致（{kk}：{stored[kk]} vs {fresh[kk]}）")
    return fresh


def assert_smoke_lock_ob(opts: dict, cfg: dict) -> dict:
    errs = []
    micro = bool(opts.get("cpu_ci_micro_slice"))
    dev = str(opts.get("device") or "cpu")
    root = opts.get("sandbox_root")
    n_tr, n_va = int(opts.get("n_train") or 0), int(opts.get("n_val") or 0)
    bs = int(opts["bs"]) if opts.get("bs") is not None else LOCK_OB["bs"]
    pat = int(opts["patience"]) if opts.get("patience") is not None else 3
    me = int(opts.get("max_epochs") or 0)
    tau = opts.get("smoke_tau")
    if me not in (0, 1):
        errs.append(f"Smoke 锁定 1 epoch，拒绝 max_epochs={me}")
    if tau is not None and float(tau) != 1.0:
        errs.append(f"Smoke 锁定 tau=1.0，拒绝 tau={tau}")
    if bs != LOCK_OB["bs"]:
        errs.append(f"Smoke 锁定 bs={LOCK_OB['bs']}，拒绝 bs={bs}")
    if pat != 3:
        errs.append(f"Smoke 锁定 patience=3，拒绝 patience={pat}")
    if int(opts.get("seed") or 42) != 42:
        errs.append("Smoke 锁定 seed=42")
    if str(opts.get("outer_fold") or "X") != "X":
        errs.append("Smoke 锁定 outer_fold=X")
    if str(opts.get("inner_val") or "G") != "G":
        errs.append("Smoke 锁定 inner_val=G")
    if opts.get("limit"):
        errs.append("Smoke 禁止 --limit")
    if micro:
        if dev.startswith("cuda"):
            errs.append(f"CPU-CI 切片禁止 cuda 设备：{dev}")
        if not root:
            errs.append("CPU-CI 切片必须显式 --sandbox-root")
        else:
            r = Path(root).resolve()
            if r in (Path(OUT_ROOT).resolve(), Path(SMOKE_ROOT).resolve()):
                errs.append(f"CPU-CI 切片禁止写生产目录：{r}")
            if not is_within(r, HERE):
                errs.append(f"CPU-CI 沙箱必须位于 EXP022 之下：{r}")
        if n_tr <= 0 or n_va <= 0:
            errs.append(f"CPU-CI 切片要求 n_train>0 且 n_val>0（实得 {n_tr}/{n_va}）")
    else:
        if dev != "cuda:0":
            errs.append(f"生产 Smoke 锁定 device=cuda:0，拒绝 {dev}")
        if root:
            errs.append("生产 Smoke 禁止 --sandbox-root")
        if n_tr != 0 or n_va != 0:
            errs.append(f"生产 Smoke 使用全量 Inner Train/Val，拒绝 n_train={n_tr} n_val={n_va}")
    if not micro:
        if str(opts.get("fixture") or "real") != "real":
            errs.append(f"生产 Smoke 禁止合成数据：fixture={opts.get('fixture')}")
        if str(opts.get("backbone") or "real") != "real":
            errs.append(f"生产 Smoke 禁止 tiny 主干：backbone={opts.get('backbone')}")
    if errs:
        raise SmokeLockErrorOB("; ".join(errs))
    return {"locked": True, "mode": "cpu_ci_micro_slice" if micro else "production_smoke",
            "device": dev, "is_cpu_ci_micro": micro, "seed": 42, "outer_fold": "X",
            "inner_val": "G", "max_epochs": 1, "bs": bs, "patience": pat,
            "n_train": n_tr, "n_val": n_va, "tau": 1.0,
            "arms": list(cfg["arms"]), "n_runs": len(smoke_runs_ob(cfg)),
            "root": (str(Path(root).resolve()) if micro else "runs_optionb_smoke")}



# --------------------------------------------------------------------------- #
# M2：生产 Smoke 单折隔离划分（Outer X 标签哨兵化，两臂共享同一隔离数据）
# --------------------------------------------------------------------------- #
# EXP020 冻结划分 · Outer X 期望契约（供生产 Smoke 与 GPU 前审计逐一核对）
SMOKE_ISO_EXPECT = {"fold": "X", "outer_x_query_positions": 2728,
                    "outer_x_train_ids_n": 5957, "inner_train_ids_n": 3548,
                    "inner_val_ids_n": 2426, "inner_val_source": "G",
                    "inner_val_sources": ["G", "H", "L"]}


def smoke_split_isolated(fold: str = "X") -> tuple:
    """生产 Smoke 专用：`load_outer_x_isolated → build_outer_x_split → inner_index(folds=[fold])`。

    只重建 Outer `fold` 单折（outer + 3 个 inner），**绝不**调用全折 `reconstruct_splits`；
    返回 `(sd_iso, split, idx, iso_meta)`，其中 `sd_iso` 的 Outer 标签已物理替换为哨兵值。
    """
    fold = str(fold)
    sd_iso, iso_meta = R.load_outer_x_isolated()
    split = R.build_outer_x_split(sd_iso, fold=fold)
    idx = R.inner_index(split, folds=[fold])
    return sd_iso, split, idx, iso_meta


def assert_smoke_iso_contract(sd_iso, split, idx, iso_meta, fold: str = "X") -> dict:
    """生产 Smoke 隔离契约硬校验（M2）：任一不符立即 Fail-Closed，绝不静默降级。

    期望（EXP020 冻结划分 · Outer X）：Outer X query **2728**（标签全量哨兵 `-999999`）、
    Outer Train Query **5957**（来源 G+H+L）、Inner Train **3548**（来源 H+L）、
    Inner Val **2426**（来源 **G**）、inner_val 顺序 `['G','H','L']`。
    """
    fold = str(fold)
    S = int(PA.SENTINEL_LABEL)
    fo, qy = np.asarray(sd_iso["fo"]), np.asarray(sd_iso["qy"])
    x_pos = np.flatnonzero(fo == fold)
    outer_ent = R.outer_entry(split, fold)
    outer_ids = np.asarray(outer_ent["outer_ids"], dtype=np.int64)
    train_ids = np.asarray(outer_ent["train_ids"], dtype=np.int64)
    groups = [e for e in split.get("inner", []) if str(e.get("outer")) == fold]
    vals = [str(e["inner_val"]) for e in groups]
    r0 = idx.get((fold, 0)) or {}
    r0_train = np.asarray(r0.get("train_ids", []), dtype=np.int64)
    r0_val = np.asarray(r0.get("val_ids", []), dtype=np.int64)
    iso = dict(iso_meta or {})
    report = {"fold": fold, "sentinel": S,
              "outer_x_query_positions": int(outer_ids.size),
              "outer_x_positions_in_sd": int(x_pos.size),
              "outer_x_all_labels_sentinelized": bool(x_pos.size and np.all(qy[x_pos] == S)),
              "outer_x_train_ids_n": int(train_ids.size),
              "inner_groups": len(groups), "inner_val_sources": vals,
              "inner_train_ids_n": int(r0_train.size), "inner_val_ids_n": int(r0_val.size),
              "inner_val_source": str(r0.get("inner_val")),
              "iso_meta": iso, "expected": dict(SMOKE_ISO_EXPECT)}
    errs = []
    if not report["outer_x_all_labels_sentinelized"]:
        errs.append(f"Outer {fold} 标签未全量哨兵化（{S}）")
    if int(iso.get("sentinel", S)) != S:
        errs.append(f"iso_meta 哨兵值 {iso.get('sentinel')} != {S}")
    if int(iso.get("outer_x_query_positions", -1)) != report["outer_x_query_positions"]:
        errs.append("iso_meta 与 split 的 Outer X 位置数不一致")
    if report["outer_x_query_positions"] != SMOKE_ISO_EXPECT["outer_x_query_positions"]:
        errs.append(f"Outer X 位置数 {report['outer_x_query_positions']} != "
                    f"{SMOKE_ISO_EXPECT['outer_x_query_positions']}")
    if report["outer_x_train_ids_n"] != SMOKE_ISO_EXPECT["outer_x_train_ids_n"]:
        errs.append(f"Outer Train_Query {report['outer_x_train_ids_n']} != "
                    f"{SMOKE_ISO_EXPECT['outer_x_train_ids_n']}")
    if vals != SMOKE_ISO_EXPECT["inner_val_sources"]:
        errs.append(f"inner_val 顺序 {vals} != {SMOKE_ISO_EXPECT['inner_val_sources']}")
    if report["inner_val_source"] != SMOKE_ISO_EXPECT["inner_val_source"]:
        errs.append(f"inner_val 来源 {report['inner_val_source']} != "
                    f"{SMOKE_ISO_EXPECT['inner_val_source']}")
    if report["inner_train_ids_n"] != SMOKE_ISO_EXPECT["inner_train_ids_n"]:
        errs.append(f"Inner Train {report['inner_train_ids_n']} != "
                    f"{SMOKE_ISO_EXPECT['inner_train_ids_n']}")
    if report["inner_val_ids_n"] != SMOKE_ISO_EXPECT["inner_val_ids_n"]:
        errs.append(f"Inner Val {report['inner_val_ids_n']} != {SMOKE_ISO_EXPECT['inner_val_ids_n']}")
    if set(outer_ids.tolist()) & set(train_ids.tolist()):
        errs.append("Outer train/test 位置重叠")
    for e in groups:
        if set(outer_ids.tolist()) & set(np.asarray(e["val_ids"]).tolist()):
            errs.append(f"Outer 测试位置泄漏进 inner_val={e['inner_val']}")
    if errs:
        raise OptionBError("Smoke 单折隔离契约不符：" + "; ".join(errs))
    report["contract"] = "PASS"
    return report


# --------------------------------------------------------------------------- #
# P0-2：运行时真读拦截器 + provider-aware 推理；P0-3：递归 Checkpoint 比较
# --------------------------------------------------------------------------- #
REAL_READS = {"real_image_reads": 0, "real_split_reads": 0, "real_weight_reads": 0,
              "blocked_real_read_attempts": 0}
_GUARD = {"installed": False}


def install_real_read_guard() -> dict:
    if _GUARD["installed"]:
        return REAL_READS

    def _block(tag):
        def _f(*a, **k):
            REAL_READS[tag] += 1
            REAL_READS["blocked_real_read_attempts"] += 1
            raise OptionBError(f"FORBIDDEN: real data read blocked ({tag})")
        return _f

    import stage1_v2 as S1
    img_cache = str(S1.IMG_CACHE)
    PA.load_real_u8 = _block("real_image_reads")
    R.predict_positions = _block("real_image_reads")
    R.extract_features_eval = _block("real_image_reads")
    R._patches_mean = _block("real_image_reads")
    R.weight_binding = _block("real_weight_reads")
    orig_np_load = np.load

    def _np_load(file, *a, **k):
        sp = str(file)
        if img_cache in sp or sp.endswith("stage1_v2_split.npz") or "manifest" in sp:
            REAL_READS["real_split_reads"] += 1
            REAL_READS["blocked_real_read_attempts"] += 1
            raise OptionBError(f"FORBIDDEN: real np.load blocked ({sp})")
        return orig_np_load(file, *a, **k)

    np.load = _np_load
    _GUARD["installed"] = True

    import atexit
    def _dump():
        out = os.environ.get("EXP022_OB_READS_OUT")
        if out:
            Path(out).write_text(json.dumps(reads_report(), ensure_ascii=False) + "\n",
                                 encoding="utf-8")
    atexit.register(_dump)
    return REAL_READS


def reads_report() -> dict:
    return dict(REAL_READS, guard_installed=_GUARD["installed"])


def predict_positions_ob(backbone, heads, provider, positions, labels, device="cpu", bs=32) -> dict:
    """provider-aware 推理：eval + no_grad + 无增强前处理（契约与冻结 predict_positions 一致）。"""
    positions = np.asarray(positions, dtype=np.int64)
    backbone.eval()
    heads.eval()
    idx = []
    with torch.no_grad():
        for s0 in range(0, len(positions), int(bs)):
            x = PA.to_model_input(provider(positions[s0:s0 + int(bs)]), device, None)
            f = backbone(x, return_patches=True)["patches"].mean(1)
            idx.extend(heads(f.float().to(device))[0].argmax(1).tolist())
    return {"pred_index": [int(i) for i in idx], "pred_real_ids": R.to_real_ids(idx, labels),
            "n": len(idx), "provider_aware": True, "augment": False}


def compare_checkpoints_ob(dir_a, dir_b, expect_same: bool = True) -> dict:
    def _collect(state, prefix=""):
        out = {}
        for k, v in state.items():
            name = f"{prefix}{k}"
            if isinstance(v, dict):
                out.update(_collect(v, name + "."))
            elif torch.is_tensor(v):
                out[name] = v
        return out

    def _load(d):
        cks = sorted(Path(d).glob("*.pt"))
        if len(cks) != 2:
            raise OptionBError(f"Checkpoint 数量 {len(cks)} != 2（双臂须齐全）：{d}")
        per_arm = {}
        for x in cks:
            ck = R.load_ckpt(x)
            per_arm[ck.get("config", {}).get("arm")] = _collect(ck["state"])
        if sorted(per_arm) != sorted(ARMS):
            raise OptionBError(f"Checkpoint 臂名 {sorted(per_arm)} != {sorted(ARMS)}")
        return per_arm

    a, b = _load(dir_a), _load(dir_b)
    per = {}
    for arm in ARMS:
        ka, kb = a[arm], b[arm]
        if set(ka) != set(kb):
            raise OptionBError(f"{arm} 张量键集合不一致：{sorted(set(ka) ^ set(kb))[:5]}")
        if not ka:
            raise OptionBError(f"{arm} 张量数为 0：拒绝空集合假通过")
        for k in ka:
            if ka[k].shape != kb[k].shape or ka[k].dtype != kb[k].dtype:
                raise OptionBError(f"{arm}.{k} shape/dtype 不一致")
            per[f"{arm}.{k}"] = float((ka[k].float() - kb[k].float()).abs().max())
    need = [f"{a_}.lora.{t}" for a_ in ARMS for t in LORA_TENSORS] + \
           [f"{a_}.heads.{h}" for a_ in ARMS for h in ("cls.weight", "metric.weight")]
    # P0-3/P0-7：逻辑必需张量 → **真实键唯一匹配**。peft 注入后的真名形如
    # `{arm}.lora.blocks.11.attn.qkv.lora_A.default.weight`（含适配器名与 `.weight`），
    # 因此先精确匹配（兼容单测的合成键），再退化为「同臂同组 + 逻辑名包含」匹配；
    # 命中数必须恰为 1，既杜绝空集合/零张量假通过，也杜绝张量名字漂移导致的静默漏比。
    matched, missing = {}, []
    for logical in need:
        arm_, grp_, name_ = logical.split(".", 2)
        hit = [logical] if logical in per else \
            [k for k in per if k.startswith(f"{arm_}.{grp_}.") and name_ in k]
        if len(hit) != 1:
            missing.append(f"{logical}（命中 {len(hit)}）")
            continue
        matched[logical] = hit[0]
    if missing:
        raise OptionBError(f"必需张量未唯一匹配：{missing[:4]}")
    worst = max(per.values())
    if expect_same and worst != 0.0:
        raise OptionBError(f"同种子复现不一致：max_abs_diff={worst}")
    if (not expect_same) and worst == 0.0:
        raise OptionBError("异种子应存在差异，但 max_abs_diff == 0.0")
    return {"n_tensors_compared": len(per), "compared_tensor_names": sorted(per),
            "per_tensor_max_abs_diff": {k: round(v, 12) for k, v in per.items()},
            "max_abs_diff": worst, "expect_same": bool(expect_same),
            "n_required_checked": len(need), "required_tensor_map": matched}


# --------------------------------------------------------------------------- #
# 单条 run 执行
# --------------------------------------------------------------------------- #
def stratified_subset(pos, fo, n, seed: int = 0):
    """按来源轮询的分层截断（保留全部合法来源，绝不粗暴切片）。"""
    pos = np.asarray(pos, dtype=np.int64)
    n = int(n or 0)
    if n <= 0 or n >= pos.size:
        return pos
    fo = np.asarray(fo)
    by_src = {}
    for i in pos.tolist():
        by_src.setdefault(str(fo[i]), []).append(int(i))
    srcs, out, k = sorted(by_src), [], 0
    while len(out) < n:
        progressed = False
        for src in srcs:
            lst = by_src[src]
            if k < len(lst) and len(out) < n:
                out.append(lst[k])
                progressed = True
        k += 1
        if not progressed:
            break
    return np.asarray(sorted(out), dtype=np.int64)


def run_one(rec_base: dict, *, keys: dict, dirs: dict, mode_cfg: dict, fixture: str,
            backbone_kind: str, provider, sd, gcodes, labels, save_ckpt: bool,
            split: dict | None = None, idx: dict | None = None) -> dict:
    """单条 run。`split` / `idx` **必须由调用方注入**（Smoke 单折隔离 / 正式全折），
    注入后 `build_entries_ob` 直接复用，**禁止**在内部重新重建全折划分（M2 隔离契约）。"""
    import stage1_v2 as S1
    _T0 = time.perf_counter()                      # F2 分段计时起点（仅计时，不改数学）
    is_outer = rec_base["stage"] == "outer"
    _pack = build_entries_ob(sd, rec_base["outer_fold"], rec_base["inner_round"],
                             fixture=fixture, idx=idx, split=split)
    ent = _pack["outer"] if is_outer else _pack["inner"]
    _fo = np.asarray(sd["fo"])
    if int(mode_cfg.get("n_train") or 0) > 0:
        ent = dict(ent, train_ids=stratified_subset(ent["train_ids"], _fo, mode_cfg["n_train"]))
    if (not is_outer) and int(mode_cfg.get("n_val") or 0) > 0:
        ent = dict(ent, val_ids=stratified_subset(ent["val_ids"], _fo, mode_cfg["n_val"]))
    _guard_ent = build_entries_ob(sd, rec_base["outer_fold"], -1, fixture=fixture,
                                  idx=idx, split=split)["outer"]
    tr_pos = ent["train_ids"]
    ex_epochs = int(mode_cfg["max_epochs"]) if not is_outer else int(mode_cfg["max_epochs"])
    sch = build_schedule(tr_pos, np.asarray(sd["qy"]), np.asarray(sd["qsrc"]),
                         int(rec_base["seed"]), max(1, ex_epochs),
                         bs=int(mode_cfg.get("bs") or LOCK_OB["bs"]))
    guard = OuterGuardOB(forbidden=list(_guard_ent["outer_ids"]), tag=rec_base["arm"])
    _T_entries = time.perf_counter()
    with R.ResourceTelemetry(mode_cfg["device"]) as tel:
        backbone, heads, bmeta = build_model_ob(rec_base["init"], mode_cfg["device"],
                                               backbone_kind, seed=int(rec_base["seed"]),
                                               n_cls=len(labels))
        _T_build = time.perf_counter()
        out = train_arm({**rec_base, **mode_cfg, "augment": True, "device": mode_cfg["device"]},
                        backbone, heads, sch, provider, sd, gcodes, labels,
                        guard=guard, va_pos=(None if is_outer else ent["val_ids"]),
                        buckets={}, c_eval=(list(ent["C_eval"]) or None))
        _T_train = time.perf_counter()
        res = tel.stop()
    rec = dict(rec_base)
    rec.update({"status": "ok", "n_train": out["n_train"], "n_val": out["n_val"],
                "inner_val": ent["inner_val"], "C_train_n": len(ent["C_train"]),
                "C_eval_n": len(ent["C_eval"]), "C_eval": ent["C_eval"],
                "curve": out["curve"], "best_epoch": out["best_epoch"],
                "epochs_run": out["epochs_run"], "epochs_budget": out["epochs_budget"],
                "score": out["best_score"], "early_stop": out["early_stop"],
                "restored_best": out["restored_best"], "monitor": out["monitor"],
                "stopped_early": out["stopped_early"],
                "lora_diag": out["lora_diag"], "aux_diag": out["aux_diag"],
                "batch_id_hashes": out["batch_id_hashes"], "schedule_hash": out["schedule_hash"],
                "outer_guard": out["outer_guard"], "resource": res,
                "backbone_meta": bmeta, "augment": True,
                "augment_impl": "exp022_pixel_augment.pixel_augment",
                "device": res.get("actual_device") or mode_cfg["device"]})
    if save_ckpt:
        # F1：文件名用 canonical run identity 的 16 位摘要（禁止 _hyper_key[:8] 前缀碰撞）
        ck = guard_ob(Path(dirs["ckpt"]) / artifact_ckpt_name(rec), dirs["root"])
        payload = {"state": out["state"], "lora_r": LOCK_OB["lora_r"],
                   "heads_metric": True, "config": {k: rec[k] for k in
                                                    ("stage", "arm", "init", "seed", "outer_fold",
                                                     "inner_round", "hyperparams", "max_epochs",
                                                     "weight_sha256", "protocol_hash")},
                   "best_epoch": out["best_epoch"], "augment": True,
                   "split_version": R.SPLIT_VERSION,
                   "run_identity": canonical_run_identity(rec)}
        if ck.exists():                                        # 禁止覆盖非同身份产物
            try:
                old = R.load_ckpt(ck)
                same = str(old.get("run_identity") or "") == canonical_run_identity(rec)
            except Exception:                                  # noqa: BLE001
                same = False
            if not same:
                raise OptionBError(f"目标 ckpt 已存在且身份不同（拒绝覆盖）：{ck}")
        _ts = time.perf_counter()
        tmp_ck = ck.with_name(ck.name + ".tmp")                # F2：原子提交（tmp → replace）
        info = R.save_ckpt(tmp_ck, payload)
        if not tmp_ck.is_file() or tmp_ck.stat().st_size <= 0:
            raise OptionBError(f"checkpoint 临时产物为空：{tmp_ck}")
        os.replace(tmp_ck, ck)
        rec["ckpt"] = {"path": str(ck), "bytes": ck.stat().st_size,
                       "sha256": R.sha256_file(ck), "save_info": info,
                       "run_identity": canonical_run_identity(rec)}
        rec["ckpt_path"], rec["ckpt_sha256"] = rec["ckpt"]["path"], rec["ckpt"]["sha256"]
        R.load_ckpt(ck)                                        # 重载校验
        if R.sha256_file(ck) != rec["ckpt"]["sha256"]:
            raise OptionBError("checkpoint 落盘后 SHA256 不一致")
        tb = dict(rec.get("timing_breakdown") or {})
        tb["save_sec"] = round(time.perf_counter() - _ts, 3)
        rec["timing_breakdown"] = tb
        tb = dict(rec.get("timing_breakdown") or {})
        tb["save_sec"] = round(time.perf_counter() - _ts, 3)
        rec["timing_breakdown"] = tb
    rec["run_identity"] = canonical_run_identity(rec)
    _val_sec = float(out.get("val_sec") or 0.0)
    tb = dict(rec.get("timing_breakdown") or {})
    tb.update({
        "entries_schedule_sec": round(_T_entries - _T0, 3),
        "build_sec": round(_T_build - _T_entries, 3),
        "train_sec": round(max(0.0, (_T_train - _T_build) - _val_sec), 3),
        "val_sec": round(_val_sec, 3),
        "save_sec": float(tb.get("save_sec", 0.0)),
        "infer_sec": float(tb.get("infer_sec", 0.0)),
        "wall_sec": round(time.perf_counter() - _T0, 3),
        "note": "train_sec 已扣除 val_sec（无重复计费）；infer_sec 由 stage_outer 回填",
    })
    rec["timing_breakdown"] = tb
    return rec


# --------------------------------------------------------------------------- #
# 阶段
# --------------------------------------------------------------------------- #
def stage_dry_run() -> int:
    cfg = load_config()
    runs = enumerate_runs_ob(cfg)
    bud = budget_of_ob(runs, cfg["per_min_minutes"])
    gb = int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else 0
    man = {"meta": {"arch": ARCH_TAG_OB + "_dryrun", "at": time.strftime("%F %T"),
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                    "gpu_calls": 0, "gpu_bytes": gb, "precision": "fp32",
                    "protocol_hash": protocol_hash(), "fingerprint": protocol_fingerprint()},
           "n_runs": len(runs), "by_stage": dict(Counter(r["stage"] for r in runs)),
           "by_arm_stage": dict(Counter(f"{r['arm']}|{r['stage']}" for r in runs)),
           "budget": bud, "budget_note": cfg["budget_note"],
           "checks": {"inner_576": bud["by_stage"].get("inner") == 576,
                      "outer_24": bud["by_stage"].get("outer") == 24,
                      "total_600": len(runs) == 600,
                      "arms_two": set(cfg["arms"]) == set(ARMS),
                      "arm_symmetry": all(bud["by_stage"].get("inner") == 576
                                          and Counter(r["arm"] for r in runs if r["stage"] == "inner")
                                          == Counter({a: 288 for a in ARMS}) for _ in [0]),
                      "hyper_combos_8": len({json.dumps(r["hyperparams"], sort_keys=True)
                                             for r in runs if r["stage"] == "inner"}) == 8,
                      "output_isolated": OUT_ROOT.name == "runs_optionb",
                      "fp32_only": cfg["protocol"]["precision"] == "fp32",
                      "lam_is_1": float(cfg["protocol"]["lambda"]) == 1.0,
                      "tau_sim_007": float(cfg["protocol"]["supcon_temperature"]) == 0.07,
                      "metric_dim_128": int(cfg["protocol"]["supcon_metric_dim"]) == 128,
                      "shared_lr_grid": cfg["protocol"]["shared_lr_grid"] is True,
                      "no_hardcoded_hours_pass": "budget_hours_is_not_a_pass_condition" in cfg["protocol"]}}
    man["verdict"] = "PASS" if all(man["checks"].values()) else "FAIL"
    (HERE / "exp022_optionb_dryrun_manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"n_runs": man["n_runs"], "by_stage": man["by_stage"],
                      "by_arm_stage": man["by_arm_stage"],
                      "budget_hours": bud["total_hours"], "checks": man["checks"],
                      "verdict": man["verdict"]}, ensure_ascii=False, indent=1))
    return 0 if man["verdict"] == "PASS" else 2


def _mode_cfg(a, *, stage: str, fixture: str, backbone: str, is_micro: bool) -> dict:
    cfg = load_config()
    dev = R.resolve_device(a.device)
    synthetic = (fixture == "synthetic") or (backbone == "tiny")
    if synthetic:
        # 合成模式：独立确定性指纹，**严禁**调用 R.weight_binding / 触碰真实权重
        fp = hashlib.sha256(b"exp022_optionb_synthetic_tiny_backbone_v1").hexdigest()
        wname, wsha = "synthetic_tiny_backbone", fp
    else:
        man = json.loads((HERE / "exp022_weights_manifest.json").read_text(encoding="utf-8"))
        wb = R.weight_binding(man, cfg["init"])
        wname = str(wb["weight_name"])
        wsha = str(wb["weight_sha256"])
        if not (len(wsha) == 64 and all(c in "0123456789abcdef" for c in wsha.lower())):
            raise OptionBError(f"weight_sha256 非法（非 64 位十六进制）：{wsha!r}")
        if wname in ("", "None"):
            raise OptionBError(f"weight_name 非法：{wname!r}")
    return {"device": dev, "fixture": fixture, "backbone": backbone,
            "max_epochs": norm_max_epochs(a.max_epochs, smoke=(stage == "smoke")),
            "patience": int(a.patience),
            "is_cpu_ci_micro": bool(is_micro),
            "bs": 2 if is_micro else int(LOCK_OB["bs"]),
            "n_train": int(getattr(a, "n_train", 0) or 0) if is_micro else 0,
            "n_val": int(getattr(a, "n_val", 0) or 0) if is_micro else 0,
            "weight_sha256": wsha, "weight_name": wname,
            "synthetic_weight_identity": bool(synthetic), "stage": stage}


def stage_smoke(a) -> int:
    guard_config_override(production=not bool(a.cpu_ci_micro_slice))
    cfg = load_config()
    opts = {"device": a.device, "cpu_ci_micro_slice": a.cpu_ci_micro_slice,
            "sandbox_root": a.sandbox_root, "n_train": a.n_train, "n_val": a.n_val,
            "bs": a.bs, "patience": a.patience, "max_epochs": a.max_epochs,
            "seed": a.seed, "outer_fold": a.fold, "inner_val": a.inner_val,
            "limit": a.limit, "smoke_tau": 1.0,
            "fixture": a.fixture, "backbone": a.backbone}
    lock = assert_smoke_lock_ob(opts, cfg)                        # 任何加载之前
    is_micro = bool(lock["is_cpu_ci_micro"])
    root = Path(a.sandbox_root) if is_micro else SMOKE_ROOT
    dirs = ensure_dirs(ob_dirs(root))
    mode = _mode_cfg(a, stage="smoke", fixture=a.fixture, backbone=a.backbone, is_micro=is_micro)
    mode["max_epochs"] = 1
    fold = str(lock["outer_fold"])                                # Smoke 锁定 X
    if a.fixture == "real":
        # M2：生产 Smoke 走 Outer 单折隔离划分（标签哨兵化），**不做**全折重建
        sd, split, idx, iso_meta = smoke_split_isolated(fold)
        iso_report = assert_smoke_iso_contract(sd, split, idx, iso_meta, fold)
    else:
        sd = load_dataset(a.fixture, a.n_synth, seed=42)
        split, idx = make_split_ob(sd, a.fixture)
        iso_report = {"fold": fold, "isolation": "synthetic_no_isolation", "split_folds": 4}
    gcodes = group_codes(sd)
    labels = list(sd["labels"])
    provider = make_provider(a.fixture, sd, seed=42)
    dirs["stage_meta"].write_text(json.dumps(
        {"mode": lock["mode"], "device": mode["device"], "smoke_lock": lock,
         "protocol_hash": protocol_hash(), "fixture": a.fixture, "backbone": a.backbone,
         "precision": "fp32", "augment": PA.AUG_SPEC,
         "smoke_isolation": iso_report,
         "device_report": R.device_report(mode["device"])},
        ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    done = load_done_ob(dirs["jsonl"])
    n_ok = 0
    for r in smoke_runs_ob(cfg):
        base = record_base(cfg, stage="smoke", arm=r["arm"], seed=42, fold=fold, rnd=0,
                           hyper=r["hyperparams"], mode=mode, device=mode["device"])
        if resume_key_ob(base) in done:
            print(f"[optionb] smoke {r['arm']} 已存在，跳过", flush=True)
            continue
        rec = run_one(base, keys={}, dirs=dirs, mode_cfg=mode, fixture=a.fixture,
                      backbone_kind=a.backbone, provider=provider, sd=sd, gcodes=gcodes,
                      labels=labels, save_ckpt=True, split=split, idx=idx)
        R.append_jsonl(dirs["jsonl"], rec)
        n_ok += 1
        print(f"[optionb] smoke {r['arm']} ok score={rec['score']} "
              f"ep={rec['epochs_run']}/{rec['epochs_budget']} "
              f"dev={rec['device']} peak={(rec['resource'] or {}).get('max_memory_allocated_bytes')}",
              flush=True)
    recs = R.load_records(dirs["jsonl"])
    ok = [r for r in recs if r.get("status") == "ok"]
    arms = {r["arm"] for r in ok}
    verdict = (len(ok) == 2 and arms == set(ARMS)
               and all(r.get("outer_guard", {}).get("violations") == 0 for r in ok))
    print(f"[optionb] smoke verdict={'PASS' if verdict else 'FAIL'} n_ok={len(ok)} arms={sorted(arms)}")
    return 0 if verdict else 2


def guard_config_override(*, production: bool) -> None:
    """P0-5 #2：正式路径禁止用 EXP022_OB_CONFIG 替换配置。"""
    env = os.environ.get("EXP022_OB_CONFIG")
    if production and env and Path(env).resolve() != Path(CONFIG_PATH).resolve():
        raise OptionBError(f"正式路径禁止 EXP022_OB_CONFIG 覆盖配置：{env}")


def norm_max_epochs(raw, *, smoke: bool = False) -> int:
    """P0-5 #5：把 max_epochs=0 归一化为真实预算（Smoke=1，正式=8），先于 resume_key/JSONL。"""
    v = int(raw or 0)
    if v > 0:
        return v
    return 1 if smoke else int(LOCK_OB["epochs"])


def assert_mode_entry(a, stage: str, cfg: dict | None = None) -> bool:
    """P0-5 #3 / Wave5a F3：双向模式入口严锁（正式 vs CPU-CI）+ 正式参数与资产硬锁。"""
    is_ci = bool(a.cpu_ci_micro_slice)
    root = Path(os.environ.get("EXP022_OB_SANDBOX_ROOT") or "").resolve() \
        if os.environ.get("EXP022_OB_SANDBOX_ROOT") else None
    if is_ci:
        if str(a.device) != "cpu":
            raise OptionBError(f"CPU-CI 模式必须 cpu，实得 {a.device}")
        if a.fixture != "synthetic" or a.backbone != "tiny":
            raise OptionBError("CPU-CI 模式必须 synthetic/tiny")
        if root is None or not is_within(root, Path(HERE).resolve()) \
                or root in (Path(OUT_ROOT).resolve(), Path(SMOKE_ROOT).resolve()):
            raise OptionBError(f"CPU-CI 输出根必须是 HERE 内独立沙箱，实得 {root}")
        return is_ci
    # ---- 正式模式：参数 / 协议 / 资产硬锁（F3） ----
    cfg = cfg if cfg is not None else load_config()
    errs = []
    if R.resolve_device(a.device) != "cuda:0":
        errs.append(f"正式 {stage} 锁定 cuda:0，实得 {a.device}")
    if a.fixture != "real" or a.backbone != "real":
        errs.append(f"正式 {stage} 必须 real 数据/主干（fixture={a.fixture}, backbone={a.backbone}）")
    if int(a.limit or 0) > 0:
        errs.append(f"正式 {stage} 禁止 --limit")
    me = norm_max_epochs(getattr(a, "max_epochs", 0))
    if int(me) != int(LOCK_OB["epochs"]):
        errs.append(f"正式 {stage} 锁定 max_epochs={LOCK_OB['epochs']}，实得 {me}")
    pat = int(getattr(a, "patience", 3) or 3)
    if pat != int(R.EARLY_STOP["patience"]):
        errs.append(f"正式 {stage} 锁定 patience={R.EARLY_STOP['patience']}，实得 {pat}")
    prec = str(((cfg.get("protocol") or {}).get("precision")) or "")
    if prec != "fp32":
        errs.append(f"正式 {stage} 锁定 precision=fp32，配置实得 {prec!r}")
    try:
        smp = Path(getattr(R, "E20", HERE)) / "exp020_split_manifest.json"
        if smp.is_file():
            _m = json.loads(smp.read_text(encoding="utf-8"))
            _sv = str((_m.get("meta") or {}).get("split_version") or _m.get("split_version") or "")
            if _sv and _sv != str(R.SPLIT_VERSION):
                errs.append(f"正式 {stage} split_version 不符：{_sv} != {R.SPLIT_VERSION}")
    except Exception as e:                                              # noqa: BLE001
        errs.append(f"正式 {stage} split manifest 读取失败：{type(e).__name__}")
    try:
        man = json.loads((HERE / "exp022_weights_manifest.json").read_text(encoding="utf-8"))
        wb = R.weight_binding(man, cfg["init"])
        want_sha = str(wb.get("weight_sha256") or "")
        if not is_hex64(want_sha):
            errs.append(f"正式 {stage} 权重 SHA256 非法：{want_sha!r}")
    except Exception as e:                                              # noqa: BLE001
        errs.append(f"正式 {stage} 权重绑定失败：{type(e).__name__}: {e}")
    if errs:
        raise OptionBError("正式入口硬锁拒绝：" + "; ".join(errs[:6]))
    return is_ci


def assert_stage_complete(dirs: dict, stage: str, *, want: int, per_arm: int | None,
                          cfg: dict | None = None, strict_identity: bool | None = None) -> int:
    """终态精确计数 +（F3）预登记任务身份集合精确比对：missing / unexpected / duplicate 必须全 0。"""
    recs = R.load_records(dirs["jsonl"]) if Path(dirs["jsonl"]).exists() else []
    ok, keys = [], set()
    for r in recs:
        if r.get("status") != "ok" or r.get("stage") != stage or r.get("arch") != ARCH_TAG_OB:
            continue
        k = resume_key_ob(dict(r))
        if k in keys:
            raise OptionBError(f"{stage} 存在重复 ok 记录")
        keys.add(k)
        ok.append(r)
    if len(ok) != int(want):
        raise OptionBError(f"{stage} 成功记录 {len(ok)} != 预期 {want}")
    arms = Counter(r["arm"] for r in ok)
    if set(arms) != set(ARMS):
        raise OptionBError(f"{stage} 双臂不齐：{dict(arms)}")
    if per_arm is not None and any(v != int(per_arm) for v in arms.values()):
        raise OptionBError(f"{stage} 每臂计数 {dict(arms)} != {per_arm}")
    strict = strict_identity
    if strict is None:
        strict = per_arm is not None or int(want) >= 24
    if cfg is not None and strict:
        expected = {task_identity(r) for r in enumerate_runs_ob(cfg) if str(r["stage"]) == str(stage)}
        actual = {task_identity(dict(r)) for r in ok}
        missing, unexpected = expected - actual, actual - expected
        if not expected:
            raise OptionBError(f"{stage} 预登记矩阵为空（拒绝空集合假通过）")
        if missing or unexpected:
            raise OptionBError(f"{stage} 任务身份集合不符：missing={len(missing)} "
                               f"unexpected={len(unexpected)}（要求双 0）")
        if len(actual) != len(ok):
            raise OptionBError(f"{stage} 任务身份存在重复：{len(actual)} != {len(ok)}")
    return len(ok)


def _window_ctx(a) -> dict:
    """F2 窗口上下文（截止时间 / 窗口上限 / 缓冲 / 累计预算）。"""
    dl = float(getattr(a, "window_deadline_ts", 0) or 0)
    mx = float(getattr(a, "window_max_sec", 0) or 0)
    buf = float(getattr(a, "window_buffer_sec", WINDOW_BUFFER_SEC) or WINDOW_BUFFER_SEC)
    bud = float(getattr(a, "cumulative_budget_sec", CUMULATIVE_BUDGET_SEC) or CUMULATIVE_BUDGET_SEC)
    wid = str(getattr(a, "window_id", "") or "") or time.strftime("W%Y%m%dT%H%M%S")
    return {"window_id": wid, "window_start_ts": time.time(),
            "window_deadline_ts": dl or None, "window_max_sec": mx or None,
            "buffer_sec": buf, "budget_sec": bud}


def _ledger_ok(dirs: dict) -> list:
    p = Path(dirs["jsonl"])
    if not p.exists():
        return []
    return [r for r in R.load_records(p) if r.get("status") == "ok"]


def _append_window(dirs: dict, *, stage: str, ctx: dict, n_before: int, n_new: int,
                   stop_reason: str, exit_code: int, t_start: float, pre: dict) -> dict:
    recs = _ledger_ok(dirs)
    used = cumulative_used_sec(recs)
    jsonl = Path(dirs["jsonl"])
    entry = {"window_id": ctx["window_id"], "stage": stage,
             "window_start_ts": round(ctx["window_start_ts"], 3),
             "window_start": time.strftime("%F %T", time.localtime(ctx["window_start_ts"])),
             "window_end": time.strftime("%F %T"), "exit_at": round(time.time(), 3),
             "n_ok_before": int(n_before), "n_new": int(n_new), "n_ok_cumulative": len(recs),
             "window_elapsed_sec": round(time.time() - ctx["window_start_ts"], 1),
             "window_busy_sec": round(time.time() - t_start, 1),
             "cumulative_used_sec": round(used, 1), "cumulative_used_h": round(used / 3600, 3),
             "cumulative_budget_sec": ctx["budget_sec"],
             "cumulative_budget_h": round(ctx["budget_sec"] / 3600, 2),
             "remaining_budget_h": round((ctx["budget_sec"] - used) / 3600, 2),
             "stop_reason": stop_reason or "stage_complete", "exit_code": int(exit_code),
             "window_deadline_ts": ctx["window_deadline_ts"],
             "window_max_sec": ctx["window_max_sec"], "buffer_sec": ctx["buffer_sec"],
             "sha": {"runner": R.sha256_file(Path(__file__).resolve()),
                     "config": R.sha256_file(active_config_path()),
                     "jsonl": R.sha256_file(jsonl) if jsonl.exists() else None},
             "preflight": {k: v for k, v in (pre or {}).items()
                           if k in ("formal", "n_prior_windows")}}
    append_window_history(dirs, entry)
    return entry


def stage_inner(a) -> int:
    guard_config_override(production=not bool(a.cpu_ci_micro_slice))
    cfg = load_config()
    is_ci = assert_mode_entry(a, "inner", cfg)
    dirs = ensure_dirs(ob_dirs(ci_root(is_ci)))
    mode = _mode_cfg(a, stage="inner", fixture=a.fixture, backbone=a.backbone, is_micro=False)
    ctx = _window_ctx(a)
    with single_writer_lock(dirs["root"]):
        pre = {"formal": not is_ci,
               "n_prior_windows": len(load_window_history(dirs))}
        if not is_ci:
            pre["stage_meta"] = ensure_formal_stage_meta(dirs, cfg, mode, ctx["window_id"])
            pre["resume"] = resume_preflight(dirs, cfg, mode, "inner")
        else:
            pre["quarantined"] = quarantine_orphans(dirs)
        t_start = time.time()
        sd = load_dataset(a.fixture, a.n_synth, seed=0)
        split, idx = make_split_ob(sd, a.fixture)      # 每阶段只重建一次，run_one 复用（禁逐 run 重建）
        gcodes, labels = group_codes(sd), list(sd["labels"])
        provider = make_provider(a.fixture, sd, seed=0)
        runs = [r for r in enumerate_runs_ob(cfg) if r["stage"] == "inner"]
        runs = runs[:int(a.limit)] if a.limit else runs
        done = load_done_ob(dirs["jsonl"], dirs["root"])
        n_before, n_new, stop_reason = len(done), 0, ""
        for i, r in enumerate(runs, 1):
            base = record_base(cfg, stage="inner", arm=r["arm"], seed=r["seed"],
                               fold=r["outer_fold"], rnd=r["inner_round"],
                               hyper=r["hyperparams"], mode=mode, device=mode["device"])
            if resume_key_ob(base) in done:
                continue
            recs_now = _ledger_ok(dirs)
            used = cumulative_used_sec(recs_now)
            go, reason, diag = budget_decision(
                cumulative_used=used, window_start_ts=ctx["window_start_ts"],
                window_deadline_ts=ctx["window_deadline_ts"],
                window_max_sec=ctx["window_max_sec"], buffer_sec=ctx["buffer_sec"],
                budget_sec=ctx["budget_sec"],
                est_next_sec=estimate_run_sec(recs_now, "inner"))
            if not go:
                stop_reason = reason
                print(f"[optionb] 预算门禁暂停（{reason}）："
                      f"{json.dumps(diag, ensure_ascii=False)[:260]}", flush=True)
                break
            if used >= BUDGET_WARN_SEC:
                print(f"[optionb] ⚠ 累计已用 {used / 3600:.2f}h ≥ 75h 预警线", flush=True)
            rec = run_one(base, keys={}, dirs=dirs, mode_cfg=mode, fixture=a.fixture,
                          backbone_kind=a.backbone, provider=provider, sd=sd, gcodes=gcodes,
                          labels=labels, save_ckpt=bool(a.save_inner_ckpt),
                          split=split, idx=idx)
            R.append_jsonl(dirs["jsonl"], rec)
            done.add(resume_key_ob(rec))
            n_new += 1
            if i % 10 == 0 or n_new <= 3:
                print(f"[optionb] inner {i}/{len(runs)} {r['arm']} s{r['seed']} {r['outer_fold']} "
                      f"r{r['inner_round']} hyper={r['hyperparams']} score={rec['score']} "
                      f"ep={rec['epochs_run']} wall={rec['timing_breakdown']['wall_sec']}s", flush=True)
        _append_window(dirs, stage="inner", ctx=ctx, n_before=n_before, n_new=n_new,
                       stop_reason=stop_reason, exit_code=0, t_start=t_start, pre=pre)
        recs = R.load_records(dirs["jsonl"])
        ok_inner = [r for r in recs if r.get("stage") == "inner" and r.get("status") == "ok"]
        want = len(runs)
        print(f"[optionb] inner done: new={n_new} total_ok={len(ok_inner)} / {want}", flush=True)
        if stop_reason:
            print(f"[optionb] STOP_REASON={stop_reason}（干净暂停，正常退出 0）", flush=True)
            return 0
        if is_ci:
            assert_stage_complete(dirs, "inner", want=want, per_arm=None, cfg=cfg,
                                  strict_identity=False)
        else:
            assert_stage_complete(dirs, "inner", want=576, per_arm=288, cfg=cfg,
                                  strict_identity=True)
        return 0


def stage_select(a) -> int:
    cfg = load_config()
    dirs = ob_dirs(ci_root(bool(a.cpu_ci_micro_slice)))
    recs = R.load_records(dirs["jsonl"]) if dirs["jsonl"].exists() else []
    if not recs:
        raise R.InnerSelectionError("runs.jsonl 为空：无法选参（须先跑 --stage inner）")
    doc = write_selection_ob(dirs, recs, cfg)
    errs = {k: v["error"] for k, v in doc["selections"].items() if "error" in v}
    print(f"[optionb] select: entries={len(doc['selections'])} errors={len(errs)}")
    for k, v in list(errs.items())[:5]:
        print(f"  [FAIL] {k}: {v}")
    return 0 if not errs else 2


def stage_outer(a) -> int:
    guard_config_override(production=not bool(a.cpu_ci_micro_slice))
    cfg = load_config()
    is_ci = assert_mode_entry(a, "outer", cfg)
    dirs = ensure_dirs(ob_dirs(ci_root(is_ci)))
    mode = _mode_cfg(a, stage="outer", fixture=a.fixture, backbone=a.backbone, is_micro=False)
    ctx = _window_ctx(a)
    with single_writer_lock(dirs["root"]):
        pre = {"formal": not is_ci, "n_prior_windows": len(load_window_history(dirs))}
        if not is_ci:
            pre["stage_meta"] = ensure_formal_stage_meta(dirs, cfg, mode, ctx["window_id"])
            pre["resume"] = resume_preflight(dirs, cfg, mode, "outer")
        else:
            pre["quarantined"] = quarantine_orphans(dirs)
        t_start = time.time()
        sd = load_dataset(a.fixture, a.n_synth, seed=0)
        split, idx = make_split_ob(sd, a.fixture)      # 每阶段只重建一次，run_one 复用
        gcodes, labels = group_codes(sd), list(sd["labels"])
        provider = make_provider(a.fixture, sd, seed=0)
        runs = [r for r in enumerate_runs_ob(cfg) if r["stage"] == "outer"]
        runs = runs[:int(a.limit)] if a.limit else runs
        done = load_done_ob(dirs["jsonl"], dirs["root"])
        n_before, n_new, stop_reason = len(done), 0, ""
        for r in runs:
            sel = resolve_outer_selection_ob(dirs, r["arm"], r["seed"], r["outer_fold"],
                                             mode=("cpu_ci" if is_ci else "production"))
            hp = {"lr_head": float(sel["lr_head"]), "tau": float(sel["tau"]),
                  "from_inner_selection": True}
            m = dict(mode, max_epochs=int(sel["best_epoch"]))
            base = record_base(cfg, stage="outer", arm=r["arm"], seed=r["seed"],
                               fold=r["outer_fold"], rnd=-1, hyper=hp, mode=m, device=m["device"])
            if resume_key_ob(base) in done:
                continue
            recs_now = _ledger_ok(dirs)
            used = cumulative_used_sec(recs_now)
            go, reason, diag = budget_decision(
                cumulative_used=used, window_start_ts=ctx["window_start_ts"],
                window_deadline_ts=ctx["window_deadline_ts"],
                window_max_sec=ctx["window_max_sec"], buffer_sec=ctx["buffer_sec"],
                budget_sec=ctx["budget_sec"],
                est_next_sec=estimate_run_sec(recs_now, "outer"))
            if not go:
                stop_reason = reason
                print(f"[optionb] 预算门禁暂停（{reason}）："
                      f"{json.dumps(diag, ensure_ascii=False)[:260]}", flush=True)
                break
            if used >= BUDGET_WARN_SEC:
                print(f"[optionb] ⚠ 累计已用 {used / 3600:.2f}h ≥ 75h 预警线", flush=True)
            rec = run_one(base, keys={}, dirs=dirs, mode_cfg=m, fixture=a.fixture,
                          backbone_kind=a.backbone, provider=provider, sd=sd, gcodes=gcodes,
                          labels=labels, save_ckpt=True, split=split, idx=idx)
            # 重载 ckpt 后做外层推理（零验证、零标签）
            ck = R.load_ckpt(Path(rec["ckpt"]["path"]))
            bb, heads, _ = build_model_ob(rec["init"], m["device"], a.backbone,
                                         seed=int(rec["seed"]), n_cls=len(labels))
            R._restore_state(bb, heads, ck["state"])
            ent = build_entries_ob(sd, rec["outer_fold"], -1, fixture=a.fixture,
                                   idx=idx, split=split)["outer"]
            pv = predict_positions_ob(bb, heads, provider, ent["outer_ids"], labels, m["device"])
            p = guard_ob(Path(dirs["preds"]) / artifact_preds_name(rec), dirs["root"])
            qy_arr = np.asarray(sd["qy"])
            _ti = time.perf_counter()
            lines_buf = ["pos\tpred_index\tpred_real_id\ttrue_real_id"]
            for pos, pi, pr in zip(ent["outer_ids"].tolist(), pv["pred_index"], pv["pred_real_ids"]):
                lines_buf.append(f"{pos}\t{int(pi)}\t{int(pr)}\t{int(qy_arr[int(pos)])}")
            blob = ("\n".join(lines_buf) + "\n").encode("utf-8")   # F2：原子提交（tmp → replace）
            info_p = atomic_write_bytes(p, blob)
            rec["preds"] = {"path": str(p), "bytes": info_p["bytes"], "sha256": info_p["sha256"],
                            "n": int(len(ent["outer_ids"]))}
            rec["pred_path"], rec["pred_sha256"] = rec["preds"]["path"], rec["preds"]["sha256"]
            _tb = dict(rec.get("timing_breakdown") or {})
            _tb["infer_sec"] = round(time.perf_counter() - _ti, 3)
            _tb["wall_sec"] = round(float(_tb.get("wall_sec", 0.0)) + _tb["infer_sec"], 3)
            rec["timing_breakdown"] = _tb
            rec["run_identity"] = canonical_run_identity(rec)
            R.append_jsonl(dirs["jsonl"], rec)
            done.add(resume_key_ob(rec))
            n_new += 1
            print(f"[optionb] outer {r['arm']} s{r['seed']} {r['outer_fold']} "
                  f"ep={rec['epochs_run']} ckpt={rec['ckpt']['sha256'][:16]} "
                  f"preds={rec['preds']['sha256'][:16]} "
                  f"wall={rec['timing_breakdown']['wall_sec']}s", flush=True)
        _append_window(dirs, stage="outer", ctx=ctx, n_before=n_before, n_new=n_new,
                       stop_reason=stop_reason, exit_code=0, t_start=t_start, pre=pre)
        if stop_reason:
            print(f"[optionb] STOP_REASON={stop_reason}（干净暂停，正常退出 0）", flush=True)
            return 0
        if is_ci:
            assert_stage_complete(dirs, "outer", want=len(runs), per_arm=None, cfg=cfg,
                                  strict_identity=False)
        else:
            assert_stage_complete(dirs, "outer", want=24, per_arm=12, cfg=cfg,
                                  strict_identity=True)
        ok = [r for r in R.load_records(dirs["jsonl"])
              if r.get("stage") == "outer" and r.get("status") == "ok"]
        print(f"[optionb] outer done: new={n_new} total_ok={len(ok)} / {len(runs)}")
        return 0
    return 0


_MODE_COUNTS = {"smoke": (2, 1), "inner": (576, 288), "outer": (24, 12),
                "full": (600, 300)}


def _evidence_paths(dirs: dict) -> list:
    out = []
    for key in ("jsonl", "stage_meta", "selection", "isolation"):
        p = Path(dirs[key])
        if key != "isolation" and p.exists():
            out.append(p)
    for sub in ("ckpt", "preds"):
        d = Path(dirs[sub])
        if d.exists():
            out.extend(sorted(x for x in d.iterdir() if x.is_file()))
    return out


def _sha_map(paths) -> dict:
    return {str(p): R.sha256_file(p) for p in paths if Path(p).is_file()}


def stage_isolation_audit(a) -> int:
    """P0-6：物理哨兵 + 布尔计数闸门 + fold 集合 + 写后只读 SHA + 三方设备一致。"""
    cfg = load_config()
    root = Path(a.prod_root) if a.prod_root else OUT_ROOT
    dirs = ob_dirs(root)
    fixture = a.fixture if a.fixture in ("real", "synthetic") else "real"
    recs = R.load_records(dirs["jsonl"]) if Path(dirs["jsonl"]).exists() else []
    ok = [r for r in recs if r.get("status") == "ok" and r.get("arch") == ARCH_TAG_OB]
    is_smoke = any(r.get("stage") == "smoke" for r in ok)
    stages = {str(r.get("stage")) for r in ok}
    if is_smoke:
        mode, (want_n, want_arm) = "smoke", _MODE_COUNTS["smoke"]
    elif len(cfg.get("sources", [])) < 4 or len(cfg.get("seeds", [])) < 3:
        _all = enumerate_runs_ob(cfg)
        _one = next(iter(stages)) if len(stages) == 1 else None
        want_n = len([r for r in _all if r["stage"] == _one]) if _one else len(_all)
        mode, want_arm = "cpu_ci", (want_n // 2 if want_n % 2 == 0 else None)
    elif stages == {"inner"}:
        mode, (want_n, want_arm) = "inner", _MODE_COUNTS["inner"]
    elif stages == {"outer"}:
        mode, (want_n, want_arm) = "outer", _MODE_COUNTS["outer"]
    else:
        mode, (want_n, want_arm) = "full", _MODE_COUNTS["full"]
    arms = Counter(str(r.get("arm")) for r in ok)
    keys = [resume_key_ob(dict(r)) for r in ok]
    folds = {str(r.get("outer_fold")) for r in ok}
    expected_folds = {"X"} if mode == "smoke" else set(cfg.get("sources", ["X"]))
    meta_dev, meta = None, {}
    # M3：生产 Smoke 必须自带 stage_meta.json（拒绝无元数据审计）
    if mode == "smoke" and not Path(dirs["stage_meta"]).exists():
        raise OptionBError("Smoke 模式隔离审计缺失 stage_meta.json：拒绝无元数据的 Smoke 审计")
    if Path(dirs["stage_meta"]).exists():
        meta = json.loads(Path(dirs["stage_meta"]).read_text(encoding="utf-8"))
        meta_dev = meta.get("device")
    expected = a.expected_device or meta_dev
    # #1 物理哨兵化（P0-6/P0-7：每条记录**独立**哨兵化，兼容 inner/smoke/outer 混合记录）
    #   ① 旧实现直接取 `pack["outer"]["outer_ids"]`，而 inner/smoke 记录该键为 None → 崩溃；
    #   ② 旧实现把哨兵写在**共享**数组上并跨记录累积，多折审计会跨折串味（false positive）。
    sd = load_dataset(fixture, a.n_synth, seed=0)
    split, idx = make_split_ob(sd, fixture)            # 审计内只重建一次
    qy_base = np.asarray(sd["qy"])
    S = int(PA.SENTINEL_LABEL)
    _outer_cache: dict = {}
    viol, checked = 0, 0
    for r in ok:
        fold = str(r["outer_fold"])
        _raw = r.get("inner_round", -1)
        rnd = int(_raw) if (_raw is not None and int(_raw) >= 0) else -1
        pack = build_entries_ob(sd, fold, rnd, fixture=fixture, idx=idx, split=split)
        ent = pack["inner"] if pack.get("inner") else pack["outer"]
        if fold not in _outer_cache:
            _outer_cache[fold] = build_entries_ob(sd, fold, -1, fixture=fixture,
                                                  idx=idx, split=split)["outer"]
        sent = np.array(qy_base, copy=True)
        sent[np.asarray(_outer_cache[fold]["outer_ids"], dtype=np.int64)] = S
        pos = np.concatenate([np.asarray(ent.get("train_ids", []), dtype=np.int64),
                              np.asarray(ent.get("val_ids", []), dtype=np.int64)])
        checked += int(pos.size)
        if pos.size:
            viol += int(np.sum(sent[pos] == S))
    # #2 M3/F1：逐记录（按 stage）产物硬核验 + 外层闸门 / 设备 / 协议指纹
    ckpt_present = ckpt_sha = preds_present = preds_sha = True
    og_zero = streams_ok = res_dev_ok = proto_ok = True
    art = {"ckpt_seen": 0, "ckpt_present_n": 0, "ckpt_sha_ok_n": 0,
           "preds_seen": 0, "preds_present_n": 0, "preds_sha_ok_n": 0,
           "outer_guard_seen": 0, "resource_seen": 0, "protocol_hash_ok_n": 0,
           "artifact_errors": [],
           "rule": "per-record stage: inner 默认无 / outer 必有 ckpt+preds / smoke 必有 ckpt"}
    for r in ok:
        v = verify_record_artifacts(dict(r), dirs["root"])
        if v["errors"]:
            art["artifact_errors"].extend(v["errors"][:2])
        ck_i = v.get("ckpt") or {}
        pr_i = v.get("preds") or {}
        if ck_i.get("declared") or ck_i.get("required"):
            art["ckpt_seen"] += 1
            art["ckpt_present_n"] += int(bool(ck_i.get("present")))
            art["ckpt_sha_ok_n"] += int(bool(ck_i.get("sha_ok")))
        if pr_i.get("declared") or pr_i.get("required"):
            art["preds_seen"] += 1
            art["preds_present_n"] += int(bool(pr_i.get("present")))
            art["preds_sha_ok_n"] += int(bool(pr_i.get("sha_ok")))
        ckpt_present &= bool(ck_i.get("present") or not v["ckpt_required"])
        ckpt_sha &= bool(ck_i.get("sha_ok") or not v["ckpt_required"])
        preds_present &= bool(pr_i.get("present") or not v["preds_required"])
        preds_sha &= bool(pr_i.get("sha_ok") or not v["preds_required"])
        og = r.get("outer_guard")
        if isinstance(og, dict):
            art["outer_guard_seen"] += 1
            pbs = og.get("positions_by_stream") or {}
            og_zero &= int(og.get("violations", -1)) == 0
            streams_ok &= int(pbs.get("A", 0)) > 0 and int(pbs.get("B", 0)) > 0
        else:
            og_zero = streams_ok = False
        rs = r.get("resource")
        if isinstance(rs, dict):
            art["resource_seen"] += 1
            res_dev_ok &= (expected is None or str(rs.get("actual_device")) == str(expected))
        else:
            res_dev_ok = False
        ph_ok = str(r.get("protocol_hash") or "") == protocol_hash()
        art["protocol_hash_ok_n"] += int(ph_ok)
        proto_ok &= ph_ok
    checks = {
        "n_ok_exact": (len(ok) == int(want_n)) if mode != "cpu_ci" else (len(ok) == int(want_n)),
        "both_arms_present": set(arms) == set(ARMS),
        "per_arm_balanced": (all(v == int(want_arm) for v in arms.values())
                             if want_arm else len(set(arms.values())) <= 1),
        "no_duplicate_resume_keys": len(set(keys)) == len(keys),
        "fold_set_matches": folds == expected_folds,
        "no_sentinel_leak": viol == 0,
        "sentinel_positions_checked": checked > 0,
        "stage_meta_present": bool(meta) if mode in ("smoke", "full") else True,
        "stage_meta_device_matches_expected": (expected is None or meta_dev is None
                                               or str(expected) == str(meta_dev)),
        "records_device_matches_expected": (expected is None
                                           or all(str(r.get("device")) == str(expected) for r in ok)),
        # ---- M3 新增：产物 / 闸门 / 设备 / 协议 ----
        "resource_actual_device_matches": bool(res_dev_ok),
        "outer_guard_zero_violations": bool(og_zero),
        "both_streams_checked": bool(streams_ok),
        "required_ckpt_present": bool(ckpt_present),
        "required_ckpt_sha256_matches": bool(ckpt_sha),
        "smoke_two_valid_ckpt": (mode != "smoke") or (art["ckpt_seen"] == 2 and art["ckpt_sha_ok_n"] == 2),
        "required_preds_present": bool(preds_present),
        "required_preds_sha256_matches": bool(preds_sha),
        "protocol_hash_matches": bool(proto_ok),
    }
    res = {"meta": {"arch": ARCH_TAG_OB + "_isolation_audit", "mode": mode,
                    "root": str(dirs["root"]), "fixture": fixture,
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                    "stage_meta_device": meta_dev, "expected_device": expected,
                    "sentinel": S, "cleanup_requested": bool(a.cleanup),
                    "overwrite_report": bool(a.overwrite_report)},
           "counts": {"n_ok": len(ok), "expected_n": int(want_n), "per_arm": dict(arms),
                      "expected_per_arm": want_arm, "folds": sorted(folds),
                      "expected_folds": sorted(expected_folds), "artifacts": art},
           "sentinel": {"violations": viol, "positions_checked": checked},
           "checks": checks}
    evidence = _evidence_paths(dirs)
    res["meta"]["evidence_files"] = [str(x) for x in evidence]
    sha_before = _sha_map(evidence)
    res["meta"]["sha_before"] = sha_before
    report = Path(a.report_out) if a.report_out else Path(dirs["root"]) / "isolation_audit_report.json"
    report = Path(report).resolve()
    if str(report) in sha_before:
        raise OptionBError(f"报告路径与原始证据冲突：{report}")
    if report.exists() and not a.overwrite_report:
        raise OptionBError(f"审计报告已存在且未允许覆盖：{report}（传 --overwrite-report 方可）")
    ok_all = all(bool(v) for v in checks.values())
    res["verdict"] = "PASS" if ok_all else "FAIL"
    guard_ob(report, dirs["root"]).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n",
                                              encoding="utf-8")
    sha_after = _sha_map(evidence)
    res["meta"]["sha_after"] = sha_after
    res["checks"]["post_write_evidence_unchanged"] = (sha_after == sha_before)
    if sha_after != sha_before:
        raise OptionBError("审计写报告期间原始证据被修改（只读纪律破坏）")
    res["verdict"] = "PASS" if all(bool(v) for v in res["checks"].values()) else "FAIL"
    guard_ob(report, dirs["root"]).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n",
                                              encoding="utf-8")
    print(json.dumps({"verdict": res["verdict"], "mode": mode,
                      "counts": res["counts"], "checks": res["checks"],
                      "post_write_evidence_unchanged": res["checks"]["post_write_evidence_unchanged"]},
                     ensure_ascii=False, indent=1))
    return 0 if res["verdict"] == "PASS" else 2


def main() -> int:
    ap = argparse.ArgumentParser(description="EXP022 Option B 生产 runner")
    ap.add_argument("--stage", required=True,
                    choices=["dry-run", "smoke", "inner", "select", "outer", "isolation-audit"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fixture", default="real", choices=["real", "synthetic"])
    ap.add_argument("--backbone", default="real", choices=["real", "tiny"])
    ap.add_argument("--n-synth", type=int, default=0)
    ap.add_argument("--sandbox-root", default=None)
    ap.add_argument("--cpu-ci-micro-slice", action="store_true", default=False)
    ap.add_argument("--n-train", type=int, default=0)
    ap.add_argument("--n-val", type=int, default=0)
    ap.add_argument("--bs", type=int, default=None)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--max-epochs", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fold", default="X")
    ap.add_argument("--inner-val", default="G")
    ap.add_argument("--save-inner-ckpt", action="store_true", default=False)
    ap.add_argument("--prod-root", default=None)
    ap.add_argument("--expected-device", default=None)
    ap.add_argument("--cleanup", action="store_true", default=False)
    ap.add_argument("--report-out", default=None)
    ap.add_argument("--overwrite-report", action="store_true", default=False)
    # Wave5a/F2：跨窗口断点续跑的双层预算门禁
    ap.add_argument("--window-id", default="")
    ap.add_argument("--window-deadline-ts", type=float, default=0.0)
    ap.add_argument("--window-max-sec", type=float, default=0.0)
    ap.add_argument("--window-buffer-sec", type=float, default=WINDOW_BUFFER_SEC)
    ap.add_argument("--cumulative-budget-sec", type=float, default=CUMULATIVE_BUDGET_SEC)
    a = ap.parse_args()
    if a.fixture == "synthetic" or a.backbone == "tiny":
        install_real_read_guard()
    if a.stage == "dry-run":
        return stage_dry_run()
    if a.stage == "smoke":
        try:
            return stage_smoke(a)
        except SmokeLockErrorOB as e:
            print(f"[SMOKE LOCK REJECTED] {e}", file=sys.stderr)
            return 4
    if a.stage == "inner":
        return stage_inner(a)
    if a.stage == "select":
        return stage_select(a)
    if a.stage == "outer":
        return stage_outer(a)
    return stage_isolation_audit(a)


if __name__ == "__main__":
    raise SystemExit(main())
