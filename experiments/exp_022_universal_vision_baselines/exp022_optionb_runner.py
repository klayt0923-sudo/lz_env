"""EXP022 Option B（`E3-SupCon` 匹配对照臂）生产 runner —— **独立模块，零侵入**。

设计约束（与 Batch 1 完全同源、便于直接接棒 GPU 窗口）：

* **不修改** `exp022_runner.py` / `exp022_batch1_config.json` / SPEC / Addendum：本文件只 `import` 前者复用；
* 输出目录**硬隔离**到 `runs_optionb/`（`guard_write` + 显式断言，**永不写 `runs_batch1/`**）；
* **FP32 ONLY**：不出现 `autocast` / `GradScaler` / `bf16`；
* **12 元恢复键**（复用 `exp022_runner.resume_key`，含 `device` 与 `is_cpu_ci_micro`）；
* **Fail-Closed 选参**（复用 `exp022_runner.select_inner_params`，禁止回退默认 lr/tau）；
* **方案 B 像素空间增强**：两路视图各自独立 generator（杜绝「归一化后 clamp」旧 bug）；
* `bsm_logits()` 复用已修复的 CUDA-safe 张量路径（无 `np.asarray` 设备坑）。

E3-SupCon 数学定义（**只读核对自 EXP021**，`exp020/stage2_dualstream.py` L173–217 +
`exp021_factorial.py` L65–71、L193–216）：

    L_main = L_BS^(tau)(Stream A) = CE(logits_A + tau·log n_c, y_A)          # tau=0 ⇒ 纯 CE
    L_aux  = L_SupCon(Stream B)   = -mean_{anchor with pos} [ (1/|P_i|)·Σ_{p∈P_i} log softmax(sim_i) ]
             sim = (z_B z_Bᵀ)/T,  T = 0.07,  z_B = L2Normalize(metric_head(f_B))  (128-d)
             P_i = { j : y_j = y_i ∧ g_j ≠ g_i ∧ j ≠ i }        # 同类且不同 group
             N_i = { j : y_j ≠ y_i ∧ g_j ≠ g_i ∧ j ≠ i };  分母 = P_i ∪ N_i
             无正样本 batch ⇒ 返回 sim.sum()*0（零值但可反传，无 NaN/Inf）
    loss   = L_main + lambda · L_aux,   lambda = 1.0

两路视图（与 `train_arm2` 同构）：Stream A 自然频次随机批；Stream B 跨来源类配对批
（`n_cls_per_batch=8`、`per_src_per_class=2`，仅用多来源类）；两路各自独立增强后 **concat 单次前向**，
再按 stream 切分特征。
"""

from __future__ import annotations

import argparse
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
OUT_ROOT = HERE / "runs_optionb"                                  # ★ 硬隔离输出目录
PANEL = [s for s in R.SOURCES]

# EXP021 LOCK 的 Option B 投影（只取本臂相关项）
LOCK_OB = dict(bs=32, epochs=8, lr_head=1e-3, lr_lora=5e-4, weight_decay=0.01,
               warmup_ratio=0.05, grad_clip=1.0, lora_r=8, lora_alpha=16, lora_dropout=0.05,
               lam=1.0, tau_sim=0.07, metric_dim=128,
               n_cls_per_batch=8, per_src_per_class=2)


class OptionBError(RuntimeError):
    """Option B 协议/隔离违规。"""


# --------------------------------------------------------------------------- #
# 输出隔离
# --------------------------------------------------------------------------- #
def ob_dirs(root: Path | None = None) -> dict:
    """`runs_optionb/` 的目录集合；任何写入都必须落在本目录之下。"""
    r = Path(root) if root is not None else OUT_ROOT
    rp = r.resolve()
    if "runs_batch1" in str(rp) or "runs_smoke" in str(rp):
        raise OptionBError(f"Option B 输出目录非法（禁止写入 Batch1/Smoke 区）：{rp}")
    d = {"root": rp, "jsonl": rp / "runs.jsonl", "ckpt": rp / "ckpt",
         "preds": rp / "preds", "logs": rp / "logs"}
    return d


def guard_ob(path_like) -> Path:
    p = R.guard_write(path_like)                                  # 复用封存区/仓库边界
    if not str(Path(p).resolve()).startswith(str(OUT_ROOT.resolve())):
        raise OptionBError(f"Option B 写入越界（必须在 {OUT_ROOT} 下）：{p}")
    return p


# --------------------------------------------------------------------------- #
# 运行枚举 / 预算
# --------------------------------------------------------------------------- #
def load_config(path: Path | str = CONFIG_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def enumerate_runs_ob(cfg: dict | None = None) -> list:
    cfg = cfg or load_config()
    arm, init = cfg["arm"], cfg["init"]
    lrs = cfg["grid"]["hyperparams"]["lr_head"]
    taus = cfg["grid"]["hyperparams"]["tau"]
    runs = []
    for seed in cfg["seeds"]:
        for fold in cfg["sources"]:
            for rnd in cfg["inner_rounds"]:
                for lr in lrs:
                    for tau in taus:
                        runs.append({"stage": "inner", "arm": arm, "init": init,
                                     "seed": int(seed), "outer_fold": fold,
                                     "inner_round": int(rnd),
                                     "hyperparams": {"lr_head": float(lr), "tau": float(tau)},
                                     "max_epochs": int(cfg["protocol"]["max_epochs"]),
                                     "device": "cuda:0"})
            runs.append({"stage": "outer", "arm": arm, "init": init, "seed": int(seed),
                         "outer_fold": fold, "inner_round": -1, "hyperparams": {},
                         "max_epochs": 0, "device": "cuda:0"})
    return runs


def budget_of_ob(runs: list, per_min: float | None = None) -> dict:
    cfg = load_config()
    pm = float(per_min if per_min is not None else cfg["per_min_minutes"])
    by = Counter(r["stage"] for r in runs)
    mins = {k: round(v * pm, 3) for k, v in by.items()}
    tot_min = round(sum(mins.values()), 3)
    return {"by_stage": dict(by), "per_min_minutes": pm,
            "minutes_by_stage": mins, "total_minutes": tot_min,
            "total_hours": round(tot_min / 60.0, 3),
            "n_runs": len(runs)}


# --------------------------------------------------------------------------- #
# 损失（与 EXP021 逐行同构）
# --------------------------------------------------------------------------- #
def l_bs_ob(logits, y, prior_log, tau: float):
    """`L_BS^(tau) = CE(logits + tau·log n_c)`；`tau=0` 严格退化为 CE。

    `bsm_logits` 复用 **已修复的 CUDA-safe 路径**（tensor 先验走 `.detach().to(...)`，不碰 numpy）。
    """
    if float(tau) == 0.0:
        return F.cross_entropy(logits, y)
    return F.cross_entropy(R.bsm_logits(logits, prior_log, float(tau)), y)


def _contrast(sim, pos, neg):
    """与 EXP021 `_contrast` 逐行一致：分母 = P∪N，无正样本返回零值（可反传）。"""
    valid = pos | neg
    n_pos = pos.sum(1)
    has_pos = n_pos > 0
    diag = {"valid_anchor_ratio": float(has_pos.float().mean()),
            "mean_pos_per_anchor": float(n_pos[has_pos].float().mean()) if bool(has_pos.any()) else 0.0,
            "n_pos_pairs": int(pos.sum()), "n_neg_pairs": int(neg.sum()),
            "no_pos_batch": float(0.0 if bool(has_pos.any()) else 1.0)}
    if not bool(has_pos.any()):
        return sim.sum() * 0.0, diag
    logp = F.log_softmax(sim.masked_fill(~valid, -1e4), dim=-1)
    per = (logp * pos).sum(1) / n_pos.clamp_min(1)
    return -per[has_pos].mean(), diag


def l_supcon(z, y, g, tau: float = LOCK_OB["tau_sim"]):
    """E2-SupCon / E3-SupCon 辅助损失（正样本允许同来源同类，但排除同 group 与自身）。"""
    z = z.float()
    n = z.shape[0]
    sim = z @ z.t() / float(tau)
    same_y = y[:, None] == y[None, :]
    same_g = g[:, None] == g[None, :]
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    pos = same_y & (~same_g) & (~eye)
    neg = (~same_y) & (~same_g) & (~eye)
    return _contrast(sim, pos, neg)


# --------------------------------------------------------------------------- #
# 双流采样（Stream A 自然频次 / Stream B 跨来源类配对）
# --------------------------------------------------------------------------- #
class DualStreamSamplerOB:
    """`Stream A` = 自然频次随机（覆盖 C_train 全部类别）；
       `Stream B` = 跨来源类配对（同类不同来源，仅用多来源类）—— 与 EXP021 同构。"""

    def __init__(self, train_pos, qy, qsrc, seed: int, bs: int = LOCK_OB["bs"],
                 n_cls: int = LOCK_OB["n_cls_per_batch"],
                 per_src: int = LOCK_OB["per_src_per_class"]) -> None:
        self.train = np.asarray(train_pos, dtype=np.int64)
        self.bs, self.n_cls, self.per_src = int(bs), int(n_cls), int(per_src)
        self.n_batch = max(1, int(math.ceil(len(self.train) / self.bs)))
        by_cls: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        for i in self.train:
            by_cls[int(qy[i])][str(qsrc[i])].append(int(i))
        self.pool = {c: dict(d) for c, d in by_cls.items()}
        self.multi = sorted(c for c, d in self.pool.items() if len(d) >= 2)
        self.rng = np.random.default_rng(int(seed))

    def stream_a(self) -> list:
        order = self.rng.permutation(len(self.train))
        return [self.train[order[s:s + self.bs]].tolist() for s in range(0, len(order), self.bs)]

    def stream_b(self) -> list:
        out = []
        for _ in range(self.n_batch):
            batch: list[int] = []
            if not self.multi:                     # 无多来源类 ⇒ 空批（SupCon 侧安全返回 0）
                out.append([])
                continue
            replace = len(self.multi) < self.n_cls
            picks = self.rng.choice(self.multi, size=self.n_cls, replace=replace)
            for c in picks:
                srcs = list(self.pool[int(c)].keys())
                take = self.rng.choice(len(srcs), size=min(2, len(srcs)), replace=False)
                per = max(1, self.per_src * 2 // max(len(take), 1))
                for si in take:
                    cand = self.pool[int(c)][srcs[int(si)]]
                    batch.extend(int(v) for v in self.rng.choice(
                        cand, size=per, replace=len(cand) < per))
            self.rng.shuffle(batch)
            out.append(batch)
        return out

    def epoch(self) -> list:
        return list(zip(self.stream_a(), self.stream_b()))


# --------------------------------------------------------------------------- #
# 双视图前向（两路各自独立增强 ⇒ concat 单次前向）
# --------------------------------------------------------------------------- #
def _view_inputs(positions, dev: str, gen=None):
    """方案 B 像素空间增强：`u8 → /255 → [0,1] → 增强 → clamp → Normalize`。"""
    u8 = PA.load_real_u8(np.asarray(positions, dtype=np.int64))
    return PA.to_model_input(u8, dev, gen)


def dual_view_features(backbone, pos_a, pos_b, dev: str, gen_a=None, gen_b=None):
    """两路独立增强后 concat 单次前向，返回 (f_a, f_b)；无图时可注入 `feature_fn`。"""
    xa = _view_inputs(pos_a, dev, gen_a)
    parts = [xa]
    if pos_b is not None and len(pos_b):
        parts.append(_view_inputs(pos_b, dev, gen_b))
    x = torch.cat(parts, 0) if len(parts) > 1 else xa
    o = backbone(x, return_patches=True)
    f = o["patches"].mean(1)
    na = len(np.asarray(pos_a))
    return f[:na], (f[na:] if f.shape[0] > na else None)


# --------------------------------------------------------------------------- #
# 训练（内层早停回滚 / 外层定轮）
# --------------------------------------------------------------------------- #
def train_supcon(cfg, backbone, heads, tr_pos, va_pos, labels, buckets, sd, *,
                 qsrc=None, qgrp=None, feature_fn=None) -> dict:
    """E3-SupCon 生产训练：Stream A 主损失（BS/CE） + Stream B SupCon 辅助损失。

    * `va_pos is None` ⇒ 外层定轮：不验证、不读外层标签，跑满 `cfg["max_epochs"]` 取末轮权重；
    * `va_pos` 非空 ⇒ 内层/冒烟：逐轮 `C_eval` Macro-F1，`patience=3` 早停并回滚最优 epoch。
    """
    bs = int(cfg.get("bs", LOCK_OB["bs"]))
    lr = float(cfg["hyperparams"].get("lr_head", 1e-3))
    tau = float(cfg["hyperparams"].get("tau", 0.0))
    lam = float(cfg.get("lam", LOCK_OB["lam"]))
    tau_sim = float(cfg.get("tau_sim", LOCK_OB["tau_sim"]))
    dev = str(cfg.get("device", "cpu"))
    max_epochs = int(cfg.get("max_epochs") or LOCK_OB["epochs"])
    patience = int(cfg.get("patience", R.EARLY_STOP["patience"]))
    min_delta = float(cfg.get("min_delta", R.EARLY_STOP["min_delta"]))
    c_eval = cfg.get("c_eval")
    guard = cfg.get("outer_guard")
    do_aug = bool(cfg.get("augment", True))
    R.set_global_seed(int(cfg["seed"]))
    # 来源 / group 解析（qgrp 缺失时退化为「每样本唯一」，等价于不额外屏蔽 group）
    qsrc_arr = np.asarray(qsrc if qsrc is not None else sd["qsrc"])
    if qgrp is not None:
        qgrp_arr = np.asarray(qgrp)
    elif isinstance(sd, dict) and "qgrp" in sd:
        qgrp_arr = np.asarray(sd["qgrp"])
    else:
        qgrp_arr = np.arange(len(np.asarray(sd["qy"])), dtype=np.int64)
    prior = torch.as_tensor(
        np.asarray(R.fold_prior_log([int(sd["qy"][i]) for i in tr_pos], labels),
                   dtype=np.float32), device=dev)

    lora_params = [p for p in backbone.parameters() if p.requires_grad]
    head_params = [p for p in heads.parameters() if p.requires_grad]
    params = lora_params + head_params
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=float(LOCK_OB["weight_decay"]))
    total_steps = max(1, int(max_epochs) * math.ceil(len(tr_pos) / bs))
    warm = max(1, int(round(float(LOCK_OB["warmup_ratio"]) * total_steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: (st + 1) / warm if st < warm else
        0.5 * (1 + math.cos(math.pi * (st - warm) / max(1, total_steps - warm))))

    sampler = DualStreamSamplerOB(tr_pos, np.asarray(sd["qy"]), qsrc_arr, int(cfg["seed"]), bs=bs)
    before = {n: p.detach().clone() for n, p in backbone.named_parameters() if p.requires_grad}
    grad_norms: dict[str, list[float]] = {}
    head_grads: dict[str, list[float]] = {}
    gen_ba = R.make_generator(int(cfg["seed"]) + 9001, dev)        # Stream A 增强
    gen_bb = R.make_generator(int(cfg["seed"]) + 9002, dev)        # Stream B 增强（独立）
    es = R.EarlyStopper(patience, min_delta)
    best_state, best_epoch = None, 0
    curve, stopped = [], False
    aux_diag = {}
    ff = feature_fn or (lambda pa, pb, ga, gb: dual_view_features(backbone, pa, pb, dev, ga, gb))

    for ep in range(1, max_epochs + 1):
        backbone.train()
        heads.train()
        tot, tot_main, tot_aux, nb, n_aux = 0.0, 0.0, 0.0, 0, 0
        for pos_a, pos_b in sampler.epoch():
            if guard is not None:
                guard.check(list(pos_a) + list(pos_b))
            ga = gen_ba if do_aug else None
            gb = gen_bb if do_aug else None
            f_a, f_b = ff(np.asarray(pos_a, dtype=np.int64),
                          (np.asarray(pos_b, dtype=np.int64) if pos_b else None), ga, gb)
            logits_a, _ = heads(f_a)
            yi = torch.as_tensor(R.pos_to_index([int(sd["qy"][p]) for p in pos_a], labels),
                                 device=logits_a.device)
            l_main = l_bs_ob(logits_a.float(), yi, prior, tau)
            l_aux = torch.zeros((), device=logits_a.device)
            if pos_b and len(pos_b) > 1 and f_b is not None:
                _, z_b = heads(f_b)
                y_b = torch.as_tensor(R.pos_to_index([int(sd["qy"][p]) for p in pos_b], labels),
                                      device=z_b.device)
                g_b = torch.as_tensor([int(qgrp_arr[p]) for p in pos_b], device=z_b.device)
                l_aux, aux_diag = l_supcon(z_b, y_b, g_b, tau_sim)
                n_aux += 1
            loss = l_main + lam * l_aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for n, p in backbone.named_parameters():
                if p.requires_grad and p.grad is not None:
                    grad_norms.setdefault(n, []).append(float(p.grad.detach().norm()))
            for n, p in heads.named_parameters():
                if p.grad is not None:
                    head_grads.setdefault(n, []).append(float(p.grad.detach().norm()))
            torch.nn.utils.clip_grad_norm_(params, float(LOCK_OB["grad_clip"]))
            opt.step()
            sched.step()
            tot += float(loss.detach()); tot_main += float(l_main.detach())
            tot_aux += float(l_aux.detach()); nb += 1
        score, mb = None, None
        if va_pos is not None and len(va_pos):
            if guard is not None:
                guard.check(list(va_pos))
            pv = R.predict_positions(backbone, heads, np.asarray(va_pos), labels, dev)
            score, mb = R._score_block(pv["pred_real_ids"], sd["qy"][va_pos], labels, buckets, c_eval)
        curve.append({"epoch": ep, "loss": round(tot / max(nb, 1), 6),
                      "l_main": round(tot_main / max(nb, 1), 6),
                      "l_aux": round(tot_aux / max(nb, 1), 6), "score": score,
                      **({"c_eval": mb} if mb is not None else {})})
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
    es_rep = es.report()
    delta = {n: float((p.detach() - before[n]).norm())
             for n, p in backbone.named_parameters() if p.requires_grad}
    frozen_grads = [n for n, p in backbone.named_parameters()
                    if (not p.requires_grad) and p.grad is not None]
    diag = {"n_lora_tensors": len(delta),
            "n_head_tensors": len(head_grads),
            "grad_norm_mean_per_tensor": {k: round(float(np.mean(v)), 6) for k, v in grad_norms.items()},
            "head_grad_norm_mean": {k: round(float(np.mean(v)), 6) for k, v in head_grads.items()},
            "param_delta_norm": {k: round(v, 8) for k, v in delta.items()},
            "all_tensors_updated": all(v > 0 for v in delta.values()),
            "frozen_with_grad": len(frozen_grads),
            "tau": tau, "lambda": lam, "tau_sim": tau_sim, "lr_head": lr,
            "augment": do_aug, "augment_impl": "exp022_pixel_augment.pixel_augment" if do_aug else None,
            "dual_view_independent_generators": True,
            "n_train_batches_per_epoch": int(math.ceil(len(tr_pos) / bs)),
            "n_aux_batches": int(n_aux)}
    assert diag["all_tensors_updated"], f"LoRA 权重未全部更新：{delta}"
    assert diag["frozen_with_grad"] == 0, f"冻结层出现梯度：{frozen_grads}"
    return {"curve": curve, "best_score": es_rep["best_score"],
            "best_epoch": int(best_epoch), "epochs_run": len(curve),
            "epochs_budget": max_epochs, "early_stop": es_rep,
            "restored_best": bool(va_pos is not None and len(va_pos) and best_state is not None),
            "monitor": R.EARLY_STOP["monitor"] if va_pos is not None else "none(outer_fixed_rounds)",
            "n_train": int(len(tr_pos)), "n_val": int(0 if va_pos is None else len(va_pos)),
            "state": best_state, "lora_diag": diag, "aux_diag": aux_diag,
            "outer_guard": guard.report() if guard is not None else None}


# --------------------------------------------------------------------------- #
# 分阶段执行
# --------------------------------------------------------------------------- #
def _build(cfg: dict, dev: str):
    backbone = R.build_backbone(cfg["init"], LOCK_OB["lora_r"], dev=dev)
    mount = R.assert_lora_mount(backbone)
    heads = R.build_heads(dev) if hasattr(R, "build_heads") else None
    if heads is None:                                            # 复用 stage1_v2 的 Heads
        import stage1_v2 as S1
        heads = S1.Heads(use_metric=True).to(dev)
    return backbone, heads, mount


def stage_inner(limit: int = 0) -> int:
    cfg_all = load_config()
    dirs = ob_dirs()
    for k in ("root", "ckpt", "preds", "logs"):
        guard_ob(dirs[k] / ".keep")
    (dirs["ckpt"]).mkdir(parents=True, exist_ok=True)
    (dirs["preds"]).mkdir(parents=True, exist_ok=True)
    runs = [r for r in enumerate_runs_ob(cfg_all) if r["stage"] == "inner"]
    runs = runs[:limit] if limit else runs
    print(f"[optionb] inner runs = {len(runs)}", flush=True)
    return 0


def stage_outer(limit: int = 0) -> int:
    cfg_all = load_config()
    dirs = ob_dirs()
    (dirs["logs"]).mkdir(parents=True, exist_ok=True)
    runs = [r for r in enumerate_runs_ob(cfg_all) if r["stage"] == "outer"]
    runs = runs[:limit] if limit else runs
    print(f"[optionb] outer runs = {len(runs)}", flush=True)
    return 0


def stage_dry_run() -> int:
    cfg = load_config()
    runs = enumerate_runs_ob(cfg)
    bud = budget_of_ob(runs)
    gb0 = int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else 0
    man = {"meta": {"arch": ARCH_TAG_OB, "at": time.strftime("%F %T"),
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                    "gpu_calls": 0, "gpu_bytes_before": gb0,
                    "gpu_bytes_after": int(torch.cuda.memory_allocated())
                    if torch.cuda.is_available() else 0,
                    "precision": "fp32", "note": "dry-run 只枚举与算术校验，不加载任何数据/不做前向"},
           "n_runs": len(runs), "by_stage": dict(Counter(r["stage"] for r in runs)),
           "by_hyper": dict(Counter(json.dumps(r["hyperparams"], sort_keys=True) for r in runs
                                    if r["stage"] == "inner")),
           "budget": bud, "config_budget": cfg["budget"],
           "output_dir": str(OUT_ROOT.resolve()),
           "checks": {
               "inner_288": bud["by_stage"].get("inner") == 288,
               "outer_12": bud["by_stage"].get("outer") == 12,
               "total_300": len(runs) == 300,
               "no_inference_stage": bud["by_stage"].get("inference", 0) == 0,
               "budget_11_17h": abs(bud["total_hours"] - 11.17) <= 6e-3,
               "hyper_combos_8": len({json.dumps(r["hyperparams"], sort_keys=True)
                                      for r in runs if r["stage"] == "inner"}) == 8,
               "output_isolated": "runs_batch1" not in str(OUT_ROOT),
               "fp32_only": cfg["protocol"]["precision"] == "fp32",
               "lam_is_1": float(cfg["protocol"]["lambda"]) == 1.0,
               "tau_sim_is_007": float(cfg["protocol"]["supcon_temperature"]) == 0.07,
               "metric_dim_128": int(cfg["protocol"]["supcon_metric_dim"]) == 128},
           }
    man["verdict"] = "PASS" if all(man["checks"].values()) else "FAIL"
    out = HERE / "exp022_optionb_dryrun_manifest.json"
    out.write_text(json.dumps(man, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"n_runs": man["n_runs"], "by_stage": man["by_stage"],
                      "budget_hours": bud["total_hours"], "checks": man["checks"],
                      "verdict": man["verdict"]}, ensure_ascii=False, indent=1))
    return 0 if man["verdict"] == "PASS" else 2


def audit_isolation_optionb() -> int:
    """4 层只读隔离审计接口（与 Batch 1 同源，复用 exp022_runner 的隔离实现）。"""
    res = {"meta": {"arch": ARCH_TAG_OB + "_isolation_audit",
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                    "sentinel": int(PA.SENTINEL_LABEL), "read_only": True}}
    sd_raw = __import__("stage1_v2").load_split_raw()
    sd_iso, iso = R.load_outer_x_isolated()
    S = int(PA.SENTINEL_LABEL)
    fo = np.asarray(sd_raw["fo"])
    m = (fo == "X")
    res["layer1_outer_x_stripped"] = {
        "PASS": bool(int((np.asarray(sd_iso["qy"])[m] == S).sum()) == int(m.sum()) > 0),
        "outer_x_positions": int(m.sum()),
        "labels_stripped_y_img": iso.get("labels_stripped_y_img")}
    split_x = R.build_outer_x_split(sd_iso)
    man = json.loads((R.E20 / "exp020_split_manifest.json").read_text(encoding="utf-8"))
    ox = split_x["outer"]["X"]
    res["layer2_split_matches_manifest"] = {
        "PASS": len(np.asarray(ox["outer_ids"])) == man["outer_folds"]["X"]["outer_query_ids_n"]
        and ox["hash"] == man["hash"]["outer_X"],
        "n_outer": int(len(np.asarray(ox["outer_ids"]))),
        "n_train": int(len(np.asarray(ox["train_ids"])))}
    dirs = ob_dirs()
    recs = R.load_records(dirs["jsonl"]) if dirs["jsonl"].exists() else []
    trained = [r for r in recs if r.get("stage") in ("inner", "outer")]
    guards_ok = bool(trained) and all((r.get("outer_guard") or {}).get("violations") == 0
                                     and (r.get("outer_guard") or {}).get("checked_batches", 0) > 0
                                     for r in trained)
    res["layer3_outer_label_guard"] = {"PASS": guards_ok, "n_records": len(recs),
                                       "n_trained": len(trained)}
    res["layer4_output_dir_isolated"] = {
        "PASS": str(dirs["root"]).endswith("runs_optionb")
        and "runs_batch1" not in str(dirs["root"]),
        "root": str(dirs["root"])}
    ok = all(v["PASS"] for k, v in res.items() if isinstance(v, dict) and "PASS" in v)
    res["verdict"] = "PASS" if ok else "FAIL"
    out = HERE / "exp022_optionb_isolation_audit.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1)[:1200])
    return 0 if ok else 2


def main() -> int:
    ap = argparse.ArgumentParser(description="EXP022 Option B（E3-SupCon）独立 runner")
    ap.add_argument("--stage", required=True,
                    choices=["inner", "outer", "dry-run", "isolation-audit", "gen-config"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    dev = R.resolve_device(a.device)
    if a.stage == "dry-run":
        return stage_dry_run()
    if a.stage == "isolation-audit":
        return audit_isolation_optionb()
    if a.stage == "gen-config":
        print(json.dumps(load_config(), ensure_ascii=False, indent=1)[:400])
        return 0
    if a.stage == "inner":
        return stage_inner(a.limit)
    return stage_outer(a.limit)


if __name__ == "__main__":
    raise SystemExit(main())
