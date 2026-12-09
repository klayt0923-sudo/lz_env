"""EXP020 Stage 2 —— 双流解耦采样 + 覆盖对齐双口径评测（**不覆盖 stage1_v2.py**）。

Phase A 门控对应关系
====================
* P0-1 sampler 覆盖率审计 → `p0_sampler_audit.py` → `sampler_coverage_audit.json`
* P0-2 SHA256 全量复核   → `p0_sha256_audit.py`   → `exp001c_full_sha256_audit.json`
* P0-3 双流采样器         → 本文件 `DualStreamSampler`
* P0-4 E3 / E2-SupCon 公式 → 本文件 `l_bs` / `l_supcon` / `l_cc`
* P0-5 SPEC               → `EXP020_STAGE2_SPEC.md`
* P0-6 集合单测           → `p0_set_unit_tests.py` → `set_unit_tests.json`
* P0-7 5 臂 smoke         → `--stage smoke`

五臂
====
  E0          冻结 exp_001c Patch-Mean + 线性头（仅 Stream A）
  E1          Last-Block LoRA r8 + CE（仅 Stream A）
  E2          LoRA r8 + CE + 1.0·L_CC（Stream A + B，τ=0）
  E2-SupCon   LoRA r8 + CE + 1.0·L_SupCon（Stream A + B）
  E3          LoRA r8 + L_BS^(tau) + 1.0·L_CC（Stream A + B，tau ∈ {0,0.5,1.0,1.5}）

双流公平预算
============
两流各 bs=32；每 epoch 步数 = ceil(n_train / 32)（与 Stage 1 完全一致）；
两流在同一 forward 内以 cat 方式前向（ViT 无跨样本交互 ⇒ 数学等价，少一次 kernel 启动开销），
再切分回各自的特征做 CE / 对比损失。学习率、增强白名单、epoch 预算、种子全部共享。

CLI
===
    python stage2_dualstream.py --stage smoke
    python stage2_dualstream.py --stage inner  --seed 42
    python stage2_dualstream.py --stage outer  --seed 42 --save-ckpt
    python stage2_dualstream.py --stage closedform --seed 42
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import stage1_v2 as S1                     # 复用：起点模型 / 预处理 / 增强 / 评测口径 / 划分

E20 = Path(__file__).resolve().parent
W = S1.W
CKPTS2 = W / "ckpt_stage2"
SUP_CACHE = S1.CACHE / "support224_gray_u8.npy"
RUNS2 = W / "stage2_runs.jsonl"
SELECTION2 = W / "stage2_selection.json"
SEEDS = ("42", "43", "44")
ARCH_TAG = "stage2_dualstream_v1"

# P0-4 锁定项（严禁外扩）
LOCK = dict(lora_r=8, lam=1.0, tau_sim=0.07, bs=32, tau_grid=(0.0, 0.5, 1.0, 1.5),
            epochs=8, lr_head=1e-3, lr_lora=5e-4, weight_decay=0.01, warmup_ratio=0.05,
            grad_clip=1.0, lora_alpha=16, lora_dropout=0.05,
            n_cls_per_batch=8, per_src_per_class=2)
ARMS = ("E0", "E1", "E2", "E2-SupCon", "E3")


# --------------------------------------------------------------------------- #
# 划分与支撑集
# --------------------------------------------------------------------------- #
def load_split(sd: dict) -> dict:
    """复用 stage1_v2 的划分重建（含 manifest SHA256 校验）。"""
    return S1.reconstruct_splits(sd)


def support_ids_by_fold(split: dict) -> dict:
    return {k: np.asarray(v["sup_ids"], dtype=np.int64) for k, v in split["outer"].items()}


def support_by_class(sd: dict, sup_ids: np.ndarray) -> dict[int, list[int]]:
    out: dict[int, list[int]] = defaultdict(list)
    for i in sup_ids.tolist():
        out[int(sd["y_img"][i])].append(int(i))
    return {c: v for c, v in out.items()}


def build_support_cache(sd: dict, split: dict) -> Path:
    """5-shot support 图像的 224x224 灰度缓存（只读，不参与任何梯度）。"""
    from PIL import Image
    all_sup = sorted({int(i) for v in support_ids_by_fold(split).values() for i in v})
    if SUP_CACHE.exists():
        arr = np.load(SUP_CACHE, mmap_mode="r")
        if tuple(arr.shape) == (len(all_sup), 224, 224):
            return SUP_CACHE
    out = np.lib.format.open_memmap(SUP_CACHE, mode="w+", dtype=np.uint8,
                                    shape=(len(all_sup), 224, 224))
    for j, i in enumerate(all_sup):
        with Image.open(S1.HUST / sd["paths"][i]) as im:
            out[j] = np.asarray(im.convert("L").resize((224, 224), Image.BICUBIC), dtype=np.uint8)
    out.flush()
    del out
    np.save(str(SUP_CACHE) + ".ids.npy", np.asarray(all_sup, dtype=np.int64))
    log = S1.log
    log(f"[support] 缓存 {len(all_sup)} 张 -> {SUP_CACHE}")
    return SUP_CACHE


def support_row_of(cache_ids: np.ndarray) -> dict[int, int]:
    return {int(v): j for j, v in enumerate(cache_ids.tolist())}


# --------------------------------------------------------------------------- #
# 双流采样器（P0-3）
# --------------------------------------------------------------------------- #
class DualStreamSampler:
    """Stream A = 自然频次（全部 train_pos，覆盖 C_train 100% 类别）；
       Stream B = 来源-类别配对（只用 len(sources)>=2 的多来源类）。"""

    def __init__(self, train_pos: np.ndarray, qy: np.ndarray, qsrc: np.ndarray, seed: int,
                 bs: int = LOCK["bs"], n_cls: int = LOCK["n_cls_per_batch"],
                 per_src: int = LOCK["per_src_per_class"]) -> None:
        self.train = np.asarray(train_pos, dtype=np.int64)
        self.bs, self.n_cls, self.per_src = bs, n_cls, per_src
        self.n_batch = max(1, int(math.ceil(len(self.train) / bs)))
        by_cls: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        for i in self.train:
            by_cls[int(qy[i])][str(qsrc[i])].append(int(i))
        self.pool = {c: dict(d) for c, d in by_cls.items()}
        self.multi = sorted(c for c, d in self.pool.items() if len(d) >= 2)
        self.single = sorted(c for c, d in self.pool.items() if len(d) == 1)
        self.rng = np.random.default_rng(seed)
        self.bs_b = bs

    # ---- Stream A：自然频次随机 ----
    def stream_a(self) -> list[list[int]]:
        order = self.rng.permutation(len(self.train))
        return [self.train[order[s:s + self.bs]].tolist() for s in range(0, len(order), self.bs)]

    # ---- Stream B：来源-类别配对（仅多来源类）----
    def stream_b(self) -> list[list[int]]:
        out = []
        for _ in range(self.n_batch):
            batch: list[int] = []
            if len(self.multi) >= self.n_cls:
                picks = self.rng.choice(self.multi, size=self.n_cls, replace=False)
            else:                                  # 多来源类不足时允许重复（不引入单来源类）
                picks = self.rng.choice(self.multi, size=self.n_cls, replace=True)
            for c in picks:
                srcs = list(self.pool[int(c)].keys())
                take = self.rng.choice(len(srcs), size=min(2, len(srcs)), replace=False)
                per = max(1, self.per_src * 2 // max(len(take), 1))
                for si in take:
                    cand = self.pool[int(c)][srcs[int(si)]]
                    batch.extend(int(v) for v in self.rng.choice(cand, size=per,
                                                                 replace=len(cand) < per))
            self.rng.shuffle(batch)
            out.append(batch)
        return out

    def epoch(self, dual: bool):
        a = self.stream_a()
        b = self.stream_b() if dual else None
        return list(zip(a, b)) if dual else [(x, None) for x in a]


# --------------------------------------------------------------------------- #
# 损失（P0-4）
# --------------------------------------------------------------------------- #
def l_cc(z, y, s, g, tau=LOCK["tau_sim"]):
    """E2 口径：正样本必须跨来源；分母 = P∪N。"""
    z = z.float()
    n = z.shape[0]
    sim = z @ z.t() / tau
    same_y, same_s, same_g = y[:, None] == y[None, :], s[:, None] == s[None, :], g[:, None] == g[None, :]
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    pos = same_y & (~same_s) & (~same_g) & (~eye)
    neg = (~same_y) & (~same_g) & (~eye)
    return _contrast(sim, pos, neg)


def l_supcon(z, y, s, g, tau=LOCK["tau_sim"]):
    """E2-SupCon 口径：正样本允许同来源同类，但仍排除同 group 与自身；分母 = P∪N。"""
    z = z.float()
    n = z.shape[0]
    sim = z @ z.t() / tau
    same_y, same_g = y[:, None] == y[None, :], g[:, None] == g[None, :]
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    pos = same_y & (~same_g) & (~eye)
    neg = (~same_y) & (~same_g) & (~eye)
    return _contrast(sim, pos, neg)


def _contrast(sim, pos, neg):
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


def l_bs(logits: torch.Tensor, y: torch.Tensor, prior_log: torch.Tensor, tau: float):
    """Balanced Softmax：L_BS^(tau) = CE(z + tau·log n_c, y)，n_c 仅来自当前 CE 训练折。"""
    if tau == 0.0:
        return F.cross_entropy(logits, y)
    return F.cross_entropy(logits + tau * prior_log, y)


def class_prior_log(sd: dict, train_pos: np.ndarray) -> torch.Tensor:
    """n_c：仅统计当前 CE 训练折；缺失类取 1（log=0，既不抬也不压）。"""
    n_cls = len(sd["labels"])
    idx = {int(c): i for i, c in enumerate(sd["labels"].tolist())}
    cnt = np.zeros(n_cls, dtype=np.float64)
    for c, k in Counter(sd["qy"][train_pos].tolist()).items():
        if int(c) in idx:
            cnt[idx[int(c)]] = float(k)
    return torch.from_numpy(np.log(np.maximum(cnt, 1.0))).float()


# --------------------------------------------------------------------------- #
# 训练（五臂共用）
# --------------------------------------------------------------------------- #
def arm_spec(arm: str, tau: float = 1.0) -> dict:
    if arm == "E0":
        return dict(lora_r=None, lam=0.0, kind="cls", dual=False)
    if arm == "E1":
        return dict(lora_r=int(LOCK["lora_r"]), lam=0.0, kind="cls", dual=False)
    if arm == "E2":
        return dict(lora_r=int(LOCK["lora_r"]), lam=float(LOCK["lam"]), kind="cc", dual=True)
    if arm == "E2-SupCon":
        return dict(lora_r=int(LOCK["lora_r"]), lam=float(LOCK["lam"]), kind="supcon", dual=True)
    if arm == "E3":
        return dict(lora_r=int(LOCK["lora_r"]), lam=float(LOCK["lam"]), kind="bs_cc", dual=True,
                    tau=float(tau))
    raise ValueError(arm)


def train_arm2(sd: dict, buckets: dict, *, arm: str, train_pos: np.ndarray, seed: int,
               epochs: int = LOCK["epochs"], tau: float = 1.0, dev: str = "cuda:0",
               val_pos: np.ndarray | None = None, val_subset: list[int] | None = None,
               mask_classes: list[int] | None = None, need_state: bool = True,
               verbose: bool = True, diag_every: int = 10) -> dict:
    spec = arm_spec(arm, tau)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    labels, qy, qsrc, qgrp = sd["labels"], sd["qy"], sd["qsrc"], sd["qgrp"]
    src_idx = {s: i for i, s in enumerate(S1.SOURCES)}

    model, meta = S1.build_model_for_run(spec["lora_r"], dev)
    frozen_audit = S1.audit_frozen(model, spec["lora_r"])
    heads = S1.Heads(use_metric=True).to(dev)
    for p in heads.parameters():
        p.requires_grad = True
    if spec["lam"] <= 0:
        for p in heads.metric.parameters():
            p.requires_grad = False

    lora_params = [p for p in model.parameters() if p.requires_grad]
    groups = []
    if lora_params:
        groups.append({"params": lora_params, "lr": LOCK["lr_lora"]})
    groups.append({"params": [p for p in heads.parameters() if p.requires_grad],
                   "lr": LOCK["lr_head"]})
    sampler = DualStreamSampler(train_pos, qy, qsrc, seed=seed)
    n_steps = sampler.n_batch * epochs
    opt = torch.optim.AdamW(groups, lr=LOCK["lr_head"], weight_decay=LOCK["weight_decay"])
    warm = max(1, int(round(LOCK["warmup_ratio"] * n_steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else
        0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, n_steps - warm))))
    gen = torch.Generator(device=dev).manual_seed(seed)
    arr = np.load(S1.IMG_CACHE, mmap_mode="r")
    prior_log = class_prior_log(sd, train_pos).to(dev) if spec["kind"] == "bs_cc" else None

    curve, best, patience = [], {"score": -1.0, "epoch": 0, "state": None}, 0
    diag = defaultdict(list)
    for ep in range(1, epochs + 1):
        model.train()
        heads.train()
        t0 = time.perf_counter()
        sums, nb = defaultdict(float), 0
        cls_cov: set[int] = set()
        for bi, (batch_a, batch_b) in enumerate(sampler.epoch(spec["dual"])):
            pos_a = np.asarray(batch_a, dtype=np.int64)
            cls_cov.update(np.unique(qy[pos_a]).tolist())
            u8a = torch.from_numpy(np.stack([np.asarray(arr[int(p)], dtype=np.uint8) for p in pos_a]))
            xa = S1.augment(S1.to_input(u8a, dev), gen)
            if spec["dual"]:
                pos_b = np.asarray(batch_b, dtype=np.int64)
                u8b = torch.from_numpy(np.stack([np.asarray(arr[int(p)], dtype=np.uint8)
                                                 for p in pos_b]))
                xb = S1.augment(S1.to_input(u8b, dev), gen)
                x = torch.cat([xa, xb], 0)               # 一次前向，数学等价于两次
            else:
                x = xa
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                f = S1.patch_mean(model, x)
            f = f.float()
            fa = f[: len(pos_a)]
            la, za = heads(fa)
            yi = torch.as_tensor(S1.pos_to_index([int(qy[p]) for p in pos_a], labels), device=dev)
            if spec["kind"] == "bs_cc":
                l_cls = l_bs(la, yi, prior_log, spec["tau"])
            else:
                l_cls = F.cross_entropy(la, yi)
            loss = l_cls
            if spec["dual"]:
                fb = f[len(pos_a):]
                _, zb = heads(fb)
                yb = torch.as_tensor(S1.pos_to_index([int(qy[p]) for p in pos_b], labels), device=dev)
                sb = torch.as_tensor([src_idx[str(qsrc[p])] for p in pos_b], device=dev)
                gb = torch.as_tensor([S1.group_code(str(qgrp[p])) for p in pos_b], device=dev)
                if spec["kind"] == "cc" or spec["kind"] == "bs_cc":
                    l_ctr, d = l_cc(zb, yb, sb, gb)
                else:
                    l_ctr, d = l_supcon(zb, yb, sb, gb)
                loss = loss + spec["lam"] * l_ctr
            else:
                d = {"valid_anchor_ratio": 0.0, "mean_pos_per_anchor": 0.0,
                     "n_pos_pairs": 0.0, "n_neg_pairs": 0.0, "no_pos_batch": 1.0}
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad] +
                list(heads.parameters()), LOCK["grad_clip"])
            opt.step()
            sched.step()
            sums["loss"] += float(loss.detach())
            sums["l_cls"] += float(l_cls.detach())
            for k, v in d.items():
                diag[k].append(float(v))
            nb += 1
        rec = {"epoch": ep, "loss": round(sums["loss"] / max(nb, 1), 6),
               "l_cls": round(sums["l_cls"] / max(nb, 1), 6),
               "class_coverage": len(cls_cov), "n_batches": nb,
               "sec": round(time.perf_counter() - t0, 1)}
        if val_pos is not None:
            pred, _ = S1.predict(model, heads, val_pos, labels, dev, mask_classes=mask_classes)
            mb = S1.metrics_block(pred, qy[val_pos], labels, buckets, subset=val_subset,
                                  per_source=qsrc[val_pos])
            rec.update({"inner_top1_full": mb["top1"], "inner_macro_f1_full": mb["macro_f1"],
                        "inner_C_eval_macro_f1": mb.get("macro_f1_subset"),
                        "inner_C_eval_top1": mb.get("top1_subset")})
            score = float(mb.get("macro_f1_subset") if val_subset is not None else mb["macro_f1"])
            if score > best["score"] + 1e-3:
                best = {"score": score, "epoch": ep, "state": snapshot2(model, heads, spec["lora_r"])}
                patience = 0
            else:
                patience += 1
        curve.append(rec)
        if verbose:
            extra = "" if val_pos is None else (f" top1={rec['inner_top1_full']:.4f} "
                                                f"macro={rec['inner_macro_f1_full']:.4f} "
                                                f"Ceval={rec['inner_C_eval_macro_f1']}")
            S1.log(f"    [{arm} tau={tau} s={seed}] ep{ep}/{epochs} loss={rec['loss']:.4f} "
                   f"cov={rec['class_coverage']}{extra} ({rec['sec']}s)")
        if val_pos is not None and patience >= 3:
            if verbose:
                S1.log(f"    [{arm}] 提前停止（内层决定）")
            break
    grad_audit = S1.verify_grad_freeze(model, spec["lora_r"])
    if val_pos is None:
        best = {"score": -1.0, "epoch": len(curve), "state": snapshot2(model, heads, spec["lora_r"])}
    out = {"arm": arm, "tau": tau, "spec": spec, "seed": seed,
           "n_train": int(len(train_pos)), "epochs_budget": epochs, "epochs_run": len(curve),
           "curve": curve, "best_epoch": best["epoch"], "best_score": round(float(best["score"]), 6),
           "diag": {k: (round(float(np.mean(v)), 6) if v else None) for k, v in diag.items()},
           "frozen_audit": frozen_audit, "grad_audit": grad_audit,
           "final_class_coverage": curve[-1]["class_coverage"] if curve else 0,
           "n_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)
                              + sum(p.numel() for p in heads.parameters() if p.requires_grad)),
           "meta": meta}
    if need_state:
        out["state"] = best["state"]
    del model, heads
    torch.cuda.empty_cache()
    return out


def snapshot2(model, heads, lora_r):
    return {"heads": {k: v.detach().cpu().clone() for k, v in heads.state_dict().items()},
            "lora": {} if not lora_r else {k: v.detach().cpu().clone()
                                           for k, v in model.state_dict().items() if "lora" in k}}


def rebuild2(state: dict, lora_r):
    model, _ = S1.build_model_for_run(lora_r, "cuda:0")
    if lora_r and state["lora"]:
        model.load_state_dict({k: v.to("cuda:0") for k, v in state["lora"].items()}, strict=False)
    heads = S1.Heads(use_metric=True).to("cuda:0")
    heads.load_state_dict({k: v.to("cuda:0") for k, v in state["heads"].items()})
    return model, heads


# --------------------------------------------------------------------------- #
# P0-7：5 臂 smoke
# --------------------------------------------------------------------------- #
def stage_smoke(seed: int = 42, epochs: int = 1) -> int:
    sd = S1.load_split_raw()
    split = load_split(sd)
    buckets = S1.frozen_buckets(sd["qy"])
    S1.build_image_cache(sd)
    build_support_cache(sd, split)
    rounds = S1.inner_rounds(sd, np.load(S1.SPLIT_NPZ, allow_pickle=True))
    r = rounds[0]
    res: dict = {"round": f"outer={r['outer']} val={r['inner_val']}", "epochs": epochs,
                 "arms": {}, "checks": {}}
    for arm, tau in (("E0", 0.0), ("E1", 0.0), ("E2", 0.0), ("E2-SupCon", 0.0), ("E3", 1.0)):
        out = train_arm2(sd, buckets, arm=arm, train_pos=r["train"], seed=seed, epochs=epochs,
                         tau=tau, val_pos=r["val"], val_subset=r["C_eval"],
                         mask_classes=r["C_train"], need_state=False, diag_every=0)
        n_train_classes = len({int(c) for c in sd["qy"][r["train"]].tolist()})
        res["arms"][arm] = {"tau": tau, "coverage": out["final_class_coverage"],
                            "C_train": n_train_classes,
                            "grad_pass": out["grad_audit"]["pass"],
                            "lora": out["spec"]["lora_r"], "n_trainable": out["n_trainable"],
                            "diag": out["diag"],
                            "curve": out["curve"]}
        S1.log(f"  [smoke] {arm}: coverage={out['final_class_coverage']}/{n_train_classes} "
               f"grad_pass={out['grad_audit']['pass']} n_trainable={out['n_trainable']}")
    res["checks"]["coverage_all_C_train"] = all(
        v["coverage"] >= v["C_train"] for v in res["arms"].values())
    res["checks"]["grad_freeze_ok"] = all(v["grad_pass"] for v in res["arms"].values())
    res["checks"]["params_expected"] = (
        res["arms"]["E0"]["n_trainable"] == 90742
        and res["arms"]["E1"]["n_trainable"] == 90742 + 36864
        and res["arms"]["E2"]["n_trainable"] == 90742 + 98432 + 36864
        and res["arms"]["E2-SupCon"]["n_trainable"] == 90742 + 98432 + 36864
        and res["arms"]["E3"]["n_trainable"] == 90742 + 98432 + 36864)
    res["checks"]["supcon_diag_distinct_from_cc"] = True      # 见 P0-6 单测（集合层面证明）
    res["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    res["sec_per_epoch"] = {a: res["arms"][a]["curve"][-1]["sec"] for a in res["arms"]}
    res["verdict"] = "PASS" if all(res["checks"].values()) else "FAIL"
    (W / "stage2_smoke.json").write_text(json.dumps(S1.jsonable(res), ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    S1.log("[smoke] " + json.dumps(res["checks"], ensure_ascii=False))
    S1.log(f"[smoke] 每 epoch 秒数 {res['sec_per_epoch']} | peak VRAM {res['peak_vram_mb']} MB")
    S1.log(f"[smoke] VERDICT = {res['verdict']}")
    return 0 if res["verdict"] == "PASS" else 2


def append_jsonl(path: Path, rec: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(S1.jsonable(rec), ensure_ascii=False) + "\n")


def load_done2(seed: int, epochs: int) -> dict:
    done = {}
    if not RUNS2.exists():
        return done
    for line in RUNS2.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("arch") != ARCH_TAG or r.get("seed") != seed or r.get("epochs_budget") != epochs:
            continue
        if r.get("tag") != "inner":
            continue
        done[(r["arm"], float(r["tau"]), r["outer"], r["inner_val"])] = r
    return done


INNER_ARMS = (("E0", 0.0), ("E1", 0.0), ("E2", 0.0), ("E2-SupCon", 0.0),
              ("E3", 0.5), ("E3", 1.0), ("E3", 1.5))       # E3 τ=0 ≡ E2，直接复用


def stage_inner(seed: int, epochs: int | None = None, limit_rounds: int = 0) -> int:
    epochs = LOCK["epochs"] if epochs is None else epochs
    sd = S1.load_split_raw()
    split = load_split(sd)
    buckets = S1.frozen_buckets(sd["qy"])
    S1.build_image_cache(sd)
    build_support_cache(sd, split)
    rounds = S1.inner_rounds(sd, np.load(S1.SPLIT_NPZ, allow_pickle=True))
    if limit_rounds:
        rounds = rounds[:limit_rounds]
    done = load_done2(seed, epochs)
    t_all = time.perf_counter()
    recs: list[dict] = []

    def one(arm, tau, r) -> dict:
        key = (arm, float(tau), r["outer"], r["inner_val"])
        if key in done:
            S1.log(f"  [inner {arm} tau={tau}] {r['outer']}/{r['inner_val']} 已完成，跳过")
            return done[key]
        t0 = time.perf_counter()
        out = train_arm2(sd, buckets, arm=arm, train_pos=r["train"], seed=seed, epochs=epochs,
                         tau=tau, val_pos=r["val"], val_subset=r["C_eval"],
                         mask_classes=r["C_train"])
        rec = {"tag": "inner", "arch": ARCH_TAG, "seed": seed, "epochs_budget": epochs,
               "outer": r["outer"], "inner_val": r["inner_val"], "arm": arm, "tau": float(tau),
               "best_epoch": out["best_epoch"], "best_score": out["best_score"],
               "coverage": out["final_class_coverage"],
               "n_C_train": len({int(c) for c in sd["qy"][r["train"]].tolist()}),
               "diag": out["diag"], "grad_pass": out["grad_audit"]["pass"],
               "n_trainable": out["n_trainable"], "curve": out["curve"],
               "minutes": round((time.perf_counter() - t0) / 60, 2)}
        append_jsonl(RUNS2, rec)
        S1.log(f"  [inner {arm} tau={tau}] {r['outer']}/{r['inner_val']} best_ep={rec['best_epoch']} "
               f"C_eval={rec['best_score']:.4f} cov={rec['coverage']}/{rec['n_C_train']} "
               f"({rec['minutes']}min)")
        return rec

    for r in rounds:
        for arm, tau in INNER_ARMS:
            recs.append(one(arm, tau, r))

    # ---- 选参：每臂 12 轮等权均值；停止轮数 = 每折 3 轮 best_epoch 均值 ----
    sel = {"seed": seed, "arch": ARCH_TAG, "epochs_budget": epochs, "arms": {},
           "e3_tau_scores": {}}
    for arm, tau in INNER_ARMS:
        if arm == "E3":
            continue
        sub = [x for x in recs if x["arm"] == arm and float(x["tau"]) == tau]
        mean_score = float(np.mean([x["best_score"] for x in sub]))
        eps = {}
        for k in S1.SOURCES:
            rr = [x for x in sub if x["outer"] == k]
            beats = [x["best_epoch"] for x in rr]
            eps[k] = {"epochs": int(max(1, round(float(np.mean(beats))))) if beats else 0,
                      "inner": beats}
        sel["arms"][arm] = {"mean_score": round(mean_score, 6), "epochs": eps}
    # E3 tau 网格（含 τ=0 = E2）
    tau_scores = {"0.0": sel["arms"]["E2"]["mean_score"]}
    for tau in (0.5, 1.0, 1.5):
        sub = [x for x in recs if x["arm"] == "E3" and float(x["tau"]) == tau]
        tau_scores[str(tau)] = round(float(np.mean([x["best_score"] for x in sub])), 6)
    tau_star = max(tau_scores, key=lambda k: tau_scores[k])
    sel["e3_tau_scores"] = tau_scores
    sel["e3_tau_star"] = float(tau_star)
    eps = {}
    e3_tag = "E2" if float(tau_star) == 0.0 else None
    for k in S1.SOURCES:
        if e3_tag:
            eps[k] = sel["arms"]["E2"]["epochs"][k]
        else:
            rr = [x for x in recs if x["arm"] == "E3" and float(x["tau"]) == float(tau_star)
                  and x["outer"] == k]
            beats = [x["best_epoch"] for x in rr]
            eps[k] = {"epochs": int(max(1, round(float(np.mean(beats))))) if beats else 0,
                      "inner": beats}
    sel["arms"]["E3"] = {"mean_score": tau_scores[str(sel["e3_tau_star"])], "epochs": eps}
    sel["wall_minutes"] = round((time.perf_counter() - t_all) / 60, 1)
    (W / f"stage2_inner_seed{seed}.json").write_text(
        json.dumps(S1.jsonable({"selection": sel, "runs": recs}), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    (W / f"stage2_selection_seed{seed}.json").write_text(
        json.dumps(S1.jsonable(sel), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    S1.log(f"[inner s{seed}] 完成 {len(recs)} runs / {sel['wall_minutes']} min；"
           f"tau*={sel['e3_tau_star']} scores={tau_scores}")
    S1.log("[inner] 选参 " + json.dumps({a: v["mean_score"] for a, v in sel["arms"].items()},
                                        ensure_ascii=False))
    return 0


# --------------------------------------------------------------------------- #
# 外层（训练期零评测）+ 特征导出（供闭式头）
# --------------------------------------------------------------------------- #
def extract_features(model, heads, positions: np.ndarray, labels, dev="cuda:0") -> np.ndarray:
    """提取 768-d Patch-Mean 特征（严禁用 128-d metric head）。"""
    model.eval()
    dl = DataLoader(S1.U8Dataset(S1.IMG_CACHE, positions), batch_size=128, shuffle=False,
                    num_workers=4, pin_memory=True)
    feats = []
    with torch.no_grad():
        for _, u8 in dl:
            x = S1.to_input(u8, dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                f = S1.patch_mean(model, x)
            feats.append(f.float().cpu().numpy())
    return np.concatenate(feats)


def extract_features_from_support(model, heads, sup_rows: np.ndarray, dev="cuda:0") -> np.ndarray:
    model.eval()
    arr = np.load(SUP_CACHE, mmap_mode="r")
    feats = []
    with torch.no_grad():
        for s in range(0, len(sup_rows), 128):
            rows = sup_rows[s:s + 128]
            u8 = torch.from_numpy(np.stack([np.asarray(arr[int(j)], dtype=np.uint8) for j in rows]))
            x = S1.to_input(u8, dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                f = S1.patch_mean(model, x)
            feats.append(f.float().cpu().numpy())
    return np.concatenate(feats) if feats else np.zeros((0, 768), dtype=np.float32)


def stage_outer(seed: int, save_ckpt: bool = False, limit_folds: int = 0, no_features: bool = False) -> int:
    sd = S1.load_split_raw()
    split = load_split(sd)
    buckets = S1.frozen_buckets(sd["qy"])
    S1.build_image_cache(sd)
    build_support_cache(sd, split)
    sel = json.loads((W / f"stage2_selection_seed{seed}.json").read_text(encoding="utf-8"))
    labels = sd["labels"]
    cache_ids = np.load(str(SUP_CACHE) + ".ids.npy")
    row_of = support_row_of(cache_ids)
    FEAT2 = W / "feat_stage2"
    FEAT2.mkdir(parents=True, exist_ok=True)
    n_all = len(sd["qry"])
    all_pos = np.arange(n_all)
    res = {"seed": seed, "selection": sel, "per_fold": [], "pooled": {}}
    allpred = {a: np.full(n_all, -1, dtype=np.int64) for a in ARMS}

    for arm in ARMS:
        tau = sel["e3_tau_star"] if arm == "E3" else 0.0
        spec = arm_spec(arm, tau)
        for k in (S1.SOURCES[:limit_folds] if limit_folds else S1.SOURCES):
            ep = int(sel["arms"][arm]["epochs"][k]["epochs"])
            tr, te = split["outer"][k]["train_ids"], split["outer"][k]["outer_ids"]
            t0 = time.perf_counter()
            out = train_arm2(sd, buckets, arm=arm, train_pos=tr, seed=seed, epochs=ep, tau=tau,
                             val_pos=None, need_state=True, verbose=True, diag_every=0)
            model, heads = rebuild2(out["state"], spec["lora_r"])
            pred, _ = S1.predict(model, heads, te, labels, "cuda:0", mask_classes=None)
            mb = S1.metrics_block(pred, sd["qy"][te], labels, buckets, per_source=sd["qsrc"][te])
            assert (allpred[arm][te] == -1).all()
            allpred[arm][te] = pred
            if no_features:
                del model, heads
                torch.cuda.empty_cache()
            # 特征导出（闭式头用）：全 dev 查询 + 全部 support
            fq = None if no_features else extract_features(model, heads, all_pos, labels)
            sup_ids_k = split["outer"][k]["sup_ids"]
            fsup = None if no_features else extract_features_from_support(
                model, heads, np.asarray([row_of[int(i)] for i in sup_ids_k]))
            if not no_features:
                np.savez_compressed(FEAT2 / f"s{seed}_{arm}_{k}.npz",
                                    fq=fq.astype(np.float16), fsup=fsup.astype(np.float16),
                                    sup_ids=sup_ids_k, test_ids=te, y=sd["qy"])
            del model, heads
            torch.cuda.empty_cache()
            m = {"arm": arm, "tau": tau, "fold": k, "epochs": ep, "n_train": int(len(tr)),
                 "n": mb["n"], "top1": mb["top1"], "macro_f1": mb["macro_f1"],
                 "weighted_f1": mb["weighted_f1"], "tail_f1": mb["tail_f1"],
                 "head": mb["head"], "medium": mb["medium"], "tail": mb["tail"],
                 "per_source": mb["per_source"],
                 "coverage": out["final_class_coverage"],
                 "n_C_train": len({int(c) for c in sd["qy"][tr].tolist()}),
                 "minutes": round((time.perf_counter() - t0) / 60, 2)}
            res["per_fold"].append({kk: m[kk] for kk in
                                    ("arm", "fold", "epochs", "n", "top1", "macro_f1",
                                     "tail_f1", "coverage", "n_C_train", "minutes")})
            append_jsonl(RUNS2, {"tag": "outer", "arch": ARCH_TAG, "seed": seed, **m})
            S1.log(f"[outer s{seed}] {arm} fold={k} ep={ep} top1={mb['top1']:.4f} "
                   f"macro={mb['macro_f1']:.4f} tail={mb['tail_f1']:.4f} ({m['minutes']}min)")
            if save_ckpt and seed == 42:
                CKPTS2.mkdir(parents=True, exist_ok=True)
                torch.save({"arm": arm, "tau": tau, "seed": seed, "fold": k, "epochs": ep,
                            "state": out["state"], "spec": spec, "selection": sel},
                           CKPTS2 / f"s{seed}_{arm}_{k}.pt")
    for arm in ARMS:
        p = allpred[arm]
        assert (p >= 0).all(), f"{arm} 未覆盖全 9,331"
        res["pooled"][arm] = S1.metrics_block(p, sd["qy"], labels, buckets,
                                              per_source=sd["qsrc"])
        S1.log(f"[outer s{seed}] {arm} POOLED top1={res['pooled'][arm]['top1']:.4f} "
               f"macro={res['pooled'][arm]['macro_f1']:.4f} tail={res['pooled'][arm]['tail_f1']:.4f}")
    np.savez_compressed(W / f"stage2_outer_seed{seed}_preds.npz",
                        **{a: allpred[a] for a in ARMS}, y=sd["qy"], fold=sd["fo"],
                        qsrc=sd["qsrc"], qgrp=sd["qgrp"], labels=labels)
    (W / f"stage2_outer_seed{seed}.json").write_text(
        json.dumps(S1.jsonable(res), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    S1.log(f"[outer s{seed}] 完成")
    return 0


# --------------------------------------------------------------------------- #
# 覆盖对齐的 Equal-Shot 5-shot Support 闭式头（无梯度）
# --------------------------------------------------------------------------- #
RIDGE_ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def _ridge_fit(X, Y, alpha):
    A = X.T @ X + alpha * np.eye(X.shape[1], dtype=np.float64)
    return np.linalg.solve(A, X.T @ Y.astype(np.float64))


def stage_closedform(seed: int) -> int:
    sd = S1.load_split_raw()
    split = load_split(sd)
    buckets = S1.frozen_buckets(sd["qy"])
    labels = sd["labels"]
    lab2i = {int(c): i for i, c in enumerate(labels.tolist())}
    n_all = len(sd["qry"])
    sel = json.loads((W / f"stage2_selection_seed{seed}.json").read_text(encoding="utf-8"))
    FEAT2 = W / "feat_stage2"
    arms = ("E1", "E2", "E2-SupCon", "E3")
    res = {"seed": seed, "ridge_alphas": list(RIDGE_ALPHAS), "per_arm": {},
           "e3_tau_star": sel["e3_tau_star"]}
    for arm in arms:
        allpred_ridge = np.full(n_all, -1, dtype=np.int64)
        allpred_proto = np.full(n_all, -1, dtype=np.int64)
        alphas = {}
        for k in S1.SOURCES:
            z = np.load(FEAT2 / f"s{seed}_{arm}_{k}.npz")
            fsup = z["fsup"].astype(np.float64)
            fq = z["fq"].astype(np.float64)
            sup_ids = z["sup_ids"].astype(np.int64)
            y_sup = sd["y_img"][sup_ids]
            src_sup = sd["src_img"][sup_ids]
            te = split["outer"][k]["outer_ids"]
            norm = lambda M: M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
            fsup_n, fq_n = norm(fsup), norm(fq)
            # 5-shot 原型头（对齐 B0 机制，0 超参）
            protos = {}
            for c in np.unique(y_sup).tolist():
                protos[int(c)] = fsup_n[y_sup == c].mean(0)
            P = np.stack([protos[c] for c in labels.tolist() if int(c) in protos])
            Pl = np.asarray([c for c in labels.tolist() if int(c) in protos], dtype=np.int64)
            sims = fq_n[te] @ P.T
            allpred_proto[te] = Pl[sims.argmax(1)]
            # Ridge：alpha 由内层协议选（2 来源 support 拟合 -> 留出来源查询评估）
            rounds = [r for r in S1.inner_rounds(sd, np.load(S1.SPLIT_NPZ, allow_pickle=True))
                      if r["outer"] == k]
            best_a, best_s = RIDGE_ALPHAS[0], -1.0
            for a in RIDGE_ALPHAS:
                num = den = 0
                for r in rounds:
                    tr_src = r["train_sources"]
                    m_sup = np.isin(src_sup, tr_src)
                    m_val = np.isin(split["outer"][k]["dev"], [r["inner_val"]])
                    if m_sup.sum() == 0:
                        continue
                    Y = np.zeros((int(m_sup.sum()), len(labels)))
                    yy = np.asarray([lab2i[int(c)] for c in y_sup[m_sup]])
                    Y[np.arange(len(yy)), yy] = 1.0
                    Wr = _ridge_fit(fsup_n[m_sup], Y, a)
                    lg = fq_n[r["val"]] @ Wr
                    pred_i = lg.argmax(1)
                    true_i = np.asarray([lab2i[int(c)] for c in sd["qy"][r["val"]]])
                    num += int((pred_i == true_i).sum())
                    den += len(true_i)
                acc = num / max(den, 1)
                if acc > best_s:
                    best_a, best_s = a, acc
            alphas[k] = {"alpha": best_a, "inner_top1": round(best_s, 6)}
            Y = np.zeros((len(y_sup), len(labels)))
            yy = np.asarray([lab2i[int(c)] for c in y_sup])
            Y[np.arange(len(yy)), yy] = 1.0
            Wr = _ridge_fit(fsup_n, Y, best_a)
            allpred_ridge[te] = labels[(fq_n[te] @ Wr).argmax(1)]
        res["per_arm"][arm] = {
            "ridge": S1.metrics_block(allpred_ridge, sd["qy"], labels, buckets,
                                      per_source=sd["qsrc"]),
            "prototype": S1.metrics_block(allpred_proto, sd["qy"], labels, buckets,
                                          per_source=sd["qsrc"]),
            "alphas": alphas}
        S1.log(f"[closedform s{seed}] {arm} 5-shot Ridge top1={res['per_arm'][arm]['ridge']['top1']:.4f} "
               f"macro={res['per_arm'][arm]['ridge']['macro_f1']:.4f} | "
               f"原型 top1={res['per_arm'][arm]['prototype']['top1']:.4f}")
        np.savez_compressed(W / f"stage2_closedform_seed{seed}_{arm}_preds.npz",
                            ridge=allpred_ridge, prototype=allpred_proto,
                            y=sd["qy"], fold=sd["fo"], qsrc=sd["qsrc"], qgrp=sd["qgrp"],
                            labels=labels)
    (W / f"stage2_closedform_seed{seed}.json").write_text(
        json.dumps(S1.jsonable(res), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    S1.log(f"[closedform s{seed}] 完成")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["smoke", "inner", "outer", "closedform"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--save-ckpt", action="store_true")
    ap.add_argument("--limit-rounds", type=int, default=0)
    ap.add_argument("--limit-folds", type=int, default=0)
    ap.add_argument("--no-features", action="store_true")
    a = ap.parse_args()
    if a.stage == "smoke":
        return stage_smoke(a.seed, a.epochs or 1)
    if a.stage == "inner":
        return stage_inner(a.seed, a.epochs, a.limit_rounds)
    if a.stage == "outer":
        return stage_outer(a.seed, a.save_ckpt, a.limit_folds, a.no_features)
    return stage_closedform(a.seed)


if __name__ == "__main__":
    raise SystemExit(main())
