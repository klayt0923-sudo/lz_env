"""EXP021 —— 计算量对齐 2×3 匹配双流因子消融（统一执行器，6 臂共用一个 batch 序列）。

核心设计（对应门控 2）
=====================
对每个 `(seed, split)` **只生成一次** Stream A / Stream B 的 batch 序列，并对其做 SHA256；
6 个因子单元**共用同一份序列**（结构性保证 100% 对齐，而非事后比对）：
  * 每流 bs=32；每 epoch 步数 = ceil(n_train/32)；
  * optimizer steps / epoch 预算 / LoRA r=8 / lr / 优化器 / weight decay 全部共享；
  * `E3*` 臂在 τ=0 时与对应 CE 臂**数学等价**（`L_BS^(0) ≡ CE`，单测断言 <1e-6），
    故 τ=0 候选点直接复用 CE 臂的内层结果，不重复跑。

2×3 因子矩阵（λ 固定 1.0）
==========================
  主损失 A      辅助 B        臂名
  CE            CE            E1-DualCE
  CE            L_CC          E2
  CE            L_SupCon      E2-SupCon
  BS(τ)         CE            E3-noContrast
  BS(τ)         L_CC          E3
  BS(τ)         L_SupCon      E3-SupCon

输出隔离（门控 4）
==================
所有写操作只允许落在 `W21 = /home/lhdx/r08/exp021/`；`_guard_path()` 在每次写前断言。

CLI
===
    python exp021_factorial.py --stage batchaudit           # 门控 2
    python exp021_factorial.py --stage smoke                # 门控 3
    python exp021_factorial.py --stage inner --seed 42
    python exp021_factorial.py --stage outer --seed 42 --save-ckpt
"""

from __future__ import annotations

import argparse
import sys
import hashlib
import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/home/lhdx/r08/exp020')   # 只读复用 Stage1/2 的模型与评测口径
import sys
import stage1_v2 as S1
from stage2_dualstream import (DualStreamSampler, build_support_cache, l_bs, l_cc, l_supcon,
                               snapshot2)

W21 = Path("/home/lhdx/r08/exp021")
CKPT21 = W21 / "ckpt"
RUNS21 = W21 / "exp021_runs.jsonl"
ARCH_TAG = "exp021_factorial_v1"

LOCK = dict(bs=32, epochs=8, lr_head=1e-3, lr_lora=5e-4, weight_decay=0.01,
            warmup_ratio=0.05, grad_clip=1.0, lora_r=8, lora_alpha=16, lora_dropout=0.05,
            lam=1.0, tau_sim=0.07, tau_grid=(0.0, 0.5, 1.0, 1.5),
            n_cls_per_batch=8, per_src_per_class=2)

# 6 个因子单元：(臂名, 主损失, 辅助损失)
ARMS = (("E1-DualCE", "ce", "ce"), ("E2", "ce", "cc"), ("E2-SupCon", "ce", "supcon"),
        ("E3-noContrast", "bs", "ce"), ("E3", "bs", "cc"), ("E3-SupCon", "bs", "supcon"))
BS_ARMS = ("E3-noContrast", "E3", "E3-SupCon")
CE_TO_BS = {"E1-DualCE": "E3-noContrast", "E2": "E3", "E2-SupCon": "E3-SupCon"}
BS_TO_CE = {v: k for k, v in CE_TO_BS.items()}


def _guard_path(p: Path) -> Path:
    """门控 4：任何写入必须落在 W21 之下。"""
    rp = Path(p).resolve()
    assert str(rp).startswith(str(W21.resolve())), f"输出隔离违规：{rp} 不在 {W21} 之下"
    return rp


def write_json(name: str, obj) -> None:
    p = _guard_path(W21 / name)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(S1.jsonable(obj), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_jsonl(rec: dict) -> None:
    p = _guard_path(RUNS21)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(S1.jsonable(rec), ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- #
# 批次序列生成 + 哈希（门控 2）
# --------------------------------------------------------------------------- #
def build_batches(train_pos: np.ndarray, qy, qsrc, seed: int, epochs: int,
                  dual: bool = True) -> dict:
    """生成「每 epoch 的 Stream A / B 索引」，并返回逐 step 的 sha256 指纹。"""
    smp = DualStreamSampler(train_pos, qy, qsrc, seed=seed, bs=LOCK["bs"],
                            n_cls=LOCK["n_cls_per_batch"], per_src=LOCK["per_src_per_class"])
    epochs_seq = []
    for _ in range(epochs):
        a = smp.stream_a()
        b = smp.stream_b() if dual else [None] * len(a)
        epochs_seq.append(list(zip(a, b)))
    h = hashlib.sha256()
    step = 0
    step_hashes = []
    for ep in epochs_seq:
        for a, b in ep:
            payload = json.dumps({"a": [int(x) for x in a],
                                  "b": ([] if b is None else [int(x) for x in b])},
                                 separators=(",", ":"))
            hs = hashlib.sha256(payload.encode()).hexdigest()[:16]
            step_hashes.append(hs)
            h.update(hs.encode())
            step += 1
    return {"epochs_seq": epochs_seq, "n_steps": step,
            "batch_id_hash": h.hexdigest(), "step_hashes": step_hashes,
            "n_batches_per_epoch": len(epochs_seq[0]) if epochs_seq else 0,
            "bs": LOCK["bs"], "epochs": epochs}


# --------------------------------------------------------------------------- #
# 训练（六臂共用同一份 batch 序列）
# --------------------------------------------------------------------------- #
def train_arm21(sd: dict, buckets: dict, *, arm: str, train_pos: np.ndarray, seed: int,
                epochs: int = LOCK["epochs"], tau: float = 0.0,
                batches: dict | None = None, dev: str = "cuda:0",
                val_pos: np.ndarray | None = None, val_subset: list[int] | None = None,
                mask_classes: list[int] | None = None, need_state: bool = True,
                verbose: bool = True) -> dict:
    main_kind, aux_kind = next((m, a) for n, m, a in ARMS if n == arm)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    labels, qy, qsrc, qgrp = sd["labels"], sd["qy"], sd["qsrc"], sd["qgrp"]
    src_idx = {s: i for i, s in enumerate(S1.SOURCES)}
    lora_r = None if arm == "E0" else int(LOCK["lora_r"])

    model, _ = S1.build_model_for_run(lora_r, dev)
    frozen_audit = S1.audit_frozen(model, lora_r)
    heads = S1.Heads(use_metric=True).to(dev)
    for p in heads.parameters():
        p.requires_grad = True

    lora_params = [p for p in model.parameters() if p.requires_grad]
    groups = ([{"params": lora_params, "lr": LOCK["lr_lora"]}] if lora_params else [])
    groups.append({"params": [p for p in heads.parameters() if p.requires_grad],
                   "lr": LOCK["lr_head"]})
    if batches is None:
        batches = build_batches(train_pos, qy, qsrc, seed, epochs, dual=True)
    n_steps = batches["n_steps"]
    opt = torch.optim.AdamW(groups, lr=LOCK["lr_head"], weight_decay=LOCK["weight_decay"])
    warm = max(1, int(round(LOCK["warmup_ratio"] * n_steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else
        0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, n_steps - warm))))
    gen = torch.Generator(device=dev).manual_seed(seed)
    arr = np.load(S1.IMG_CACHE, mmap_mode="r")
    prior_log = None
    if main_kind == "bs":
        n_cls = len(labels)
        idx = {int(c): i for i, c in enumerate(labels.tolist())}
        cnt = np.zeros(n_cls)
        for c, k in Counter(qy[train_pos].tolist()).items():
            cnt[idx[int(c)]] = float(k)
        prior_log = torch.from_numpy(np.log(np.maximum(cnt, 1.0))).float().to(dev)

    curve, best, patience = [], {"score": -1.0, "epoch": 0, "state": None}, 0
    diag = defaultdict(list)
    loss_parts = defaultdict(list)
    for ep in range(1, epochs + 1):
        model.train()
        heads.train()
        t0 = time.perf_counter()
        sums, nb, cov = defaultdict(float), 0, set()
        for batch_a, batch_b in batches["epochs_seq"][ep - 1]:
            pos_a = np.asarray(batch_a, dtype=np.int64)
            cov.update(np.unique(qy[pos_a]).tolist())
            u8a = torch.from_numpy(np.stack([np.asarray(arr[int(p)], dtype=np.uint8) for p in pos_a]))
            xa = S1.augment(S1.to_input(u8a, dev), gen)
            if batch_b is not None:
                pos_b = np.asarray(batch_b, dtype=np.int64)
                u8b = torch.from_numpy(np.stack([np.asarray(arr[int(p)], dtype=np.uint8)
                                                 for p in pos_b]))
                xb = S1.augment(S1.to_input(u8b, dev), gen)
                x = torch.cat([xa, xb], 0)
            else:
                x = xa
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                f = S1.patch_mean(model, x)
            f = f.float()
            la, _ = heads(f[: len(pos_a)])
            yi = torch.as_tensor(S1.pos_to_index([int(qy[p]) for p in pos_a], labels), device=dev)
            if main_kind == "bs":
                l_main = l_bs(la, yi, prior_log, tau)
            else:
                l_main = F.cross_entropy(la, yi)
            l_aux = torch.zeros((), device=dev)
            d = {"valid_anchor_ratio": 0.0, "mean_pos_per_anchor": 0.0,
                 "n_pos_pairs": 0.0, "n_neg_pairs": 0.0, "no_pos_batch": 1.0}
            if batch_b is not None:
                _, zb = heads(f[len(pos_a):])
                yb = torch.as_tensor(S1.pos_to_index([int(qy[p]) for p in pos_b], labels), device=dev)
                sb = torch.as_tensor([src_idx[str(qsrc[p])] for p in pos_b], device=dev)
                gb = torch.as_tensor([S1.group_code(str(qgrp[p])) for p in pos_b], device=dev)
                if aux_kind == "ce":
                    l_aux = F.cross_entropy(heads(f[len(pos_a):])[0], yb)
                elif aux_kind == "cc":
                    l_aux, d = l_cc(zb, yb, sb, gb)
                else:
                    l_aux, d = l_supcon(zb, yb, sb, gb)
            loss = l_main + LOCK["lam"] * l_aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = math.sqrt(sum(float(p.grad.detach().float().pow(2).sum())
                                  for p in (lora_params + list(heads.parameters()))
                                  if p.grad is not None))
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad] + list(heads.parameters()),
                LOCK["grad_clip"])
            opt.step()
            sched.step()
            sums["loss"] += float(loss.detach())
            sums["l_main"] += float(l_main.detach())
            sums["l_aux"] += float(l_aux.detach())
            loss_parts["grad_norm"].append(gnorm)
            for k, v in d.items():
                diag[k].append(float(v))
            nb += 1
        rec = {"epoch": ep, "loss": round(sums["loss"] / max(nb, 1), 6),
               "l_main": round(sums["l_main"] / max(nb, 1), 6),
               "l_aux": round(sums["l_aux"] / max(nb, 1), 6),
               "grad_norm": round(float(np.mean(loss_parts["grad_norm"])), 6),
               "class_coverage": len(cov), "sec": round(time.perf_counter() - t0, 1)}
        if val_pos is not None:
            pred, _ = S1.predict(model, heads, val_pos, labels, dev, mask_classes=mask_classes)
            mb = S1.metrics_block(pred, qy[val_pos], labels, buckets, subset=val_subset,
                                  per_source=qsrc[val_pos])
            rec.update({"inner_top1_full": mb["top1"], "inner_macro_f1_full": mb["macro_f1"],
                        "inner_C_eval_macro_f1": mb.get("macro_f1_subset")})
            score = float(mb.get("macro_f1_subset") if val_subset is not None else mb["macro_f1"])
            if score > best["score"] + 1e-3:
                best = {"score": score, "epoch": ep, "state": snapshot2(model, heads, lora_r)}
                patience = 0
            else:
                patience += 1
        curve.append(rec)
        if verbose:
            extra = "" if val_pos is None else (f" top1={rec['inner_top1_full']:.4f} "
                                                f"Ceval={rec['inner_C_eval_macro_f1']}")
            S1.log(f"    [{arm} tau={tau} s={seed}] ep{ep}/{epochs} loss={rec['loss']:.4f} "
                   f"(main={rec['l_main']:.4f} aux={rec['l_aux']:.4f}) cov={rec['class_coverage']}"
                   f"{extra} ({rec['sec']}s)")
        if val_pos is not None and patience >= 3:
            if verbose:
                S1.log(f"    [{arm} tau={tau}] 提前停止")
            break
    grad_audit = S1.verify_grad_freeze(model, lora_r)
    if val_pos is None:
        best = {"score": -1.0, "epoch": len(curve), "state": snapshot2(model, heads, lora_r)}
    out = {"arm": arm, "tau": tau, "main_loss": main_kind, "aux_loss": aux_kind,
           "seed": seed, "n_train": int(len(train_pos)), "epochs_budget": epochs,
           "epochs_run": len(curve), "curve": curve,
           "best_epoch": best["epoch"], "best_score": round(float(best["score"]), 6),
           "diag": {k: (round(float(np.mean(v)), 6) if v else None) for k, v in diag.items()},
           "grad_norm_mean": round(float(np.mean(loss_parts["grad_norm"])), 6),
           "frozen_audit": frozen_audit, "grad_audit": grad_audit,
           "final_class_coverage": curve[-1]["class_coverage"] if curve else 0,
           "batch_id_hash": batches["batch_id_hash"],
           "n_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)
                              + sum(p.numel() for p in heads.parameters())),
           "writes_under": str(W21)}
    if need_state:
        out["state"] = best["state"]
    del model, heads
    torch.cuda.empty_cache()
    return out


# --------------------------------------------------------------------------- #
# 门控 2：批次对齐审计
# --------------------------------------------------------------------------- #
def stage_batchaudit() -> int:
    sd = S1.load_split_raw()
    split = S1.reconstruct_splits(sd)
    z = np.load(S1.SPLIT_NPZ, allow_pickle=True)
    man = json.loads((S1.W / "exp020_split_manifest.json").read_text(encoding="utf-8"))
    res = {"meta": {"arch": ARCH_TAG, "lock": {k: list(v) if isinstance(v, tuple) else v
                                               for k, v in LOCK.items()},
                    "design": "每个 (seed, split) 只生成一次 batch 序列，6 臂共用 → 结构性对齐"},
           "splits": {}, "tau0_equivalence": {},
           "checks": {}}
    for seed in (42, 43, 44):
        for i, r in enumerate(man["inner_rounds"]):
            tr = np.asarray(z[f"inner_{i}_train"], dtype=np.int64)
            b = build_batches(tr, sd["qy"], sd["qsrc"], seed, LOCK["epochs"], dual=True)
            res["splits"][f"inner_{i}_{r['outer']}_{r['inner_val']}_s{seed}"] = {
                "n_train": int(len(tr)), "n_steps": b["n_steps"],
                "n_batches_per_epoch": b["n_batches_per_epoch"],
                "batch_id_hash": b["batch_id_hash"],
                "first3_step_hashes": b["step_hashes"][:3],
            }
    for k in S1.SOURCES:
        tr = np.asarray(split["outer"][k]["train_ids"], dtype=np.int64)
        b = build_batches(tr, sd["qy"], sd["qsrc"], 42, LOCK["epochs"], dual=True)
        res["splits"][f"outer_{k}_s42"] = {
            "n_train": int(len(tr)), "n_steps": b["n_steps"],
            "batch_id_hash": b["batch_id_hash"]}
    # τ=0 等价性（数值层面；集合层面见 loss 单测）
    res["tau0_equivalence"] = {
        "claim": "L_BS^(tau=0)(A) ≡ CE(A)，故 E3*/τ=0 直接复用对应 CE 臂的内层结果",
        "reuse_map": CE_TO_BS,
        "verified_in": "exp021_loss_unit_tests.json > tau0_equivalence",
        "arms_reusing": {bs: ce for ce, bs in CE_TO_BS.items()},
    }
    res["checks"]["all_splits_have_hash"] = all("batch_id_hash" in v
                                               for v in res["splits"].values())
    res["checks"]["n_splits"] = len(res["splits"])
    res["checks"]["shared_by_construction"] = True
    res["verdict"] = "PASS" if res["checks"]["all_splits_have_hash"] else "FAIL"
    write_json("exp021_batch_alignment_audit.json", res)
    S1.log(f"[gate2] splits={len(res['splits'])} verdict={res['verdict']}")
    return 0 if res["verdict"] == "PASS" else 2


def stage_smoke(seed: int = 42, epochs: int = 1) -> int:
    """门控 3（后半）：六臂 1 折 1 轮 1 epoch → 覆盖/对齐/冻结/显存。"""
    sd = S1.load_split_raw()
    buckets = S1.frozen_buckets(sd["qy"])
    S1.build_image_cache(sd)
    z = np.load(S1.SPLIT_NPZ, allow_pickle=True)
    man = json.loads((S1.W / "exp020_split_manifest.json").read_text(encoding="utf-8"))
    r0 = man["inner_rounds"][0]
    tr = np.asarray(z["inner_0_train"], dtype=np.int64)
    va = np.asarray(z["inner_0_val"], dtype=np.int64)
    C_train = z["inner_0_C_train"].tolist()
    C_eval = z["inner_0_C_eval"].tolist()
    batches = build_batches(tr, sd["qy"], sd["qsrc"], seed, epochs, dual=True)
    n_cls = len({int(c) for c in sd["qy"][tr].tolist()})
    res = {"round": f"{r0['outer']}/{r0['inner_val']}", "seed": seed, "epochs": epochs,
           "batch_id_hash": batches["batch_id_hash"], "C_train_n": n_cls, "arms": {}}
    for arm, _, _ in ARMS:
        taus = (0.5, 1.0, 1.5) if arm in BS_ARMS else (0.0,)
        for tau in taus:
            t0 = time.perf_counter()
            out = train_arm21(sd, buckets, arm=arm, train_pos=tr, seed=seed, epochs=epochs,
                              tau=tau, batches=batches, val_pos=va, val_subset=C_eval,
                              mask_classes=C_train, need_state=False, verbose=False)
            key = f"{arm}|tau={tau}"
            res["arms"][key] = {"coverage": out["final_class_coverage"], "C_train": n_cls,
                                "grad_pass": out["grad_audit"]["pass"],
                                "n_trainable": out["n_trainable"],
                                "batch_id_hash": out["batch_id_hash"],
                                "l_main": out["curve"][-1]["l_main"],
                                "l_aux": out["curve"][-1]["l_aux"],
                                "grad_norm": out["grad_norm_mean"],
                                "sec": round(time.perf_counter() - t0, 1)}
            S1.log(f"  [smoke] {key}: cov={out['final_class_coverage']}/{n_cls} "
                   f"grad={out['grad_audit']['pass']} main={out['curve'][-1]['l_main']:.3f} "
                   f"aux={out['curve'][-1]['l_aux']:.3f} gn={out['grad_norm_mean']:.3f}")
    res["checks"] = {
        "coverage_all_C_train": all(v["coverage"] >= v["C_train"] for v in res["arms"].values()),
        "grad_freeze_ok": all(v["grad_pass"] for v in res["arms"].values()),
        "batch_hash_identical_across_arms": len({v["batch_id_hash"]
                                                 for v in res["arms"].values()}) == 1,
        "params_expected": all(v["n_trainable"] == 127606 + (0 if False else 98432)
                               for k, v in res["arms"].items()),
        "aux_loss_nonzero_for_dual_arms": all(
            v["l_aux"] > 0 for k, v in res["arms"].items() if "E1-DualCE" not in k),
        "aux_loss_ce_positive": all(v["l_aux"] > 0 for v in res["arms"].values()),
    }
    res["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    res["verdict"] = "PASS" if all(res["checks"].values()) else "FAIL"
    write_json("exp021_smoke.json", res)
    S1.log("[smoke] " + json.dumps(res["checks"], ensure_ascii=False))
    S1.log(f"[smoke] peak VRAM {res['peak_vram_mb']} MB | VERDICT = {res['verdict']}")
    return 0 if res["verdict"] == "PASS" else 2


INNER_CFG = ([(a, 0.0) for a in ("E1-DualCE", "E2", "E2-SupCon")]
             + [(a, t) for a in BS_ARMS for t in (0.5, 1.0, 1.5)])   # τ=0 复用 CE 臂


def stage_inner(seed: int, limit_rounds: int = 0) -> int:
    sd = S1.load_split_raw()
    buckets = S1.frozen_buckets(sd["qy"])
    S1.build_image_cache(sd)
    z = np.load(S1.SPLIT_NPZ, allow_pickle=True)
    man = json.loads((S1.W / "exp020_split_manifest.json").read_text(encoding="utf-8"))
    rounds = list(enumerate(man["inner_rounds"]))
    if limit_rounds:
        rounds = rounds[:limit_rounds]
    done = {}
    if RUNS21.exists():
        for line in RUNS21.read_text(encoding="utf-8").splitlines():
            try:
                rr = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rr.get("arch") == ARCH_TAG and rr.get("tag") == "inner" and rr.get("seed") == seed:
                done[(rr["arm"], float(rr["tau"]), rr["outer"], rr["inner_val"])] = rr
    recs, t_all = [], time.perf_counter()
    for i, r in rounds:
        tr = np.asarray(z[f"inner_{i}_train"], dtype=np.int64)
        va = np.asarray(z[f"inner_{i}_val"], dtype=np.int64)
        C_train = z[f"inner_{i}_C_train"].tolist()
        C_eval = z[f"inner_{i}_C_eval"].tolist()
        batches = build_batches(tr, sd["qy"], sd["qsrc"], seed, LOCK["epochs"], dual=True)
        for arm, tau in INNER_CFG:
            key = (arm, float(tau), r["outer"], r["inner_val"])
            if key in done:
                recs.append(done[key])
                continue
            t0 = time.perf_counter()
            out = train_arm21(sd, buckets, arm=arm, train_pos=tr, seed=seed, epochs=LOCK["epochs"],
                              tau=tau, batches=batches, val_pos=va, val_subset=C_eval,
                              mask_classes=C_train, verbose=True)
            rec = {"tag": "inner", "arch": ARCH_TAG, "seed": seed, "outer": r["outer"],
                   "inner_val": r["inner_val"], "arm": arm, "tau": float(tau),
                   "best_epoch": out["best_epoch"], "best_score": out["best_score"],
                   "coverage": out["final_class_coverage"],
                   "n_C_train": len({int(c) for c in sd["qy"][tr].tolist()}),
                   "batch_id_hash": out["batch_id_hash"],
                   "l_main": out["curve"][-1]["l_main"], "l_aux": out["curve"][-1]["l_aux"],
                   "grad_norm": out["grad_norm_mean"], "diag": out["diag"],
                   "curve": out["curve"], "minutes": round((time.perf_counter() - t0) / 60, 2)}
            append_jsonl(rec)
            recs.append(rec)
            S1.log(f"  [inner {arm} tau={tau}] {r['outer']}/{r['inner_val']} "
                   f"C_eval={rec['best_score']:.4f} cov={rec['coverage']}/{rec['n_C_train']} "
                   f"({rec['minutes']}min)")
    sel = {"seed": seed, "arch": ARCH_TAG, "arms": {}, "tau_scores": {}}
    for arm, tau in INNER_CFG:
        if arm in BS_ARMS:
            continue
        sub = [x for x in recs if x["arm"] == arm and float(x["tau"]) == 0.0]
        eps = {}
        for k in S1.SOURCES:
            rr = [x for x in sub if x["outer"] == k]
            beats = [x["best_epoch"] for x in rr]
            eps[k] = {"epochs": int(max(1, round(float(np.mean(beats))))) if beats else 0,
                      "inner": beats}
        sel["arms"][arm] = {"mean_score": round(float(np.mean([x["best_score"] for x in sub])), 6),
                            "epochs": eps}
    for bs_arm in BS_ARMS:
        ce_arm = BS_TO_CE[bs_arm]
        scores = {"0.0": sel["arms"][ce_arm]["mean_score"]}
        for tau in (0.5, 1.0, 1.5):
            sub = [x for x in recs if x["arm"] == bs_arm and float(x["tau"]) == tau]
            if sub:
                scores[str(tau)] = round(float(np.mean([x["best_score"] for x in sub])), 6)
        tau_star = max(scores, key=lambda k: scores[k])
        eps = {}
        for k in S1.SOURCES:
            if float(tau_star) == 0.0:
                eps[k] = sel["arms"][ce_arm]["epochs"][k]
            else:
                rr = [x for x in recs if x["arm"] == bs_arm and float(x["tau"]) == float(tau_star)
                      and x["outer"] == k]
                beats = [x["best_epoch"] for x in rr]
                eps[k] = {"epochs": int(max(1, round(float(np.mean(beats))))) if beats else 0,
                          "inner": beats}
        sel["arms"][bs_arm] = {"mean_score": scores[tau_star], "tau_star": float(tau_star),
                               "tau_scores": scores, "epochs": eps,
                               "reuses_ce_arm_at_tau0": ce_arm}
        sel["tau_scores"][bs_arm] = scores
    sel["wall_minutes"] = round((time.perf_counter() - t_all) / 60, 1)
    write_json(f"exp021_selection_seed{seed}.json", sel)
    write_json(f"exp021_inner_seed{seed}.json", {"selection": sel, "runs": recs})
    S1.log(f"[inner s{seed}] {len(recs)} runs / {sel['wall_minutes']} min; "
           f"tau*={ {a: sel['arms'][a].get('tau_star') for a in BS_ARMS} }")
    return 0


def stage_outer(seed: int, save_ckpt: bool = False) -> int:
    sd = S1.load_split_raw()
    split = S1.reconstruct_splits(sd)
    buckets = S1.frozen_buckets(sd["qy"])
    S1.build_image_cache(sd)
    sel = json.loads((W21 / f"exp021_selection_seed{seed}.json").read_text(encoding="utf-8"))
    labels = sd["labels"]
    n_all = len(sd["qry"])
    res = {"seed": seed, "selection": sel, "per_fold": [], "pooled": {}}
    allpred = {a: np.full(n_all, -1, dtype=np.int64) for a, _, _ in ARMS}
    for arm, _, _ in ARMS:
        tau = float(sel["arms"][arm].get("tau_star", 0.0))
        for k in S1.SOURCES:
            ep = int(sel["arms"][arm]["epochs"][k]["epochs"])
            tr = np.asarray(split["outer"][k]["train_ids"], dtype=np.int64)
            te = np.asarray(split["outer"][k]["outer_ids"], dtype=np.int64)
            batches = build_batches(tr, sd["qy"], sd["qsrc"], seed, ep, dual=True)
            t0 = time.perf_counter()
            out = train_arm21(sd, buckets, arm=arm, train_pos=tr, seed=seed, epochs=ep, tau=tau,
                              batches=batches, val_pos=None, need_state=True, verbose=True)
            model, heads = rebuild21(out["state"], LOCK["lora_r"])
            pred, _ = S1.predict(model, heads, te, labels, "cuda:0", mask_classes=None)
            mb = S1.metrics_block(pred, sd["qy"][te], labels, buckets, per_source=sd["qsrc"][te])
            assert (allpred[arm][te] == -1).all()
            allpred[arm][te] = pred
            del model, heads
            torch.cuda.empty_cache()
            m = {"arm": arm, "tau": tau, "fold": k, "epochs": ep, "n": mb["n"],
                 "top1": mb["top1"], "macro_f1": mb["macro_f1"], "weighted_f1": mb["weighted_f1"],
                 "tail_f1": mb["tail_f1"], "head": mb["head"], "medium": mb["medium"],
                 "tail": mb["tail"], "per_source": mb["per_source"],
                 "coverage": out["final_class_coverage"],
                 "batch_id_hash": out["batch_id_hash"],
                 "minutes": round((time.perf_counter() - t0) / 60, 2)}
            res["per_fold"].append({kk: m[kk] for kk in ("arm", "tau", "fold", "epochs", "n",
                                                         "top1", "macro_f1", "tail_f1", "minutes")})
            append_jsonl({"tag": "outer", "arch": ARCH_TAG, "seed": seed, **m})
            S1.log(f"[outer s{seed}] {arm} tau={tau} fold={k} top1={mb['top1']:.4f} "
                   f"macro={mb['macro_f1']:.4f} tail={mb['tail_f1']:.4f}")
            if save_ckpt and seed == 42:
                CKPT21.mkdir(parents=True, exist_ok=True)
                _guard_path(CKPT21 / f"s{seed}_{arm}_{k}.pt")
                torch.save({"arm": arm, "tau": tau, "seed": seed, "fold": k, "epochs": ep,
                            "state": out["state"], "selection": sel},
                           CKPT21 / f"s{seed}_{arm}_{k}.pt")
    for arm, _, _ in ARMS:
        assert (allpred[arm] >= 0).all()
        res["pooled"][arm] = S1.metrics_block(allpred[arm], sd["qy"], labels, buckets,
                                              per_source=sd["qsrc"])
        S1.log(f"[outer s{seed}] {arm} POOLED top1={res['pooled'][arm]['top1']:.4f} "
               f"macro={res['pooled'][arm]['macro_f1']:.4f} tail={res['pooled'][arm]['tail_f1']:.4f}")
    p = _guard_path(W21 / f"exp021_outer_seed{seed}_preds.npz")
    np.savez_compressed(p, **{a: allpred[a] for a, _, _ in ARMS}, y=sd["qy"], fold=sd["fo"],
                        qsrc=sd["qsrc"], qgrp=sd["qgrp"], labels=labels)
    write_json(f"exp021_outer_seed{seed}.json", res)
    S1.log(f"[outer s{seed}] 完成")
    return 0


def rebuild21(state, lora_r):
    model, _ = S1.build_model_for_run(lora_r, "cuda:0")
    if lora_r and state["lora"]:
        model.load_state_dict({k: v.to("cuda:0") for k, v in state["lora"].items()}, strict=False)
    heads = S1.Heads(use_metric=True).to("cuda:0")
    heads.load_state_dict({k: v.to("cuda:0") for k, v in state["heads"].items()})
    return model, heads


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["batchaudit", "smoke", "inner", "outer"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tau", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--save-ckpt", action="store_true")
    ap.add_argument("--limit-rounds", type=int, default=0)
    a = ap.parse_args()
    W21.mkdir(parents=True, exist_ok=True)
    if a.stage == "batchaudit":
        return stage_batchaudit()
    if a.stage == "smoke":
        return stage_smoke(a.seed, a.epochs or 1)
    if a.stage == "inner":
        return stage_inner(a.seed, a.limit_rounds)
    return stage_outer(a.seed, a.save_ckpt)


if __name__ == "__main__":
    raise SystemExit(main())
