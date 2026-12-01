#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_015：候选关系建模（B0/B1/B2）——工程门 → 内层 Pilot → 四折三种子全量。

B0 = A1 原始 8 维独立 MLP（321 参数）
B1 = 参数量匹配的独立候选 MLP（1,863 参数，无候选间交互）
B2 = SFD 候选关系建模（1,865 参数）
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from models.sfd_adapter import A1MLP, IndepCandMLP, SFDAdapter, count_params


def macro_f1(pred, y, labels, return_f1=False):
    idx = {int(c): i for i, c in enumerate(labels)}
    pi = np.asarray([idx.get(int(p), -1) for p in pred])
    yi = np.asarray([idx.get(int(t), -1) for t in y])
    n = len(labels)
    cm = np.zeros((n, n), dtype=np.int64)
    ok = (pi >= 0) & (yi >= 0)
    np.add.at(cm, (yi[ok], pi[ok]), 1)
    tp = np.diag(cm).astype(np.float64)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
    return (float(f1.mean()), f1) if return_f1 else float(f1.mean())


def build(kind: str):
    if kind == "B0":
        return A1MLP()
    if kind == "B1":
        return IndepCandMLP()
    if kind == "B2":
        return SFDAdapter()
    raise SystemExit(kind)


def train_model(kind, Xtr, ttr, epochs=400, lr=0.02, wd=1e-3, seed=0):
    torch.manual_seed(seed)
    m = build(kind)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    tt = torch.tensor(ttr, dtype=torch.long)
    for _ in range(epochs):
        opt.zero_grad()
        F.cross_entropy(m(Xt), tt).backward()
        opt.step()
    m.eval()
    return m


def predict(m, X):
    with torch.no_grad():
        return m(torch.tensor(X, dtype=torch.float32)).numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/exp_015")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--skip-pilot", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    for d in ("metrics", "pilot", "predictions"):
        (out / d).mkdir(parents=True, exist_ok=True)

    comp = np.load("experiments/exp_010a/pilot/components.npz")
    P = np.load("experiments/exp_009b/pilot/c3_oof_predictions.npz")
    p_c3, y, lab = P["p"].astype(np.float32), P["y"], P["labels"]
    fo = np.asarray([str(f) for f in P["fold"]])
    src = np.asarray([str(s) for s in P["source"]])
    gid = np.asarray([str(g) for g in P["group_id"]])
    n_q = len(y)
    top5 = np.argsort(-p_c3, axis=1)[:, :5]
    cand_cls = lab[top5]
    logits_c3 = np.log(np.clip(p_c3, 1e-12, None))
    rows = np.arange(n_q)[:, None]
    folds_list = sorted(set(fo.tolist()))
    ylab5 = np.asarray([int(np.where(cand_cls[i] == y[i])[0][0]) if y[i] in cand_cls[i] else -1 for i in range(n_q)])
    ms = np.load("experiments/exp_012/pilot/local_ms_single_s42.npy")
    feats = np.concatenate([np.stack([logits_c3[rows, top5], np.log(np.clip(p_c3[rows, top5], 1e-12, 1)),
                                      comp["sim_med"], comp["sim_pro"], comp["R_free"], comp["R_pos"]],
                                     axis=-1).astype(np.float64), ms], axis=-1)   # (n,5,8)

    def std_fit(Fx, mask):
        mu = Fx[mask].reshape(-1, Fx.shape[-1]).mean(0)
        sd = Fx[mask].reshape(-1, Fx.shape[-1]).std(0) + 1e-9
        return mu, sd

    # ---------- 工程门：排列等变 ----------
    gate = {}
    rng = np.random.default_rng(0)
    sample = rng.choice(np.flatnonzero(ylab5 >= 0), size=200, replace=False)
    mu, sd = std_fit(feats, ylab5 >= 0)
    Xg = ((feats[sample] - mu) / sd).astype(np.float32)
    tg = ylab5[sample]
    for kind in ("B0", "B1", "B2"):
        m = train_model(kind, Xg, tg, epochs=200, seed=args.seed)
        Xt = torch.tensor(Xg, dtype=torch.float32)
        with torch.no_grad():
            base = m(Xt)
        perms = list(itertools.permutations(range(5)))
        ok = 0
        with torch.no_grad():
            for perm in perms:
                out_ = m(Xt[:, list(perm), :])
                back = torch.empty_like(out_)
                for i, p in enumerate(perm):
                    back[:, p] = out_[:, i]
                ok += int(torch.allclose(back, base, atol=1e-4, rtol=1e-4))
        # 预测层面的等变一致率（映射回原顺序后 argmax 必须相同）
        preds = []
        with torch.no_grad():
            for perm in perms:
                out_ = m(Xt[:, list(perm), :]).numpy()
                back = np.empty_like(out_)
                for i, p in enumerate(perm):
                    back[:, p] = out_[:, i]
                preds.append(back.argmax(1))
        agree = float(np.mean([np.mean(p == preds[0]) for p in preds]))
        gate[kind] = {"params": count_params(m), "allclose_rate": round(ok / len(perms), 4),
                      "argmax_equivalence": round(agree, 4),
                      "finite": bool(np.isfinite(np.asarray(base.numpy())).all())}
    gate["pass"] = bool(all(v["argmax_equivalence"] >= 0.99 and v["finite"] for v in gate.values()
                            if isinstance(v, dict)))
    (out / "metrics" / "x15_0_gate.json").write_text(json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8")
    print("GATE_X15_0", json.dumps(gate, ensure_ascii=False), flush=True)

    # ---------- Pilot：仅内层来源 ----------
    pilot = {}
    if not args.skip_pilot:
        for kind in ("B0", "B1", "B2"):
            scores = []
            for held in folds_list:
                inner = [s for s in folds_list if s != held]
                for val_src in inner:
                    tr_mask = (fo != held) & (fo != val_src) & (ylab5 >= 0)
                    va_mask = (fo == val_src)
                    mu2, sd2 = std_fit(feats, tr_mask)
                    m = train_model(kind, ((feats[tr_mask] - mu2) / sd2), ylab5[tr_mask], seed=args.seed)
                    pr = cand_cls[va_mask, predict(m, (feats[va_mask] - mu2) / sd2).argmax(1)]
                    scores.append(macro_f1(pr, y[va_mask], lab))
            pilot[kind] = round(float(np.mean(scores)), 6)
        pilot["delta_B2_minus_B0_pp"] = round((pilot["B2"] - pilot["B0"]) * 100, 3)
        pilot["delta_B2_minus_B1_pp"] = round((pilot["B2"] - pilot["B1"]) * 100, 3)
        (out / "metrics" / "x15_1_pilot.json").write_text(json.dumps(pilot, ensure_ascii=False, indent=2), encoding="utf-8")
        print("PILOT", json.dumps(pilot, ensure_ascii=False), flush=True)

    # ---------- 全量：四折 × 三种子 ----------
    seeds = (42, 2026, 3407)
    preds = {k: {} for k in ("B0", "B1", "B2")}
    for sd in seeds:
        for kind in ("B0", "B1", "B2"):
            pred = np.zeros(n_q, dtype=np.int64)
            for held in folds_list:
                tr = (fo != held) & (ylab5 >= 0)
                te = fo == held
                mu3, sd3 = std_fit(feats, tr)
                m = train_model(kind, ((feats[tr] - mu3) / sd3), ylab5[tr], seed=sd)
                pred[te] = cand_cls[te, predict(m, (feats[te] - mu3) / sd3).argmax(1)]
            preds[kind][sd] = pred
            print(f"[{kind} seed{sd}] macro={macro_f1(pred, y, lab):.4f} top1={(pred == y).mean():.4f}", flush=True)

    # ---------- 汇总 + bootstrap ----------
    rev = list(csv.DictReader(Path("experiments/exp_007_crosscarrier_data_audit/results/crosscarrier_142_review.csv").open(encoding="utf-8-sig")))
    hust = {int(r["class_id"]): int(r["hust_total"]) for r in rev}
    order = sorted(lab.tolist(), key=lambda c: -hust.get(c, 0))
    bucket = {c: ("Head" if i < len(order) / 3 else ("Medium" if i < 2 * len(order) / 3 else "Tail"))
              for i, c in enumerate(order)}
    uniq = np.unique(gid)
    idx_by = {g: np.flatnonzero(gid == g) for g in uniq}
    rng2 = np.random.default_rng(0)
    boot_idx = [np.concatenate([idx_by[g] for g in rng2.choice(uniq, size=len(uniq), replace=True)])
                for _ in range(args.n_boot)]

    summary = {}
    for kind in ("B0", "B1", "B2"):
        per_seed = [macro_f1(preds[kind][sd], y, lab) for sd in seeds]
        main = preds[kind][seeds[0]]
        mf, f1 = macro_f1(main, y, lab, return_f1=True)
        bk = {}
        for b in ("Head", "Medium", "Tail"):
            m = np.asarray([bucket[int(v)] == b for v in y])
            cm = np.asarray([bucket[int(c)] == b for c in lab])
            bk[b] = round(float(f1[cm].mean()), 6)
        summary[kind] = {"macro_f1_seed42": round(mf, 6), "top1_seed42": round(float((main == y).mean()), 6),
                         "macro_f1_seeds_mean": round(float(np.mean(per_seed)), 6),
                         "macro_f1_seeds_std": round(float(np.std(per_seed)), 6),
                         "per_seed": [round(v, 6) for v in per_seed],
                         "buckets": bk,
                         "per_source": {s: round(macro_f1(main[src == s], y[src == s], lab), 6)
                                        for s in sorted(set(src.tolist()))}}

    def boot_delta(a, b):
        pa, pb = preds[a][seeds[0]], preds[b][seeds[0]]
        ds = np.asarray([macro_f1(pa[i], y[i], lab) - macro_f1(pb[i], y[i], lab) for i in boot_idx])
        return {"delta_pp": round((macro_f1(pa, y, lab) - macro_f1(pb, y, lab)) * 100, 3),
                "ci_low_pp": round(float(np.percentile(ds, 2.5) * 100), 3),
                "ci_high_pp": round(float(np.percentile(ds, 97.5) * 100), 3),
                "p_gt0": round(float((ds > 0).mean()), 4)}

    summary["bootstrap"] = {"B2_minus_B0": boot_delta("B2", "B0"),
                            "B2_minus_B1": boot_delta("B2", "B1"),
                            "B1_minus_B0": boot_delta("B1", "B0")}
    b0, b2 = summary["B0"], summary["B2"]
    gate_x15 = {
        "delta_vs_B0_pp": round((b2["macro_f1_seed42"] - b0["macro_f1_seed42"]) * 100, 3),
        "ci_low_pp": summary["bootstrap"]["B2_minus_B0"]["ci_low_pp"],
        "top1_delta_pp": round((b2["top1_seed42"] - b0["top1_seed42"]) * 100, 3),
        "tail_delta_pp": round((b2["buckets"]["Tail"] - b0["buckets"]["Tail"]) * 100, 3),
        "n_sources_positive": int(sum(1 for s in b2["per_source"] if b2["per_source"][s] > b0["per_source"][s])),
        "beats_B1": b2["macro_f1_seed42"] > summary["B1"]["macro_f1_seed42"],
        "delta_vs_B1_pp": round((b2["macro_f1_seed42"] - summary["B1"]["macro_f1_seed42"]) * 100, 3),
        "perm_equivariance": gate["B2"]["argmax_equivalence"],
    }
    gate_x15["pass"] = bool(gate_x15["delta_vs_B0_pp"] >= 0.5 and gate_x15["ci_low_pp"] > 0
                            and gate_x15["top1_delta_pp"] >= -0.5 and gate_x15["tail_delta_pp"] >= -1.0
                            and gate_x15["n_sources_positive"] >= 3 and gate_x15["beats_B1"]
                            and gate_x15["perm_equivariance"] >= 0.99)
    summary["gate_x15"] = gate_x15
    (out / "metrics" / "exp015_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(out / "predictions" / "exp015_predictions.npz",
                        **{f"{k}_s{sd}": preds[k][sd] for k in preds for sd in seeds},
                        y=y, lab=lab, fold=fo, source=src, group_id=gid)
    print(json.dumps(summary, ensure_ascii=False, indent=2)[:3000])
    print("GATE_X15", "PASS" if gate_x15["pass"] else "FAIL")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
