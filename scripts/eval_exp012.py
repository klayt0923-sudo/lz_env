#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_012 评测：A0(=exp_011 A2 条带边缘) vs A1 single / A2 equal / A3 adaptive / A4 combo。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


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


def train_mlp(X, t, epochs=400, lr=0.02, wd=1e-3, hid=32, seed=0):
    torch.manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Linear(X.shape[-1], hid), torch.nn.GELU(), torch.nn.Linear(hid, 1))
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    Xt, tt = torch.tensor(X, dtype=torch.float32), torch.tensor(t, dtype=torch.long)
    for _ in range(epochs):
        opt.zero_grad()
        F.cross_entropy(m(Xt).squeeze(-1), tt).backward()
        opt.step()
    return lambda Z: m(torch.tensor(Z, dtype=torch.float32)).squeeze(-1).detach().numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="experiments/exp_012")
    ap.add_argument("--exp010a", default="experiments/exp_010a")
    ap.add_argument("--pred", default="experiments/exp_009b/pilot/c3_oof_predictions.npz")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    out = Path(args.dir)
    comp = np.load(Path(args.exp010a) / "pilot" / "components.npz")
    P = np.load(args.pred)
    p_c3, y, lab = P["p"].astype(np.float32), P["y"], P["labels"]
    fo = np.asarray([str(f) for f in P["fold"]])
    src = np.asarray([str(s) for s in P["source"]])
    gid = np.asarray([str(g) for g in P["group_id"]])
    n_q = len(y)
    top5 = np.argsort(-p_c3, axis=1)[:, :5]
    cand_cls = lab[top5]
    c3_top1 = lab[p_c3.argmax(1)]
    logits_c3 = np.log(np.clip(p_c3, 1e-12, None))
    rows = np.arange(n_q)[:, None]
    base = np.stack([logits_c3[rows, top5], np.log(np.clip(p_c3[rows, top5], 1e-12, 1)),
                     comp["sim_med"], comp["sim_pro"], comp["R_free"], comp["R_pos"]], axis=-1).astype(np.float64)

    feats = {"A0": np.concatenate([base, np.load("experiments/exp_011/pilot/local_deg_A2.npy")], axis=-1)}
    names = {"A1": "single", "A2": "equal", "A3": "adaptive", "A4": "combo"}
    for tag, mode in names.items():
        f = out / "pilot" / f"local_ms_{mode}_s{args.seed}.npy"
        if f.is_file():
            feats[tag] = np.concatenate([base, np.load(f)], axis=-1)
    folds_list = sorted(set(fo.tolist()))
    ylab5 = np.asarray([int(np.where(cand_cls[i] == y[i])[0][0]) if y[i] in cand_cls[i] else -1 for i in range(n_q)])

    preds, res = {}, {}
    for name, Fx in feats.items():
        pred = np.zeros(n_q, dtype=np.int64)
        for held in folds_list:
            tr = (fo != held) & (ylab5 >= 0)
            te = fo == held
            mu = Fx[tr].reshape(-1, Fx.shape[-1]).mean(0)
            sd = Fx[tr].reshape(-1, Fx.shape[-1]).std(0) + 1e-9
            f = train_mlp((Fx[tr] - mu) / sd, ylab5[tr], seed=args.seed)
            pred[te] = cand_cls[te, f((Fx[te] - mu) / sd).argmax(1)]
        preds[name] = pred
        mf = macro_f1(pred, y, lab)
        res[name] = {"macro_f1": round(mf, 6), "top1": round(float((pred == y).mean()), 6),
                     "rescue": int(((c3_top1 != y) & (pred == y)).sum()),
                     "damage": int(((c3_top1 == y) & (pred != y)).sum())}
        print(name, json.dumps(res[name], ensure_ascii=False), flush=True)

    rev = list(csv.DictReader(Path("experiments/exp_007_crosscarrier_data_audit/results/crosscarrier_142_review.csv").open(encoding="utf-8-sig")))
    hust = {int(r["class_id"]): int(r["hust_total"]) for r in rev}
    order = sorted(lab.tolist(), key=lambda c: -hust.get(c, 0))
    bucket = {c: ("Head" if i < len(order) / 3 else ("Medium" if i < 2 * len(order) / 3 else "Tail"))
              for i, c in enumerate(order)}
    uniq = np.unique(gid)
    idx_by = {g: np.flatnonzero(gid == g) for g in uniq}
    rng = np.random.default_rng(0)
    for name in feats:
        pred = preds[name]
        _, f1 = macro_f1(pred, y, lab, return_f1=True)
        bk = {}
        for b in ("Head", "Medium", "Tail"):
            m = np.asarray([bucket[int(v)] == b for v in y])
            cm = np.asarray([bucket[int(c)] == b for c in lab])
            bk[b] = {"n": int(m.sum()), "macro_f1": round(float(f1[cm].mean()), 6),
                     "top1": round(float((pred[m] == y[m]).mean()), 6)}
        ps = {}
        for s in sorted(set(src.tolist())):
            m = src == s
            ps[s] = {"macro_f1": round(macro_f1(pred[m], y[m], lab), 6),
                     "delta_pp": round((macro_f1(pred[m], y[m], lab) - macro_f1(preds["A0"][m], y[m], lab)) * 100, 3)}
        ds = []
        for _ in range(args.n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([idx_by[g] for g in pick])
            ds.append(macro_f1(pred[idx], y[idx], lab) - macro_f1(preds["A0"][idx], y[idx], lab))
        ds = np.asarray(ds)
        res[name].update({"buckets": bk, "per_source": ps,
                          "vs_A0": {"delta_pp": round((macro_f1(pred, y, lab) - macro_f1(preds["A0"], y, lab)) * 100, 3),
                                    "ci_low_pp": round(float(np.percentile(ds, 2.5) * 100), 3),
                                    "ci_high_pp": round(float(np.percentile(ds, 97.5) * 100), 3),
                                    "p_gt0": round(float((ds > 0).mean()), 4),
                                    "n_sources_positive": int(sum(1 for v in ps.values() if v["delta_pp"] > 0))}})

    a4 = res.get("A4")
    gate = None
    if a4:
        gate = {"variant": "A4_combo", "delta_macro_pp": a4["vs_A0"]["delta_pp"],
                "ci_low_pp": a4["vs_A0"]["ci_low_pp"], "top1_delta_pp": round((a4["top1"] - res["A0"]["top1"]) * 100, 3),
                "n_sources_positive": a4["vs_A0"]["n_sources_positive"],
                "tail_delta_pp": round((a4["buckets"]["Tail"]["macro_f1"] - res["A0"]["buckets"]["Tail"]["macro_f1"]) * 100, 3),
                "beats_single_scale": res["A4"]["macro_f1"] > res["A1"]["macro_f1"]}
        gate["pass"] = bool(gate["delta_macro_pp"] >= 1.0 and gate["ci_low_pp"] > 0 and gate["top1_delta_pp"] >= -0.5
                            and gate["n_sources_positive"] >= 3 and gate["tail_delta_pp"] >= -1.0 and gate["beats_single_scale"])
    res["gate"] = gate
    (out / "metrics" / "exp012_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(out / "pilot" / "exp012_predictions.npz", **preds, y=y, lab=lab, fold=fo, source=src, group_id=gid)
    print(json.dumps(gate, ensure_ascii=False, indent=2) if gate else "no A4", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
