#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_014：Evidence Aggregation Attribution（受控归因）。

2×2 因子设计（局部证据来源 × 是否用证据 MLP），外加宽度对照：

  A   纯 C3（argmax p_c3）
  A'  C3 + 原始 patch 局部证据（λ 融合，无 MLP）
  B   C3 + 3×3 增强后局部证据（λ 融合，无 MLP）
  E   C3 + 6 维原始证据 MLP（= exp_010a B7b）
  C   C3 + 8 维原始证据 MLP（宽度匹配对照：多出的 2 维是同一证据的候选内 z-score，不含新信息）
  D   C3 + 8 维证据 MLP，其中局部证据来自 3×3 增强 patch（= exp_012 A1）

所有比较共用同一 9,331 查询 / 118 类 / 4 折；λ 与 MLP 只在**内层**（非留出源）上确定。
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

LAMBDAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
T_STAR = 1.85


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


def zrow(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/exp_014")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out)
    for d in ("metrics", "pilot"):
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
    c3_top1 = lab[p_c3.argmax(1)]
    logits_c3 = np.log(np.clip(p_c3, 1e-12, None))
    rows = np.arange(n_q)[:, None]
    folds_list = sorted(set(fo.tolist()))
    ylab5 = np.asarray([int(np.where(cand_cls[i] == y[i])[0][0]) if y[i] in cand_cls[i] else -1 for i in range(n_q)])

    # 证据
    R_free_raw, R_pos_raw = comp["R_free"], comp["R_pos"]
    ms = np.load(f"experiments/exp_012/pilot/local_ms_single_s{args.seed}.npy")   # (n,5,2) 3×3 enhanced
    base6 = np.stack([logits_c3[rows, top5], np.log(np.clip(p_c3[rows, top5], 1e-12, 1)),
                      comp["sim_med"], comp["sim_pro"], R_free_raw, R_pos_raw], axis=-1).astype(np.float64)
    feat6 = base6
    feat8_raw = np.concatenate([base6, zrow(R_free_raw)[:, :, None], zrow(R_pos_raw)[:, :, None]], axis=-1)
    feat8_3x3 = np.concatenate([base6, ms], axis=-1)

    def fit_mlp_predict(Fx):
        pred = np.zeros(n_q, dtype=np.int64)
        for held in folds_list:
            tr = (fo != held) & (ylab5 >= 0)
            te = fo == held
            mu = Fx[tr].reshape(-1, Fx.shape[-1]).mean(0)
            sd = Fx[tr].reshape(-1, Fx.shape[-1]).std(0) + 1e-9
            f = train_mlp((Fx[tr] - mu) / sd, ylab5[tr], seed=args.seed)
            pred[te] = cand_cls[te, f((Fx[te] - mu) / sd).argmax(1)]
        return pred

    def fuse_lambda_predict(evidence):
        """C3 logits/T* + λ·z(evidence)，λ 由内层三源选出。"""
        pred = np.zeros(n_q, dtype=np.int64)
        lam_used = {}
        for held in folds_list:
            inner = [s for s in folds_list if s != held]
            best, best_sc = None, -1e9
            for lam in LAMBDAS:
                s = logits_c3 / T_STAR
                s[rows, top5] = s[rows, top5] + lam * zrow(evidence)
                pr = lab[s.argmax(1)]
                sc = float(np.mean([macro_f1(pr[fo == v], y[fo == v], lab) for v in inner]))
                if sc > best_sc:
                    best, best_sc = lam, sc
            s = logits_c3 / T_STAR
            s[rows, top5] = s[rows, top5] + best * zrow(evidence)
            m = fo == held
            pred[m] = lab[s.argmax(1)][m]
            lam_used[held] = best
        return pred, lam_used

    preds, lam_info = {}, {}
    preds["A_C3"] = c3_top1
    preds["A2_lambda_raw"], lam_info["A2_lambda_raw"] = fuse_lambda_predict(R_free_raw)
    preds["B_lambda_3x3"], lam_info["B_lambda_3x3"] = fuse_lambda_predict(ms[:, :, 0])
    preds["E_mlp6_raw"] = fit_mlp_predict(feat6)
    preds["C_mlp8_raw"] = fit_mlp_predict(feat8_raw)
    preds["D_mlp8_3x3"] = fit_mlp_predict(feat8_3x3)

    # ---- 指标 ----
    rev = list(csv.DictReader(Path("experiments/exp_007_crosscarrier_data_audit/results/crosscarrier_142_review.csv").open(encoding="utf-8-sig")))
    hust = {int(r["class_id"]): int(r["hust_total"]) for r in rev}
    order = sorted(lab.tolist(), key=lambda c: -hust.get(c, 0))
    bucket = {c: ("Head" if i < len(order) / 3 else ("Medium" if i < 2 * len(order) / 3 else "Tail"))
              for i, c in enumerate(order)}
    uniq = np.unique(gid)
    idx_by = {g: np.flatnonzero(gid == g) for g in uniq}
    rng = np.random.default_rng(0)

    def boot(a, b):
        pa, pb = preds[a], preds[b]
        ds = []
        for _ in range(args.n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([idx_by[g] for g in pick])
            ds.append(macro_f1(pa[idx], y[idx], lab) - macro_f1(pb[idx], y[idx], lab))
        ds = np.asarray(ds)
        return {"delta_pp": round((macro_f1(pa, y, lab) - macro_f1(pb, y, lab)) * 100, 3),
                "ci_low_pp": round(float(np.percentile(ds, 2.5) * 100), 3),
                "ci_high_pp": round(float(np.percentile(ds, 97.5) * 100), 3),
                "p_gt0": round(float((ds > 0).mean()), 4)}

    table = {}
    for k, pr in preds.items():
        mf, f1 = macro_f1(pr, y, lab, return_f1=True)
        bk = {}
        for b in ("Head", "Medium", "Tail"):
            m = np.asarray([bucket[int(v)] == b for v in y])
            cm = np.asarray([bucket[int(c)] == b for c in lab])
            bk[b] = round(float(f1[cm].mean()), 6)
        ps = {s: round(macro_f1(pr[src == s], y[src == s], lab), 6) for s in sorted(set(src.tolist()))}
        table[k] = {"macro_f1": round(mf, 6), "top1": round(float((pr == y).mean()), 6),
                    "rescue_vs_C3": int(((c3_top1 != y) & (pr == y)).sum()),
                    "damage_vs_C3": int(((c3_top1 == y) & (pr != y)).sum()),
                    "buckets": bk, "per_source": ps}

    attr = {"3x3_at_no_MLP_B_minus_A2": boot("B_lambda_3x3", "A2_lambda_raw"),
            "3x3_at_MLP_D_minus_C": boot("D_mlp8_3x3", "C_mlp8_raw"),
            "MLP_on_raw_C_minus_A2": boot("C_mlp8_raw", "A2_lambda_raw"),
            "MLP_on_3x3_D_minus_B": boot("D_mlp8_3x3", "B_lambda_3x3"),
            "width_E_minus_C": boot("C_mlp8_raw", "E_mlp6_raw"),
            "total_D_minus_A": boot("D_mlp8_3x3", "A_C3"),
            "A2_minus_A": boot("A2_lambda_raw", "A_C3"),
            "E_minus_A": boot("E_mlp6_raw", "A_C3"),
            "C_minus_A": boot("C_mlp8_raw", "A_C3")}

    res = {"table": table, "attribution": attr, "lambda": lam_info,
           "n_query": int(n_q), "n_classes": int(len(lab)),
           "note": "C 的 8 维 = 6 维 + 同一局部证据的候选内 z-score（宽度匹配、无新信息），故 D−C 干净隔离 3×3 效应"}
    (out / "metrics" / "exp014_attribution.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(out / "pilot" / "exp014_predictions.npz", **preds, y=y, lab=lab,
                        fold=fo, source=src, group_id=gid)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
