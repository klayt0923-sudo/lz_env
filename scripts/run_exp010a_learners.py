#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_010a 阶段 2：B7 简单学习器对照 + 正确 ECE + GATE X4-B 判定。

B7 特征（每个候选）：[C3 logit, C3 p, proto sim, local-free sim, local-pos sim, medoid sim]
B7a 逻辑回归（5 类 softmax，等价于线性重排序）；B7b 两层 MLP。
训练/λ 全部只用内层（非留出源），留出源仅评价。
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

LAMBDAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def per_class_f1(pred, y, labels):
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
    return np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)


def macro_f1(pred, y, labels):
    return float(per_class_f1(pred, y, labels).mean())


def ece_from_scores(scores, y, labels, bins=15):
    p = softmax(scores)
    idx = {int(c): i for i, c in enumerate(labels)}
    yi = np.asarray([idx[int(t)] for t in y])
    conf, pred = p.max(1), p.argmax(1)
    acc = (pred == yi).astype(np.float64)
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum():
            tot += m.sum() * abs(acc[m].mean() - conf[m].mean())
    return float(tot / len(yi))


def zrow(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="experiments/exp_010a")
    ap.add_argument("--pred", default="experiments/exp_009b/pilot/c3_oof_predictions.npz")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    out = Path(args.dir)
    comp = np.load(out / "pilot" / "components.npz")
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
    T = 1.85
    rows = np.arange(n_q)[:, None]

    sim_med, sim_pro = comp["sim_med"], comp["sim_pro"]
    R_free, R_pos = comp["R_free"], comp["R_pos"]

    def fuse(comps, lams):
        s = logits_c3 / T
        for name, lam in zip(comps, lams):
            s[rows, top5] += lam * zrow({"B2_proto": sim_pro, "B3_local_free": R_free,
                                         "B3_local_pos": R_pos}[name])
        return s

    folds_list = sorted(set(fo.tolist()))

    def pick_lambda(comps, held):
        inner = [s for s in folds_list if s != held]
        grid = LAMBDAS if len(comps) == 1 else [(a, b) for a in LAMBDAS for b in LAMBDAS]
        best, best_sc = None, -1e9
        for lam in grid:
            lams = [lam] if len(comps) == 1 else list(lam)
            pr = lab[fuse(comps, lams).argmax(1)]
            sc = float(np.mean([macro_f1(pr[fo == v], y[fo == v], lab) for v in inner]))
            if sc > best_sc:
                best, best_sc = lam, sc
        return [best] if len(comps) == 1 else list(best)

    methods = {"B4_proto": ["B2_proto"], "B5_local": ["B3_local_free"],
               "B6_proto_local": ["B2_proto", "B3_local_pos"]}
    scores = {}
    for m, comps in methods.items():
        s_all = np.zeros_like(logits_c3)
        for held in folds_list:
            lams = pick_lambda(comps, held)
            s = fuse(comps, lams)
            s_all[fo == held] = s[fo == held]
        scores[m] = s_all
    scores["B0_C3"] = logits_c3 / T

    # ---------- B7 学习器 ----------
    feats = np.stack([logits_c3[rows, top5],        # C3 logit
                      np.log(np.clip(p_c3[rows, top5], 1e-12, 1)),  # C3 p
                      sim_med, sim_pro, R_free, R_pos], axis=-1)    # (n,5,6)
    feats = (feats - feats.reshape(-1, 6).mean(0)) / (feats.reshape(-1, 6).std(0) + 1e-9)
    ylab5 = np.asarray([int(np.where(cand_cls[i] == y[i])[0][0]) if y[i] in cand_cls[i] else -1 for i in range(n_q)])

    def train_linear(X, t, epochs=400, lr=0.05, wd=1e-3):
        # 每候选打一个标量分，再在 5 个候选上做 softmax
        w = torch.zeros(X.shape[-1], 1, requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=lr, weight_decay=wd)
        Xt, tt = torch.tensor(X, dtype=torch.float32), torch.tensor(t, dtype=torch.long)
        for _ in range(epochs):
            opt.zero_grad()
            sc = (Xt @ w + b).squeeze(-1)
            loss = F.cross_entropy(sc, tt)
            loss.backward()
            opt.step()
        return lambda Z: (torch.tensor(Z, dtype=torch.float32) @ w + b).squeeze(-1).detach().numpy()

    def train_mlp(X, t, epochs=400, lr=0.02, wd=1e-3, hid=32):
        torch.manual_seed(0)
        m = torch.nn.Sequential(torch.nn.Linear(X.shape[-1], hid), torch.nn.GELU(), torch.nn.Linear(hid, 1))
        opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
        Xt, tt = torch.tensor(X, dtype=torch.float32), torch.tensor(t, dtype=torch.long)
        for _ in range(epochs):
            opt.zero_grad()
            sc = m(Xt).squeeze(-1)
            F.cross_entropy(sc, tt).backward()
            opt.step()
        return lambda Z: m(torch.tensor(Z, dtype=torch.float32)).squeeze(-1).detach().numpy()

    pred_b7a = np.zeros(n_q, dtype=np.int64)
    pred_b7b = np.zeros(n_q, dtype=np.int64)
    for held in folds_list:
        tr = (fo != held) & (ylab5 >= 0)
        te = fo == held
        f_lin = train_linear(feats[tr], ylab5[tr])
        f_mlp = train_mlp(feats[tr], ylab5[tr])
        pred_b7a[te] = cand_cls[te, f_lin(feats[te]).argmax(1)]
        pred_b7b[te] = cand_cls[te, f_mlp(feats[te]).argmax(1)]

    # ---------- 汇总 ----------
    import csv as _csv
    rev = list(_csv.DictReader(Path("experiments/exp_007_crosscarrier_data_audit/results/crosscarrier_142_review.csv").open(encoding="utf-8-sig")))
    hust = {int(r["class_id"]): int(r["hust_total"]) for r in rev}
    order = sorted(lab.tolist(), key=lambda c: -hust.get(c, 0))
    bucket = {c: ("Head" if i < len(order) / 3 else ("Medium" if i < 2 * len(order) / 3 else "Tail"))
              for i, c in enumerate(order)}

    def summarize(name, pred, sc):
        f1 = per_class_f1(pred, y, lab)
        rd = {"rescue": int(((c3_top1 != y) & (pred == y)).sum()),
              "damage": int(((c3_top1 == y) & (pred != y)).sum())}
        rd["net"] = rd["rescue"] - rd["damage"]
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
                     "delta_pp": round((macro_f1(pred[m], y[m], lab) - macro_f1(c3_top1[m], y[m], lab)) * 100, 3)}
        return {"macro_f1": round(macro_f1(pred, y, lab), 6), "top1": round(float((pred == y).mean()), 6),
                "ece": round(ece_from_scores(sc, y, lab), 6), "rescue_damage": rd,
                "buckets": bk, "per_source": ps}

    summary = {"B0_C3": summarize("B0_C3", c3_top1, scores["B0_C3"])}
    for m in ("B4_proto", "B5_local", "B6_proto_local"):
        summary[m] = summarize(m, lab[scores[m].argmax(1)], scores[m])
    summary["B7a_linear"] = summarize("B7a", pred_b7a, scores["B5_local"])
    summary["B7b_mlp"] = summarize("B7b", pred_b7b, scores["B5_local"])

    # bootstrap：B5 vs C3（已有） + B7 vs B5
    uniq = np.unique(gid)
    idx_by = {g: np.flatnonzero(gid == g) for g in uniq}
    rng = np.random.default_rng(0)
    def boot(pred_a, pred_b):
        ds = []
        for _ in range(args.n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([idx_by[g] for g in pick])
            ds.append(macro_f1(pred_a[idx], y[idx], lab) - macro_f1(pred_b[idx], y[idx], lab))
        ds = np.asarray(ds)
        return {"delta_pp": round((macro_f1(pred_a, y, lab) - macro_f1(pred_b, y, lab)) * 100, 3),
                "ci_low_pp": round(float(np.percentile(ds, 2.5) * 100), 3),
                "ci_high_pp": round(float(np.percentile(ds, 97.5) * 100), 3),
                "p_gt0": round(float((ds > 0).mean()), 4)}
    summary["bootstrap"] = {
        "B5_minus_C3": boot(lab[scores["B5_local"].argmax(1)], c3_top1),
        "B6_minus_C3": boot(lab[scores["B6_proto_local"].argmax(1)], c3_top1),
        "B7a_minus_C3": boot(pred_b7a, c3_top1),
        "B7b_minus_C3": boot(pred_b7b, c3_top1),
        "B7b_minus_B5": boot(pred_b7b, lab[scores["B5_local"].argmax(1)]),
    }

    b0 = summary["B0_C3"]; b5 = summary["B5_local"]
    gx4b = {
        "best_fusion": "B5_local",
        "delta_macro_pp": round((b5["macro_f1"] - b0["macro_f1"]) * 100, 3),
        "delta_top1_pp": round((b5["top1"] - b0["top1"]) * 100, 3),
        "tail_delta_pp": round((b5["buckets"]["Tail"]["macro_f1"] - b0["buckets"]["Tail"]["macro_f1"]) * 100, 3),
        "ece_before": b0["ece"], "ece_after": b5["ece"],
        "local_independent_gain_pp": round((b5["macro_f1"] - summary["B4_proto"]["macro_f1"]) * 100, 3),
        "ci_low_pp": summary["bootstrap"]["B5_minus_C3"]["ci_low_pp"],
    }
    gx4b["pass"] = bool(gx4b["delta_macro_pp"] >= 2.0 and gx4b["delta_top1_pp"] >= -0.5
                        and gx4b["tail_delta_pp"] >= -1.0 and gx4b["ece_after"] <= gx4b["ece_before"] + 0.02
                        and gx4b["local_independent_gain_pp"] > 0.5 and gx4b["ci_low_pp"] > 0)
    summary["gate_x4b"] = gx4b
    (out / "metrics" / "exp010a_learners.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2)[:4500], flush=True)
    print("GATE_X4B", "PASS" if gx4b["pass"] else "FAIL")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
