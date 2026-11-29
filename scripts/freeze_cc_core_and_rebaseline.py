#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_009b / A-R2 + A-R3 + A-R4：
  * 冻结 CC_core（4 折交集，每类 5 shot），生成 `CC_core_118_manifest.csv` 与 SHA256 清单；
  * 从**原始预测数组**重算基线（Top-1 / Macro-F1 / ECE / Head-Med-Tail / 每折），
    并给出"4 折 OOF 合并"的统一口径；
  * 配对 Source/Group-Cluster Bootstrap（≥2,000 次）框架，供后续 MLLM 对比复用。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def sha256_file(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for c in iter(lambda: fh.read(chunk), b""):
            h.update(c)
    return h.hexdigest()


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


def ece(probs, y, labels, n_bins=15):
    idx = {int(c): i for i, c in enumerate(labels)}
    yi = np.asarray([idx[int(t)] for t in y])
    conf, pred = probs.max(1), probs.argmax(1)
    acc = (pred == yi).astype(np.float64)
    bins = np.linspace(0, 1, n_bins + 1)
    tot = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum():
            tot += m.sum() * abs(acc[m].mean() - conf[m].mean())
    return float(tot / len(yi))


class LP:
    def __init__(self, C=10.0):
        self.C = C

    def fit(self, X, y, n_cls):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        Z = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        t = torch.tensor(y, dtype=torch.long)
        self.W = torch.zeros(Z.shape[1], n_cls, requires_grad=True)
        self.b = torch.zeros(n_cls, requires_grad=True)
        opt = torch.optim.LBFGS([self.W, self.b], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(Z @ self.W + self.b, t) + (1.0 / self.C) * (self.W ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        return self

    def logits(self, X):
        Z = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        with torch.no_grad():
            return (Z @ self.W + self.b).numpy()


def boot_delta(pred_a, pred_b, y, clusters, n_boot=2000, seed=0):
    """配对 Cluster Bootstrap：ΔMacro-F1（a − b）与其 95% CI。"""
    rng = np.random.default_rng(seed)
    uniq = np.unique(clusters)
    idx_by = {g: np.flatnonzero(clusters == g) for g in uniq}
    out = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[g] for g in pick])
        out.append(macro_f1(pred_a[idx], y[idx], np.unique(y)) - macro_f1(pred_b[idx], y[idx], np.unique(y)))
    out = np.asarray(out)
    return {"delta_mean": float(out.mean()), "ci_low": float(np.percentile(out, 2.5)),
            "ci_high": float(np.percentile(out, 97.5)), "p_gt0": float((out > 0).mean()),
            "n_boot": n_boot, "n_clusters": int(len(uniq))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz")
    ap.add_argument("--folds", default="experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json")
    ap.add_argument("--review", default="experiments/exp_007_crosscarrier_data_audit/results/crosscarrier_142_review.csv")
    ap.add_argument("--out", default="experiments/exp_009b")
    args = ap.parse_args()

    out = Path(args.out)
    for d in ("audit", "metrics", "model", "pilot", "logs", "configs"):
        (out / d).mkdir(parents=True, exist_ok=True)

    d = np.load(args.cache)
    z, y = d["z"].astype(np.float32), d["y"].astype(np.int64)
    gid = np.asarray([str(g) for g in d["group_id"]])
    src = np.asarray([str(s) for s in d["source"]])
    folds = json.loads(Path(args.folds).read_text(encoding="utf-8"))
    rev = list(csv.DictReader(Path(args.review).open("r", encoding="utf-8-sig")))
    cnt = {int(r["class_id"]): int(r["hust_total"]) for r in rev}
    labels129 = sorted(int(r["class_id"]) for r in rev if int(r["in_unified_10shot"]) == 1)

    # ---------- A-R2：CC_core ----------
    cover = {}
    for held, info in folds.items():
        sup = np.asarray(info["sup"], dtype=np.int64)
        c = defaultdict(set)
        n = defaultdict(int)
        for i in sup:
            c[int(y[i])].add(gid[i])
            n[int(y[i])] += 1
        cover[held] = {cls: {"n": n.get(cls, 0), "groups": len(c.get(cls, set()))} for cls in labels129}
    core = [c for c in labels129 if all(cover[h][c]["n"] >= 5 and cover[h][c]["groups"] >= 5 for h in folds)]
    excluded = [c for c in labels129 if c not in core]
    print(f"[A-R2] CC_core = {len(core)} 类；排除 {len(excluded)} 类", flush=True)

    man = out / "audit" / "CC_core_118_manifest.csv"
    qry_n = {h: int(len(folds[h]["qry_idx"])) for h in folds}
    with man.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["class_id", "char", "hust_total"]
                   + [f"fold_{h}_support" for h in folds] + [f"fold_{h}_groups" for h in folds]
                   + ["in_CC_core", "exclusion_reason"])
        for r in rev:
            c = int(r["class_id"])
            if c not in labels129:
                continue
            row = [c, r["char"], cnt.get(c, 0)]
            row += [cover[h][c]["n"] for h in folds]
            row += [cover[h][c]["groups"] for h in folds]
            row.append(int(c in core))
            if c in core:
                row.append("")
            else:
                bad = [h for h in folds if cover[h][c]["n"] < 5 or cover[h][c]["groups"] < 5]
                row.append(f"insufficient_support_in:{','.join(bad)}")
            w.writerow(row)
    (out / "audit" / "fold_query_counts.json").write_text(json.dumps(qry_n, indent=2), encoding="utf-8")

    # ---------- A-R3：重算基线 ----------
    core = np.asarray(sorted(core), dtype=np.int64)
    lab_index = {int(c): i for i, c in enumerate(core)}
    n_lb = len(core)
    Ps, Ys, Qs, Ss, Gs, Fs = [], [], [], [], [], []
    per_fold = {}
    for held in folds:
        qry = np.asarray(folds[held]["qry_idx"], dtype=np.int64)
        sup = np.asarray(folds[held]["sup"], dtype=np.int64)
        keep_q, keep_s = np.isin(y[qry], core), np.isin(y[sup], core)
        q, s = qry[keep_q], sup[keep_s]
        ys = np.asarray([lab_index[int(c)] for c in y[s]])
        lp = LP().fit(z[s].astype(np.float64), ys, n_lb)
        p = softmax(lp.logits(z[q].astype(np.float64)))
        pred = core[p.argmax(1)]
        per_fold[held] = {"n_query": int(len(q)), "macro_f1": round(macro_f1(pred, y[q], core), 6),
                          "top1": round(float((pred == y[q]).mean()), 6),
                          "ece": round(ece(p, y[q], core), 6)}
        Ps.append(p); Ys.append(y[q]); Qs.append(q); Ss.append(src[q]); Gs.append(gid[q])
        Fs.append(np.full(len(q), held))
    P = np.concatenate(Ps); Y = np.concatenate(Ys); Q = np.concatenate(Qs)
    S = np.concatenate(Ss); G = np.concatenate(Gs); Fo = np.concatenate(Fs)
    pred = core[P.argmax(1)]
    f1 = per_class_f1(pred, Y, core)
    order = sorted(core.tolist(), key=lambda c: -cnt.get(c, 0))
    bucket = {}
    for i, c in enumerate(order):
        bucket[c] = "Head" if i < n_lb / 3 else ("Medium" if i < 2 * n_lb / 3 else "Tail")
    bk = {}
    for b in ("Head", "Medium", "Tail"):
        m = np.asarray([bucket.get(int(v)) == b for v in Y])
        cls_m = np.asarray([bucket.get(int(c)) == b for c in core])
        bk[b] = {"n_query": int(m.sum()), "n_classes": int(cls_m.sum()),
                 "top1": round(float((pred[m] == Y[m]).mean()), 6),
                 "macro_f1": round(float(f1[cls_m].mean()), 6)}

    baseline = {"protocol": {"classes": int(n_lb), "queries": int(len(Y)), "folds": 4,
                             "support_sets": "冻结版（folds_5shot_cache.json，每折 1 套）",
                             "seed_note": "冻结缓存仅含每折 1 套支持集；5-seed 聚合在既有冻结产物上不可重建，"
                                          "故正式基线为「单套支持集 × 4 折 OOF 合并」"},
                "overall": {"top1": round(float((pred == Y).mean()), 6), "macro_f1": round(macro_f1(pred, Y, core), 6),
                            "ece": round(ece(P, Y, core), 6),
                            "top5_recall": round(float(np.mean([lab_index[int(Y[i])] in np.argsort(-P[i])[:5]
                                                                for i in range(len(Y))])), 6)},
                "per_fold": per_fold, "buckets": bk,
                "source_counts": {s: int((S == s).sum()) for s in sorted(set(S.tolist()))}}
    (out / "audit" / "baseline_recomputed.json").write_text(json.dumps(baseline, ensure_ascii=False, indent=2), encoding="utf-8")

    np.savez_compressed(out / "pilot" / "c3_oof_predictions.npz", p=P.astype(np.float32), y=Y, qry_idx=Q,
                        source=S, group_id=G, fold=Fo, labels=core,
                        pred=pred, margin=(np.sort(P, 1)[:, -1] - np.sort(P, 1)[:, -2]).astype(np.float32))

    # ---------- A-R4：Bootstrap 框架自检（C3 vs C3 → Δ=0） ----------
    demo = boot_delta(pred, pred, Y, G, n_boot=300)
    (out / "metrics" / "bootstrap_selftest.json").write_text(json.dumps(demo, indent=2), encoding="utf-8")

    # ---------- SHA256 ----------
    files = [Path(args.cache), Path(args.folds), Path(args.review), man]
    lines = [f"{sha256_file(f)}  {f.name}" for f in files if f.is_file()]
    (out / "audit" / "sha256_manifest.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps(baseline["overall"], ensure_ascii=False), flush=True)
    print(json.dumps(per_fold, ensure_ascii=False), flush=True)
    print(json.dumps(bk, ensure_ascii=False), flush=True)
    print(f"[A-R] → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
