#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_009a / Task A 修正版：处理"冻结支持集不完整"后的统一类集合与指标复算。

背景：exp_008 的 `sample_support` 在"某类独立 group 数 < K"时会**跳过该类**，
导致冻结的 5-shot 支持集在 fold X / fold H 上并非 129/129 类全覆盖（126 / 121 类，部分类 0 shot）。
按"不允许重新生成或修改已冻结支持集"的约束，本脚本**不改支持集**，而是：
  1) 审计每个 fold 的覆盖类；
  2) 取 4 折交集 `CC_core`（所有折都有 ≥5 个支持样本的类）；
  3) 在 `CC_core` 上复算 C3 / Top-K / Oracle / 覆盖，作为 Task A 的正式口径。
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def softmax(z: np.ndarray) -> np.ndarray:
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz")
    ap.add_argument("--folds", default="experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json")
    ap.add_argument("--review", default="experiments/exp_007_crosscarrier_data_audit/results/crosscarrier_142_review.csv")
    ap.add_argument("--out", default="experiments/exp_009a")
    args = ap.parse_args()

    out = Path(args.out)
    d = np.load(args.cache)
    z, y = d["z"].astype(np.float32), d["y"].astype(np.int64)
    gid = np.asarray([str(g) for g in d["group_id"]])
    src = np.asarray([str(s) for s in d["source"]])
    folds = json.loads(Path(args.folds).read_text(encoding="utf-8"))

    rev = [r for r in csv.DictReader(Path(args.review).open("r", encoding="utf-8-sig"))]
    cnt = {int(r["class_id"]): int(r["hust_total"]) for r in rev}
    labels129 = sorted(int(r["class_id"]) for r in rev if int(r["in_unified_10shot"]) == 1)

    # 每折支持覆盖
    cover = {}
    for held, info in folds.items():
        sup = np.asarray(info["sup"], dtype=np.int64)
        c = defaultdict(int)
        for i in sup:
            c[int(y[i])] += 1
        cover[held] = c
    core = [c for c in labels129 if all(cover[h].get(c, 0) >= 5 for h in folds)]
    core = np.asarray(sorted(core), dtype=np.int64)
    print(f"[core] 129 类中 4 折均 ≥5 shot 的类数 = {len(core)}", flush=True)
    print("[core] 每折缺失类数:", {h: len([c for c in labels129 if cover[h].get(c, 0) < 5]) for h in folds}, flush=True)

    core_set = set(int(c) for c in core)
    lab_index = {int(c): i for i, c in enumerate(core)}
    n_lb = len(core)

    # 桶（按 HUST 频次三分位，在 core 上重排）
    order = sorted(core.tolist(), key=lambda c: -cnt.get(c, 0))
    bucket = {}
    for i, c in enumerate(order):
        bucket[c] = "Head" if i < n_lb / 3 else ("Medium" if i < 2 * n_lb / 3 else "Tail")

    # 复算 C3（仅 core 类；mask 掉非 core 查询样本）
    Ps, Ys, Qs = [], [], []
    per_fold = {}
    for held, info in folds.items():
        qry = np.asarray(info["qry_idx"], dtype=np.int64)
        sup = np.asarray(info["sup"], dtype=np.int64)
        keep_q = np.isin(y[qry], core)
        keep_s = np.isin(y[sup], core)
        q, s = qry[keep_q], sup[keep_s]
        ys = np.asarray([lab_index[int(c)] for c in y[s]])
        lp = LP().fit(z[s].astype(np.float64), ys, n_lb)
        p = softmax(lp.logits(z[q].astype(np.float64)))
        pred = core[p.argmax(1)]
        per_fold[held] = {"n_query": int(len(q)), "n_support": int(len(s)),
                          "macro_f1": round(macro_f1(pred, y[q], core), 6),
                          "top1": round(float((pred == y[q]).mean()), 6)}
        Ps.append(p); Ys.append(y[q]); Qs.append(q)

    P = np.concatenate(Ps); Y = np.concatenate(Ys); Q = np.concatenate(Qs)
    base_pred = core[P.argmax(1)]
    base_macro = macro_f1(base_pred, Y, core)
    base_top1 = float((base_pred == Y).mean())

    # Top-K 召回
    Ks = (1, 3, 5, 10, 20)
    order_p = np.argsort(-P, axis=1)
    rank = np.asarray([int(np.where(order_p[i] == lab_index[int(Y[i])])[0][0]) for i in range(len(Y))])
    topk = {"overall": {f"top{k}": round(float((rank < k).mean()), 6) for k in Ks},
            "per_fold": {h: {f"top{k}": None for k in Ks} for h in folds},
            "per_source": {}, "per_bucket": {}}
    off = 0
    for held in folds:
        n = per_fold[held]["n_query"]
        r = rank[off:off + n]
        topk["per_fold"][held] = {f"top{k}": round(float((r < k).mean()), 6) for k in Ks}
        off += n
    for s in sorted(set(src[Q].tolist())):
        m = src[Q] == s
        topk["per_source"][s] = {f"top{k}": round(float((rank[m] < k).mean()), 6) for k in Ks}
    for b in ("Head", "Medium", "Tail"):
        m = np.asarray([bucket.get(int(v)) == b for v in Y])
        topk["per_bucket"][b] = {f"top{k}": round(float((rank[m] < k).mean()), 6) for k in Ks}

    # Oracle
    def oracle(K, mask=None):
        if mask is None:
            mask = np.ones(len(Y), dtype=bool)
        pm, ym = P[mask], Y[mask]
        cand = core[np.argsort(-pm, axis=1)[:, :K]]
        hit = (cand == ym[:, None]).any(1)
        pred = np.where(hit, ym, core[pm.argmax(1)])
        return {"n": int(mask.sum()), "top1": round(float((pred == ym).mean()), 6),
                "macro_f1": round(macro_f1(pred, ym, core), 6)}

    srt = np.sort(P, axis=1)[:, ::-1]
    margin = srt[:, 0] - srt[:, 1]
    orc = {"base": {"top1": round(base_top1, 6), "macro_f1": round(base_macro, 6)},
           "top5": oracle(5), "top10": oracle(10)}

    cov = {}
    for q in (0.10, 0.20, 0.30, 0.40):
        thr = float(np.quantile(margin, q))
        m = margin <= thr
        # 全局：只在低置信度子集里用 oracle 纠正
        pred_new = base_pred.copy()
        cand = core[np.argsort(-P[m], axis=1)[:, :5]]
        ym = Y[m]
        hit = (cand == ym[:, None]).any(1)
        pred_new[m] = np.where(hit, ym, pred_new[m])
        cov[f"route_{int(q*100)}pct"] = {
            "threshold": round(thr, 6), "n": int(m.sum()),
            "error_coverage": round(float(((base_pred != Y) & m).sum() / max(1, (base_pred != Y).sum())), 6),
            "top5_recall_subset": round(float((rank[m] < 5).mean()), 6),
            "oracle5_global_macro_f1": round(macro_f1(pred_new, Y, core), 6),
            "oracle5_global_delta_pp": round((macro_f1(pred_new, Y, core) - base_macro) * 100, 4),
        }
        pred10 = base_pred.copy()
        cand10 = core[np.argsort(-P[m], axis=1)[:, :10]]
        hit10 = (cand10 == ym[:, None]).any(1)
        pred10[m] = np.where(hit10, ym, pred10[m])
        cov[f"route_{int(q*100)}pct"]["oracle10_global_macro_f1"] = round(macro_f1(pred10, Y, core), 6)
        cov[f"route_{int(q*100)}pct"]["oracle10_global_delta_pp"] = round(
            (macro_f1(pred10, Y, core) - base_macro) * 100, 4)

    gate = {"class_set": int(n_lb), "n_query": int(len(Y)),
            "C3_macro_f1": round(base_macro, 6), "C3_top1": round(base_top1, 6),
            "best_oracle5_delta_pp": max(v["oracle5_global_delta_pp"] for v in cov.values()),
            "best_oracle10_delta_pp": max(v["oracle10_global_delta_pp"] for v in cov.values()),
            "threshold_pp": 2.0}
    gate["pass_x3_0"] = bool(max(gate["best_oracle5_delta_pp"], gate["best_oracle10_delta_pp"]) >= 2.0)

    res = {"core_classes": core.tolist(), "coverage_per_fold": {h: dict(cover[h]) for h in folds},
           "per_fold": per_fold, "topk_recall": topk, "oracle": orc,
           "confidence_coverage": cov, "gate_x3_0": gate}
    (out / "metrics" / "taskA_core.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(out / "pilot" / "predictions_C3_core.npz", p=P.astype(np.float32), y=Y,
                        qry_idx=Q, margin=margin.astype(np.float32), source=src[Q], group_id=gid[Q],
                        labels=core)
    print(json.dumps({"per_fold": per_fold, "topk": topk["overall"], "oracle": orc, "gate": gate},
                     ensure_ascii=False, indent=2))
    print("GATE_X3_0_CORE", "PASS" if gate["pass_x3_0"] else "FAIL")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
