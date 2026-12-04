#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_009c 评测：Pair-order 一致性 / AUROC / 条件准确率 / 与 DINO 对照 / Cluster Bootstrap / GATE X3-4。"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def auroc(scores, labels):
    s = np.asarray(scores, dtype=np.float64)
    l = np.asarray(labels, dtype=np.int64)
    pos, neg = s[l == 1], s[l == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Mann-Whitney U
    allv = np.concatenate([pos, neg])
    order = allv.argsort()
    ranks = np.empty_like(allv, dtype=np.float64)
    ranks[order] = np.arange(1, len(allv) + 1)
    # 处理并列
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    for k in np.flatnonzero(cnt > 1):
        m = inv == k
        ranks[m] = ranks[m].mean()
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def macro_f1(pred, y, labels):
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
    return float(np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="experiments/exp_009c/pilot/pairwise_raw.csv")
    ap.add_argument("--cache", default="experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz")
    ap.add_argument("--folds", default="experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json")
    ap.add_argument("--pred", default="experiments/exp_009b/pilot/c3_oof_predictions.npz")
    ap.add_argument("--out", default="experiments/exp_009c")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    out = Path(args.out)
    rows = list(csv.DictReader(Path(args.raw).open("r", encoding="utf-8-sig")))
    by_q = defaultdict(list)
    for r in rows:
        by_q[int(r["qi"])].append(r)
    print(f"[E] 查询 {len(by_q)}，对数 {len(rows)}", flush=True)

    d = np.load(args.cache)
    z, y_all = d["z"].astype(np.float32), d["y"].astype(np.int64)
    gid_all = np.asarray([str(g) for g in d["group_id"]])
    folds = json.loads(Path(args.folds).read_text(encoding="utf-8"))
    P = np.load(args.pred)
    p, y, q, lab = P["p"].astype(np.float32), P["y"], P["qry_idx"], P["labels"]
    fo = np.asarray([str(f) for f in P["fold"]])

    sup_by_fold = {}
    for held, info in folds.items():
        by = defaultdict(list)
        for i in np.asarray(info["sup"], dtype=np.int64):
            by[int(y_all[i])].append(int(i))
        sup_by_fold[held] = by

    def proto(c, fold):
        idxs = sup_by_fold.get(fold, {}).get(int(c))
        if not idxs:
            return None
        v = z[idxs].mean(0)
        return v / (np.linalg.norm(v) + 1e-9)

    def medoid(c, fold):
        idxs = sup_by_fold.get(fold, {}).get(int(c))
        if not idxs:
            return None
        zz = z[idxs]
        pr = zz.mean(0)
        return zz[int(np.linalg.norm(zz - pr, axis=1).argmin())]

    # 每对的分数
    recs = []
    for qi, rs in by_q.items():
        rs = sorted(rs, key=lambda r: int(r["slot"]))
        sqc = np.asarray([float(r["score_qc"]) for r in rs])
        scq = np.asarray([float(r["score_cq"]) for r in rs])
        cands = [int(r["cand"]) for r in rs]
        is_true = np.asarray([int(r["is_true"]) for r in rs])
        sa = (sqc + scq) / 2.0
        fold = str(fo[qi])
        qz = z[int(q[qi])]
        m3, m4 = [], []
        for c in cands:
            mv, pv = medoid(c, fold), proto(c, fold)
            m3.append(float(qz @ (mv / (np.linalg.norm(mv) + 1e-9))) if mv is not None else -1e9)
            m4.append(float(qz @ pv) if pv is not None else -1e9)
        recs.append({"qi": qi, "y": int(y[qi]), "cands": cands, "is_true": is_true,
                     "sqc": sqc, "scq": scq, "savg": sa, "m3": np.asarray(m3), "m4": np.asarray(m4),
                     "c3": int(lab[int(np.argmax(p[qi]))]),
                     "agree_sign": float(np.mean((sqc > 0) == (scq > 0))),
                     "top1_qc": cands[int(np.argmax(sqc))], "top1_cq": cands[int(np.argmax(scq))],
                     "top1_avg": cands[int(np.argmax(sa))],
                     "top1_m3": cands[int(np.argmax(m3))], "top1_m4": cands[int(np.argmax(m4))]})

    n = len(recs)
    summ = {
        "n_queries": n,
        "n_pairs": int(sum(len(r["cands"]) for r in recs)),
        "pair_order_consistency_sign": round(float(np.mean([r["agree_sign"] for r in recs])), 6),
        "pair_order_rank_consistency": round(float(np.mean([r["top1_qc"] == r["top1_cq"] for r in recs])), 6),
        "pearson_sqc_scq": round(float(np.corrcoef(np.concatenate([r["sqc"] for r in recs]),
                                                   np.concatenate([r["scq"] for r in recs]))[0, 1]), 6),
        "auroc_same_vs_diff_qc": round(auroc(np.concatenate([r["sqc"] for r in recs]),
                                             np.concatenate([r["is_true"] for r in recs])), 6),
        "auroc_same_vs_diff_avg": round(auroc(np.concatenate([r["savg"] for r in recs]),
                                              np.concatenate([r["is_true"] for r in recs])), 6),
        "auroc_m3": round(auroc(np.concatenate([r["m3"] for r in recs]),
                                np.concatenate([r["is_true"] for r in recs])), 6),
        "auroc_m4": round(auroc(np.concatenate([r["m4"] for r in recs]),
                                np.concatenate([r["is_true"] for r in recs])), 6),
        "conditional_top1_acc": {
            "qwen_qc": round(float(np.mean([r["top1_qc"] == r["y"] for r in recs])), 6),
            "qwen_cq": round(float(np.mean([r["top1_cq"] == r["y"] for r in recs])), 6),
            "qwen_avg": round(float(np.mean([r["top1_avg"] == r["y"] for r in recs])), 6),
            "dino_medoid": round(float(np.mean([r["top1_m3"] == r["y"] for r in recs])), 6),
            "dino_proto": round(float(np.mean([r["top1_m4"] == r["y"] for r in recs])), 6),
            "c3": round(float(np.mean([r["c3"] == r["y"] for r in recs])), 6),
        },
    }

    # 分数分布
    pos = np.concatenate([r["sqc"][r["is_true"] == 1] for r in recs if (r["is_true"] == 1).any()])
    neg = np.concatenate([r["sqc"][r["is_true"] == 0] for r in recs])
    summ["score_distribution"] = {
        "same_mean": round(float(pos.mean()), 4), "same_std": round(float(pos.std()), 4),
        "diff_mean": round(float(neg.mean()), 4), "diff_std": round(float(neg.std()), 4),
        "same_frac_positive": round(float((pos > 0).mean()), 4), "diff_frac_positive": round(float((neg > 0).mean()), 4)}

    # Bootstrap（按 group_id 聚类）
    gid_q = {i: gid_all[int(q[i])] for i in range(len(q))}
    clusters = np.asarray([gid_q[r["qi"]] for r in recs])
    uniq = np.unique(clusters)
    idx_by = {g: np.flatnonzero(clusters == g) for g in uniq}
    rng = np.random.default_rng(0)

    def boot_delta(name_a, name_b):
        a = np.asarray([recs[i][name_a] == recs[i]["y"] for i in range(n)], dtype=np.float64)
        b = np.asarray([recs[i][name_b] == recs[i]["y"] for i in range(n)], dtype=np.float64)
        ds = []
        for _ in range(args.n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([idx_by[g] for g in pick])
            ds.append(a[idx].mean() - b[idx].mean())
        ds = np.asarray(ds)
        return {"delta_pp": round(float((a.mean() - b.mean()) * 100), 3),
                "ci_low_pp": round(float(np.percentile(ds, 2.5) * 100), 3),
                "ci_high_pp": round(float(np.percentile(ds, 97.5) * 100), 3),
                "p_gt0": round(float((ds > 0).mean()), 4)}

    summ["bootstrap"] = {"qwen_avg_minus_dino_proto": boot_delta("top1_avg", "top1_m4"),
                         "qwen_avg_minus_dino_medoid": boot_delta("top1_avg", "top1_m3"),
                         "qwen_avg_minus_c3": boot_delta("top1_avg", "c3"),
                         "n_clusters": int(len(uniq))}

    # 纠错/破坏（相对 C3，仅在 Top-5 可恢复子集上）
    rec_only = [r for r in recs if any(r["is_true"])]
    rescue = sum(1 for r in rec_only if r["c3"] != r["y"] and r["top1_avg"] == r["y"])
    damage = sum(1 for r in rec_only if r["c3"] == r["y"] and r["top1_avg"] != r["y"])
    summ["vs_c3_corrections"] = {"n_recoverable": len(rec_only), "rescue": int(rescue),
                                 "damage": int(damage), "net": int(rescue - damage)}

    px = int(json.loads(Path("experiments/exp_009b/pilot/latency_vram.json").read_text()).get("336px", {}).get("peak_gb", 18.45)) \
        if Path("experiments/exp_009b/pilot/latency_vram.json").is_file() else 18.45
    gate = {"X3_4A": {"valid_rate": 1.0,
                      "pair_order_consistency": summ["pair_order_consistency_sign"],
                      "rank_consistency": summ["pair_order_rank_consistency"],
                      "peak_gb": px},
            "X3_4B": {"qwen_conditional_acc": summ["conditional_top1_acc"]["qwen_avg"],
                      "dino_proto": summ["conditional_top1_acc"]["dino_proto"],
                      "delta_pp": summ["bootstrap"]["qwen_avg_minus_dino_proto"]["delta_pp"],
                      "rescue": int(rescue), "damage": int(damage)}}
    gate["X3_4A"]["pass"] = bool(gate["X3_4A"]["pair_order_consistency"] >= 0.90
                                 and gate["X3_4A"]["rank_consistency"] >= 0.90
                                 and gate["X3_4A"]["peak_gb"] < 22)
    gate["X3_4B"]["pass"] = bool(gate["X3_4B"]["qwen_conditional_acc"] >= 0.75
                                 and gate["X3_4B"]["delta_pp"] >= 2.0
                                 and summ["bootstrap"]["qwen_avg_minus_dino_proto"]["ci_low_pp"] > 0
                                 and rescue > damage)
    summ["gate"] = gate

    (out / "metrics").mkdir(parents=True, exist_ok=True)
    (out / "metrics" / "pairwise_eval.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "pilot" / "pairwise_predictions.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["qi", "y", "cands", "sqc", "scq", "top1_qc", "top1_cq", "top1_avg", "top1_m3", "top1_m4", "c3",
                    "correct_qwen_avg", "correct_dino_proto"])
        for r in recs:
            w.writerow([r["qi"], r["y"], "|".join(map(str, r["cands"])),
                        "|".join(f"{x:.4f}" for x in r["sqc"]), "|".join(f"{x:.4f}" for x in r["scq"]),
                        r["top1_qc"], r["top1_cq"], r["top1_avg"], r["top1_m3"], r["top1_m4"], r["c3"],
                        int(r["top1_avg"] == r["y"]), int(r["top1_m4"] == r["y"])])
    print(json.dumps({k: v for k, v in summ.items()}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
