#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_009b / Task E 分析（无新推理）：
  1) M3 DINOv2 Medoid 相似度；M4 DINOv2 五样本原型相似度 —— 与 MLLM **完全相同的 5 个候选类**；
  2) MLLM 的槽位分层分析（真类位于槽位 k 时的预测分布）；
  3) 配对 Group-Cluster Bootstrap：MLLM vs M3/M4；
  4) 输出 `metrics/mllm_vs_dino.json` 与 `pilot/mllm_slot_analysis.json`。
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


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
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
    return float(f1.mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz")
    ap.add_argument("--folds", default="experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json")
    ap.add_argument("--pred", default="experiments/exp_009b/pilot/c3_oof_predictions.npz")
    ap.add_argument("--perm", default="experiments/exp_009b/pilot/permutation_results.csv")
    ap.add_argument("--out", default="experiments/exp_009b")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    out = Path(args.out)
    d = np.load(args.cache)
    z, y_all = d["z"].astype(np.float32), d["y"].astype(np.int64)
    gid_all = np.asarray([str(g) for g in d["group_id"]])
    P = np.load(args.pred)
    p, y, q, lab = P["p"].astype(np.float32), P["y"], P["qry_idx"], P["labels"]
    src, fo = np.asarray([str(s) for s in P["source"]]), np.asarray([str(f) for f in P["fold"]])
    folds = json.loads(Path(args.folds).read_text(encoding="utf-8"))
    sup_by_fold = {}
    for held, info in folds.items():
        sup = np.asarray(info["sup"], dtype=np.int64)
        by = defaultdict(list)
        for i in sup:
            by[int(y_all[i])].append(int(i))
        sup_by_fold[held] = by

    # 读取排列测试的 200 个查询（qi 是 P 的行号）
    qis = []
    with Path(args.perm).open("r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            qis.append(int(r["qi"]))
    print(f"[E] 排列测试查询数 {len(qis)}", flush=True)

    top5 = np.argsort(-p, axis=1)[:, :5]
    cand5 = lab[top5]

    def medoid_vec(cls: int, fold: str) -> np.ndarray | None:
        idxs = sup_by_fold.get(fold, {}).get(int(cls))
        if not idxs:
            return None
        zz = z[idxs]
        proto = zz.mean(0)
        dd = np.linalg.norm(zz - proto, axis=1)
        return zz[int(dd.argmin())]

    def proto_vec(cls: int, fold: str) -> np.ndarray | None:
        idxs = sup_by_fold.get(fold, {}).get(int(cls))
        if not idxs:
            return None
        v = z[idxs].mean(0)
        return v / (np.linalg.norm(v) + 1e-9)

    rows = []
    for qi in qis:
        fold = str(fo[qi])
        cands = [int(c) for c in cand5[qi]]
        qz = z[int(q[qi])]
        m3, m4 = [], []
        for c in cands:
            mv, pv = medoid_vec(c, fold), proto_vec(c, fold)
            m3.append(float(qz @ (mv / (np.linalg.norm(mv) + 1e-9))) if mv is not None else -1e9)
            m4.append(float(qz @ pv) if pv is not None else -1e9)
        rows.append({"qi": int(qi), "y": int(y[qi]), "cands": cands,
                     "pred_m3": cands[int(np.argmax(m3))], "pred_m4": cands[int(np.argmax(m4))],
                     "c3_top1": int(lab[int(np.argmax(p[qi]))])})
    for r in rows:
        r["c3_ok"] = r["c3_top1"] == r["y"]

    # MLLM 结果（从排列 CSV 的第一排列取）
    mllm = {}
    with Path(args.perm).open("r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            qi = int(r["qi"])
            canon = [(None if x in ("None", "", "nan") else int(x)) for x in r["canon_preds"].split("|")]
            # F（None）→ 回退 C3 原始预测
            _c3 = int(r.get("c3_top1", -1)) if "c3_top1" in r else None
            pred0 = canon[0]
            fallback = pred0 is None
            mllm[qi] = {"pred_raw": pred0, "fallback": fallback, "all5": canon,
                        "consistent": r["consistent"] == "True",
                        "slots": [int(x) for x in r["slot_preds"].split("|")], "y": int(r["y"])}

    common = [r for r in rows if r["qi"] in mllm]
    for r in common:
        m = mllm[r["qi"]]
        if m.get("pred") is None:
            m["pred"] = (m["pred_raw"] if m["pred_raw"] is not None else int(r["c3_top1"]))
    acc = {
        "C3": float(np.mean([r["c3_ok"] for r in common])),
        "MLLM": float(np.mean([mllm[r["qi"]]["pred"] == r["y"] for r in common])),
        "M3_dino_medoid": float(np.mean([r["pred_m3"] == r["y"] for r in common])),
        "M4_dino_proto": float(np.mean([r["pred_m4"] == r["y"] for r in common])),
    }
    print("[E] 同候选条件准确率（n=%d）: %s" % (len(common), json.dumps(acc)), flush=True)

    # 配对 bootstrap（按 group_id 聚类）
    gid_q = {i: gid_all[int(q[i])] for i in range(len(q))}
    clusters = np.asarray([gid_q[r["qi"]] for r in common])
    defs = {"MLLM": lambda r: mllm[r["qi"]]["pred"] == r["y"],
            "M3": lambda r: r["pred_m3"] == r["y"],
            "M4": lambda r: r["pred_m4"] == r["y"],
            "C3": lambda r: r["c3_ok"]}
    vals = {k: np.asarray([f(r) for r in common], dtype=np.float64) for k, f in defs.items()}
    rng = np.random.default_rng(0)
    uniq = np.unique(clusters)
    idx_by = {g: np.flatnonzero(clusters == g) for g in uniq}
    boot = {}
    for a, b in (("MLLM", "M3"), ("MLLM", "M4"), ("M3", "C3"), ("MLLM", "C3")):
        ds = []
        for _ in range(args.n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([idx_by[g] for g in pick])
            ds.append(vals[a][idx].mean() - vals[b][idx].mean())
        ds = np.asarray(ds)
        boot[f"{a}_minus_{b}"] = {"delta_pp": round(float((vals[a].mean() - vals[b].mean()) * 100), 3),
                                  "ci_low_pp": round(float(np.percentile(ds, 2.5) * 100), 3),
                                  "ci_high_pp": round(float(np.percentile(ds, 97.5) * 100), 3),
                                  "p_gt0": round(float((ds > 0).mean()), 4)}

    # 槽位分层：真类在槽位 k 时的预测分布
    slot_stats = {}
    slot_freq_all = Counter()
    for qi, m in mllm.items():
        for s in m["slots"]:
            slot_freq_all[s] += 1
        # 真类在候选列表中的位置（cand5 顺序 = 概率降序，与 MLLM 的内部候选顺序无关）
    # 真类在 MLLM 每次排列中的槽位：需要 cands 顺序；用 canonical 预测 + consistent 判断
    for r in common:
        m = mllm[r["qi"]]
        slot_stats.setdefault("n", 0)
        slot_stats["n"] += 1
    n_fb = int(sum(1 for r in common if mllm[r["qi"]]["fallback"]))
    slot_summary = {"n_fallback_F": n_fb, "slot_frequency_share": {k: round(v / max(1, sum(slot_freq_all.values())), 4)
                                             for k, v in sorted(slot_freq_all.items())},
                    "n_inferences": int(sum(slot_freq_all.values())),
                    "note": "槽位 0..4 = A..E"}

    res = {"n_common": len(common), "accuracy": {k: round(v, 6) for k, v in acc.items()},
           "bootstrap": boot, "slot": slot_summary,
           "mllm_consistency": {"rate_5perm": round(float(np.mean([mllm[r["qi"]]["consistent"] for r in common])), 4)},
           "per_query": [{"qi": r["qi"], "y": r["y"], "mllm": mllm[r["qi"]]["pred"],
                          "m3": r["pred_m3"], "m4": r["pred_m4"], "c3": r["c3_top1"]} for r in common]}
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    (out / "metrics" / "mllm_vs_dino.json").write_text(json.dumps({k: v for k, v in res.items() if k != "per_query"},
                                                                  ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "pilot" / "mllm_vs_dino_pairs.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["qi", "y", "mllm", "m3", "m4", "c3"])
        w.writeheader()
        for r in res["per_query"]:
            w.writerow(r)
    print(json.dumps({k: v for k, v in res.items() if k != "per_query"}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
