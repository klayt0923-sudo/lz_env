"""P0 核实：B7 Oracle 候选池到底是 Top-5 还是 Top-8？顺序是否与 CV-A1 一致？"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
P = np.load(D / "pool_only.npz", allow_pickle=True)
POOL = P["POOL"]
PRED = np.load(D / "stage2_preds_final.npz", allow_pickle=True)
y = PRED["y"].astype(np.int64)
fold = np.asarray([str(f) for f in PRED["fold"]])
SOURCES = ["X", "G", "H", "L"]

# 每条查询的有效候选数量（每外层折一套）
counts = np.zeros((4, len(y)), dtype=np.int64)
for oi in range(4):
    counts[oi] = (POOL[oi] >= 0).sum(1)

# 只有被真正评估的那一折的计数才有意义
sel = np.zeros(len(y), dtype=np.int64)
for oi, k in enumerate(SOURCES):
    sel[fold == k] = counts[oi][fold == k]

uniq, cnt = np.unique(sel, return_counts=True)
dist = {int(u): int(c) for u, c in zip(uniq, cnt)}

# 候选是否互不相同、是否有重复
dup = 0
for oi in range(4):
    m = fold == SOURCES[oi]
    sub = POOL[oi][m]
    for row in sub:
        v = row[row >= 0]
        if len(v) != len(set(v.tolist())):
            dup += 1

# 与历史 CV-A1 候选（C3 Top-5）的重合度
c3 = np.load(D.parent / "exp_018_routed_lora" / "c3_oof_predictions.npz", allow_pickle=True)
labels = c3["labels"].astype(np.int64)
top5_hist = labels[np.argsort(-c3["p"].astype(np.float32), axis=1)[:, :5]]
overlap = []
for oi, k in enumerate(SOURCES):
    m = np.flatnonzero(fold == k)
    for q in m:
        v = POOL[oi, q][POOL[oi, q] >= 0]
        overlap.append(len(set(v.tolist()) & set(top5_hist[q].tolist())))
overlap = np.array(overlap)

out = {
    "question": "B7 Oracle 用的是 Top-5 还是 Top-8？",
    "answer": "Top-5（每条查询恰好 5 个有效候选，其余槽位为 -1）",
    "valid_candidate_count_distribution": dist,
    "max_candidates": int(sel.max()),
    "min_candidates": int(sel.min()),
    "mean_candidates": round(float(sel.mean()), 4),
    "duplicate_rows": dup,
    "overlap_with_historical_c3_top5": {
        "mean": round(float(overlap.mean()), 4),
        "hist": {str(int(k)): int(v) for k, v in zip(*np.unique(overlap, return_counts=True))},
    },
    "caveat": ("stage2_postmortem.py 里 pool_of() 取的是「所有非负槽」，"
               "但因为 POOL 只填了前 5 槽、其余为 -1，所以实际就是 Top-5"),
    "oracle_recompute": None,
}

# 重算 Top-5 Oracle（严格只取前 5）
IN5 = np.zeros(len(y), dtype=bool)
for oi, k in enumerate(SOURCES):
    m = np.flatnonzero(fold == k)
    for q in m:
        v = POOL[oi, q, :5]
        IN5[q] = y[q] in set(v[v >= 0].tolist())
prev = json.loads((D / "stage2_postmortem.json").read_text(encoding="utf-8"))
out["oracle_recompute"] = {
    "top5_oracle_top1": round(float(IN5.mean()), 6),
    "previously_reported": prev["B7_oracle_fix"]["top1"],
    "consistent": bool(abs(float(IN5.mean()) - prev["B7_oracle_fix"]["top1"]) < 1e-6),
    "per_fold": {k: round(float(IN5[fold == k].mean()), 6) for k in SOURCES},
}
(D / "P0_b7_pool_verification.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                                encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))
