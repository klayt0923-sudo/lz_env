"""Stage 2 收尾核查（纯 CPU）：B7 Oracle 修正 + B0/B2 错题解剖。"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
PRED = np.load(D / "stage2_preds_final.npz", allow_pickle=True)
POOLF = np.load(D / "pool_only.npz", allow_pickle=True)
RES = json.loads((D / "stage2_results_final.json").read_text(encoding="utf-8"))

y = PRED["y"].astype(np.int64)
fold = np.asarray([str(f) for f in PRED["fold"]])
B0 = PRED["B0"].astype(np.int64)
B2 = PRED["B2"].astype(np.int64)
B5 = PRED["B5"].astype(np.int64)
POOL = POOLF["POOL"]            # (4, n, 8) 每外层折一套
SOURCES = ["X", "G", "H", "L"]
n = len(y)

# 每个外层折的 pool：查表
def pool_of(q, oi):
    return POOL[oi, q][POOL[oi, q] >= 0]

IN_POOL = np.zeros(n, dtype=bool)
for oi, k in enumerate(SOURCES):
    m = fold == k
    idx = np.flatnonzero(m)
    for q in idx:
        IN_POOL[q] = y[q] in set(pool_of(q, oi).tolist())

CLASSES = np.unique(y)
CNT = Counter(y.tolist())
TAIL = {c for c, k in CNT.items() if k <= 49}


def macro_f1(pred, true, classes, subset=None):
    idx = {int(c): i for i, c in enumerate(classes.tolist())}
    pi = np.array([idx.get(int(p), -1) for p in pred])
    yi = np.array([idx.get(int(t), -1) for t in true])
    L = len(classes)
    cm = np.zeros((L, L), np.int64)
    ok = (pi >= 0) & (yi >= 0)
    np.add.at(cm, (yi[ok], pi[ok]), 1)
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    den = 2 * tp + fp + fn
    valid = den > 0
    if subset is not None:
        sidx = [idx[c] for c in subset if c in idx]
        valid = np.zeros(L, bool)
        valid[sidx] = True
        valid &= den > 0
    return float(np.where(valid, 2 * tp / np.maximum(den, 1e-12), 0.0)[valid].mean())


# ---------------- ① B7 Oracle 修正 ----------------
B7 = np.where(IN_POOL, y, B0)          # 池内有真类→直接选对；否则退回 B0
b7 = {"definition": "pred = y if 真类在 Top-5 候选池内 else B0 预测",
      "top1": round(float((B7 == y).mean()), 6),
      "macro_f1": round(macro_f1(B7, y, CLASSES), 6),
      "tail_f1": round(macro_f1(B7, y, CLASSES, TAIL), 6),
      "pool_coverage_top5_recall": round(float(IN_POOL.mean()), 6),
      "per_fold": {}}
for k in SOURCES:
    m = fold == k
    b7["per_fold"][k] = {"n": int(m.sum()),
                         "oracle_top1": round(float(IN_POOL[m].mean()), 6),
                         "oracle_macro_f1": round(macro_f1(B7[m], y[m], CLASSES), 6),
                         "b0_top1": round(float((B0[m] == y[m]).mean()), 6),
                         "b5_top1": round(float((B5[m] == y[m]).mean()), 6)}
b7["note"] = ("原实现 b7 = cand[argmax(s_A1)] 与 B0 完全等价（未使用候选池真值），"
              "故回执中 B7=B0 是代码笔误；此处按真实 Oracle 重算")

# ---------------- ② B0/B2 错题解剖 ----------------
def anatomy(pred, name):
    err = pred != y
    e = int(err.sum())
    in_p = int((err & IN_POOL).sum())
    out_p = int((err & ~IN_POOL).sum())
    by_fold = {}
    for k in SOURCES:
        m = fold == k
        ek = err & m
        by_fold[k] = {"n": int(m.sum()), "errors": int(ek.sum()),
                      "err_rate": round(float(ek.sum() / max(int(m.sum()), 1)), 4),
                      "in_pool": int((ek & IN_POOL).sum()),
                      "out_pool": int((ek & ~IN_POOL).sum())}
    tail_mask = np.array([int(t) in TAIL for t in y])
    return {"arm": name, "n": n, "errors": e, "err_rate": round(e / n, 4),
            "in_pool": in_p, "in_pool_rate": round(in_p / max(e, 1), 4),
            "out_pool": out_p, "out_pool_rate": round(out_p / max(e, 1), 4),
            "by_fold": by_fold,
            "tail_class": {"n": int(tail_mask.sum()),
                           "errors": int((err & tail_mask).sum()),
                           "err_rate": round(float((err & tail_mask).sum() / max(int(tail_mask.sum()), 1)), 4)},
            "head_class": {"n": int((~tail_mask).sum()),
                           "errors": int((err & ~tail_mask).sum()),
                           "err_rate": round(float((err & ~tail_mask).sum() / max(int((~tail_mask).sum()), 1)), 4)},
            "top_confusions": [
                {"true": int(t), "pred": int(p), "n": c}
                for (t, p), c in Counter(zip(y[err].tolist(), pred[err].tolist())).most_common(10)]}


out = {"B7_oracle_fix": b7, "B0": anatomy(B0, "B0_protocol_CV_A1"), "B2": anatomy(B2, "B2_protocol_C3")}
(D / "stage2_postmortem.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

print("=== B7 Oracle（修正后） ===")
print(f"  Top-1 {b7['top1']:.4f}  Macro-F1 {b7['macro_f1']:.4f}  Tail-F1 {b7['tail_f1']:.4f}  "
      f"池覆盖 {b7['pool_coverage_top5_recall']:.4f}")
for k, v in b7["per_fold"].items():
    print(f"  {k}: oracle_top1={v['oracle_top1']:.4f} b0={v['b0_top1']:.4f} b5={v['b5_top1']:.4f}")
print()
for a in ("B0", "B2"):
    d = out[a]
    print(f"=== {a}: {d['errors']} 错题（{d['err_rate']:.2%}）")
    print(f"  真类在池内 {d['in_pool']} ({d['in_pool_rate']:.1%}) | 池外 {d['out_pool']} ({d['out_pool_rate']:.1%})")
    print(f"  长尾类错 {d['tail_class']['errors']}/{d['tail_class']['n']} ({d['tail_class']['err_rate']:.1%})"
          f" | 高频类错 {d['head_class']['errors']}/{d['head_class']['n']} ({d['head_class']['err_rate']:.1%})")
    for k in SOURCES:
        f = d["by_fold"][k]
        print(f"  {k}: n={f['n']} err={f['errors']} ({f['err_rate']:.1%}) 池内={f['in_pool']} 池外={f['out_pool']}")
