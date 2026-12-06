"""Route A 天花板（以 CV-A1 为基线）：难例路由最多能救回多少？

与 `routeA_ceiling.json`（以 C3 为基线）互补——本文件回答"相对 CV-A1，路由还有多少空间"。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
C3 = np.load(OUT / "c3_oof_predictions.npz", allow_pickle=True)
CV = np.load(OUT / "exp012_predictions.npz", allow_pickle=True)

p = C3["p"].astype(np.float32)
y = C3["y"].astype(np.int64)
labels = C3["labels"].astype(np.int64)
fold = np.asarray([str(x) for x in C3["fold"]])
margin = C3["margin"].astype(np.float32)
cv_pred = CV["A1"].astype(np.int64)          # CV-A1（macro_F1 0.794501 已核对）
n = len(y)

top5 = np.argsort(-p, axis=1)[:, :5]
top5_cls = labels[top5]
in_top5 = np.array([y[i] in set(top5_cls[i].tolist()) for i in range(n)])

cv_correct = cv_pred == y
cv_acc = float(cv_correct.mean())
cv_err = ~cv_correct
n_err = int(cv_err.sum())
recoverable = cv_err & in_top5               # CV-A1 错，但真类在 C3 Top-5 内

rows = []
for frac in (0.10, 0.15, 0.20, 0.30):
    thr = np.quantile(margin, frac)
    hard = margin <= thr
    easy = ~hard
    hard_err = int((hard & cv_err).sum())
    hard_rec = int((hard & recoverable).sum())
    ceil = float((cv_correct.sum() + hard_rec) / n)
    rows.append({
        "hard_fraction": frac,
        "n_hard": int(hard.sum()),
        "cv_a1_acc_easy": round(float(cv_correct[easy].mean()), 4),
        "cv_a1_acc_hard": round(float(cv_correct[hard].mean()), 4),
        "cv_a1_errors_in_hard": hard_err,
        "router_precision": round(hard_err / max(int(hard.sum()), 1), 4),
        "hard_recoverable": hard_rec,
        "ceiling_acc": round(ceil, 4),
        "gain_vs_cv_a1_pp": round((ceil - cv_acc) * 100, 2),
    })

payload = {
    "n": n,
    "cv_a1_top1": round(cv_acc, 4),
    "cv_a1_errors": n_err,
    "cv_a1_errors_recoverable_in_c3_top5": int(recoverable.sum()),
    "cv_a1_error_recoverable_rate": round(float(recoverable.sum() / max(n_err, 1)), 4),
    "absolute_ceiling_if_all_recoverable": round(float((cv_correct.sum() + recoverable.sum()) / n), 4),
    "hard_split": rows,
    "margin_source": "C3 margin (CV-A1 margin not persisted) — 代理指标",
    "per_fold": {f: {"n": int((fold == f).sum()),
                     "cv_a1": round(float(cv_correct[fold == f].mean()), 4),
                     "recoverable": int(recoverable[fold == f].sum())}
                 for f in sorted(set(fold.tolist()))},
}
(OUT / "routeA_ceiling_vs_cva1.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

print(f"CV-A1 acc = {payload['cv_a1_top1']}  errors = {n_err}")
print(f"其中真类仍在 C3 Top-5 内（可被重排救回）: {recoverable.sum()} "
      f"({payload['cv_a1_error_recoverable_rate']*100:.1f}% of errors)")
print(f"绝对上限（所有可救回都救回）= {payload['absolute_ceiling_if_all_recoverable']}")
print()
print(f"{'hard%':>6} {'n_hard':>7} {'easy acc':>9} {'hard acc':>9} {'router prec':>12} {'recov':>6} {'ceiling':>8} {'gain':>7}")
for r in rows:
    print(f"{int(r['hard_fraction']*100):>5}% {r['n_hard']:>7} {r['cv_a1_acc_easy']:>9} "
          f"{r['cv_a1_acc_hard']:>9} {r['router_precision']:>12} {r['hard_recoverable']:>6} "
          f"{r['ceiling_acc']:>8} {r['gain_vs_cv_a1_pp']:>+7}")
