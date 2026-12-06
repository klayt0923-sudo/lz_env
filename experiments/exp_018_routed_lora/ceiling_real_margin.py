"""用**真实 CV-A1 margin** 重算路由天花板（替换之前的 C3-margin 代理）。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
D = np.load(OUT / "cva1_margin.npz", allow_pickle=True)
scores, pred, margin, y = D["scores"], D["pred"], D["margin"], D["y"]
fold, top5, c3_top1, labels = D["fold"], D["top5"], D["c3_top1"], D["labels"]
n = len(y)

correct = pred == y
acc = float(correct.mean())
err = ~correct
n_err = int(err.sum())
in_top5 = np.array([y[i] in set(top5[i].tolist()) for i in range(n)])
recoverable = err & in_top5
abs_ceiling = float((correct.sum() + recoverable.sum()) / n)

rows = []
for frac in (0.10, 0.15, 0.20, 0.30):
    thr = float(np.quantile(margin, frac))          # margin 越小越难
    hard = margin <= thr
    easy = ~hard
    hard_err = int((hard & err).sum())
    hard_rec = int((hard & recoverable).sum())
    ceil = float((correct.sum() + hard_rec) / n)
    rows.append({
        "hard_fraction": frac,
        "margin_threshold": round(thr, 6),
        "n_hard": int(hard.sum()),
        "easy_top1_acc": round(float(correct[easy].mean()), 4),
        "hard_top1_acc": round(float(correct[hard].mean()), 4),
        "hard_top5_recall": round(float(in_top5[hard].mean()), 4),
        "router_precision": round(hard_err / max(int(hard.sum()), 1), 4),
        "cv_a1_errors_in_hard": hard_err,
        "hard_recoverable": hard_rec,
        "ceiling_acc": round(ceil, 4),
        "gain_vs_cv_a1_pp": round((ceil - acc) * 100, 2),
    })

payload = {
    "margin_source": "REAL CV-A1 Top1-Top2 margin (MLP logit diff, per-fold refit, seed42)",
    "n": n,
    "cv_a1_top1": round(acc, 4),
    "cv_a1_errors": n_err,
    "errors_recoverable_in_top5": int(recoverable.sum()),
    "error_recoverable_rate": round(float(recoverable.sum() / max(n_err, 1)), 4),
    "absolute_ceiling": round(abs_ceiling, 4),
    "hard_split": rows,
    "per_fold": {f: {"n": int((fold == f).sum()),
                     "cv_a1": round(float(correct[fold == f].mean()), 4),
                     "recoverable": int(recoverable[fold == f].sum()),
                     "margin_p20": round(float(np.quantile(margin[fold == f], 0.20)), 4)}
                 for f in sorted(set(fold.tolist()))},
    "recommended_threshold": None,
}
best = max(rows, key=lambda r: r["gain_vs_cv_a1_pp"])
payload["recommended_threshold"] = {
    "hard_fraction": best["hard_fraction"],
    "margin_threshold": best["margin_threshold"],
    "ceiling_acc": best["ceiling_acc"],
    "note": "取增益最大的档；若考虑训练成本，20% 与 30% 之间按样本量取舍",
}
(OUT / "routeA_ceiling_real_margin.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

print(f"CV-A1 acc={payload['cv_a1_top1']}  errors={n_err}  recoverable={recoverable.sum()} "
      f"({payload['error_recoverable_rate']*100:.1f}%)  abs ceiling={payload['absolute_ceiling']}")
print()
print(f"{'hard%':>6} {'thr':>9} {'n_hard':>7} {'easy':>7} {'hard':>7} {'R@5':>7} {'prec':>7} {'recov':>6} {'ceiling':>8} {'gain':>7}")
for r in rows:
    print(f"{int(r['hard_fraction']*100):>5}% {r['margin_threshold']:>9.3f} {r['n_hard']:>7} "
          f"{r['easy_top1_acc']:>7} {r['hard_top1_acc']:>7} {r['hard_top5_recall']:>7} "
          f"{r['router_precision']:>7} {r['hard_recoverable']:>6} {r['ceiling_acc']:>8} "
          f"{r['gain_vs_cv_a1_pp']:>+7}")
print()
print("per-fold:", json.dumps(payload["per_fold"], ensure_ascii=False))
