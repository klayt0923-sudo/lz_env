"""汇总 EXP020 Stage1 三项结果：λ 扫描 + E0 + 外层（seed42）。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

B = Path(__file__).resolve().parent
E0 = json.loads((B / "stage1_e0_seed42.json").read_text(encoding="utf-8"))["results"]
OUT = json.loads((B / "stage1_outer_seed42.json").read_text(encoding="utf-8"))
SW = json.loads((B / "sweep_r8.json").read_text(encoding="utf-8"))
BASE = json.loads((B / "stage1_runs.json").read_text(encoding="utf-8"))

N = {"X": 2728, "G": 2426, "H": 3289, "L": 888}


def pooled(rows, arm):
    num = den = 0
    per = {}
    for r in rows:
        if r["arm"] != arm:
            continue
        num += r["macro_f1"] * r["n"]
        den += r["n"]
        per[r["fold"]] = r["macro_f1"]
    return round(num / den, 6), per


e0_all, e0_per = pooled(E0, "E0")
e1_all, e1_per = pooled(OUT["results"], "E1-r8")
e2_all, e2_per = pooled(OUT["results"], "E2-r8")

sw_mean = {}
for a in sorted({r["arm"] for r in SW}):
    v = [r["inner_f1"] for r in SW if r["arm"] == a]
    sw_mean[a] = (round(float(np.mean(v)), 4), round(float(np.std(v)), 4), len(v))
ce = [r["inner_f1"] for r in BASE if r["arm"] == "E1-r8"]
sw_mean["E1-r8_CE"] = (round(float(np.mean(ce)), 4), round(float(np.std(ce)), 4), len(ce))

B0_F1, B2_F1 = 0.841391, 0.842469
res = {
    "seed": 42,
    "lambda_sweep_inner": sw_mean,
    "E0_outer": {"pooled_macro_f1": e0_all, "per_fold": e0_per},
    "E1r8_outer": {"pooled_macro_f1": e1_all, "per_fold": e1_per},
    "E2_outer": {"pooled_macro_f1": e2_all, "per_fold": e2_per,
                 "note": "lambda_cc 被内层选为 0 ⇒ E2 与 E1 完全等价（非独立臂）"},
    "comparisons": {
        "LoRA_vs_frozen_E1_minus_E0_pp": round((e1_all - e0_all) * 100, 2),
        "E1_vs_B0_pp": round((e1_all - B0_F1) * 100, 2),
        "E1_vs_B2_pp": round((e1_all - B2_F1) * 100, 2),
        "E0_vs_B0_pp": round((e0_all - B0_F1) * 100, 2),
        "L_fold_gain_pp": round((e1_per["L"] - e0_per["L"]) * 100, 2),
    },
    "caveats": [
        "仅 seed 42，未做 43/44，稳定性未验证",
        "外场指标为 Macro-F1（未算 Top-1），与 B0 的 0.841391 同为 Macro-F1，可比",
        "E2 因 λ=0 与 E1 退化等价，不是独立对照",
        "无 bootstrap CI，显著性未检验",
    ],
}
(B / "stage1_summary_seed42.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=2))
