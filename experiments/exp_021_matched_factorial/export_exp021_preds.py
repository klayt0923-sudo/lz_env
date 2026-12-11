"""把 EXP021 六臂 × 3 种子预测导出为纯文本 JSON（仓库不提交 .npz）。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

E21 = Path(__file__).resolve().parent
OUT = E21 / "exp021_predictions.json"
SEEDS = ("42", "43", "44")
ARMS = ("E1-DualCE", "E2", "E2-SupCon", "E3-noContrast", "E3", "E3-SupCon")


def main() -> int:
    ref = json.loads((E21.parent / "exp_020_cross_carrier_repr" /
                      "exp019_reference.json").read_text(encoding="utf-8"))
    payload = {"meta": {
        "n": len(ref["y"]), "n_classes": len(ref["labels"]),
        "note": "6 臂 × 3 种子的**真实类别 ID** 预测；2×3 因子（主损失 CE/BS × 辅助 CE/L_CC/L_SupCon），"
                "λ=1.0，τ 逐臂内层独立选择",
        "seeds": list(SEEDS), "arms": list(ARMS)},
        "shared": {"labels": ref["labels"], "y": ref["y"], "fold": ref["fold"],
                   "qsrc": ref["qsrc"], "qgrp": ref["qgrp"],
                   "B0": ref["B0"], "B2": ref["B2"], "in_pool": ref["in_pool"]},
        "arms": {}}
    for s in SEEDS:
        p = E21 / f"exp021_outer_seed{s}_preds.npz"
        if not p.exists():
            print(f"[warn] 缺 {p.name}")
            continue
        d = np.load(p, allow_pickle=True)
        payload["arms"][s] = {a: d[a].astype(int).tolist() for a in ARMS if a in d.files}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
                   encoding="utf-8")
    print(f"written {OUT} ({OUT.stat().st_size / 1024:.0f} KB); seeds={list(payload['arms'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
