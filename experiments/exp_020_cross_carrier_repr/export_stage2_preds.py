"""把 Stage 2 双口径预测导出为纯文本 JSON（仓库不提交 .npz）。

含：口径 A 五臂 × 3 种子；口径 B support 拟合（4 臂 × 3 种子 × Ridge/原型）；
口径 B 查询拟合（4 臂 × 3 种子 × Ridge）；C1-support 参照（Ridge/原型）。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

E20 = Path(__file__).resolve().parent
OUT = E20 / "stage2_predictions.json"
SEEDS = ("42", "43", "44")
ARMS = ("E0", "E1", "E2", "E2-SupCon", "E3")
CF_ARMS = ("E1", "E2", "E2-SupCon", "E3")


def main() -> int:
    ref = json.loads((E20 / "exp019_reference.json").read_text(encoding="utf-8"))
    payload = {"meta": {
        "n": len(ref["y"]), "n_classes": len(ref["labels"]),
        "note": "预测均为**真实类别 ID**；A=Train_Query-only 参数化头；"
                "B_support=768-d Patch-Mean + 5-shot support 拟合闭式头；"
                "B_query=同特征 + 训练查询拟合 Ridge（与 C1/B2 同拟合集）",
        "seeds": list(SEEDS), "arms": list(ARMS)},
        "shared": {"labels": ref["labels"], "y": ref["y"], "fold": ref["fold"],
                   "qsrc": ref["qsrc"], "qgrp": ref["qgrp"],
                   "B0": ref["B0"], "B2": ref["B2"], "in_pool": ref["in_pool"]},
        "A_parametric": {}, "B_support": {}, "B_query": {}, "C1_support": {}}

    for s in SEEDS:
        p = E20 / f"stage2_outer_seed{s}_preds.npz"
        if p.exists():
            d = np.load(p, allow_pickle=True)
            payload["A_parametric"][s] = {a: d[a].astype(int).tolist() for a in ARMS if a in d.files}
    for s in SEEDS:
        blk = {}
        for a in CF_ARMS:
            p = E20 / f"stage2_closedform_seed{s}_{a}_preds.npz"
            if p.exists():
                d = np.load(p, allow_pickle=True)
                blk[a] = {"ridge": d["ridge"].astype(int).tolist(),
                          "prototype": d["prototype"].astype(int).tolist()}
        if blk:
            payload["B_support"][s] = blk
    for s in SEEDS:
        blk = {}
        for a in CF_ARMS:
            p = E20 / f"stage2_bquery_seed{s}_{a}_preds.npz"
            if p.exists():
                d = np.load(p, allow_pickle=True)
                blk[a] = {"ridge": d["ridge"].astype(int).tolist()}
        if blk:
            payload["B_query"][s] = blk
    p = E20 / "stage2_c1support_preds.npz"
    if p.exists():
        d = np.load(p, allow_pickle=True)
        payload["C1_support"] = {"ridge": d["ridge"].astype(int).tolist(),
                                 "prototype": d["prototype"].astype(int).tolist()}

    OUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
                   encoding="utf-8")
    print(f"written {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")
    for k in ("A_parametric", "B_support", "B_query", "C1_support"):
        v = payload[k]
        print(f"  {k}: {list(v.keys()) if isinstance(v, dict) else type(v)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
