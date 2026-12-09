"""把 Stage 1 v2 的预测 npz 导出为**纯文本 JSON**（仓库红线：不提交 .npz/.npy 等二进制张量）。

产物 `stage1_v2_predictions.json` 含：
  labels(118) / y(9331) / fold / qsrc / qgrp / seeds{42,43,44}{E0,E1,E2} / probeB{42}
这样审阅方无需二进制文件即可独立复算全部指标与配对 bootstrap。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

E20 = Path(__file__).resolve().parent
OUT = E20 / "stage1_v2_predictions.json"
SEEDS = (42, 43, 44)


def main() -> int:
    payload: dict = {"meta": {"n": 9331, "n_classes": 118,
                              "note": "预测均为**真实类别 ID**（非 0..117 位置索引）；"
                                      "E1 = LoRA r8 + CE（λ=0）；E2 = LoRA r8 + CE + 1.0·L_CC",
                              "source": "stage1_v2.py --stage outer / probeB（GPU0, R08）"}}
    for s in SEEDS:
        p = E20 / f"stage1_v2_outer_seed{s}_preds.npz"
        if not p.exists():
            print(f"[warn] 缺 {p.name}，跳过 seed {s}")
            continue
        d = np.load(p, allow_pickle=True)
        if "seed_shared" not in payload:
            payload["seed_shared"] = {
                "labels": d["labels"].astype(int).tolist(),
                "y": d["y"].astype(int).tolist(),
                "fold": [str(x) for x in d["fold"]],
                "qsrc": [str(x) for x in d["qsrc"]],
                "qgrp": [str(x) for x in d["qgrp"]],
            }
        payload.setdefault("seeds", {})[str(s)] = {
            a: d[a].astype(int).tolist() for a in ("E0", "E1", "E2") if a in d.files
        }
        print(f"[ok] seed {s}: {[a for a in ('E0','E1','E2') if a in d.files]}")
    pb = E20 / "stage1_v2_probeB_seed42_preds.npz"
    if pb.exists():
        d = np.load(pb, allow_pickle=True)
        payload["probeB"] = {"42": d["probeB"].astype(int).tolist()}
        print("[ok] probeB seed 42")
    OUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
                   encoding="utf-8")
    print(f"written {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
