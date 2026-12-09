"""把终审复算所需的 exp_019 参照量导出为**纯文本 JSON**（仓库不提交任何 .npz/.npy）。

动机：`stage1_v2_report.py` 需要 B0/B2 的池化预测与「真类是否在原 Top-5 候选池内」的掩码，
而这些此前只存在于未入库的 `exp_019/*.npz`。导出后，**任何人只凭仓库里的文本文件**
即可独立复算全部指标、配对 bootstrap 与池外救回统计。

产物 `exp019_reference.json`：
  labels(118) / y(9331) / fold / qsrc / qgrp / B0 / B2 / in_pool(0|1) / pool_top5_sizes
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

E20 = Path(__file__).resolve().parent
E19 = E20.parent / "exp_019_routed_visual_verifier"
OUT = E20 / "exp019_reference.json"


def main() -> int:
    d = np.load(E19 / "stage2_preds_final.npz", allow_pickle=True)
    y = d["y"].astype(np.int64)
    fold = np.asarray([str(f) for f in d["fold"]])
    b0 = d["B0"].astype(np.int64)
    b2 = d["B2"].astype(np.int64)
    labels = np.unique(y)

    # 来源 / group 取自 c3 OOF 文件（与 stage1_v2 使用同一份）
    c3 = np.load(E19.parent / "exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
    qsrc = np.asarray([str(s) for s in c3["source"]])
    qgrp = np.asarray([str(g) for g in c3["group_id"]])
    assert len(qsrc) == len(y) == len(fold)

    # 真类是否落在该外层折的 Top-5 候选池内（等价于 stage2_postmortem.py 的口径）
    POOL = np.load(E19 / "pool_only.npz", allow_pickle=True)["POOL"]
    in_pool = np.zeros(len(y), dtype=np.int64)
    sizes = []
    for oi, k in enumerate(["X", "G", "H", "L"]):
        for q in np.flatnonzero(fold == k):
            pg = POOL[oi, q][POOL[oi, q] >= 0]
            in_pool[q] = int(y[q] in set(pg.tolist()))
            sizes.append(int(len(pg)))

    payload = {
        "meta": {
            "n": int(len(y)), "n_classes": int(len(labels)),
            "note": "B0/B2 为 exp_019 协议匹配基线的 pooled 预测（真实类别 ID）；"
                    "in_pool = 真类是否在该外层折的 Top-5 候选池内（用于「池外救回」统计）",
            "b0_check": {"top1": round(float((b0 == y).mean()), 6)},
        },
        "labels": labels.astype(int).tolist(),
        "y": y.astype(int).tolist(),
        "fold": fold.tolist(),
        "qsrc": qsrc.tolist(),
        "qgrp": qgrp.tolist(),
        "B0": b0.astype(int).tolist(),
        "B2": b2.astype(int).tolist(),
        "in_pool": in_pool.tolist(),
        "pool_top5_sizes": {"min": int(min(sizes)), "max": int(max(sizes)),
                            "mean": round(float(np.mean(sizes)), 3)},
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
                   encoding="utf-8")
    print(f"written {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")
    print(f"B0 top1 = {payload['meta']['b0_check']['top1']} | Top-5 pool 大小 {payload['pool_top5_sizes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
