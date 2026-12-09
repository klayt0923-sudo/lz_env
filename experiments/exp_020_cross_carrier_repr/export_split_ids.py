"""把 Stage 1 v2 的**外层四折划分 id**导出为纯文本 JSON（仓库不提交 .npz）。

产物 `stage1_v2_split_ids.json` 含每折的 `train`（正式训练用）与 `outer`（评测用）位置
索引（0..9330，对应 9,331 道 dev 查询的固定顺序）。这样任何后续审计（如 H 来源解剖、
Stage 2 规划）都能只凭仓库文本复算，无需远端 split 缓存。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

E20 = Path(__file__).resolve().parent
SRC = E20 / "cache_local" / "stage1_v2_split.npz"
OUT = E20 / "stage1_v2_split_ids.json"
SOURCES = ["X", "G", "H", "L"]


def main() -> int:
    assert SRC.exists(), f"缺 {SRC}（从远端 /home/lhdx/r08/exp020/cache/stage1_v2_split.npz 取回）"
    z = np.load(SRC, allow_pickle=True)
    payload = {
        "meta": {
            "n": int(len(z["qy"])),
            "note": "位置索引 0..9330，对应 dev 查询固定顺序（与 stage1_v2_predictions.json 的 y 同序）；"
                    "train = 3 个开发来源的合法 Train_Query（已排除 support group），outer = 该折留出来源全部查询",
            "checks": {},
        },
        "fold": [str(x) for x in z["fo"]],
        "outer": {},
    }
    for k in SOURCES:
        tr = z[f"outer_{k}_train"].astype(int).tolist()
        te = z[f"outer_{k}_outer"].astype(int).tolist()
        payload["outer"][k] = {"train": tr, "outer": te}
        payload["meta"]["checks"][k] = {
            "n_train": len(tr), "n_outer": len(te),
            "disjoint": bool(not (set(tr) & set(te))),
        }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
                   encoding="utf-8")
    print(f"written {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")
    print(json.dumps(payload["meta"]["checks"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
