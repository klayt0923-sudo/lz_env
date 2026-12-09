"""导出 118 个目标类的「类别 ID → 字符」映射（纯 CPU，仅读标签数组）。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

R = Path("/home/lhdx/data/LZ/repo")
OUT = Path("/home/lhdx/r08/exp020/class_names_118.json")

D = np.load(R / "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz",
            allow_pickle=True)
c3 = np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
y_img = D["y"].astype(np.int64)
char = np.asarray([str(c) for c in D["char"]])
labels = np.unique(c3["labels"].astype(np.int64))

names = {}
for c in labels.tolist():
    hit = np.flatnonzero(y_img == int(c))
    names[str(int(c))] = char[hit[0]] if len(hit) else "?"
OUT.write_text(json.dumps({"n": len(names), "names": names}, ensure_ascii=False, indent=1) + "\n",
               encoding="utf-8")
print(json.dumps(names, ensure_ascii=False))
print("written", OUT)
