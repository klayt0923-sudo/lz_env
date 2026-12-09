import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("/home/lhdx/data/LZ/repo")
OUT = Path("/home/lhdx/r08/exp020")

mf = R / "experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz"
df = pd.read_csv(mf)
res = {"manifest_rows": int(len(df)), "columns": list(df.columns)}

res["split_5way_counts"] = {k: int(v) for k, v in df["split_5way"].value_counts().items()}
res["n_classes"] = int(df["class_id"].nunique())
res["sources"] = {k: int(v) for k, v in df["source_id"].value_counts().items()}

# 训练所用 split
tr = df[df["split_5way"] == "train_backbone"] if "train_backbone" in df["split_5way"].unique() else None
if tr is None:
    res["train_split_present"] = False
else:
    res["train_split_present"] = True
    res["train_rows"] = int(len(tr))
    res["train_classes"] = int(tr["class_id"].nunique())
    res["train_sources"] = {k: int(v) for k, v in tr["source_id"].value_counts().items()}

# 与 HUST-OBC 118 类是否重叠：用 class_name / unicode 比对
c3 = np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
D = np.load(R / "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz", allow_pickle=True)
hust_chars = None
try:
    hust_chars = set(str(c) for c in np.asarray([str(x) for x in D["char"]]))
except Exception:
    pass
res["hust_char_sample"] = sorted(list(hust_chars))[:10] if hust_chars else None

jiandu_names = set(df["class_name"].astype(str).unique())
if hust_chars:
    res["char_overlap"] = sorted(jiandu_names & hust_chars)
    res["n_char_overlap"] = len(jiandu_names & hust_chars)

# 路径前缀（判断语料）
res["rel_path_prefix"] = Counter([str(p).split("/")[0] for p in df["rel_path"].head(2000)]).most_common(5)

(OUT / "exp001c_manifest_audit.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=2)[:2600])
