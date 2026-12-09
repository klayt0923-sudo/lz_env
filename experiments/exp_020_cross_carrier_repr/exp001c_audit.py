import json
import os
from pathlib import Path

import numpy as np

R = Path("/home/lhdx/data/LZ/repo")
OUT = Path("/home/lhdx/r08/exp020")

# ---------- 1) exp_001c 训练清单 ----------
ck = R / "checkpoints/exp_001c/A0_80_full_s42/best_val_macro_f1.pt"
info = {"ckpt": str(ck), "exists": ck.exists()}
try:
    import torch
    st = torch.load(ck, map_location="cpu", weights_only=False)
    keys = list(st.keys()) if isinstance(st, dict) else []
    info["ckpt_keys"] = keys
    for k in ("epoch", "best_val_macro_f1", "args", "meta", "cfg", "config", "split", "train_ids",
              "val_ids", "classes", "labels"):
        if isinstance(st, dict) and k in st:
            v = st[k]
            info[k] = v if isinstance(v, (int, float, str, list, dict)) else str(type(v))
    if "args" in info and isinstance(info["args"], dict):
        info["args_subset"] = {kk: info["args"][kk] for kk in
                               ("data", "split", "train_split", "val_split", "arch", "epochs")
                               if kk in info["args"]}
except Exception as e:
    info["load_error"] = f"{type(e).__name__}: {e}"

# ---------- 2) 训练脚本/划分 ----------
cands = list((R / "scripts").glob("*exp001c*")) + list((R / "scripts").glob("train_*.py"))
info["train_scripts"] = [p.name for p in cands][:20]
split_files = list((R / "data").glob("*split*")) + list((R / "data").glob("*manifest*"))
info["split_files"] = [p.name for p in split_files][:20]

# ---------- 3) 重叠审计 ----------
c3 = np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
D = np.load(R / "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz", allow_pickle=True)
paths = np.asarray([str(p) for p in D["path"]])
src = np.asarray([str(s) for s in D["source"]])
grp = np.asarray([str(g) for g in D["group_id"]])
qry = c3["qry_idx"].astype(np.int64)
qsrc = src[qry]
audit = {
    "n_dev_queries": int(len(qry)),
    "dev_query_sources": {s: int((qsrc == s).sum()) for s in ("X", "G", "H", "L")},
    "dev_image_paths_sample": paths[qry[:3]].tolist(),
}
# exp_001c 用的是哪个数据根
info["likely_data_root"] = str(R / "data") + " (见 extract_hust_patches --data-root ~/data/LZ/data/HUST-OBC)"
# 5-shot 支持集
folds = json.loads((R / "experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json").read_text())
sup_ids = sorted({int(i) for f in folds.values() for i in np.asarray(f["sup"], dtype=np.int64)})
audit["n_support_images"] = len(sup_ids)
audit["support_sources"] = {s: int((src[sup_ids] == s).sum()) for s in ("X", "G", "H", "L")}
audit["support_group_count"] = len({grp[i] for i in sup_ids})
audit["dev_group_count"] = len(set(grp[qry].tolist()))
audit["overlap_support_vs_dev_groups"] = len({grp[i] for i in sup_ids} & set(grp[qry].tolist()))

# ---------- 4) SHA256 抽样 ----------
import hashlib
root = Path("/home/lhdx/data/LZ/data/HUST-OBC")
def sha(p):
    try:
        h = hashlib.sha256()
        h.update(Path(p).read_bytes())
        return h.hexdigest()[:16]
    except Exception:
        return None
audit["sha256_sample"] = {str(paths[qry[i]]): sha(root / paths[qry[i]]) for i in range(3)}

out = {"exp001c": info, "overlap_audit": audit}
(OUT / "exp001c_provenance_leakage_audit.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2)[:3000])
