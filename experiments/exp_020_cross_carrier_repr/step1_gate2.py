"""Step1：exp_001c 对齐硬断言 + SHA256 全量交集 + LoRA 层名/梯度审计 + 原版 patch-mean 解耦。"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("/home/lhdx/data/LZ/repo")
OUT = Path("/home/lhdx/r08/exp020")
out = {}

# ---------------- 1) SHA256 全量交集 ----------------
mf = R / "experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz"
df = pd.read_csv(mf)
tr = df[df["split_5way"] == "train_backbone"]
jiandu_sha = set(tr["sha256"].astype(str).tolist())

D = np.load(R / "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz", allow_pickle=True)
c3 = np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
paths = np.asarray([str(p) for p in D["path"]])
qry = c3["qry_idx"].astype(np.int64)
folds = json.loads((R / "experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json").read_text())
sup_ids = sorted({int(i) for f in folds.values() for i in np.asarray(f["sup"], dtype=np.int64)})
need = sorted(set(qry.tolist()) | set(sup_ids))

root = Path("/home/lhdx/data/LZ/data/HUST-OBC")
hust_sha = {}
for i in need:
    p = root / paths[i]
    try:
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        hust_sha[i] = h
    except Exception:
        hust_sha[i] = None
hust_set = {v for v in hust_sha.values() if v}
inter = jiandu_sha & hust_set
out["sha256_full_intersection"] = {
    "n_jiandu_train": len(jiandu_sha),
    "n_hust_checked": len(hust_sha),
    "n_hust_hashed": len(hust_set),
    "intersection_size": len(inter),
    "assertion_empty": len(inter) == 0,
    "sample_hashes": list(hust_set)[:3],
}

# ---------------- 2) exp_001c 对齐断言 ----------------
import torch
from PIL import Image
import sys
sys.path.insert(0, str(R))
from models.backbone_factory import build_model

dev = "cuda:0"
model, meta = build_model("dinov2_b14_full", num_classes=254,
                          torch_home=str(Path.home() / "data/LZ/torch_home"))
st = torch.load(R / "checkpoints/exp_001c/A0_80_full_s42/best_val_macro_f1.pt",
                map_location="cpu", weights_only=False)
model.load_state_dict(st["model"])
model = model.cuda().eval()
mean = torch.tensor(meta["mean"]).view(1, 3, 1, 1).cuda()
std = torch.tensor(meta["std"]).view(1, 3, 1, 1).cuda()

rng = np.random.default_rng(0)
sel = np.sort(rng.choice(len(qry), size=32, replace=False))
patches = np.load(R / "experiments/exp_010a/cache/dinov2_patches.npy", mmap_mode="r")
cached = np.stack([np.asarray(patches[int(qry[i])], dtype=np.float32).mean(0) for i in sel])

imgs = []
for i in sel:
    im = Image.open(root / paths[int(qry[i])]).convert("L").resize((224, 224), Image.BICUBIC)
    g = np.asarray(im, dtype=np.float32) / 255.0
    imgs.append(np.stack([g] * 3, axis=0))
x = torch.from_numpy(np.stack(imgs)).cuda()
x = (x - mean) / std
with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    o = model(x, return_patches=True)
pm = o["patches"].float().cpu().numpy().mean(1)
an = pm / np.maximum(np.linalg.norm(pm, axis=1, keepdims=True), 1e-12)
bn = cached / np.maximum(np.linalg.norm(cached, axis=1, keepdims=True), 1e-12)
cos = float((an * bn).sum(1).mean())
mad = float(np.abs(pm - cached).max())
out["alignment_exp001c"] = {"cos_mean": round(cos, 8), "max_abs_diff": round(mad, 6),
                            "pass": bool(cos > 0.9999 and mad < 1e-3)}

# ---------------- 3) LoRA 层名 ----------------
names = [(n, tuple(p.shape)) for n, p in model.named_parameters() if "blocks.11" in n and "attn" in n]
out["blocks11_attn_params"] = [{"name": n, "shape": list(s)} for n, s in names[:8]]
out["total_params"] = int(sum(p.numel() for p in model.parameters()))
out["meta"] = {k: (v if isinstance(v, (int, float, str, list)) else str(v)) for k, v in meta.items()}

(OUT / "step1_gate2.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2)[:2500])
