"""Step① 收口门控：pHash(DCT 64bit) + 未读图核查 + C0/C1（内层选 Ridge alpha）。"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("/home/lhdx/data/LZ/repo")
OUT = Path("/home/lhdx/r08/exp020")
res = {}

mf = R / "experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz"
df = pd.read_csv(mf)
tr = df[df["split_5way"] == "train_backbone"]
D = np.load(R / "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz", allow_pickle=True)
c3 = np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
paths = np.asarray([str(p) for p in D["path"]])
qry = c3["qry_idx"].astype(np.int64)
fold = np.asarray([str(x) for x in c3["fold"]])
labels = c3["labels"].astype(np.int64)
qy = D["y"].astype(np.int64)[qry]
folds = json.loads((R / "experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json").read_text())
sup_ids = sorted({int(i) for f in folds.values() for i in np.asarray(f["sup"], dtype=np.int64)})
root = Path("/home/lhdx/data/LZ/data/HUST-OBC")
SOURCES = ["X", "G", "H", "L"]

# ---------- 1a) 6 张未读图 ----------
allsm = set(qry.tolist()) | set(sup_ids)
unread = [paths[i] for i in sorted(allsm) if not (root / paths[i]).exists()]
res["unread_images"] = {"n": len(unread), "paths": unread[:10],
                        "in_dev_query": sum(1 for p in unread if p in set(paths[qry].tolist())),
                        "in_support": sum(1 for p in unread if p in set(paths[sup_ids].tolist()))}

# ---------- 1b) pHash (DCT 8x8, 64bit) ----------
from PIL import Image
from scipy.fftpack import dct


def phash64(p):
    im = Image.open(p).convert("L").resize((32, 32), Image.BICUBIC)
    a = np.asarray(im, dtype=np.float32)
    d = dct(dct(a, axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8]
    med = np.median(d.flatten()[1:])
    return int("".join("1" if v > med else "0" for v in d.flatten()), 2)


jph = set()
for v in tr["phash"].astype(str).tolist():
    try:
        jph.add(int(v, 16) if v.startswith(("0x",)) else hash(v) & 0)
    except Exception:
        pass
# Jiandu 侧用 manifest 现成 phash（imagehash 生成，格式为 hex 16 位）
def hex2bits(h):
    try:
        return int(str(h), 16)
    except Exception:
        return None

jset = set()
for h in tr["phash"].astype(str).tolist():
    b = hex2bits(h)
    if b is not None:
        jset.add(b)

def ham(a, b):
    return bin(a ^ b).count("1")

hits0, hits5 = [], []
checked = 0
for i in sorted(allsm):
    p = root / paths[i]
    if not p.exists():
        continue
    try:
        h = phash64(p)
    except Exception:
        continue
    checked += 1
    best = 64
    for j in jset:
        d = ham(h, j)
        if d < best:
            best = d
            if best <= 5:
                break
    if best == 0:
        hits0.append(paths[i])
    if best <= 5:
        hits5.append({"path": paths[i], "min_hamming": int(best)})
res["phash_audit"] = {"n_jiandu_phash": len(jset), "n_hust_checked": checked,
                      "dist0_hits": len(hits0), "dist_le5_hits": len(hits5),
                      "dist0_sample": hits0[:10], "dist5_sample": hits5[:10],
                      "method": "DCT 8x8 64-bit pHash（HUST 侧现算；Jiandu 侧用 manifest 的 phash 转 int）"}

# ---------- 3) C0 / C1：内层选 alpha ----------
patches = np.load(R / "experiments/exp_010a/cache/dinov2_patches.npy", mmap_mode="r")
Z1 = np.stack([np.asarray(patches[int(q)], dtype=np.float32).mean(0) for q in qry])
Z1 /= np.maximum(np.linalg.norm(Z1, axis=1, keepdims=True), 1e-9)

import torch
import timm
cfg = dict(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
m = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True, num_classes=0,
                      img_size=224, dynamic_img_size=True).cuda().eval()
npre = int(m.num_prefix_tokens)
feats = []
with torch.no_grad():
    for s in range(0, len(qry), 64):
        idx = qry[s:s + 64]
        arr = np.stack([np.asarray(Image.open(root / paths[int(i)]).convert("L")
                                   .resize((224, 224), Image.BICUBIC), dtype=np.uint8) for i in idx])
        x = torch.from_numpy(arr).float().div_(255.0)[:, None].repeat(1, 3, 1, 1).cuda()
        mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1).cuda()
        std = torch.tensor(cfg["std"]).view(1, 3, 1, 1).cuda()
        f = m.forward_features((x - mean) / std)
        feats.append(f[:, npre:].mean(1).float().cpu().numpy())
Z0 = np.concatenate(feats)
Z0 /= np.maximum(np.linalg.norm(Z0, axis=1, keepdims=True), 1e-9)

lab2i = {int(c): i for i, c in enumerate(labels.tolist())}
yi = np.array([lab2i[int(c)] for c in qy])
ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def ridge_cv(Z, tag):
    pred = np.zeros(len(qry), dtype=np.int64)
    chosen = {}
    for k in SOURCES:
        dev = [s for s in SOURCES if s != k]
        # 内层选 alpha
        best, best_a = -1, ALPHAS[0]
        for a in ALPHAS:
            num = den = 0
            for vf in dev:
                trm = np.isin(fold, [s for s in dev if s != vf])
                vam = fold == vf
                Xtr, Ytr = Z[trm], yi[trm]
                Y = np.zeros((len(Xtr), len(labels)), dtype=np.float32)
                Y[np.arange(len(Xtr)), Ytr] = 1.0
                W = np.linalg.solve(Xtr.T @ Xtr + a * np.eye(Z.shape[1], dtype=np.float32), Xtr.T @ Y)
                p = (Z[vam] @ W).argmax(1)
                num += int((p == yi[vam]).sum())
                den += int(vam.sum())
            if num / max(den, 1) > best:
                best, best_a = num / max(den, 1), a
        chosen[k] = best_a
        trm = np.isin(fold, dev)
        te = fold == k
        Xtr, Ytr = Z[trm], yi[trm]
        Y = np.zeros((len(Xtr), len(labels)), dtype=np.float32)
        Y[np.arange(len(Xtr)), Ytr] = 1.0
        W = np.linalg.solve(Xtr.T @ Xtr + best_a * np.eye(Z.shape[1], dtype=np.float32), Xtr.T @ Y)
        pred[te] = (Z[te] @ W).argmax(1)
    top1 = float((pred == yi).mean())
    L = len(labels)
    cm = np.zeros((L, L), np.int64)
    np.add.at(cm, (yi, pred), 1)
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    den2 = 2 * tp + fp + fn
    v = den2 > 0
    f1 = np.where(v, 2 * tp / np.maximum(den2, 1e-12), 0.0)
    cnt = {i: int((yi == i).sum()) for i in range(L)}
    order = sorted(cnt, key=lambda c: -cnt[c])
    tail = order[-30:]
    return {"tag": tag, "top1": round(top1, 6), "macro_f1": round(float(f1[v].mean()), 6),
            "tail_f1": round(float(f1[tail].mean()), 6), "alpha_per_fold": chosen}


res["C0_original_pretrained_patchmean"] = ridge_cv(Z0, "C0")
res["C1_exp001c_patchmean"] = ridge_cv(Z1, "C1")
(OUT / "step1_closure_gate.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=2)[:2200])
