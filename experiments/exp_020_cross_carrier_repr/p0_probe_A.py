"""P0 探针 A：B2(0.8643) vs E0(0.7414) 的 12.3pp 落差归因。

对比三种「同一冻结 DINOv2、不同特征/不同优化」：
  R1: 缓存 patch 的 mean-pool 特征 + Ridge（= B2 口径复现）
  R2: timm CLS 特征（E0 实际送入分类头的张量）+ Ridge
  R3: timm CLS 特征 + 8 epoch SGD 线性头（= E0 口径复现）
若 R2 ≈ R1 >> R3 ⇒ 差距来自「优化不足」，不是特征。
若 R1 >> R2 ⇒ 差距来自「特征池化方式」。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import numpy as np
import torch
import timm

R = Path("/home/lhdx/data/LZ/repo")
W = Path("/home/lhdx/r08/exp020")
SOURCES = ["X", "G", "H", "L"]


def main() -> int:
    D = np.load(R / "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz", allow_pickle=True)
    c3 = np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
    paths = np.asarray([str(p) for p in D["path"]])
    labels = c3["labels"].astype(np.int64)
    qry = c3["qry_idx"].astype(np.int64)
    fo = np.asarray([str(x) for x in c3["fold"]])
    qy = D["y"].astype(np.int64)[qry]
    lab2i = {int(c): i for i, c in enumerate(labels.tolist())}
    yi = np.array([lab2i[int(c)] for c in qy])

    # ---- R1: 缓存 patch mean-pool ----
    patches = np.load(R / "experiments/exp_010a/cache/dinov2_patches.npy", mmap_mode="r")
    t0 = time.perf_counter()
    Zmean = np.stack([np.asarray(patches[int(q)], dtype=np.float32).mean(0) for q in qry])
    Zmean /= np.maximum(np.linalg.norm(Zmean, axis=1, keepdims=True), 1e-9)
    print(f"[R1] mean-pool {Zmean.shape} {time.perf_counter()-t0:.0f}s", flush=True)

    # ---- R2/R3: timm CLS ----
    dev = "cuda:0"
    m = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True,
                          num_classes=0, img_size=224, dynamic_img_size=True).to(dev).eval()
    from PIL import Image
    t0 = time.perf_counter()
    cls_feats = []
    with torch.no_grad():
        for s in range(0, len(qry), 64):
            idx = qry[s:s + 64]
            arr = np.stack([np.asarray(Image.open(paths[int(i)]).convert("L")
                                       .resize((224, 224), Image.BICUBIC), dtype=np.uint8) for i in idx])
            x = torch.from_numpy(arr).float().div_(255.0)[:, None].repeat(1, 3, 1, 1).to(dev)
            f = m.forward_head(m.forward_features(x), pre_logits=True)
            cls_feats.append(f.float().cpu().numpy())
    Zcls = np.concatenate(cls_feats)
    Zcls /= np.maximum(np.linalg.norm(Zcls, axis=1, keepdims=True), 1e-9)
    print(f"[R2] CLS {Zcls.shape} {time.perf_counter()-t0:.0f}s", flush=True)

    def ridge_eval(Z, name):
        pred = np.zeros(len(qry), dtype=np.int64)
        for k in SOURCES:
            tr = np.flatnonzero(fo != k)
            te = np.flatnonzero(fo == k)
            Xtr, Ytr = Z[tr], yi[tr]
            Y = np.zeros((len(tr), len(labels)), dtype=np.float32)
            Y[np.arange(len(tr)), Ytr] = 1.0
            A = Xtr.T @ Xtr + 1e-2 * np.eye(Xtr.shape[1], dtype=np.float32)
            Wt = np.linalg.solve(A, Xtr.T @ Y)
            pred[te] = (Z[te] @ Wt).argmax(1)
        top1 = float((pred == yi).mean())
        L = len(labels)
        cm = np.zeros((L, L), np.int64)
        np.add.at(cm, (yi, pred), 1)
        tp = np.diag(cm).astype(float)
        fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
        den = 2 * tp + fp + fn
        v = den > 0
        macro = float(np.where(v, 2 * tp / np.maximum(den, 1e-12), 0.0)[v].mean())
        cnt = {i: int((yi == i).sum()) for i in range(L)}
        order = sorted(cnt, key=lambda c: -cnt[c])
        tail = order[-30:]
        tail_f1 = float(np.where(v, 2 * tp / np.maximum(den, 1e-12), 0.0)[tail].mean())
        return {"name": name, "top1": round(top1, 6), "macro_f1": round(macro, 6),
                "tail_f1": round(tail_f1, 6)}

    out = {"R1_cached_meanpool_ridge": ridge_eval(Zmean, "meanpool+ridge"),
           "R2_timm_cls_ridge": ridge_eval(Zcls, "cls+ridge")}
    (W / "p0_probe_A.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
