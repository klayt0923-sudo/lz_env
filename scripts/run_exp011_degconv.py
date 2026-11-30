#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_011：DEGConv 方向边缘增强（A2 无 HOG / A3 完整），接入 B7b 证据链。

流程（逐外层折、严格外层隔离）：
  1. HOG 9 方向先验（16×16 网格，源图灰度）缓存；
  2. 用**内层来源**训练 DEGConv（α 先 warmup，再解冻模块；目标 = 池化增强 patch 的 118 类 CE）；
  3. 用该折模型增强**全部** 9,613 张 patch → 仅对该折查询重算局部匹配证据；
  4. 与 A0 的 medoid/proto/C3 证据拼接 → 内层训练 MLP → 留出源评价。
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from models.degconv import DEGConv, hog9_from_gray

LAMBDAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)


def macro_f1(pred, y, labels):
    idx = {int(c): i for i, c in enumerate(labels)}
    pi = np.asarray([idx.get(int(p), -1) for p in pred])
    yi = np.asarray([idx.get(int(t), -1) for t in y])
    n = len(labels)
    cm = np.zeros((n, n), dtype=np.int64)
    ok = (pi >= 0) & (yi >= 0)
    np.add.at(cm, (yi[ok], pi[ok]), 1)
    tp = np.diag(cm).astype(np.float64)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    den = 2 * tp + fp + fn
    return float(np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz")
    ap.add_argument("--patches", default="experiments/exp_010a/cache/dinov2_patches.npy")
    ap.add_argument("--folds", default="experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json")
    ap.add_argument("--pred", default="experiments/exp_009b/pilot/c3_oof_predictions.npz")
    ap.add_argument("--comps", default="experiments/exp_010a/pilot/components.npz")
    ap.add_argument("--data-root", default=str(Path.home() / "data/LZ/data"))
    ap.add_argument("--out", default="experiments/exp_011")
    ap.add_argument("--variant", default="A3", choices=["A2", "A3"])
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--warm", type=int, default=80)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--match-batch", type=int, default=8)
    args = ap.parse_args()

    out = Path(args.out)
    for d in ("cache", "pilot", "metrics", "logs"):
        (out / d).mkdir(parents=True, exist_ok=True)
    use_hog = args.variant == "A3"

    d = np.load(args.cache)
    z, y_all = d["z"].astype(np.float32), d["y"].astype(np.int64)
    paths = [str(x) for x in d["path"]]
    P = np.load(args.pred)
    p_c3, y, lab = P["p"].astype(np.float32), P["y"], P["labels"]
    q, fo = P["qry_idx"], np.asarray([str(f) for f in P["fold"]])
    n_q, n_c = len(y), len(lab)
    top5 = np.argsort(-p_c3, axis=1)[:, :5]
    cand_cls = lab[top5]
    folds = json.loads(Path(args.folds).read_text(encoding="utf-8"))
    sup_by_fold = {h: defaultdict(list) for h in folds}
    for h, info in folds.items():
        for i in np.asarray(info["sup"], dtype=np.int64):
            sup_by_fold[h][int(y_all[i])].append(int(i))

    # ---------- HOG 缓存 ----------
    hog_path = out / "cache" / "hog9_16x16.npy"
    if hog_path.is_file():
        HOG = np.load(hog_path, mmap_mode="r")
        print("[HOG] 复用缓存", HOG.shape, flush=True)
    else:
        root = Path(args.data_root) / "HUST-OBC"
        HOG = np.lib.format.open_memmap(hog_path, mode="w+", dtype=np.float16, shape=(len(paths), 9, 16, 16))
        t0 = time.time()
        for i, rel in enumerate(paths):
            im = Image.open(root / rel).convert("L").resize((224, 224), Image.BICUBIC)
            g = np.asarray(im, dtype=np.float32) / 255.0
            HOG[i] = hog9_from_gray(g, 16, 9)
            if (i + 1) % 2000 == 0:
                print(f"[HOG] {i+1}/{len(paths)} {(time.time()-t0)/60:.1f}min", flush=True)
        HOG.flush()
        print(f"[HOG] done {(time.time()-t0)/60:.1f}min", flush=True)

    patches = np.load(args.patches, mmap_mode="r")
    comp = np.load(args.comps)
    sim_med, sim_pro = comp["sim_med"], comp["sim_pro"]
    grid = np.stack(np.meshgrid(np.arange(16), np.arange(16), indexing="ij"), -1).reshape(-1, 2).astype(np.float32)
    pos_d2 = torch.tensor(((grid[:, None, :] - grid[None, :, :]) ** 2).sum(-1), dtype=torch.float32)
    w_pos = torch.exp(-pos_d2 / (2 * 3.0 ** 2)).unsqueeze(0).unsqueeze(0)

    dev = torch.device("cuda")

    def train_degconv(inner_src, seed=0):
        torch.manual_seed(seed)
        m = DEGConv(use_hog=use_hog).to(dev)
        head = nn.Linear(768, n_c).to(dev)
        idx_tr = np.flatnonzero((~np.isin(fo, [inner_src])) | (np.isin(fo, [inner_src])))  # placeholder
        # 训练集：内层来源（非留出来源）的全部图像
        raise SystemExit("unused")

    results = {}
    evidence = np.zeros((n_q, 5, 2), dtype=np.float32)   # 每 (query, candidate) 的 local_free_deg / local_pos_deg

    for held in sorted(set(fo.tolist())):
        inner = [s for s in sorted(set(fo.tolist())) if s != held]
        # 训练集：内层来源的所有图像（用 cache 的 source 字段）
        src_all = np.asarray([str(s) for s in d["source"]])
        tr_idx = np.flatnonzero(np.isin(src_all, inner))
        te_q = np.flatnonzero(fo == held)
        print(f"[{args.variant}/{held}] inner={inner} train_imgs={len(tr_idx)} queries={len(te_q)}", flush=True)

        torch.manual_seed(0)
        model = DEGConv(use_hog=use_hog).to(dev)
        head = nn.Linear(768, n_c).to(dev)
        opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=args.lr, weight_decay=1e-4)
        # α warmup：先只训 α 与 head（模块梯度被 α=0 阻断）
        for p in model.parameters():
            p.requires_grad = False
        model.alpha.requires_grad = True
        t0 = time.time()
        rng = np.random.default_rng(0)
        for step in range(args.steps):
            if step == args.warm:
                for p in model.parameters():
                    p.requires_grad = True
            b = rng.choice(tr_idx, size=32, replace=False)
            pb = torch.tensor(np.asarray(patches[b], dtype=np.float32), device=dev)
            hb = torch.tensor(np.asarray(HOG[b], dtype=np.float32), device=dev)
            yb = torch.tensor(y_all[b], device=dev)
            lab_idx = torch.tensor([int(np.where(lab == v)[0][0]) if v in set(lab.tolist()) else -1 for v in y_all[b]], device=dev)
            keep = lab_idx >= 0
            enh, _ = model(pb, hb)
            pooled = enh.mean(1)
            logits = head(pooled)[keep]
            loss = F.cross_entropy(logits, lab_idx[keep])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 100 == 0:
                print(f"  [{held}] step {step} loss={float(loss):.4f} alpha={float(model.alpha):.4f} "
                      f"{(time.time()-t0)/60:.1f}min", flush=True)
        model.eval()

        # 增强全部 patch（分块）
        enh_path = out / "cache" / f"enh_{args.variant}_{held}.npy"
        arr = np.lib.format.open_memmap(enh_path, mode="w+", dtype=np.float16,
                                        shape=(len(paths), 256, 768))
        with torch.no_grad():
            for s0 in range(0, len(paths), 128):
                idx = np.arange(s0, min(s0 + 128, len(paths)))
                pb = torch.tensor(np.asarray(patches[idx], dtype=np.float32), device=dev)
                hb = torch.tensor(np.asarray(HOG[idx], dtype=np.float32), device=dev)
                e, _ = model(pb, hb)
                arr[idx] = e.half().cpu().numpy()
        arr.flush()
        del arr

        # 匹配（仅该折查询）
        E = np.load(enh_path, mmap_mode="r")
        pairs = [(i, k) for i in te_q for k in range(5)]
        B = args.match_batch
        for s0 in range(0, len(pairs), B):
            chunk = pairs[s0:s0 + B]
            qids = [int(q[i]) for i, _ in chunk]
            sup_ids = [sup_by_fold[held][int(cand_cls[i, k])] for i, k in chunk]
            Fq = torch.stack([torch.from_numpy(np.asarray(E[j], dtype=np.float32)) for j in qids])
            Fs = torch.stack([torch.stack([torch.from_numpy(np.asarray(E[j], dtype=np.float32)) for j in s])
                              for s in sup_ids])
            Fq = F.normalize(Fq, dim=-1)
            Fs = F.normalize(Fs, dim=-1)
            sims = torch.einsum("bnd,bmjd->bmnj", Fq, Fs)
            free = 0.5 * (sims.max(dim=3).values.mean(dim=2) + sims.max(dim=2).values.mean(dim=2)).mean(1)
            simw = sims * w_pos
            posm = 0.5 * (simw.max(dim=3).values.mean(dim=2) + simw.max(dim=2).values.mean(dim=2)).mean(1)
            for t, (i, k) in enumerate(chunk):
                evidence[i, k, 0] = float(free[t])
                evidence[i, k, 1] = float(posm[t])
            if (s0 // B) % 200 == 0:
                print(f"  [{held}] match {s0+len(chunk)}/{len(pairs)}", flush=True)
        np.save(out / "pilot" / f"evidence_{args.variant}_{held}.npy", evidence[te_q])
        (out / "metrics" / f"alpha_{args.variant}_{held}.json").write_text(
            json.dumps({"alpha": float(model.alpha), "params": sum(p.numel() for p in model.parameters())}), encoding="utf-8")
        del E
        enh_path.unlink(missing_ok=True)

    np.save(out / "pilot" / f"local_deg_{args.variant}.npy", evidence)
    print(f"[{args.variant}] → pilot/local_deg_{args.variant}.npy", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
