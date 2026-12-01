#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_016 / Step 0：重训并固化 exp_012 的 3×3 增强器（每折一个 checkpoint），
并验证重算的特征与 exp_012 归档的 local_ms_single_s42.npy 一致（保证基线不漂移）。
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.multiscale import MultiScaleEnhancer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz")
    ap.add_argument("--patches", default="experiments/exp_010a/cache/dinov2_patches.npy")
    ap.add_argument("--pred", default="experiments/exp_009b/pilot/c3_oof_predictions.npz")
    ap.add_argument("--out", default="experiments/exp_016")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--warm", type=int, default=80)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "metrics").mkdir(parents=True, exist_ok=True)

    d = np.load(args.cache)
    y_all = d["y"].astype(np.int64)
    src_all = np.asarray([str(s) for s in d["source"]])
    P = np.load(args.pred)
    p_c3, y, lab = P["p"].astype(np.float32), P["y"], P["labels"]
    q, fo = P["qry_idx"], np.asarray([str(f) for f in P["fold"]])
    n_q = len(y)
    lab_set = set(lab.tolist())
    top5 = np.argsort(-p_c3, axis=1)[:, :5]
    cand_cls = lab[top5]
    patches = np.load(args.patches, mmap_mode="r")
    dev = torch.device("cuda:0")
    folds = sorted(set(fo.tolist()))

    # 复算证据（与 exp_012 相同口径），用于一致性校验
    grid = np.stack(np.meshgrid(np.arange(16), np.arange(16), indexing="ij"), -1).reshape(-1, 2).astype(np.float32)
    pos_d2 = torch.tensor(((grid[:, None, :] - grid[None, :, :]) ** 2).sum(-1), dtype=torch.float32)
    w_pos = torch.exp(-pos_d2 / (2 * 3.0 ** 2)).unsqueeze(0).unsqueeze(0)

    folds_json = json.loads(Path("experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json").read_text())
    sup_by_fold = {h: defaultdict(list) for h in folds_json}
    for h, info in folds_json.items():
        for i in np.asarray(info["sup"], dtype=np.int64):
            sup_by_fold[h][int(y_all[i])].append(int(i))

    evidence = np.zeros((n_q, 5, 2), dtype=np.float32)
    for held in folds:
        inner = [s for s in folds if s != held]
        tr_idx = np.flatnonzero(np.isin(src_all, inner))
        torch.manual_seed(args.seed)
        model = MultiScaleEnhancer(mode="single").to(dev)
        head = nn.Linear(768, len(lab)).to(dev)
        opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=args.lr, weight_decay=1e-4)
        for p in model.parameters():
            p.requires_grad = False
        model.alpha.requires_grad = True
        rng = np.random.default_rng(args.seed)
        t0 = time.time()
        for step in range(args.steps):
            if step == args.warm:
                for p in model.parameters():
                    p.requires_grad = True
            b = rng.choice(tr_idx, size=32, replace=False)
            pb = torch.tensor(np.asarray(patches[b], dtype=np.float32), device=dev)
            lab_idx = torch.tensor([int(np.where(lab == v)[0][0]) if v in lab_set else -1 for v in y_all[b]], device=dev)
            keep = lab_idx >= 0
            enh, _ = model(pb)
            loss = F.cross_entropy(head(enh.mean(1))[keep], lab_idx[keep])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        torch.save({"state_dict": model.state_dict(), "alpha": float(model.alpha), "seed": args.seed},
                   out / "models" / f"enh3x3_{held}_s{args.seed}.pt")
        print(f"[{held}] loss={float(loss):.4f} alpha={float(model.alpha):.4f} {(time.time()-t0)/60:.1f}min", flush=True)

        # 该折查询的证据
        te_q = np.flatnonzero(fo == held)
        arr = np.lib.format.open_memmap(out / "models" / f"enh_{held}.npy", mode="w+", dtype=np.float16,
                                        shape=(len(patches), 256, 768))
        with torch.no_grad():
            for s0 in range(0, len(patches), 128):
                idx = np.arange(s0, min(s0 + 128, len(patches)))
                pb = torch.tensor(np.asarray(patches[idx], dtype=np.float32), device=dev)
                e, _ = model(pb)
                arr[idx] = e.half().cpu().numpy()
        arr.flush()
        E = np.load(out / "models" / f"enh_{held}.npy", mmap_mode="r")
        pairs = [(i, k) for i in te_q for k in range(5)]
        B = 8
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
        del E
        (out / "models" / f"enh_{held}.npy").unlink(missing_ok=True)

    np.save(out / "models" / "evidence_3x3_recalc.npy", evidence)
    ref = np.load("experiments/exp_012/pilot/local_ms_single_s42.npy")
    corr = np.corrcoef(evidence[:, :, 0].ravel(), ref[:, :, 0].ravel())[0, 1]
    mae = float(np.abs(evidence - ref).mean())
    print(f"[verify] vs exp_012 local_ms_single_s42: corr={corr:.6f} MAE={mae:.6f}", flush=True)
    (out / "metrics" / "enh3x3_reproduce.json").write_text(
        json.dumps({"corr_free": float(corr), "mae": mae}, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
