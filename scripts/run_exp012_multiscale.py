#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_012：多尺度结构增强（A1 single / A2 equal / A3 adaptive / A4 combo），接入 B7b 证据链。

与 exp_011 完全相同的协议：逐外层折训一个增强模块（内层来源）、增强全部 patch、
仅对该折查询重算双向 Chamfer 局部证据、再拼进 8 维证据用 MLP 重排序。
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

from models.degconv import DEGConv
from models.multiscale import MultiScaleEnhancer


class ComboEnhancer(nn.Module):
    """strip-edge（exp_011 A2，无 HOG）+ 多尺度自适应，并联残差。"""

    def __init__(self, d_in: int = 768):
        super().__init__()
        self.strip = DEGConv(use_hog=False)
        self.ms = MultiScaleEnhancer(mode="adaptive")
        self.a1 = nn.Parameter(torch.tensor(0.0))
        self.a2 = nn.Parameter(torch.tensor(0.0))

    def forward(self, patches, hog=None):
        base, _ = self.strip(patches, None)
        d1 = base - patches
        base2, _ = self.ms(patches)
        d2 = base2 - patches
        out = patches + self.a1 * d1 + self.a2 * d2
        return out, (d1, d2)


def build(kind: str):
    if kind == "single":
        return MultiScaleEnhancer(mode="single")
    if kind == "equal":
        return MultiScaleEnhancer(mode="equal")
    if kind == "adaptive":
        return MultiScaleEnhancer(mode="adaptive")
    if kind == "combo":
        return ComboEnhancer()
    raise SystemExit(kind)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz")
    ap.add_argument("--patches", default="experiments/exp_010a/cache/dinov2_patches.npy")
    ap.add_argument("--folds", default="experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json")
    ap.add_argument("--pred", default="experiments/exp_009b/pilot/c3_oof_predictions.npz")
    ap.add_argument("--out", default="experiments/exp_012")
    ap.add_argument("--mode", required=True, choices=["single", "equal", "adaptive", "combo"])
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--warm", type=int, default=80)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--match-batch", type=int, default=8)
    args = ap.parse_args()

    out = Path(args.out)
    for d in ("pilot", "metrics", "logs", "cache"):
        (out / d).mkdir(parents=True, exist_ok=True)

    d = np.load(args.cache)
    z, y_all = d["z"].astype(np.float32), d["y"].astype(np.int64)
    src_all = np.asarray([str(s) for s in d["source"]])
    P = np.load(args.pred)
    p_c3, y, lab = P["p"].astype(np.float32), P["y"], P["labels"]
    q, fo = P["qry_idx"], np.asarray([str(f) for f in P["fold"]])
    n_q, n_c = len(y), len(lab)
    lab_set = set(lab.tolist())
    top5 = np.argsort(-p_c3, axis=1)[:, :5]
    cand_cls = lab[top5]
    folds = json.loads(Path(args.folds).read_text(encoding="utf-8"))
    sup_by_fold = {h: defaultdict(list) for h in folds}
    for h, info in folds.items():
        for i in np.asarray(info["sup"], dtype=np.int64):
            sup_by_fold[h][int(y_all[i])].append(int(i))

    patches = np.load(args.patches, mmap_mode="r")
    grid = np.stack(np.meshgrid(np.arange(16), np.arange(16), indexing="ij"), -1).reshape(-1, 2).astype(np.float32)
    pos_d2 = torch.tensor(((grid[:, None, :] - grid[None, :, :]) ** 2).sum(-1), dtype=torch.float32)
    w_pos = torch.exp(-pos_d2 / (2 * 3.0 ** 2)).unsqueeze(0).unsqueeze(0)
    dev = torch.device("cuda")
    evidence = np.zeros((n_q, 5, 2), dtype=np.float32)

    for held in sorted(set(fo.tolist())):
        inner = [s for s in sorted(set(fo.tolist())) if s != held]
        tr_idx = np.flatnonzero(np.isin(src_all, inner))
        te_q = np.flatnonzero(fo == held)
        print(f"[{args.mode}/{held}] inner={inner} train={len(tr_idx)} q={len(te_q)}", flush=True)

        torch.manual_seed(args.seed)
        model = build(args.mode).to(dev)
        head = nn.Linear(768, n_c).to(dev)
        opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=args.lr, weight_decay=1e-4)
        for p in model.parameters():
            p.requires_grad = False
        for nm in ("alpha", "a1", "a2"):
            if hasattr(model, nm):
                getattr(model, nm).requires_grad = True
        t0 = time.time()
        rng = np.random.default_rng(args.seed)
        for step in range(args.steps):
            if step == args.warm:
                for p in model.parameters():
                    p.requires_grad = True
            b = rng.choice(tr_idx, size=32, replace=False)
            pb = torch.tensor(np.asarray(patches[b], dtype=np.float32), device=dev)
            yb = y_all[b]
            lab_idx = torch.tensor([int(np.where(lab == v)[0][0]) if v in lab_set else -1 for v in yb], device=dev)
            keep = lab_idx >= 0
            enh, _ = model(pb)
            logits = head(enh.mean(1))[keep]
            loss = F.cross_entropy(logits, lab_idx[keep])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        alphas = {nm: float(getattr(model, nm)) for nm in ("alpha", "a1", "a2") if hasattr(model, nm)}
        print(f"  [{held}] loss={float(loss):.4f} alphas={alphas} {(time.time()-t0)/60:.1f}min", flush=True)

        enh_path = out / "cache" / f"enh_{args.mode}_s{args.seed}_{held}.npy"
        arr = np.lib.format.open_memmap(enh_path, mode="w+", dtype=np.float16, shape=(len(patches), 256, 768))
        with torch.no_grad():
            for s0 in range(0, len(patches), 128):
                idx = np.arange(s0, min(s0 + 128, len(patches)))
                pb = torch.tensor(np.asarray(patches[idx], dtype=np.float32), device=dev)
                e, _ = model(pb)
                arr[idx] = e.half().cpu().numpy()
        arr.flush()
        del arr

        E = np.load(enh_path, mmap_mode="r")
        pairs = [(i, k) for i in te_q for k in range(5)]
        for s0 in range(0, len(pairs), args.match_batch):
            chunk = pairs[s0:s0 + args.match_batch]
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
        np.save(out / "pilot" / f"evidence_{args.mode}_s{args.seed}_{held}.npy", evidence[te_q])
        (out / "metrics" / f"train_{args.mode}_s{args.seed}_{held}.json").write_text(
            json.dumps({"alphas": alphas, "params": sum(p.numel() for p in model.parameters()),
                        "loss": float(loss)}, ensure_ascii=False), encoding="utf-8")
        del E
        enh_path.unlink(missing_ok=True)

    np.save(out / "pilot" / f"local_ms_{args.mode}_s{args.seed}.npy", evidence)
    print(f"[{args.mode}] → pilot/local_ms_{args.mode}_s{args.seed}.npy", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
