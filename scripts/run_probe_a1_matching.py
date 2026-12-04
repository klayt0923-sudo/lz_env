#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_003 Stage 1 探针：真实 Medoid 范例库 + A1-P0/P1/P2/P3 无训练重排序。

三阶段（`--phase bank|weights|probe|all`）：
  bank    : 冻结 A0_80_full 提取 train_backbone 的 z → 每类 KMeans(M=3) 选真实 medoid →
            抽取这 762 张的 patch tokens + 前景权重 → `bank/exemplar_bank.pt`
  weights : 为 pair_fit / val_rank_eval 计算前景权重（按缓存 sample_id 对齐）
  probe   : 四种匹配器各算一次候选集 δ 矩阵（重活只做一次），
            再在 pair_fit 上做 5 折 source_id Group CV 扫 α（1-SE 规则）→ val_rank_eval 评估
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

import train_comparator as T
from data.jiandu_dataset import JianduDataset, build_transform
from models.backbone_factory import build_model
from models.exemplar_local_matcher import (bidirectional_soft_match, candidate_contrastive_delta,
                                           chamfer_residual, pos_dist2, same_coord_residual)

NUM_CLASSES = 254
ALPHAS = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)


def sobel_weights(img: torch.Tensor, size: int = 16, eps: float = 0.1) -> torch.Tensor:
    g = img.mean(0, keepdim=True).unsqueeze(0)
    k = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=g.device).view(1, 1, 3, 3)
    gx = F.conv2d(g, k, padding=1)
    gy = F.conv2d(g, k.transpose(-1, -2), padding=1)
    e = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)[0, 0]
    e = (e - e.min()) / (e.max() - e.min() + 1e-8)
    pooled = F.adaptive_avg_pool2d(e.unsqueeze(0).unsqueeze(0), (size, size))[0, 0].flatten()
    w = pooled + eps
    return w / w.sum()


@torch.no_grad()
def extract_z(model, ds, device, batch=64):
    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=8, pin_memory=True)
    zs, ys, sids, paths = [], [], [], []
    for b in loader:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(b["image"].to(device, non_blocking=True), return_patches=False)
        zs.append(out["z"].float().cpu())
        ys.append(b["target"].cpu())
        sids.extend([str(s) for s in b["sample_id"]])
        paths.extend([str(p) for p in b["rel_path"]])
    return torch.cat(zs).numpy(), torch.cat(ys).numpy(), sids, paths


@torch.no_grad()
def extract_patches_for(model, ds, idxs, device, batch=32):
    from torch.utils.data import DataLoader, Subset
    loader = DataLoader(Subset(ds, list(idxs)), batch_size=batch, shuffle=False, num_workers=8, pin_memory=True)
    patches, ws = [], []
    for b in loader:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(b["image"].to(device, non_blocking=True), return_patches=True)
        patches.append(out["patches"].float().half().cpu())
        for i in range(b["image"].shape[0]):
            ws.append(sobel_weights(b["image"][i].float()))
    return torch.cat(patches), torch.stack(ws)


def kmeans_medoids(z: np.ndarray, M: int = 3, iters: int = 25, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(z)
    if n <= M:
        return np.arange(n)
    cent = z[rng.choice(n, size=M, replace=False)]
    lab = np.zeros(n, dtype=int)
    for _ in range(iters):
        d = ((z[:, None, :] - cent[None, :, :]) ** 2).sum(-1)
        lab = d.argmin(1)
        for m in range(M):
            if (lab == m).any():
                cent[m] = z[lab == m].mean(0)
    idx = []
    for m in range(M):
        members = np.flatnonzero(lab == m)
        idx.append(int(members[int(((z[members] - cent[m]) ** 2).sum(1).argmin())]) if len(members)
                   else int(rng.integers(n)))
    return np.asarray(idx)


# --------------------------------------------------------------------------- #
def build_bank(args) -> None:
    dev = torch.device(args.device)
    out = Path(args.out) / "bank"
    out.mkdir(parents=True, exist_ok=True)
    model, meta = build_model("dinov2_b14_full", num_classes=NUM_CLASSES, torch_home=args.torch_home)
    st = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(st["model"])
    model = model.to(dev).eval()
    ds = JianduDataset(args.data_root, "train_backbone", args.manifest,
                       transform=build_transform(False, 224, False, mean=meta["mean"], std=meta["std"]),
                       verify_manifest=False)
    t0 = time.time()
    z, y, sids, paths = extract_z(model, ds, dev)
    print(f"[bank] z {len(z)} 张 {time.time()-t0:.0f}s", flush=True)
    medoid_idx: List[int] = []
    for c in range(NUM_CLASSES):
        members = np.flatnonzero(y == c)
        if len(members):
            medoid_idx.extend(members[kmeans_medoids(z[members], args.m, seed=c)].tolist())
    t0 = time.time()
    patches, ws = extract_patches_for(model, ds, medoid_idx, dev)
    print(f"[bank] {len(medoid_idx)} medoid patches {time.time()-t0:.0f}s", flush=True)
    torch.save({"patches": patches, "w": ws, "class": torch.from_numpy(y[medoid_idx]),
                "z": torch.from_numpy(z[medoid_idx]).float(),
                "sample_id": [sids[i] for i in medoid_idx], "m": args.m, "ckpt": args.ckpt},
               out / "exemplar_bank.pt")
    print(f"[bank] → {out/'exemplar_bank.pt'} {tuple(patches.shape)}")


def build_query_weights(args) -> None:
    out = Path(args.out) / "bank"
    cache = Path(args.cache)
    tf = build_transform(False, 224, False)
    for split, base_split in (("pair_fit", "train_policy"), ("val_rank_eval", "val_model")):
        cached = torch.load(cache / f"{split}.pt", map_location="cpu")
        ids = [str(s) for s in cached["sample_id"]]
        need = set(ids)
        ds = JianduDataset(args.data_root, base_split, args.manifest, transform=tf, verify_manifest=False)
        got: Dict[str, torch.Tensor] = {}
        t0 = time.time()
        for i in range(len(ds)):
            row = ds.rows[i]
            if row["sample_id"] in need and row["sample_id"] not in got:
                got[row["sample_id"]] = sobel_weights(ds[i]["image"].float())
                if len(got) == len(need):
                    break
        w = torch.stack([got.get(s, torch.full((256,), 1 / 256)) for s in ids])
        torch.save({"w": w}, out / f"wq_{split}.pt")
        print(f"[weights] {split} {len(got)}/{len(need)} {time.time()-t0:.0f}s", flush=True)


# --------------------------------------------------------------------------- #
@torch.no_grad()
def compute_deltas(bank, split, wq, cands, variant, device, lambda_pos, temp, lambda_rev,
                   shuffle=False) -> List[torch.Tensor]:
    pd2 = pos_dist2(device)
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(256, generator=g)
    bank_p = {c: (bank["class"] == c).nonzero(as_tuple=True)[0].tolist() for c in range(NUM_CLASSES)}
    bank_patch = bank["patches"]
    bank_w = bank["w"]
    bank_z = F.normalize(bank["z"].float(), dim=-1)
    out: List[torch.Tensor] = []
    t0 = time.time()
    for i in range(len(cands)):
        q = F.normalize(split["patches"][i].float().to(device), dim=-1)
        if shuffle:
            q = q[perm]
        K = len(cands[i])
        e_list, rev_list, cos_list = [], [], []
        for c in cands[i]:
            idx = bank_p.get(int(c), [])
            if not idx:
                e_list.append(torch.ones(256, device=device))
                rev_list.append(torch.tensor(1.0, device=device))
                cos_list.append(torch.tensor(-1.0, device=device))
                continue
            if variant == "P0":
                zq = F.normalize(split["z"][i].float().to(device), dim=-1)
                cos_list.append((bank_z[idx].to(device) @ zq).mean())
                e_list.append(torch.zeros(256, device=device))
                rev_list.append(torch.tensor(0.0, device=device))
                continue
            best = (1e9, None, None)
            for j in idx:
                kp = F.normalize(bank_patch[j].float().to(device), dim=-1)
                wc = bank_w[j].float().to(device)
                if variant == "P1":
                    e, rev = same_coord_residual(q, kp, wc)
                elif variant == "P2":
                    e, rev = chamfer_residual(q, kp, wc)
                else:
                    e, rev = bidirectional_soft_match(q, kp, wc, pd2, lambda_pos, temp)
                s = float(e.mean())
                if s < best[0]:
                    best = (s, e, rev)
            e_list.append(best[1])
            rev_list.append(best[2])
            cos_list.append(torch.tensor(0.0, device=device))

        D = torch.zeros(K, K)
        wq_i = wq[i].float().to(device)
        for a in range(K):
            for b in range(a + 1, K):
                if variant == "P0":
                    d = cos_list[a] - cos_list[b]
                else:
                    d = candidate_contrastive_delta(e_list[a], e_list[b], rev_list[a], rev_list[b],
                                                    wq_i, lambda_rev)
                D[a, b] = d
                D[b, a] = -d
        out.append(D)
        if (i + 1) % 1000 == 0:
            print(f"    {i+1}/{len(cands)} {time.time()-t0:.0f}s", flush=True)
    return out


def fuse_eval(logits, cands, deltas, y, alpha, T_star, masks) -> Dict[str, object]:
    pred = np.empty(len(y), dtype=np.int64)
    for i in range(len(y)):
        c = cands[i]
        zc = torch.tensor(logits[i, c], dtype=torch.float32)
        if alpha == 0.0:
            sc = zc / T_star
        else:
            sc, _ = T.zero_sum_candidate_rerank(zc, deltas[i], T_star, alpha)
        pred[i] = int(c[int(torch.argmax(sc))])
    mf1, f1 = T.macro_f1(pred, y)
    base = logits.argmax(1)
    w2c = int(((base != y) & (pred == y)).sum())
    c2w = int(((base == y) & (pred != y)).sum())
    return {"alpha": alpha, "top1": round(float((pred == y).mean()), 4), "macro_f1": round(mf1, 4),
            "f1_head": round(float(f1[masks["Head"]].mean()), 4),
            "f1_medium": round(float(f1[masks["Medium"]].mean()), 4),
            "f1_tail": round(float(f1[masks["Tail"]].mean()), 4),
            "identity_err": float(abs((19 * f1[masks["Head"]].mean() + 112 * f1[masks["Medium"]].mean()
                                       + 123 * f1[masks["Tail"]].mean()) / 254 - mf1)),
            "wrong2correct": w2c, "correct2wrong": c2w, "net": w2c - c2w,
            "rescue_rate": round(w2c / max(1, int((base != y).sum())), 4), "pred": pred}


def main() -> int:
    ap = argparse.ArgumentParser(description="A1 范例局部匹配探针")
    ap.add_argument("--phase", default="all", choices=["bank", "weights", "probe", "all"])
    ap.add_argument("--data-root", default=str(Path.home() / "data/LZ/data/Jiandu_Core_254"))
    ap.add_argument("--manifest", default="experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz")
    ap.add_argument("--ckpt", default="checkpoints/exp_001c/A0_80_full_s42/best_val_macro_f1.pt")
    ap.add_argument("--torch-home", default=str(Path.home() / "data/LZ/torch_home"))
    ap.add_argument("--cache", default="experiments/exp_002_comparator_and_gate3/cache")
    ap.add_argument("--splits", default="experiments/exp_002_comparator_and_gate3/splits")
    ap.add_argument("--out", default="experiments/exp_003_complementary_evidence_probes")
    ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lambda-pos", type=float, default=0.5)
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--lambda-rev", type=float, default=0.5)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "results").mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache)

    if args.phase in ("bank", "all"):
        build_bank(args)
    if args.phase in ("weights", "all"):
        build_query_weights(args)
    if args.phase in ("probe", "all"):
        dev = torch.device(args.device)
        bank = torch.load(out / "bank" / "exemplar_bank.pt", map_location="cpu")
        protos_d = torch.load(cache / "protos.pt", map_location="cpu")
        masks = T.bucket_masks(protos_d["counts"])
        e_pair = json.loads((Path(args.splits) / "e_pair_fit.json").read_text(encoding="utf-8"))
        T_star = 1.85
        fit = T.load_cache(cache, "pair_fit")
        ev = T.load_cache(cache, "val_rank_eval")
        wq_fit = torch.load(out / "bank" / "wq_pair_fit.pt", map_location="cpu")["w"]
        wq_ev = torch.load(out / "bank" / "wq_val_rank_eval.pt", map_location="cpu")["w"]
        cands_fit = T.build_candidates(fit["logits"].numpy(), e_pair)
        cands_ev = T.build_candidates(ev["logits"].numpy(), e_pair)
        sids = np.asarray([str(s) for s in fit["source_id"]])
        uniq = np.unique(sids)
        rng = np.random.default_rng(7)
        rng.shuffle(uniq)
        folds = np.array_split(uniq, 5)
        fold_idx = [np.flatnonzero(np.isin(sids, f)) for f in folds]

        results: Dict[str, object] = {"config": {"m": args.m, "lambda_pos": args.lambda_pos,
                                                 "temp": args.temp, "lambda_rev": args.lambda_rev,
                                                 "alphas": list(ALPHAS)},
                                      "split_sizes": {"pair_fit": len(fit["y"]), "val_rank_eval": len(ev["y"])}}
        for variant in ("P1", "P2", "P3", "P0"):
            t0 = time.time()
            print(f"[A1-{variant}] 计算 pair_fit δ …", flush=True)
            d_fit = compute_deltas(bank, fit, wq_fit, cands_fit, variant, dev,
                                   args.lambda_pos, args.temp, args.lambda_rev)
            print(f"[A1-{variant}] 计算 val_rank_eval δ …", flush=True)
            d_ev = compute_deltas(bank, ev, wq_ev, cands_ev, variant, dev,
                                  args.lambda_pos, args.temp, args.lambda_rev)
            d_ev_sh = None
            if variant == "P3":
                print(f"[A1-{variant}] Shuffle 对照 δ …", flush=True)
                d_ev_sh = compute_deltas(bank, ev, wq_ev, cands_ev, variant, dev,
                                         args.lambda_pos, args.temp, args.lambda_rev, shuffle=True)
            y_fit = fit["y"].numpy()
            y_ev = ev["y"].numpy()
            mean, se = {}, {}
            for a in ALPHAS:
                vals = []
                for idx in fold_idx:
                    sub_d = [d_fit[i] for i in idx]
                    sub_c = [cands_fit[i] for i in idx]
                    sub_l = fit["logits"].numpy()[idx]
                    sub_y = y_fit[idx]
                    vals.append(fuse_eval(sub_l, sub_c, sub_d, sub_y, a, T_star, masks)["macro_f1"])
                mean[a] = float(np.mean(vals))
                se[a] = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
            best_a = max(mean, key=mean.get)
            thr = mean[best_a] - se[best_a]
            alpha_star = min(a for a in ALPHAS if mean[a] >= thr)
            ev_r = fuse_eval(ev["logits"].numpy(), cands_ev, d_ev, y_ev, alpha_star, T_star, masks)
            sh_r = (fuse_eval(ev["logits"].numpy(), cands_ev, d_ev_sh, y_ev, alpha_star, T_star, masks)
                    if d_ev_sh is not None else None)
            ev_r.pop("pred", None)
            if sh_r:
                sh_r.pop("pred", None)
            results[f"A1-{variant}"] = {"cv_mean_macro_f1": {str(a): round(mean[a], 4) for a in ALPHAS},
                                        "cv_se": {str(a): round(se[a], 4) for a in ALPHAS},
                                        "alpha_star": alpha_star, "eval": ev_r, "eval_shuffle": sh_r,
                                        "minutes": round((time.time() - t0) / 60, 1)}
            print(f"  α*={alpha_star} eval top1={ev_r['top1']:.4f} macro={ev_r['macro_f1']:.4f} "
                  f"W→C={ev_r['wrong2correct']} C→W={ev_r['correct2wrong']} net={ev_r['net']}", flush=True)
            if sh_r:
                print(f"  shuffle: macro={sh_r['macro_f1']:.4f} net={sh_r['net']}", flush=True)
            (out / "results" / "stage1_a1.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                                            encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
