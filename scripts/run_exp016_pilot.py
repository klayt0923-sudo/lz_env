#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_016 / Step 2：单模块 Pilot（只在内层来源上训练与验证，每个模块独立进程）。

协议（每折）：
  留出源 held 不参与；inner = 其余 3 源；val = inner[0]，train = inner[1:]（按 group_id 天然隔离，
  因为源之间本就 group-disjoint）。
  1) 冻结的 3×3 增强器（exp_016/models/enh3x3_<held>.pt）先把 patch 增强到 A1 的表示；
  2) 模块以 α=0 残差接在其上，用 train 源训练（118 类池化 CE，α 先 warmup）；
  3) 对 val 源查询重算局部匹配证据（GAM/SMMM 用该候选类的支持原型作 reference）；
  4) 与 A1 缓存证据在**同一批查询**上比较，走同一个 8 维证据 MLP。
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

from models.exp016_modules import ModuleEnhancer
from models.multiscale import MultiScaleEnhancer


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


def train_mlp(X, t, epochs=400, lr=0.02, wd=1e-3, hid=32, seed=0):
    torch.manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Linear(X.shape[-1], hid), torch.nn.GELU(), torch.nn.Linear(hid, 1))
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    Xt, tt = torch.tensor(X, dtype=torch.float32), torch.tensor(t, dtype=torch.long)
    for _ in range(epochs):
        opt.zero_grad()
        F.cross_entropy(m(Xt).squeeze(-1), tt).backward()
        opt.step()
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True, choices=["gam", "smmm", "diff", "bim", "none"])
    ap.add_argument("--out", default="experiments/exp_016")
    ap.add_argument("--n-val", type=int, default=500)
    ap.add_argument("--n-train", type=int, default=1200)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--warm", type=int, default=80)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "pilot").mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")

    comp = np.load("experiments/exp_010a/pilot/components.npz")
    P = np.load("experiments/exp_009b/pilot/c3_oof_predictions.npz")
    p_c3, y, lab = P["p"].astype(np.float32), P["y"], P["labels"]
    q, fo = P["qry_idx"], np.asarray([str(f) for f in P["fold"]])
    n_q = len(y)
    lab_set = set(lab.tolist())
    top5 = np.argsort(-p_c3, axis=1)[:, :5]
    cand_cls = lab[top5]
    ylab5 = np.asarray([int(np.where(cand_cls[i] == y[i])[0][0]) if y[i] in cand_cls[i] else -1 for i in range(n_q)])
    d = np.load("experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz")
    y_all = d["y"].astype(np.int64)
    src_all = np.asarray([str(s) for s in d["source"]])
    patches = np.load("experiments/exp_010a/cache/dinov2_patches.npy", mmap_mode="r")
    folds_json = json.loads(Path("experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json").read_text())
    sup_by_fold = {h: defaultdict(list) for h in folds_json}
    for h, info in folds_json.items():
        for i in np.asarray(info["sup"], dtype=np.int64):
            sup_by_fold[h][int(y_all[i])].append(int(i))
    a1 = np.load("experiments/exp_012/pilot/local_ms_single_s42.npy")   # (n,5,2) A1 证据
    grid = np.stack(np.meshgrid(np.arange(16), np.arange(16), indexing="ij"), -1).reshape(-1, 2).astype(np.float32)
    pos_d2 = torch.tensor(((grid[:, None, :] - grid[None, :, :]) ** 2).sum(-1), dtype=torch.float32)
    w_pos = torch.exp(-pos_d2 / (2 * 3.0 ** 2)).unsqueeze(0).unsqueeze(0).to(dev)

    folds = sorted(set(fo.tolist()))
    per_fold = {}
    for held in folds:
        inner = [s for s in folds if s != held]
        val_src, tr_srcs = inner[0], inner[1:]
        # 查询子集
        rng = np.random.default_rng(args.seed)
        cand_q = np.flatnonzero((fo == val_src) & (ylab5 >= 0))
        val_q = np.sort(rng.choice(cand_q, size=min(args.n_val, len(cand_q)), replace=False))
        tr_q = np.flatnonzero((np.isin(fo, tr_srcs)) & (ylab5 >= 0))
        tr_sub = np.sort(rng.choice(tr_q, size=min(args.n_train, len(tr_q)), replace=False))

        # 3×3 冻结增强器 + 模块
        base = MultiScaleEnhancer(mode="single").to(dev)
        ck = torch.load(out / "models" / f"enh3x3_{held}_s42.pt", map_location="cpu")
        base.load_state_dict(ck["state_dict"])
        base.eval()
        for p in base.parameters():
            p.requires_grad = False

        torch.manual_seed(args.seed)
        mod = ModuleEnhancer(args.module).to(dev)
        head = nn.Linear(768, len(lab)).to(dev)
        opt = torch.optim.AdamW(list(mod.parameters()) + list(head.parameters()), lr=args.lr, weight_decay=1e-4)
        for p in mod.parameters():
            p.requires_grad = False
        mod.alpha.requires_grad = True
        rng2 = np.random.default_rng(args.seed)
        tr_all = np.flatnonzero(np.isin(src_all, tr_srcs))
        t0 = time.time()
        for step in range(args.steps):
            if step == args.warm:
                for p in mod.parameters():
                    p.requires_grad = True
            b = rng2.choice(tr_all, size=32, replace=False)
            pb = torch.tensor(np.asarray(patches[b], dtype=np.float32), device=dev)
            with torch.no_grad():
                pb, _ = base(pb)
            if mod.dual:
                # 单输入训练时用自身作为 reference（结构掩码/仿射的自条件）
                enh, _ = mod(pb, pb)
            else:
                enh, _ = mod(pb)
            lab_idx = torch.tensor([int(np.where(lab == v)[0][0]) if v in lab_set else -1 for v in y_all[b]], device=dev)
            keep = lab_idx >= 0
            loss = F.cross_entropy(head(enh.float().mean(1))[keep], lab_idx[keep])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        mod.eval()
        print(f"[{args.module}/{held}] val_src={val_src} train={tr_srcs} val_q={len(val_q)} "
              f"loss={float(loss):.4f} alpha={float(mod.alpha):.4f} {(time.time()-t0)/60:.1f}min", flush=True)

        # 证据：对 train_sub 与 val_q 都算模块证据（否则 MLP 训练/评估分布不一致）
        def compute_evidence(idx_list, tag):
            ev_ = np.zeros((len(idx_list), 5, 2), dtype=np.float32)
            with torch.no_grad():
                for idx_q, qi in enumerate(idx_list):
                    qp = torch.tensor(np.asarray(patches[int(q[qi])], dtype=np.float32), device=dev)[None]
                    qp, _ = base(qp)
                    for k in range(5):
                        sid = sup_by_fold[held][int(cand_cls[qi, k])]
                        sp = torch.tensor(np.asarray(patches[sid], dtype=np.float32), device=dev)
                        sp, _ = base(sp)
                        if mod.dual:
                            ref = sp.mean(0, keepdim=True)
                            qe, _ = mod(qp, ref)
                        else:
                            qe, _ = mod(qp)
                        fq = F.normalize(qe[0], dim=-1)
                        fs = F.normalize(sp, dim=-1)
                        sims = torch.einsum("nd,mjd->mnj", fq, fs)
                        free = 0.5 * (sims.max(dim=2).values.mean(1) + sims.max(dim=1).values.mean(1)).mean()
                        simw = sims * w_pos[0, 0]
                        posm = 0.5 * (simw.max(dim=2).values.mean(1) + simw.max(dim=1).values.mean(1)).mean()
                        ev_[idx_q, k, 0] = float(free)
                        ev_[idx_q, k, 1] = float(posm)
                    if (idx_q + 1) % 200 == 0:
                        print(f"  [{held}/{tag}] evidence {idx_q+1}/{len(idx_list)} {(time.time()-t0)/60:.1f}min", flush=True)
            return ev_

        ev = compute_evidence(val_q, "val")
        ev_tr = compute_evidence(tr_sub, "train")

        def feat(local, idx):
            rr = np.arange(len(idx))[:, None]
            return np.concatenate([
                np.stack([np.log(np.clip(p_c3[idx], 1e-12, None))[rr, top5[idx]],
                          np.log(np.clip(p_c3[idx][rr, top5[idx]], 1e-12, 1)),
                          comp["sim_med"][idx], comp["sim_pro"][idx],
                          comp["R_free"][idx], comp["R_pos"][idx]], axis=-1).astype(np.float64),
                local], axis=-1)

        res = {}
        for name, local_val, local_tr in (("A0_3x3", a1[val_q], a1[tr_sub]),
                                          (f"{args.module}", ev, ev_tr)):
            Fx = feat(local_val, val_q)
            Ftr = feat(local_tr, tr_sub)
            mu = Ftr.reshape(-1, Fx.shape[-1]).mean(0)
            sd = Ftr.reshape(-1, Fx.shape[-1]).std(0) + 1e-9
            ttr = ylab5[tr_sub]
            keep = ttr >= 0
            m = train_mlp((Ftr[keep] - mu) / sd, ttr[keep], seed=args.seed)
            with torch.no_grad():
                sc = m(torch.tensor((Fx - mu) / sd, dtype=torch.float32)).squeeze(-1).numpy()
            pred = cand_cls[val_q, sc.argmax(1)]
            res[name] = {"macro_f1": round(macro_f1(pred, y[val_q], lab), 6),
                         "top1": round(float((pred == y[val_q]).mean()), 6), "n": int(len(val_q))}
        res["delta_pp"] = round((res[args.module]["macro_f1"] - res["A0_3x3"]["macro_f1"]) * 100, 3)
        per_fold[held] = {"val_src": val_src, **res}
        print(f"[{args.module}/{held}] A0={res['A0_3x3']['macro_f1']:.4f} {args.module}={res[args.module]['macro_f1']:.4f} "
              f"Δ={res['delta_pp']:+.3f}pp", flush=True)

    deltas = [v["delta_pp"] for v in per_fold.values()]
    pos = sum(1 for dlt in deltas if dlt > 0)
    summary = {"module": args.module, "per_fold": per_fold,
               "mean_delta_pp": round(float(np.mean(deltas)), 3), "n_positive": pos, "n_folds": len(deltas),
               "a1_mean_macro": round(float(np.mean([v["A0_3x3"]["macro_f1"] for v in per_fold.values()])), 6),
               "module_mean_macro": round(float(np.mean([v[args.module]["macro_f1"] for v in per_fold.values()])), 6)}
    summary["pilot_pass"] = bool(summary["mean_delta_pp"] >= 0.3 and pos >= 2)
    summary["pilot_stop"] = bool(summary["mean_delta_pp"] <= 0)
    (out / "pilot" / f"pilot_{args.module}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_fold"}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
