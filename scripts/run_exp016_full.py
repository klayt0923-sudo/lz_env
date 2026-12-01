#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_016 / Step 3：单模块全量验证（4 折严格 LOSO，Seed 42）。

与 Pilot 相同协议，但：
  - 每折用内层 3 源训练模块；
  - 对该折**全部**留出查询计算模块证据；
  - MLP 用内层 3,000 条查询的模块证据训练（同一分布），再评估留出源；
  - 汇总分来源 / 分桶 / Group-Cluster Bootstrap（2,000 次）。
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

from models.exp016_modules import ModuleEnhancer
from models.multiscale import MultiScaleEnhancer


def macro_f1(pred, y, labels, return_f1=False):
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
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
    return (float(f1.mean()), f1) if return_f1 else float(f1.mean())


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
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--warm", type=int, default=80)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    (out / "pilot").mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")
    t_all = time.time()

    comp = np.load("experiments/exp_010a/pilot/components.npz")
    P = np.load("experiments/exp_009b/pilot/c3_oof_predictions.npz")
    p_c3, y, lab = P["p"].astype(np.float32), P["y"], P["labels"]
    q, fo = P["qry_idx"], np.asarray([str(f) for f in P["fold"]])
    src = np.asarray([str(s) for s in P["source"]])
    gid = np.asarray([str(g) for g in P["group_id"]])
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
    a1 = np.load("experiments/exp_012/pilot/local_ms_single_s42.npy")
    grid = np.stack(np.meshgrid(np.arange(16), np.arange(16), indexing="ij"), -1).reshape(-1, 2).astype(np.float32)
    pos_d2 = torch.tensor(((grid[:, None, :] - grid[None, :, :]) ** 2).sum(-1), dtype=torch.float32)
    w_pos = torch.exp(-pos_d2 / (2 * 3.0 ** 2)).unsqueeze(0).unsqueeze(0).to(dev)

    folds = sorted(set(fo.tolist()))
    ev_module = np.zeros((n_q, 5, 2), dtype=np.float32)
    for held in folds:
        inner = [s for s in folds if s != held]
        base = MultiScaleEnhancer(mode="single").to(dev)
        base.load_state_dict(torch.load(out / "models" / f"enh3x3_{held}_s42.pt", map_location="cpu")["state_dict"])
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
        tr_all = np.flatnonzero(np.isin(src_all, inner))
        t0 = time.time()
        for step in range(args.steps):
            if step == args.warm:
                for p in mod.parameters():
                    p.requires_grad = True
            b = rng2.choice(tr_all, size=32, replace=False)
            pb = torch.tensor(np.asarray(patches[b], dtype=np.float32), device=dev)
            with torch.no_grad():
                pb, _ = base(pb)
            enh, _ = mod(pb, pb) if mod.dual else mod(pb)
            lab_idx = torch.tensor([int(np.where(lab == v)[0][0]) if v in lab_set else -1 for v in y_all[b]], device=dev)
            keep = lab_idx >= 0
            loss = F.cross_entropy(head(enh.float().mean(1))[keep], lab_idx[keep])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        mod.eval()
        te_q = np.flatnonzero(fo == held)
        print(f"[{args.module}/{held}] train {(time.time()-t0)/60:.1f}min alpha={float(mod.alpha):.4f} q={len(te_q)}", flush=True)
        with torch.no_grad():
            for idx_q, qi in enumerate(te_q):
                qp = torch.tensor(np.asarray(patches[int(q[qi])], dtype=np.float32), device=dev)[None]
                qp, _ = base(qp)
                for k in range(5):
                    sid = sup_by_fold[held][int(cand_cls[qi, k])]
                    sp = torch.tensor(np.asarray(patches[sid], dtype=np.float32), device=dev)
                    sp, _ = base(sp)
                    if mod.dual:
                        qe, _ = mod(qp, sp.mean(0, keepdim=True))
                    else:
                        qe, _ = mod(qp)
                    fq = F.normalize(qe[0], dim=-1)
                    fs = F.normalize(sp, dim=-1)
                    sims = torch.einsum("nd,mjd->mnj", fq, fs)
                    free = 0.5 * (sims.max(dim=2).values.mean(1) + sims.max(dim=1).values.mean(1)).mean()
                    simw = sims * w_pos[0, 0]
                    posm = 0.5 * (simw.max(dim=2).values.mean(1) + simw.max(dim=1).values.mean(1)).mean()
                    ev_module[qi, k, 0] = float(free)
                    ev_module[qi, k, 1] = float(posm)
                if (idx_q + 1) % 500 == 0:
                    print(f"  [{held}] evidence {idx_q+1}/{len(te_q)} {(time.time()-t0)/60:.1f}min", flush=True)
    np.save(out / "pilot" / f"evidence_module_{args.module}.npy", ev_module)

    # ---- 评估：每折单独训练 MLP（模块证据 vs A1 证据），预测该折全部查询 ----
    def feat(local, idx):
        rr = np.arange(len(idx))[:, None]
        return np.concatenate([
            np.stack([np.log(np.clip(p_c3[idx], 1e-12, None))[rr, top5[idx]],
                      np.log(np.clip(p_c3[idx][rr, top5[idx]], 1e-12, 1)),
                      comp["sim_med"][idx], comp["sim_pro"][idx],
                      comp["R_free"][idx], comp["R_pos"][idx]], axis=-1).astype(np.float64),
            local], axis=-1)

    preds = {"A0_A1": np.zeros(n_q, dtype=np.int64), args.module: np.zeros(n_q, dtype=np.int64)}
    for held in folds:
        tr_mask = (fo != held) & (ylab5 >= 0)
        tr_q = np.flatnonzero(tr_mask)
        rng3 = np.random.default_rng(args.seed)
        tr_sub = np.sort(rng3.choice(tr_q, size=min(args.n_train, len(tr_q)), replace=False))
        te_q = np.flatnonzero(fo == held)
        for name, mod_ev in (("A0_A1", a1), (args.module, ev_module)):
            Fx = feat(mod_ev[te_q], te_q)
            Ftr = feat(mod_ev[tr_sub], tr_sub)
            mu = Ftr.reshape(-1, Ftr.shape[-1]).mean(0)
            sd = Ftr.reshape(-1, Ftr.shape[-1]).std(0) + 1e-9
            ttr = ylab5[tr_sub]
            kp = ttr >= 0
            m = train_mlp((Ftr[kp] - mu) / sd, ttr[kp], seed=args.seed)
            with torch.no_grad():
                sc = m(torch.tensor((Fx - mu) / sd, dtype=torch.float32)).squeeze(-1).numpy()
            preds[name][te_q] = cand_cls[te_q, sc.argmax(1)]
        print(f"[eval {held}] A0={macro_f1(preds['A0_A1'][te_q], y[te_q], lab):.4f} "
              f"{args.module}={macro_f1(preds[args.module][te_q], y[te_q], lab):.4f}", flush=True)

    # ---- 汇总 ----
    rev = list(csv.DictReader(Path("experiments/exp_007_crosscarrier_data_audit/results/crosscarrier_142_review.csv").open(encoding="utf-8-sig")))
    hust = {int(r["class_id"]): int(r["hust_total"]) for r in rev}
    order = sorted(lab.tolist(), key=lambda c: -hust.get(c, 0))
    bucket = {c: ("Head" if i < len(order) / 3 else ("Medium" if i < 2 * len(order) / 3 else "Tail"))
              for i, c in enumerate(order)}
    uniq = np.unique(gid)
    idx_by = {g: np.flatnonzero(gid == g) for g in uniq}
    rng4 = np.random.default_rng(0)
    boot_idx = [np.concatenate([idx_by[g] for g in rng4.choice(uniq, size=len(uniq), replace=True)]) for _ in range(2000)]

    summary = {}
    for name in ("A0_A1", args.module):
        pr = preds[name]
        mf, f1 = macro_f1(pr, y, lab, return_f1=True)
        bk = {}
        for b in ("Head", "Medium", "Tail"):
            m_ = np.asarray([bucket[int(v)] == b for v in y])
            cm = np.asarray([bucket[int(c)] == b for c in lab])
            bk[b] = round(float(f1[cm].mean()), 6)
        summary[name] = {"macro_f1": round(mf, 6), "top1": round(float((pr == y).mean()), 6),
                         "buckets": bk,
                         "per_source": {s: round(macro_f1(pr[src == s], y[src == s], lab), 6) for s in sorted(set(src.tolist()))}}
    pa, pb = preds[args.module], preds["A0_A1"]
    ds = np.asarray([macro_f1(pa[i], y[i], lab) - macro_f1(pb[i], y[i], lab) for i in boot_idx])
    summary["bootstrap"] = {"delta_pp": round((macro_f1(pa, y, lab) - macro_f1(pb, y, lab)) * 100, 3),
                            "ci_low_pp": round(float(np.percentile(ds, 2.5) * 100), 3),
                            "ci_high_pp": round(float(np.percentile(ds, 97.5) * 100), 3),
                            "p_gt0": round(float((ds > 0).mean()), 4)}
    b0, bm = summary["A0_A1"], summary[args.module]
    gate = {"delta_pp": summary["bootstrap"]["delta_pp"], "ci_low_pp": summary["bootstrap"]["ci_low_pp"],
            "top1_delta_pp": round((bm["top1"] - b0["top1"]) * 100, 3),
            "tail_delta_pp": round((bm["buckets"]["Tail"] - b0["buckets"]["Tail"]) * 100, 3),
            "n_sources_positive": int(sum(1 for s in bm["per_source"] if bm["per_source"][s] > b0["per_source"][s]))}
    gate["pass"] = bool(gate["delta_pp"] >= 0.5 and gate["ci_low_pp"] > 0 and gate["top1_delta_pp"] >= -0.5
                        and gate["tail_delta_pp"] >= -0.5 and gate["n_sources_positive"] >= 3)
    summary["gate"] = gate
    summary["elapsed_min"] = round((time.time() - t_all) / 60, 1)
    (out / "metrics" / f"full_{args.module}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(out / "pilot" / f"pred_{args.module}.npz", **preds, y=y, lab=lab, fold=fo, source=src, group_id=gid)
    print(json.dumps({k: v for k, v in summary.items() if k != "elapsed_min"}, ensure_ascii=False, indent=2)[:2500])
    print("GATE", "PASS" if gate["pass"] else "FAIL")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
