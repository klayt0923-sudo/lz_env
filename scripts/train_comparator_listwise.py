#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_002b：listwise 重排序训练（直接优化下游 rerank 目标，替代 pairwise margin）。

诊断发现 pairwise margin 训出的 δ 在决定性比较上 acc_wrong≈0.41（低于随机），
说明"单独把 δ(y,v) 推高"并不能保证候选集内的排序正确。这里改为 listwise：
    对每张图构造候选集 C = {y} ∪ {3 个难负类}
    s_c = z_c / T* + α_fix * (1/K) Σ_{v≠c} tanh(δ(c, v))
    L = CE(s, y 在 C 中的位置)
直接优化"真实类在候选集内排第一"。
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
from models.pairwise_comparator import PairwiseSpatialComparator, self_test


def main() -> int:
    ap = argparse.ArgumentParser(description="listwise 重排序训练")
    ap.add_argument("--variant", default="B1L")
    ap.add_argument("--cache", default="experiments/exp_002_comparator_and_gate3/cache")
    ap.add_argument("--splits", default="experiments/exp_002_comparator_and_gate3/splits")
    ap.add_argument("--out", default="experiments/exp_002_comparator_and_gate3/results")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--k-neg", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--alpha-fix", type=float, default=1.0, help="训练期融合强度（固定）")
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--dev-subset", type=int, default=320)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)
    cache, res = Path(args.cache), Path(args.out)
    res.mkdir(parents=True, exist_ok=True)

    errs = self_test("cpu")
    print(f"[assert] 数学性质误差 { {k: f'{v:.1e}' for k, v in errs.items()} }")

    protos_d = torch.load(cache / "protos.pt", map_location="cpu")
    protos = F.normalize(protos_d["protos"].float(), dim=-1).to(dev)
    masks = T.bucket_masks(protos_d["counts"])
    e_pair = json.loads((Path(args.splits) / "e_pair_fit.json").read_text(encoding="utf-8"))

    fit = T.load_cache(cache, "pair_fit")
    devset = T.load_cache(cache, "pair_dev")
    if devset["z"].shape[0] > args.dev_subset:
        rng = np.random.default_rng(0)
        sel = np.sort(rng.choice(devset["z"].shape[0], size=args.dev_subset, replace=False))
        st = torch.as_tensor(sel, dtype=torch.long)
        devset = {k: (v[st] if isinstance(v, torch.Tensor) else [v[int(i)] for i in sel])
                  for k, v in devset.items()}

    neigh: Dict[int, List[int]] = {}
    for e in e_pair["edges"]:
        neigh.setdefault(int(e["true_id"]), []).append(int(e["pred_id"]))

    model = PairwiseSpatialComparator().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    K = 1 + args.k_neg
    steps = max(1, fit["z"].shape[0] // args.batch)
    print(f"[{args.variant}] pair_fit={fit['z'].shape[0]} steps/ep={steps} K={K}")

    def build_batch(rec: Dict, bs: int):
        idx = torch.randint(0, rec["z"].shape[0], (bs,))
        y = rec["y"][idx]
        logits = rec["logits"][idx]
        cands: List[List[int]] = []
        for b in range(bs):
            yi = int(y[b])
            pool: List[int] = []
            for c in torch.argsort(-logits[b])[:10].tolist():
                if int(c) != yi:
                    pool.append(int(c))
            for c in neigh.get(yi, []):
                if c != yi and c not in pool:
                    pool.append(int(c))
            while len(pool) < args.k_neg:
                c = int(torch.randint(0, 254, (1,)))
                if c != yi:
                    pool.append(c)
            cands.append([yi] + pool[: args.k_neg])
        return idx, y, torch.as_tensor(cands)          # [B,K]

    best_dev, hist = -1e9, []
    ckpt = res / f"ckpt_{args.variant}.pt"

    for epoch in range(args.epochs):
        model.train()
        tot = 0.0
        for _ in range(steps):
            idx, y, cand = build_batch(fit, args.batch)
            B = cand.shape[0]
            # 组织所有 (c, v) 对：B*K*(K-1)/2 个无序对
            pairs = [(b, a, c) for b in range(B) for a in range(K) for c in range(a + 1, K)]
            bi = torch.tensor([p[0] for p in pairs])
            ai = torch.tensor([p[1] for p in pairs])
            ci = torch.tensor([p[2] for p in pairs])
            pu = protos[cand[bi, ai].to(dev)]
            pv = protos[cand[bi, ci].to(dev)]
            patches = fit["patches"][idx][bi].float().to(dev)
            z = fit["z"][idx][bi].float().to(dev)
            d = model(patches, z, pu, pv)["delta"]

            D = torch.zeros(B, K, K, device=dev)
            D[bi, ai, ci] = d
            D[bi, ci, ai] = -d
            Dt = torch.tanh(D)
            r = Dt.mean(dim=2)                          # 均匀权重下的残差
            zc = fit["logits"][idx].gather(1, cand).to(dev) / 1.85
            scores = zc + args.alpha_fix * r
            loss = F.cross_entropy(scores, torch.zeros(B, dtype=torch.long, device=dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss)

        model.eval()
        rank = T.dev_ranking_acc(model, devset, protos, dev)
        score = rank["acc_all"] if rank["acc_all"] > 0 else rank["acc_wrong"] * 0.19
        print(f"[{args.variant}] epoch {epoch} loss={tot/steps:.4f} "
              f"dev_rank_acc_wrong={rank['acc_wrong']:.4f} (all={rank['acc_all']:.4f})", flush=True)
        torch.save({"model": model.state_dict(), "epoch": epoch, "best_dev": max(best_dev, score)}, ckpt)
        if score > best_dev:
            best_dev = score
            torch.save({"model": model.state_dict(), "epoch": epoch, "best_dev": best_dev},
                       res / f"best_{args.variant}.pt")
        hist.append(score)
        if len(hist) > args.patience and max(hist[-args.patience:]) <= hist[0]:
            print(f"[{args.variant}] early stop at epoch {epoch}")
            break

    # ---- 评估 ----
    bp = res / f"best_{args.variant}.pt"
    if bp.is_file():
        model.load_state_dict(torch.load(bp, map_location="cpu", weights_only=False)["model"])
    model.eval()
    tune = T.load_cache(cache, "val_rank_tune")
    ev = T.load_cache(cache, "val_rank_eval")
    T_star = 1.85
    c_tune = T.build_candidates(tune["logits"].numpy(), e_pair)
    c_ev = T.build_candidates(ev["logits"].numpy(), e_pair)
    d_tune = T.deltas_for_candidates(model, tune["patches"], tune["z"].float(), protos, c_tune, dev)
    d_ev = T.deltas_for_candidates(model, ev["patches"], ev["z"].float(), protos, c_ev, dev)
    scan = []
    for a in T.ALPHAS:
        r = T.evaluate_variant(args.variant, tune["logits"].numpy(), c_tune, d_tune,
                               tune["y"].numpy(), a, T_star, masks, 0.0)
        scan.append({"alpha": a, "tune_macro_f1": r["macro_f1"], "tune_top1": r["top1"]})
    alpha_star = max(scan, key=lambda s: s["tune_macro_f1"])["alpha"]
    out = T.evaluate_variant(args.variant, ev["logits"].numpy(), c_ev, d_ev, ev["y"].numpy(),
                             alpha_star, T_star, masks, 0.0)

    y = ev["y"].numpy()
    pred0 = ev["logits"].numpy().argmax(1)
    pred = []
    for i in range(len(y)):
        c = c_ev[i]
        zc = torch.tensor(ev["logits"].numpy()[i, c], dtype=torch.float32)
        if d_ev[i] is None or alpha_star == 0.0:
            sc = zc / T_star
        else:
            dm = d_ev[i].to(zc.device)
            sc, _ = T.zero_sum_candidate_rerank(zc, dm, T_star, alpha_star)
        pred.append(int(c[int(torch.argmax(sc))]))
    pred = np.asarray(pred)
    w2c = int(((pred0 != y) & (pred == y)).sum())
    c2w = int(((pred0 == y) & (pred != y)).sum())
    out.update({"alpha_star": alpha_star, "wrong2correct": w2c, "correct2wrong": c2w,
                "net_correction": w2c - c2w, "n_eval": int(len(y)),
                "alpha_scan_tune": scan, "dev_curve": hist,
                "comparator_params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
                "loss": "listwise"})
    (res / f"{args.variant}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    b0 = json.loads((res / "B0.json").read_text(encoding="utf-8"))
    print(f"[{args.variant}] α*={alpha_star}: top1 {b0['top1']:.4f}→{out['top1']:.4f}  "
          f"macroF1 {b0['macro_f1']:.4f}→{out['macro_f1']:.4f}  W→C={w2c} C→W={c2w} net={w2c-c2w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
