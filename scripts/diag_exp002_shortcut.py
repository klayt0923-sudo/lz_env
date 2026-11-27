#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_003 Stage 0：`exp_002` 旧比较器短路归因（D1/D2/D3/D4）+ 三口径诊断。

D1 Global-only：打分器只看 [z; p_u−p_v]（删掉局部 f_uv）
D2 Local-only ：打分器只看 [f_uv; p_u−p_v]（删掉全局 z）
D3 Shuffle    ：用已训 B1，推理时随机打乱查询图 256 个 patch 的空间顺序
D4 Mask       ：用已训 B1，分别遮蔽「注意 Top-20% patch」与「随机 20% patch」

三口径（本文件定义，回执中同步给出）：
  PairOracleAcc      = 在 pred_top1 ≠ y 的样本上，P(δ(y, top1) > 0)  ← 决定性二选一准确率
  RecoverablePairAcc = 同上，但仅限 y ∈ C(x)（真正"可恢复"的错例）
  DeployableRescueRate = 完整零和残差重排序下 W→C 的比例（相对 N_wrong）
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_comparator as T
from models.pairwise_comparator import PairwiseSpatialComparator

NUM_CLASSES = 254
Z_DIM, P_DIM, HID = 512, 256, 256


# --------------------------------------------------------------------------- #
class Scorer(nn.Module):
    """mode='global' → 只用 [z, p_u−p_v]；mode='local' → 只用 [f_uv, p_u−p_v]。"""

    def __init__(self, mode: str):
        super().__init__()
        self.mode = mode
        self.patch_proj = nn.Sequential(nn.Linear(768, HID), nn.LayerNorm(HID))
        self.loc = nn.Sequential(nn.Linear(Z_DIM * 2, HID), nn.GELU(), nn.Linear(HID, HID))
        in_dim = (Z_DIM + Z_DIM) if mode == "global" else (HID + Z_DIM)
        self.head = nn.Sequential(nn.Linear(in_dim, HID), nn.GELU(), nn.Linear(HID, 1))

    def f_uv(self, patches, z, p_u, p_v):
        f_tilde = self.patch_proj(patches)
        q = self.loc(torch.cat([(p_u - p_v).abs(), p_u * p_v], dim=-1))
        a = F.softmax(torch.bmm(f_tilde, q.unsqueeze(-1)).squeeze(-1) / (HID ** 0.5), dim=-1)
        return torch.bmm(a.unsqueeze(1), f_tilde).squeeze(1)

    def g(self, patches, z, p_u, p_v):
        if self.mode == "global":
            inp = torch.cat([z, p_u - p_v], dim=-1)
        else:
            inp = torch.cat([self.f_uv(patches, z, p_u, p_v), p_u - p_v], dim=-1)
        return self.head(inp).squeeze(-1)

    def delta(self, patches, z, p_u, p_v):
        return 0.5 * (self.g(patches, z, p_u, p_v) - self.g(patches, z, p_v, p_u))


def _delta_of(model, patches, z, pu, pv):
    """兼容两种模型：Scorer（自带 .delta）与 PairwiseSpatialComparator（forward 返回 dict）。"""
    if hasattr(model, "delta"):
        return model.delta(patches, z, pu, pv)
    return model(patches, z, pu, pv)["delta"]


# --------------------------------------------------------------------------- #
def deltas_generic(model, patches: torch.Tensor, z: torch.Tensor, protos: torch.Tensor,
                   cands: List[List[int]], device, mode: str = "pairwise",
                   patch_fn=None) -> List[torch.Tensor]:
    out: List[torch.Tensor] = [None] * len(cands)  # type: ignore[list-item]
    with torch.no_grad():
        for i, c in enumerate(cands):
            K = len(c)
            pairs = [(a, b) for a in range(K) for b in range(a + 1, K)]
            bi = torch.tensor([p[0] for p in pairs], device=device)
            bj = torch.tensor([p[1] for p in pairs], device=device)
            pu = protos[torch.tensor([c[a] for a, _ in pairs], device=device)]
            pv = protos[torch.tensor([c[b] for _, b in pairs], device=device)]
            pi = patches[i:i + 1].expand(len(pairs), -1, -1).float().to(device)
            if patch_fn is not None:
                pi = patch_fn(pi, model, pu, pv)
            zz = z[i:i + 1].expand(len(pairs), -1).float().to(device)
            d = _delta_of(model, pi, zz, pu, pv)
            D = torch.zeros(K, K, device=device)
            D[bi, bj] = d
            D[bj, bi] = -d
            out[i] = D.cpu()
    return out


def rerank_metrics(logits: np.ndarray, cands: List[List[int]], deltas: List[torch.Tensor],
                   y: np.ndarray, alpha: float, T_star: float, masks) -> Dict[str, object]:
    pred = np.empty(len(y), dtype=np.int64)
    for i in range(len(y)):
        c = cands[i]
        zc = torch.tensor(logits[i, c], dtype=torch.float32)
        if deltas[i] is None or alpha == 0.0:
            sc = zc / T_star
        else:
            dm = deltas[i]
            if dm.device != zc.device:
                dm = dm.to(zc.device)
            sc, _ = T.zero_sum_candidate_rerank(zc, dm, T_star, alpha)
        pred[i] = int(c[int(torch.argmax(sc))])
    mf1, f1 = T.macro_f1(pred, y)
    base = logits.argmax(1)
    w2c = int(((base != y) & (pred == y)).sum())
    c2w = int(((base == y) & (pred != y)).sum())
    n_wrong = int((base != y).sum())
    return {"top1": round(float((pred == y).mean()), 4), "macro_f1": round(mf1, 4),
            "f1_head": round(float(f1[masks["Head"]].mean()), 4),
            "f1_medium": round(float(f1[masks["Medium"]].mean()), 4),
            "f1_tail": round(float(f1[masks["Tail"]].mean()), 4),
            "wrong2correct": w2c, "correct2wrong": c2w, "net": w2c - c2w,
            "rescue_rate": round(w2c / max(1, n_wrong), 4), "n_wrong": n_wrong}


def two_choice_acc(model, split: Dict, protos, device, mode: str, cands: List[List[int]],
                   patch_fn=None) -> Dict[str, float]:
    """P(δ(y, top1) > 0)，分别在全部错误样本与可恢复样本上统计。"""
    logits = split["logits"].numpy()
    y = split["y"].numpy()
    top1 = logits.argmax(1)
    wrong = top1 != y
    recoverable = np.array([int(y[i]) in cands[i] for i in range(len(y))]) & wrong
    pos = np.zeros(len(y), dtype=bool)
    with torch.no_grad():
        for i in np.flatnonzero(wrong):
            pi = split["patches"][i:i + 1].expand(2, -1, -1).float().to(device)
            zz = split["z"][i:i + 1].expand(2, -1).float().to(device)
            pu = protos[torch.tensor([int(y[i]), int(y[i])], device=device)]
            pv = protos[torch.tensor([int(top1[i]), int(y[i])], device=device)]
            if patch_fn is not None:
                pi = patch_fn(pi, model, pu, pv)
            d = _delta_of(model, pi, zz, pu, pv)
            pos[i] = bool(float(d[0]) > 0)
    return {"PairOracleAcc": round(float(pos[wrong].mean()), 4),
            "RecoverablePairAcc": round(float(pos[recoverable].mean()), 4) if recoverable.any() else float("nan"),
            "n_wrong": int(wrong.sum()), "n_recoverable": int(recoverable.sum())}


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="exp_002 短路归因")
    ap.add_argument("--cache", default="experiments/exp_002_comparator_and_gate3/cache")
    ap.add_argument("--splits", default="experiments/exp_002_comparator_and_gate3/splits")
    ap.add_argument("--b1", default="experiments/exp_002_comparator_and_gate3/results/best_B1.pt")
    ap.add_argument("--out", default="experiments/exp_003_complementary_evidence_probes/results")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dev = torch.device(args.device)
    cache, res = Path(args.cache), Path(args.out)
    res.mkdir(parents=True, exist_ok=True)
    T_star = 1.85

    protos_d = torch.load(cache / "protos.pt", map_location="cpu")
    protos = F.normalize(protos_d["protos"].float(), dim=-1).to(dev)
    masks = T.bucket_masks(protos_d["counts"])
    e_pair = json.loads((Path(args.splits) / "e_pair_fit.json").read_text(encoding="utf-8"))
    neigh: Dict[int, List[int]] = {}
    for e in e_pair["edges"]:
        neigh.setdefault(int(e["true_id"]), []).append(int(e["pred_id"]))

    fit = T.load_cache(cache, "pair_fit")
    ev = T.load_cache(cache, "val_rank_eval")
    cands_ev = T.build_candidates(ev["logits"].numpy(), e_pair)
    out: Dict[str, object] = {"definitions": {
        "PairOracleAcc": "P(delta(y_true, pred_top1) > 0) on samples where pred_top1 != y",
        "RecoverablePairAcc": "same but restricted to y_true in C(x) (recoverable errors)",
        "DeployableRescueRate": "W->C / N_wrong under full zero-sum rerank"}}

    def train_scorer(mode: str) -> Scorer:
        m = Scorer(mode).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-2)
        steps = max(1, fit["z"].shape[0] // args.batch)
        for ep in range(args.epochs):
            m.train()
            for _ in range(steps):
                idx = torch.randint(0, fit["z"].shape[0], (args.batch,))
                y = fit["y"][idx]
                logits = fit["logits"][idx]
                negs = []
                for b in range(args.batch):
                    yi = int(y[b])
                    pool = [int(c) for c in torch.argsort(-logits[b])[:10] if int(c) != yi][:3]
                    pool += neigh.get(yi, [])[:2]
                    if not pool:
                        pool = [int(torch.randint(0, NUM_CLASSES, (1,)))]
                    negs.append(pool[0] if np.random.rand() < 0.5 else pool[int(np.random.randint(len(pool)))])
                v = torch.tensor(negs)
                pu = protos[y.to(dev)]
                pv = protos[v.to(dev)]
                patches = fit["patches"][idx].float().to(dev)
                z = fit["z"][idx].float().to(dev)
                d = m.delta(patches, z, pu, pv)
                loss = F.softplus(0.5 - d).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            if (ep + 1) % 5 == 0:
                print(f"  [{mode}] epoch {ep+1} loss={float(loss):.4f}", flush=True)
        return m.eval()

    for mode in ("global", "local"):
        t0 = time.time()
        m = train_scorer(mode)
        acc = two_choice_acc(m, ev, protos, dev, mode, cands_ev)
        dl = deltas_generic(m, ev["patches"], ev["z"], protos, cands_ev, dev, mode=mode)
        rr = rerank_metrics(ev["logits"].numpy(), cands_ev, dl, ev["y"].numpy(), args.alpha, T_star, masks)
        key = "D1_global_only" if mode == "global" else "D2_local_only"
        out[key] = {**acc, **rr, "alpha": args.alpha, "minutes": round((time.time() - t0) / 60, 1)}
        print(f"[{key}] PairOracleAcc={acc['PairOracleAcc']:.4f} RecoverablePairAcc={acc['RecoverablePairAcc']:.4f} "
              f"rescue={rr['rescue_rate']:.4f} top1={rr['top1']:.4f} macro={rr['macro_f1']:.4f}", flush=True)

    # ---- D3/D4 基于已训 B1 ----
    b1 = PairwiseSpatialComparator().to(dev)
    ck = Path(args.b1)
    if ck.is_file():
        b1.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"])
        b1.eval()
        base_dl = T.deltas_for_candidates(b1, ev["patches"], ev["z"].float(), protos, cands_ev, dev)
        base_rr = rerank_metrics(ev["logits"].numpy(), cands_ev, base_dl, ev["y"].numpy(), args.alpha, T_star, masks)

        g = torch.Generator().manual_seed(0)
        perm = torch.randperm(256, generator=g)

        def shuffle_fn(pi, model, pu, pv):
            return pi[:, perm, :].to(pi.device)

        def mask_fn_top(pi, model, pu, pv):
            with torch.no_grad():
                a = model(pi, torch.zeros(pi.shape[0], 512, device=pi.device), pu, pv)["attn_256"]
            k = int(0.2 * a.shape[1])
            idx = a.topk(k, dim=1).indices
            pi = pi.clone()
            pi.scatter_(1, idx.unsqueeze(-1).expand(-1, -1, pi.shape[-1]), 0.0)
            return pi

        def mask_fn_rand(pi, model, pu, pv):
            k = int(0.2 * pi.shape[1])
            idx = torch.randint(0, pi.shape[1], (pi.shape[0], k), generator=g, device=pi.device)
            pi = pi.clone()
            pi.scatter_(1, idx.unsqueeze(-1).expand(-1, -1, pi.shape[-1]), 0.0)
            return pi

        for name, fn in (("D3_patch_shuffle", shuffle_fn), ("D4_mask_top20", mask_fn_top),
                         ("D4_mask_random20", mask_fn_rand)):
            # patch_fn 只影响注意计算 → 用简化的"打乱/遮蔽后重算 δ"
            dl = deltas_generic(b1, ev["patches"], ev["z"], protos, cands_ev, dev, mode="pairwise", patch_fn=fn)
            rr = rerank_metrics(ev["logits"].numpy(), cands_ev, dl, ev["y"].numpy(), args.alpha, T_star, masks)
            acc = two_choice_acc(b1, ev, protos, dev, "pairwise", cands_ev, patch_fn=fn)
            out[name] = {**acc, **rr, "alpha": args.alpha,
                         "delta_rescue_vs_B1": round(rr["rescue_rate"] - base_rr["rescue_rate"], 4)}
            print(f"[{name}] PairOracleAcc={acc['PairOracleAcc']:.4f} rescue={rr['rescue_rate']:.4f} "
                  f"(B1 base {base_rr['rescue_rate']:.4f})", flush=True)
        out["B1_reference"] = {**base_rr, "alpha": args.alpha}

    (res / "stage0_shortcut.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[stage0] → {res / 'stage0_shortcut.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
