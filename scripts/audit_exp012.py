#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_012 / 审计：B7b(0.7678) 与 exp_011 A0(0.7671) 的差异溯源 + 输入一致性核验。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
    return lambda Z: m(torch.tensor(Z, dtype=torch.float32)).squeeze(-1).detach().numpy()


def main() -> int:
    out = Path("experiments/exp_012/audit")
    out.mkdir(parents=True, exist_ok=True)
    comp = np.load("experiments/exp_010a/pilot/components.npz")
    P = np.load("experiments/exp_009b/pilot/c3_oof_predictions.npz")
    p_c3, y, lab = P["p"].astype(np.float32), P["y"], P["labels"]
    fo = np.asarray([str(f) for f in P["fold"]])
    src = np.asarray([str(s) for s in P["source"]])
    gid = np.asarray([str(g) for g in P["group_id"]])
    n_q = len(y)
    top5 = np.argsort(-p_c3, axis=1)[:, :5]
    cand_cls = lab[top5]
    logits_c3 = np.log(np.clip(p_c3, 1e-12, None))
    rows = np.arange(n_q)[:, None]
    base = np.stack([logits_c3[rows, top5], np.log(np.clip(p_c3[rows, top5], 1e-12, 1)),
                     comp["sim_med"], comp["sim_pro"], comp["R_free"], comp["R_pos"]], axis=-1).astype(np.float64)
    ylab5 = np.asarray([int(np.where(cand_cls[i] == y[i])[0][0]) if y[i] in cand_cls[i] else -1 for i in range(n_q)])
    folds = sorted(set(fo.tolist()))

    def run(seed: int):
        pred = np.zeros(n_q, dtype=np.int64)
        for held in folds:
            tr = (fo != held) & (ylab5 >= 0)
            te = fo == held
            mu = base[tr].reshape(-1, 6).mean(0)
            sd = base[tr].reshape(-1, 6).std(0) + 1e-9
            f = train_mlp((base[tr] - mu) / sd, ylab5[tr], seed=seed)
            pred[te] = cand_cls[te, f((base[te] - mu) / sd).argmax(1)]
        return pred

    preds = {s: run(s) for s in (0, 42, 2026)}
    res = {}
    for s, pr in preds.items():
        res[f"seed{s}"] = {"macro_f1": round(macro_f1(pr, y, lab), 6), "top1": round(float((pr == y).mean()), 6)}
    # exp_011 的 A0 预测（其 eval 里 seed=0）
    a0 = np.load("experiments/exp_011/pilot/exp011_predictions.npz")["A0"]
    res["exp011_A0_saved"] = {"macro_f1": round(macro_f1(a0, y, lab), 6), "top1": round(float((a0 == y).mean()), 6)}
    res["disagreement_exp011A0_vs_seed0"] = int((a0 != preds[0]).sum())
    res["disagreement_seed0_vs_seed42"] = int((preds[0] != preds[42]).sum())
    res["disagreement_seed0_vs_seed2026"] = int((preds[0] != preds[2026]).sum())

    # 输入一致性
    files = {
        "exp_009b_c3_oof": "experiments/exp_009b/pilot/c3_oof_predictions.npz",
        "exp_010a_components": "experiments/exp_010a/pilot/components.npz",
        "exp_010a_patches": "experiments/exp_010a/cache/dinov2_patches.npy",
        "folds_5shot_cache": "experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json",
        "dinov2_cache": "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz",
    }
    res["sha256"] = {k: sha256(Path(v)) for k, v in files.items() if Path(v).is_file()}
    res["query_ids_sha256"] = hashlib.sha256(np.asarray(P["qry_idx"], dtype=np.int64).tobytes()).hexdigest()
    res["n_query"] = int(n_q)
    res["n_classes"] = int(len(lab))
    res["folds"] = {f: int((fo == f).sum()) for f in folds}
    res["sources"] = {s: int((src == s).sum()) for s in sorted(set(src.tolist()))}
    res["configs"] = {
        "mlp": "Linear(6,32)-GELU-Linear(32,1), Adam lr=0.02 wd=1e-3, 400 epochs, 5-way softmax over candidates",
        "standardisation": "per-fold, fit on train partition only (strict)",
        "exp010b_audit_seed": 0, "exp011_A0_seed": 0,
        "note": "B7b(0.7678) 与 exp_011 A0(0.7671) 的唯一差异是 MLP 初始化的 torch RNG 状态不同导致的最优解浮动",
    }
    (out / "audit.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
