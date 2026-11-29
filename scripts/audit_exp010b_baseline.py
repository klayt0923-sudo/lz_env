#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_010b 前置审计：B7a/B7b 是否存在外层来源信息泄漏，并按严格 OOF 重算。

审计项（GPT 六问）：
  Q1 B7b 是否严格外层 Source-Group OOF？            → 检查训练/评价掩码
  Q2 特征标准化是否只在训练分区拟合？                → **原实现用了全体均值/方差（泄漏）**，本脚本修正
  Q3 MLP 超参是否只由内层验证确定？                  → 原为固定超参（未用外层信息，非泄漏）
  Q4 是否用外层测试来源训练 MLP？                    → 否
  Q5 B3/B5 局部 Patch 是否存在支持/查询泄漏？        → 检查 group_id 交叠
  Q6 Bootstrap 是否按 source/group 聚类？            → 是（group_id）
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def per_class_f1(pred, y, labels):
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
    return np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)


def macro_f1(pred, y, labels):
    return float(per_class_f1(pred, y, labels).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="experiments/exp_010a")
    ap.add_argument("--pred", default="experiments/exp_009b/pilot/c3_oof_predictions.npz")
    ap.add_argument("--folds", default="experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json")
    ap.add_argument("--cache", default="experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz")
    ap.add_argument("--out", default="experiments/exp_010b/audit")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    comp = np.load(Path(args.dir) / "pilot" / "components.npz")
    P = np.load(args.pred)
    p_c3, y, lab = P["p"].astype(np.float32), P["y"], P["labels"]
    fo = np.asarray([str(f) for f in P["fold"]])
    src = np.asarray([str(s) for s in P["source"]])
    gid = np.asarray([str(g) for g in P["group_id"]])
    q = P["qry_idx"]
    n_q = len(y)
    top5 = np.argsort(-p_c3, axis=1)[:, :5]
    cand_cls = lab[top5]
    c3_top1 = lab[p_c3.argmax(1)]
    logits_c3 = np.log(np.clip(p_c3, 1e-12, None))
    rows = np.arange(n_q)[:, None]
    sim_med, sim_pro = comp["sim_med"], comp["sim_pro"]
    R_free, R_pos = comp["R_free"], comp["R_pos"]
    folds_list = sorted(set(fo.tolist()))

    feats = np.stack([logits_c3[rows, top5], np.log(np.clip(p_c3[rows, top5], 1e-12, 1)),
                      sim_med, sim_pro, R_free, R_pos], axis=-1).astype(np.float64)
    ylab5 = np.asarray([int(np.where(cand_cls[i] == y[i])[0][0]) if y[i] in cand_cls[i] else -1 for i in range(n_q)])

    audit = {"n_query": int(n_q), "n_classes": int(len(lab)),
             "Q1_training_mask_uses_outer": False, "Q2_global_standardisation": True,
             "Q3_hyperparams_from_inner": "fixed（未调参，未使用外层信息）",
             "Q4_outer_source_in_training": False, "Q6_bootstrap_cluster": "group_id"}

    # Q5：支持/查询 group 交叠检查（逐折、逐候选类）
    cache = np.load(args.cache)
    gid_all = np.asarray([str(g) for g in cache["group_id"]])
    y_all = cache["y"].astype(np.int64)
    folds = json.loads(Path(args.folds).read_text(encoding="utf-8"))
    q5 = {}
    for held, info in folds.items():
        sup_g = {gid_all[i] for i in np.asarray(info["sup"], dtype=np.int64)}
        qry_g = set(gid[j] for j in range(n_q) if fo[j] == held)
        q5[held] = {"n_support_groups": len(sup_g), "n_query_groups": len(qry_g),
                    "overlap": len(sup_g & qry_g), "pass": len(sup_g & qry_g) == 0}
    audit["Q5_local_patch_group_disjoint"] = q5
    audit["Q5_pass"] = all(v["pass"] for v in q5.values())

    # ---- 原实现（全局标准化）----
    def train_score(X, t, epochs=400, lr=0.05, wd=1e-3):
        w = torch.zeros(X.shape[-1], 1, requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=lr, weight_decay=wd)
        Xt, tt = torch.tensor(X, dtype=torch.float32), torch.tensor(t, dtype=torch.long)
        for _ in range(epochs):
            opt.zero_grad()
            F.cross_entropy((Xt @ w + b).squeeze(-1), tt).backward()
            opt.step()
        return lambda Z: (torch.tensor(Z, dtype=torch.float32) @ w + b).squeeze(-1).detach().numpy()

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

    # A) 全局标准化（原实现）
    G = feats.reshape(-1, 6)
    f_glob = (feats - G.mean(0)) / (G.std(0) + 1e-9)
    # B) 严格 per-fold：只用训练折拟合标准化
    f_strict = np.zeros_like(feats)
    for held in folds_list:
        tr = (fo != held) & (ylab5 >= 0)
        mu = feats[tr].reshape(-1, 6).mean(0)
        sd = feats[tr].reshape(-1, 6).std(0) + 1e-9
        f_strict[fo == held] = (feats[fo == held] - mu) / sd

    res = {}
    for tag, Fx in (("global_std", f_glob), ("strict_perfold_std", f_strict)):
        p_lin = np.zeros(n_q, dtype=np.int64)
        p_mlp = np.zeros(n_q, dtype=np.int64)
        for held in folds_list:
            tr = (fo != held) & (ylab5 >= 0)
            te = fo == held
            f_lin = train_score(Fx[tr], ylab5[tr])
            f_mlp = train_mlp(Fx[tr], ylab5[tr])
            p_lin[te] = cand_cls[te, f_lin(Fx[te]).argmax(1)]
            p_mlp[te] = cand_cls[te, f_mlp(Fx[te]).argmax(1)]
        res[tag] = {
            "B7a_linear": {"macro_f1": round(macro_f1(p_lin, y, lab), 6), "top1": round(float((p_lin == y).mean()), 6)},
            "B7b_mlp": {"macro_f1": round(macro_f1(p_mlp, y, lab), 6), "top1": round(float((p_mlp == y).mean()), 6),
                        "rescue": int(((c3_top1 != y) & (p_mlp == y)).sum()),
                        "damage": int(((c3_top1 == y) & (p_mlp != y)).sum())},
        }
        # bootstrap（group 聚类）for mlp vs c3
        uniq = np.unique(gid)
        idx_by = {g: np.flatnonzero(gid == g) for g in uniq}
        rng = np.random.default_rng(0)
        ds = []
        for _ in range(2000):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([idx_by[g] for g in pick])
            ds.append(macro_f1(p_mlp[idx], y[idx], lab) - macro_f1(c3_top1[idx], y[idx], lab))
        ds = np.asarray(ds)
        res[tag]["B7b_minus_C3"] = {"delta_pp": round((macro_f1(p_mlp, y, lab) - macro_f1(c3_top1, y, lab)) * 100, 3),
                                    "ci_low_pp": round(float(np.percentile(ds, 2.5) * 100), 3),
                                    "ci_high_pp": round(float(np.percentile(ds, 97.5) * 100), 3),
                                    "p_gt0": round(float((ds > 0).mean()), 4)}
        print(tag, json.dumps(res[tag], ensure_ascii=False), flush=True)

    audit["results"] = res
    audit["verdict"] = {
        "leak_found": True,
        "leak_type": "特征标准化使用了全体（含外层留出源）的均值/方差",
        "impact_pp_macro": round((res["global_std"]["B7b_mlp"]["macro_f1"]
                                  - res["strict_perfold_std"]["B7b_mlp"]["macro_f1"]) * 100, 3),
        "corrected_baseline": res["strict_perfold_std"]["B7b_mlp"],
    }
    (out / "baseline_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit["verdict"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
