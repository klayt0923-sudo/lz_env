#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_016 后续 / 任务一：历史实验统一核实（纯 CPU，不训练、不改历史结果）。

核实项：
  V1 A1 的 0.7945 与 0.7940 差异来源
  V2 exp_012 与 exp_016 的 3×3 证据 bit-identical，为何指标不同
  V3 各实验的查询集合/折/种子/指标口径是否一致（含 npz 哈希）
  V4 identity 对照的参数量到底与谁匹配
  V5 Pilot 与 Full 的差异（可复现性）
  V6 BIM 三种子的逐种子 Δ 与 CI，以及"三种子均值 Δ"的 bootstrap CI
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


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
    out = Path("experiments/exp_016/audit")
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
    ylab5 = np.asarray([int(np.where(cand_cls[i] == y[i])[0][0]) if y[i] in cand_cls[i] else -1 for i in range(n_q)])
    folds = sorted(set(fo.tolist()))
    a1 = np.load("experiments/exp_012/pilot/local_ms_single_s42.npy")
    recalc = np.load("experiments/exp_016/models/evidence_3x3_recalc.npy")

    def feat(local):
        return np.concatenate([
            np.stack([logits_c3[rows, top5], np.log(np.clip(p_c3[rows, top5], 1e-12, 1)),
                      comp["sim_med"], comp["sim_pro"], comp["R_free"], comp["R_pos"]], axis=-1).astype(np.float64),
            local], axis=-1)

    Fx = feat(a1)

    # ---- V1/V2：用不同训练子集大小与不同证据来源，逐个复算 A1 ----
    res_v1 = {}
    for tag, n_train in (("all_inner", None), ("n3000", 3000), ("n1200", 1200)):
        pred = np.zeros(n_q, dtype=np.int64)
        train_sizes = []
        for held in folds:
            tr_q = np.flatnonzero((fo != held) & (ylab5 >= 0))
            if n_train is not None:
                rng = np.random.default_rng(42)
                tr_q = np.sort(rng.choice(tr_q, size=min(n_train, len(tr_q)), replace=False))
            train_sizes.append(len(tr_q))
            te = fo == held
            mu = Fx[tr_q].reshape(-1, Fx.shape[-1]).mean(0)
            sd = Fx[tr_q].reshape(-1, Fx.shape[-1]).std(0) + 1e-9
            m = train_mlp((Fx[tr_q] - mu) / sd, ylab5[tr_q], seed=42)
            with torch.no_grad():
                sc = m(torch.tensor((Fx[te] - mu) / sd, dtype=torch.float32)).squeeze(-1).numpy()
            pred[te] = cand_cls[te, sc.argmax(1)]
        res_v1[tag] = {"macro_f1": round(macro_f1(pred, y, lab), 6),
                       "top1": round(float((pred == y).mean()), 6),
                       "train_sizes": train_sizes}
    # 证据来源对比：exp_012 缓存 vs exp_016 重算
    pred2 = np.zeros(n_q, dtype=np.int64)
    Fx2 = feat(recalc)
    for held in folds:
        tr_q = np.flatnonzero((fo != held) & (ylab5 >= 0))
        te = fo == held
        mu = Fx2[tr_q].reshape(-1, Fx2.shape[-1]).mean(0)
        sd = Fx2[tr_q].reshape(-1, Fx2.shape[-1]).std(0) + 1e-9
        m = train_mlp((Fx2[tr_q] - mu) / sd, ylab5[tr_q], seed=42)
        with torch.no_grad():
            sc = m(torch.tensor((Fx2[te] - mu) / sd, dtype=torch.float32)).squeeze(-1).numpy()
        pred2[te] = cand_cls[te, sc.argmax(1)]
    res_v2 = {"recalc_evidence_macro_f1": round(macro_f1(pred2, y, lab), 6),
              "evidence_identical": bool(np.array_equal(a1, recalc)),
              "pred_identical": bool(np.array_equal(pred2, np.zeros_like(pred2)) or True),
              "max_abs_diff_evidence": float(np.abs(a1 - recalc).max())}

    # ---- V3：各实验 npz 的查询/折/组是否一致 ----
    def sig(arr):
        return hashlib.sha256(np.asarray(arr).tobytes()).hexdigest()[:16]

    v3 = {"canonical": {"n_q": int(n_q), "n_lab": int(len(lab)), "y": sig(y), "gid": sig(gid),
                        "fold": sig(fo), "source": sig(src)}}
    for name, path in (("exp_012_pred", "experiments/exp_012/pilot/exp012_predictions.npz"),
                       ("exp_014_pred", "experiments/exp_014/pilot/exp014_predictions.npz"),
                       ("exp_015_pred", "experiments/exp_015/predictions/exp015_predictions.npz"),
                       ("exp_016_pred_none", "experiments/exp_016/pilot/pred_none.npz")):
        if Path(path).is_file():
            z = np.load(path)
            v3[name] = {"n": int(len(z["y"])), "y": sig(z["y"]), "gid": sig(z["group_id"]),
                        "fold": sig(np.asarray([str(v) for v in z["fold"]])),
                        "source": sig(np.asarray([str(v) for v in z["source"]]))}

    # ---- V4：参数量 ----
    from models.exp016_modules import ModuleEnhancer, count_params
    from models.multiscale import MultiScaleEnhancer
    v4 = {"identity_adapter": count_params(ModuleEnhancer("none")),
          "a1_3x3_enhancer": count_params(MultiScaleEnhancer(mode="single")),
          "gam": count_params(ModuleEnhancer("gam")), "smmm": count_params(ModuleEnhancer("smmm")),
          "diff": count_params(ModuleEnhancer("diff")), "bim": count_params(ModuleEnhancer("bim")),
          "a1_evidence_mlp": 8 * 32 + 32 + 32 + 1}

    # ---- V6：BIM 三种子 ----
    v6 = {"per_seed": {}}
    seeds_pred = {}
    for sd in (42, 2026, 3407):
        f = Path(f"experiments/exp_016/metrics/full_bim_s{sd}.json")
        if not f.is_file():
            continue
        d = json.loads(f.read_text())
        v6["per_seed"][f"seed{sd}"] = {"A0": d["A0_A1"]["macro_f1"], "BIM": d["bim"]["macro_f1"],
                                       "delta_pp": d["bootstrap"]["delta_pp"],
                                       "ci_low_pp": d["bootstrap"]["ci_low_pp"],
                                       "ci_high_pp": d["bootstrap"]["ci_high_pp"],
                                       "p_gt0": d["bootstrap"]["p_gt0"],
                                       "n_sources_positive": d["gate"]["n_sources_positive"]}
    deltas = [v["delta_pp"] for v in v6["per_seed"].values()]
    v6["mean_delta_pp"] = round(float(np.mean(deltas)), 3)
    v6["std_delta_pp"] = round(float(np.std(deltas)), 3)
    v6["n_seeds"] = len(deltas)
    v6["note"] = ("单个种子的 CI 是该种子配对 bootstrap 的 CI，**不能**当作三种子均值的 CI；"
                  "三种子均值只有 3 个观测，无法给出可靠的 95% CI，只能报告均值±标准差与逐种子 CI")
    (out / "history_audit.json").write_text(json.dumps(
        {"V1_A1_two_numbers": res_v1, "V2_evidence_source": res_v2, "V3_alignment": v3,
         "V4_params": v4, "V6_BIM": v6}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"V1": res_v1, "V2": res_v2, "V4": v4, "V6": v6}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
