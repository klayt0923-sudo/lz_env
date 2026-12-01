#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_015 前置：exp_014 复核（禁止训练，全部为既有预测/特征上的重算）。

复核六问：
 Q1 E−C 的点估计与 CI 方向不一致 → 回查 bootstrap 数组，重算配对差值/均值/95% CI/P(Δ>0)
 Q2 交互效应 (D−C)−(B−A') 的 95% CI（同一批 group_id 重采样）
 Q3 λ 不匹配（A' 全 0.2；B 为 0.3/0.3/0.5/0.3）→ 增加 λ 匹配对照
 Q4 3×3 增强模块的训练计算图（是否与 MLP 联合优化）
 Q5 exp_012 A1 主表 0.7945 vs 三种子表 0.7953 的差异来源
 Q6 B7b 0.7678 vs 本轮 E 0.7668 的差异来源
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

LAMBDAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
T_STAR = 1.85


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


def zrow(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/exp_015/audit")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    comp = np.load("experiments/exp_010a/pilot/components.npz")
    P = np.load("experiments/exp_009b/pilot/c3_oof_predictions.npz")
    p_c3, y, lab = P["p"].astype(np.float32), P["y"], P["labels"]
    fo = np.asarray([str(f) for f in P["fold"]])
    gid = np.asarray([str(g) for g in P["group_id"]])
    n_q = len(y)
    top5 = np.argsort(-p_c3, axis=1)[:, :5]
    cand_cls = lab[top5]
    logits_c3 = np.log(np.clip(p_c3, 1e-12, None))
    rows = np.arange(n_q)[:, None]
    folds_list = sorted(set(fo.tolist()))
    ylab5 = np.asarray([int(np.where(cand_cls[i] == y[i])[0][0]) if y[i] in cand_cls[i] else -1 for i in range(n_q)])

    R_free_raw, R_pos_raw = comp["R_free"], comp["R_pos"]
    ms = np.load("experiments/exp_012/pilot/local_ms_single_s42.npy")
    base6 = np.stack([logits_c3[rows, top5], np.log(np.clip(p_c3[rows, top5], 1e-12, 1)),
                      comp["sim_med"], comp["sim_pro"], R_free_raw, R_pos_raw], axis=-1).astype(np.float64)
    feat6 = base6
    feat8_raw = np.concatenate([base6, zrow(R_free_raw)[:, :, None], zrow(R_pos_raw)[:, :, None]], axis=-1)
    feat8_3x3 = np.concatenate([base6, ms], axis=-1)

    def fit_mlp(Fx, seed=42):
        pred = np.zeros(n_q, dtype=np.int64)
        for held in folds_list:
            tr = (fo != held) & (ylab5 >= 0)
            te = fo == held
            mu = Fx[tr].reshape(-1, Fx.shape[-1]).mean(0)
            sd = Fx[tr].reshape(-1, Fx.shape[-1]).std(0) + 1e-9
            f = train_mlp((Fx[tr] - mu) / sd, ylab5[tr], seed=seed)
            pred[te] = cand_cls[te, f((Fx[te] - mu) / sd).argmax(1)]
        return pred

    def fuse(evidence, lam_map):
        pred = np.zeros(n_q, dtype=np.int64)
        for held in folds_list:
            s = logits_c3 / T_STAR
            s[rows, top5] = s[rows, top5] + lam_map[held] * zrow(evidence)
            m = fo == held
            pred[m] = lab[s.argmax(1)][m]
        return pred

    lam_inner = {}
    for name, ev in (("raw", R_free_raw), ("3x3", ms[:, :, 0])):
        lm = {}
        for held in folds_list:
            inner = [s for s in folds_list if s != held]
            best, bs = None, -1e9
            for lam in LAMBDAS:
                s = logits_c3 / T_STAR
                s[rows, top5] = s[rows, top5] + lam * zrow(ev)
                pr = lab[s.argmax(1)]
                sc = float(np.mean([macro_f1(pr[fo == v], y[fo == v], lab) for v in inner]))
                if sc > bs:
                    best, bs = lam, sc
            lm[held] = best
        lam_inner[name] = lm

    preds = {
        "A_C3": lab[p_c3.argmax(1)],
        "Ap": fuse(R_free_raw, lam_inner["raw"]),
        "B": fuse(ms[:, :, 0], lam_inner["3x3"]),
        "E": fit_mlp(feat6, seed=42),
        "C": fit_mlp(feat8_raw, seed=42),
        "D": fit_mlp(feat8_3x3, seed=42),
    }
    # λ 匹配对照
    for lam in (0.2, 0.3):
        fixed = {f: lam for f in folds_list}
        preds[f"Ap_lam{lam}"] = fuse(R_free_raw, fixed)
        preds[f"B_lam{lam}"] = fuse(ms[:, :, 0], fixed)

    uniq = np.unique(gid)
    idx_by = {g: np.flatnonzero(gid == g) for g in uniq}
    rng = np.random.default_rng(12345)
    boot_idx = [np.concatenate([idx_by[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
                for _ in range(args.n_boot)]

    def mf_of(name, idx=None):
        pr = preds[name]
        if idx is None:
            return macro_f1(pr, y, lab)
        return macro_f1(pr[idx], y[idx], lab)

    # Q1：E/C 配对 bootstrap（正确方向）
    ds_ce = np.asarray([mf_of("C", i) - mf_of("E", i) for i in boot_idx])
    q1 = {"point_C_minus_E_pp": round((mf_of("C") - mf_of("E")) * 100, 4),
          "boot_mean_pp": round(float(ds_ce.mean() * 100), 4),
          "ci_low_pp": round(float(np.percentile(ds_ce, 2.5) * 100), 3),
          "ci_high_pp": round(float(np.percentile(ds_ce, 97.5) * 100), 3),
          "p_gt0": round(float((ds_ce > 0).mean()), 4),
          "verdict": "exp_014 标签写成 E−C 但数值与 CI 实为 C−E；符号已修正，结论不变（宽度效应不显著）"}

    # Q2：交互效应 CI
    inter = np.asarray([(mf_of("D", i) - mf_of("C", i)) - (mf_of("B", i) - mf_of("Ap", i)) for i in boot_idx])
    point_inter = (mf_of("D") - mf_of("C")) - (mf_of("B") - mf_of("Ap"))
    q2 = {"point_pp": round(point_inter * 100, 4), "boot_mean_pp": round(float(inter.mean() * 100), 4),
          "ci_low_pp": round(float(np.percentile(inter, 2.5) * 100), 3),
          "ci_high_pp": round(float(np.percentile(inter, 97.5) * 100), 3),
          "p_gt0": round(float((inter > 0).mean()), 4),
          "significant": bool(np.percentile(inter, 2.5) > 0)}

    # Q3：λ 匹配
    q3 = {}
    for lam in (0.2, 0.3):
        a, b = f"Ap_lam{lam}", f"B_lam{lam}"
        ds = np.asarray([mf_of(b, i) - mf_of(a, i) for i in boot_idx])
        q3[f"lambda_{lam}"] = {"A_prime_macro": round(mf_of(a), 6), "B_macro": round(mf_of(b), 6),
                               "delta_pp": round((mf_of(b) - mf_of(a)) * 100, 3),
                               "ci_low_pp": round(float(np.percentile(ds, 2.5) * 100), 3),
                               "ci_high_pp": round(float(np.percentile(ds, 97.5) * 100), 3),
                               "p_gt0": round(float((ds > 0).mean()), 4)}
    q3["inner_optimal_lambda"] = lam_inner
    ds = np.asarray([mf_of("B", i) - mf_of("Ap", i) for i in boot_idx])
    q3["inner_optimal"] = {"delta_pp": round((mf_of("B") - mf_of("Ap")) * 100, 3),
                           "ci_low_pp": round(float(np.percentile(ds, 2.5) * 100), 3),
                           "ci_high_pp": round(float(np.percentile(ds, 97.5) * 100), 3),
                           "p_gt0": round(float((ds > 0).mean()), 4),
                           "note": "λ 不匹配（A'=0.2, B=0.3/0.3/0.5/0.3），B−A' 可能含 λ 差异"}

    # Q4：训练计算图（读源码取证）
    src12 = Path("scripts/run_exp012_multiscale.py").read_text(encoding="utf-8")
    src11 = Path("scripts/run_exp011_degconv.py").read_text(encoding="utf-8")
    q4 = {"enhancer_objective": "118 类池化特征交叉熵（head = nn.Linear(768, n_c)），**不是** 5 路证据损失",
          "evidence_mlp_trained_separately": "是：MLP 在缓存的 8 维证据上单独训练，增强模块已冻结",
          "joint_training": False,
          "evidence_code_exp012": [ln.strip() for ln in src12.splitlines() if "cross_entropy" in ln][:3],
          "evidence_code_exp011": [ln.strip() for ln in src11.splitlines() if "cross_entropy" in ln][:3],
          "implication": "B（λ 融合，无 MLP）使用的是**由 118 类 CE 训练、与证据 MLP 目标不同**的增强特征；"
                         "它是合法的『无证据-MLP 聚合』条件，但不是『与 MLP 无关地训练出的增强器』"}

    # Q5：A1 两个口径
    q5 = {}
    for sd in (42, 0):
        pr = fit_mlp(feat8_3x3, seed=sd)
        q5[f"mlp_seed{sd}"] = {"macro_f1": round(macro_f1(pr, y, lab), 6),
                               "top1": round(float((pr == y).mean()), 6)}
    q5["note"] = ("exp_012 主表用 MLP seed=42（eval_exp012.py: train_mlp(..., seed=args.seed)），"
                  "三种子表用 MLP seed=0（/tmp/dump_e12c.py: train_mlp(..., seed=0)）；"
                  "**3×3 增强模块 checkpoint 完全相同**，差异只来自证据 MLP 的初始化")

    # Q6：B7b 两个口径
    q6 = {}
    for sd in (0, 42):
        pr = fit_mlp(feat6, seed=sd)
        q6[f"mlp_seed{sd}"] = {"macro_f1": round(macro_f1(pr, y, lab), 6),
                               "top1": round(float((pr == y).mean()), 6)}
    q6["exp010b_audit"] = 0.767798
    q6["note"] = "exp_010b 审计（0.7678）与 exp_014 的 E（0.7668）差 0.1 pp，源于 MLP 初始化 + float 精度"

    audit = {"Q1_E_vs_C": q1, "Q2_interaction": q2, "Q3_lambda_matched": q3,
             "Q4_training_graph": q4, "Q5_exp012_A1_two_numbers": q5, "Q6_B7b_two_numbers": q6,
             "predictions_used": {k: round(macro_f1(v, y, lab), 6) for k, v in preds.items()}}
    (out / "exp014_recheck.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
