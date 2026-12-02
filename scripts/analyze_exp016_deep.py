#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_016 后续 / 任务三+四：exp_014 深度归因 + Pilot 偏差离线诊断（纯 CPU）。

任务四诊断设计（不依赖模块证据数组，用 A1 缓存证据做受控模拟）：
  S1 复现 Pilot 协议（内层 2 源训练 MLP / 1 源 500 查询验证），与全量对比；
  S2 对同一份证据施加**尺度扰动**（乘 0.7/1.3、加偏置），复现 Pilot 的分布差异；
  S3 训练样本量 300/600/1200/2400/全部 的稳定性曲线。

任务三分析：
  T1 C3 中真类的排名分布（rank 1~5）与各变体的纠正率；
  T2 逐类 F1 变化（C3 → A1），头部/中部/尾部；
  T3 正确/错误样本上"真类与最佳错类的原型相似度差"（margin）；
  T4 各变体预测的重叠（谁纠正了谁）。
"""

from __future__ import annotations

import json
from collections import Counter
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
    c3_top1 = lab[p_c3.argmax(1)]
    logits_c3 = np.log(np.clip(p_c3, 1e-12, None))
    rows = np.arange(n_q)[:, None]
    ylab5 = np.asarray([int(np.where(cand_cls[i] == y[i])[0][0]) if y[i] in cand_cls[i] else -1 for i in range(n_q)])
    folds = sorted(set(fo.tolist()))
    a1 = np.load("experiments/exp_012/pilot/local_ms_single_s42.npy")
    Fx = np.concatenate([np.stack([logits_c3[rows, top5],
                                   np.log(np.clip(p_c3[rows, top5], 1e-12, 1)),
                                   comp["sim_med"], comp["sim_pro"], comp["R_free"], comp["R_pos"]], axis=-1).astype(np.float64),
                         a1], axis=-1)

    # ---------- 任务四：Pilot 协议模拟 ----------
    def run_protocol(n_train, n_val, n_repeats=5, scale=1.0, shift=0.0):
        """模拟 pilot：每折 inner[0]=val，inner[1:]=train；重复 n_repeats 次抽样。"""
        deltas = []
        for rep in range(n_repeats):
            rng = np.random.default_rng(1000 + rep)
            for held in folds:
                inner = [s for s in folds if s != held]
                val_src, tr_srcs = inner[0], inner[1:]
                tr_q = np.flatnonzero(np.isin(fo, tr_srcs) & (ylab5 >= 0))
                va_q = np.flatnonzero(fo == val_src)
                tr_sub = rng.choice(tr_q, size=min(n_train, len(tr_q)), replace=False)
                va_sub = np.sort(rng.choice(va_q, size=min(n_val, len(va_q)), replace=False))
                F_tr = Fx[tr_sub].copy()
                F_va = Fx[va_sub].copy()
                # 只对"局部证据两维"施加尺度扰动（模拟不同模块产生的证据分布差异）
                F_tr[:, :, 6:] = F_tr[:, :, 6:] * scale + shift
                F_va[:, :, 6:] = F_va[:, :, 6:] * scale + shift
                mu = F_tr.reshape(-1, F_tr.shape[-1]).mean(0)
                sd = F_tr.reshape(-1, F_tr.shape[-1]).std(0) + 1e-9
                m = train_mlp((F_tr - mu) / sd, ylab5[tr_sub], seed=42)
                with torch.no_grad():
                    sc = m(torch.tensor((F_va - mu) / sd, dtype=torch.float32)).squeeze(-1).numpy()
                pred = cand_cls[va_sub, sc.argmax(1)]
                deltas.append(macro_f1(pred, y[va_sub], lab))
        return float(np.mean(deltas)), float(np.std(deltas))

    pilot = {}
    base_mean, base_std = None, None
    for n_train, n_val in ((1200, 500), (2400, 500), (1200, 2000), (3000, 500)):
        mx, sd_ = run_protocol(n_train, n_val, n_repeats=3)
        pilot[f"train{n_train}_val{n_val}"] = {"mean_macro": round(mx, 6), "std": round(sd_, 6)}
        if n_train == 1200 and n_val == 500:
            base_mean = mx
    # 尺度扰动（同一协议）
    for scale, shift in ((0.7, 0.0), (1.3, 0.0), (1.0, 0.5), (1.0, -0.5)):
        mx, sd_ = run_protocol(1200, 500, n_repeats=3, scale=scale, shift=shift)
        pilot[f"scale{scale}_shift{shift}"] = {"mean_macro": round(mx, 6), "std": round(sd_, 6),
                                               "delta_vs_base": round((mx - base_mean) * 100, 3)}

    # ---------- 任务三：exp_014 深度分析 ----------
    z = np.load("experiments/exp_014/pilot/exp014_predictions.npz")
    preds = {k: z[k] for k in ("A_C3", "A2_lambda_raw", "B_lambda_3x3", "E_mlp6_raw", "C_mlp8_raw", "D_mlp8_3x3")}
    rank_true = np.full(n_q, 6)
    for i in range(n_q):
        pos = np.where(top5[i] == np.where(lab == y[i])[0][0])[0]
        rank_true[i] = pos[0] + 1 if len(pos) else 6

    t1 = {}
    for name, pr in preds.items():
        fix = {}
        for r in (1, 2, 3, 4, 5):
            m = rank_true == r
            fix[f"rank{r}"] = {"n": int(m.sum()),
                               "acc": round(float((pr[m] == y[m]).mean()), 4) if m.sum() else None}
        t1[name] = fix
    # 逐类 F1
    f1 = {k: macro_f1(v, y, lab, return_f1=True)[1] for k, v in preds.items()}
    gain = f1["D_mlp8_3x3"] - f1["A_C3"]
    order = np.argsort(-gain)
    t2 = {"top10_gain_classes": [{"class": int(lab[i]), "delta_f1": round(float(gain[i]), 4)} for i in order[:10]],
          "bottom5": [{"class": int(lab[i]), "delta_f1": round(float(gain[i]), 4)} for i in order[-5:]],
          "n_classes_gain": int((gain > 0).sum()), "n_classes_loss": int((gain < 0).sum()),
          "median_gain": round(float(np.median(gain)), 4)}
    # 原型相似度 margin（真类 vs 最佳错类）
    sim = comp["sim_pro"]  # (n,5)
    is_true = np.asarray([np.arange(5) == ylab5[i] for i in range(n_q)])
    margin = np.asarray([sim[i][ylab5[i]] - np.max(sim[i][np.arange(5) != ylab5[i]])
                         if ylab5[i] >= 0 else np.nan for i in range(n_q)])
    t3 = {}
    for name, pr in preds.items():
        ok = pr == y
        t3[name] = {"margin_correct_mean": round(float(np.nanmean(margin[ok])), 4),
                    "margin_wrong_mean": round(float(np.nanmean(margin[~ok])), 4),
                    "frac_margin_neg_but_correct": round(float(np.nanmean(margin[ok] < 0)), 4) if ok.sum() else None}
    # 谁纠正了谁
    base_wrong = preds["A_C3"] != y
    t4 = {}
    for name in ("A2_lambda_raw", "B_lambda_3x3", "E_mlp6_raw", "C_mlp8_raw", "D_mlp8_3x3"):
        fixed = base_wrong & (preds[name] == y)
        t4[name] = {"fixed": int(fixed.sum()), "broke": int(((preds["A_C3"] == y) & (preds[name] != y)).sum())}
    both = (preds["B_lambda_3x3"] == y) & (preds["C_mlp8_raw"] == y) & base_wrong
    t4["B_and_C_both_fix"] = int(both.sum())
    t4["D_fixes_where_B_and_C_both_fail"] = int((base_wrong & (preds["D_mlp8_3x3"] == y)
                                                 & (preds["B_lambda_3x3"] != y) & (preds["C_mlp8_raw"] != y)).sum())
    t4["n_base_wrong"] = int(base_wrong.sum())

    res = {"task4_pilot_simulation": pilot, "task3_T1_rank_analysis": t1,
           "task3_T2_per_class_gain": t2, "task3_T3_prototype_margin": t3,
           "task3_T4_who_fixes_what": t4}
    (out / "exp014_deep_analysis.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2)[:5000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
