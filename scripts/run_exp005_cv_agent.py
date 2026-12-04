#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_005 Stage 1：CV-only Counterfactual Utility Agent 5 折 Group CV。

数据：仅 `agent_train`（2,621 张）；折划分来自 `agent_group_folds.csv`（纯 source_id）。
对比：P3 Entropy / P4 Margin / P6 Selective RGB Multi-seed / P8 Utility Routing，
      预算档位 1.25× / 1.5×（主）/ 2.0×，并给出 OracleEfficiency 与 source-cluster Bootstrap 95% CI。
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

from models.counterfactual_utility_router import (ACTIONS, LogisticModel, Probs, build_pre_features, entropy_norm,
                                                 fuse, greedy_policy, softmax)

NUM_CLASSES = 254
BUDGETS = {"1.25x": 1.25, "1.5x": 1.5, "2.0x": 2.0}
LAMBDAS = np.round(np.arange(0.0, 2.01, 0.02), 3)


def macro_f1(pred: np.ndarray, y: np.ndarray, n_cls: int = NUM_CLASSES):
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm).astype(np.float64)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)
    return float(f1.mean()), f1


def image_stats(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        w, h = im.size
        g = np.asarray(im.convert("L").resize((96, 96), Image.BILINEAR), dtype=np.float32) / 255.0
    fg = float((g < 0.5).mean())                       # 前景（墨迹）占比
    ink = float(np.clip(1.0 - g.mean(), 0, 1))         # 墨迹覆盖率
    gx = np.abs(np.diff(g, axis=1))
    sharp = float(gx.mean())                           # 边缘清晰度
    contrast = float(g.std())
    return np.array([np.log(w), np.log(h), np.log(w / max(1, h)), fg, ink, sharp, contrast])


def bootstrap_ci(diff: np.ndarray, sources: np.ndarray, n_boot: int = 2000, seed: int = 0) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    uniq = np.unique(sources)
    means = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        mask = np.isin(sources, pick)
        if mask.sum() == 0:
            continue
        means.append(float(diff[mask].mean()))
    means = np.asarray(means)
    return {"mean": round(float(diff.mean()), 6), "ci_low": round(float(np.percentile(means, 2.5)), 6),
            "ci_high": round(float(np.percentile(means, 97.5)), 6),
            "p_gt_0": round(float((means > 0).mean()), 4)}


def eval_policy(pred: np.ndarray, y: np.ndarray, cost: np.ndarray, buckets: np.ndarray) -> Dict[str, object]:
    mf1, f1 = macro_f1(pred, y)
    out = {"top1": round(float((pred == y).mean()), 6), "macro_f1": round(mf1, 6),
           "cost": round(float(cost.mean()), 4)}
    for i, b in enumerate(("Head", "Medium", "Tail")):
        mask = buckets == i
        out[f"f1_{b.lower()}"] = round(float(f1[mask].mean()), 6) if mask.any() else None
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", default="experiments/exp_005_utility_agent_and_conditional_mllm/results/agent_probs")
    ap.add_argument("--folds", default="experiments/exp_005_utility_agent_and_conditional_mllm/results/agent_group_folds.csv")
    ap.add_argument("--manifest", default="experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz")
    ap.add_argument("--bucket-manifest", default="experiments/exp_004_mllm_lora_and_ensemble_audit/results/bucket_manifest.csv")
    ap.add_argument("--data-root", default=str(Path.home() / "data/LZ/data/Jiandu_Core_254"))
    ap.add_argument("--out", default="experiments/exp_005_utility_agent_and_conditional_mllm/results/stage1_agent_cv.json")
    ap.add_argument("--max-actions", type=int, default=2)
    args = ap.parse_args()

    # ---------- 载入 ----------
    base = np.load(Path(args.probs) / "B0.npz")
    y = base["targets"].astype(np.int64)
    sids = np.array([str(s) for s in base["sample_id"]])
    pos = {s: i for i, s in enumerate(sids)}
    tables = {"B0": softmax(base["logits"].astype(np.float32))}
    for name in ("S1", "S3", "HR2-336", "s3407", "s2026"):
        d = np.load(Path(args.probs) / f"{name}.npz")
        pr = softmax(d["logits"].astype(np.float32))
        ids = [str(s) for s in d["sample_id"]]
        if ids != list(sids):
            pr = pr[[{s: i for i, s in enumerate(ids)}[s] for s in sids]]
        tables[name] = pr

    fold_of: Dict[str, int] = {}
    src_of: Dict[str, str] = {}
    with Path(args.folds).open("r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            fold_of[r["sample_id"]] = int(r["fold"])
            src_of[r["sample_id"]] = r["source_id"]
    folds = np.array([fold_of.get(s, -1) for s in sids])
    sources = np.array([src_of.get(s, "NA") for s in sids])
    assert (folds >= 0).all(), "存在未分配折的样本"

    # 桶口径（冻结）
    buckets_all = np.zeros(NUM_CLASSES, dtype=np.int64)
    cls_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    with Path(args.bucket_manifest).open("r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            c = int(r["class_id"])
            buckets_all[c] = ["Head", "Medium", "Tail"].index(r["bucket_name"])
            cls_counts[c] = int(r["train_backbone_count"])
    buckets = buckets_all[y]

    # 图像统计（每张只算一次）
    from data.jiandu_manifest import build_index, read_rows
    index = build_index(read_rows(args.manifest, verify=False), allow_sealed=False)
    rel = {}
    for sp in ("train_backbone", "train_policy", "val_model"):
        for r in index.rows(sp):
            rel[r["sample_id"]] = r["rel_path"]
    stats = np.zeros((len(sids), 7), dtype=np.float64)
    for i, s in enumerate(sids):
        stats[i] = image_stats(Path(args.data_root) / rel[s])

    X_pre = build_pre_features(tables["B0"], stats, cls_counts, buckets_all)
    costs = {a: ACTIONS[a]["cost"] for a in ACTIONS}
    pred_b0 = tables["B0"].argmax(1)
    acc_b0 = float((pred_b0 == y).mean())
    print(f"[CV] n={len(y)} sources={len(np.unique(sources))} B0 top1={acc_b0:.4f}", flush=True)

    # ---------- 5 折 CV ----------
    results: Dict[str, object] = {"n": int(len(y)), "n_sources": int(len(np.unique(sources))),
                                  "b0_top1": round(acc_b0, 6), "b0_macro_f1": round(macro_f1(pred_b0, y)[0], 6),
                                  "budgets": {}, "folds": {}}
    oof: Dict[str, Dict[str, np.ndarray]] = {b: {} for b in BUDGETS}

    for fold in range(5):
        tr = folds != fold
        te = folds == fold
        # 每动作的成功模型（训练折上拟合）
        models = {}
        for a, info in ACTIONS.items():
            tab = tables[info["tool"]]
            y_success = (tab.argmax(1) == y).astype(np.float64)
            models[a] = LogisticModel().fit(X_pre[tr], y_success[tr])
        m_cur = LogisticModel().fit(X_pre[tr], (pred_b0 == y).astype(np.float64)[tr])

        p_cur = m_cur.predict_proba(X_pre[te])
        u = {a: models[a].predict_proba(X_pre[te]) - p_cur for a in ACTIONS}

        for bname, target in BUDGETS.items():
            # 用训练折校准 λ（使平均成本贴近目标；训练折用 in-fold 预测，略偏乐观但仅用于定 λ）
            p_cur_tr = m_cur.predict_proba(X_pre[tr])
            u_tr = {a: models[a].predict_proba(X_pre[tr]) - p_cur_tr for a in ACTIONS}
            best_lam, best_gap = 0.0, 1e9
            for lam in LAMBDAS:
                seq = greedy_policy(u_tr, costs, lam, args.max_actions)
                c = np.array([1.0 + sum(costs[a] for a in s) for s in seq])
                gap = abs(float(c.mean()) - target)
                if gap < best_gap:
                    best_lam, best_gap = float(lam), gap
            seq = greedy_policy(u, costs, best_lam, args.max_actions)

            # P8 预测
            pred_p8 = np.zeros(te.sum(), dtype=np.int64)
            cost_p8 = np.zeros(te.sum(), dtype=np.float64)
            idxs = np.flatnonzero(te)
            for k, i in enumerate(idxs):
                if not seq[k]:
                    pred_p8[k] = pred_b0[i]
                    cost_p8[k] = 1.0
                else:
                    p = tables["B0"][i].copy()
                    acc = [p]
                    for a in seq[k]:
                        acc.append(tables[ACTIONS[a]["tool"]][i])
                    pred_p8[k] = np.mean(acc, axis=0).argmax()
                    cost_p8[k] = 1.0 + sum(costs[a] for a in seq[k])

            # P3 / P4 / P6（阈值按训练折定到同预算）
            ent = entropy_norm(tables["B0"])
            srt = np.sort(tables["B0"], axis=1)[:, ::-1]
            margin = srt[:, 0] - srt[:, 1]

            def threshold_policy(risk: np.ndarray, actions: List[str]) -> Dict[str, np.ndarray]:
                """风险分越高越先升级；选取分位阈值使平均成本贴近目标预算。"""
                extra = sum(costs[a] for a in actions)
                # 目标升级比例（受动作总成本限制）
                want_rate = float(np.clip((target - 1.0) / max(1e-9, extra), 0.0, 1.0))
                thr = float(np.quantile(risk[tr], 1.0 - want_rate))
                sel = risk[te] >= thr
                out = pred_b0[te].copy()
                te_idx = np.flatnonzero(te)
                for j in np.flatnonzero(sel):
                    i = te_idx[j]
                    acc = [tables["B0"][i]] + [tables[ACTIONS[a]["tool"]][i] for a in actions]
                    out[j] = np.mean(acc, axis=0).argmax()
                cost = np.where(sel, 1.0 + extra, 1.0)
                return {"pred": out, "cost": cost, "rate": float(sel.mean())}

            p3 = threshold_policy(ent, ["A1_S1"])
            p4 = threshold_policy(-margin, ["A1_S1"])
            p6_actions = ["A4_s3407"] if target < 2.9 else ["A4_s3407", "A5_s2026"]
            p6 = threshold_policy(-margin, p6_actions)

            # Oracle：预算受限的**配额分配**上界（每样本最多 2 动作，平均预算 = target）
            import itertools as _it
            y_te = y[te]
            base_ok = (pred_b0[te] == y_te).astype(np.float64)
            base_acc = float(base_ok.mean())
            extra_budget = max(0.0, target - 1.0)
            best_acc = base_acc
            combos = [[a] for a in ACTIONS] + [list(c) for c in _it.combinations(ACTIONS, 2)]
            for c in combos:
                if len(c) > args.max_actions:
                    continue
                c_cost = sum(costs[a] for a in c)
                if c_cost <= 0:
                    continue
                frac = min(1.0, extra_budget / c_cost)
                pr = np.mean([tables["B0"][te]] + [tables[ACTIONS[a]["tool"]][te] for a in c], axis=0)
                with_ok = (pr.argmax(1) == y_te).astype(np.float64)
                gain = with_ok - base_ok
                k = int(np.floor(frac * len(y_te)))
                if k <= 0:
                    continue
                top = np.sort(gain)[::-1][:k]
                acc = base_acc + float(top.sum()) / len(y_te)
                best_acc = max(best_acc, acc)

            key = f"fold{fold}"
            oof[bname][key] = {"P8": pred_p8, "P6": p6["pred"], "P4": p4["pred"], "P3": p3["pred"],
                               "y": y[te], "cost_P8": cost_p8, "cost_P6": p6["cost"],
                               "cost_P4": p4["cost"], "cost_P3": p3["cost"],
                               "oracle_acc": best_acc, "lam": best_lam}
            results["folds"].setdefault(key, {})[bname] = {
                "P8": eval_policy(pred_p8, y[te], cost_p8, buckets_all),
                "P6": eval_policy(p6["pred"], y[te], p6["cost"], buckets_all),
                "P4": eval_policy(p4["pred"], y[te], p4["cost"], buckets_all),
                "P3": eval_policy(p3["pred"], y[te], p3["cost"], buckets_all),
                "oracle_acc": round(best_acc, 6), "lam": best_lam,
                "action_rate_P8": {a: round(float(np.mean([a in s for s in seq])), 4) for a in ACTIONS},
                "sel_rate": {"P3": round(p3["rate"], 4), "P4": round(p4["rate"], 4),
                             "P6": round(p6["rate"], 4)},
            }
        print(f"[CV] fold{fold} done: P8={results['folds'][f'fold{fold}']['1.5x']['P8']['top1']:.4f} "
              f"P6={results['folds'][f'fold{fold}']['1.5x']['P6']['top1']:.4f} "
              f"P4={results['folds'][f'fold{fold}']['1.5x']['P4']['top1']:.4f}", flush=True)

    # ---------- 汇总 ----------
    for bname in BUDGETS:
        agg = {}
        for pol in ("P3", "P4", "P6", "P8"):
            preds = np.concatenate([oof[bname][f"fold{k}"][pol] for k in range(5)])
            ys = np.concatenate([oof[bname][f"fold{k}"]["y"] for k in range(5)])
            srcs = np.concatenate([sources[folds == k] for k in range(5)])
            costs = np.concatenate([oof[bname][f"fold{k}"][f"cost_{pol}"] for k in range(5)])
            met = eval_policy(preds, ys, costs, buckets_all)
            met["source_bootstrap"] = {}
            agg[pol] = met
            agg[pol]["_pred"] = preds
            agg[pol]["_y"] = ys
            agg[pol]["_src"] = srcs
        y_all = agg["P8"]["_y"]
        # B0 折外预测
        pred_b0_oof = np.concatenate([tables["B0"].argmax(1)[folds == k] for k in range(5)])
        acc_b0_oof = float((pred_b0_oof == y_all).mean())
        oracle_acc = float(sum(oof[bname][f"fold{k}"]["oracle_acc"] * int((folds == k).sum())
                               for k in range(5)) / len(y_all))
        for pol in ("P3", "P4", "P6", "P8"):
            d = (agg[pol]["_pred"] == y_all).astype(np.float64) - (pred_b0_oof == y_all).astype(np.float64)
            agg[pol]["source_bootstrap"] = bootstrap_ci(d, agg[pol]["_src"])
            agg[pol].pop("_pred"); agg[pol].pop("_y"); agg[pol].pop("_src")
        p8 = agg["P8"]["top1"]
        agg["oracle_acc"] = round(oracle_acc, 6)
        agg["b0_top1_oof"] = round(acc_b0_oof, 6)
        agg["oracle_efficiency"] = (round((p8 - acc_b0_oof) / max(1e-9, oracle_acc - acc_b0_oof), 4)
                                    if oracle_acc > acc_b0_oof else None)
        # P8 vs 最强对手的配对 bootstrap
        best_other = max(("P3", "P4", "P6"), key=lambda p: agg[p]["top1"])
        diff = None
        for k in range(5):
            yk = oof[bname][f"fold{k}"]["y"]
            sk = sources[folds == k]
            dk = ((oof[bname][f"fold{k}"]["P8"] == yk).astype(float)
                  - (oof[bname][f"fold{k}"][best_other] == yk).astype(float))
            diff = dk if diff is None else np.concatenate([diff, dk])
        src_all = np.concatenate([sources[folds == k] for k in range(5)])
        agg["P8_minus_best_other"] = {"vs": best_other, **bootstrap_ci(diff, src_all)}
        results["budgets"][bname] = agg
        print(f"[CV] {bname}: B0={acc_b0_oof:.4f} P8={p8:.4f} P6={agg['P6']['top1']:.4f} "
              f"P4={agg['P4']['top1']:.4f} P3={agg['P3']['top1']:.4f} oracle={oracle_acc:.4f} "
              f"eff={results['budgets'][bname]['oracle_efficiency']}", flush=True)

    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[CV] → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
