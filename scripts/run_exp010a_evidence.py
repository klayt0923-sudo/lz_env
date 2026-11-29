#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_010a：C3 + Prototype / Local-Patch Evidence Reranking（纯 CV，零训练 comparator）。

实验组：
  B0 C3 原始；B1 DINO Medoid 余弦；B2 DINO 五样本原型余弦；
  B3 DINO 局部 Patch 双向匹配（自由 / 位置约束）；
  B4 C3+原型融合；B5 C3+局部匹配；B6 C3+原型+局部；B7 简单学习器（可选）。
λ 与 T* 只在**内层**（非留出源）上选择；留出源仅用于最终评价。
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

LAMBDAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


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


def ece(p, y, labels, bins=15):
    idx = {int(c): i for i, c in enumerate(labels)}
    yi = np.asarray([idx[int(t)] for t in y])
    conf, pred = p.max(1), p.argmax(1)
    acc = (pred == yi).astype(np.float64)
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum():
            tot += m.sum() * abs(acc[m].mean() - conf[m].mean())
    return float(tot / len(yi))


def zscore(x):
    m = np.mean(x, axis=1, keepdims=True)
    s = np.std(x, axis=1, keepdims=True) + 1e-9
    return (x - m) / s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz")
    ap.add_argument("--patches", default="experiments/exp_010a/cache/dinov2_patches.npy")
    ap.add_argument("--folds", default="experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json")
    ap.add_argument("--pred", default="experiments/exp_009b/pilot/c3_oof_predictions.npz")
    ap.add_argument("--out", default="experiments/exp_010a")
    ap.add_argument("--match-batch", type=int, default=8)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    out = Path(args.out)
    for d in ("metrics", "pilot", "logs"):
        (out / d).mkdir(parents=True, exist_ok=True)

    d = np.load(args.cache)
    z, y_all = d["z"].astype(np.float32), d["y"].astype(np.int64)
    gid_all = np.asarray([str(g) for g in d["group_id"]])
    P = np.load(args.pred)
    p_c3, y, q, lab = P["p"].astype(np.float32), P["y"], P["qry_idx"], P["labels"]
    fo = np.asarray([str(f) for f in P["fold"]])
    src = np.asarray([str(s) for s in P["source"]])
    gid_q = np.asarray([str(g) for g in P["group_id"]])
    n_q = len(y)
    fold_of_q = {i: str(f) for i, f in enumerate(fo)}

    folds = json.loads(Path(args.folds).read_text(encoding="utf-8"))
    sup_by_fold = {}
    for held, info in folds.items():
        by = defaultdict(list)
        for i in np.asarray(info["sup"], dtype=np.int64):
            by[int(y_all[i])].append(int(i))
        sup_by_fold[held] = by

    # 每个查询的候选（C3 Top-5）
    top5 = np.argsort(-p_c3, axis=1)[:, :5]
    cand_idx = top5                       # 列索引（0..117）
    cand_cls = lab[cand_idx]              # 类别 id
    c3_top1 = lab[p_c3.argmax(1)]

    # ---------- B1 Medoid / B2 Prototype ----------
    def medoid(c, fold):
        idxs = sup_by_fold[fold][int(c)]
        zz = z[idxs]
        pr = zz.mean(0)
        return zz[int(np.linalg.norm(zz - pr, axis=1).argmin())]

    def proto(c, fold):
        idxs = sup_by_fold[fold][int(c)]
        v = z[idxs].mean(0)
        return v / (np.linalg.norm(v) + 1e-9)

    comp_path = out / "pilot" / "components.npz"
    if comp_path.is_file():
        _c = np.load(comp_path)
        sim_med, sim_pro = _c["sim_med"], _c["sim_pro"]
        R_free, R_pos = _c["R_free"], _c["R_pos"]
        print("[B1-B3] 复用已计算的 components.npz", flush=True)
        _skip = True
    else:
        _skip = False
    print("[B1/B2] 计算 medoid / prototype 相似度 …", flush=True)
    sim_med = np.zeros((n_q, 5), dtype=np.float32)
    sim_pro = np.zeros((n_q, 5), dtype=np.float32)
    for i in range(n_q):
        f = fold_of_q[i]
        qz = z[int(q[i])]
        qz = qz / (np.linalg.norm(qz) + 1e-9)
        for k in range(5):
            c = int(cand_cls[i, k])
            mv = medoid(c, f)
            sim_med[i, k] = float(qz @ (mv / (np.linalg.norm(mv) + 1e-9)))
            sim_pro[i, k] = float(qz @ proto(c, f))

    # ---------- B3 局部 Patch 匹配 ----------
    print("[B3] 局部 patch 双向匹配 …", flush=True)
    patches = np.load(args.patches, mmap_mode="r")
    grid = np.stack(np.meshgrid(np.arange(16), np.arange(16), indexing="ij"), -1).reshape(-1, 2).astype(np.float32)
    pos_d2 = torch.tensor(((grid[:, None, :] - grid[None, :, :]) ** 2).sum(-1), dtype=torch.float32)  # 256×256
    R_free = np.zeros((n_q, 5), dtype=np.float32)
    R_pos = np.zeros((n_q, 5), dtype=np.float32)

    idx_pairs = [(i, k) for i in range(n_q) for k in range(5)]
    B = args.match_batch
    for s0 in range(0, len(idx_pairs), B):
        chunk = idx_pairs[s0:s0 + B]
        if not chunk:
            continue
        qids = [int(q[i]) for i, _ in chunk]
        sup_ids = []
        for i, k in chunk:
            f = fold_of_q[i]
            c = int(cand_cls[i, k])
            sup_ids.append(sup_by_fold[f][c])
        Fq = torch.stack([torch.from_numpy(np.asarray(patches[j], dtype=np.float32)) for j in qids])      # B×256×768
        Fs = torch.stack([torch.from_numpy(np.asarray(patches[j], dtype=np.float32)) for j in sup_ids])   # B×5×256×768
        Fq = F.normalize(Fq, dim=-1)
        Fs = F.normalize(Fs, dim=-1)
        sims = torch.einsum("bnd,bmjd->bmnj", Fq, Fs)          # B×5×256×256
        free = 0.5 * (sims.max(dim=3).values.mean(dim=2) + sims.max(dim=2).values.mean(dim=2))
        w = torch.exp(-pos_d2 / (2 * 3.0 ** 2)).unsqueeze(0).unsqueeze(0)       # 1×1×256×256 (tensor)
        sims_w = sims * w
        posm = 0.5 * (sims_w.max(dim=3).values.mean(dim=2) + sims_w.max(dim=2).values.mean(dim=2))
        agg_free = free.mean(dim=1)     # 5 个支持样本平均
        agg_pos = posm.mean(dim=1)
        for t, (i, k) in enumerate(chunk):
            R_free[i, k] = float(agg_free[t])
            R_pos[i, k] = float(agg_pos[t])
        if (s0 // B) % 200 == 0:
            print(f"[B3] {s0 + len(chunk)}/{len(idx_pairs)}", flush=True)

    del patches
    # 归一化（候选集内 z-score）
    def cand_norm(x):
        return zscore(x)

    np.savez_compressed(out / "pilot" / "components.npz", sim_med=sim_med, sim_pro=sim_pro,
                        R_free=R_free, R_pos=R_pos)
    bases = {"B1_medoid": sim_med, "B2_proto": sim_pro, "B3_local_free": R_free, "B3_local_pos": R_pos}

    # ---------- 融合与 λ 选择（内层）---------- 
    logits_c3 = np.log(np.clip(p_c3, 1e-12, None))     # C3 已 softmax，取 log 作为 Z
    T_star = 1.85

    rows = np.arange(n_q)[:, None]

    def fuse(components, lams):
        s = logits_c3 / T_star
        for name, lam in zip(components, lams):
            ev = cand_norm(bases[name])          # (n,5) 候选内 z-score
            s[rows, cand_idx] += lam * ev
        return s

    def eval_pred(pred, mask=None):
        if mask is None:
            mask = np.ones(n_q, dtype=bool)
        return macro_f1(pred[mask], y[mask], lab), float((pred[mask] == y[mask]).mean())

    folds_list = sorted(set(fo.tolist()))
    results = {}
    res_rows = []

    for method, comps in (("B4_proto", ["B2_proto"]), ("B5_local", ["B3_local_free"]),
                          ("B6_proto_local", ["B2_proto", "B3_local_pos"]),
                          ("B6b_proto_local_free", ["B2_proto", "B3_local_free"])):
        # 外层：逐折；λ 在其余 3 源上做 leave-one-source-out 选择
        pred_oof = np.zeros(n_q, dtype=np.int64)
        lam_chosen = {}
        for held in folds_list:
            inner = [s for s in folds_list if s != held]
            grid = LAMBDAS if len(comps) == 1 else [(a, b) for a in LAMBDAS for b in LAMBDAS]
            best, best_score = None, -1e9
            for lam in grid:
                lams = [lam] if len(comps) == 1 else list(lam)
                s = fuse(comps, lams)
                pred = lab[s.argmax(1)]
                # 内层验证：3 个内层源各自作为验证集，取平均 macro-F1
                scores = []
                for v in inner:
                    m = fo == v
                    scores.append(macro_f1(pred[m], y[m], lab))
                sc = float(np.mean(scores))
                if sc > best_score:
                    best, best_score = lam, sc
            lams = [best] if len(comps) == 1 else list(best)
            lam_chosen[held] = lams
            s = fuse(comps, lams)
            m = fo == held
            pred_oof[m] = lab[s.argmax(1)][m]
        mf, t1 = eval_pred(pred_oof)
        results[method] = {"lambda": {k: v for k, v in lam_chosen.items()}, "macro_f1": round(mf, 6),
                           "top1": round(t1, 6)}
        print(f"[{method}] macro={mf:.4f} top1={t1:.4f} λ={lam_chosen}", flush=True)

    # 单组件诊断（在 Top-5 上：直接用该分数选候选）
    single = {}
    for name, x in bases.items():
        pred = lab[cand_idx[np.arange(n_q), x.argmax(1)]]
        mf, t1 = eval_pred(pred)
        cond = np.asarray([y[i] in cand_cls[i] for i in range(n_q)])
        single[name] = {"macro_f1": round(mf, 6), "top1": round(t1, 6),
                        "conditional_acc": round(float((pred[cond] == y[cond]).mean()), 6),
                        "n_conditional": int(cond.sum())}

    # ---------- 主表 ----------
    preds = {"B0_C3": c3_top1}
    for method in ("B4_proto", "B5_local", "B6_proto_local", "B6b_proto_local_free"):
        pass
    # 重新生成 B4/B5/B6 的 OOF 预测（与上面同逻辑，便于统一汇总）
    def oof_for(comps):
        pred = np.zeros(n_q, dtype=np.int64)
        for held in folds_list:
            inner = [s for s in folds_list if s != held]
            grid = LAMBDAS if len(comps) == 1 else [(a, b) for a in LAMBDAS for b in LAMBDAS]
            best, best_score = None, -1e9
            for lam in grid:
                lams = [lam] if len(comps) == 1 else list(lam)
                s = fuse(comps, lams)
                pr = lab[s.argmax(1)]
                scores = [macro_f1(pr[fo == v], y[fo == v], lab) for v in inner]
                sc = float(np.mean(scores))
                if sc > best_score:
                    best, best_score = lam, sc
            lams = [best] if len(comps) == 1 else list(best)
            s = fuse(comps, lams)
            pred[fo == held] = lab[s.argmax(1)][fo == held]
        return pred

    for name, comps in (("B4_proto", ["B2_proto"]), ("B5_local", ["B3_local_free"]),
                        ("B6_proto_local", ["B2_proto", "B3_local_pos"])):
        preds[name] = oof_for(comps)

    # ---------- 指标汇总（含 R/D、桶、来源、分辨率、ECE、bootstrap）----------
    import csv as _csv
    rev = list(_csv.DictReader(Path("experiments/exp_007_crosscarrier_data_audit/results/crosscarrier_142_review.csv").open(encoding="utf-8-sig")))
    hust_cnt = {int(r["class_id"]): int(r["hust_total"]) for r in rev}
    order = sorted(lab.tolist(), key=lambda c: -hust_cnt.get(c, 0))
    bucket = {}
    for i, c in enumerate(order):
        bucket[c] = "Head" if i < len(order) / 3 else ("Medium" if i < 2 * len(order) / 3 else "Tail")

    summary = {"n_query": int(n_q), "n_classes": int(len(lab)), "single_component": single}
    for name, pred in preds.items():
        f1 = per_class_f1(pred, y, lab)
        rd = {"rescue": int(((c3_top1 != y) & (pred == y)).sum()),
              "damage": int(((c3_top1 == y) & (pred != y)).sum())}
        rd["net"] = rd["rescue"] - rd["damage"]
        per_src = {}
        for s in sorted(set(src.tolist())):
            m = src == s
            per_src[s] = {"n": int(m.sum()), "macro_f1": round(macro_f1(pred[m], y[m], lab), 6),
                          "top1": round(float((pred[m] == y[m]).mean()), 6),
                          "delta_macro_pp": round((macro_f1(pred[m], y[m], lab) - macro_f1(c3_top1[m], y[m], lab)) * 100, 4)}
        bk = {}
        for b in ("Head", "Medium", "Tail"):
            m = np.asarray([bucket.get(int(v)) == b for v in y])
            cm = np.asarray([bucket.get(int(c)) == b for c in lab])
            bk[b] = {"n": int(m.sum()), "macro_f1": round(float(f1[cm].mean()), 6),
                     "top1": round(float((pred[m] == y[m]).mean()), 6)}
        summary[name] = {"macro_f1": round(macro_f1(pred, y, lab), 6),
                         "top1": round(float((pred == y).mean()), 6),
                         "ece": round(ece(softmax(logits_c3 / T_star), y, lab), 6),
                         "rescue_damage": rd, "per_source": per_src, "buckets": bk}

    # Bootstrap（group 聚类）
    clusters = gid_q
    uniq = np.unique(clusters)
    idx_by = {g: np.flatnonzero(clusters == g) for g in uniq}
    rng = np.random.default_rng(0)
    boot = {}
    for name in ("B4_proto", "B5_local", "B6_proto_local"):
        pred = preds[name]
        ds = []
        for _ in range(args.n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([idx_by[g] for g in pick])
            ds.append(macro_f1(pred[idx], y[idx], lab) - macro_f1(c3_top1[idx], y[idx], lab))
        ds = np.asarray(ds)
        boot[f"{name}_minus_C3"] = {"delta_pp": round((macro_f1(pred, y, lab) - macro_f1(c3_top1, y, lab)) * 100, 3),
                                    "ci_low_pp": round(float(np.percentile(ds, 2.5) * 100), 3),
                                    "ci_high_pp": round(float(np.percentile(ds, 97.5) * 100), 3),
                                    "p_gt0": round(float((ds > 0).mean()), 4), "n_clusters": int(len(uniq))}
    summary["bootstrap"] = boot

    # GATE X4-A
    best_method = max(("B4_proto", "B5_local", "B6_proto_local"),
                      key=lambda m: summary[m]["macro_f1"])
    bm = summary[best_method]
    d_pp = (bm["macro_f1"] - summary["B0_C3"]["macro_f1"]) * 100
    n_pos_src = sum(1 for s, v in bm["per_source"].items() if v["delta_macro_pp"] > 0)
    gx4a = {"best_method": best_method, "delta_macro_pp": round(d_pp, 3),
            "ci_low_pp": boot[f"{best_method}_minus_C3"]["ci_low_pp"],
            "rescue": bm["rescue_damage"]["rescue"], "damage": bm["rescue_damage"]["damage"],
            "n_sources_positive": n_pos_src,
            "pass_1_beats": d_pp > 0, "pass_2_pp": d_pp >= 1.0,
            "pass_3_ci": boot[f"{best_method}_minus_C3"]["ci_low_pp"] > 0,
            "pass_4_rd": bm["rescue_damage"]["rescue"] > bm["rescue_damage"]["damage"],
            "pass_5_src": n_pos_src >= 3}
    gx4a["pass"] = bool(all([gx4a["pass_1_beats"], gx4a["pass_2_pp"], gx4a["pass_3_ci"],
                            gx4a["pass_4_rd"], gx4a["pass_5_src"]]))
    summary["gate_x4a"] = gx4a
    (out / "metrics" / "exp010a_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(out / "pilot" / "evidence_scores.npz", sim_med=sim_med, sim_pro=sim_pro,
                        R_free=R_free, R_pos=R_pos, y=y, lab=lab, c3_top1=c3_top1,
                        cand_cls=cand_cls, fold=fo, source=src, group_id=gid_q)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("single_component",)}, ensure_ascii=False, indent=2)[:4000], flush=True)
    print("GATE_X4A", "PASS" if gx4a["pass"] else "FAIL")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
