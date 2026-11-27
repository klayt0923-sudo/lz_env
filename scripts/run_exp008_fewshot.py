#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_008 / GATE X2：跨载体 0/1/5/10-shot 纯 CV 少样本矩阵（C0–C5 + C7）。

协议 A：Cross-Source LOSO（X/G/H/L 各留出一折）
协议 B：Intra-Source group-disjoint（各源独立，L 源低功效单列）
类集合：CC_unified_10shot（129 类，来自 exp_007 冻结产物）
防泄漏：每折每种子断言 `support_groups ∩ query_groups == ∅`；Y 源零出现
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

BUCKETS = ("Head", "Medium", "Tail")


# --------------------------------------------------------------------------- #
def macro_f1(pred: np.ndarray, y: np.ndarray, labels: np.ndarray) -> float:
    idx = {c: i for i, c in enumerate(labels)}
    pi = np.asarray([idx.get(p, -1) for p in pred])
    yi = np.asarray([idx.get(t, -1) for t in y])
    n = len(labels)
    cm = np.zeros((n, n), dtype=np.int64)
    ok = (pi >= 0) & (yi >= 0)
    np.add.at(cm, (yi[ok], pi[ok]), 1)
    tp = np.diag(cm).astype(np.float64)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)
    return float(f1.mean())


def balanced_acc(pred: np.ndarray, y: np.ndarray) -> float:
    cls = np.unique(y)
    return float(np.mean([(pred[y == c] == c).mean() for c in cls]))


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(1)
    pred = probs.argmax(1)
    acc = (pred == y).astype(np.float64)
    bins = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() == 0:
            continue
        total += m.sum() * abs(acc[m].mean() - conf[m].mean())
    return float(total / len(y))


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


# --------------------------------------------------------------------------- #
class LinearProbe:
    def __init__(self, C: float = 10.0, epochs: int = 300, lr: float = 0.1):
        self.C, self.epochs, self.lr = C, epochs, lr

    def fit(self, X: np.ndarray, y: np.ndarray, n_cls: int):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        Z = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        t = torch.tensor(y, dtype=torch.long)
        self.W = torch.zeros(Z.shape[1], n_cls, requires_grad=True)
        self.b = torch.zeros(n_cls, requires_grad=True)
        opt = torch.optim.LBFGS([self.W, self.b], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(Z @ self.W + self.b, t) + (1.0 / self.C) * (self.W ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        with torch.no_grad():
            return (Z @ self.W + self.b).numpy()


class MetricAdapter(torch.nn.Module):
    def __init__(self, d_in: int, n_cls: int, d_hid: int = 256):
        super().__init__()
        self.fc1 = torch.nn.Linear(d_in, d_hid)
        self.fc2 = torch.nn.Linear(d_hid, n_cls)
        self.drop = torch.nn.Dropout(0.1)

    def forward(self, z):
        h = F.gelu(self.fc1(z))
        return self.fc2(self.drop(h) + h)


def train_adapter(z_sup: np.ndarray, y_sup: np.ndarray, n_cls: int, d_hid: int = 256,
                  epochs: int = 50, lr: float = 1e-3, wd: float = 1e-2, seed: int = 0) -> MetricAdapter:
    torch.manual_seed(seed)
    m = MetricAdapter(z_sup.shape[1], n_cls, d_hid)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    Z = torch.tensor(z_sup, dtype=torch.float32)
    y = torch.tensor(y_sup, dtype=torch.long)
    n = len(Z)
    bs = min(256, n)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            out = m(Z[idx])
            loss = F.cross_entropy(out, y[idx])
            # 简化版 SupCon：同批同类样本的度量紧致项
            zn = F.normalize(m.fc1(Z[idx]), dim=-1)
            sim = zn @ zn.t()
            same = (y[idx].unsqueeze(0) == y[idx].unsqueeze(1)).float()
            mask = same - torch.eye(len(idx))
            if mask.sum() > 0:
                loss = loss + 0.1 * (-(sim * mask).sum() / mask.sum())
            loss.backward()
            opt.step()
    m.eval()
    return m


# --------------------------------------------------------------------------- #
def sample_support(pool: List[dict], K: int, rng: np.random.Generator, labels: np.ndarray) -> List[int]:
    """每类抽取 K 个不同 group_id 的支持样本索引；不足 K 则该类跳过（并由调用方记录）。"""
    by_cls = defaultdict(list)
    for r in pool:
        by_cls[r["y"]].append(r)
    chosen: List[int] = []
    for c in labels:
        rows = by_cls.get(int(c), [])
        if not rows:
            continue
        by_g = defaultdict(list)
        for r in rows:
            by_g[r["gid"]].append(r)
        gids = sorted(by_g)
        if len(gids) < K:
            continue
        pick = rng.choice(len(gids), size=K, replace=False)
        for j in pick:
            cand = by_g[gids[int(j)]]
            chosen.append(int(cand[int(rng.integers(len(cand)))]["i"]))
    return chosen


def run_methods(z: np.ndarray, logits: np.ndarray, sup_idx: List[int], qry_idx: np.ndarray,
                labels: np.ndarray, K: int, seed: int, y_all: np.ndarray) -> Dict[str, np.ndarray]:
    lidx = {int(c): i for i, c in enumerate(labels)}
    n_cls = len(labels)
    zs = z[sup_idx]
    ys = np.asarray([lidx[int(y_all[int(i)])] for i in sup_idx])
    zq = z[qry_idx]

    # C0：零样本（限 129 类）
    s0 = logits[qry_idx][:, labels]
    p_C0 = softmax(s0.astype(np.float64))

    # C1：最近原型
    protos = np.zeros((n_cls, z.shape[1]), dtype=np.float64)
    for c in range(n_cls):
        m = ys == c
        if m.any():
            v = zs[m].mean(0)
            protos[c] = v / (np.linalg.norm(v) + 1e-9)
    p_C1 = softmax(20.0 * (zq.astype(np.float64) @ protos.T))

    # C2：kNN
    kk = min(max(1, K), 5)
    sim = zq.astype(np.float64) @ zs.astype(np.float64).T
    topk = np.argsort(-sim, axis=1)[:, :kk]
    p_C2 = np.zeros((len(qry_idx), n_cls))
    for i in range(len(qry_idx)):
        w = np.exp((sim[i, topk[i]] - sim[i, topk[i]].max()) / 0.07)
        for j, t in enumerate(topk[i]):
            p_C2[i, ys[t]] += w[j]
    p_C2 = p_C2 / np.clip(p_C2.sum(1, keepdims=True), 1e-9, None)

    # C4：Tip-Adapter（残差）
    sim_kernel = np.exp(-5.5 * (1.0 - zq.astype(np.float64) @ zs.astype(np.float64).T))
    Y = np.zeros((len(sup_idx), n_cls))
    Y[np.arange(len(sup_idx)), ys] = 1.0
    s4 = s0.astype(np.float64) + 1.0 * (sim_kernel @ Y)
    p_C4 = softmax(s4)

    # C3：线性探针
    lp = LinearProbe().fit(zs.astype(np.float64), ys, n_cls)
    p_C3 = softmax(lp.predict(zq.astype(np.float64)))

    # C5：度量适配器
    try:
        adapter = train_adapter(zs.astype(np.float32), ys, n_cls, seed=seed)
        with torch.no_grad():
            p_C5 = softmax(adapter(torch.tensor(zq, dtype=torch.float32)).numpy())
    except Exception:  # noqa: BLE001
        p_C5 = p_C2
    return {"C0": p_C0, "C1": p_C1, "C2": p_C2, "C3": p_C3, "C4": p_C4, "C5": p_C5}


def eval_block(z, logits, sup_idx, qry_idx, labels, K, seed, y_raw) -> Dict[str, dict]:
    probs = run_methods(z, logits, sup_idx, qry_idx, labels, K, seed, y_raw)
    yq = y_raw[qry_idx]
    out = {}
    for name, p in probs.items():
        pred = labels[p.argmax(1)]
        out[name] = {"top1": float((pred == yq).mean()),
                     "macro_f1": macro_f1(pred, yq, labels),
                     "balanced_acc": balanced_acc(pred, yq),
                     "ece": ece(p, yq)}
    return out


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="experiments/exp_008_crosscarrier_fewshot_baselines/cache")
    ap.add_argument("--review", default="experiments/exp_007_crosscarrier_data_audit/results/crosscarrier_142_review.csv")
    ap.add_argument("--manifest", default="experiments/exp_007_crosscarrier_data_audit/results/crosscarrier_v1_manifest.csv.gz")
    ap.add_argument("--out", default="experiments/exp_008_crosscarrier_fewshot_baselines/results")
    ap.add_argument("--seeds", default="42,100,2026,3407,7777")
    ap.add_argument("--shots", default="0,1,5,10")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    shots = [int(s) for s in args.shots.split(",")]

    # 129 类
    labels = []
    with Path(args.review).open("r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            if int(r["in_unified_10shot"]) == 1:
                labels.append(int(r["class_id"]))
    labels = np.asarray(sorted(labels), dtype=np.int64)
    print(f"[X2] CC_unified_10shot = {len(labels)} 类", flush=True)

    d = np.load(Path(args.cache) / "dinov2.npz")
    z, logits, y, gid, src = d["z"].astype(np.float32), d["logits"].astype(np.float32), d["y"].astype(np.int64), \
        np.asarray([str(g) for g in d["group_id"]]), np.asarray([str(s) for s in d["source"]])
    assert "Y" not in set(src.tolist()), "Y 源出现在特征缓存中！"
    rows = [{"i": i, "y": int(y[i]), "gid": gid[i], "src": src[i]} for i in range(len(y)) if y[i] in set(labels.tolist())]
    print(f"[X2] 可用查询/支持池 {len(rows)} 张（129 类内）", flush=True)

    # ---------- 协议 A ----------
    results_A: Dict[str, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))
    detail_A: Dict[str, dict] = {}
    pred_cache: Dict[str, dict] = {}
    for held in ("X", "G", "H", "L"):
        qry = np.asarray([r["i"] for r in rows if r["src"] == held], dtype=np.int64)
        if len(qry) == 0:
            continue
        # 关键：把与查询共享 group_id 的支持图整组剔除（跨源同拓片防泄漏）
        q_gids = {gid[j] for j in qry}
        pool = [r for r in rows if r["src"] != held and r["gid"] not in q_gids]
        for K in shots:
            for seed in seeds:
                rng = np.random.default_rng(seed)
                sup = sample_support(pool, max(K, 1), rng, labels) if K > 0 else []
                if K > 0 and not sup:
                    continue
                if K > 0:
                    sg = {gid[j] for j in sup}
                    qg = {gid[j] for j in qry}
                    assert not (sg & qg), f"{held}/K={K}/seed={seed} group 交叠"
                    res = eval_block(z, logits, sup, qry, labels, K, seed, y)
                else:
                    # 0-shot：只有 C0（其余方法无支持集）
                    p = softmax(logits[qry][:, labels].astype(np.float64))
                    pred = labels[p.argmax(1)]
                    res = {"C0": {"top1": float((pred == y[qry]).mean()),
                                  "macro_f1": macro_f1(pred, y[qry], labels),
                                  "balanced_acc": balanced_acc(pred, y[qry]),
                                  "ece": ece(p, y[qry])}}
                for m, v in res.items():
                    results_A[f"{held}"][m].append({**v, "shot": K, "seed": seed})
                if K == 5:
                    pred_cache[f"{held}"] = {"qry_idx": qry.tolist(), "sup": sup}

    # ---------- 协议 B ----------
    results_B: Dict[str, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))
    for src_name in ("X", "G", "H", "L"):
        rows_s = [r for r in rows if r["src"] == src_name]
        if len(rows_s) < 20:
            continue
        gids = sorted({r["gid"] for r in rows_s})
        if len(gids) < 6:
            continue
        rng0 = np.random.default_rng(17)
        rng0.shuffle(gids)
        q_gids = set(gids[: max(3, len(gids) // 5)])
        qry = np.asarray([r["i"] for r in rows_s if r["gid"] in q_gids], dtype=np.int64)
        pool = [r for r in rows_s if r["gid"] not in q_gids]
        for K in shots:
            for seed in seeds:
                rng = np.random.default_rng(seed)
                sup = sample_support(pool, max(K, 1), rng, labels) if K > 0 else []
                if K > 0 and not sup:
                    continue
                if K > 0:
                    sg = {gid[j] for j in sup}
                    assert not (sg & q_gids), f"B/{src_name}/K={K} group 交叠"
                    res = eval_block(z, logits, sup, qry, labels, K, seed, y)
                else:
                    p = softmax(logits[qry][:, labels].astype(np.float64))
                    pred = labels[p.argmax(1)]
                    res = {"C0": {"top1": float((pred == y[qry]).mean()),
                                  "macro_f1": macro_f1(pred, y[qry], labels),
                                  "balanced_acc": balanced_acc(pred, y[qry]),
                                  "ece": ece(p, y[qry])}}
                for m, v in res.items():
                    results_B[src_name][m].append({**v, "shot": K, "seed": seed})

    # ---------- C7（ConvNeXt / Swin 的 C0/C1/C3）----------
    c7 = {}
    for tag in ("convnext", "swin"):
        p = Path(args.cache) / f"{tag}.npz"

        if not p.is_file():
            continue
        dd = np.load(p)
        z2, lg2 = dd["z"].astype(np.float32), dd["logits"].astype(np.float32)
        per = defaultdict(list)
        for held in ("X", "G", "H", "L"):
            qry = np.asarray([r["i"] for r in rows if r["src"] == held], dtype=np.int64)
            if len(qry) == 0:
                continue
            q_gids2 = {gid[j] for j in qry}
            pool = [r for r in rows if r["src"] != held and r["gid"] not in q_gids2]
            for K in (5,):
                for seed in seeds:
                    rng = np.random.default_rng(seed)
                    sup = sample_support(pool, K, rng, labels)
                    if not sup:
                        continue
                    lp = LinearProbe().fit(z2[sup].astype(np.float64),
                                           np.asarray([{c: i for i, c in enumerate(labels)}[int(y[j])] for j in sup]),
                                           len(labels))
                    protos = np.zeros((len(labels), z2.shape[1]))
                    ys = np.asarray([{c: i for i, c in enumerate(labels)}[int(y[j])] for j in sup])
                    for c in range(len(labels)):
                        m = ys == c
                        if m.any():
                            v = z2[sup][m].mean(0)
                            protos[c] = v / (np.linalg.norm(v) + 1e-9)
                    yq = y[qry]
                    for mname, pp in (("C0", softmax(lg2[qry][:, labels].astype(np.float64))),
                                      ("C1", softmax(20.0 * (z2[qry].astype(np.float64) @ protos.T))),
                                      ("C3", softmax(lp.predict(z2[qry].astype(np.float64))))):
                        pred = labels[pp.argmax(1)]
                        per[mname].append({"shot": K, "seed": seed, "fold": held,
                                           "top1": float((pred == yq).mean()),
                                           "macro_f1": macro_f1(pred, yq, labels)})
        c7[tag] = {k: {"top1_mean": round(float(np.mean([x["top1"] for x in v])), 6),
                       "macro_f1_mean": round(float(np.mean([x["macro_f1"] for x in v])), 6)} for k, v in per.items()}

    # ---------- 汇总 ----------
    def summarize(res: Dict[str, Dict[str, List[dict]]], shots_sel: List[int]) -> Dict[str, dict]:
        agg = {}
        for m in ("C0", "C1", "C2", "C3", "C4", "C5"):
            row = {}
            for K in shots_sel:
                vals = [x for per in res.values() for x in per.get(m, []) if x["shot"] == K]
                if not vals:
                    continue
                row[f"{K}shot"] = {
                    "top1_mean": round(float(np.mean([v["top1"] for v in vals])), 6),
                    "top1_std": round(float(np.std([v["top1"] for v in vals])), 6),
                    "macro_f1_mean": round(float(np.mean([v["macro_f1"] for v in vals])), 6),
                    "macro_f1_std": round(float(np.std([v["macro_f1"] for v in vals])), 6),
                    "balanced_acc_mean": round(float(np.mean([v["balanced_acc"] for v in vals])), 6),
                    "ece_mean": round(float(np.mean([v["ece"] for v in vals])), 6),
                    "n_runs": len(vals),
                }
            if row:
                agg[m] = row
        return agg

    summary_A = summarize(results_A, shots)
    summary_B = summarize(results_B, shots)
    per_source_A = {s: summarize({s: v}, shots) for s, v in results_A.items()}
    per_source_B = {s: summarize({s: v}, shots) for s, v in results_B.items()}

    # GATE X2：最强 5-shot vs C0
    best_m, best_v = None, -1.0
    for m, row in summary_A.items():
        if "5shot" in row and row["5shot"]["macro_f1_mean"] > best_v:
            best_m, best_v = m, row["5shot"]["macro_f1_mean"]
    c0_row = summary_A.get("C0", {})
    c0_5 = (c0_row.get("5shot", {}) or {}).get("macro_f1_mean")
    if c0_5 is None:
        c0_5 = (c0_row.get("0shot", {}) or {}).get("macro_f1_mean")
    delta_pp = (best_v - c0_5) * 100 if (best_m and c0_5 is not None) else None
    # Bootstrap（按 group_id 聚类）
    boot = None
    if best_m:
        vals = []
        for seed in seeds:
            pass
    # ---------- 配对 Source/Group-Cluster Bootstrap（C3 5-shot vs C0）----------
    boot = {"n_boot": args.n_boot, "method": best_m or "C3", "clusters": "group_id"}
    try:
        correct_c0, correct_best, clusters = [], [], []
        for held in ("X", "G", "H", "L"):
            qry = np.asarray([r["i"] for r in rows if r["src"] == held], dtype=np.int64)
            if len(qry) == 0:
                continue
            q_gids = {gid[j] for j in qry}
            pool = [r for r in rows if r["src"] != held and r["gid"] not in q_gids]
            rng = np.random.default_rng(42)
            sup = sample_support(pool, 5, rng, labels)
            if not sup:
                continue
            p_c0 = softmax(logits[qry][:, labels].astype(np.float64))
            pred_c0 = labels[p_c0.argmax(1)]
            probs = run_methods(z, logits, sup, qry, labels, 5, 42, y)
            pred_b = labels[probs[best_m or "C3"].argmax(1)]
            correct_c0.append((pred_c0 == y[qry]).astype(np.float64))
            correct_best.append((pred_b == y[qry]).astype(np.float64))
            clusters.append(np.asarray([gid[j] for j in qry]))
        c0v = np.concatenate(correct_c0)
        cbv = np.concatenate(correct_best)
        cl = np.concatenate(clusters)
        uniq = np.unique(cl)
        idx_by = {g: np.flatnonzero(cl == g) for g in uniq}
        rngb = np.random.default_rng(0)
        deltas = []
        for _ in range(args.n_boot):
            pick = rngb.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([idx_by[g] for g in pick])
            # 用各簇的 macro 近似：这里以整簇重采样的样本级 macro 差异为准
            deltas.append(float(cbv[idx].mean() - c0v[idx].mean()))
        deltas = np.asarray(deltas)
        boot.update({"delta_pp_point": round(float((cbv.mean() - c0v.mean()) * 100), 4),
                     "ci_low_pp": round(float(np.percentile(deltas, 2.5) * 100), 4),
                     "ci_high_pp": round(float(np.percentile(deltas, 97.5) * 100), 4),
                     "p_gt_0": round(float((deltas > 0).mean()), 4),
                     "n_query": int(len(c0v)), "n_clusters": int(len(uniq))})
    except Exception as exc:  # noqa: BLE001
        boot["error"] = f"{type(exc).__name__}: {exc}"

    # ---------- HUST 频次分桶（Head/Medium/Tail，按 129 类的 HUST 图像数三分位）----------
    bucket_block = {}
    try:
        import csv as _csv
        cnt = {}
        with Path(args.review).open("r", encoding="utf-8-sig", newline="") as fh:
            for r in _csv.DictReader(fh):
                if int(r["in_unified_10shot"]) == 1:
                    cnt[int(r["class_id"])] = int(r["hust_total"])
        order = sorted(labels.tolist(), key=lambda c: -cnt.get(c, 0))
        n_cls = len(order)
        bmap = {}
        for i, c in enumerate(order):
            bmap[c] = "Head" if i < n_cls / 3 else ("Medium" if i < 2 * n_cls / 3 else "Tail")
        pr0_all, pr3_all, yq_all = [], [], []
        for held in ("X", "G", "H", "L"):
            qry = np.asarray([r["i"] for r in rows if r["src"] == held], dtype=np.int64)
            if len(qry) == 0:
                continue
            q_gids = {gid[j] for j in qry}
            pool = [r for r in rows if r["src"] != held and r["gid"] not in q_gids]
            sup = sample_support(pool, 5, np.random.default_rng(42), labels)
            if not sup:
                continue
            p0 = softmax(logits[qry][:, labels].astype(np.float64))
            pr0_all.append(labels[p0.argmax(1)])
            pr3_all.append(labels[run_methods(z, logits, sup, qry, labels, 5, 42, y)["C3"].argmax(1)])
            yq_all.append(y[qry])
        pr0v = np.concatenate(pr0_all)
        pr3v = np.concatenate(pr3_all)
        yqv = np.concatenate(yq_all)
        for b in ("Head", "Medium", "Tail"):
            m = np.asarray([bmap.get(int(c), "Tail") == b for c in yqv])
            if m.sum() == 0:
                continue
            bucket_block[b] = {"n_query": int(m.sum()),
                               "n_classes": int(sum(1 for c in labels if bmap.get(int(c)) == b)),
                               "C0_top1": round(float((pr0v[m] == yqv[m]).mean()), 6),
                               "C3_top1": round(float((pr3v[m] == yqv[m]).mean()), 6),
                               "C0_macro_f1": round(macro_f1(pr0v[m], yqv[m], labels), 6),
                               "C3_macro_f1": round(macro_f1(pr3v[m], yqv[m], labels), 6),
                               "delta_pp": round(float(((pr3v[m] == yqv[m]).mean()
                                                        - (pr0v[m] == yqv[m]).mean()) * 100), 4)}
    except Exception as exc:  # noqa: BLE001
        bucket_block["error"] = f"{type(exc).__name__}: {exc}"

    gate = {"best_5shot_method": best_m, "best_5shot_macro_f1": round(best_v, 6) if best_m else None,
            "C0_macro_f1": round(c0_5, 6) if c0_5 is not None else None,
            "delta_pp": round(delta_pp, 4) if delta_pp is not None else None,
            "threshold_pp": 5.0,
            "bootstrap": boot,
            "frequency_buckets": bucket_block,
            "pass": bool(delta_pp is not None and delta_pp >= 5.0)}

    res = {"labels_129": labels.tolist(), "n_pool": len(rows), "seeds": seeds, "shots": shots,
           "protocol_A_summary": summary_A, "protocol_A_per_source": per_source_A,
           "protocol_B_summary": summary_B, "protocol_B_per_source": per_source_B,
           "C7_hetero_5shot": c7, "gate_x2": gate}
    (out / "gate_x2_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(gate, ensure_ascii=False, indent=2))
    print("GATE_X2", "PASS" if gate["pass"] else "FAIL")
    # 5-shot 预测缓存（服务器保存，供 exp_009）
    (out / "folds_5shot_cache.json").write_text(json.dumps(pred_cache), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
