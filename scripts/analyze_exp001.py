#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_001 结果分析：配对 Bootstrap 显著性 + 温度标定 + 混淆分析 + train_policy 折外评估。

全部基于已导出的 `logits_<exp>_<split>.npz`（纯 numpy，CPU 秒级完成，不需要 GPU）。

用法（服务器 repo 根目录）：
    PYTHONPATH=. python scripts/analyze_exp001.py \
        --exp A1_100:train_full:1.0 A0_100:train_full:0.0 \
        --exp A1_80_s42:train_backbone:1.0 A1_80_s3407:train_backbone:1.0 \
        --base A0_100 --compare A1_100 \
        --out experiments/exp_001_jiandu_baseline/analysis_v1.json

产出：
  * paired_bootstrap：ΔTop-1 / ΔMacro-F1 的 95% CI 与双侧 p 值（分层重采样，类计数固定）
  * temperature：T*（在 val_model 上拟合 NLL）、标定前后 test ECE / NLL
  * confusion：test 上最高频的 20 个混淆对、Recall 最低的 15 个类
  * policy_oof：train_policy 折外预测的 Top-1 / Macro-F1（相对 val_model 的分布漂移）
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

NUM_CLASSES = 254


# --------------------------------------------------------------------------- #
def load_npz(path: Path) -> Dict[str, np.ndarray]:
    d = np.load(path, allow_pickle=True)
    return {
        "logits": d["logits"].astype(np.float64),
        "targets": d["targets"].astype(np.int64),
        "freq": np.asarray([str(x) for x in d["freq_bucket"]]),
        "sample_id": np.asarray([str(x) for x in d["sample_id"]]),
    }


def per_class_f1(pred: np.ndarray, tgt: np.ndarray, n_cls: int = NUM_CLASSES) -> np.ndarray:
    tp = np.bincount(tgt[pred == tgt], minlength=n_cls).astype(np.float64)
    fp = np.bincount(pred[pred != tgt], minlength=n_cls).astype(np.float64)
    fn = np.bincount(tgt[pred != tgt], minlength=n_cls).astype(np.float64)
    denom = 2 * tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), np.nan)
    return f1


def metrics_from_pred(pred: np.ndarray, tgt: np.ndarray) -> Tuple[float, float]:
    acc = float((pred == tgt).mean())
    f1 = per_class_f1(pred, tgt)
    macro = float(np.nanmean(f1))
    return acc, macro


def stratified_indices(tgt: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """按类分层有放回重采样，保持每类样本数不变（Macro-F1 的 CI 才干净）。"""
    out = []
    for c in range(NUM_CLASSES):
        idx = np.flatnonzero(tgt == c)
        if idx.size == 0:
            continue
        out.append(rng.choice(idx, size=idx.size, replace=True))
    return np.concatenate(out)


def paired_bootstrap(pred_a: np.ndarray, pred_b: np.ndarray, tgt: np.ndarray,
                     n_boot: int = 2000, seed: int = 17) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    a_acc, a_f1 = metrics_from_pred(pred_a, tgt)
    b_acc, b_f1 = metrics_from_pred(pred_b, tgt)
    d_acc, d_f1 = [], []
    for _ in range(n_boot):
        idx = stratified_indices(tgt, rng)
        aa, af = metrics_from_pred(pred_a[idx], tgt[idx])
        ba, bf = metrics_from_pred(pred_b[idx], tgt[idx])
        d_acc.append(ba - aa)
        d_f1.append(bf - af)

    d_acc, d_f1 = np.asarray(d_acc), np.asarray(d_f1)

    def summarise(base: float, comp: float, d: np.ndarray) -> Dict[str, float]:
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = 2 * min((d <= 0).mean(), (d >= 0).mean())
        return {
            "base": round(base, 4), "compare": round(comp, 4),
            "delta": round(comp - base, 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "p_two_sided": round(float(min(1.0, p)), 4),
            "p_gt0": round(float((d > 0).mean()), 4),
        }

    return {"top1": summarise(a_acc, b_acc, d_acc), "macro_f1": summarise(a_f1, b_f1, d_f1),
            "n_boot": n_boot, "seed": seed}


# --------------------------------------------------------------------------- #
def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ece_nll(probs: np.ndarray, tgt: np.ndarray, n_bins: int = 15) -> Tuple[float, float]:
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == tgt).astype(np.float64)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.any():
            ece += (m.sum() / len(tgt)) * abs(conf[m].mean() - correct[m].mean())
    nll = float(-np.log(np.clip(probs[np.arange(len(tgt)), tgt], 1e-12, 1)).mean())
    return float(ece), nll


def fit_temperature(val_logits: np.ndarray, val_tgt: np.ndarray,
                    grid: np.ndarray | None = None) -> Dict[str, float]:
    grid = grid if grid is not None else np.linspace(0.5, 5.0, 181)
    best = (1e9, 1.0)
    for t in grid:
        e, nll = ece_nll(softmax_np(val_logits / t), val_tgt)
        if nll < best[0]:
            best = (nll, float(t))
    return {"T": round(best[1], 3), "val_nll_at_T": round(best[0], 4)}


def confusion_top(pred: np.ndarray, tgt: np.ndarray, class_names: List[str],
                  top_k: int = 20) -> List[Dict[str, object]]:
    pairs: Dict[Tuple[int, int], int] = {}
    for p, t in zip(pred, tgt):
        if p != t:
            pairs[(int(t), int(p))] = pairs.get((int(t), int(p)), 0) + 1
    ranked = sorted(pairs.items(), key=lambda kv: -kv[1])[:top_k]
    return [{"true": class_names[t], "pred": class_names[p], "count": c,
             "true_id": t, "pred_id": p} for (t, p), c in ranked]


def worst_classes(pred: np.ndarray, tgt: np.ndarray, class_names: List[str],
                  bottom_k: int = 15) -> List[Dict[str, object]]:
    rows = []
    for c in range(NUM_CLASSES):
        m = tgt == c
        if not m.any():
            continue
        recall = float((pred[m] == c).mean())
        f1 = per_class_f1(pred[m], tgt[m])[c]
        rows.append({"class_id": c, "class_name": class_names[c], "n": int(m.sum()),
                     "recall": round(recall, 4), "f1": round(float(f1), 4)})
    return sorted(rows, key=lambda r: r["recall"])[:bottom_k]


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="exp_001 结果分析（bootstrap / 温度 / 混淆 / OOF）")
    ap.add_argument("--exp", action="append", required=True, help="name:train_split:gamma")
    ap.add_argument("--class-stats", default="experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_class_stats.csv")
    ap.add_argument("--base", default="", help="配对比较的基准实验名")
    ap.add_argument("--compare", default="", help="配对比较的对照实验名")
    ap.add_argument("--extra-pairs", default="", help="额外配对，形如 'A,B;A,C'")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--outdir", default="experiments/exp_001_jiandu_baseline")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    outdir = Path(args.outdir)

    # 类名（按 class_id 升序）
    class_names = [f"c{i}" for i in range(NUM_CLASSES)]
    cs = Path(args.class_stats)
    if cs.is_file():
        import csv
        with cs.open("r", encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        rows.sort(key=lambda r: int(r["class_id"]))
        class_names = [r["class_name"] for r in rows]
        assert len(class_names) == NUM_CLASSES

    data: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    for spec in args.exp:
        name, split, gamma = spec.split(":")
        data[name] = {"gamma": float(gamma), "train_split": split}
        for s in ("val_model", "test_frozen", "train_policy"):
            p = outdir / f"logits_{name}_{s}.npz"
            if p.is_file():
                data[name][s] = load_npz(p)

    result: Dict[str, object] = {"experiments": list(data.keys()), "bootstrap": {},
                                 "temperature": {}, "confusion": {}, "policy_oof": {}}

    # ---- 1) 配对 Bootstrap ----
    pairs = []
    if args.base and args.compare:
        pairs.append((args.base, args.compare))
    for chunk in [c for c in args.extra_pairs.split(";") if c.strip()]:
        a, b = chunk.split(",")
        pairs.append((a.strip(), b.strip()))

    for a, b in pairs:
        if a not in data or b not in data or "test_frozen" not in data[a] or "test_frozen" not in data[b]:
            print(f"[skip] 配对 {a} vs {b} 缺数据")
            continue
        da, db = data[a]["test_frozen"], data[b]["test_frozen"]
        assert np.array_equal(da["sample_id"], db["sample_id"]), "样本顺序不一致，无法配对"
        pa, pb = da["logits"].argmax(1), db["logits"].argmax(1)
        res = paired_bootstrap(pa, pb, da["targets"], n_boot=args.n_boot)
        res["note"] = f"{b} - {a}"
        result["bootstrap"][f"{b}_vs_{a}"] = res
        print(f"\n=== 配对 Bootstrap: {b} − {a}（n_boot={args.n_boot}）===")
        for k, v in res.items():
            if isinstance(v, dict):
                print(f"  {k:9s} {v['base']:.4f} → {v['compare']:.4f}  Δ={v['delta']:+.4f}  "
                      f"95%CI[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]  p={v['p_two_sided']:.4f}")

    # ---- 2) 温度标定 ----
    print("\n=== 温度标定（val_model 拟合 → test 应用）===")
    for name, d in data.items():
        if "val_model" not in d or "test_frozen" not in d:
            continue
        v, t = d["val_model"], d["test_frozen"]
        fit = fit_temperature(v["logits"], v["targets"])
        T = fit["T"]
        e0, n0 = ece_nll(softmax_np(t["logits"]), t["targets"])
        e1, n1 = ece_nll(softmax_np(t["logits"] / T), t["targets"])
        rec = {"T": T, "test_ece_before": round(e0, 4), "test_ece_after": round(e1, 4),
               "test_nll_before": round(n0, 4), "test_nll_after": round(n1, 4),
               "val_nll_at_T": fit["val_nll_at_T"]}
        result["temperature"][name] = rec
        print(f"  {name:14s} T*={T:5.2f}  ECE {e0:.4f}→{e1:.4f}  NLL {n0:.4f}→{n1:.4f}")

    # ---- 3) 混淆分析（取 A1_100，缺失则第一个实验）----
    focus = "A1_100" if "A1_100" in data else list(data)[0]
    if "test_frozen" in data[focus]:
        t = data[focus]["test_frozen"]
        pred = t["logits"].argmax(1)
        result["confusion"][focus] = {
            "top_pairs": confusion_top(pred, t["targets"], class_names),
            "worst_classes": worst_classes(pred, t["targets"], class_names),
        }
        print(f"\n=== 混淆分析（{focus} / test_frozen）===")
        for r in result["confusion"][focus]["top_pairs"][:8]:
            print(f"  {r['true']} → {r['pred']}: {r['count']}")

    # ---- 4) train_policy 折外评估 ----
    print("\n=== train_policy 折外（与 val_model 对照，量化分布漂移）===")
    for name, d in data.items():
        if "train_policy" not in d:
            continue
        def ev(x):
            pred = x["logits"].argmax(1)
            acc, macro = metrics_from_pred(pred, x["targets"])
            return round(acc, 4), round(macro, 4)
        pol = ev(d["train_policy"])
        val = ev(d["val_model"]) if "val_model" in d else (None, None)
        test = ev(d["test_frozen"]) if "test_frozen" in d else (None, None)
        result["policy_oof"][name] = {"policy_top1": pol[0], "policy_macro_f1": pol[1],
                                      "val_top1": val[0], "val_macro_f1": val[1],
                                      "test_top1": test[0], "test_macro_f1": test[1]}
        fmt = lambda v: "n/a" if v is None else f"{v:.4f}"
        print(f"  {name:14s} policy {fmt(pol[0])}/{fmt(pol[1])}  val {fmt(val[0])}/{fmt(val[1])}  "
              f"test {fmt(test[0])}/{fmt(test[1])}")

    out = Path(args.out) if args.out else outdir / "analysis_v1.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[analysis] → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
