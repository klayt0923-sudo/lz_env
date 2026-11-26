#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_001b R4：用 3 种子 A0_80 在 train_policy 上的折外预测构建 Group-held-out 混淆图。

三个约束：
  1. **只用 train_policy**（9,296 张，A0_80 训练时完全没见过）——绝不碰 test_frozen / val_agent；
  2. 每个种子先用自己的 T*（在 val_model 上拟合）做温度标定，再对概率取平均（Probability Averaging）；
  3. 混淆边要求 **≥2/3 种子一致**才算高置信；输出 JSON（含 100 组 GATE 3 抽检字对）。

用法（repo 根目录）：
    PYTHONPATH=. python scripts/build_oof_confusion_graph.py \
        --seed-exp A0_80_s42 --seed-exp A0_80_s3407 --seed-exp A0_80_s2026 \
        --out experiments/exp_001b_ce_baseline_3seed/oof_confusion_graph_A0_80.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from data.jiandu_manifest import DEFAULT_MANIFEST, build_index, class_counts, read_rows
from utils.metrics import class_buckets_from_train_counts, negative_log_likelihood, softmax as np_softmax

NUM_CLASSES = 254
BUCKET_NAMES = ("Head", "Medium", "Tail")


def load_npz(p: Path) -> Dict[str, np.ndarray]:
    d = np.load(p, allow_pickle=True)
    return {"logits": d["logits"].astype(np.float64), "targets": d["targets"].astype(np.int64),
            "sample_id": [str(x) for x in d["sample_id"]], "source_id": [str(x) for x in d["source_id"]]}


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    best_nll, best_t = float("inf"), 1.0
    for t in np.linspace(0.5, 5.0, 181):
        nll = negative_log_likelihood(np_softmax(logits / t), targets)
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t


def main() -> int:
    ap = argparse.ArgumentParser(description="A0_80 3 种子折外混淆图")
    ap.add_argument("--seed-exp", action="append", required=True)
    ap.add_argument("--src-dir", default="experiments/exp_001_baseline_3seed")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--class-stats", default="experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_class_stats.csv")
    ap.add_argument("--out", default="experiments/exp_001b_ce_baseline_3seed/oof_confusion_graph_A0_80.json")
    ap.add_argument("--min-consistency", type=int, default=2)
    ap.add_argument("--n-pairs", type=int, default=100)
    args = ap.parse_args()

    src = Path(args.src_dir)
    rows = read_rows(args.manifest, verify=False)
    index = build_index(rows, allow_sealed=False)
    train_counts = class_counts(index.rows("train_backbone"))
    buckets = class_buckets_from_train_counts(train_counts)

    class_names = [f"c{i}" for i in range(NUM_CLASSES)]
    cs = Path(args.class_stats)
    if cs.is_file():
        import csv
        with cs.open("r", encoding="utf-8-sig", newline="") as fh:
            meta = list(csv.DictReader(fh))
        meta.sort(key=lambda r: int(r["class_id"]))
        class_names = [r["class_name"] for r in meta]

    probs_sum = None
    per_seed_preds: List[np.ndarray] = []
    per_seed_T: Dict[str, float] = {}
    targets = None
    sample_ids = None

    for name in args.seed_exp:
        tp = src / f"logits_{name}_train_policy.npz"
        vp = src / f"logits_{name}_val_model.npz"
        if not (tp.is_file() and vp.is_file()):
            print(f"[skip] {name}: 缺 {tp.name} 或 {vp.name}")
            continue
        pol, val = load_npz(tp), load_npz(vp)
        T = fit_temperature(val["logits"], val["targets"])
        per_seed_T[name] = round(T, 3)
        if targets is None:
            targets = pol["targets"]
            sample_ids = pol["sample_id"]
        else:
            assert np.array_equal(targets, pol["targets"]), "各 seed 的 policy 样本顺序不一致"
        p = np_softmax(pol["logits"] / T)
        probs_sum = p if probs_sum is None else probs_sum + p
        per_seed_preds.append(pol["logits"].argmax(1))       # 温度不改变 argmax

    if probs_sum is None:
        print("ERROR: 没有任何可用 seed")
        return 2

    n_seeds = len(per_seed_preds)
    probs_avg = probs_sum / n_seeds
    pred_avg = probs_avg.argmax(1)

    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(cm, (targets, pred_avg), 1)
    top1 = float((pred_avg == targets).mean())

    # 每类 top-3 混淆负类 + 跨种子一致性
    edges: List[Dict[str, object]] = []
    for c in range(NUM_CLASSES):
        row = cm[c].copy()
        row[c] = 0
        if row.sum() == 0:
            continue
        for pred_c in np.argsort(-row)[:3]:
            cnt = int(row[pred_c])
            if cnt == 0:
                continue
            consistent = 0
            for preds in per_seed_preds:
                m = (targets == c) & (preds != c)
                if not m.any():
                    continue
                # 该 seed 下 c 类最常被误判成的类是否等于 pred_c
                wrong = preds[m]
                top_pred = np.bincount(wrong, minlength=NUM_CLASSES).argmax()
                consistent += int(top_pred == pred_c)
            bt, bp = int(buckets[c]), int(buckets[pred_c])
            edges.append({
                "true_id": int(c), "true": class_names[c],
                "pred_id": int(pred_c), "pred": class_names[pred_c],
                "count": cnt, "rate": round(cnt / int(cm[c].sum()), 4),
                "seed_consistency": consistent, "n_seeds": n_seeds,
                "pair_type": f"{BUCKET_NAMES[bt][:3]}-{BUCKET_NAMES[bp][:3]}",
                "true_train_images": int(train_counts[c]),
                "pred_train_images": int(train_counts[pred_c]),
            })

    high_conf = [e for e in edges if e["seed_consistency"] >= args.min_consistency]
    high_conf.sort(key=lambda e: (-e["seed_consistency"], -e["count"]))

    # 100 组抽检字对：按 pair_type 分层，优先高一致性 + 高计数
    by_type: Dict[str, List[Dict[str, object]]] = {}
    for e in high_conf:
        by_type.setdefault(str(e["pair_type"]), []).append(e)
    ordered_types = ["Hea-Med", "Hea-Tai", "Med-Tai", "Hea-Hea", "Med-Med", "Tai-Tai"]
    picked: List[Dict[str, object]] = []
    per_type = max(1, args.n_pairs // max(len([t for t in ordered_types if by_type.get(t)]), 1))
    for t in ordered_types:
        picked.extend(by_type.get(t, [])[:per_type])
    picked = picked[:args.n_pairs]
    if len(picked) < args.n_pairs:
        seen = {(e["true_id"], e["pred_id"]) for e in picked}
        for e in high_conf:
            if len(picked) >= args.n_pairs:
                break
            if (e["true_id"], e["pred_id"]) not in seen:
                picked.append(e)
                seen.add((e["true_id"], e["pred_id"]))

    result = {
        "protocol": {
            "split": "train_policy（A0_80 训练未见，Group-held-out）",
            "seeds": args.seed_exp, "temperature_per_seed": per_seed_T,
            "aggregation": "probability averaging (softmax(z/T) 平均后 argmax)",
            "min_seed_consistency": args.min_consistency,
            "note": "test_frozen / val_agent 全程未参与；本图仅供 Phase 2 Agent 构造与 GATE 3 抽检",
        },
        "policy_top1": round(top1, 4),
        "policy_n": int(len(targets)),
        "n_seeds_used": n_seeds,
        "n_edges_all": len(edges),
        "n_edges_high_confidence": len(high_conf),
        "top15_confusions": high_conf[:15],
        "audit_pairs_100": picked,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
        "class_buckets": [int(b) for b in buckets],
        "train_counts": [int(x) for x in train_counts],
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[graph] policy Top-1 = {top1:.4f}（n={len(targets)}，seeds={n_seeds}）")
    print(f"[graph] 全部边 {len(edges)}，高置信边(>= {args.min_consistency}/{n_seeds}) {len(high_conf)}")
    print("[graph] Top-10 折外易混对：")
    for e in high_conf[:10]:
        print(f"   {e['true']} → {e['pred']}  count={e['count']:4d} rate={e['rate']:.3f} "
              f"consistency={e['seed_consistency']}/{n_seeds} type={e['pair_type']} "
              f"train={e['true_train_images']}/{e['pred_train_images']}")
    print(f"[graph] → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
