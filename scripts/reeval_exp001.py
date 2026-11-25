#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_001 离线复评：用已导出的 logits .npz 重算指标（不重新训练）。

背景：`utils/metrics.py` v1 的桶内 Macro-F1 有 bug —— 对 254 类取平均时，把「只在预测里
出现、真值桶内不存在」的类算成 F1=0，导致 Head 桶从真实的 0.88 被稀释到 0.11。
修复后本脚本从 `logits_<exp>_<split>.npz` 重算 val_model / test_frozen 的全部指标，
输出 `<exp>_v2.json`，并与旧 json 并排打印差异。

用法（在服务器 repo 根目录）：
    python scripts/reeval_exp001.py --exp A0_100:train_full --exp A1_100:train_full \
        --exp A1_80_s42:train_backbone --exp A1_80_s3407:train_backbone
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from data.jiandu_manifest import DEFAULT_MANIFEST, class_counts, read_rows, build_index
from utils.metrics import compute_all_metrics


def evaluate_split(npz_path: Path, priors: np.ndarray, gamma: float) -> Dict[str, float]:
    d = np.load(npz_path, allow_pickle=True)
    logits = d["logits"]
    targets = d["targets"].astype(np.int64)
    freq = [str(x) for x in d["freq_bucket"]]
    res = [str(x) for x in d["resolution_bucket"]]
    names = [f"c{i}" for i in range(logits.shape[1])]
    return compute_all_metrics(logits, targets, names, freq, res,
                               log_prior=priors, gamma=gamma, num_classes=logits.shape[1])


def main() -> int:
    ap = argparse.ArgumentParser(description="exp_001 离线复评（修复桶内 F1 口径）")
    ap.add_argument("--exp", action="append", required=True, help="name:train_split")
    ap.add_argument("--outdir", default="experiments/exp_001_jiandu_baseline")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--gamma", type=float, default=1.0)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    rows = read_rows(args.manifest, verify=False)
    index = build_index(rows, allow_sealed=False)

    summary: List[Dict[str, object]] = []
    print(f"{'exp':<16}{'split':<8}{'metric':<24}{'old':>10}{'new':>10}{'delta':>10}")
    for spec in args.exp:
        name, train_split = spec.split(":")
        priors = np.asarray(class_counts(index.rows(train_split)), dtype=np.float64)
        priors = priors / priors.sum()
        rec: Dict[str, object] = {"exp_name": name, "train_split": train_split}

        for split, key in (("val_model", "val_model"), ("test_frozen", "test_frozen")):
            p = outdir / f"logits_{name}_{split}.npz"
            if not p.is_file():
                print(f"[skip] 缺少 {p}")
                continue
            new = evaluate_split(p, priors, args.gamma)
            rec[key] = new

            old = {}
            old_file = outdir / f"metrics_{name}.json"
            if old_file.is_file():
                old = json.loads(old_file.read_text(encoding="utf-8")).get(key, {})
            for m in ("balanced_top1", "balanced_macro_f1", "natural_top1",
                      "f1_head", "f1_medium", "f1_tail", "ece", "nll"):
                o, nv = old.get(m), new.get(m)
                if o is None:
                    continue
                print(f"{name:<16}{key:<8}{m:<24}{o:>10.4f}{nv:>10.4f}{nv - o:>+10.4f}")

        out_file = outdir / f"metrics_{name}_v2.json"
        out_file.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        summary.append({
            "exp": name, "train_split": train_split,
            "val_balanced_top1": rec.get("val_model", {}).get("balanced_top1"),
            "val_balanced_macro_f1": rec.get("val_model", {}).get("balanced_macro_f1"),
            "test_balanced_top1": rec.get("test_frozen", {}).get("balanced_top1"),
            "test_balanced_macro_f1": rec.get("test_frozen", {}).get("balanced_macro_f1"),
            "test_natural_macro_f1": rec.get("test_frozen", {}).get("natural_macro_f1"),
            "test_f1_head": rec.get("test_frozen", {}).get("f1_head"),
            "test_f1_medium": rec.get("test_frozen", {}).get("f1_medium"),
            "test_f1_tail": rec.get("test_frozen", {}).get("f1_tail"),
            "test_ece": rec.get("test_frozen", {}).get("ece"),
            "test_nll": rec.get("test_frozen", {}).get("nll"),
            "test_recall5": rec.get("test_frozen", {}).get("recall_at_5"),
            "test_recall10": rec.get("test_frozen", {}).get("recall_at_10"),
            "top1_res": {k: rec.get("test_frozen", {}).get(f"top1_res_{k}") for k in
                         ("lt64", "64_96", "96_160", "160_256", "gt256")},
        })

    (outdir / "summary_v2_fixed_buckets.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n[summary_v2_fixed_buckets.json]")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
