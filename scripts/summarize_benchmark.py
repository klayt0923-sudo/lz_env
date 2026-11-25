#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_001b：横向对比汇总（读 metrics_*.json + logits npz，出主表 + Cluster Bootstrap）。

用法（repo 根目录，纯 CPU）：
    PYTHONPATH=. python scripts/summarize_benchmark.py \
        --outdir experiments/exp_001b_backbone_benchmark \
        --npz-dir experiments/exp_001_jiandu_baseline \
        --model B_resnet50:resnet50 --model B_convnext_b:convnext_base ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from utils.metrics import paired_source_cluster_bootstrap


def load_npz(p: Path) -> Dict[str, np.ndarray]:
    d = np.load(p, allow_pickle=True)
    return {"logits": d["logits"].astype(np.float64), "targets": d["targets"].astype(np.int64),
            "sample_id": [str(x) for x in d["sample_id"]], "source_id": [str(x) for x in d["source_id"]]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="experiments/exp_001b_backbone_benchmark")
    ap.add_argument("--npz-dir", default="experiments/exp_001_jiandu_baseline")
    ap.add_argument("--model", action="append", required=True, help="exp_name:arch_label")
    ap.add_argument("--baseline", default="A0_100_nostop", help="对照基线实验名（npz + metrics）")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    npz_dir = Path(args.npz_dir)
    rows: List[Dict[str, object]] = []
    table_lines = [
        "| 模型 | arch | val Top-1 | val Macro-F1 | test Top-1 | test Macro-F1 | Head | Medium | Tail | "
        "R@5 | R@10 | ECE | NLL | 参数量(M) | 峰值显存(GB) | 耗时(min) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for spec in args.model:
        name, label = spec.split(":")
        mf = outdir / f"metrics_{name}.json"
        if not mf.is_file():
            print(f"[skip] 缺 {mf}")
            continue
        d = json.loads(mf.read_text(encoding="utf-8"))
        v, t = d.get("val_model", {}), d.get("test_frozen", {})
        lat = {}
        for cand in (outdir / f"latency_{label}.json", outdir / f"latency_{name}.json"):
            if cand.is_file():
                lat = json.loads(cand.read_text(encoding="utf-8"))
                break
        row = {
            "exp": name, "arch": label,
            "val_top1": v.get("balanced_top1"), "val_macro_f1": v.get("balanced_macro_f1"),
            "test_top1": t.get("balanced_top1"), "test_macro_f1": t.get("balanced_macro_f1"),
            "test_head_f1": t.get("f1_head"), "test_medium_f1": t.get("f1_medium"),
            "test_tail_f1": t.get("f1_tail"),
            "recall_at_5": t.get("recall_at_5"), "recall_at_10": t.get("recall_at_10"),
            "ece": t.get("ece"), "nll": t.get("nll"),
            "ece_calibrated": d.get("test_frozen_calibrated", {}).get("ece"),
            "nll_calibrated": d.get("test_frozen_calibrated", {}).get("nll"),
            "T_star": d.get("temperature", {}).get("T"),
            "params_M": round(lat.get("params_trainable", 0) / 1e6, 1) if lat else None,
            "peak_mem_gb": d.get("peak_mem_gb"),
            "elapsed_min": d.get("elapsed_min"),
            "latency_ms": lat.get("latency_ms_per_img_b1"),
            "res_top1": {k: t.get(f"top1_res_{k}") for k in ("lt64", "64_96", "96_160", "160_256", "gt256")},
            "cross_bucket_cm": t.get("cross_bucket_cm"),
            "tail_sub": t.get("tail_sub_buckets"),
            "bucket_identity_error": t.get("bucket_identity_error"),
            "checkpoint_audit": d.get("checkpoint_audit"),
        }
        rows.append(row)
        table_lines.append(
            f"| {name} | {label} | {row['val_top1']:.4f} | {row['val_macro_f1']:.4f} | "
            f"{row['test_top1']:.4f} | {row['test_macro_f1']:.4f} | {row['test_head_f1']:.4f} | "
            f"{row['test_medium_f1']:.4f} | {row['test_tail_f1']:.4f} | {row['recall_at_5']:.4f} | "
            f"{row['recall_at_10']:.4f} | {row['ece']:.4f} | {row['nll']:.4f} | "
            f"{row['params_M'] if row['params_M'] is not None else 'n/a'} | {row['peak_mem_gb']:.2f} | "
            f"{row['elapsed_min']:.1f} |")

    # Cluster bootstrap：每个候选 vs baseline
    base_npz = npz_dir / f"logits_{args.baseline}_test_frozen.npz"
    boot: Dict[str, object] = {}
    if base_npz.is_file():
        B = load_npz(base_npz)
        for row in rows:
            p = npz_dir / f"logits_{row['exp']}_test_frozen.npz"
            if not p.is_file():
                continue
            A = load_npz(p)
            if not np.array_equal(A["sample_id"], B["sample_id"]):
                print(f"[warn] {row['exp']} 与 baseline 样本顺序不一致，跳过 bootstrap")
                continue
            res = paired_source_cluster_bootstrap(
                B["targets"], B["logits"].argmax(1), A["logits"].argmax(1),
                B["source_id"], 254, args.n_boot)
            boot[row["exp"]] = res

    result = {"baseline": args.baseline, "models": rows, "cluster_bootstrap": boot,
              "table_markdown": "\n".join(table_lines)}
    (outdir / "summary_benchmark.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                   encoding="utf-8")
    (outdir / "summary_benchmark.md").write_text(
        "# exp_001b 横向对比（自动生成）\n\n" + "\n".join(table_lines) + "\n", encoding="utf-8")
    print("\n".join(table_lines))
    if boot:
        print("\n[cluster-bootstrap vs baseline]")
        for k, v in boot.items():
            print(f"  {k}: ΔTop1={v['top1']['delta_b_minus_a']:+.4f} CI={v['top1']['ci95']} "
                  f"p={v['top1']['p_two_sided']}; ΔMacroF1={v['macro_f1']['delta_b_minus_a']:+.4f} "
                  f"CI={v['macro_f1']['ci95']} p={v['macro_f1']['p_two_sided']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
