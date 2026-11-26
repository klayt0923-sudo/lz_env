#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_001c：合并 9 大骨干（+1 个 bs128 对照）的全景对比表 + Cluster Bootstrap。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np

import scripts.audit_exp001b_p0 as ap
from data.jiandu_manifest import DEFAULT_MANIFEST, build_index, class_counts, read_rows
from utils.metrics import class_buckets_from_train_counts, paired_source_cluster_bootstrap

ROOT = Path("experiments")
DIR_B = ROOT / "exp_001b_backbone_benchmark"
DIR_C = ROOT / "exp_001c_audit_modern_baselines_a080"
NPZ = ROOT / "exp_001_jiandu_baseline"

MODELS = [
    ("B_resnet50", "resnet50", "ResNet-50 (2015)"),
    ("B_convnext_b", "convnext_base", "ConvNeXt-B (CVPR 2022)"),
    ("B_swin_b", "swin_base", "Swin-B (ICCV 2021)"),
    ("B_clip_vitb16", "clip_vitb16", "CLIP ViT-B/16 (2021)"),
    ("B_dinov2_full", "dinov2_b14_full", "DINOv2-B/14 Full (TMLR 2024)"),
    ("B_dinov2_last4_bs128", "dinov2_b14_last4", "DINOv2-B/14 last4 @bs128"),
    ("B_mambaout_b", "mambaout_base", "MambaOut-B (CVPR 2025)"),
    ("B_siglip2_b16", "siglip2_vitb16", "SigLIP2-B/16 (2025)"),
    ("B_eva02_b", "eva02_base", "EVA-02-B (2024)"),
    ("B_dinov2_reg4", "dinov2_reg4_full", "DINOv2-Reg4-B/14 (ICLR 2024)"),
]


def find_metrics(exp: str) -> Path | None:
    for d in (DIR_B, DIR_C, NPZ):
        p = d / f"metrics_{exp}.json"
        if p.is_file():
            return p
    return None


def find_latency(arch: str) -> Dict[str, object]:
    for d in (DIR_C, DIR_B):
        p = d / f"latency_{arch}.json"
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    return {}


def load_npz(p: Path):
    d = np.load(p, allow_pickle=True)
    return (d["logits"].astype(np.float64), d["targets"].astype(np.int64),
            [str(x) for x in d["source_id"]], [str(x) for x in d["sample_id"]])


def main() -> int:
    rows: List[Dict[str, object]] = []
    for exp, arch, label in MODELS:
        mp = find_metrics(exp)
        if mp is None:
            print(f"[skip] {exp}")
            continue
        d = json.loads(mp.read_text(encoding="utf-8"))
        v, t = d.get("val_model") or {}, d.get("test_frozen") or {}
        lat = find_latency(arch)
        rows.append({
            "exp": exp, "arch": arch, "label": label,
            "val_top1": v.get("balanced_top1"), "val_macro_f1": v.get("balanced_macro_f1"),
            "test_top1": t.get("balanced_top1"), "test_macro_f1": t.get("balanced_macro_f1"),
            "f1_head": t.get("f1_head"), "f1_medium": t.get("f1_medium"), "f1_tail": t.get("f1_tail"),
            "recall_at_5": t.get("recall_at_5"), "recall_at_10": t.get("recall_at_10"),
            "ece": t.get("ece"), "nll": t.get("nll"),
            "ece_cal": (d.get("test_frozen_calibrated") or {}).get("ece"),
            "nll_cal": (d.get("test_frozen_calibrated") or {}).get("nll"),
            "T_star": (d.get("temperature") or {}).get("T"),
            "identity_err": t.get("bucket_identity_error"),
            "cross_cm": t.get("cross_bucket_cm"),
            "tail_sub": t.get("tail_sub_buckets"),
            "res": {k: t.get(f"top1_res_{k}") for k in ("lt64", "64_96", "96_160", "160_256", "gt256")},
            "params_total_M": lat.get("params_total_M") or lat.get("params_total"),
            "params_train_M": lat.get("params_trainable_M") or lat.get("params_trainable"),
            "gflops": lat.get("gflops"),
            "latency_ms": lat.get("latency_ms_bs1") or lat.get("latency_ms_per_img_b1"),
            "peak_mem_gb": d.get("peak_mem_gb"), "elapsed_min": d.get("elapsed_min"),
        })

    # bootstrap vs dinov2_full（五指标版本，需要先注入类频/桶掩码全局量）
    idx = build_index(read_rows(DEFAULT_MANIFEST, verify=False), allow_sealed=False)
    _counts = class_counts(idx.rows("train_full"))
    _buck = class_buckets_from_train_counts(_counts)
    ap.COUNTS_GLOBAL = _counts
    ap.BUCKET_MASKS_GLOBAL = {b: (_buck == i) for i, b in enumerate(("Head", "Medium", "Tail"))}

    base_p = NPZ / "logits_B_dinov2_full_test_frozen.npz"
    boot: Dict[str, object] = {}
    if base_p.is_file():
        la, ya, sa, ida = load_npz(base_p)
        pa = la.argmax(1)
        for r in rows:
            if r["exp"] == "B_dinov2_full":
                continue
            p = NPZ / f"logits_{r['exp']}_test_frozen.npz"
            if not p.is_file():
                continue
            lb, yb, sb, idb = load_npz(p)
            if not np.array_equal(ida, idb):
                print(f"[warn] {r['exp']} 样本顺序与 dinov2_full 不一致")
                continue
            boot[r["exp"]] = ap.cluster_bootstrap_5(ya, pa, lb.argmax(1), sa, 2000)

    out = {"models": rows, "cluster_bootstrap_vs_dinov2_full": boot}
    (DIR_C / "benchmark_9_backbones.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")

    hdr = ("label", "valTop1", "valF1", "testTop1", "testF1", "H", "M", "T", "R@5", "R@10",
           "ECE", "ECE@T*", "NLL", "NLL@T*", "Params(M)", "Train(M)", "GFLOPs", "lat(ms)", "mem(GB)", "min")
    print(("%-32s" + "%9s" * 15 + "%8s" * 3 + "%7s") % hdr)
    for r in rows:
        f = lambda k, d0=None: (r.get(k) if r.get(k) is not None else (d0 if d0 is not None else float("nan")))
        print("%-32s%9.4f%9.4f%9.4f%9.4f%9.4f%9.4f%9.4f%9.4f%9.4f%9.4f%9.4f%9.4f%9.4f%9.1f%9.1f%9.1f%9.2f%9.2f%7.1f" % (
            r["label"], f("val_top1"), f("val_macro_f1"), f("test_top1"), f("test_macro_f1"),
            f("f1_head"), f("f1_medium"), f("f1_tail"), f("recall_at_5"), f("recall_at_10"),
            f("ece"), f("ece_cal"), f("nll"), f("nll_cal"),
            f("params_total_M"), f("params_train_M"), f("gflops"), f("latency_ms"),
            f("peak_mem_gb"), f("elapsed_min")))

    print("\n=== bootstrap vs B_dinov2_full ===")
    for k, v in boot.items():
        print(f"  {k:22s} ΔTop1={v['top1']['delta_b_minus_a']:+.4f} CI={v['top1']['ci95']} "
              f"p={v['top1']['p_two_sided']} | ΔMacro={v['macro_f1']['delta_b_minus_a']:+.4f} "
              f"CI={v['macro_f1']['ci95']} p={v['macro_f1']['p_two_sided']} | "
              f"ΔTail={v['f1_tail']['delta_b_minus_a']:+.4f} CI={v['f1_tail']['ci95']} p={v['f1_tail']['p_two_sided']}")

    print("\n=== resolution buckets ===")
    for r in rows:
        print(f"  {r['exp']:22s} " + " ".join(f"{k}={v:.4f}" for k, v in r["res"].items()))
    print(f"\n[out] {DIR_C / 'benchmark_9_backbones.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
