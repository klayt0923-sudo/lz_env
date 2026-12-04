#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_004：为 Stage C 的 Task B 计算各专家在 pair_fit 上的 logits（CPU/GPU 均可）。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from data.jiandu_manifest import DEFAULT_MANIFEST, build_index, read_rows
from models.backbone_factory import build_model
from scripts.run_probe_a2_and_struct import ViewNet, eval_split, rows_for

NUM_CLASSES = 254
PLAN = {"HR2-Control-224": ("rgb", 224), "HR2-336": ("rgb", 336), "S1": ("gray", 224), "S3": ("rgb", 224)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="pair_fit")
    ap.add_argument("--data-root", default=str(Path.home() / "data/LZ/data/Jiandu_Core_254"))
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--splits-dir", default="experiments/exp_002_comparator_and_gate3/splits")
    ap.add_argument("--ckpt-dir", default="checkpoints/exp_003")
    ap.add_argument("--init-ckpt", default="checkpoints/exp_001c/A0_80_full_s42/best_val_macro_f1.pt")
    ap.add_argument("--torch-home", default=str(Path.home() / "data/LZ/torch_home"))
    ap.add_argument("--out", default="experiments/exp_004_mllm_lora_and_ensemble_audit/results")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dev = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = build_index(read_rows(args.manifest, verify=False), allow_sealed=False)
    rows = rows_for(index, args.split, Path(args.splits_dir))

    for name, (mode, size) in PLAN.items():
        backbone, _ = build_model("dinov2_b14_full", num_classes=NUM_CLASSES, torch_home=args.torch_home)
        st = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        backbone.load_state_dict(st["model"])
        model = ViewNet(backbone, mode).to(dev)
        bp = Path(args.ckpt_dir) / name / "best_val_rank_tune.pt"
        if bp.is_file():
            s = torch.load(bp, map_location="cpu", weights_only=False)
            model.backbone.load_state_dict(s.get("backbone") or s["model"])
            if model.adapter is not None and s.get("adapter") is not None:
                model.adapter.load_state_dict(s["adapter"])
        tl, ty, sids = eval_split(model, args.data_root, rows, mode, size, dev)
        p = out / f"logits_{name}_{args.split}.npz"
        np.savez_compressed(p, logits=tl.astype(np.float16), targets=ty, sample_id=np.array(sids))
        print(f"[pfx] {name:18s} {args.split} n={len(ty)} → {p.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
