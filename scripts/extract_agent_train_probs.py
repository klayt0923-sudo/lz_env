#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_005：为 agent_train（2,621 张）计算全部 6 个专家的 logits（仅此一次，供路由实验使用）。

严格只读 `train_policy` 分区的 agent_train 派生行；不触碰 val_agent / test_frozen。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from data.jiandu_manifest import DEFAULT_MANIFEST, build_index, read_rows
from models.backbone_factory import build_model
from scripts.run_probe_a2_and_struct import ViewNet, eval_split, rows_for

NUM_CLASSES = 254
PLAN = {"B0": ("rgb", 224), "S1": ("gray", 224), "S3": ("rgb", 224),
        "HR2-336": ("rgb", 336), "s3407": ("rgb", 224), "s2026": ("rgb", 224)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(Path.home() / "data/LZ/data/Jiandu_Core_254"))
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--splits-dir", default="experiments/exp_002_comparator_and_gate3/splits")
    ap.add_argument("--ckpt-003", default="checkpoints/exp_003")
    ap.add_argument("--ckpt-001c", default="checkpoints/exp_001c")
    ap.add_argument("--torch-home", default=str(Path.home() / "data/LZ/torch_home"))
    ap.add_argument("--out", default="experiments/exp_005_utility_agent_and_conditional_mllm/results/agent_probs")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    index = build_index(read_rows(args.manifest, verify=False), allow_sealed=False)
    rows = rows_for(index, "agent_train", Path(args.splits_dir))
    print(f"[agent] rows={len(rows)}", flush=True)

    for name, (mode, size) in PLAN.items():
        backbone, _ = build_model("dinov2_b14_full", num_classes=NUM_CLASSES, torch_home=args.torch_home)
        if name in ("B0", "s3407", "s2026"):
            tag = "A0_80_full_s42" if name == "B0" else f"A0_80_full_{name}"
            s = torch.load(Path(args.ckpt_001c) / tag / "best_val_macro_f1.pt",
                           map_location="cpu", weights_only=False)
            backbone.load_state_dict(s["model"])
            model = ViewNet(backbone, mode).to(dev)
        else:
            s = torch.load(Path(args.ckpt_001c) / "A0_80_full_s42/best_val_macro_f1.pt",
                           map_location="cpu", weights_only=False)
            backbone.load_state_dict(s["model"])
            model = ViewNet(backbone, mode).to(dev)
            s2 = torch.load(Path(args.ckpt_003) / name / "best_val_rank_tune.pt",
                            map_location="cpu", weights_only=False)
            model.backbone.load_state_dict(s2.get("backbone") or s2["model"])
            if model.adapter is not None and s2.get("adapter") is not None:
                model.adapter.load_state_dict(s2["adapter"])
        tl, ty, sids = eval_split(model, args.data_root, rows, "rgb" if name == "S3" else mode, size, dev)
        np.savez_compressed(out / f"{name}.npz", logits=tl.astype(np.float16), targets=ty,
                            sample_id=np.array(sids))
        print(f"[agent] {name:8s} n={len(ty)} saved", flush=True)
        del model
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
