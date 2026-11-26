#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_002：用冻结的 A0_80_full(seed=42) 提取并缓存 Phase 2 特征。

缓存内容（写 experiments/exp_002_comparator_and_gate3/cache/）：
  * protos.pt                 [254, 512] 类别原型（train_backbone 的 z 均值 → L2 归一化，无 EMA）
  * pair_fit.pt / pair_dev.pt / val_rank_tune.pt / val_rank_eval.pt
        patches fp16 [N,256,768] + z fp32 [N,512] + logits fp32 [N,254] + y + sample_id + source_id

严禁：读取 test_frozen / val_agent / agent_train 的图像。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data.jiandu_dataset import JianduDataset, build_transform
from models.backbone_factory import build_model

NUM_CLASSES = 254


class SubsetRows(Dataset):
    """按 rows csv 里的 sample_id 过滤后的子集（只读图像，不读标签文件）。"""

    def __init__(self, base: JianduDataset, keep_ids: set):
        self.base = base
        self.index = [i for i, s in enumerate(base.samples) if str(s["sample_id"]) in keep_ids]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int):
        return self.base[self.index[i]]


def load_ids(path: Path) -> set:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return {r["sample_id"] for r in csv.DictReader(fh)}


@torch.no_grad()
def run_split(model, ds: Dataset, device, batch_size: int, want_patches: bool,
              log_every: int = 200) -> Dict[str, object]:
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)
    patches, zs, logits, ys, sids, srcs = [], [], [], [], [], []
    t0 = time.time()
    for i, batch in enumerate(loader):
        x = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(x, return_patches=want_patches)
        zs.append(out["z"].float().cpu())
        logits.append(out["logits"].float().cpu())
        if want_patches:
            patches.append(out["patches"].float().half().cpu())
        ys.append(batch["target"].cpu())
        sids.extend([str(s) for s in batch["sample_id"]])
        srcs.extend([str(s) for s in batch["source_id"]])
        if log_every and (i + 1) % log_every == 0:
            print(f"    {i+1} batches, {len(sids)} imgs, {time.time()-t0:.0f}s", flush=True)
    out = {"z": torch.cat(zs), "logits": torch.cat(logits), "y": torch.cat(ys),
           "sample_id": sids, "source_id": srcs}
    if want_patches:
        out["patches"] = torch.cat(patches)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase2 冻结特征缓存")
    ap.add_argument("--data-root", default=str(Path.home() / "data/LZ/data/Jiandu_Core_254"))
    ap.add_argument("--manifest", default="experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz")
    ap.add_argument("--ckpt", default="checkpoints/exp_001c/A0_80_full_s42/best_val_macro_f1.pt")
    ap.add_argument("--splits-dir", default="experiments/exp_002_comparator_and_gate3/splits")
    ap.add_argument("--out", default="experiments/exp_002_comparator_and_gate3/cache")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    model, meta = build_model("dinov2_b14_full", num_classes=NUM_CLASSES,
                              torch_home=os.environ.get("TORCH_HOME"))
    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    print(f"[cache] 载入 {args.ckpt}（epoch={state.get('epoch')} best={state.get('best_metric'):.4f}）")
    mean, std = meta["mean"], meta["std"]

    # ---------- 1) 类别原型：train_backbone 的 z 均值 ----------
    t0 = time.time()
    bb_ds = JianduDataset(args.data_root, "train_backbone", args.manifest,
                          transform=build_transform(False, 224, False, mean=mean, std=std),
                          verify_manifest=False)
    bb = run_split(model, bb_ds, device, args.batch_size, want_patches=False, log_every=400)
    y = bb["y"].numpy()
    z = bb["z"].numpy()
    protos = np.zeros((NUM_CLASSES, z.shape[1]), dtype=np.float32)
    for c in range(NUM_CLASSES):
        m = y == c
        if m.any():
            protos[c] = z[m].mean(axis=0)
    protos /= np.maximum(np.linalg.norm(protos, axis=1, keepdims=True), 1e-8)
    torch.save({"protos": torch.from_numpy(protos),
                "counts": torch.from_numpy(np.bincount(y, minlength=NUM_CLASSES)),
                "source": args.ckpt}, out / "protos.pt")
    print(f"[cache] 原型完成 {time.time()-t0:.0f}s，train_backbone n={len(y)}")

    # ---------- 2) 各工作分区的 patches/z/logits ----------
    plan = [("pair_fit", "train_policy"), ("pair_dev", "train_policy"),
            ("val_rank_tune", "val_model"), ("val_rank_eval", "val_model")]
    for split, base_split in plan:
        t0 = time.time()
        base = JianduDataset(args.data_root, base_split, args.manifest,
                             transform=build_transform(False, 224, False, mean=mean, std=std),
                             verify_manifest=False)
        keep = load_ids(Path(args.splits_dir) / f"rows_{split}.csv")
        sub = SubsetRows(base, keep)
        print(f"[cache] {split}: {len(sub)} 张（来自 {base_split}，keep={len(keep)}）")
        rec = run_split(model, sub, device, args.batch_size, want_patches=True, log_every=400)
        torch.save(rec, out / f"{split}.pt")
        print(f"[cache] {split} 完成 {time.time()-t0:.0f}s "
              f"patches={tuple(rec['patches'].shape)} z={tuple(rec['z'].shape)}")

    manifest = {
        "ckpt": args.ckpt, "epoch": int(state.get("epoch", -1)),
        "best_metric": float(state.get("best_metric", -1.0)),
        "backbone": "dinov2_b14_full", "patch_tokens": 256, "patch_dim": 768, "z_dim": 512,
        "files": sorted(p.name for p in out.glob("*.pt")),
        "sealed_not_touched": ["test_frozen", "val_agent", "agent_train"],
    }
    (out / "cache_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    print("[cache] manifest →", out / "cache_manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
