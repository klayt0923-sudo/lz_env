#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_010a：为 HUST 开发源 9,613 张图像提取 DINOv2 patch 特征（256×768, fp16）。

用于 B3 局部 Patch 匹配。仅读 `exp_008` 的 cache 路径列表（Y 源已排除）。
输出：`cache/dinov2_patches.npy`（memmap 友好，N×256×768 fp16）+ `cache/patch_index.json`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

NUM_CLASSES = 254


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz")
    ap.add_argument("--ckpt", default="checkpoints/exp_001c/A0_80_full_s42/best_val_macro_f1.pt")
    ap.add_argument("--data-root", default=str(Path.home() / "data/LZ/data"))
    ap.add_argument("--torch-home", default=str(Path.home() / "data/LZ/torch_home"))
    ap.add_argument("--out", default="experiments/exp_010a/cache")
    ap.add_argument("--batch", type=int, default=48)
    args = ap.parse_args()

    from models.backbone_factory import build_model
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(args.cache)
    paths = [str(x) for x in d["path"]]
    n = len(paths)
    print(f"[patch] {n} 张", flush=True)

    model, meta = build_model("dinov2_b14_full", num_classes=NUM_CLASSES, torch_home=args.torch_home)
    st = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(st["model"])
    model = model.cuda().eval()
    mean = torch.tensor(meta["mean"]).view(1, 3, 1, 1).cuda()
    std = torch.tensor(meta["std"]).view(1, 3, 1, 1).cuda()

    arr = np.lib.format.open_memmap(out / "dinov2_patches.npy", mode="w+", dtype=np.float16,
                                    shape=(n, 256, 768))
    root = Path(args.data_root) / "HUST-OBC"
    buf, idxs = [], []
    done = 0

    def flush():
        nonlocal buf, idxs, done
        if not buf:
            return
        x = torch.stack(buf).cuda()
        x = (x - mean) / std
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            o = model(x, return_patches=True)
        p = o["patches"].float().half().cpu().numpy()
        for k, i in enumerate(idxs):
            arr[i] = p[k]
        done += len(idxs)
        buf, idxs = [], []
        if done % 960 == 0 or done == n:
            print(f"[patch] {done}/{n}", flush=True)

    for i, rel in enumerate(paths):
        im = Image.open(root / rel).convert("L").resize((224, 224), Image.BICUBIC)
        g = np.asarray(im, dtype=np.float32) / 255.0
        buf.append(torch.from_numpy(np.stack([g] * 3, axis=0)))
        idxs.append(i)
        if len(buf) >= args.batch:
            flush()
    flush()
    arr.flush()
    (out / "patch_index.json").write_text(json.dumps({"n": n, "dim": [256, 768], "dtype": "float16"},
                                                     indent=2), encoding="utf-8")
    print(f"[patch] → {out/'dinov2_patches.npy'} ({(out/'dinov2_patches.npy').stat().st_size/2**30:.2f} GB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
