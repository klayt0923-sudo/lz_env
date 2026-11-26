#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_002：B2 规则差异图（前景对齐 + Sobel 边缘类均值 + 4×4 归一化）。

只用 train_backbone（冻结骨干的训练集）图像；绝不读 pair_fit/agent_train/test_frozen。
输出 cache/rule_maps.pt：{edge_64: [254,64,64] float16}
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from data.jiandu_dataset import JianduDataset

NUM_CLASSES = 254


def otsu_threshold(gray: np.ndarray) -> float:
    hist, _ = np.histogram(gray, bins=256, range=(0.0, 1.0))
    total = hist.sum()
    if total == 0:
        return 0.5
    sum_all = np.dot(np.arange(256), hist)
    w_b, sum_b, best_t, best_var = 0.0, 0.0, 0.5, -1.0
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > best_var:
            best_var, best_t = var, t / 255.0
    return float(best_t)


def foreground_crop(img: np.ndarray, pad_ratio: float = 0.08) -> np.ndarray:
    """Otsu 前景框 → 保纵横比裁剪（不足处补 0）。"""
    g = img.astype(np.float32) / 255.0
    if g.ndim == 3:
        g = g.mean(axis=2)
    t = otsu_threshold(g)
    mask = g < t                      # 简牍字多为深字浅底 → 前景为暗
    if mask.mean() < 1e-4 or mask.mean() > 0.95:
        return img
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = y1 - y0, x1 - x0
    pad = int(round(pad_ratio * max(h, w)))
    y0, y1 = max(0, y0 - pad), min(img.shape[0], y1 + pad)
    x0, x1 = max(0, x0 - pad), min(img.shape[1], x1 + pad)
    return img[y0:y1, x0:x1]


def sobel_magnitude(gray: torch.Tensor) -> torch.Tensor:
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)
    gx = torch.nn.functional.conv2d(gray, kx, padding=1)
    gy = torch.nn.functional.conv2d(gray, ky, padding=1)
    return torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)


def main() -> int:
    ap = argparse.ArgumentParser(description="B2 规则差异图")
    ap.add_argument("--data-root", default=str(Path.home() / "data/LZ/data/Jiandu_Core_254"))
    ap.add_argument("--manifest", default="experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz")
    ap.add_argument("--out", default="experiments/exp_002_comparator_and_gate3/cache/rule_maps.pt")
    ap.add_argument("--per-class", type=int, default=40, help="每类最多取多少张")
    ap.add_argument("--size", type=int, default=64)
    args = ap.parse_args()

    from torchvision import transforms
    tf = transforms.Compose([transforms.Resize((args.size, args.size)),
                             transforms.Grayscale(num_output_channels=1), transforms.ToTensor()])
    ds = JianduDataset(args.data_root, "train_backbone", args.manifest, transform=tf,
                       verify_manifest=False)
    # 每类最多 per-class 张
    per_class: dict[int, list[int]] = {}
    for i, s in enumerate(ds.samples):
        c = int(s["class_id"])
        per_class.setdefault(c, [])
        if len(per_class[c]) < args.per_class:
            per_class[c].append(i)
    idx = [i for v in per_class.values() for i in v]
    print(f"[rule] 采样 {len(idx)} 张，覆盖 {len(per_class)} 类（每类 ≤{args.per_class}）")

    sums = torch.zeros(NUM_CLASSES, args.size * args.size, dtype=torch.float64)
    counts = torch.zeros(NUM_CLASSES, dtype=torch.float64)
    batch_imgs, batch_cls = [], []

    def flush() -> None:
        nonlocal batch_imgs, batch_cls
        if not batch_imgs:
            return
        x = torch.stack(batch_imgs)                       # [B,1,H,W]
        e = sobel_magnitude(x).flatten(1)                 # [B, H*W]
        e = e / e.amax(dim=1, keepdim=True).clamp(min=1e-6)
        for k, c in enumerate(batch_cls):
            sums[c] += e[k].double()
            counts[c] += 1
        batch_imgs, batch_cls = [], []

    for n, i in enumerate(idx):
        img, tgt = ds[i]["image"], int(ds[i]["target"])
        batch_imgs.append(img)
        batch_cls.append(tgt)
        if len(batch_imgs) >= 64:
            flush()
        if (n + 1) % 2000 == 0:
            print(f"  {n+1}/{len(idx)}", flush=True)
    flush()

    edge = torch.zeros(NUM_CLASSES, args.size, args.size, dtype=torch.float32)
    for c in range(NUM_CLASSES):
        if counts[c] > 0:
            edge[c] = (sums[c] / counts[c]).float().view(args.size, args.size)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"edge": edge.half(), "counts": counts.int(), "size": args.size,
                "per_class": args.per_class}, out)
    print(f"[rule] → {out}，shape={tuple(edge.shape)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
