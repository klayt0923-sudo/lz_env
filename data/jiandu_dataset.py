#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_001：Jiandu-254 v1.0 的 torch Dataset（GlyphProbe Phase 1 基线用）。

数据真相全部交给 `data/jiandu_manifest.py`（无 torch 依赖，可纯 Python 单测）。
本模块只做：索引 → torch Dataset → 预处理 → 样本字典。

预处理（SPEC §3.1，刻意保持"纯净"）：
    Resize((224, 224), BICUBIC, antialias=True)
    训练期仅追加 RandomRotation(degrees=5)
    ImageNet 均值方差归一化
    可选 --grayscale（三通道复制，供后续 RGB vs 灰度对照）

安全约束：
    split="val_agent" 直接抛 SealedSplitError（本实验严格封存）；
    test_frozen 只应传入 best checkpoint 一次性评估，脚本层面负责纪律，这里不做限制。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset

# 允许 `python data/jiandu_dataset.py` 直接运行时也能 import 到兄弟模块
if __package__ in (None, ""):                      # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.jiandu_manifest import (                  # noqa: E402
    MANIFEST_SHA256, SEALED_SPLITS, SealedSplitError, SplitIndex, build_index,
    class_counts, image_path, read_rows, resolution_bucket,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(train: bool, size: int = 224, grayscale: bool = False,
                     mean=None, std=None):
    """返回 torchvision transform；mean/std 可按骨干切换（CLIP 必须用官方统计量）。"""
    from torchvision import transforms

    mean = tuple(mean) if mean is not None else IMAGENET_MEAN
    std = tuple(std) if std is not None else IMAGENET_STD
    ops: List[Any] = [transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC,
                                        antialias=True)]
    if train:
        ops.append(transforms.RandomRotation(degrees=5))
    if grayscale:
        ops.append(transforms.Grayscale(num_output_channels=3))
    ops.append(transforms.ToTensor())
    ops.append(transforms.Normalize(mean=mean, std=std))
    return transforms.Compose(ops)


class JianduDataset(Dataset):
    """按 split_5way 取一个子集的 Dataset。

    split 取值：train_full | train_backbone | train_policy | val_model | test_frozen
    （val_agent 封存，传进来会直接抛 SealedSplitError）
    """

    def __init__(self, root: str | Path, split: str, manifest_path: str | Path,
                 index: Optional[SplitIndex] = None, transform: Any = None,
                 grayscale: bool = False, verify_manifest: bool = True,
                 expected_sha256: str = MANIFEST_SHA256) -> None:
        if split in SEALED_SPLITS:
            raise SealedSplitError(f"split={split} 已封存（SPEC §3.1），任何代码不得访问")
        if index is None:
            rows = read_rows(manifest_path, verify=verify_manifest, expected=expected_sha256)
            index = build_index(rows, allow_sealed=False)
        self.root = Path(root)
        self.split = split
        self.rows: List[Dict[str, str]] = list(index.rows(split))
        if not self.rows:
            raise ValueError(f"split={split} 为空，检查清单与 split 名称")
        self.transform = transform if transform is not None else build_transform(False, grayscale=grayscale)
        self.grayscale = grayscale

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        row = self.rows[i]
        path = image_path(self.root, row)
        with Image.open(path) as im:
            img = im.convert("RGB")
            orig_w, orig_h = im.size
        tensor = self.transform(img)
        return {
            "image": tensor,
            "target": int(row["class_id"]),
            "sample_id": row["sample_id"],
            "source_id": row["source_id"],
            "orig_size": torch.tensor([orig_w, orig_h], dtype=torch.int32),
            "freq_bucket": row["freq_bucket"],
            "rel_path": row["rel_path"],
        }

    # ---- 供训练脚本使用的只读属性 ----
    @property
    def class_counts(self) -> List[int]:
        return class_counts(self.rows)

    @property
    def resolution_buckets(self) -> Dict[str, int]:
        out: Dict[str, int] = {"lt64": 0, "64_96": 0, "96_160": 0, "160_256": 0, "gt256": 0}
        for r in self.rows:
            out[resolution_bucket(int(r["width"]), int(r["height"]))] += 1
        return out


def build_datasets(root: str | Path, manifest_path: str | Path,
                   train_split: str = "train_full", grayscale: bool = False,
                   verify_manifest: bool = True) -> Dict[str, JianduDataset]:
    """一次性构建训练/验证/测试三个 Dataset（封存分区不构建）。"""
    rows = read_rows(manifest_path, verify=verify_manifest)
    index = build_index(rows, allow_sealed=False)
    return {
        "train": JianduDataset(root, train_split, manifest_path, index=index,
                               transform=build_transform(True, grayscale=grayscale),
                               grayscale=grayscale, verify_manifest=False),
        "val": JianduDataset(root, "val_model", manifest_path, index=index,
                             transform=build_transform(False, grayscale=grayscale),
                             grayscale=grayscale, verify_manifest=False),
        "test": JianduDataset(root, "test_frozen", manifest_path, index=index,
                              transform=build_transform(False, grayscale=grayscale),
                              grayscale=grayscale, verify_manifest=False),
    }


if __name__ == "__main__":                          # pragma: no cover
    # 轻量自检：不训练，只验证能建索引并读到一张图
    import argparse

    ap = argparse.ArgumentParser(description="Jiandu Dataset 自检（不训练）")
    ap.add_argument("--root", default="$DATA_ROOT/Jiandu_Core_254")
    ap.add_argument("--manifest", default="experiments/exp_000d_jiandu_strict_split/"
                                          "jiandu_254_v1_clean_manifest.csv.gz")
    ap.add_argument("--split", default="train_backbone")
    args = ap.parse_args()
    import os

    ds = JianduDataset(os.path.expandvars(args.root), args.split, args.manifest)
    print(f"[self-test] split={args.split} n={len(ds)} buckets={ds.resolution_buckets}")
    sample = ds[0]
    print(f"[self-test] sample image={tuple(sample['image'].shape)} target={sample['target']} "
          f"orig={sample['orig_size'].tolist()} bucket={sample['freq_bucket']}")
