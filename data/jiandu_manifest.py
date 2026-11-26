#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Jiandu-254 v1.0 清单的**无 torch 依赖**读取/校验层。

为什么单独一层：本地 Windows 没有 PyTorch，而清单校验、分区计数、零交叠检查、先验统计
这些都是"数据真相"层面的工作，必须能在纯 Python 下跑单测。因此把它们放在本模块，
`data/jiandu_dataset.py` 只负责把它们接到 torch Dataset 上。

冻结基准（tag `jiandu-254-v1.0`）：
    58,509 张 / 254 类，五分区
    train_backbone 37,182（4,585 简） / train_policy 9,296（1,146 简）
    val_model 3,056（363 简） / val_agent 3,056（364 简，**封存**） / test_frozen 5,919
    权威校验和（解压态 CSV）：
    0a03b4828f6201bbe2e6fed84c37e16233fa53478acceab4fd58370cf7348178
"""

from __future__ import annotations

import csv
import gzip
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence

MANIFEST_SHA256 = "0a03b4828f6201bbe2e6fed84c37e16233fa53478acceab4fd58370cf7348178"
DEFAULT_MANIFEST = "experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz"
SPLITS = ("train_backbone", "train_policy", "val_model", "val_agent", "test_frozen")
SEALED_SPLITS = ("val_agent",)          # 本实验严格封存，任何训练/评测代码不得访问
NUM_CLASSES = 254
COLUMNS = ("sample_id", "split_orig", "split_5way", "class_id", "class_name", "unicode_codepoint",
           "source_id", "rel_path", "width", "height", "sha256", "phash", "freq_bucket", "agent_eligible")
RESOLUTION_BUCKETS = ("lt64", "64_96", "96_160", "160_256", "gt256")


class SealedSplitError(PermissionError):
    """试图访问封存分区（val_agent）时抛出。"""


def sha256_decompressed(path: Path | str) -> str:
    """按解压后的字节流计算 SHA256（跨平台权威口径）。"""
    p = Path(path)
    h = hashlib.sha256()
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rb") as fh:                      # type: ignore[operator]
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(path: Path | str, expected: str = MANIFEST_SHA256) -> str:
    """校验清单解压态 SHA256；不一致直接抛 ValueError（绝不静默继续）。"""
    digest = sha256_decompressed(path)
    if digest != expected:
        raise ValueError(
            f"manifest SHA256 mismatch:\n  file     = {path}\n  expected = {expected}\n  actual   = {digest}"
        )
    return digest


def read_rows(path: Path | str, verify: bool = True, expected: str = MANIFEST_SHA256) -> List[Dict[str, str]]:
    """读取清单为 dict 列表（列名见 COLUMNS）。"""
    p = Path(path)
    if verify:
        verify_manifest(p, expected)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8-sig", newline="") as fh:   # type: ignore[operator]
        rows = [dict(r) for r in csv.DictReader(fh)]
    missing = [c for c in COLUMNS if rows and c not in rows[0]]
    if missing:
        raise ValueError(f"manifest 缺少列：{missing}")
    return rows


@dataclass
class SplitIndex:
    by_split: Dict[str, List[Dict[str, str]]] = field(default_factory=dict)
    class_names: List[str] = field(default_factory=list)      # index = class_id
    open_splits: Sequence[str] = SPLITS

    def counts(self) -> Dict[str, int]:
        return {k: len(v) for k, v in self.by_split.items()}

    def rows(self, split: str) -> List[Dict[str, str]]:
        if split in SEALED_SPLITS:
            raise SealedSplitError(f"split={split} 已封存，禁止访问")
        if split == "train_full":
            return self.by_split.get("train_backbone", []) + self.by_split.get("train_policy", [])
        return self.by_split[split]


def build_index(rows: Sequence[Dict[str, str]], allow_sealed: bool = False) -> SplitIndex:
    """按 split_5way 建索引；默认拒绝把封存分区装进索引的内存视图。"""
    by_split: Dict[str, List[Dict[str, str]]] = {s: [] for s in SPLITS}
    for r in rows:
        s = r["split_5way"]
        if s in SEALED_SPLITS and not allow_sealed:
            continue
        by_split.setdefault(s, []).append(r)

    names: Dict[str, str] = {}
    for r in rows:
        names[r["class_id"]] = r["class_name"]
    class_names = [names[str(i)] for i in range(NUM_CLASSES) if str(i) in names]
    if len(class_names) != NUM_CLASSES:
        raise ValueError(f"类别数 {len(class_names)} != {NUM_CLASSES}")

    idx = SplitIndex(by_split=by_split, class_names=class_names)
    if not allow_sealed:
        idx.by_split.pop("val_agent", None)
    return idx


def count_by_split(index: SplitIndex) -> Dict[str, int]:
    counts = index.counts()
    counts["train_full"] = len(index.by_split.get("train_backbone", [])) + len(
        index.by_split.get("train_policy", []))
    return counts


def source_overlap(index: SplitIndex, allow_sealed: bool = True) -> Dict[str, int]:
    """五分区两两纯 source_id 交集（必须全 0）。"""
    sets = {s: {r["source_id"] for r in rows} for s, rows in index.by_split.items()}
    out: Dict[str, int] = {}
    parts = [s for s in SPLITS if s in sets]
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            out[f"{parts[i]}&{parts[j]}"] = len(sets[parts[i]] & sets[parts[j]])
    return out


def class_counts(rows: Iterable[Dict[str, str]], num_classes: int = NUM_CLASSES) -> List[int]:
    """按 class_id 升序的真实样本数（用于 Logit-Adjusted 先验）。"""
    counts = [0] * num_classes
    for r in rows:
        counts[int(r["class_id"])] += 1
    return counts


def resolution_bucket(width: int, height: int) -> str:
    side = min(int(width), int(height))
    if side < 64:
        return "lt64"
    if side <= 96:
        return "64_96"
    if side <= 160:
        return "96_160"
    if side <= 256:
        return "160_256"
    return "gt256"


def rel_image_path(row: Dict[str, str]) -> str:
    """清单里的 rel_path 已是 `split/类/文件` 形式（POSIX 分隔符）。"""
    return row["rel_path"].replace("\\", "/")


def image_path(root: Path | str, row: Dict[str, str]) -> Path:
    return Path(root) / rel_image_path(row)


def iter_split(index: SplitIndex, split: str) -> Iterator[Dict[str, str]]:
    yield from index.rows(split)
