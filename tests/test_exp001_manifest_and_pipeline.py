#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_001 本地纯 Python 单测（**不依赖 torch**）。

校验对象：`Jiandu-254 v1.0` 冻结清单 + 本地 `Jiandu_Core_254` 抽样图像。
覆盖 SPEC §4.2 的三条本地必过标准：
    1. 解压态 SHA256 与权威值一致；
    2. 五分区计数精确、零 source_id 交叠、val_agent 封存生效；
    3. 254 类先验非零、class_id/类名一致、长尾桶自洽、抽样图像可读且分辨率分档正确。

用法：
    python tests/test_exp001_manifest_and_pipeline.py \
        --manifest experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz \
        --root "D:\\刘圳\\第二篇论文【废】\\数据集\\Jiandu_Core_254" --sample 200

退出码 0 = 全部通过；1 = 有断言失败（会打印失败项）。
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from data.jiandu_manifest import (  # noqa: E402
    DEFAULT_MANIFEST, MANIFEST_SHA256, NUM_CLASSES, SEALED_SPLITS, SPLITS,
    SealedSplitError, build_index, class_counts, image_path, read_rows,
    resolution_bucket, sha256_decompressed,
)

EXPECTED_COUNTS = {
    "train_backbone": 37182,
    "train_policy": 9296,
    "val_model": 3056,
    "val_agent": 3056,
    "test_frozen": 5919,
}
EXPECTED_TRAIN_FULL = 46478
EXPECTED_SOURCE_IDS = {"train_backbone": 4585, "train_policy": 1146,
                       "val_model": 363, "val_agent": 364, "test_frozen": 720}

RESULTS: List[Tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="exp_001 manifest & pipeline 单测（无 torch）")
    ap.add_argument("--manifest", default=str(REPO_ROOT / DEFAULT_MANIFEST))
    ap.add_argument("--root", default=os.environ.get("JIANDU_ROOT", ""),
                    help="Jiandu_Core_254 根目录；不提供则跳过图像抽样项")
    ap.add_argument("--sample", type=int, default=200, help="抽样图像数量")
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args(argv)

    manifest = Path(args.manifest)
    check("manifest 文件存在", manifest.is_file(), str(manifest))
    if not manifest.is_file():
        return 1

    # ---- 1. SHA256 ----
    digest = sha256_decompressed(manifest)
    check("解压态 SHA256 == 权威值", digest == MANIFEST_SHA256, f"{digest[:16]}… vs {MANIFEST_SHA256[:16]}…")

    rows = read_rows(manifest, verify=False)
    check("清单行数 == 58,509", len(rows) == 58509, f"{len(rows)}")

    # ---- 2. 五分区计数 ----
    counts = Counter(r["split_5way"] for r in rows)
    for split, want in EXPECTED_COUNTS.items():
        check(f"分区计数 {split} == {want}", counts.get(split, 0) == want, f"{counts.get(split, 0)}")

    backbone = {r["sample_id"] for r in rows if r["split_5way"] == "train_backbone"}
    policy = {r["sample_id"] for r in rows if r["split_5way"] == "train_policy"}
    combined = {r["sample_id"] for r in rows if r["split_5way"] in ("train_backbone", "train_policy")}
    check("train_full = backbone ∪ policy 且互斥",
          len(backbone) == 37182 and len(policy) == 9296 and len(combined) == EXPECTED_TRAIN_FULL,
          f"{len(backbone)}+{len(policy)}={len(combined)}")
    check("sample_id 全库唯一", len({r["sample_id"] for r in rows}) == len(rows), f"{len(rows)}")

    # ---- 3. 零 source_id 交叠（含封存分区的原始行）----
    by_split: Dict[str, set] = defaultdict(set)
    for r in rows:
        by_split[r["split_5way"]].add(r["source_id"])
    overlaps = {}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            overlaps[f"{a}&{b}"] = len(by_split[a] & by_split[b])
    check("五分区纯 source_id 两两零交叠", all(v == 0 for v in overlaps.values()),
          str({k: v for k, v in overlaps.items() if v}) or "全部为 0")
    for split, want in EXPECTED_SOURCE_IDS.items():
        check(f"唯一整简数 {split} == {want}", len(by_split[split]) == want, f"{len(by_split[split])}")

    # ---- 4. val_agent 封存 ----
    index = build_index(rows, allow_sealed=False)
    check("索引默认不含 val_agent", "val_agent" not in index.by_split, f"keys={sorted(index.by_split)}")
    sealed_ok = False
    try:
        index.rows("val_agent")
    except SealedSplitError:
        sealed_ok = True
    check("访问 val_agent 抛 SealedSplitError", sealed_ok)

    # ---- 5. 254 类与先验 ----
    names = {r["class_id"]: r["class_name"] for r in rows}
    check("类别数 == 254", len(names) == NUM_CLASSES, f"{len(names)}")
    check("class_id 连续 0..253", sorted(int(k) for k in names) == list(range(NUM_CLASSES)))

    train_full_rows = index.rows("train_full")
    priors_full = class_counts(train_full_rows)
    priors_bb = class_counts(index.rows("train_backbone"))
    check("train_full 先验全非零", all(c > 0 for c in priors_full), f"min={min(priors_full)}")
    check("train_backbone 先验全非零", all(c > 0 for c in priors_bb), f"min={min(priors_bb)}")
    check("train_full 先验和为 46,478", sum(priors_full) == EXPECTED_TRAIN_FULL, f"{sum(priors_full)}")
    check("train_backbone 先验和为 37,182", sum(priors_bb) == EXPECTED_COUNTS["train_backbone"],
          f"{sum(priors_bb)}")

    # ---- 6. 长尾桶自洽（Head≥500 / Medium 100-499 / Tail<100，按 train 全量计数）----
    bucket_mismatch = 0
    for r in rows:
        cid = int(r["class_id"])
        n = priors_full[cid]
        expected = "Head" if n >= 500 else ("Medium" if n >= 100 else "Tail")
        if r["freq_bucket"] != expected:
            bucket_mismatch += 1
    bucket_counts = Counter()
    seen = set()
    for r in rows:
        cid = int(r["class_id"])
        if cid in seen:
            continue
        seen.add(cid)
        n = priors_full[cid]
        bucket_counts["Head" if n >= 500 else ("Medium" if n >= 100 else "Tail")] += 1
    check("freq_bucket 与阈值定义一致", bucket_mismatch == 0, f"mismatch={bucket_mismatch}")
    check("桶类数 Head/Medium/Tail == 19/112/123",
          (bucket_counts["Head"], bucket_counts["Medium"], bucket_counts["Tail"]) == (19, 112, 123),
          str(dict(bucket_counts)))

    # ---- 7. class_id ↔ unicode_codepoint 一致 ----
    bad_unicode = [r["sample_id"] for r in rows
                   if r["unicode_codepoint"] != "U+%04X" % ord(r["class_name"] or "\x00")]
    check("unicode_codepoint 与类名一致", not bad_unicode, f"bad={len(bad_unicode)}")

    # ---- 8. 抽样图像可读 + 分辨率分档 ----
    root = Path(args.root) if args.root else None
    if root and root.is_dir():
        rng = random.Random(args.seed)
        pool = index.rows("train_full") + index.rows("val_model") + index.rows("test_frozen")
        sample = rng.sample(pool, min(args.sample, len(pool)))
        try:
            from PIL import Image
        except Exception as exc:  # pragma: no cover
            check("PIL 可用（图像抽样）", False, str(exc))
        else:
            ok, bad, buckets, square = 0, [], Counter(), 0
            for r in sample:
                p = image_path(root, r)
                try:
                    with Image.open(p) as im:
                        w, h = im.size
                        im.verify()
                    ok += 1
                    buckets[resolution_bucket(w, h)] += 1
                    if w == h:
                        square += 1
                except Exception as exc:
                    bad.append((r["rel_path"], str(exc)))
            check("抽样图像全部可解码", not bad, f"{ok}/{len(sample)} ok")
            check("抽样图像均为正方形（aspect=1.0）", square == ok, f"{square}/{ok}")
            check("分辨率 5 档分桶可计算", sum(buckets.values()) == ok, str(dict(buckets)))
            print(f"[info] 分辨率分桶分布（n={ok}）：{dict(buckets)}")
            # 清单里记录的 width/height 必须与磁盘一致
            size_mismatch = 0
            for r in sample:
                p = image_path(root, r)
                try:
                    with Image.open(p) as im:
                        if (im.size[0], im.size[1]) != (int(r["width"]), int(r["height"])):
                            size_mismatch += 1
                except Exception:
                    pass
            check("清单 width/height 与磁盘一致", size_mismatch == 0, f"mismatch={size_mismatch}")
    else:
        print("[skip] 未提供 --root/JIANDU_ROOT，跳过图像抽样项（清单类检查不受影响）")

    # ---- 汇总 ----
    failed = [r for r in RESULTS if not r[1]]
    print("\n" + "=" * 64)
    print(f"合计 {len(RESULTS)} 项：PASS {len(RESULTS) - len(failed)}，FAIL {len(failed)}")
    if failed:
        for name, _ok, detail in failed:
            print(f"  ✗ {name}  {detail}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
