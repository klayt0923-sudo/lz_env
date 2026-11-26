#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_001c Step 4：HUST-OBC 独立数据审计（纯 CPU，不碰 GPU、不改动任何图像）。

产出：
  * `hust_obc_audit.json`：总样本/类数、释读与未释读分布、类频长尾、来源前缀分布（Group Split 可行性）、
    `<10` 样本类占比、`GuoXueDaShi_1390` 隔离统计、与 Jiandu-254 的原始 Unicode 交集；
  * `hust_obc_class_stats.csv`：逐类样本数（按降序）。

用法：
    CUDA_VISIBLE_DEVICES="" python data/audit_hust_obc.py \
        --root ~/data/LZ/data/HUST-OBC \
        --jiandu-class-stats experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_class_stats.csv \
        --out experiments/exp_001c_audit_modern_baselines_a080
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_images(d: Path) -> List[Path]:
    out = []
    for p in d.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXT:
            out.append(p)
    return out


def source_prefix(stem: str) -> str:
    """从文件名推断来源前缀（HUST-OBC 常见命名：<来源>_<编号>、<编号>_<序号> 等）。"""
    m = re.match(r"^([A-Za-z\u4e00-\u9fff]{2,12})[_\-]", stem)
    if m:
        return m.group(1)
    if re.match(r"^\d", stem):
        return "<numeric>"
    return "<other>"


def main() -> int:
    ap = argparse.ArgumentParser(description="HUST-OBC 数据审计")
    ap.add_argument("--root", default=str(Path.home() / "data/LZ/data/HUST-OBC"))
    ap.add_argument("--jiandu-class-stats",
                    default="experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_class_stats.csv")
    ap.add_argument("--out", default="experiments/exp_001c_audit_modern_baselines_a080")
    args = ap.parse_args()

    root = Path(args.root)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, object] = {"root": str(root), "exists": root.is_dir()}

    if not root.is_dir():
        (outdir / "hust_obc_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
        print(f"[fatal] {root} 不存在")
        return 2

    # ---- 释读 / 未释读 ----
    sections: Dict[str, Dict[str, object]] = {}
    for name in ("deciphered", "undeciphered"):
        d = root / name
        if not d.is_dir():
            continue
        imgs = list_images(d)
        per_class = Counter()
        for p in imgs:
            rel = p.relative_to(d)
            cls = rel.parts[0] if len(rel.parts) > 1 else "<flat>"
            per_class[cls] += 1
        sections[name] = {
            "images": len(imgs),
            "classes": len(per_class),
            "class_counts_top10": per_class.most_common(10),
            "classes_lt10": sum(1 for c, n in per_class.items() if n < 10),
            "classes_lt10_ratio": round(sum(1 for c, n in per_class.items() if n < 10) / max(1, len(per_class)), 4),
            "min_class": min(per_class.values()) if per_class else 0,
            "max_class": max(per_class.values()) if per_class else 0,
            "median_class": sorted(per_class.values())[len(per_class) // 2] if per_class else 0,
        }
        if name == "deciphered":
            rows = sorted(per_class.items(), key=lambda kv: -kv[1])
            with (outdir / "hust_obc_class_stats.csv").open("w", encoding="utf-8-sig", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["class_id", "class_name", "n_images"])
                for i, (c, n) in enumerate(rows):
                    w.writerow([i, c, n])
    report["sections"] = sections

    # ---- GuoXueDaShi_1390 隔离 ----
    gx = root / "GuoXueDaShi_1390"
    if gx.is_dir():
        imgs = list_images(gx)
        report["guoxuedashi_1390"] = {"exists": True, "images": len(imgs),
                                       "note": "独立子集，建议从主训练池排除或单列评估"}
    else:
        report["guoxuedashi_1390"] = {"exists": False}

    # ---- 来源前缀分布（Group Split 可行性）----
    dec = root / "deciphered"
    prefixes = Counter()
    per_class_prefix: Dict[str, Counter] = defaultdict(Counter)
    if dec.is_dir():
        for p in list_images(dec):
            rel = p.relative_to(dec)
            cls = rel.parts[0] if len(rel.parts) > 1 else "<flat>"
            pre = source_prefix(p.stem)
            prefixes[pre] += 1
            per_class_prefix[cls][pre] += 1
    multi_source_classes = sum(1 for c, cnt in per_class_prefix.items() if len(cnt) > 1)
    report["source_prefix"] = {
        "distinct_prefixes": len(prefixes),
        "top20": prefixes.most_common(20),
        "classes_with_multiple_prefixes": multi_source_classes,
        "classes_total_considered": len(per_class_prefix),
        "group_split_feasible": bool(len(prefixes) > 1 and multi_source_classes == 0),
        "note": "若每类仅来自单一来源前缀，则可按前缀做 Group Split；否则需按 source_id 规则另建",
    }

    # ---- 与 Jiandu-254 的 Unicode 交集（需先经 ID_to_chinese.json 映射目录 ID）----
    id2char = {}
    cand = dec / "ID_to_chinese.json" if dec.is_dir() else None
    if cand is not None and cand.is_file():
        try:
            raw = json.loads(cand.read_text(encoding="utf-8", errors="ignore"))
            id2char = {str(k): str(v) for k, v in raw.items()}
        except Exception:  # noqa: BLE001
            id2char = {}
    hust_chars = set()
    unmapped = 0
    for cls in per_class_prefix:
        ch = id2char.get(str(cls).lstrip("0") or "0") or id2char.get(str(cls))
        if ch:
            hust_chars.add(ch)
        else:
            unmapped += 1

    jd = Path(args.jiandu_class_stats)
    if jd.is_file():
        with jd.open("r", encoding="utf-8-sig", newline="") as fh:
            jd_names = {r["class_name"] for r in csv.DictReader(fh)}
        inter = sorted(jd_names & hust_chars)
        report["unicode_intersection"] = {
            "jiandu_classes": len(jd_names),
            "hust_deciphered_class_dirs": len(per_class_prefix),
            "hust_mapped_chars": len(hust_chars),
            "hust_unmapped_dirs": unmapped,
            "id2char_entries": len(id2char),
            "intersection": len(inter),
            "examples": inter[:30],
        }
    else:
        report["unicode_intersection"] = {"error": f"未找到 {jd}"}

    report["total_images"] = sum(s.get("images", 0) for s in sections.values())

    (outdir / "hust_obc_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "sections"}, ensure_ascii=False, indent=2))
    for name, s in sections.items():
        print(f"{name}: images={s['images']} classes={s['classes']} <10={s['classes_lt10']} "
              f"({s['classes_lt10_ratio']*100:.1f}%) median={s['median_class']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
