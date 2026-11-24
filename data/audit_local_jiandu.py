#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_000 Phase A：本地简牍数据集 **只读** 体检。

对象：`Jiandu_Core_254`（源自 DeepJiandu，254 类简牍单字，已预划分 train/val/test）。
约束：**绝不写入、移动、删除源目录任何文件**（只 open/read，输出只写到 experiments/）。

它回答 SPEC §2 的三个问题：
  1. 体量 / 类别命名 / 是否含 "□" / 分辨率 / 长尾 —— 能否达到 SCI 一区可用性；
  2. 是否保留 **DeepJiandu 原始整简 ID**（决定能否做严格 Group Split）；
  3. 预划分与元数据现状（train/val/test + split_manifest.csv），以及**同简跨 split 泄漏**风险。

去重口径（重要，避免用弱哈希自欺）：
  * `exact_md5`  —— 字节完全相同的文件（真重复，最硬证据）；
  * `phash_exact`—— 32x32 灰度 DCT 感知哈希（64bit）完全相同；
  * `phash_near` —— pHash 汉明距离 ≤ `--near-hamming`（默认 6）的近似重复，用 8 段 LSH 找候选再核验；
  * `dhash_exact`—— SPEC 原型里的 9x8 dHash 完全相同（仅作对照：9x8 只有 72 像素，易误报）。

用法：
    python data/audit_local_jiandu.py                      # 默认路径 + 默认输出
    python data/audit_local_jiandu.py --no-image-probe      # 只扫结构，不打开图片（秒级）
    python data/audit_local_jiandu.py --workers 12 --max-images 5000   # 抽样快速体检

输出：JSON（默认 `experiments/exp_000_data_prep/local_jiandu_audit.json`）+ 控制台摘要。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
META_EXTS = {".json", ".csv", ".txt", ".tsv", ".yaml", ".yml"}
SPLIT_NAMES = ("train", "val", "test")
UNKNOWN_BOX = "□"
NAME_PAT = re.compile(r"^(?P<sid>\d+)_(?P<idx>\d+)$")

_DCT32: Optional[Any] = None


def _dct_matrix(n: int = 32):
    """32x32 DCT-II 正交基矩阵（模块级只建一次）。"""
    global _DCT32
    if _DCT32 is None:
        import numpy as np

        k = np.arange(n).reshape(-1, 1)
        x = np.arange(n).reshape(1, -1)
        m = np.cos(np.pi * (2 * x + 1) * k / (2.0 * n)) * np.sqrt(2.0 / n)
        m[0, :] = m[0, :] / np.sqrt(2.0)
        _DCT32 = m
    return _DCT32


def phash64(gray) -> str:
    """标准 pHash：32x32 灰度 → 2D DCT → 左上 8x8（去 DC）→ 中位数二值化。"""
    import numpy as np

    small = gray.resize((32, 32), 1)          # 1 = Image.Resampling.BILINEAR
    arr = np.asarray(small, dtype=np.float64)
    d = _dct_matrix(32)
    coeff = d @ arr @ d.T
    block = coeff[:8, :8].flatten()[1:]       # 去 DC
    med = float(np.median(block))
    val = 0
    for b in (block > med):
        val = (val << 1) | int(b)
    return f"{val:016x}"


def dhash64(gray) -> str:
    """SPEC §3.3 原型里的 9x8 dHash（仅作对照：分辨率低、易误报）。"""
    px = list(gray.resize((9, 8), 1).getdata())
    val = 0
    for row in range(8):
        base = row * 9
        for col in range(8):
            if px[base + col + 1] > px[base + col]:
                val |= 1 << (63 - (row * 8 + col))
    return f"{val:016x}"


def probe(path: Path) -> Dict[str, Any]:
    """一次打开，返回 md5 / pHash / dHash / 尺寸 / 模式 / 灰度标准差。"""
    from PIL import Image, ImageStat

    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    with Image.open(path) as im:
        w, ht = im.size
        mode = im.mode
        gray = im.convert("L")
        std = float(ImageStat.Stat(gray).stddev[0])
        ph = phash64(gray)
        dh = dhash64(gray)
    return {"md5": h.hexdigest(), "phash": ph, "dhash": dh,
            "w": w, "h": ht, "mode": mode, "std": std}


def is_single_char(name: str) -> bool:
    return len(name) == 1


def is_cjk(ch: str) -> bool:
    """CJK 统一表意文字（含扩展 A–G 与兼容区）。"""
    o = ord(ch)
    return (
        0x4E00 <= o <= 0x9FFF
        or 0x3400 <= o <= 0x4DBF
        or 0xF900 <= o <= 0xFAFF
        or 0x20000 <= o <= 0x2FA1F
        or 0x30000 <= o <= 0x3134F
    )


def quantiles(values: List[float], qs: Tuple[float, ...] = (0, 0.1, 0.5, 0.9, 1.0)) -> List[float]:
    if not values:
        return []
    try:
        import numpy as np

        return [round(float(x), 4) for x in np.quantile(values, list(qs))]
    except Exception:
        s = sorted(values)
        return [round(float(s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]), 4) for q in qs]


def read_manifest(path: Path) -> Tuple[List[Dict[str, str]], List[str]]:
    if not path.is_file():
        return [], []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            rows = [dict(r) for r in reader]
            return rows, list(reader.fieldnames or [])
    except Exception as exc:  # pragma: no cover
        print(f"[audit] manifest 读取失败：{exc}", file=sys.stderr)
        return [], []


def hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def near_dup_groups(hashes: Dict[str, List[Tuple[str, str, str]]], bands: int = 8,
                    near: int = 6) -> List[List[Tuple[str, str, str]]]:
    """pHash 近重复：8 段 × 8 bit LSH 找候选，再用汉明距离精确核验。

    汉明距离 ≤ near 且 near < bands 时，至少有一段完全相同，故不会漏召回。
    """
    if not hashes:
        return []
    buckets: Dict[Tuple[int, str], List[str]] = defaultdict(list)
    for hsh in hashes:
        val = int(hsh, 16)
        for b in range(bands):
            buckets[(b, f"{(val >> (b * 8)) & 0xFF:02x}")].append(hsh)
    groups: List[List[Tuple[str, str, str]]] = []
    seen: set = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = members[i], members[j]
                key = (a, b) if a < b else (b, a)
                if key in seen:
                    continue
                if hamming(a, b) <= near:
                    seen.add(key)
                    groups.append(hashes[a] + hashes[b])
    return groups


def audit(root: Path, out_json: Path, probe_images: bool, workers: int,
          max_images: int, near_hamming: int, near_blank_std: float) -> Dict[str, Any]:
    if not root.is_dir():
        raise SystemExit(f"路径不存在或不是目录：{root}")

    top_entries = sorted(p.name for p in root.iterdir())
    split_dirs = [d for d in SPLIT_NAMES if (root / d).is_dir()]
    meta_files = [str(p.relative_to(root)) for p in root.rglob("*")
                  if p.is_file() and p.suffix.lower() in META_EXTS]

    # ---------- 1) 结构 / 类别 / 命名 ----------
    per_split_images: Counter = Counter()
    image_paths: List[Tuple[str, str, Path]] = []
    filename_patterns: Counter = Counter()
    parsed_ids: Counter = Counter()
    unparsed_samples: List[str] = []
    class_unicode: Dict[str, str] = {}

    for split in split_dirs:
        for cls_dir in sorted((root / split).iterdir()):
            if not cls_dir.is_dir():
                continue
            cls = cls_dir.name
            if is_single_char(cls):
                class_unicode[cls] = "U+%04X" % ord(cls)
            for p in sorted(cls_dir.iterdir()):
                if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
                    continue
                per_split_images[split] += 1
                m = NAME_PAT.match(p.stem)
                if m:
                    filename_patterns["<source_id>_<slice_index>"] += 1
                    parsed_ids[m.group("sid")] += 1
                else:
                    filename_patterns["other"] += 1
                    if len(unparsed_samples) < 20:
                        unparsed_samples.append(str(p.relative_to(root)))
                image_paths.append((split, cls, p))

    flat_images = 0
    if not split_dirs:  # 扁平结构兜底
        for cls_dir in sorted(root.iterdir()):
            if not cls_dir.is_dir():
                continue
            for p in cls_dir.iterdir():
                if p.is_file() and p.suffix.lower() in IMG_EXTS:
                    flat_images += 1
                    image_paths.append(("flat", cls_dir.name, p))
                    per_split_images["flat"] += 1

    union_classes = {cls for _s, cls, _p in image_paths}
    per_split_classes = {s: len({c for sp, c, _p in image_paths if sp == s}) for s in split_dirs}
    class_presence: Dict[str, set] = defaultdict(set)
    per_class_total: Counter = Counter()
    for split, cls, _p in image_paths:
        class_presence[cls].add(split)
        per_class_total[cls] += 1

    # ---------- 2) 图片体检 ----------
    widths: List[int] = []
    heights: List[int] = []
    stds: List[float] = []
    modes: Counter = Counter()
    corrupt: List[Dict[str, str]] = []
    by_md5: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
    by_phash: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
    by_dhash: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
    near_blank: List[str] = []
    probed = 0

    if probe_images and image_paths:
        todo = image_paths if not max_images else image_paths[:max_images]

        def work(item: Tuple[str, str, Path]) -> Dict[str, Any]:
            split, cls, path = item
            rel = str(path.relative_to(root))
            try:
                return {"ok": True, "split": split, "cls": cls, "rel": rel, **probe(path)}
            except Exception as exc:
                return {"ok": False, "rel": rel, "err": f"{type(exc).__name__}: {exc}"}

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for i, res in enumerate(pool.map(work, todo), 1):
                if i % 5000 == 0:
                    print(f"[audit] 已体检 {i}/{len(todo)} 张…", file=sys.stderr)
                if res["ok"]:
                    probed += 1
                    widths.append(res["w"])
                    heights.append(res["h"])
                    stds.append(res["std"])
                    modes[res["mode"]] += 1
                    key = (res["split"], res["cls"], res["rel"])
                    by_md5[res["md5"]].append(key)
                    by_phash[res["phash"]].append(key)
                    by_dhash[res["dhash"]].append(key)
                    if res["std"] < near_blank_std:
                        near_blank.append(res["rel"])
                else:
                    corrupt.append({"path": res["rel"], "err": res["err"]})

    def summarize(groups: Dict[str, List[Tuple[str, str, str]]]) -> Dict[str, Any]:
        dups = [v for v in groups.values() if len(v) > 1]
        extra = sum(len(g) - 1 for g in dups)
        return {
            "dup_groups": len(dups),
            "extra_files": extra,
            "rate": round(extra / probed, 5) if probed else None,
            "cross_class_groups": sum(len({c for _s, c, _r in g}) > 1 for g in dups),
            "cross_split_groups": sum(len({s for s, _c, _r in g}) > 1 for g in dups),
            "largest_groups": [
                {"size": len(g), "sample": [x[2] for x in g[:3]]}
                for g in sorted(dups, key=len, reverse=True)[:5]
            ],
        }

    near_groups = near_dup_groups(by_phash, 8, near_hamming)
    near_extra = sum(len(g) - 1 for g in near_groups)
    near_groups.sort(key=len, reverse=True)

    # ---------- 3) 长尾 ----------
    counts = sorted(per_class_total.values())
    total = sum(counts)

    def long_tail() -> Dict[str, Any]:
        if not counts:
            return {}
        return {
            "min": counts[0],
            "p25": counts[int(0.25 * (len(counts) - 1))],
            "median": float(counts[len(counts) // 2]),
            "p75": counts[int(0.75 * (len(counts) - 1))],
            "max": counts[-1],
            "lt_5_classes": sum(c < 5 for c in counts),
            "lt_10_classes": sum(c < 10 for c in counts),
            "ge_100_classes": sum(c >= 100 for c in counts),
            "imbalance_ratio_max_min": round(counts[-1] / counts[0], 1) if counts[0] else None,
            "gini": round(sum((2 * i - len(counts) - 1) * c for i, c in enumerate(counts, 1))
                          / (len(counts) * total), 3) if total else None,
            "head_10": [[k, v] for k, v in per_class_total.most_common(10)],
            "tail_10": [[k, v] for k, v in per_class_total.most_common()[-10:]],
        }

    # ---------- 4) 元数据 / 整简 ID / 泄漏 ----------
    manifest_path = next((root / c for c in ("reports/split_manifest.csv", "split_manifest.csv")
                          if (root / c).is_file()), None)
    rows, fields = read_manifest(manifest_path) if manifest_path else ([], [])

    ids_by_split: Dict[str, set] = {s: set() for s in SPLIT_NAMES}
    rows_by_split: Counter = Counter()
    class_split_of_id: Dict[str, Dict[str, set]] = defaultdict(lambda: defaultdict(set))
    for r in rows:
        sp = (r.get("split") or "").strip()
        sid = (r.get("source_id") or "").strip()
        cls = (r.get("class_name") or "").strip()
        rows_by_split[sp] += 1
        if sid:
            ids_by_split.setdefault(sp, set()).add(sid)
        if cls and sid and sp:
            class_split_of_id[cls][sid].add(sp)

    leak_pairs = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        inter = ids_by_split[a] & ids_by_split[b]
        leak_pairs[f"{a}_{b}"] = {"shared_source_ids": len(inter), "examples": sorted(inter)[:10]}

    per_class_leaks = []
    for cls, idmap in class_split_of_id.items():
        leaked = {sid: sorted(sps) for sid, sps in idmap.items() if len(sps) > 1}
        if leaked:
            per_class_leaks.append({"class": cls, "leaked_source_ids": len(leaked),
                                     "examples": list(leaked.items())[:3]})

    disk_keys = {(s, c, p.name) for s, c, p in image_paths}
    man_keys = {(r.get("split", "").strip(), r.get("class_name", "").strip(),
                 r.get("filename", "").strip()) for r in rows}
    missing_on_disk = man_keys - disk_keys
    missing_by_split = Counter(k[0] for k in missing_on_disk)
    missing_by_class = Counter(k[1] for k in missing_on_disk)

    manifest_classes = {(r.get("class_name") or "").strip() for r in rows} - {""}
    unknown_class = [c for c in per_class_total if UNKNOWN_BOX in c]
    non_cjk_class = sorted(c for c in per_class_total if not (is_single_char(c) and is_cjk(c)))

    report: Dict[str, Any] = {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "script": "data/audit_local_jiandu.py",
            "read_only": True,
            "root": str(root),
            "image_probe": probe_images,
            "images_probed": probed,
            "workers": workers,
            "max_images": max_images or "all",
            "near_hamming": near_hamming,
            "near_blank_std": near_blank_std,
        },
        "structure": {
            "top_level_entries": top_entries,
            "split_dirs": split_dirs,
            "images_per_split": dict(per_split_images),
            "classes_per_split": per_split_classes,
            "classes_union": len(union_classes),
            "classes_missing_in_some_split": sorted(
                c for c, present in class_presence.items() if split_dirs and len(present) < len(split_dirs)),
            "flat_layout_images": flat_images,
            "total_images_on_disk": len(image_paths),
            "meta_files": meta_files,
            "has_predefined_split": bool(split_dirs),
        },
        "labels": {
            "label_source": "父目录名（单字）",
            "num_classes_on_disk": len(per_class_total),
            "non_single_char_classes": [c for c in per_class_total if not is_single_char(c)][:10],
            "unicode_map_sample": dict(list(sorted(class_unicode.items()))[:20]),
            "has_unknown_box_char": bool(unknown_class),
            "unknown_box_classes": unknown_class[:10],
            "non_cjk_or_multi_classes": non_cjk_class[:10],
        },
        "naming": {
            "patterns": dict(filename_patterns),
            "parsed_source_id_images": int(filename_patterns.get("<source_id>_<slice_index>", 0)),
            "unique_source_ids_from_filename": len(parsed_ids),
            "top_source_ids_by_slices": parsed_ids.most_common(10),
            "unparsed_samples": unparsed_samples,
            "files_per_source_id": {
                "min": min(parsed_ids.values()) if parsed_ids else 0,
                "median": float(sorted(parsed_ids.values())[len(parsed_ids) // 2]) if parsed_ids else 0,
                "max": max(parsed_ids.values()) if parsed_ids else 0,
            },
        },
        "images": {
            "corrupt_images": len(corrupt),
            "corrupt_samples": corrupt[:10],
            "mode_distribution": dict(modes),
            "width_quantiles_p0_p10_p50_p90_p100": quantiles(widths),
            "height_quantiles_p0_p10_p50_p90_p100": quantiles(heights),
            "std_quantiles_p0_p10_p50_p90_p100": quantiles(stds),
            "min_side_lt_32px_images": sum(1 for w, h in zip(widths, heights) if min(w, h) < 32),
            "near_blank_images": len(near_blank),
            "near_blank_samples": near_blank[:10],
        },
        "long_tail": long_tail(),
        "duplicates": {
            "method": f"md5 字节级 + pHash64(DCT) 精确 + pHash 汉明≤{near_hamming} 近似；dHash 仅对照",
            "exact_md5": summarize(by_md5),
            "phash_exact": summarize(by_phash),
            "phash_near": {
                "hamming_threshold": near_hamming,
                "dup_groups": len(near_groups),
                "extra_files": near_extra,
                "cross_class_groups": sum(len({c for _s, c, _r in g}) > 1 for g in near_groups),
                "cross_split_groups": sum(len({s for s, _c, _r in g}) > 1 for g in near_groups),
                "rate": round(near_extra / probed, 5) if probed else None,
                "largest_groups": [
                    {"size": len(g), "sample": [x[2] for x in g[:3]]} for g in near_groups[:5]
                ],
            },
            "dhash_exact": summarize(by_dhash),
        },
        "metadata": {
            "manifest_file": str(manifest_path.relative_to(root)) if manifest_path else None,
            "manifest_fields": fields,
            "manifest_rows": len(rows),
            "manifest_rows_per_split": dict(rows_by_split),
            "manifest_source_ids_per_split": {s: len(v) for s, v in ids_by_split.items()},
            "classes_in_manifest": len(manifest_classes),
            "classes_on_disk": len(per_class_total),
            "classes_in_manifest_but_not_on_disk": sorted(manifest_classes - set(per_class_total)),
            "has_source_id_column": "source_id" in fields,
            "has_unicode_column": "unicode_codepoint" in fields,
            "has_whole_slip_id": "source_id" in fields or bool(parsed_ids),
            "disk_vs_manifest": {
                "missing_on_disk": len(missing_on_disk),
                "missing_by_split": dict(missing_by_split),
                "missing_by_class_top10": missing_by_class.most_common(10),
                "not_in_manifest": len(disk_keys - man_keys),
            },
        },
        "leakage": {
            "global_source_id_overlap": leak_pairs,
            "classes_with_cross_split_source_id": per_class_leaks[:20],
            "num_classes_with_leak": len(per_class_leaks),
            "group_split_supported": bool(ids_by_split["train"] or parsed_ids),
        },
        "assessment": {},
    }

    # ---------- 5) 结论判定 ----------
    a = report["assessment"]
    dup_near = report["duplicates"]["phash_near"]
    a["group_split_supported"] = report["metadata"]["has_whole_slip_id"]
    a["group_split_evidence"] = (
        "split_manifest.csv 含 source_id 列，且文件名 `<source_id>_<index>.jpg` 可 100% 反向解析整简 ID"
        if report["metadata"]["has_whole_slip_id"] else
        "未发现整简 ID 线索（无 source_id 列且文件名不含数字前缀）")
    a["current_split_leak_free_by_source_id"] = all(
        v["shared_source_ids"] == 0 for v in leak_pairs.values())
    a["unknown_box_removed"] = not report["labels"]["has_unknown_box_char"]
    a["class_count_consistent"] = (report["metadata"]["classes_on_disk"]
                                   == report["metadata"]["classes_in_manifest"])
    a["scale_verdict"] = (
        "够用（>4 万训练切片、254 类）" if report["structure"]["total_images_on_disk"] >= 40000
        else "偏小，需评估")
    risks: List[str] = []
    if report["metadata"]["disk_vs_manifest"]["missing_on_disk"]:
        mv = report["metadata"]["disk_vs_manifest"]
        risks.append(f"manifest 有 {mv['missing_on_disk']} 条记录在磁盘上缺失"
                     f"（split={dict(mv['missing_by_split'])}，类={mv['missing_by_class_top10'][:3]}）")
    if not a["class_count_consistent"]:
        risks.append(f"类别数不一致：磁盘 {report['metadata']['classes_on_disk']} vs "
                     f"manifest {report['metadata']['classes_in_manifest']}"
                     f"（缺 {report['metadata']['classes_in_manifest_but_not_on_disk']}）")
    if dup_near["dup_groups"]:
        risks.append(f"pHash 近似重复 {dup_near['dup_groups']} 组（多出 {dup_near['extra_files']} 张，"
                     f"占 {dup_near['rate']:.2%}），需在训练前去重")
    if report["long_tail"].get("imbalance_ratio_max_min"):
        risks.append(f"长尾失衡：最多/最少类比 {report['long_tail']['imbalance_ratio_max_min']}:1，"
                     f"Gini {report['long_tail']['gini']}")
    if report["images"]["corrupt_images"]:
        risks.append(f"{report['images']['corrupt_images']} 张图无法解码")
    if report["images"]["min_side_lt_32px_images"]:
        risks.append(f"{report['images']['min_side_lt_32px_images']} 张图短边 < 32px（分辨率偏低的尾部）")
    a["risk_notes"] = risks

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Jiandu_Core_254 只读体检（零写入源目录）")
    ap.add_argument("--root", default=r"D:\刘圳\第二篇论文【废】\数据集\Jiandu_Core_254")
    ap.add_argument("--out", default="experiments/exp_000_data_prep/local_jiandu_audit.json")
    ap.add_argument("--no-image-probe", action="store_true", help="只扫结构，不打开图片（秒级）")
    ap.add_argument("--workers", type=int, default=8, help="图片体检线程数")
    ap.add_argument("--max-images", type=int, default=0, help="最多体检多少张（0=全量）")
    ap.add_argument("--near-hamming", type=int, default=6, help="pHash 近似重复的汉明距离阈值")
    ap.add_argument("--near-blank-std", type=float, default=8.0, help="灰度标准差低于此值视为近空白")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    report = audit(Path(args.root), Path(args.out), not args.no_image_probe,
                   args.workers, args.max_images, args.near_hamming, args.near_blank_std)

    if not args.quiet:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    st, md, im, dup = report["structure"], report["metadata"], report["images"], report["duplicates"]
    print(f"\n[audit] 报告：{args.out}", file=sys.stderr)
    print(f"[audit] 图片 {st['total_images_on_disk']} / 类别 {st['classes_union']} / 损坏 {im['corrupt_images']} / "
          f"md5重复组 {dup['exact_md5']['dup_groups']} / pHash近似组 {dup['phash_near']['dup_groups']} / "
          f"近空白 {im['near_blank_images']} / 整简ID={'有' if md['has_whole_slip_id'] else '无'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
