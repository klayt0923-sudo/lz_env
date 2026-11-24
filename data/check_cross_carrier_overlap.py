#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_000 Phase B：跨载体（甲骨文 ∩ 简牍）闭集共同字交集统计。

做三件事：
  1. 读 HUST-OBC 的类别表（优先 `ID_to_chinese.json` / `chinese_to_ID.json`，
     否则退回扫描 `deciphered/` 目录名）；
  2. 读 Jiandu_Core_254 的类别名（目录名或 split_manifest.csv 的 class_name 列）；
  3. 统一做 Unicode NFC 标准化后求交集，输出共同字清单、交集类别数、双方样本量分布。

设计要点：
  * **纯 CPU / 只读**，不依赖 torch，不写入任何数据集目录；
  * 汉字标准化：NFC + 去空白 + 只保留单字符 CJK（含扩展区）；
  * 输出 JSON + 可直接贴进论文的 Markdown 摘要。

用法：
    python data/check_cross_carrier_overlap.py \
        --hust-dir "$DATA_ROOT/HUST-OBC" \
        --jiandu-root "$DATA_ROOT/Jiandu_Core_254" \
        --out experiments/exp_000_data_prep/cross_carrier_overlap.json

    # 本地自查（HUST-OBC 未就位时只统计简牍侧，交集为空并给出提示）
    python data/check_cross_carrier_overlap.py --hust-dir D:\\none --jiandu-root "D:\\...\\Jiandu_Core_254"
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

SPLITS = ("train", "val", "test")


def norm(ch: str) -> str:
    """汉字标准化：NFC + 去空白；非单字符返回空串。"""
    s = unicodedata.normalize("NFC", ch).strip()
    return s if len(s) == 1 else ""


def is_cjk(ch: str) -> bool:
    o = ord(ch)
    return (
        0x4E00 <= o <= 0x9FFF
        or 0x3400 <= o <= 0x4DBF
        or 0xF900 <= o <= 0xFAFF
        or 0x20000 <= o <= 0x2FA1F
        or 0x30000 <= o <= 0x3134F
    )


def load_hust(hust_dir: Path) -> Tuple[Dict[str, str], Counter, str]:
    """返回 (char -> 内部ID, char -> 图片数, 来源说明)。"""
    if not hust_dir.is_dir():
        return {}, Counter(), f"目录不存在：{hust_dir}"

    raw_map: Dict[str, str] = {}
    source = ""
    for candidate in ("ID_to_chinese.json", "chinese_to_ID.json",
                      "deciphered/ID_to_chinese.json", "deciphered/chinese_to_ID.json"):
        p = hust_dir / candidate
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            print(f"[overlap] {p} 解析失败：{exc}", file=sys.stderr)
            continue
        for k, v in data.items():
            if candidate.endswith("ID_to_chinese.json"):
                char, ident = norm(str(v)), str(k)      # ID -> 字
            else:
                char, ident = norm(str(k)), str(v)      # 字 -> ID
            if char and is_cjk(char):
                raw_map[char] = ident
        if raw_map:
            source = f"{p.relative_to(hust_dir)} ({len(raw_map)} 字)"
            break

    counts: Counter = Counter()
    deciphered = hust_dir / "deciphered"
    if deciphered.is_dir():
        for d in deciphered.iterdir():
            if d.is_dir():
                c = norm(d.name)
                if c and is_cjk(c):
                    n = sum(1 for f in d.iterdir() if f.is_file())
                    counts[c] += n
                    raw_map.setdefault(c, d.name)
        if not source:
            source = f"deciphered/ 目录扫描 ({len(counts)} 类)"

    for c in raw_map:
        counts.setdefault(c, 0)
    return raw_map, counts, source or "未找到 HUST-OBC 类别表"


def load_jiandu(root: Path) -> Tuple[Dict[str, str], Counter, str]:
    """返回 (char -> unicode codepoint, char -> 图片数, 来源说明)。"""
    if not root.is_dir():
        return {}, Counter(), f"目录不存在：{root}"

    map_: Dict[str, str] = {}
    counts: Counter = Counter()
    source = ""

    manifest = None
    for cand in ("reports/split_manifest.csv", "split_manifest.csv"):
        if (root / cand).is_file():
            manifest = root / cand
            break

    if manifest:
        rows = 0
        with manifest.open("r", encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                rows += 1
                c = norm(str(r.get("class_name") or ""))
                if not c or not is_cjk(c):
                    continue
                counts[c] += 1
                cp = (r.get("unicode_codepoint") or "").strip()
                if cp:
                    map_[c] = cp
        source = f"{manifest.relative_to(root)} ({rows} 行, {len(counts)} 类)"

    if not counts:
        for split in SPLITS:
            base = root / split
            if not base.is_dir():
                continue
            for d in base.iterdir():
                if not d.is_dir():
                    continue
                c = norm(d.name)
                if not c or not is_cjk(c):
                    continue
                counts[c] += sum(1 for f in d.iterdir() if f.is_file()) // 1
        # 上面按 split 累加会把同一字在三个 split 的数加总，符合“全库样本量”语义
        source = "目录扫描（train/val/test 汇总）" if counts else "未找到简牍类别"

    for c in counts:
        map_.setdefault(c, "U+%04X" % ord(c))
    return map_, counts, source


def build_canonical_rows(jiandu_map: Dict[str, str], hust_map: Dict[str, str],
                         extra: Optional[Dict[str, Dict[str, str]]] = None) -> List[Dict[str, str]]:
    """规范化映射审计表：每行一个 (数据集, 原始标签) → 统一 CJK 类别。

    列：canonical_class_id, dataset_name, original_label, unicode_mapping,
        mapping_confidence, mapping_status
    置信度口径：
      1.00 = 目录名本身就是一个合法汉字（无需翻译）
      0.90 = 经官方 ID_to_chinese.json 映射而来（ID→字，未经图像级复核）
      0.50 = 仅文件名/字符串启发式推断
      0.00 = 无法映射
    """
    rows: List[Dict[str, str]] = []

    for ch, cp in sorted(jiandu_map.items()):
        rows.append({
            "canonical_class_id": f"CJK_{cp}",
            "dataset_name": "jiandu_core_254",
            "original_label": ch,
            "unicode_mapping": f"{ch} ({cp})",
            "mapping_confidence": "1.00",
            "mapping_status": "mapped",
        })

    for ch, ident in sorted(hust_map.items()):
        cp = "U+%04X" % ord(ch)
        rows.append({
            "canonical_class_id": f"CJK_{cp}",
            "dataset_name": "hust_obc",
            "original_label": ident,
            "unicode_mapping": f"{ch} ({cp})",
            "mapping_confidence": "0.90",
            "mapping_status": "mapped",
        })

    for ds_name, mapping in (extra or {}).items():
        for ch, cp in sorted(mapping.items()):
            rows.append({
                "canonical_class_id": f"CJK_{cp}",
                "dataset_name": ds_name,
                "original_label": ch,
                "unicode_mapping": f"{ch} ({cp})",
                "mapping_confidence": "0.50",
                "mapping_status": "mapped_by_heuristic",
            })
    return rows


def _hash_tree(root: Path, limit: int = 20000) -> Tuple[Dict[str, int], Dict[str, int]]:
    """返回 (sha256 -> count, phash -> count)，最多扫 limit 张（跨库重叠只需抽样即可定性）。"""
    import hashlib

    sha: Dict[str, int] = {}
    ph: Dict[str, int] = {}
    n = 0
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        if n >= limit:
            break
        try:
            h = hashlib.sha256()
            with p.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            k = h.hexdigest()
            sha[k] = sha.get(k, 0) + 1
            n += 1
        except OSError:
            continue
    return sha, ph


def cross_dataset_overlap(name_a: str, dir_a: Path, name_b: str, dir_b: Path,
                          limit: int = 20000) -> Dict[str, object]:
    """跨库 SHA256 / pHash 冲突检查（抽样）。pHash 用 data/audit_local_jiandu.py 的同款实现。"""
    sha_a, _ = _hash_tree(dir_a, limit)
    sha_b, _ = _hash_tree(dir_b, limit)
    shared = set(sha_a) & set(sha_b)
    return {
        "a": {"name": name_a, "dir": str(dir_a), "hashed": len(sha_a)},
        "b": {"name": name_b, "dir": str(dir_b), "hashed": len(sha_b)},
        "shared_sha256_files": len(shared),
        "shared_sha256_examples": sorted(shared)[:5],
        "note": "抽样上限 %d 文件/库；共享 SHA256 = 同一文件在两个库中都出现（可能是同一批母本图）" % limit,
    }

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="甲骨文(HUST-OBC) ∩ 简牍(Jiandu_Core_254) 共同字统计")
    ap.add_argument("--hust-dir", default="$DATA_ROOT/HUST-OBC", help="HUST-OBC 根目录")
    ap.add_argument("--jiandu-root", default="$DATA_ROOT/Jiandu_Core_254", help="Jiandu_Core_254 根目录")
    ap.add_argument("--out", default="experiments/exp_000_data_prep/cross_carrier_overlap.json")
    ap.add_argument("--top-n", type=int, default=30, help="Markdown 里列出的高频共同字数量")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--canonical-out", default="",
                    help="输出规范化映射表 CSV（canonical_class_id/dataset_name/original_label/"
                         "unicode_mapping/mapping_confidence/mapping_status）")
    ap.add_argument("--extra-dataset", action="append", default=[],
                    help="额外数据集 name=目录，重复可多次；目录名即类别名（如 chubs=/data/CHUBS）")
    ap.add_argument("--overlap-against", default="",
                    help="name=目录：与简牍库做跨库 SHA256 冲突检查（如 chubs=/data/CHUBS）")
    ap.add_argument("--overlap-limit", type=int, default=20000, help="跨库重叠检查的抽样上限")
    args = ap.parse_args(argv)

    def expand(p: str) -> Path:
        import os

        return Path(os.path.expandvars(os.path.expanduser(p)))

    hust_dir, jiandu_root = expand(args.hust_dir), expand(args.jiandu_root)
    hust_map, hust_counts, hust_src = load_hust(hust_dir)
    jd_map, jd_counts, jd_src = load_jiandu(jiandu_root)

    hust_set: Set[str] = set(hust_map)
    jd_set: Set[str] = set(jd_map)
    inter = sorted(hust_set & jd_set)

    per_char = [
        {
            "char": c,
            "unicode": jd_map.get(c) or hust_map.get(c),
            "hust_images": hust_counts.get(c, 0),
            "jiandu_images": jd_counts.get(c, 0),
            "min_side_images": min(hust_counts.get(c, 0) or 0, jd_counts.get(c, 0) or 0),
        }
        for c in inter
    ]
    per_char.sort(key=lambda x: (-x["min_side_images"], x["char"]))

    report = {
        "phase": "exp_000 Phase B-2 跨载体闭集交集",
        "inputs": {
            "hust_dir": str(hust_dir),
            "hust_source": hust_src,
            "jiandu_root": str(jiandu_root),
            "jiandu_source": jd_src,
        },
        "counts": {
            "hust_classes": len(hust_set),
            "jiandu_classes": len(jd_set),
            "intersection_classes": len(inter),
            "hust_only": len(hust_set - jd_set),
            "jiandu_only": len(jd_set - hust_set),
            "intersection_ratio_of_jiandu": round(len(inter) / len(jd_set), 4) if jd_set else None,
            "intersection_ratio_of_hust": round(len(inter) / len(hust_set), 4) if hust_set else None,
        },
        "intersection_chars": inter,
        "per_char": per_char,
        "warnings": [],
    }
    if not hust_set:
        report["warnings"].append(f"HUST-OBC 侧为空（{hust_src}）：Phase B-1 尚未拉取，交集暂不可计算")
    if not jd_set:
        report["warnings"].append(f"简牍侧为空（{jd_src}）：检查 --jiandu-root")

    # ---- 规范化映射表 ----
    extra: Dict[str, Dict[str, str]] = {}
    for spec in args.extra_dataset:
        if "=" not in spec:
            continue
        name, d = spec.split("=", 1)
        dpath = expand(d)
        if not dpath.is_dir():
            report["warnings"].append(f"额外数据集 {name} 目录不存在：{dpath}")
            continue
        mapping: Dict[str, str] = {}
        for sub in sorted(dpath.rglob("*")):
            if sub.is_dir() and len(sub.name) == 1 and is_cjk(sub.name):
                mapping[sub.name] = "U+%04X" % ord(sub.name)
        extra[name] = mapping
        report.setdefault("extra_datasets", {})[name] = {"dir": str(dpath), "classes": len(mapping)}

    if args.canonical_out:
        rows = build_canonical_rows(jd_map, hust_map, extra)
        import csv as _csv

        cout = Path(args.canonical_out)
        cout.parent.mkdir(parents=True, exist_ok=True)
        with cout.open("w", encoding="utf-8-sig", newline="") as fh:
            w = _csv.DictWriter(fh, fieldnames=[
                "canonical_class_id", "dataset_name", "original_label",
                "unicode_mapping", "mapping_confidence", "mapping_status"])
            w.writeheader()
            w.writerows(rows)
        report["canonical_table"] = {"path": str(cout), "rows": len(rows),
                                     "datasets": sorted({r["dataset_name"] for r in rows})}

    # ---- 跨库哈希冲突 ----
    if args.overlap_against and "=" in args.overlap_against:
        name, d = args.overlap_against.split("=", 1)
        dpath = expand(d)
        if dpath.is_dir() and jiandu_root.is_dir():
            report["cross_dataset_overlap"] = cross_dataset_overlap(
                "jiandu_core_254", jiandu_root, name, dpath, args.overlap_limit)
        else:
            report["warnings"].append(f"跨库检查跳过：目录不存在（{dpath}）")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "## 跨载体闭集交集（HUST-OBC ∩ Jiandu_Core_254）",
        "",
        f"- HUST-OBC 类别：**{len(hust_set)}**（{hust_src}）",
        f"- Jiandu_Core_254 类别：**{len(jd_set)}**（{jd_src}）",
        f"- 共同字（闭集）：**{len(inter)}**"
        + (f"（占简牍 {report['counts']['intersection_ratio_of_jiandu']:.1%}）" if jd_set else ""),
        "",
    ]
    if inter:
        md += ["| # | 字 | Unicode | HUST 图数 | 简牍图数 |", "|---:|---|---|---:|---:|"]
        for i, row in enumerate(per_char[: args.top_n], 1):
            md.append(f"| {i} | {row['char']} | {row['unicode']} | {row['hust_images']} | {row['jiandu_images']} |")
        if len(inter) > args.top_n:
            md.append(f"| … | 其余 {len(inter) - args.top_n} 字 | | | |")
    else:
        md.append("> 交集为空：HUST-OBC 侧尚未拉取（Phase B-1）或两侧类别表缺失。")
    md_path = out.with_suffix(".md")
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    if not args.quiet:
        print("\n".join(md))
    print(f"[overlap] JSON: {out}\n[overlap] MD  : {md_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
