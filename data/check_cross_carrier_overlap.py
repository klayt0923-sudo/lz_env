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


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="甲骨文(HUST-OBC) ∩ 简牍(Jiandu_Core_254) 共同字统计")
    ap.add_argument("--hust-dir", default="$DATA_ROOT/HUST-OBC", help="HUST-OBC 根目录")
    ap.add_argument("--jiandu-root", default="$DATA_ROOT/Jiandu_Core_254", help="Jiandu_Core_254 根目录")
    ap.add_argument("--out", default="experiments/exp_000_data_prep/cross_carrier_overlap.json")
    ap.add_argument("--top-n", type=int, default=30, help="Markdown 里列出的高频共同字数量")
    ap.add_argument("--quiet", action="store_true")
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
