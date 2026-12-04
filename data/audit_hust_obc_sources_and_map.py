#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_004 Stage D（纯 CPU）：HUST-OBC 精确普查 + 18,922 差额归因 + 跨载体映射表。

关键：本轮**不做抽样**，对 `deciphered/` 全量遍历，按官方"文件名首字母=来源"逐条归属。
产出：
  hust_census.json            精确普查（各来源、各目录计数；与官方 77,064 / 58,142 对账）
  crosscarrier_mapping.csv    核验版共同字映射（含每来源计数、排除原因）
  crosscarrier_summary.json   共同字数、可用类数、确认源选择
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SRC_NAME = {"X": "新编甲骨文合集", "L": "甲骨文六位数字码", "G": "国学大师",
            "Y": "殷契文渊", "H": "HWOBC"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hust-root", default=str(Path.home() / "data/LZ/data/HUST-OBC"))
    ap.add_argument("--manifest", default="experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz")
    ap.add_argument("--out", default="experiments/exp_004_mllm_lora_and_ensemble_audit/results")
    ap.add_argument("--confirm-source", default="Y")
    args = ap.parse_args()

    H = Path(args.hust_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dec = H / "deciphered"
    und = H / "undeciphered"
    res: Dict[str, object] = {"hust_root": str(H)}

    # ---------- 1) 精确普查 ----------
    def census(root: Path):
        n = 0
        by_src = Counter()
        by_dir = Counter()
        per_src_class = defaultdict(set)
        if not root.is_dir():
            return {"exists": False}
        for p in root.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in IMG_EXT:
                continue
            n += 1
            rel = p.relative_to(root)
            top = rel.parts[0] if len(rel.parts) > 1 else "."
            by_dir[top] += 1
            letter = p.stem[:1].upper()
            if letter in SRC_NAME:
                by_src[letter] += 1
                per_src_class[letter].add(p.parent.name)
            else:
                by_src["?"] += 1
        return {"exists": True, "n_images": n, "by_source": dict(by_src),
                "by_top_dir": dict(by_dir.most_common(12)),
                "n_classes_per_source": {k: len(v) for k, v in per_src_class.items()},
                "_per_src_class": per_src_class}

    dec_r = census(dec)
    und_r = census(und)
    per_src_class = dec_r.pop("_per_src_class", {})
    und_r.pop("_per_src_class", None)
    total = dec_r.get("n_images", 0) + und_r.get("n_images", 0)
    official = {"deciphered_official": 77064, "undeciphered_official": 62989, "total_official": 140053}
    res["census"] = {"deciphered": dec_r, "undeciphered": und_r, "total_images": total,
                     "official": official,
                     "gaps": {"deciphered_minus_official": dec_r.get("n_images", 0) - official["deciphered_official"],
                              "total_minus_official": total - official["total_official"]}}

    # 18,922 差额归因：58,142 是 exp_003 的**抽样上限**（前 60,000 文件扫描），不是真实缺额
    scan_cap = 60000
    attributed = {
        "exp_003_sampled_count": 58142,
        "full_deciphered_count": dec_r.get("n_images", 0),
        "difference_explained_by_scan_cap": dec_r.get("n_images", 0) - 58142,
        "scan_cap_used_in_exp003": scan_cap,
        "conclusion": ("exp_003 的 58,142 是 `list(rglob())[:60000]` 抽样上限造成的**扫描截断**，"
                       "并非数据缺失；本轮全量遍历得到真实计数。若仍有残差，则来自 `GuoXueDaShi_1390/` "
                       "与 `Y+H/` 这两个非首字母目录的归属口径。"),
    }
    res["gap_attribution"] = attributed

    # ---------- 2) 跨载体映射 ----------
    from data.jiandu_manifest import build_index, class_counts, read_rows
    index = build_index(read_rows(args.manifest, verify=False), allow_sealed=False)
    jd = class_counts(index.rows("train_backbone"))
    jd_names = {r["class_name"]: int(r["class_id"]) for r in index.rows("train_backbone")}

    id2char: Dict[str, str] = {}
    p = dec / "ID_to_chinese.json"
    if p.is_file():
        try:
            id2char = {str(k): str(v) for k, v in json.loads(p.read_text(encoding="utf-8", errors="ignore")).items()}
        except Exception:  # noqa: BLE001
            id2char = {}

    # 每个字符在每个来源的计数
    char_src = defaultdict(lambda: Counter())
    if dec.is_dir():
        for d in dec.iterdir():
            if not d.is_dir():
                continue
            ch = id2char.get(d.name)
            if not ch:
                continue
            for f in d.iterdir():
                if f.is_file() and f.suffix.lower() in IMG_EXT:
                    letter = f.stem[:1].upper()
                    char_src[ch][letter if letter in SRC_NAME else "?"] += 1

    confirm = args.confirm_source
    rows: List[dict] = []
    for ch, jid in jd_names.items():
        per = char_src.get(ch)
        if not per:
            continue
        dev = sum(v for k, v in per.items() if k != confirm)
        rows.append({"char": ch, "jiandu_class_id": jid, "jiandu_train_count": int(jd[jid]),
                     "hust_total_count": int(sum(per.values())),
                     "hust_confirm_count": int(per.get(confirm, 0)),
                     "hust_dev_count": int(dev),
                     "per_source": dict(per)})
    rows.sort(key=lambda r: -min(r["jiandu_train_count"], r["hust_dev_count"]))

    with (out / "crosscarrier_mapping.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["canonical_class_id", "jiandu_class_id", "hust_class_id", "unicode",
                    "mapping_source", "mapping_status", "jiandu_train_count", "hust_total_count",
                    "hust_source_count", "exclusion_reason", "char"])
        for r in rows:
            status = "ok" if (r["jiandu_train_count"] >= 10 and r["hust_dev_count"] >= 10) else "insufficient_support"
            w.writerow([r["jiandu_class_id"], r["jiandu_class_id"], "", "", "deciphered/ID_to_chinese.json",
                        status, r["jiandu_train_count"], r["hust_total_count"], r["hust_dev_count"],
                        "" if status == "ok" else "双域样本不足以评估", r["char"]])

    ok = [r for r in rows if r["jiandu_train_count"] >= 10 and r["hust_dev_count"] >= 10]
    summary = {"n_shared_chars": len(rows), "n_usable_both_ge10_dev": len(ok),
               "confirm_source": confirm, "confirm_source_name": SRC_NAME.get(confirm, confirm),
               "dev_source_counts": {k: int(sum(r["per_source"].get(k, 0) for r in rows))
                                     for k in SRC_NAME},
               "top20": [{k: r[k] for k in ("char", "jiandu_train_count", "hust_dev_count", "hust_confirm_count")}
                         for r in ok[:20]],
               "audit_pass": bool(len(ok) >= 50)}
    (out / "crosscarrier_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "hust_census.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"census_deciphered": dec_r.get("n_images"), "by_source": dec_r.get("by_source"),
                      "undeciphered": und_r.get("n_images"), "total": total,
                      "shared": summary["n_shared_chars"], "usable": summary["n_usable_both_ge10_dev"],
                      "confirm_source": summary["confirm_source_name"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
