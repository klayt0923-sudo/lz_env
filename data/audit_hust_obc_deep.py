#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_003 Stage 5：HUST-OBC 深度审计（纯 CPU）。

1. 目录结构与元数据线索（是否有官方来源 ID / source 字段 / 非图像文件）
2. 142 类共同字核验表 → `hust_jiandu_142_audit.csv`（两域样本量、双域 ≥10 标记）
3. 跨库重复抽检：SHA256 精确重复 + dHash 汉明距离 ≤4 的近重复
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
META_EXT = {".json", ".csv", ".txt", ".tsv", ".xlsx", ".xls", ".md", ".yaml", ".yml"}


def dhash(img: Image.Image, size: int = 8) -> int:
    g = img.convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return out


def sha256_file(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for c in iter(lambda: fh.read(chunk), b""):
            h.update(c)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="HUST-OBC 深度审计")
    ap.add_argument("--hust-root", default=str(Path.home() / "data/LZ/data/HUST-OBC"))
    ap.add_argument("--data-root", default=str(Path.home() / "data/LZ/data/Jiandu_Core_254"))
    ap.add_argument("--manifest", default="experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz")
    ap.add_argument("--out", default="experiments/exp_003_complementary_evidence_probes/results")
    ap.add_argument("--n-dup-hust", type=int, default=300)
    ap.add_argument("--n-dup-jiandu", type=int, default=5000)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    H = Path(args.hust_root)
    res: Dict[str, object] = {"hust_root": str(H), "exists": H.is_dir()}

    if not H.is_dir():
        (out / "stage5_hust_deep.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[stage5] HUST-OBC 不存在")
        return 0

    # ---------- 1. 结构与元数据 ----------
    meta_files, dirs = [], []
    n_img = 0
    depth_counter = Counter()
    for p in H.rglob("*"):
        if p.is_dir():
            dirs.append(p)
            depth_counter[len(p.relative_to(H).parts)] += 1
            continue
        if p.suffix.lower() in IMG_EXT:
            n_img += 1
        elif p.suffix.lower() in META_EXT:
            meta_files.append(p)
    res["structure"] = {"n_images": n_img, "n_dirs": len(dirs),
                        "dir_depth_hist": dict(depth_counter), "n_meta_files": len(meta_files),
                        "meta_files": [str(p.relative_to(H)) for p in meta_files[:40]]}

    meta_preview = {}
    for p in meta_files[:8]:
        try:
            if p.suffix.lower() == ".json":
                d = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
                meta_preview[str(p.relative_to(H))] = {"type": "json", "n_keys": len(d),
                                                      "sample_keys": list(d)[:10]}
            else:
                lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()[:5]
                meta_preview[str(p.relative_to(H))] = {"type": p.suffix, "head": lines}
        except Exception:  # noqa: BLE001
            continue
    res["metadata_preview"] = meta_preview

    # 来源线索：文件名模式 / 深层目录名
    dec = H / "deciphered"
    stems = []
    if dec.is_dir():
        for p in list(dec.rglob("*"))[:20000]:
            if p.is_file() and p.suffix.lower() in IMG_EXT:
                stems.append(p.stem)
    pat = Counter()
    for s in stems:
        if re.match(r"^\d+$", s):
            pat["pure_numeric"] += 1
        elif re.match(r"^[A-Za-z]+[_\-]?\d+", s):
            pat["alpha_numeric"] += 1
        else:
            pat["other"] += 1
    # 官方来源：Source.txt 明确"文件名首字母 = 来源"
    #   X = 新编甲骨文合集, L = 甲骨文六位数字码, G = 国学大师, Y = 殷契文渊, H = HWOBC
    src_letter = Counter()
    src_class = defaultdict(set)
    dec_root = dec if dec.is_dir() else None
    if dec_root is not None:
        for p_ in list(dec_root.rglob("*"))[:60000]:
            if p_.is_file() and p_.suffix.lower() in IMG_EXT:
                letter = p_.stem[:1].upper()
                if letter in "XLGYH":
                    src_letter[letter] += 1
                    src_class[letter].add(p_.parent.name)
    source_txt = ""
    st = H / "Source.txt"
    if st.is_file():
        source_txt = st.read_text(encoding="utf-8", errors="ignore").strip()[:600]
    class_sets = {k: v for k, v in src_class.items()}
    shared = set()
    keys = list(class_sets)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            shared |= (class_sets[keys[i]] & class_sets[keys[j]])
    res["source_hints"] = {"filename_patterns": dict(pat),
                           "official_source_letters": dict(src_letter),
                           "classes_per_source": {k: len(v) for k, v in class_sets.items()},
                           "classes_shared_across_sources": len(shared),
                           "group_split_feasible": bool(len(src_letter) >= 2),
                           "source_txt": source_txt,
                           "note": "Source.txt 规定文件名首字母即来源；可据此做 source-level Group Split（同一字跨来源时应整字归入单一 fold）"}

    # ---------- 2. 142 类共同字表 ----------
    from data.jiandu_manifest import build_index, class_counts, read_rows
    index = build_index(read_rows(args.manifest, verify=False), allow_sealed=False)
    jd_counts = class_counts(index.rows("train_backbone"))
    jd_names = {r["class_name"]: int(r["class_id"]) for r in index.rows("train_backbone")}

    id2char = {}
    cand = dec / "ID_to_chinese.json" if dec.is_dir() else None
    if cand and cand.is_file():
        try:
            raw = json.loads(cand.read_text(encoding="utf-8", errors="ignore"))
            id2char = {str(k): str(v) for k, v in raw.items()}
        except Exception:  # noqa: BLE001
            id2char = {}

    hust_cnt_by_char: Dict[str, int] = defaultdict(int)
    if dec.is_dir():
        for d in dec.iterdir():
            if not d.is_dir():
                continue
            ch = id2char.get(d.name) or id2char.get(str(int(d.name)) if d.name.isdigit() else d.name)
            if not ch:
                continue
            n = sum(1 for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT)
            hust_cnt_by_char[ch] += n

    rows_out = []
    for ch, jd_id in jd_names.items():
        if ch in hust_cnt_by_char:
            rows_out.append({"char": ch, "jiandu_class_id": jd_id,
                             "jiandu_train_backbone": int(jd_counts[jd_id]),
                             "hust_deciphered": int(hust_cnt_by_char[ch])})
    rows_out.sort(key=lambda r: -min(r["jiandu_train_backbone"], r["hust_deciphered"]))
    with (out / "hust_jiandu_142_audit.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["char", "jiandu_class_id", "jiandu_train_backbone",
                                           "hust_deciphered", "both_ge_10"])
        w.writeheader()
        for r in rows_out:
            r["both_ge_10"] = int(r["jiandu_train_backbone"] >= 10 and r["hust_deciphered"] >= 10)
            w.writerow(r)
    res["shared_classes"] = {"n_shared": len(rows_out),
                             "n_both_ge10": sum(r["both_ge_10"] for r in rows_out),
                             "n_jiandu_ge10": sum(r["jiandu_train_backbone"] >= 10 for r in rows_out),
                             "n_hust_ge10": sum(r["hust_deciphered"] >= 10 for r in rows_out),
                             "top20": rows_out[:20]}

    # ---------- 3. 跨库重复抽检 ----------
    rng = np.random.default_rng(3)
    hust_imgs = [p for p in dec.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT] if dec.is_dir() else []
    rng.shuffle(hust_imgs)
    hust_imgs = hust_imgs[: args.n_dup_hust]
    jd_rows = index.rows("train_backbone") + index.rows("val_model")
    idxs = rng.choice(len(jd_rows), size=min(args.n_dup_jiandu, len(jd_rows)), replace=False)
    jd_imgs = [Path(args.data_root) / jd_rows[int(i)]["rel_path"] for i in idxs]

    jd_sha = {}
    jd_hash = []
    for p in jd_imgs:
        try:
            jd_sha[sha256_file(p)] = str(p)
            with Image.open(p) as im:
                jd_hash.append(dhash(im))
        except Exception:  # noqa: BLE001
            continue
    dup_sha = 0
    near = []
    for p in hust_imgs:
        try:
            s = sha256_file(p)
            if s in jd_sha:
                dup_sha += 1
            with Image.open(p) as im:
                h = dhash(im)
            d = [bin(h ^ x).count("1") for x in jd_hash]
            if d and min(d) <= 4:
                near.append({"hust": str(p.name), "min_hamming": int(min(d)), "jiandu": jd_sha.get("", "")})
        except Exception:  # noqa: BLE001
            continue
    res["cross_library_duplicates"] = {"n_hust_sampled": len(hust_imgs), "n_jiandu_sampled": len(jd_hash),
                                       "sha256_exact_duplicates": dup_sha,
                                       "dhash_hamming_le4": len(near), "examples": near[:10]}

    (out / "stage5_hust_deep.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "metadata_preview"}, ensure_ascii=False, indent=2)[:3000])
    print(f"[stage5] → {out/'stage5_hust_deep.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
