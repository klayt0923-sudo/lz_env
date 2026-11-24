#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_000c：原地回填 300 张 + 冻结 Jiandu-254 v1.0 五分区清单。

一条命令覆盖 SPEC §4 的 F1–F4：
  F1 只增回填：300 条逐条校验「源存在 + 目标不存在 + 双端 SHA256 一致 + PIL 可解码」，
     已存在且一致记 ALREADY_SYNCED，不一致立即中止（绝不覆盖）；
  F2 全量复核：磁盘必须是 254 类 / 58,509 张（train 46,478 / val 6,112 / test 5,919），
     缺失 0、跨 split source_id 交叠 0、原始 reports/split_manifest.csv 前后 SHA256 不变；
  F3 增量去重：58,509 全量 SHA256 / pHash==0 / 跨 split pHash<=2，只出候选不删图；
  F4 冻结：seed=17 约束式 Group Stratification → jiandu_254_v1_clean_manifest.csv（>10MB 自动 .gz）
     + jiandu_254_v1_meta.json + backfill_300_log.csv + exclusion_log.csv + manual_review_cross_class.csv。

安全红线：目标目录只允许新增缺失文件；任何覆盖/冲突/SHA 不一致/解码失败 → 立即退出码 3。

用法：
    python data/backfill_and_freeze_jiandu.py --dry-run      # 只预检，不写目标目录
    python data/backfill_and_freeze_jiandu.py                # 正式回填 + 冻结
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import random
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT_DEFAULT = r"D:\刘圳\第二篇论文【废】\数据集\Jiandu_Core_254"
OUT_DEFAULT = "experiments/exp_000c_jiandu_freeze"
MISSING_CSV_DEFAULT = "experiments/exp_000b_jiandu_deep_audit/missing_300_audit.csv"
CACHE_IN_DEFAULT = "experiments/exp_000b_jiandu_deep_audit/hash_cache.csv"
EXPECTED = {"train": 46478, "val": 6112, "test": 5919}
EXPECTED_TOTAL = sum(EXPECTED.values())
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")
HEAD_MIN, MEDIUM_MIN = 500, 100
VERSION = "jiandu-254-v1.0"
SEED = 17

_DCT = None


def _dct(n: int = 32):
    global _DCT
    if _DCT is None:
        import numpy as np

        k = np.arange(n).reshape(-1, 1)
        x = np.arange(n).reshape(1, -1)
        m = np.cos(np.pi * (2 * x + 1) * k / (2.0 * n)) * np.sqrt(2.0 / n)
        m[0, :] = m[0, :] / np.sqrt(2.0)
        _DCT = m
    return _DCT


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def phash64(path: Path) -> Tuple[str, int, int]:
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
        small = im.convert("L").resize((32, 32), 1)
        arr = np.asarray(small, dtype=np.float64)
    d = _dct(32)
    coeff = d @ arr @ d.T
    block = coeff[:8, :8].flatten()[1:]
    med = float(np.median(block))
    val = 0
    for b in (block > med):
        val = (val << 1) | int(b)
    return f"{val:016x}", w, h


def image_size(path: Path) -> Tuple[int, int]:
    from PIL import Image

    with Image.open(path) as im:
        return im.size


def ham(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def q(vals: Sequence[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return float(s[min(len(s) - 1, max(0, int(round(p * (len(s) - 1))))) ])


def write_csv(path: Path, rows: List[Dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields))
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return [dict(r) for r in csv.DictReader(fh)]


# =========================================================================== #
# F1 回填
# =========================================================================== #
def backfill(missing_csv: Path, root: Path, dry_run: bool) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    rows = read_csv(missing_csv)
    if len(rows) != 300:
        raise SystemExit(f"[F1] 期望 300 条缺失记录，实际 {len(rows)} 条 → 中止")
    logs: List[Dict[str, Any]] = []
    stats = Counter()

    for r in rows:
        src = Path(r["source_path"])
        dst = root / r.get("split", "") / r.get("class_name", "") / r.get("filename", "")
        if not src.is_file():
            raise SystemExit(f"[F1] 源文件不存在：{src} → 中止（不冻结）")
        src_hash = sha256_file(src)

        if dst.exists():
            dst_hash = sha256_file(dst)
            if dst_hash != src_hash:
                raise SystemExit(f"[F1] 目标已存在但内容不同（拒绝覆盖）：{dst}")
            status = "ALREADY_SYNCED"
            stats["already"] += 1
        else:
            if dry_run:
                dst_hash = "DRY_RUN"
                status = "READY_TO_COPY"
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                dst_hash = sha256_file(dst)
                if dst_hash != src_hash:
                    raise SystemExit(f"[F1] 拷贝后校验失败：{dst}")
                status = "COPIED"
            stats["copy"] += 1

        target = src if dry_run else dst
        try:
            from PIL import Image

            with Image.open(target) as im:
                im.verify()
            with Image.open(target) as im:
                w, h = im.size
        except Exception as exc:
            raise SystemExit(f"[F1] PIL 解码失败：{target} ({exc}) → 中止")

        logs.append({
            "split": r.get("split", ""), "class_name": r.get("class_name", ""),
            "source_id": r.get("source_id", ""), "filename": r.get("filename", ""),
            "source_path": str(src), "dst_path": str(dst),
            "src_sha256": src_hash, "dst_sha256": dst_hash,
            "width": w, "height": h, "status": status,
        })
    stats["total"] = len(logs)
    stats["sha_mismatch"] = sum(1 for x in logs if x["status"] != "READY_TO_COPY" and x["src_sha256"] != x["dst_sha256"])
    return logs, dict(stats)


# =========================================================================== #
# F2 全量复核
# =========================================================================== #
def scan_dataset(root: Path) -> List[Tuple[str, str, str, Path]]:
    items: List[Tuple[str, str, str, Path]] = []
    for split in SPLITS:
        base = root / split
        if not base.is_dir():
            raise SystemExit(f"[F2] 缺少 split 目录：{base}")
        for cls_dir in sorted(base.iterdir(), key=lambda p: p.name):
            if not cls_dir.is_dir():
                continue
            for f in sorted(cls_dir.iterdir(), key=lambda p: p.name):
                if f.suffix.lower() in IMG_EXTS:
                    stem = f.stem
                    sid = stem.split("_")[0] if "_" in stem else stem
                    items.append((split, cls_dir.name, sid, f))
    return items


def verify_full(root: Path, items: List[Tuple[str, str, str, Path]]) -> Dict[str, Any]:
    per_split = Counter(it[0] for it in items)
    classes = sorted({it[1] for it in items}, key=lambda c: ord(c[0]))
    gc = {c: len({it[2] for it in items if it[0] == "train" and it[1] == c}) for c in classes}
    ids = {s: {(it[1], it[2]) for it in items if it[0] == s} for s in SPLITS}
    overlap = {
        "train_val": len(ids["train"] & ids["val"]),
        "train_test": len(ids["train"] & ids["test"]),
        "val_test": len(ids["val"] & ids["test"]),
    }
    per_class = Counter((it[0], it[1]) for it in items)
    pie = {s: {"train": 0, "val": 0, "test": 0} for s in ["丿"]}
    pie["丿"] = {s: per_class.get((s, "丿"), 0) for s in SPLITS}
    result = {
        "total": len(items),
        "per_split": dict(per_split),
        "classes": len(classes),
        "expected": {"total": EXPECTED_TOTAL, "per_split": EXPECTED, "classes": 254},
        "matches_manifest": (len(items) == EXPECTED_TOTAL
                             and all(per_split[s] == EXPECTED[s] for s in SPLITS)
                             and len(classes) == 254),
        "source_overlap": overlap,
        "zero_overlap": all(v == 0 for v in overlap.values()),
        "pie_class_counts": pie["丿"],
        "gc_train": {
            "num_classes": len(gc),
            "min": min(gc.values()) if gc else 0,
            "p10": q(list(gc.values()), 0.10),
            "median": statistics.median(gc.values()) if gc else 0,
            "max": max(gc.values()) if gc else 0,
            "lt2": sum(1 for v in gc.values() if v < 2),
            "lt4": sum(1 for v in gc.values() if v < 4),
        },
    }
    return result


# =========================================================================== #
# F3 哈希与去重
# =========================================================================== #
def load_cache(path: Path) -> Dict[str, Dict[str, str]]:
    # 000b 的缓存键是 Windows 反斜杠路径，这里统一成 POSIX 分隔符，保证缓存命中
    return {r["relpath"].replace("\\", "/"): r for r in read_csv(path)}


def hash_all(items: List[Tuple[str, str, str, Path]], root: Path, cache_in: Dict[str, Dict[str, str]],
             cache_out: Path, workers: int) -> List[Dict[str, Any]]:
    def work(item: Tuple[str, str, str, Path]) -> Dict[str, Any]:
        split, cls, sid, path = item
        rel = str(path.relative_to(root)).replace("\\", "/")
        st = path.stat()
        old = cache_in.get(rel)
        try:
            if old and int(old.get("size", -1)) == int(st.st_size) and int(old.get("mtime", -1)) == int(st.st_mtime):
                sha, ph = old["sha256"], old["phash"]
            else:
                sha = sha256_file(path)
                ph, _w, _h = phash64(path)
            w, h = image_size(path)
            return {"relpath": rel, "split": split, "class_name": cls, "source_id": sid,
                    "size": int(st.st_size), "mtime": int(st.st_mtime),
                    "sha256": sha, "phash": ph, "width": w, "height": h}
        except Exception as exc:
            return {"relpath": rel, "split": split, "class_name": cls, "source_id": sid,
                    "error": f"{type(exc).__name__}: {exc}"}

    out: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for i, r in enumerate(pool.map(work, items), 1):
            if i % 10000 == 0:
                print(f"[F3] 哈希/尺寸 {i}/{len(items)}", file=sys.stderr)
            out.append(r)
    errors = [r for r in out if r.get("error")]
    if errors:
        raise SystemExit(f"[F3] {len(errors)} 张图读取失败，例如 {errors[0]} → 中止")
    write_csv(cache_out, [{k: r[k] for k in ("relpath", "size", "mtime", "sha256", "phash", "width", "height")}
                          for r in out], ("relpath", "size", "mtime", "sha256", "phash", "width", "height"))
    return out


def dedup(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_sha: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_ph: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_sha[r["sha256"]].append(r)
        by_ph[r["phash"]].append(r)

    sha_groups = [g for g in by_sha.values() if len(g) > 1]
    ph_groups = [g for g in by_ph.values() if len(g) > 1]

    cross_class_rows: List[Dict[str, Any]] = []
    for gi, g in enumerate(sorted(ph_groups, key=len, reverse=True), 1):
        classes = sorted({x["class_name"] for x in g})
        if len(classes) > 1:
            for x in g:
                cross_class_rows.append({
                    "group_id": f"PH{gi}", "class_name": x["class_name"],
                    "source_id": x["source_id"], "split": x["split"],
                    "relpath": x["relpath"], "phash": x["phash"],
                    "group_size": len(g), "group_classes": "|".join(classes),
                })

    # 跨 split pHash<=2（4×16bit 分箱，汉明<=3 必有一段相同）
    buckets: Dict[Tuple[int, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        v = int(r["phash"], 16)
        for b in range(4):
            buckets[(b, f"{(v >> (b * 16)) & 0xFFFF:04x}")].append(r)
    seen = set()
    pairs = 0
    cross_class_pairs = 0
    for members in buckets.values():
        if len(members) < 2:
            continue
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = members[i], members[j]
                if a["split"] == b["split"]:
                    continue
                key = (a["relpath"], b["relpath"]) if a["relpath"] < b["relpath"] else (b["relpath"], a["relpath"])
                if key in seen:
                    continue
                if ham(a["phash"], b["phash"]) <= 2:
                    seen.add(key)
                    pairs += 1
                    if a["class_name"] != b["class_name"]:
                        cross_class_pairs += 1
    return {
        "level1_sha256": {"dup_groups": len(sha_groups),
                          "extra_files": sum(len(g) - 1 for g in sha_groups)},
        "level2_phash_exact": {
            "dup_groups": len(ph_groups),
            "extra_files": sum(len(g) - 1 for g in ph_groups),
            "cross_class_groups": sum(1 for g in ph_groups if len({x["class_name"] for x in g}) > 1),
            "cross_split_groups": sum(1 for g in ph_groups if len({x["split"] for x in g}) > 1),
        },
        "level2_phash_le2_cross_split": {"pairs": pairs, "cross_class_pairs": cross_class_pairs},
        "policy": "只出候选、不删图；跨类 pHash==0 已导出 manual_review_cross_class.csv",
        "_cross_class_rows": cross_class_rows,
    }


# =========================================================================== #
# F4 五分区切分
# =========================================================================== #
def assign_two_way(groups: Dict[str, Dict[str, int]], ratio_b: float, seed: int = SEED,
                   min_per_side: int = 2) -> Dict[str, str]:
    """与 exp_000b 完全一致的约束式切分（随机抽样 + 局部交换，固定种子）。"""
    rnd = random.Random(seed)
    assign: Dict[Tuple[str, str], str] = {}
    for cls, srcs_map in groups.items():
        srcs = sorted(srcs_map.items(), key=lambda kv: kv[0])
        need = min_per_side if ratio_b <= 0.5 else 1
        if len(srcs) < 2 * need:
            for sid, _n in srcs:
                assign[(cls, sid)] = "A"
            continue
        target = ratio_b * sum(srcs_map.values())
        order = list(srcs)
        rnd.shuffle(order)
        b_sum = 0
        b_cnt = 0
        for sid, n in order:
            if b_cnt >= need and b_sum >= target * 0.95:
                break
            if b_cnt >= need and len(srcs) - b_cnt <= need:
                break
            assign[(cls, sid)] = "B"
            b_sum += n
            b_cnt += 1
        for sid, _n in srcs:
            assign.setdefault((cls, sid), "A")

    counts = {"A": Counter(), "B": Counter()}
    for (cls, sid), side in assign.items():
        counts[side][cls] += groups[cls][sid]

    def score() -> Tuple[float, float, int]:
        a_t = sum(counts["A"].values())
        b_t = sum(counts["B"].values())
        glob = abs(b_t / max(a_t + b_t, 1) - ratio_b)
        per_cls = 0.0
        viol = 0
        need = min_per_side if ratio_b <= 0.5 else 1
        for cls, srcs_map in groups.items():
            ct = sum(srcs_map.values())
            if ct <= 0:
                continue
            per_cls += abs(counts["B"][cls] / ct - ratio_b)
            if len(srcs_map) >= 2 * need:
                a_src = sum(1 for s in srcs_map if assign[(cls, s)] == "A")
                if a_src < need or len(srcs_map) - a_src < need:
                    viol += 1
        return (round(glob, 6), round(per_cls, 6), viol)

    best = score()
    keys = list(assign.keys())
    for _ in range(6000):
        (c1, s1), (c2, s2) = rnd.choice(keys), rnd.choice(keys)
        if c1 == c2 or assign[(c1, s1)] == assign[(c2, s2)]:
            continue
        side1, side2 = assign[(c1, s1)], assign[(c2, s2)]
        n1, n2 = groups[c1][s1], groups[c2][s2]
        counts[side1][c1] -= n1
        counts[side2][c1] += n1
        counts[side2][c2] -= n2
        counts[side1][c2] += n2
        assign[(c1, s1)], assign[(c2, s2)] = side2, side1
        cur = score()
        if cur <= best:
            best = cur
        else:
            counts[side2][c1] -= n1
            counts[side1][c1] += n1
            counts[side1][c2] -= n2
            counts[side2][c2] += n2
            assign[(c1, s1)], assign[(c2, s2)] = side1, side2
    return {f"{c}|{s}": side for (c, s), side in assign.items()}


def five_way(items: List[Tuple[str, str, str, Path]]) -> Tuple[Dict[str, str], Dict[str, Any]]:
    train_groups: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    val_groups: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for split, cls, sid, _p in items:
        if split == "train":
            train_groups[cls][sid] += 1
        elif split == "val":
            val_groups[cls][sid] += 1
    train_groups = {c: dict(v) for c, v in sorted(train_groups.items(), key=lambda kv: ord(kv[0]))}
    val_groups = {c: dict(v) for c, v in sorted(val_groups.items(), key=lambda kv: ord(kv[0]))}

    t_assign = assign_two_way(train_groups, 0.20)
    v_assign = assign_two_way(val_groups, 0.50)
    src_split_5way: Dict[str, str] = {}
    for cls in train_groups:
        for sid in train_groups[cls]:
            side = t_assign[f"{cls}|{sid}"]
            src_split_5way[f"train|{cls}|{sid}"] = "train_backbone" if side == "A" else "train_policy"
    for cls in val_groups:
        for sid in val_groups[cls]:
            side = v_assign[f"{cls}|{sid}"]
            src_split_5way[f"val|{cls}|{sid}"] = "val_model" if side == "A" else "val_agent"

    # 统计
    img = Counter()
    for split, cls, sid, _p in items:
        key = f"{split}|{cls}|{sid}"
        part = src_split_5way.get(key, "test_frozen")
        img[part] += 1
    train_src = Counter()
    for cls in train_groups:
        for sid in train_groups[cls]:
            train_src[t_assign[f"{cls}|{sid}"]] += 1
    val_src = Counter()
    for cls in val_groups:
        for sid in val_groups[cls]:
            val_src[v_assign[f"{cls}|{sid}"]] += 1

    total_train = sum(sum(v.values()) for v in train_groups.values())
    total_val = sum(sum(v.values()) for v in val_groups.values())

    # 类内偏差与 eligibility
    devs = []
    back_src = Counter()
    pol_src = Counter()
    for cls, srcs in train_groups.items():
        b = sum(n for sid, n in srcs.items() if t_assign[f"{cls}|{sid}"] == "B")
        back_src[cls] = len(srcs) - sum(1 for sid in srcs if t_assign[f"{cls}|{sid}"] == "B")
        pol_src[cls] = len(srcs) - back_src[cls]
        devs.append(abs(b / max(sum(srcs.values()), 1) - 0.20))
    eligible = {c for c in train_groups if back_src[c] >= 2 and pol_src[c] >= 2}
    class_train_total = {c: sum(v.values()) for c, v in train_groups.items()}

    def bucket(n: int) -> str:
        return "Head" if n >= HEAD_MIN else ("Medium" if n >= MEDIUM_MIN else "Tail")

    buckets: Dict[str, List[str]] = defaultdict(list)
    for c, n in class_train_total.items():
        buckets[bucket(n)].append(c)
    bucket_stats = {}
    for b, cls_list in buckets.items():
        elig = [c for c in cls_list if c in eligible]
        bucket_stats[b] = {
            "classes": len(cls_list),
            "agent_eligible_classes": len(elig),
            "class_coverage": round(len(elig) / max(len(cls_list), 1), 4),
            "train_images": sum(class_train_total[c] for c in cls_list),
            "train_image_share": round(sum(class_train_total[c] for c in cls_list) / max(total_train, 1), 4),
        }

    # 交叠校验
    seen: Dict[Tuple[str, str], set] = defaultdict(set)
    for split, cls, sid, _p in items:
        if split in ("train", "val"):
            part = src_split_5way[f"{split}|{cls}|{sid}"]
            seen[(cls, sid)].add(part)

    stats = {
        "partitions": {
            "train_backbone": {"images": img["train_backbone"], "sources": train_src["A"]},
            "train_policy": {"images": img["train_policy"], "sources": train_src["B"]},
            "val_model": {"images": img["val_model"], "sources": val_src["A"]},
            "val_agent": {"images": img["val_agent"], "sources": val_src["B"]},
            "test_frozen": {"images": img["test_frozen"], "sources": 0},
        },
        "ratios": {
            "train_policy_image_ratio": round(img["train_policy"] / max(total_train, 1), 4),
            "train_policy_target": 0.20,
            "val_agent_image_ratio": round(img["val_agent"] / max(total_val, 1), 4),
            "val_agent_target": 0.50,
            "per_class_policy_dev_mean": round(statistics.fmean(devs), 4) if devs else None,
            "per_class_policy_dev_p90": round(q(devs, 0.90), 4) if devs else None,
        },
        "integrity": {
            "source_in_multiple_5way_parts": sum(1 for v in seen.values() if len(v) > 1),
            "classes": len(train_groups),
        },
        "agent_eligible": {
            "classes": len(eligible),
            "class_list": sorted(eligible),
            "total": len(train_groups),
            "ratio": round(len(eligible) / max(len(train_groups), 1), 4),
            "by_bucket": bucket_stats,
        },
        "gc": {
            "min": min(class_train_total.values()) if class_train_total else 0,
            "p10": q(list(class_train_total.values()), 0.10),
            "median": statistics.median(class_train_total.values()) if class_train_total else 0,
            "max": max(class_train_total.values()) if class_train_total else 0,
            "lt4": sum(1 for v in class_train_total.values() if v < 4),
        },
    }
    return {k: v for k, v in src_split_5way.items()}, stats


# =========================================================================== #
def main(argv: Optional[List[str]] = None) -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="原地回填 300 张并冻结 Jiandu-254 v1.0")
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--outdir", default=OUT_DEFAULT)
    ap.add_argument("--missing-csv", default=MISSING_CSV_DEFAULT)
    ap.add_argument("--cache-in", default=CACHE_IN_DEFAULT)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--dry-run", action="store_true", help="只预检，不写目标目录")
    args = ap.parse_args(argv)

    root = Path(args.root)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "reports" / "split_manifest.csv"
    manifest_sha_before = sha256_file(manifest_path) if manifest_path.is_file() else ""

    print("[F1] 预检 300 条缺失…", file=sys.stderr)
    logs, bstats = backfill(Path(args.missing_csv), root, args.dry_run)
    write_csv(outdir / ("backfill_300_preflight.csv" if args.dry_run else "backfill_300_log.csv"),
              logs, ("split", "class_name", "source_id", "filename", "source_path", "dst_path",
                     "src_sha256", "dst_sha256", "width", "height", "status"))
    print(f"[F1] {bstats}", file=sys.stderr)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "backfill": bstats}, ensure_ascii=False, indent=2))
        print(f"[F1] 预检产物：{outdir}/backfill_300_preflight.csv（耗时 {time.time()-t0:.1f}s）", file=sys.stderr)
        return 0

    print("[F2] 全量扫描与完整性复核…", file=sys.stderr)
    items = scan_dataset(root)
    verify = verify_full(root, items)
    if not verify["matches_manifest"]:
        raise SystemExit(f"[F2] 完整性不符：{verify} → 中止")
    if not verify["zero_overlap"]:
        raise SystemExit(f"[F2] source_id 跨 split 交叠：{verify['source_overlap']} → 中止")

    print("[F3] 全量 SHA256/pHash 与去重…", file=sys.stderr)
    cache_in = load_cache(Path(args.cache_in))
    rows = hash_all(items, root, cache_in, outdir / "hash_cache.csv", args.workers)
    if len(rows) != EXPECTED_TOTAL:
        raise SystemExit(f"[F3] 哈希行数 {len(rows)} != {EXPECTED_TOTAL}")
    ded = dedup(rows)
    cross_rows = ded.pop("_cross_class_rows")
    write_csv(outdir / "manual_review_cross_class.csv", cross_rows,
              ("group_id", "class_name", "source_id", "split", "relpath", "phash",
               "group_size", "group_classes"))

    print("[F4] 五分区冻结…", file=sys.stderr)
    five_assign, five_stats = five_way(items)
    classes = sorted({it[1] for it in items}, key=lambda c: ord(c[0]))
    class_id = {c: i for i, c in enumerate(classes)}
    freq = {c: sum(1 for it in items if it[0] == "train" and it[1] == c) for c in classes}
    bucket_of = {c: ("Head" if freq[c] >= HEAD_MIN else ("Medium" if freq[c] >= MEDIUM_MIN else "Tail"))
                 for c in classes}
    eligible_classes = set(five_stats["agent_eligible"]["class_list"])
    elig_of = {c: 1 if c in eligible_classes else 0 for c in classes}

    hash_by_rel = {r["relpath"]: r for r in rows}
    manifest_rows = []
    for split, cls, sid, path in items:
        rel = str(path.relative_to(root)).replace("\\", "/")
        h = hash_by_rel[rel]
        slice_idx = path.stem.split("_")[-1] if "_" in path.stem else "0"
        part = five_assign.get(f"{split}|{cls}|{sid}", "test_frozen")
        manifest_rows.append({
            "sample_id": f"{class_id[cls]:03d}-{sid}-{slice_idx}",
            "split_orig": split,
            "split_5way": part,
            "class_id": class_id[cls],
            "class_name": cls,
            "unicode_codepoint": "U+%04X" % ord(cls),
            "source_id": sid,
            "rel_path": rel,
            "width": h["width"],
            "height": h["height"],
            "sha256": h["sha256"],
            "phash": h["phash"],
            "freq_bucket": bucket_of[cls],
            "agent_eligible": elig_of[cls],
        })
    manifest_rows.sort(key=lambda r: (r["class_id"], r["split_orig"], r["rel_path"]))

    fields = ("sample_id", "split_orig", "split_5way", "class_id", "class_name", "unicode_codepoint",
              "source_id", "rel_path", "width", "height", "sha256", "phash", "freq_bucket", "agent_eligible")
    plain = outdir / "jiandu_254_v1_clean_manifest.csv"
    write_csv(plain, manifest_rows, fields)
    size = plain.stat().st_size
    if size > 10 * 1024 * 1024:
        gz_path = outdir / "jiandu_254_v1_clean_manifest.csv.gz"
        with plain.open("rb") as fi, gzip.open(gz_path, "wb", compresslevel=6) as fo:
            shutil.copyfileobj(fi, fo)
        plain.unlink()
        manifest_out = gz_path
    else:
        manifest_out = plain
    manifest_sha = sha256_file(manifest_out)
    manifest_sha_after = sha256_file(manifest_path) if manifest_path.is_file() else ""

    # 排除日志（本轮不删图）
    write_csv(outdir / "exclusion_log.csv", [],
              ("sample_id", "rel_path", "reason", "evidence", "decided_by", "date"))

    meta = {
        "version": VERSION,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "phase": "exp_000c 原地回填 + 五分区冻结",
        "seed": SEED,
        "root": str(root),
        "backfill": bstats,
        "f1_manifest_sha256_before": manifest_sha_before,
        "f1_manifest_sha256_after": manifest_sha_after,
        "f1_manifest_unchanged": manifest_sha_before == manifest_sha_after,
        "f2_integrity": verify,
        "f3_dedup": ded,
        "f4_split": five_stats,
        "manifest": {
            "path": str(manifest_out),
            "rows": len(manifest_rows),
            "bytes": manifest_out.stat().st_size,
            "sha256": manifest_sha,
            "columns": list(fields),
        },
        "class_index": [{"class_id": class_id[c], "class_name": c,
                         "unicode": "U+%04X" % ord(c), "train_images": freq[c],
                         "freq_bucket": bucket_of[c], "agent_eligible": elig_of[c]}
                        for c in classes],
        "policy": {
            "delete_images": False,
            "exclusion_log_rows": 0,
            "dedup_action": "only candidates; manual review required",
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (outdir / "jiandu_254_v1_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")

    summary = {
        "version": VERSION,
        "backfill": bstats,
        "integrity": {"total": verify["total"], "per_split": verify["per_split"],
                      "classes": verify["classes"], "zero_overlap": verify["zero_overlap"],
                      "pie": verify["pie_class_counts"]},
        "dedup": ded,
        "split": five_stats["partitions"],
        "ratios": five_stats["ratios"],
        "eligible": five_stats["agent_eligible"]["classes"],
        "manifest": {"path": str(manifest_out), "rows": len(manifest_rows), "sha256": manifest_sha},
        "manifest_unchanged": manifest_sha_before == manifest_sha_after,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[done] 产物目录：{outdir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
