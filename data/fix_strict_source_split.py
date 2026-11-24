#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_000d：把五分区切分的不可拆分原子，从 `(class, source_id)` 收紧为 **纯 source_id**。

背景（exp_000c 的严重缺陷）：
  000c 以 `(class, source_id)` 为原子做 backbone/policy 切分，但同一支简牍通常写着多个字
  （train 里 5,731 支简平均覆盖 6.91 个类），于是同一支简的不同字符被分进了
  train_backbone 与 train_policy（以及 val_model 与 val_agent）——木纹、墨迹、光照、
  书手风格直接泄漏给 Agent 策略与校准集。这是 SCI 一区会直接拒稿的分组泄漏。

修复：
  以纯 `source_id`（train 5,731 / val 727 / test 720）为绝对不可拆原子，同一支简的所有字符
  整支进入同一分区；用「贪心初始化 + 单点翻转局部搜索」逼近 80:20 与 50:50，
  并强制 `train_backbone ∩ train_policy = ∅` 等五分区两两交集为空（断言不通过直接中止）。

不改任何图片：只读 exp_000c 的 58,509 行清单元数据（已含 width/height/sha256/phash）。

用法：
    python data/fix_strict_source_split.py                 # 生成 v1.0(严格版) 清单
    python data/fix_strict_source_split.py --verify-only    # 只校验现有清单是否泄漏
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

IN_DEFAULT = "experiments/exp_000c_jiandu_freeze/jiandu_254_v1_clean_manifest.csv"
OUTDIR_DEFAULT = "experiments/exp_000d_jiandu_strict_split"
SPLITS = ("train", "val", "test")
PARTS = ("train_backbone", "train_policy", "val_model", "val_agent", "test_frozen")
HEAD_MIN, MEDIUM_MIN = 500, 100
SEED = 17
TARGET_POLICY = 0.20
TARGET_AGENT = 0.50
MIN_GROUPS = 2
N_ITERS = 20000
COLUMNS = ("sample_id", "split_orig", "split_5way", "class_id", "class_name", "unicode_codepoint",
           "source_id", "rel_path", "width", "height", "sha256", "phash", "freq_bucket", "agent_eligible")


def q(vals: Sequence[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return float(s[min(len(s) - 1, max(0, int(round(p * (len(s) - 1))))) ])


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return [dict(r) for r in csv.DictReader(fh)]


# --------------------------------------------------------------------------- #
# 纯 source_id 切分
# --------------------------------------------------------------------------- #
def strict_pure_source_split(rows: List[Dict[str, str]], target_ratio: float,
                             seed: int = SEED, min_groups: int = MIN_GROUPS,
                             n_iters: int = N_ITERS) -> Tuple[Dict[str, int], Dict[str, Any]]:
    """rows 必须属于同一个原始 split（train 或 val）。返回 {source_id: 1=minor/0=major}。"""
    rng = random.Random(seed)
    sid_to_cls: Dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        sid_to_cls[r["source_id"]][r["class_id"]] += 1

    cls_imgs: Counter = Counter()
    cls_sids: Counter = Counter()
    for sid, cdict in sid_to_cls.items():
        for cid, cnt in cdict.items():
            cls_imgs[cid] += cnt
            cls_sids[cid] += 1

    total_imgs = sum(cls_imgs.values())
    sids = sorted(sid_to_cls.keys(), key=lambda s: int(s) if s.isdigit() else s)
    # 稀有类优先：含"最少简支撑类"的整简先决策，避免把小类整支丢进 policy 后两侧不足
    order = sorted(sids, key=lambda s: (min(cls_sids[c] for c in sid_to_cls[s]),
                                        -sum(sid_to_cls[s].values()), s))

    pol_imgs = 0
    pol_cls_imgs: Counter = Counter()
    pol_cls_sids: Counter = Counter()

    def cost(p_imgs: int, p_c_imgs: Counter, p_c_sids: Counter) -> float:
        c1 = abs(p_imgs / total_imgs - target_ratio) * 20.0
        c2 = (sum(abs(p_c_imgs[c] / max(cls_imgs[c], 1) - target_ratio) for c in cls_imgs)
              / max(len(cls_imgs), 1) * 10.0)
        c3 = sum(1.0 for c, g in cls_sids.items()
                 if g >= 2 * min_groups and (p_c_sids[c] < min_groups or (g - p_c_sids[c]) < min_groups)) * 5.0
        return c1 + c2 + c3

    assign: Dict[str, int] = {}
    for sid in order:
        cdict = sid_to_cls[sid]
        n_s = sum(cdict.values())
        cur = cost(pol_imgs, pol_cls_imgs, pol_cls_sids)
        for c, k in cdict.items():
            pol_cls_imgs[c] += k
            pol_cls_sids[c] += 1
        add = cost(pol_imgs + n_s, pol_cls_imgs, pol_cls_sids)
        if add < cur:
            assign[sid] = 1
            pol_imgs += n_s
        else:
            assign[sid] = 0
            for c, k in cdict.items():
                pol_cls_imgs[c] -= k
                pol_cls_sids[c] -= 1

    best = cost(pol_imgs, pol_cls_imgs, pol_cls_sids)
    for _ in range(n_iters):
        sid = rng.choice(sids)
        cdict = sid_to_cls[sid]
        delta = 1 if assign[sid] == 0 else -1
        n_s = sum(cdict.values()) * delta
        for c, k in cdict.items():
            pol_cls_imgs[c] += k * delta
            pol_cls_sids[c] += delta
        new = cost(pol_imgs + n_s, pol_cls_imgs, pol_cls_sids)
        if new <= best:
            assign[sid] = 1 - assign[sid]
            pol_imgs += n_s
            best = new
        else:
            for c, k in cdict.items():
                pol_cls_imgs[c] -= k * delta
                pol_cls_sids[c] -= delta

    info = {
        "source_ids": len(sids),
        "images": total_imgs,
        "classes": len(cls_imgs),
        "classes_with_lt_min_groups_slips": sum(1 for v in cls_sids.values() if v < 2 * min_groups),
        "cls_sids_min": min(cls_sids.values()) if cls_sids else 0,
        "cls_sids_p10": q(list(cls_sids.values()), 0.10),
        "cls_sids_median": statistics.median(cls_sids.values()) if cls_sids else 0,
        "final_cost": round(best, 4),
    }
    return assign, info


def assert_disjoint(by_part: Dict[str, set], allow_empty: bool = False) -> Dict[str, int]:
    """五分区两两 source_id 交集必须为 0；否则抛 AssertionError。"""
    names = [p for p in PARTS if (by_part.get(p) or allow_empty)]
    table: Dict[str, int] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter = by_part.get(names[i], set()) & by_part.get(names[j], set())
            table[f"{names[i]}&{names[j]}"] = len(inter)
            assert len(inter) == 0, (
                f"LEAKAGE between {names[i]} & {names[j]}: {len(inter)} shared source_ids!")
    return table


# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="纯 source_id 五分区热修（exp_000d）")
    ap.add_argument("--in", dest="inp", default=IN_DEFAULT)
    ap.add_argument("--outdir", default=OUTDIR_DEFAULT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--iters", type=int, default=N_ITERS)
    ap.add_argument("--verify-only", action="store_true", help="只检查现有清单是否按纯 source_id 交叠")
    args = ap.parse_args(argv)

    src = Path(args.inp)
    if not src.is_file():
        print(f"ERROR: 输入清单不存在：{src}", file=sys.stderr)
        return 2
    rows = read_rows(src)
    if len(rows) != 58509:
        print(f"ERROR: 清单行数 {len(rows)} != 58509", file=sys.stderr)
        return 2

    # 现有（000c）分区交叠体检
    old_by_part: Dict[str, set] = defaultdict(set)
    for r in rows:
        old_by_part[r["split_5way"]].add(r["source_id"])
    old_table = {}
    names = [p for p in PARTS if old_by_part.get(p)]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            old_table[f"{names[i]}&{names[j]}"] = len(old_by_part[names[i]] & old_by_part[names[j]])
    print(f"[check] exp_000c 清单的纯 source_id 两两交叠：{old_table}", file=sys.stderr)

    if args.verify_only:
        print(json.dumps({"old_overlap": old_table}, ensure_ascii=False, indent=2))
        return 0

    # ---- 纯 source_id 切分 ----
    train_rows = [r for r in rows if r["split_orig"] == "train"]
    val_rows = [r for r in rows if r["split_orig"] == "val"]
    test_rows = [r for r in rows if r["split_orig"] == "test"]

    t_assign, t_info = strict_pure_source_split(train_rows, TARGET_POLICY, args.seed, MIN_GROUPS, args.iters)
    v_assign, v_info = strict_pure_source_split(val_rows, TARGET_AGENT, args.seed, 1, args.iters)

    for r in rows:
        sp = r["split_orig"]
        sid = r["source_id"]
        if sp == "train":
            r["split_5way"] = "train_policy" if t_assign[sid] == 1 else "train_backbone"
        elif sp == "val":
            r["split_5way"] = "val_agent" if v_assign[sid] == 1 else "val_model"
        else:
            r["split_5way"] = "test_frozen"

    # ---- H1 断言：五分区纯 source_id 两两零交叠 ----
    by_part: Dict[str, set] = defaultdict(set)
    for r in rows:
        by_part[r["split_5way"]].add(r["source_id"])
    disjoint_table = assert_disjoint(by_part)

    # ---- 统计 ----
    img = Counter(r["split_5way"] for r in rows)
    src = {p: len(by_part.get(p, set())) for p in PARTS}
    train_imgs = sum(1 for r in rows if r["split_orig"] == "train")
    val_imgs = sum(1 for r in rows if r["split_orig"] == "val")

    # 类内 policy 偏差
    train_cls_imgs: Counter = Counter()
    for r in train_rows:
        train_cls_imgs[r["class_id"]] += 1
    pol_cls_imgs: Counter = Counter()
    for r in train_rows:
        if r["split_5way"] == "train_policy":
            pol_cls_imgs[r["class_id"]] += 1
    devs = [abs(pol_cls_imgs[c] / max(train_cls_imgs[c], 1) - TARGET_POLICY) for c in train_cls_imgs]

    # 纯 source_id 粒度的 eligibility：每类在 backbone / policy 各有多少"含该类的整简"
    back_sids: Dict[str, set] = defaultdict(set)
    pol_sids: Dict[str, set] = defaultdict(set)
    for r in train_rows:
        (pol_sids if r["split_5way"] == "train_policy" else back_sids)[r["class_id"]].add(r["source_id"])
    class_ids = sorted({r["class_id"] for r in rows}, key=lambda c: int(c))
    eligible, not_eligible = [], []
    for cid in class_ids:
        b, p = len(back_sids[cid]), len(pol_sids[cid])
        (eligible if (b >= MIN_GROUPS and p >= MIN_GROUPS) else not_eligible).append(cid)

    # 桶
    def bucket(n: int) -> str:
        return "Head" if n >= HEAD_MIN else ("Medium" if n >= MEDIUM_MIN else "Tail")

    cls_meta = {}
    for r in rows:
        cls_meta[r["class_id"]] = (r["class_name"], r["unicode_codepoint"])
    bucket_of = {cid: bucket(train_cls_imgs[cid]) for cid in class_ids}
    bucket_stats = {}
    for b in ("Head", "Medium", "Tail"):
        cids = [c for c in class_ids if bucket_of[c] == b]
        el = [c for c in cids if c in set(eligible)]
        bucket_stats[b] = {
            "classes": len(cids),
            "agent_eligible_classes": len(el),
            "class_coverage": round(len(el) / max(len(cids), 1), 4),
            "train_images": sum(train_cls_imgs[c] for c in cids),
            "train_image_share": round(sum(train_cls_imgs[c] for c in cids) / max(train_imgs, 1), 4),
        }

    # val 侧类别覆盖（val_model / val_agent 各覆盖多少类）
    val_cls_model = {r["class_id"] for r in val_rows if r["split_5way"] == "val_model"}
    val_cls_agent = {r["class_id"] for r in val_rows if r["split_5way"] == "val_agent"}

    # ---- 回填 agent_eligible / freq_bucket 列 ----
    elig_set = set(eligible)
    for r in rows:
        r["agent_eligible"] = 1 if r["class_id"] in elig_set else 0
        r["freq_bucket"] = bucket_of[r["class_id"]]

    rows.sort(key=lambda r: (int(r["class_id"]), r["split_orig"], r["rel_path"]))

    # ---- 确定性写出 ----
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(COLUMNS), lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in COLUMNS})
    plain_bytes = buf.getvalue().encode("utf-8")
    plain_sha = sha256_bytes(plain_bytes)

    gz_path = outdir / "jiandu_254_v1_clean_manifest.csv.gz"
    with gz_path.open("wb") as raw:
        # mtime=0 + filename="" → 跨机字节级一致
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as gz:
            gz.write(plain_bytes)
    gz_sha = sha256_file(gz_path)

    # 自检：解压后必须与写入内存字节完全一致
    with gzip.open(gz_path, "rb") as fh:
        back = fh.read()
    assert sha256_bytes(back) == plain_sha, "解压后 SHA256 与写入不一致"

    # 逐类明细（可复现实验用，轻量 CSV）
    class_rows = [{
        "class_id": int(cid),
        "class_name": cls_meta[cid][0],
        "unicode_codepoint": cls_meta[cid][1],
        "train_images": train_cls_imgs[cid],
        "train_slips_total": len(back_sids[cid] | pol_sids[cid]),
        "backbone_slips": len(back_sids[cid]),
        "policy_slips": len(pol_sids[cid]),
        "freq_bucket": bucket_of[cid],
        "agent_eligible": 1 if cid in elig_set else 0,
    } for cid in class_ids]
    with (outdir / "jiandu_254_v1_class_stats.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        cw = csv.DictWriter(fh, fieldnames=list(class_rows[0].keys()), lineterminator="\n")
        cw.writeheader()
        cw.writerows(class_rows)

    meta = {
        "version": "jiandu-254-v1.0-strict",
        "supersedes": "exp_000c_jiandu_freeze/jiandu_254_v1_clean_manifest.csv",
        "generated_at": __import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
        "seed": args.seed,
        "iters": args.iters,
        "fix": "五分区原子由 (class, source_id) 收紧为纯 source_id",
        "h1_source_ids": {
            "train_total": src["train_backbone"] + src["train_policy"],
            "train_backbone": src["train_backbone"],
            "train_policy": src["train_policy"],
            "val_total": src["val_model"] + src["val_agent"],
            "val_model": src["val_model"],
            "val_agent": src["val_agent"],
            "test_frozen": src["test_frozen"],
            "pairwise_overlap": disjoint_table,
            "assert_passed": True,
        },
        "h2_ratios": {
            "train_policy_image_ratio": round(img["train_policy"] / max(train_imgs, 1), 4),
            "train_policy_target": TARGET_POLICY,
            "val_agent_image_ratio": round(img["val_agent"] / max(val_imgs, 1), 4),
            "val_agent_target": TARGET_AGENT,
            "per_class_policy_dev_mean": round(statistics.fmean(devs), 4) if devs else None,
            "per_class_policy_dev_p90": round(q(devs, 0.90), 4) if devs else None,
        },
        "h3_eligibility": {
            "classes": len(class_ids),
            "agent_eligible": len(eligible),
            "ratio": round(len(eligible) / max(len(class_ids), 1), 4),
            "not_eligible": [{"class_id": int(c), "class_name": cls_meta[c][0],
                              "backbone_slips": len(back_sids[c]),
                              "policy_slips": len(pol_sids[c])} for c in not_eligible],
            "by_bucket": bucket_stats,
            "val_model_classes": len(val_cls_model),
            "val_agent_classes": len(val_cls_agent),
            "val_classes_total": len({r["class_id"] for r in val_rows}),
        },
        "counts": {
            "images": {p: img[p] for p in PARTS},
            "source_ids": src,
            "train_images": train_imgs,
            "val_images": val_imgs,
            "test_images": len(test_rows),
            "rows": len(rows),
        },
        "train_split_info": t_info,
        "val_split_info": v_info,
        "old_000c_pairwise_overlap": old_table,
        "artifacts": {
            "gz": {"path": str(gz_path), "bytes": gz_path.stat().st_size, "sha256": gz_sha},
            "csv_sha256": plain_sha,
            "csv_bytes": len(plain_bytes),
        },
        "policy": {"delete_images": False, "images_touched": 0},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (outdir / "jiandu_254_v1_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
    (outdir / "jiandu_254_v1_clean_manifest.csv.gz.sha256").write_text(
        f"{gz_sha}  jiandu_254_v1_clean_manifest.csv.gz\n", encoding="utf-8", newline="\n")

    summary = {
        "h1": meta["h1_source_ids"],
        "h2": meta["h2_ratios"],
        "h3": {k: meta["h3_eligibility"][k] for k in
               ("classes", "agent_eligible", "ratio", "val_model_classes", "val_agent_classes", "val_classes_total")},
        "not_eligible_count": len(not_eligible),
        "counts": meta["counts"]["images"],
        "gz_bytes": meta["artifacts"]["gz"]["bytes"],
        "gz_sha256": gz_sha,
        "csv_sha256": plain_sha,
        "old_overlap": old_table,
        "elapsed_sec": meta["elapsed_sec"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[done] 产物：{outdir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
