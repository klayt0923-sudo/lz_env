#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_000d v2：纯 source_id + 简长分层均衡的五分区冻结（热修版）。

v1 的问题（commit 6b7cbe8）：
  虽然已把原子从 `(class, source_id)` 收紧为纯 `source_id`，但初始化是"按简字数降序贪心"，
  导致策略集/校准集被大简占满：train_policy 678 支简（11.83% 简数）就吃了 20% 图像，
  简均 13.71 字；val_agent 217 支简（29.85%）吃 50%，简均 14.08 字。
  古简的"多字长简 vs 少字残简"在保存状态、背景噪声、书写风格上系统性不同 → 协变量偏移。

v2 的做法：
  1. 按简内字符数排序后切成 5 个等量桶（分层），桶内随机抽 target_ratio 的简为 minor 侧
     —— 初始化即锁死简数占比与简长分布；
  2. 局部优化 70% 用"同桶内 1-to-1 交换"（简数与简长分布恒定），30% 用单点翻转微调，
     目标函数同时惩罚：图像占比偏差、简数占比偏差、类内图像占比偏差(mean+max)、
     AgentEligible 违规、val 侧类别覆盖缺口；
  3. 结束后强制断言：五分区纯 source_id 两两交集为空、图像/简数占比在容差内、
     AgentEligible==254、val_model/val_agent 各覆盖 254 类；任一不满足直接抛 AssertionError。

只读：输入为 exp_000d 上一版冻结清单（58,509 行，含 width/height/sha256/phash），
不打开、不写入 Jiandu_Core_254 任何文件。

用法：
    python data/fix_strict_source_split.py                 # 重新均衡并覆盖 exp_000d 产物
    python data/fix_strict_source_split.py --verify-only    # 只检查现有清单的纯 source_id 交叠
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
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

IN_DEFAULT = "experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz"
OUTDIR_DEFAULT = "experiments/exp_000d_jiandu_strict_split"
PARTS = ("train_backbone", "train_policy", "val_model", "val_agent", "test_frozen")
HEAD_MIN, MEDIUM_MIN = 500, 100
SEED = 17
TARGET_POLICY = 0.20
TARGET_AGENT = 0.50
MIN_GROUPS = 2
N_ITERS = 60000
N_BINS = 5
COLUMNS = ("sample_id", "split_orig", "split_5way", "class_id", "class_name", "unicode_codepoint",
           "source_id", "rel_path", "width", "height", "sha256", "phash", "freq_bucket", "agent_eligible")
# 硬断言容差（SPEC §1）
TOL_POLICY_IMG, TOL_POLICY_SLIP = 0.005, 0.015
TOL_AGENT_IMG, TOL_AGENT_SLIP = 0.010, 0.025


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
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as fh:
            return [dict(r) for r in csv.DictReader(fh)]
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return [dict(r) for r in csv.DictReader(fh)]


# --------------------------------------------------------------------------- #
# v2：简长分层均衡的纯 source_id 切分
# --------------------------------------------------------------------------- #
def balanced_pure_source_split(rows: List[Dict[str, str]], target_ratio: float,
                               seed: int = SEED, min_groups: int = MIN_GROUPS,
                               require_full_cov: bool = False,
                               n_iters: int = N_ITERS) -> Tuple[Dict[str, int], Dict[str, Any]]:
    """返回 {source_id: 1=minor/0=major}。同一 source_id 的全部字符永远同侧。"""
    import numpy as np

    rng = random.Random(seed)
    sid_to_cls: Dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        sid_to_cls[r["source_id"]][r["class_id"]] += 1

    class_ids = sorted({c for cd in sid_to_cls.values() for c in cd}, key=lambda c: int(c))
    cidx = {c: i for i, c in enumerate(class_ids)}
    n_cls = len(class_ids)
    sid_items: Dict[str, List[Tuple[int, int]]] = {
        s: [(cidx[c], k) for c, k in cd.items()] for s, cd in sid_to_cls.items()
    }
    sid_sizes = {s: sum(k for _i, k in items) for s, items in sid_items.items()}
    sids = sorted(sid_items, key=lambda s: (int(s) if s.isdigit() else s))

    cls_imgs = np.zeros(n_cls, dtype=np.float64)
    cls_sids = np.zeros(n_cls, dtype=np.float64)
    for s, items in sid_items.items():
        for i, k in items:
            cls_imgs[i] += k
            cls_sids[i] += 1

    total_imgs = float(cls_imgs.sum()) or 1.0
    total_sids = len(sids)

    # 1) 简长 5 桶分层随机初始化
    by_len = sorted(sids, key=lambda s: (sid_sizes[s], int(s) if s.isdigit() else s))
    bins: List[List[str]] = []
    for i in range(N_BINS):
        bins.append(by_len[i * total_sids // N_BINS:(i + 1) * total_sids // N_BINS])

    assign: Dict[str, int] = {}
    for b in bins:
        shuf = list(b)
        rng.shuffle(shuf)
        k_minor = round(len(shuf) * target_ratio)
        for idx, s in enumerate(shuf):
            assign[s] = 1 if idx < k_minor else 0

    pol_c_imgs = np.zeros(n_cls, dtype=np.float64)
    pol_c_sids = np.zeros(n_cls, dtype=np.float64)
    pol_imgs = 0.0
    pol_sids = 0
    for s in sids:
        if assign[s] == 1:
            pol_imgs += sid_sizes[s]
            pol_sids += 1
            for i, k in sid_items[s]:
                pol_c_imgs[i] += k
                pol_c_sids[i] += 1

    elig_mask = cls_sids >= 2 * min_groups
    cov_mask = cls_sids >= 2

    def cost() -> float:
        c_img = abs(pol_imgs / total_imgs - target_ratio) * 40.0
        c_slip = abs(pol_sids / total_sids - target_ratio) * 40.0
        dev = np.abs(pol_c_imgs / np.maximum(cls_imgs, 1.0) - target_ratio)
        c_cls = float(dev.mean()) * 20.0 + float(dev.max()) * 4.0
        viol = np.sum(elig_mask & ((pol_c_sids < min_groups) | ((cls_sids - pol_c_sids) < min_groups)))
        c_elig = float(viol) * 30.0
        c_cov = 0.0
        if require_full_cov:
            gap = np.sum(cov_mask & ((pol_c_sids < 1) | ((cls_sids - pol_c_sids) < 1)))
            c_cov = float(gap) * 50.0
        return c_img + c_slip + c_cls + c_elig + c_cov

    best = cost()

    def sample(b: List[str], want_minor: bool) -> Optional[str]:
        for _ in range(40):
            s = b[rng.randrange(len(b))]
            if (assign[s] == 1) == want_minor:
                return s
        return None

    # 2) 70% 同桶 1-to-1 交换 + 30% 单点翻转
    for _ in range(n_iters):
        if rng.random() < 0.70:
            b = bins[rng.randrange(N_BINS)]
            s0 = sample(b, False)   # 从 major 移入 minor
            s1 = sample(b, True)    # 从 minor 移回 major
            if s0 is None or s1 is None:
                continue
            d_imgs = sid_sizes[s0] - sid_sizes[s1]
            pol_imgs += d_imgs
            for i, k in sid_items[s0]:
                pol_c_imgs[i] += k
                pol_c_sids[i] += 1
            for i, k in sid_items[s1]:
                pol_c_imgs[i] -= k
                pol_c_sids[i] -= 1
            new = cost()
            if new <= best:
                assign[s0], assign[s1] = 1, 0
                best = new
            else:
                pol_imgs -= d_imgs
                for i, k in sid_items[s0]:
                    pol_c_imgs[i] -= k
                    pol_c_sids[i] -= 1
                for i, k in sid_items[s1]:
                    pol_c_imgs[i] += k
                    pol_c_sids[i] += 1
        else:
            s = sids[rng.randrange(total_sids)]
            delta = 1 if assign[s] == 0 else -1
            pol_imgs += sid_sizes[s] * delta
            pol_sids += delta
            for i, k in sid_items[s]:
                pol_c_imgs[i] += k * delta
                pol_c_sids[i] += delta
            new = cost()
            if new <= best:
                assign[s] = 1 - assign[s]
                best = new
            else:
                pol_imgs -= sid_sizes[s] * delta
                pol_sids -= delta
                for i, k in sid_items[s]:
                    pol_c_imgs[i] -= k * delta
                    pol_c_sids[i] -= delta

    dev = np.abs(pol_c_imgs / np.maximum(cls_imgs, 1.0) - target_ratio)
    info = {
        "source_ids": total_sids,
        "images": int(total_imgs),
        "classes": n_cls,
        "policy_sids": int(sum(assign.values())),
        "policy_images": int(pol_imgs),
        "policy_slip_ratio": round(sum(assign.values()) / total_sids, 4),
        "policy_image_ratio": round(pol_imgs / total_imgs, 4),
        "class_dev_mean": round(float(dev.mean()), 4),
        "class_dev_p90": round(q([float(x) for x in dev], 0.90), 4),
        "class_dev_max": round(float(dev.max()), 4),
        "final_cost": round(best, 4),
        "bins": [len(b) for b in bins],
        "sid_min": min(sid_sizes.values()),
        "sid_median": statistics.median(sid_sizes.values()),
        "sid_max": max(sid_sizes.values()),
    }
    return assign, info


def check_pairwise(by_part: Dict[str, set]) -> Dict[str, int]:
    table: Dict[str, int] = {}
    names = [p for p in PARTS if by_part.get(p)]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter = by_part.get(names[i], set()) & by_part.get(names[j], set())
            table[f"{names[i]}&{names[j]}"] = len(inter)
    return table


# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="纯 source_id + 简长均衡的五分区冻结（exp_000d v2）")
    ap.add_argument("--in", dest="inp", default=IN_DEFAULT)
    ap.add_argument("--outdir", default=OUTDIR_DEFAULT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--iters", type=int, default=N_ITERS)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args(argv)

    src = Path(args.inp)
    if not src.is_file():
        print(f"ERROR: 输入清单不存在：{src}", file=sys.stderr)
        return 2
    rows = read_rows(src)
    if len(rows) != 58509:
        print(f"ERROR: 清单行数 {len(rows)} != 58509", file=sys.stderr)
        return 2

    # 现有（v1 strict）纯 source_id 交叠体检
    cur_by_part: Dict[str, set] = defaultdict(set)
    for r in rows:
        cur_by_part[r["split_5way"]].add(r["source_id"])
    prev_table = check_pairwise(cur_by_part)
    print(f"[check] 输入清单的纯 source_id 两两交叠：{prev_table}", file=sys.stderr)
    if args.verify_only:
        print(json.dumps({"input_pairwise_overlap": prev_table}, ensure_ascii=False, indent=2))
        return 0

    train_rows = [r for r in rows if r["split_orig"] == "train"]
    val_rows = [r for r in rows if r["split_orig"] == "val"]

    t_assign, t_info = balanced_pure_source_split(train_rows, TARGET_POLICY, args.seed,
                                                  MIN_GROUPS, require_full_cov=False,
                                                  n_iters=args.iters)
    v_assign, v_info = balanced_pure_source_split(val_rows, TARGET_AGENT, args.seed,
                                                  1, require_full_cov=True,
                                                  n_iters=args.iters)

    for r in rows:
        sp, sid = r["split_orig"], r["source_id"]
        if sp == "train":
            r["split_5way"] = "train_policy" if t_assign[sid] == 1 else "train_backbone"
        elif sp == "val":
            r["split_5way"] = "val_agent" if v_assign[sid] == 1 else "val_model"
        else:
            r["split_5way"] = "test_frozen"

    # ---- 硬断言 1：五分区纯 source_id 两两零交叠 ----
    by_part: Dict[str, set] = defaultdict(set)
    for r in rows:
        by_part[r["split_5way"]].add(r["source_id"])
    pairwise = check_pairwise(by_part)
    bad = {k: v for k, v in pairwise.items() if v != 0}
    assert not bad, f"LEAKAGE between partitions: {bad}"

    img = Counter(r["split_5way"] for r in rows)
    sids = {p: len(by_part.get(p, set())) for p in PARTS}
    train_imgs = sum(1 for r in rows if r["split_orig"] == "train")
    val_imgs = sum(1 for r in rows if r["split_orig"] == "val")
    train_sids_total = sids["train_backbone"] + sids["train_policy"]
    val_sids_total = sids["val_model"] + sids["val_agent"]

    pol_img_ratio = img["train_policy"] / max(train_imgs, 1)
    pol_slip_ratio = sids["train_policy"] / max(train_sids_total, 1)
    ag_img_ratio = img["val_agent"] / max(val_imgs, 1)
    ag_slip_ratio = sids["val_agent"] / max(val_sids_total, 1)

    # ---- 硬断言 2/3：图像与简数双占比容差 ----
    assert abs(pol_img_ratio - TARGET_POLICY) <= TOL_POLICY_IMG, \
        f"train_policy 图像占比 {pol_img_ratio:.4f} 超出 {TARGET_POLICY}±{TOL_POLICY_IMG}"
    assert abs(pol_slip_ratio - TARGET_POLICY) <= TOL_POLICY_SLIP, \
        f"train_policy 简数占比 {pol_slip_ratio:.4f} 超出 {TARGET_POLICY}±{TOL_POLICY_SLIP}"
    assert abs(ag_img_ratio - TARGET_AGENT) <= TOL_AGENT_IMG, \
        f"val_agent 图像占比 {ag_img_ratio:.4f} 超出 {TARGET_AGENT}±{TOL_AGENT_IMG}"
    assert abs(ag_slip_ratio - TARGET_AGENT) <= TOL_AGENT_SLIP, \
        f"val_agent 简数占比 {ag_slip_ratio:.4f} 超出 {TARGET_AGENT}±{TOL_AGENT_SLIP}"

    # 简均字数与中位简长
    sizes_by_sid: Dict[str, int] = defaultdict(int)
    for r in train_rows + val_rows:
        sizes_by_sid[r["source_id"]] += 1
    per_part_sizes: Dict[str, List[int]] = defaultdict(list)
    seen_sid: Dict[str, str] = {}
    for r in rows:
        seen_sid[r["source_id"]] = r["split_5way"]
    for sid, n in sizes_by_sid.items():
        per_part_sizes[seen_sid[sid]].append(n)
    size_stats = {
        p: {
            "slips": len(per_part_sizes[p]),
            "images": sum(per_part_sizes[p]),
            "img_per_slip_mean": round(sum(per_part_sizes[p]) / max(len(per_part_sizes[p]), 1), 3),
            "img_per_slip_median": statistics.median(per_part_sizes[p]) if per_part_sizes[p] else 0,
        } for p in PARTS if per_part_sizes[p]
    }

    # 类内偏差
    train_cls_imgs: Counter = Counter()
    for r in train_rows:
        train_cls_imgs[r["class_id"]] += 1
    pol_cls_imgs: Counter = Counter()
    for r in train_rows:
        if r["split_5way"] == "train_policy":
            pol_cls_imgs[r["class_id"]] += 1
    devs = [abs(pol_cls_imgs[c] / max(train_cls_imgs[c], 1) - TARGET_POLICY) for c in train_cls_imgs]

    # 纯简粒度 eligibility
    back_sids: Dict[str, set] = defaultdict(set)
    pol_sids: Dict[str, set] = defaultdict(set)
    for r in train_rows:
        (pol_sids if r["split_5way"] == "train_policy" else back_sids)[r["class_id"]].add(r["source_id"])
    class_ids = sorted({r["class_id"] for r in rows}, key=lambda c: int(c))
    eligible = [c for c in class_ids if len(back_sids[c]) >= MIN_GROUPS and len(pol_sids[c]) >= MIN_GROUPS]
    not_eligible = [c for c in class_ids if c not in set(eligible)]

    # ---- 硬断言 4：eligibility 与 val 覆盖 ----
    val_cls_model = {r["class_id"] for r in val_rows if r["split_5way"] == "val_model"}
    val_cls_agent = {r["class_id"] for r in val_rows if r["split_5way"] == "val_agent"}
    assert len(eligible) == 254, f"AgentEligible {len(eligible)} != 254"
    assert len(val_cls_model) == 254, f"val_model 覆盖 {len(val_cls_model)} != 254"
    assert len(val_cls_agent) == 254, f"val_agent 覆盖 {len(val_cls_agent)} != 254"

    def bucket(n: int) -> str:
        return "Head" if n >= HEAD_MIN else ("Medium" if n >= MEDIUM_MIN else "Tail")

    cls_meta = {r["class_id"]: (r["class_name"], r["unicode_codepoint"]) for r in rows}
    bucket_of = {c: bucket(train_cls_imgs[c]) for c in class_ids}
    bucket_stats = {}
    elig_set = set(eligible)
    for b in ("Head", "Medium", "Tail"):
        cids = [c for c in class_ids if bucket_of[c] == b]
        el = [c for c in cids if c in elig_set]
        bucket_stats[b] = {
            "classes": len(cids),
            "agent_eligible_classes": len(el),
            "class_coverage": round(len(el) / max(len(cids), 1), 4),
            "train_images": sum(train_cls_imgs[c] for c in cids),
            "train_image_share": round(sum(train_cls_imgs[c] for c in cids) / max(train_imgs, 1), 4),
        }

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
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as gz:
            gz.write(plain_bytes)
    gz_sha = sha256_file(gz_path)
    with gzip.open(gz_path, "rb") as fh:
        assert sha256_bytes(fh.read()) == plain_sha, "解压后 SHA256 与写入不一致"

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
        "version": "jiandu-254-v1.0-strict-balanced",
        "supersedes": "exp_000c_jiandu_freeze/jiandu_254_v1_clean_manifest.csv (leaky, removed)",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "seed": args.seed,
        "iters": args.iters,
        "method": "纯 source_id 原子 + 简长 5 桶分层初始化 + 同桶交换/单点翻转局部优化",
        "b1_source_ids": {
            "train_total": train_sids_total,
            "train_backbone": sids["train_backbone"],
            "train_policy": sids["train_policy"],
            "val_total": val_sids_total,
            "val_model": sids["val_model"],
            "val_agent": sids["val_agent"],
            "test_frozen": sids["test_frozen"],
            "pairwise_overlap": pairwise,
            "assert_passed": True,
        },
        "b2_balance": {
            "train_policy_image_ratio": round(pol_img_ratio, 4),
            "train_policy_slip_ratio": round(pol_slip_ratio, 4),
            "train_policy_target": TARGET_POLICY,
            "val_agent_image_ratio": round(ag_img_ratio, 4),
            "val_agent_slip_ratio": round(ag_slip_ratio, 4),
            "val_agent_target": TARGET_AGENT,
            "tolerance": {"policy_img": TOL_POLICY_IMG, "policy_slip": TOL_POLICY_SLIP,
                          "agent_img": TOL_AGENT_IMG, "agent_slip": TOL_AGENT_SLIP},
            "per_partition_size_stats": size_stats,
            "per_class_policy_dev_mean": round(statistics.fmean(devs), 4) if devs else None,
            "per_class_policy_dev_p90": round(q(devs, 0.90), 4) if devs else None,
            "per_class_policy_dev_max": round(max(devs), 4) if devs else None,
            "v1_reference": {"dev_mean": 0.0936, "dev_p90": 0.2328,
                             "policy_sids": 678, "val_agent_sids": 217},
        },
        "b3_eligibility": {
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
            "source_ids": sids,
            "train_images": train_imgs,
            "val_images": val_imgs,
            "test_images": img["test_frozen"],
            "rows": len(rows),
        },
        "split_diag_train": t_info,
        "split_diag_val": v_info,
        "input_pairwise_overlap": prev_table,
        "artifacts": {
            "gz": {"path": str(gz_path), "bytes": gz_path.stat().st_size, "sha256": gz_sha},
            "csv_sha256_authoritative": plain_sha,
            "csv_bytes": len(plain_bytes),
            "note": "跨平台权威校验和 = 解压态 csv_sha256_authoritative；"
                    "压缩态 gz.sha256 仅在同 zlib 版本下可比",
        },
        "policy": {"delete_images": False, "images_touched": 0},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (outdir / "jiandu_254_v1_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
    (outdir / "jiandu_254_v1_clean_manifest.csv.gz.sha256").write_text(
        f"{gz_sha}  jiandu_254_v1_clean_manifest.csv.gz\n", encoding="utf-8", newline="\n")

    summary = {
        "b1": meta["b1_source_ids"],
        "b2": {k: meta["b2_balance"][k] for k in
               ("train_policy_image_ratio", "train_policy_slip_ratio",
                "val_agent_image_ratio", "val_agent_slip_ratio",
                "per_class_policy_dev_mean", "per_class_policy_dev_p90",
                "per_class_policy_dev_max")},
        "size_stats": size_stats,
        "b3": {k: meta["b3_eligibility"][k] for k in
               ("agent_eligible", "ratio", "val_model_classes", "val_agent_classes")},
        "counts": meta["counts"]["images"],
        "gz_bytes": meta["artifacts"]["gz"]["bytes"],
        "gz_sha256": gz_sha,
        "csv_sha256_authoritative": plain_sha,
        "elapsed_sec": meta["elapsed_sec"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[done] 产物：{outdir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
