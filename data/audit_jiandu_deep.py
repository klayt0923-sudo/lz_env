#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_000b Phase A-2：Jiandu_Core_254 深度只读审计（P0-1/P0-2/P0-3 + Level 1-2 去重）。

四项任务（对应 SPEC §4 的 T1–T4）：
  T1 缺失溯源：manifest 58,509 行 → 磁盘 58,209 张，逐条定位 300 张缺失，按 split/类别/
     source_id 聚类，标出 test 缺失率 >10% 或 actual_test==0 的高危类别，并检查源文件是否仍在。
  T2 筛选漏斗：解析 reports/ 下 7 个元数据文件，还原「原始类别/图像 → 254 类 → 58,509 →
     58,209」的每一级数字与规则；原始元数据没记载的环节如实标 missing_in_metadata。
  T3 Group 粒度：按 source_id 统计 G_c，并演练五分区（train_backbone/train_policy 80:20、
     val_model/val_agent 50:50，严格零 source_id 交叠）的贪心+局部交换切分，输出 AgentEligible
     与 Head/Medium/Tail 覆盖率。仅出 preview，不冻结最终 clean_manifest.csv。
  T4 去重 Level 1-2：SHA256 精确重复、pHash==0 全量、跨 split pHash<=2 候选，导出 CSV 与拼图
     审核图；**绝不自动删图**，也绝不使用 pHash<=6 做全库删除。

约束：源目录只读；所有产物写入 --outdir（默认 experiments/exp_000b_jiandu_deep_audit）。

用法：
    python data/audit_jiandu_deep.py                     # 全量（含 5.8 万张哈希，约 2–4 分钟）
    python data/audit_jiandu_deep.py --skip-hash         # 跳过哈希，只跑 T1–T3（秒级）
    python data/audit_jiandu_deep.py --workers 12        # 提高哈希并发
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")
HEAD_MIN = 500
MEDIUM_MIN = 100
NAME_PAT = re.compile(r"^(?P<sid>\d+)_(?P<idx>\d+)$")

_DCT32 = None


def _dct(n: int = 32):
    global _DCT32
    if _DCT32 is None:
        import numpy as np

        k = np.arange(n).reshape(-1, 1)
        x = np.arange(n).reshape(1, -1)
        m = np.cos(np.pi * (2 * x + 1) * k / (2.0 * n)) * np.sqrt(2.0 / n)
        m[0, :] = m[0, :] / np.sqrt(2.0)
        _DCT32 = m
    return _DCT32


def _phash(path: Path) -> str:
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        small = im.convert("L").resize((32, 32), 1)
        arr = np.asarray(small, dtype=np.float64)
    d = _dct(32)
    coeff = d @ arr @ d.T
    block = coeff[:8, :8].flatten()[1:]
    med = float(np.median(block))
    val = 0
    for b in (block > med):
        val = (val << 1) | int(b)
    return f"{val:016x}"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ham(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def q(vals: Sequence[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    i = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
    return float(s[i])


def write_csv(path: Path, rows: List[Dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields))
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return None


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return [dict(r) for r in csv.DictReader(fh)]


# =========================================================================== #
# T2：筛选漏斗
# =========================================================================== #
def build_funnel(root: Path) -> Dict[str, Any]:
    rep = root / "reports"
    ds = read_json(rep / "dataset_summary.json") or {}
    bs = read_json(rep / "build_summary.json") or {}
    audit_rows = read_csv(rep / "all_class_audit.csv")
    core_rows = read_csv(rep / "core_class_stats.csv")
    mapping_rows = read_csv(rep / "class_mapping.csv")
    sel_lines = [ln.rstrip("\n") for ln in (rep / "selected_classes.txt").open(encoding="utf-8-sig")] \
        if (rep / "selected_classes.txt").is_file() else []

    def num(r: Dict[str, str], k: str) -> int:
        try:
            return int(float(r.get(k, 0) or 0))
        except ValueError:
            return 0

    raw_classes = len(audit_rows)
    raw_images = sum(num(r, "total_images") for r in audit_rows)
    raw_train = sum(num(r, "train_images") for r in audit_rows)
    raw_val = sum(num(r, "val_images") for r in audit_rows)
    raw_test = sum(num(r, "test_images") for r in audit_rows)

    # 逐条规则的可复现计数（从 all_class_audit.csv 的明细列重算，而不是只信 summary）
    rule_img = {"train": ds.get("selection_rule", {}).get("minimum_images", {}).get("train", 20),
                "val": ds.get("selection_rule", {}).get("minimum_images", {}).get("val", 5),
                "test": ds.get("selection_rule", {}).get("minimum_images", {}).get("test", 5)}
    rule_src = {"train": ds.get("selection_rule", {}).get("minimum_sources", {}).get("train", 10),
                "val": ds.get("selection_rule", {}).get("minimum_sources", {}).get("val", 3),
                "test": ds.get("selection_rule", {}).get("minimum_sources", {}).get("test", 3)}

    def pass_img(r: Dict[str, str]) -> bool:
        return all(num(r, f"{s}_images") >= rule_img[s] for s in SPLITS)

    def pass_src(r: Dict[str, str]) -> bool:
        return all(num(r, f"{s}_sources") >= rule_src[s] for s in SPLITS)

    passed_img = [r for r in audit_rows if pass_img(r)]
    passed_both = [r for r in passed_img if pass_src(r)]
    passes_flag = [r for r in audit_rows if str(r.get("passes_core_rule", "")).lower() == "true"]

    selected_images_recomputed = sum(num(r, "total_images") for r in passed_both)
    manifest_rows = len(read_csv(rep / "split_manifest.csv")) if (rep / "split_manifest.csv").is_file() else 0
    disk = {s: 0 for s in SPLITS}
    for s in SPLITS:
        d = root / s
        if d.is_dir():
            disk[s] = sum(1 for cls in d.iterdir() if cls.is_dir()
                          for f in cls.iterdir() if f.suffix.lower() in IMG_EXTS)

    funnel = {
        "step_0_source_metadata": {
            "source_root": ds.get("source_root"),
            "raw_classes": raw_classes,
            "raw_images_total": raw_images,
            "raw_images_by_split": {"train": raw_train, "val": raw_val, "test": raw_test},
            "note": "reports/all_class_audit.csv 逐行求和，覆盖全部 1964 个候选类别",
        },
        "step_1_usable_labels": {
            "rule": "目录名必须是单个 Unicode 汉字（literal_single_unicode_letter_folder=true）",
            "classes_passed": sum(1 for r in audit_rows if str(r.get("valid_unicode_label", "")).lower() == "true"),
            "excluded_unknown_box": sum(1 for r in audit_rows if "□" in r.get("class_folder", "")),
        },
        "step_2_min_images": {
            "rule": f"train>={rule_img['train']} / val>={rule_img['val']} / test>={rule_img['test']} 张",
            "classes_passed": len(passed_img),
            "images_in_passed_classes": sum(num(r, "total_images") for r in passed_img),
        },
        "step_3_min_sources": {
            "rule": f"train>={rule_src['train']} / val>={rule_src['val']} / test>={rule_src['test']} 个独立整简",
            "classes_passed_after_step2": len(passed_both),
            "images_after_step3": selected_images_recomputed,
        },
        "step_4_selected": {
            "selected_classes_summary_json": ds.get("selected_classes"),
            "selected_classes_flag_count": len(passes_flag),
            "selected_classes_txt_lines": len([ln for ln in sel_lines if ln.strip()]),
            "class_mapping_rows": len(mapping_rows),
            "core_class_stats_rows": len(core_rows),
            "images_from_summary_json": (ds.get("selected_images") or {}).get("total"),
            "images_by_split_from_summary": (ds.get("selected_images") or {}),
        },
        "step_5_manifest": {
            "manifest_rows": manifest_rows,
            "expected_equals_step4": manifest_rows == (ds.get("selected_images") or {}).get("total"),
        },
        "step_6_disk": {
            "disk_images": disk,
            "disk_total": sum(disk.values()),
            "manifest_minus_disk": {s: (bs.get("transfer_counts", {}).get(f"{s}_files", 0) or 0) - disk[s]
                                    for s in SPLITS} if bs else {},
            "total_gap": manifest_rows - sum(disk.values()),
        },
        "documented_rules": {
            "excluded_codepoints": ds.get("selection_rule", {}).get("excluded_codepoints"),
            "expected_classes": ds.get("selection_rule", {}).get("expected_classes"),
            "source_overlap_declared": ds.get("global_source_overlap"),
            "verification_passed": (bs.get("verification") or {}).get("verification_passed"),
        },
        "missing_in_metadata": [
            "99,852 这个数字在 reports/ 的任何文件中都没有出现（最大总数是 81,446）——"
            "若论文要引用 99,852 必须追溯到 DeepJiandu 原始发布说明，否则以 81,446 为准",
            "reports/ 未记录 81,446 → 66,496/7,723/7,227（按 split 的分层前数字）的划分随机种子与脚本",
            "reports/ 未记录 58,509 → 58,209（磁盘实际）这 300 张为何丢失的任何日志",
            "reports/ 未记录 254 类之外被排除的 1,710 类各自的剔除原因明细（只给了聚合规则）",
        ],
    }
    return funnel


# =========================================================================== #
# T1：缺失溯源
# =========================================================================== #
def audit_missing(root: Path) -> Dict[str, Any]:
    man = read_csv(root / "reports" / "split_manifest.csv")
    missing: List[Dict[str, Any]] = []
    present = {s: [] for s in SPLITS}
    manifest_test = Counter()
    actual_test = Counter()
    manifest_counts = {s: Counter() for s in SPLITS}
    actual_counts = {s: Counter() for s in SPLITS}
    missing_test_sources: Dict[str, set] = defaultdict(set)

    for r in man:
        split = (r.get("split") or "").strip()
        cls = (r.get("class_name") or "").strip()
        sid = (r.get("source_id") or "").strip()
        fname = (r.get("filename") or "").strip()
        if not split or not cls:
            continue
        manifest_counts.setdefault(split, Counter())[cls] += 1
        if split == "test":
            manifest_test[cls] += 1
        disk = root / split / cls / fname
        if disk.is_file():
            present.setdefault(split, []).append((cls, sid, fname))
            actual_counts.setdefault(split, Counter())[cls] += 1
            if split == "test":
                actual_test[cls] += 1
        else:
            src = Path(r.get("source_path") or "")
            missing.append({
                "split": split, "class_name": cls, "source_id": sid, "filename": fname,
                "output_path": r.get("output_path", ""),
                "source_path": r.get("source_path", ""),
                "source_file_still_exists": bool(r.get("source_path")) and src.is_file(),
                "non_bmp_chars_in_path": any(ord(ch) > 0xFFFF for ch in f"{cls}{fname}"),
                "unicode_codepoint": r.get("unicode_codepoint", ""),
            })
            if split == "test":
                missing_test_sources[cls].add(sid)

    rows = [{
        "split": m["split"], "class_name": m["class_name"], "unicode": m["unicode_codepoint"],
        "source_id": m["source_id"], "filename": m["filename"],
        "source_file_still_exists": m["source_file_still_exists"],
        "non_bmp": m["non_bmp_chars_in_path"], "source_path": m["source_path"],
    } for m in missing]

    # 逐类汇总（254 类全覆盖）
    class_rows: List[Dict[str, Any]] = []
    for cls in sorted(set(manifest_test) | set(actual_test) |
                      {c for s in SPLITS for c in manifest_counts.get(s, {})}):
        m_test, a_test = manifest_test.get(cls, 0), actual_test.get(cls, 0)
        miss_test = m_test - a_test
        rate = (miss_test / m_test) if m_test else 0.0
        class_rows.append({
            "class_name": cls,
            "manifest_train": manifest_counts["train"].get(cls, 0),
            "actual_train": actual_counts["train"].get(cls, 0),
            "manifest_val": manifest_counts["val"].get(cls, 0),
            "actual_val": actual_counts["val"].get(cls, 0),
            "manifest_test_count": m_test,
            "actual_test_count": a_test,
            "missing_test_count": miss_test,
            "missing_test_rate": round(rate, 4),
            "missing_source_count": len(missing_test_sources.get(cls, set())),
            "missing_total": sum(1 for m in missing if m["class_name"] == cls),
            "high_risk": bool(rate > 0.10 or (m_test > 0 and a_test == 0)),
        })

    high_risk = sorted([r for r in class_rows if r["high_risk"]],
                       key=lambda x: (-x["missing_test_rate"], -x["missing_test_count"]))
    by_split = Counter(m["split"] for m in missing)
    by_class = Counter(m["class_name"] for m in missing)
    by_source = Counter(m["source_id"] for m in missing)
    src_exists = sum(1 for m in missing if m["source_file_still_exists"])

    # 缺失是否“整简级”：某 source_id 在该类下全缺
    manifest_per_class_source = Counter(
        ((r.get("class_name") or "").strip(), (r.get("source_id") or "").strip()) for r in man)
    whole_slip = 0
    for (cls, sid), cnt in Counter((m["class_name"], m["source_id"]) for m in missing).items():
        if cnt == manifest_per_class_source.get((cls, sid), 0):
            whole_slip += 1

    summary = {
        "manifest_rows": len(man),
        "missing_total": len(missing),
        "missing_by_split": dict(by_split),
        "missing_rate_by_split": {s: round(by_split.get(s, 0) / max(manifest_counts.get(s, Counter()).total(), 1), 5)
                                  for s in SPLITS},
        "missing_manifest_totals_by_split": {s: manifest_counts.get(s, Counter()).total() for s in SPLITS},
        "top15_missing_classes": by_class.most_common(15),
        "missing_unique_source_ids": len(by_source),
        "top10_missing_sources": by_source.most_common(10),
        "source_file_still_exists_count": src_exists,
        "high_risk_test_classes": high_risk,
        "whole_slip_level_losses": whole_slip,
        "root_cause": (
            "源文件仍在：300/300 条缺失记录的 source_path 在原目录 Jiandu_Classification 中均存在，"
            "说明不是源数据丢失，而是 254 类筛选后的复制/搬运环节漏拷（局部丢文件），"
            "且未做逐条校验（build_summary.json 的 verification_passed 只用汇总数自证，未按清单核对）"
            if src_exists == len(missing) else
            f"部分缺失来自源文件消失（{len(missing) - src_exists}/{len(missing)} 条源文件已不存在）"
        ),
    }
    return {"rows": rows, "class_rows": class_rows, "summary": summary}


# =========================================================================== #
# T3：G_c 与五分区演练
# =========================================================================== #
def _assign_two_way(groups: Dict[str, Dict[str, int]], ratio_b: float, seed: int = 0,
                    min_per_side_for_large: int = 2) -> Dict[str, str]:
    """把每个类的 source_id 分到 A(backbone/model) / B(policy/agent) 两侧。

    策略（比全局贪心稳得多）：
      1. 逐类处理：G_c < 4 的类**整体给 A**（4 个简以下无法两侧各 2，强行拆只会破坏 Group Split）；
      2. G_c >= 4：随机抽样（固定种子）把简分到 B，直到 B 图像达到类内 0.2（val 为 0.5）目标，
         并强制 B 至少 2 个简、A 至少留 2 个简；随机而非取最小，避免把单切片简全塞进 policy；
      3. 全局：逐类 20% 自然逼近全局 20%；再用随机交换做局部优化，目标
         score = 10*|全局占比 - 目标| + Σ|类内占比 - 目标| + 5*违规类数。
    """
    rnd = random.Random(seed)
    assign: Dict[Tuple[str, str], str] = {}
    need = min_per_side_for_large if ratio_b <= 0.5 else 1

    for cls, srcs_map in groups.items():
        srcs = sorted(srcs_map.items(), key=lambda kv: kv[1])   # 升序：小简先进 B，减少超调
        total = sum(srcs_map.values())
        if len(srcs) < 2 * need:
            for sid, _n in srcs:
                assign[(cls, sid)] = "A"
            continue
        target = ratio_b * total
        # 随机抽样（种子固定可复现）：避免“只挑最小简”导致 policy 全是单切片简的偏置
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
        a_total = sum(counts["A"].values())
        b_total = sum(counts["B"].values())
        glob = abs(b_total / max(a_total + b_total, 1) - ratio_b)
        per_cls = 0.0
        viol = 0
        for cls, srcs_map in groups.items():
            ct = sum(srcs_map.values())
            if ct <= 0:
                continue
            b = counts["B"][cls]
            per_cls += abs(b / ct - ratio_b)
            if len(srcs_map) >= 2 * need:
                a_src = sum(1 for s in srcs_map if assign[(cls, s)] == "A")
                b_src = len(srcs_map) - a_src
                if a_src < need or b_src < need:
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


def group_split_preview(root: Path) -> Dict[str, Any]:
    # 以磁盘实际存在的文件为准
    per_split_sources: Dict[str, Dict[str, Dict[str, int]]] = {s: defaultdict(lambda: defaultdict(int)) for s in SPLITS}
    for s in SPLITS:
        base = root / s
        if not base.is_dir():
            continue
        for cls_dir in sorted(base.iterdir()):
            if not cls_dir.is_dir():
                continue
            cls = cls_dir.name
            for f in cls_dir.iterdir():
                if f.suffix.lower() not in IMG_EXTS:
                    continue
                m = NAME_PAT.match(f.stem)
                sid = m.group("sid") if m else f.stem
                per_split_sources[s][cls][sid] += 1

    train_groups = {c: dict(v) for c, v in per_split_sources["train"].items()}
    val_groups = {c: dict(v) for c, v in per_split_sources["val"].items()}

    gc_train = {c: len(v) for c, v in train_groups.items()}
    gc_vals = sorted(gc_train.values())
    gc_stats = {
        "num_classes": len(gc_train),
        "min": min(gc_vals) if gc_vals else 0,
        "p10": q(gc_vals, 0.10),
        "median": statistics.median(gc_vals) if gc_vals else 0,
        "mean": round(statistics.fmean(gc_vals), 2) if gc_vals else 0,
        "max": max(gc_vals) if gc_vals else 0,
        "lt2_classes": sum(1 for v in gc_vals if v < 2),
        "lt4_classes": sum(1 for v in gc_vals if v < 4),
        "ge4_classes": sum(1 for v in gc_vals if v >= 4),
        "total_train_sources": sum(gc_vals),
        "total_train_images": sum(sum(v.values()) for v in train_groups.values()),
    }

    train_assign = _assign_two_way(train_groups, ratio_b=0.20, seed=17)
    val_assign = _assign_two_way(val_groups, ratio_b=0.50, seed=17, min_per_side_for_large=2)

    def side_counts(groups: Dict[str, Dict[str, int]], assign: Dict[str, str]) -> Dict[str, Any]:
        img = Counter()
        src = 0
        for cls, srcs in groups.items():
            for sid, n in srcs.items():
                side = assign.get(f"{cls}|{sid}", "A")
                img[side] += n
                src += 1 if side == "B" else 0
        return {"images": dict(img), "b_sources": src}

    tb = side_counts(train_groups, train_assign)
    vb = side_counts(val_groups, val_assign)

    def overlap_check(groups: Dict[str, Dict[str, int]], assign: Dict[str, str], split: str) -> int:
        seen: Dict[str, str] = {}
        bad = 0
        for cls, srcs in groups.items():
            for sid in srcs:
                key = f"{split}:{cls}:{sid}"
                side = assign.get(f"{cls}|{sid}", "A")
                if key in seen and seen[key] != side:
                    bad += 1
                seen[key] = side
        return bad

    # 跨 split 的 source_id 交叠（必须为 0）
    cross = 0
    tr_ids = {(c, s) for c, v in train_groups.items() for s in v}
    va_ids = {(c, s) for c, v in val_groups.items() for s in v}
    te_ids = set()
    for cls, srcs in per_split_sources["test"].items():
        for sid in srcs:
            te_ids.add((cls, sid))
    cross += len(tr_ids & va_ids) + len(tr_ids & te_ids) + len(va_ids & te_ids)

    total_train = sum(sum(v.values()) for v in train_groups.values())
    total_val = sum(sum(v.values()) for v in val_groups.values())
    policy_ratio = tb["images"].get("B", 0) / max(total_train, 1)

    # 类内 policy 比例偏差
    devs = []
    for cls, srcs in train_groups.items():
        ct = sum(srcs.values())
        if ct <= 0:
            continue
        b = sum(n for sid, n in srcs.items() if train_assign.get(f"{cls}|{sid}", "A") == "B")
        devs.append(abs(b / ct - 0.20))

    back_sources = {}
    pol_sources = {}
    for cls, srcs in train_groups.items():
        back_sources[cls] = sum(1 for sid in srcs if train_assign.get(f"{cls}|{sid}", "A") == "A")
        pol_sources[cls] = sum(1 for sid in srcs if train_assign.get(f"{cls}|{sid}", "A") == "B")

    eligible = [c for c in train_groups if back_sources.get(c, 0) >= 2 and pol_sources.get(c, 0) >= 2]
    class_total = {c: sum(v.values()) for c, v in train_groups.items()}

    def bucket(n: int) -> str:
        if n >= HEAD_MIN:
            return "Head"
        if n >= MEDIUM_MIN:
            return "Medium"
        return "Tail"

    buckets = defaultdict(list)
    for c, n in class_total.items():
        buckets[bucket(n)].append(c)

    coverage = {}
    for b, cls_list in buckets.items():
        elig = [c for c in cls_list if c in set(eligible)]
        coverage[b] = {
            "classes": len(cls_list),
            "agent_eligible_classes": len(elig),
            "class_coverage": round(len(elig) / max(len(cls_list), 1), 4),
            "images": sum(class_total[c] for c in cls_list),
            "eligible_images": sum(class_total[c] for c in elig),
            "image_coverage": round(sum(class_total[c] for c in elig) / max(sum(class_total.values()), 1), 4),
        }

    return {
        "phase": "T3 五分区 Group Split 演练（preview，不冻结）",
        "rule": {
            "unit": "source_id（整简不可拆）",
            "train": "train_backbone : train_policy = 80 : 20（图像量）",
            "val": "val_model : val_agent = 50 : 50（图像量）",
            "eligibility": "AgentEligible(c) = (G_backbone(c) >= 2 AND G_policy(c) >= 2)",
            "head_medium_tail": f"Head >= {HEAD_MIN} 图 / Medium {MEDIUM_MIN}-{HEAD_MIN - 1} / Tail < {MEDIUM_MIN}",
        },
        "gc_train": gc_stats,
        "partitions": {
            "train_backbone": {"images": tb["images"].get("A", 0), "sources": gc_stats["total_train_sources"] - tb["b_sources"]},
            "train_policy": {"images": tb["images"].get("B", 0), "sources": tb["b_sources"]},
            "val_model": {"images": vb["images"].get("A", 0)},
            "val_agent": {"images": vb["images"].get("B", 0)},
            "test_frozen": {"images": sum(sum(v.values()) for v in per_split_sources["test"].values())},
        },
        "ratios": {
            "train_policy_image_ratio": round(policy_ratio, 4),
            "train_policy_target": 0.20,
            "val_agent_image_ratio": round(vb["images"].get("B", 0) / max(total_val, 1), 4),
            "val_agent_target": 0.50,
            "per_class_policy_dev_mean": round(statistics.fmean(devs), 4) if devs else None,
            "per_class_policy_dev_p90": round(q(devs, 0.90), 4) if devs else None,
        },
        "integrity": {
            "within_split_source_conflicts": overlap_check(train_groups, train_assign, "train")
                                       + overlap_check(val_groups, val_assign, "val"),
            "cross_split_source_overlap": cross,
            "classes_with_G1_train": sum(1 for v in gc_train.values() if v == 1),
        },
        "agent_eligible": {
            "classes": len(eligible),
            "total_classes": len(train_groups),
            "class_ratio": round(len(eligible) / max(len(train_groups), 1), 4),
            "by_bucket": coverage,
        },
        "note": "本文件是算法演练结果；最终 clean_manifest.csv 待 Gemini 确认后再冻结。",
    }


# =========================================================================== #
# T4：Level 1-2 去重
# =========================================================================== #
def load_hash_cache(cache: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if cache.is_file():
        for r in read_csv(cache):
            out[r["relpath"]] = r
    return out


def build_hashes(root: Path, cache: Path, workers: int, limit: int = 0) -> Tuple[List[Dict[str, Any]], int]:
    prev = load_hash_cache(cache)
    files: List[Tuple[str, Path, int, int]] = []
    for s in SPLITS:
        base = root / s
        if not base.is_dir():
            continue
        for cls_dir in sorted(base.iterdir()):
            if not cls_dir.is_dir():
                continue
            for f in cls_dir.iterdir():
                if f.suffix.lower() not in IMG_EXTS:
                    continue
                st = f.stat()
                files.append((str(f.relative_to(root)), f, int(st.st_size), int(st.st_mtime)))
    if limit:
        files = files[:limit]

    def work(item: Tuple[str, Path, int, int]) -> Dict[str, Any]:
        rel, path, size, mtime = item
        old = prev.get(rel)
        if old and int(old.get("size", -1)) == size and int(old.get("mtime", -1)) == mtime:
            return {"relpath": rel, "size": size, "mtime": mtime,
                    "sha256": old["sha256"], "phash": old["phash"], "cached": 1}
        try:
            return {"relpath": rel, "size": size, "mtime": mtime,
                    "sha256": _sha256(path), "phash": _phash(path), "cached": 0}
        except Exception as exc:
            return {"relpath": rel, "size": size, "mtime": mtime,
                    "sha256": "", "phash": "", "cached": 0, "error": str(exc)}

    rows: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for i, r in enumerate(pool.map(work, files), 1):
            if i % 10000 == 0:
                print(f"[deep] 哈希进度 {i}/{len(files)}", file=sys.stderr)
            rows.append(r)
    write_csv(cache, [{k: r.get(k, "") for k in ("relpath", "size", "mtime", "sha256", "phash")} for r in rows],
              ("relpath", "size", "mtime", "sha256", "phash"))
    return rows, sum(1 for r in rows if r.get("cached"))


def dedup_levels(root: Path, hashes: List[Dict[str, Any]], outdir: Path) -> Dict[str, Any]:
    meta: Dict[str, Dict[str, str]] = {}
    for r in hashes:
        parts = r["relpath"].replace("\\", "/").split("/")
        if len(parts) >= 3:
            meta[r["relpath"]] = {"split": parts[0], "class": parts[1], "file": parts[2]}
    for r in hashes:
        m = meta.get(r["relpath"], {})
        m2 = NAME_PAT.match(Path(m.get("file", "")).stem)
        m["source_id"] = m2.group("sid") if m2 else ""

    by_sha: Dict[str, List[str]] = defaultdict(list)
    by_ph: Dict[str, List[str]] = defaultdict(list)
    for r in hashes:
        if r.get("sha256"):
            by_sha[r["sha256"]].append(r["relpath"])
        if r.get("phash"):
            by_ph[r["phash"]].append(r["relpath"])

    rows: List[Dict[str, Any]] = []
    sha_groups = [v for v in by_sha.values() if len(v) > 1]
    gid = 0
    for g in sha_groups:
        gid += 1
        for rel in g:
            m = meta.get(rel, {})
            rows.append({"level": "L1_sha256", "group_id": f"SHA{gid}", "relpath": rel,
                         "split": m.get("split", ""), "class_name": m.get("class", ""),
                         "source_id": m.get("source_id", ""), "hamming_to_ref": 0})

    ph_groups = [v for v in by_ph.values() if len(v) > 1]
    gid = 0
    ph_details = []
    for g in ph_groups:
        gid += 1
        splits = {meta.get(r, {}).get("split", "") for r in g}
        classes = {meta.get(r, {}).get("class", "") for r in g}
        ph_details.append({
            "group_id": f"PH{gid}", "size": len(g), "cross_split": len(splits) > 1,
            "cross_class": len(classes) > 1,
            "classes": sorted(classes), "splits": sorted(splits),
            "members": [{"relpath": r, "class": meta.get(r, {}).get("class", ""),
                         "source_id": meta.get(r, {}).get("source_id", ""),
                         "split": meta.get(r, {}).get("split", "")} for r in g],
        })
        for rel in g:
            m = meta.get(rel, {})
            rows.append({"level": "L2_phash_exact", "group_id": f"PH{gid}", "relpath": rel,
                         "split": m.get("split", ""), "class_name": m.get("class", ""),
                         "source_id": m.get("source_id", ""), "hamming_to_ref": 0})

    # 跨 split pHash<=2：4×16bit 分箱（汉明<=3 时至少一段相同）
    buckets: Dict[Tuple[int, str], List[str]] = defaultdict(list)
    for r in hashes:
        if not r.get("phash"):
            continue
        v = int(r["phash"], 16)
        for b in range(4):
            buckets[(b, f"{(v >> (b * 16)) & 0xFFFF:04x}")].append(r["relpath"])
    pairs = 0
    cross_split = 0
    cross_class = 0
    seen_pairs = set()
    phash_of = {r["relpath"]: r["phash"] for r in hashes if r.get("phash")}
    near_rows = []
    for members in buckets.values():
        if len(members) < 2:
            continue
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = members[i], members[j]
                key = (a, b) if a < b else (b, a)
                if key in seen_pairs:
                    continue
                ma, mb = meta.get(a, {}), meta.get(b, {})
                if ma.get("split") == mb.get("split"):
                    continue                      # 只导跨 split
                ha = phash_of.get(a, "")
                hb = phash_of.get(b, "")
                if not ha or not hb:
                    continue
                d = ham(ha, hb)
                if d <= 2:
                    seen_pairs.add(key)
                    pairs += 1
                    same_class = ma.get("class") == mb.get("class")
                    if not same_class:
                        cross_class += 1
                    cross_split += 1
                    if len(near_rows) < 5000:
                        near_rows.append({
                            "level": "L2_phash_le2", "group_id": f"NEAR{pairs}", "relpath": a,
                            "split": ma.get("split", ""), "class_name": ma.get("class", ""),
                            "source_id": ma.get("source_id", ""), "hamming_to_ref": d,
                            "peer_relpath": b, "peer_split": mb.get("split", ""),
                            "peer_class": mb.get("class", ""), "same_class": same_class,
                        })

    rows.extend(near_rows)
    fields = ["level", "group_id", "relpath", "split", "class_name", "source_id",
              "hamming_to_ref", "peer_relpath", "peer_split", "peer_class", "same_class"]
    write_csv(outdir / "dedup_level1_2_candidates.csv", rows, fields)

    return {
        "images_hashed": len(hashes),
        "level1_sha256": {
            "dup_groups": len(sha_groups),
            "extra_files": sum(len(g) - 1 for g in sha_groups),
        },
        "level2_phash_exact": {
            "dup_groups": len(ph_groups),
            "extra_files": sum(len(g) - 1 for g in ph_groups),
            "cross_split_groups": sum(1 for d in ph_details if d["cross_split"]),
            "cross_class_groups": sum(1 for d in ph_details if d["cross_class"]),
            "groups": ph_details,
        },
        "level2_phash_le2_cross_split": {
            "pairs": pairs,
            "cross_class_pairs": cross_class,
            "note": "只导候选，不删图；跨 split 同字近重复需人工/Level-3 特征复核",
        },
        "policy": "严禁 pHash<=6 全库自动删除；Level 3 用 data/audit_dinov2_neardup.py 输出候选池",
    }


def make_sheet(root: Path, dedup: Dict[str, Any], out_png: Path, max_groups: int = 8,
               per_group: int = 4, thumb: int = 128) -> Optional[str]:
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return None
    ph = dedup.get("level2_phash_exact", {}).get("groups", [])
    picked = [(g["group_id"], [m["relpath"] for m in g["members"][:per_group]],
               f'{g["group_id"]} size={g["size"]} cs={g["cross_split"]}') for g in ph[:max_groups]]
    if not picked:
        return None
    W = per_group * thumb + 8
    H = len(picked) * (thumb + 18) + 8
    sheet = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(sheet)
    for gi, (_gid, rels, label) in enumerate(picked):
        y = 8 + gi * (thumb + 18)
        draw.text((4, y - 12 if y >= 12 else 0), label, fill="black")
        for ci, rel in enumerate(rels):
            p = root / rel
            try:
                with Image.open(p) as im:
                    im = im.convert("RGB")
                    im.thumbnail((thumb, thumb))
                    sheet.paste(im, (4 + ci * thumb, y))
            except Exception:
                continue
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png, optimize=True)
    return str(out_png)


# =========================================================================== #
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Jiandu_Core_254 深度只读审计（T1–T4）")
    ap.add_argument("--root", default=r"D:\刘圳\第二篇论文【废】\数据集\Jiandu_Core_254")
    ap.add_argument("--outdir", default="experiments/exp_000b_jiandu_deep_audit")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-hash", action="store_true", help="跳过 T4 哈希扫描（只跑 T1–T3）")
    ap.add_argument("--limit-hash", type=int, default=0, help="只哈希前 N 张（调试用）")
    args = ap.parse_args(argv)

    root = Path(args.root)
    if not root.is_dir():
        print(f"ERROR: 路径不存在：{root}", file=sys.stderr)
        return 2
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("[deep] T2 解析 reports/ 筛选漏斗…", file=sys.stderr)
    funnel = build_funnel(root)
    (outdir / "funnel_summary.json").write_text(json.dumps(funnel, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[deep] T1 缺失 300 条溯源…", file=sys.stderr)
    miss = audit_missing(root)
    write_csv(outdir / "missing_300_audit.csv", miss["rows"],
              ("split", "class_name", "unicode", "source_id", "filename",
               "source_file_still_exists", "non_bmp", "source_path"))
    write_csv(outdir / "missing_class_summary.csv", miss["class_rows"],
              ("class_name", "manifest_train", "actual_train", "manifest_val", "actual_val",
               "manifest_test_count", "actual_test_count", "missing_test_count",
               "missing_test_rate", "missing_source_count", "missing_total", "high_risk"))
    (outdir / "missing_summary.json").write_text(json.dumps(miss["summary"], ensure_ascii=False, indent=2),
                                                 encoding="utf-8")

    print("[deep] T3 G_c 与五分区演练…", file=sys.stderr)
    preview = group_split_preview(root)
    (outdir / "five_way_split_preview.json").write_text(json.dumps(preview, ensure_ascii=False, indent=2),
                                                        encoding="utf-8")

    dedup: Dict[str, Any] = {}
    if args.skip_hash:
        print("[deep] T4 已跳过（--skip-hash）", file=sys.stderr)
    else:
        print("[deep] T4 计算 SHA256 + pHash（首次约 2–4 分钟，缓存后可秒级）…", file=sys.stderr)
        hashes, cached = build_hashes(root, outdir / "hash_cache.csv", args.workers, args.limit_hash)
        dedup = dedup_levels(root, hashes, outdir)
        dedup["cache_hits"] = cached
        png = make_sheet(root, dedup, outdir / "dedup_candidates_sheet.png")
        dedup["sheet_png"] = png
        (outdir / "dedup_summary.json").write_text(json.dumps(dedup, ensure_ascii=False, indent=2),
                                                   encoding="utf-8")

    summary = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "root": str(root),
        "t1": {k: v for k, v in miss["summary"].items() if k != "high_risk_test_classes"},
        "t1_high_risk_count": len(miss["summary"]["high_risk_test_classes"]),
        "t3": {"gc": preview["gc_train"], "ratios": preview["ratios"],
               "agent_eligible": preview["agent_eligible"]["classes"],
               "integrity": preview["integrity"]},
        "t4": {k: v for k, v in dedup.items() if k in ("images_hashed", "cache_hits")}
              if dedup else "skipped",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[deep] 产物目录：{outdir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
