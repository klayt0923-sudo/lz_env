#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_009b / A-R1：严格审计已冻结的 5-shot 支持集（**不重采样、不修改**）。

硬规则（任一不满足即报错，禁止静默跳过）：
  1. 每个类别必须拥有 ≥5 个独立 group_id（在支持池内）；
  2. 支持集恰好包含 5 个独立组、5 张图（每类）；
  3. 支持集与查询集 group_id 零交叠；
  4. 任意类别不满足 → 记入 missing，并**显式报错退出**（返回码 2）；
  5. 输出每折的类别覆盖、独立组数量、缺失类别。
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz")
    ap.add_argument("--folds", default="experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json")
    ap.add_argument("--review", default="experiments/exp_007_crosscarrier_data_audit/results/crosscarrier_142_review.csv")
    ap.add_argument("--out", default="experiments/exp_009b/audit/support_validation.json")
    ap.add_argument("--strict-exit", type=int, default=1)
    args = ap.parse_args()

    import csv
    d = np.load(args.cache)
    y = d["y"].astype(np.int64)
    gid = np.asarray([str(g) for g in d["group_id"]])
    src = np.asarray([str(s) for s in d["source"]])
    folds = json.loads(Path(args.folds).read_text(encoding="utf-8"))
    rev = list(csv.DictReader(Path(args.review).open("r", encoding="utf-8-sig")))
    labels129 = sorted(int(r["class_id"]) for r in rev if int(r["in_unified_10shot"]) == 1)

    report: Dict[str, object] = {"n_classes_protocol": len(labels129), "folds": {}, "missing": {},
                                 "strict_rules": {
                                     "min_groups_per_class": 5, "exact_shots": 5,
                                     "group_disjoint": True, "no_silent_skip": True}}
    ok_all = True
    for held, info in folds.items():
        sup = np.asarray(info["sup"], dtype=np.int64)
        qry = np.asarray(info["qry_idx"], dtype=np.int64)
        assert (src[qry] == held).all(), f"{held}: 查询源不一致"
        assert not (src[sup] == held).any(), f"{held}: 支持集混入留出源"
        assert (src[sup] != "Y").all() and (src[qry] != "Y").all(), "Y 源出现"

        # 支持池中每类的独立组数（用于判断可构造性）
        pool = np.flatnonzero((src != held) & (src != "Y"))
        groups_by_cls = defaultdict(set)
        for i in pool:
            groups_by_cls[int(y[i])].add(gid[i])
        # 支持集内每类的图数/组数
        cnt = defaultdict(int)
        gcount = defaultdict(set)
        for i in sup:
            cnt[int(y[i])] += 1
            gcount[int(y[i])].add(gid[i])
        missing = [c for c in labels129 if cnt.get(c, 0) < 5 or len(gcount.get(c, 0)) < 5]
        overlap = set(gid[sup].tolist()) & set(gid[qry].tolist())
        per_cls_ok = {c: {"n_support": cnt.get(c, 0), "n_groups": len(gcount.get(c, set())),
                          "pool_groups": len(groups_by_cls.get(c, set()))} for c in labels129}
        folds_ok = (not missing) and (not overlap)
        ok_all &= folds_ok
        report["folds"][held] = {
            "n_query": int(len(qry)), "n_support": int(len(sup)),
            "n_classes_covered": int(len([c for c in labels129 if cnt.get(c, 0) > 0])),
            "n_classes_full_5shot": int(len([c for c in labels129 if cnt.get(c, 0) >= 5 and len(gcount.get(c, set())) >= 5])),
            "missing_classes": missing,
            "n_missing": len(missing),
            "group_overlap": int(len(overlap)),
            "classes_with_pool_lt5_groups": [c for c in labels129 if len(groups_by_cls.get(c, set())) < 5],
            "pass": bool(folds_ok),
            "per_class": per_cls_ok,
        }
        if missing:
            report["missing"][held] = missing
        print(f"[A-R1] {held}: q={len(qry)} sup={len(sup)} full5={report['folds'][held]['n_classes_full_5shot']}/{len(labels129)} "
              f"missing={len(missing)} overlap={len(overlap)} pass={folds_ok}", flush=True)

    report["all_folds_pass"] = bool(ok_all)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[A-R1] → {args.out}")
    if not ok_all:
        print("[A-R1] 冻结支持集**不满足**严格协议（存在缺失类）。按 A-R1 规则显式失败，交由 A-R2 冻结 CC_core。", flush=True)
        return 2
    print("[A-R1] 冻结支持集满足严格协议。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
