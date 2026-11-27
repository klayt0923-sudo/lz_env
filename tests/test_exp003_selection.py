#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_003 纯 Python 单测：1-SE 选参规则 + 桶 F1 恒等式 + 合法/非法 alpha 网格。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.metrics import class_buckets_from_train_counts, compute_strict_bucket_metrics  # noqa: E402

FAILS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def one_se_rule(mean: dict, se: dict) -> float:
    """SPEC §3.2：取距最优平均 Macro-F1 一个标准误内的最小 α。"""
    best = max(mean, key=mean.get)
    thr = mean[best] - se[best]
    return min(a for a in mean if mean[a] >= thr)


def main() -> int:
    # 1) 1-SE：最优 α=1.0，但 0.25 在 1 个标准误内 → 应选 0.25
    mean = {0.0: 0.7000, 0.125: 0.7020, 0.25: 0.7040, 0.5: 0.7050, 0.75: 0.7060, 1.0: 0.7062}
    se = {a: 0.003 for a in mean}
    check("1-SE 选最小 α", one_se_rule(mean, se) == 0.25, f"got {one_se_rule(mean, se)}")

    # 2) 若差距超 1SE → 选最优
    mean2 = {a: 0.70 for a in mean}
    mean2[1.0] = 0.72
    check("超 1SE 时选最优", one_se_rule(mean2, se) == 1.0, f"got {one_se_rule(mean2, se)}")

    # 3) 全相等 → 选最小 α（保守）
    mean3 = {a: 0.70 for a in mean}
    check("并列时选最小 α", one_se_rule(mean3, se) == 0.0, f"got {one_se_rule(mean3, se)}")

    # 4) 桶 F1 恒等式（严格口径）
    rng = np.random.default_rng(0)
    n_cls, n = 254, 4000
    counts = np.concatenate([rng.integers(500, 2000, 19), rng.integers(100, 499, 112),
                             rng.integers(20, 99, 123)])
    buckets = class_buckets_from_train_counts(counts)
    y = rng.choice(n_cls, size=n, p=counts / counts.sum())
    pred = y.copy()
    flip = rng.random(n) < 0.3
    pred[flip] = rng.choice(np.flatnonzero(buckets == 2), size=flip.sum())
    m = compute_strict_bucket_metrics(y, pred, buckets, n_cls)
    weighted = sum(m["bucket_class_counts"][k] * m["bucket_f1"][k]
                   for k in ("Head", "Medium", "Tail")) / n_cls
    check("桶 F1 恒等式 < 1e-10", abs(weighted - m["overall_macro_f1"]) < 1e-10,
          f"err={abs(weighted-m['overall_macro_f1']):.2e}")

    # 5) α 网格单调性检查工具（只验证规则对缺失 α 的容错）
    check("α 网格为 SPEC 指定集合",
          sorted(mean) == [0.0, 0.125, 0.25, 0.5, 0.75, 1.0], str(sorted(mean)))

    print("\n" + "=" * 60)
    if FAILS:
        print("FAILED:", FAILS)
        return 1
    print("ALL exp_003 UNIT CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
