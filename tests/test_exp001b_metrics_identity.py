#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_001b 纯 Python 单测：桶内 Macro-F1 恒等式 & 新口径 diagnostics（不依赖 torch）。

覆盖：
  1. 严格口径下 (19*Head + 112*Medium + 123*Tail)/254 == Overall Macro-F1（误差 < 1e-10）；
  2. 复现旧 bug（先切子集再 macro）会虚高，且与严格口径的差值可量化；
  3. 3×3 跨桶混淆矩阵元素和 == 样本数；
  4. class_buckets_from_train_counts 的 500/100 阈值正确；
  5. Tail 细分桶、5×3 分辨率×频率表的形状与计数自洽。

用法：python tests/test_exp001b_metrics_identity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from utils.metrics import (  # noqa: E402
    BUCKET_NAMES, class_buckets_from_train_counts, compute_strict_bucket_metrics,
    confusion_matrix, per_class_f1_from_cm, resolution_freq_table, tail_sub_bucket_metrics,
)

FAILS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def main() -> int:
    rng = np.random.default_rng(0)
    n_cls = 254

    # 构造 19/112/123 的桶结构（与真实数据一致）
    train_counts = np.concatenate([rng.integers(500, 2100, 19),
                                   rng.integers(100, 499, 112),
                                   rng.integers(20, 99, 123)])
    buckets = class_buckets_from_train_counts(train_counts)
    check("桶类数 = 19/112/123",
          [int((buckets == i).sum()) for i in range(3)] == [19, 112, 123],
          str([int((buckets == i).sum()) for i in range(3)]))
    check("阈值 500/100 生效", int((buckets == 0).sum()) == int((train_counts >= 500).sum()))

    # 构造一个"跨桶误判"严重的预测：故意把 Head 类判成 Tail 类
    n = 5919
    y_true = rng.choice(n_cls, size=n, p=train_counts / train_counts.sum())
    y_pred = y_true.copy()
    flip = rng.random(n) < 0.25
    # 被翻错的样本里，一半判到 Tail 类（制造跨桶 FP）
    tail_ids = np.flatnonzero(buckets == 2)
    y_pred[flip] = rng.choice(tail_ids, size=flip.sum())

    strict = compute_strict_bucket_metrics(y_true, y_pred, buckets, n_cls)
    overall = strict["overall_macro_f1"]
    weighted = sum(strict["bucket_class_counts"][k] * strict["bucket_f1"][k]
                   for k in BUCKET_NAMES) / n_cls
    check("恒等式 (19H+112M+123T)/254 == Overall", abs(weighted - overall) < 1e-10,
          f"weighted={weighted:.12f} overall={overall:.12f} err={abs(weighted-overall):.2e}")
    check("bucket_identity_error < 1e-10", strict["bucket_identity_error"] < 1e-10)

    # 旧口径（先切子集再 macro）——用来证明它会虚高
    def old_style(pred, true, mask_samples):
        cm = confusion_matrix(true[mask_samples], pred[mask_samples], n_cls)
        f1, _p, _r = per_class_f1_from_cm(cm)
        return float(f1[np.unique(true[mask_samples])].mean())

    fr = buckets[y_true]
    # v2 口径：在桶子集上算 per-class F1，再对该桶真实出现的类取平均（丢掉跨桶 FP）
    v2 = {}
    for b_id, name in enumerate(BUCKET_NAMES):
        m = fr == b_id
        cm_sub = confusion_matrix(y_true[m], y_pred[m], n_cls)
        f1_sub, _p, _r = per_class_f1_from_cm(cm_sub)
        present = np.unique(y_true[m])
        v2[name] = float(f1_sub[present].mean())
    v2_weighted = sum(strict["bucket_class_counts"][k] * v2[k] for k in BUCKET_NAMES) / n_cls
    check("v2 口径的桶加权 > 严格 Overall（虚高可复现）", v2_weighted > overall + 1e-4,
          f"v2_weighted={v2_weighted:.4f} vs overall={overall:.4f} gap={v2_weighted-overall:+.4f}")
    check("接收跨桶 FP 的 Tail 桶被显著高估", v2["Tail"] > strict["bucket_f1"]["Tail"] + 1e-4,
          f"v2_Tail={v2['Tail']:.4f} strict_Tail={strict['bucket_f1']['Tail']:.4f}")

    cross = np.asarray(strict["cross_bucket_cm"])
    check("跨桶矩阵元素和 == 样本数", int(cross.sum()) == n, f"{int(cross.sum())} vs {n}")
    check("跨桶矩阵非对角 > 0（确有跨桶误判）",
          int(cross.sum() - np.trace(cross)) > 0, str(int(cross.sum() - np.trace(cross))))

    # 5×3 分辨率×频率表
    res_names = ["lt64", "64_96", "96_160", "160_256", "gt256"]
    res = np.array([res_names[i] for i in rng.integers(0, 5, n)])
    fr_names = np.array(["Head", "Medium", "Tail"])[fr]
    table = resolution_freq_table(y_true, y_pred, res, fr_names, n_cls)
    check("5×3 表形状", np.asarray(table["counts"]).shape == (5, 3), str(np.asarray(table["counts"]).shape))
    check("5×3 计数和 == n", int(np.asarray(table["counts"]).sum()) == n)

    # Tail 细分
    sub = tail_sub_bucket_metrics(train_counts, strict["per_class_f1"])
    check("Tail 细分三档齐全",
          set(sub) == {"Tail_A_20_49", "Tail_B_50_99", "NonTail_ge100"}, str(sorted(sub)))
    check("Tail 细分类数之和 <= 254",
          sum(v["classes"] for v in sub.values()) <= n_cls,
          str({k: v["classes"] for k, v in sub.items()}))

    print("\n" + "=" * 60)
    if FAILS:
        print(f"FAILED {len(FAILS)} 项：{FAILS}")
        return 1
    print("ALL IDENTITY / DIAGNOSTIC CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
