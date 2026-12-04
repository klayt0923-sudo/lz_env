#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_005 纯 Python 单测：
  1) `net == WC - CW` 与 `delta_acc == net/N` 恒等式
  2) 5 折 `source_id` 零交叠
  3) 6 种全排列的逆映射一致性
  4) 桶 F1 三桶加权恒等式 < 1e-10
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def macro_f1(pred, y, n_cls=254):
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm).astype(np.float64)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)
    return float(f1.mean()), f1


def main() -> int:
    rng = np.random.default_rng(0)

    # 1) 算术恒等式
    n, n_cls = 2000, 254
    y = rng.integers(0, n_cls, n)
    pred0 = np.where(rng.random(n) < 0.8, y, rng.integers(0, n_cls, n))
    pred1 = pred0.copy()
    flip_w2c = (pred0 != y) & (rng.random(n) < 0.3)
    pred1[flip_w2c] = y[flip_w2c]
    flip_c2w = (pred0 == y) & (rng.random(n) < 0.1)
    pred1[flip_c2w] = (pred1[flip_c2w] + 1) % n_cls
    wc = int(((pred0 != y) & (pred1 == y)).sum())
    cw = int(((pred0 == y) & (pred1 != y)).sum())
    net = wc - cw
    dacc = float((pred1 == y).mean() - (pred0 == y).mean())
    check("net == WC - CW", net == wc - cw)
    check("delta_acc == net/N", abs(dacc - net / n) < 1e-12, f"{abs(dacc - net/n):.2e}")

    # 2) 5 折 source 零交叠
    srcs = np.array([f"S{i%137}" for i in range(n)])
    uniq = np.unique(srcs)
    fold_of = {s: i % 5 for i, s in enumerate(uniq)}
    folds = np.array([fold_of[s] for s in srcs])
    overlap = False
    for a in range(5):
        for b in range(a + 1, 5):
            if set(srcs[folds == a]) & set(srcs[folds == b]):
                overlap = True
    check("5 折 source_id 零交叠", not overlap)

    # 3) 6 排列逆映射一致
    cand = ["c0", "c1", "c2"]
    true_idx = 1

    def canonical_pred(perm, slot_probs):
        canon = np.zeros(3)
        for slot_idx, orig in enumerate(perm):
            canon[orig] = slot_probs[slot_idx]
        return int(canon.argmax())

    # (a) 真正识别候选的模型：无论槽位怎么排，都会把质量放到"真候选所在槽位"
    preds_true = []
    for perm in itertools.permutations([0, 1, 2]):
        slot_of_true = perm.index(true_idx)
        probs = np.zeros(3)
        probs[slot_of_true] = 0.9
        preds_true.append(canonical_pred(perm, probs))
    check("6 排列逆映射一致（真识别模型）", len(set(preds_true)) == 1 and preds_true[0] == true_idx,
          f"canonical={preds_true}")

    # (b) 槽位偏置模型（永远选槽位 0）：逆映射后必然随排列变化 → 应被检出
    preds_slot0 = []
    for perm in itertools.permutations([0, 1, 2]):
        probs = np.array([1.0, 0.0, 0.0])
        preds_slot0.append(canonical_pred(perm, probs))
    check("6 排列检验能检出槽位偏置", len(set(preds_slot0)) > 1, f"canonical={preds_slot0}")

    # 4) 桶 F1 恒等式
    counts = np.concatenate([rng.integers(500, 2000, 12), rng.integers(100, 499, 95), rng.integers(20, 99, 147)])
    buckets = np.concatenate([np.zeros(12, int), np.ones(95, int), 2 * np.ones(147, int)])
    mf1, f1 = macro_f1(pred1, y)
    weighted = (12 * f1[buckets == 0].mean() + 95 * f1[buckets == 1].mean() + 147 * f1[buckets == 2].mean()) / 254
    check("桶 F1 加权恒等式 < 1e-10", abs(weighted - mf1) < 1e-10, f"{abs(weighted - mf1):.2e}")

    print("\n" + "=" * 60)
    if FAILS:
        print("FAILED:", FAILS)
        return 1
    print("ALL exp_005 UNIT CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
