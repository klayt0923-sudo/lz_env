#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_005 Stage 0：在 `agent_train`（2,621 张）上按**纯 source_id** 生成固定 5 折 Group CV 文件。

严禁：读取 `val_agent` / `test_frozen`；产生任何跨折共享的 source_id。
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from data.jiandu_manifest import DEFAULT_MANIFEST, build_index, read_rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--splits-dir", default="experiments/exp_002_comparator_and_gate3/splits")
    ap.add_argument("--out", default="experiments/exp_005_utility_agent_and_conditional_mllm/results/agent_group_folds.csv")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=23)
    args = ap.parse_args()

    index = build_index(read_rows(args.manifest, verify=False), allow_sealed=False)
    rows = []
    with (Path(args.splits_dir) / "rows_agent_train.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows, "agent_train 行缺失"

    by_src = Counter(r["source_id"] for r in rows)
    rng = __import__("random").Random(args.seed)
    uniq = sorted(by_src)
    rng.shuffle(uniq)
    # 贪心分配：按样本量从大到小放入当前最小的折，保证折间样本量均衡且 source 不跨折
    fold_of = {}
    fold_sizes = [0] * args.folds
    for s in sorted(uniq, key=lambda x: -by_src[x]):
        k = int(min(range(args.folds), key=lambda i: fold_sizes[i]))
        fold_of[s] = k
        fold_sizes[k] += by_src[s]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_id", "source_id", "class_id", "fold"])
        for r in rows:
            w.writerow([r["sample_id"], r["source_id"], r["class_id"], fold_of[r["source_id"]]])

    # 硬校验：零 source_id 交叠 + 折大小
    seen = defaultdict(set)
    for r in rows:
        seen[fold_of[r["source_id"]]].add(r["source_id"])
    for a in range(args.folds):
        for b in range(a + 1, args.folds):
            assert not (seen[a] & seen[b]), f"source_id 跨折交叠: {seen[a] & seen[b]}"
    print(f"[folds] n={len(rows)} sources={len(uniq)} 折大小={fold_sizes} 零交叠 ✓")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
