#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_002：把 GATE 3 的 MLLM 输出转成 B3 的 Cue 监督标签（零 GPU）。

输入：results/gate3_trials.jsonl（每行一组，含 t1/t2/t3 的 cue_type）
输出：results/mllm_cue_labels.json  {"<u>|<v>": cue_id, ...}  cue_id ∈ [0,6)
      仅收录 T1/T2 一致且非弃答的高置信对（r=1），其余不入标签。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

CUE_ORDER = ("closure_vs_open", "branch_present_vs_absent", "connected_vs_disconnected",
             "stroke_count_diff", "spatial_shift_or_length", "component_configuration")


def main() -> int:
    ap = argparse.ArgumentParser(description="构建 B3 的 MLLM Cue 标签")
    ap.add_argument("--results", default="experiments/exp_002_comparator_and_gate3/results")
    args = ap.parse_args()
    res = Path(args.results)
    src = res / "gate3_trials.jsonl"

    labels, stats = {}, Counter()
    if src.is_file():
        for line in src.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            t1, t2 = r.get("t1") or {}, r.get("t2") or {}
            c1 = str(t1.get("cue_type", ""))
            c2 = str(t2.get("cue_type", ""))
            if not c1 or not c2:
                stats["missing"] += 1
                continue
            if c1 in ("uncertain", "insufficient_evidence") or c2 in ("uncertain", "insufficient_evidence"):
                stats["abstained"] += 1
                continue
            if c1 != c2:
                stats["disagree"] += 1
                continue
            if c1 not in CUE_ORDER:
                stats["other"] += 1
                continue
            labels[f"{int(r['u'])}|{int(r['v'])}"] = CUE_ORDER.index(c1)
            stats[f"cue:{c1}"] += 1

    out = res / "mllm_cue_labels.json"
    out.write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[cue] {len(labels)} 条一致标签 → {out}")
    print("[cue] 统计:", dict(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
