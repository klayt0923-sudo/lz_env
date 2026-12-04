#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_002：比较器诊断（不重训）——评估集上的 α-free 排序能力 + 全 α 扫描。

回答两个问题：
  1. 比较器本身有没有信号？→ `acc_all` = P(δ(真类, 当前top1) > 0)
  2. 融合在评估集上是否存在任何 α 可用？→ 在 val_rank_eval 上扫 α（仅作诊断，不用于选型）
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import train_comparator as T
from models.pairwise_comparator import PairwiseSpatialComparator


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="B1")
    ap.add_argument("--cache", default="experiments/exp_002_comparator_and_gate3/cache")
    ap.add_argument("--splits", default="experiments/exp_002_comparator_and_gate3/splits")
    ap.add_argument("--results", default="experiments/exp_002_comparator_and_gate3/results")
    args = ap.parse_args()

    cache, res = Path(args.cache), Path(args.results)
    dev = torch.device("cuda")
    protos_d = torch.load(cache / "protos.pt", map_location="cpu")
    protos = torch.nn.functional.normalize(protos_d["protos"].float(), dim=-1).to(dev)
    masks = T.bucket_masks(protos_d["counts"])
    e_pair = json.loads((Path(args.splits) / "e_pair_fit.json").read_text(encoding="utf-8"))

    model = PairwiseSpatialComparator().to(dev)
    ck = res / f"best_{args.variant}.pt"
    if not ck.is_file():
        ck = res / f"ckpt_{args.variant}.pt"
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"])
    model.eval()
    print(f"[diag] 载入 {ck}")

    ev = T.load_cache(cache, "val_rank_eval")
    rank = T.dev_ranking_acc(model, ev, protos, dev)
    print(f"[diag] eval 排序能力: acc_all={rank['acc_all']:.4f} "
          f"acc_wrong={rank['acc_wrong']:.4f}（n_wrong={rank['n_wrong']}）")

    cands = T.build_candidates(ev["logits"].numpy(), e_pair)
    deltas = T.deltas_for_candidates(model, ev["patches"], ev["z"].float(), protos, cands, dev)
    T_star = 1.85
    y = ev["y"].numpy()
    base_pred = ev["logits"].numpy().argmax(1)
    base_top1 = float((base_pred == y).mean())
    base_macro, _ = T.macro_f1(base_pred, y)

    rows = []
    for alpha in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
        r = T.evaluate_variant("diag", ev["logits"].numpy(), cands, deltas, y, alpha, T_star, masks, 0.0)
        rows.append({"alpha": alpha, "top1": r["top1"], "macro_f1": r["macro_f1"],
                     "d_top1": round(r["top1"] - base_top1, 4),
                     "d_macro": round(r["macro_f1"] - base_macro, 4)})
        print(f"  α={alpha:<5} top1={r['top1']:.4f} ({r['top1']-base_top1:+.4f}) "
              f"macroF1={r['macro_f1']:.4f} ({r['macro_f1']-base_macro:+.4f})")

    out = res / f"diag_{args.variant}.json"
    out.write_text(json.dumps({"variant": args.variant, "eval_rank_acc": rank,
                               "base_top1": round(base_top1, 4), "base_macro_f1": round(base_macro, 4),
                               "alpha_scan_on_eval_DIAGNOSTIC_ONLY": rows},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[diag] → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
