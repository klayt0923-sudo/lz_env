#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_004：构建 MLLM 多图三选一数据集（Task A = Top3(B0)，Task B = Top3(FusedCV)）。

零泄漏：Query 仅来自 `pair_fit`（train_policy 的 60%），范例仅来自 `train_backbone` 的 Medoid。
严禁任何汉字 / Unicode / 类别名 / 频率 / 模型预测 出现在 prompt 或元数据中（本文件不写 prompt）。

产出（`experiments/exp_004_mllm_lora_and_ensemble_audit/data/`）：
  task_A.jsonl / task_B.jsonl       训练样本（含 hard_group）
  eval_pair_dev.jsonl               固定评估清单（pair_dev）
  eval_val_rank_eval.jsonl          固定评估清单（val_rank_eval）
  dataset_stats.json                覆盖率和 H1/H2/H3 分布
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

NUM_CLASSES = 254


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def read_split_rows(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="experiments/exp_002_comparator_and_gate3/splits")
    ap.add_argument("--cache", default="experiments/exp_002_comparator_and_gate3/cache")
    ap.add_argument("--exp3", default="experiments/exp_003_complementary_evidence_probes/results")
    ap.add_argument("--bank", default="experiments/exp_003_complementary_evidence_probes/bank/exemplar_bank.pt")
    ap.add_argument("--manifest", default="experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz")
    ap.add_argument("--out", default="experiments/exp_004_mllm_lora_and_ensemble_audit/data")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--easy-frac", type=float, default=0.0, help=">0 时按该比例把两个干扰项换成随机类（降低难度）")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    from data.jiandu_manifest import build_index, read_rows

    index = build_index(read_rows(args.manifest, verify=False), allow_sealed=False)
    all_rows = {}
    for sp in ("train_backbone", "train_policy", "val_model"):
        for r in index.rows(sp):
            all_rows[r["sample_id"]] = r

    bank = torch.load(args.bank, map_location="cpu")
    med_by_class: Dict[int, List[str]] = defaultdict(list)
    for cls, sid in zip(bank["class"].tolist(), bank["sample_id"]):
        med_by_class[int(cls)].append(str(sid))
    for c in med_by_class:
        med_by_class[c] = sorted(med_by_class[c])[:3]

    # 概率来源：B0（缓存） + FusedCV（B0+S1+HR2-336+S3 等权，来自 exp_003 npz）
    def load_npz(p: Path):
        d = np.load(p)
        return d["logits"].astype(np.float32), d["targets"], [str(s) for s in d["sample_id"]]

    c = torch.load(Path(args.cache) / "val_rank_eval.pt", map_location="cpu")
    e3 = Path(args.exp3)

    def fused_probs_for(split: str, sids: List[str]):
        """返回 {sid: (p_b0, p_fused)}；split ∈ {train_policy, val_model} 对应的 exp_003 npz。"""
        name = {"train_policy": "pair_fit", "val_model": "val_rank_eval",
                "pair_dev": "pair_dev"}[split]
        b0 = torch.load(Path(args.cache) / f"{name}.pt", map_location="cpu")
        ids = [str(s) for s in b0["sample_id"]]
        p_b0 = softmax(b0["logits"].numpy().astype(np.float32))
        parts = [p_b0]
        split_tag = {"pair_fit": "pair_fit", "pair_dev": "pair_dev"}.get(name, "val_rank_eval")
        for nm in ("S1", "HR2-336", "S3"):
            cands = [Path("experiments/exp_004_mllm_lora_and_ensemble_audit/results") / f"logits_{nm}_{split_tag}.npz",
                     e3 / f"logits_{nm}.npz"]
            path = next((q for q in cands if q.is_file()), None)
            if path is None:
                continue
            lg, tg, ids2 = load_npz(path)
            if ids2 != ids:
                pos = {s_: i for i, s_ in enumerate(ids2)}
                missing = [s_ for s_ in ids if s_ not in pos]
                if missing:
                    print(f"[data] 跳过专家 {nm}（{path.name} 缺 {len(missing)} 个样本）")
                    continue
                lg = lg[[pos[s_] for s_ in ids]]
            parts.append(softmax(lg))
        p_f = sum(parts) / len(parts)
        return {s: (p_b0[i], p_f[i]) for i, s in enumerate(ids)}

    def build_items(split: str, rows: List[dict], task: str, probs_map, use_rand_medoid: bool,
                    hard_groups: bool) -> List[dict]:
        items = []
        for r in rows:
            sid = r["sample_id"]
            if sid not in probs_map:
                continue
            pb0, pf = probs_map[sid]
            p = pb0 if task == "A" else pf
            top3 = list(np.argsort(-p)[:3])
            y = int(r["class_id"])
            if args.easy_frac > 0 and split == "train_policy" and rng.random() < args.easy_frac:
                others = [c for c in range(NUM_CLASSES) if c != y]
                top3 = [int(y)] + [int(c) for c in rng.choice(others, size=2, replace=False)]
                rng.shuffle(top3)
            if y not in top3:
                continue
            cands = [int(x) for x in top3]
            y_slot = cands.index(y)
            if hard_groups:
                order_b0 = np.argsort(-pb0)
                margin = float(pb0[order_b0[0]] - pb0[order_b0[1]])
                b0_wrong = int(order_b0[0]) != y
                f_wrong = int(np.argmax(pf)) != y
                if b0_wrong and f_wrong:
                    grp = "H1B"
                elif b0_wrong:
                    grp = "H1"
                elif margin < 0.35:          # B0 对但 margin 小 → H2
                    grp = "H2"
                else:                        # 稳定正确 → H3
                    grp = "H3"
            else:
                grp = "eval"
            meds = []
            for cc in cands:
                lst = med_by_class.get(cc, [])
                if not lst:
                    break
                if use_rand_medoid:
                    meds.append(str(rng.choice(lst)))
                else:
                    meds.append(lst[0])
            if len(meds) != 3:
                continue
            items.append({"query_sid": sid, "query_rel": r["rel_path"], "y": y, "cands": cands,
                          "y_slot": y_slot, "task": task, "group": grp,
                          "cand_rel": [all_rows[m]["rel_path"] for m in meds],
                          "cand_sid": meds})
        return items

    # ---- 训练集：pair_fit，Task A + Task B，H1B/H1/H3 采样 ----
    pair_rows = read_split_rows(Path(args.splits) / "rows_pair_fit.csv")
    probs_pair = fused_probs_for("train_policy", [r["sample_id"] for r in pair_rows])
    taskA = build_items("train_policy", pair_rows, "A", probs_pair, use_rand_medoid=True, hard_groups=True)
    taskB = build_items("train_policy", pair_rows, "B", probs_pair, use_rand_medoid=True, hard_groups=True)
    print(f"[data] pair_fit 覆盖：TaskA={len(taskA)}/{len(pair_rows)} TaskB={len(taskB)}/{len(pair_rows)}")

    def sample_mix(items: List[dict], n_total: int) -> List[dict]:
        by = defaultdict(list)
        for it in items:
            by[it["group"]].append(it)
        out_items = []
        # 40% H1（含 H1B 优先）/ 40% H2（用 H1 与 H3 之间随机，此处以 H3 与 H1 混合近拟）/ 20% H3
        want = {"H1B": int(n_total * 0.25), "H1": int(n_total * 0.15),
                "H2": int(n_total * 0.40), "H3": int(n_total * 0.20)}
        for g, k in want.items():
            pool = by.get(g, [])
            if not pool:
                continue
            pick = rng.choice(len(pool), size=min(k, len(pool)), replace=False)
            out_items.extend(pool[int(i)] for i in pick)
        return out_items

    ap.add_argument = None  # noqa
    up = getattr(args, "n_train", 0)
    train = sample_mix(taskA + taskB, up) if up else (taskA + taskB)
    with (out / f"train{args.tag}.jsonl").open("w", encoding="utf-8") as fh:
        for it in train:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")

    # ---- 评估集：pair_dev + val_rank_eval（确定 medoid #0，不采样） ----
    for name, split_csv in (("eval_pair_dev", "rows_pair_dev.csv"), ("eval_val_rank_eval", "rows_val_rank_eval.csv")):
        rows = read_split_rows(Path(args.splits) / split_csv)
        src = "pair_dev" if "pair_dev" in name else ("train_policy" if "pair" in name else "val_model")
        pm = fused_probs_for(src, [r["sample_id"] for r in rows])
        evA = build_items("val_model", rows, "A", pm, use_rand_medoid=False, hard_groups=True)
        evB = build_items("val_model", rows, "B", pm, use_rand_medoid=False, hard_groups=True)
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for it in evA + evB:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")
        print(f"[data] {name}: TaskA={len(evA)} TaskB={len(evB)} (rows={len(rows)})")

    stats = {"train": {"n": len(train), "group": dict(Counter(it["group"] for it in train)),
                       "task": dict(Counter(it["task"] for it in train))},
             "coverage": {"pair_fit_rows": len(pair_rows), "taskA_covered": len(taskA),
                          "taskB_covered": len(taskB)}}
    (out / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[data] → {out}  stats={json.dumps(stats['train'], ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
