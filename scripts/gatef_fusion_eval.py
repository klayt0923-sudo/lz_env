#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_004 Stage C-3：GATE F 数值化 —— MLLM 三选一 vs CV 专家对比 + 保质量 Tier-3 融合。

输入：`results/mllm_eval_probs.json`（MLLM 在三选一上的概率）+ exp_002/003 的 CV 概率。
输出：`results/stage_c_gatef_fusion.json`
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

NUM_CLASSES = 254


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def macro_f1(pred: np.ndarray, y: np.ndarray, n_cls: int = NUM_CLASSES):
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm).astype(np.float64)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)
    return float(f1.mean()), f1


def mass_preserving_fuse(p_base: np.ndarray, cand: List[int], p_mllm: np.ndarray, g: float) -> np.ndarray:
    p_out = p_base.copy()
    m_c = float(p_base[cand].sum())
    if m_c <= 1e-12:
        return p_out
    q = p_base[cand] / m_c
    p_out[cand] = m_c * ((1 - g) * q + g * p_mllm)
    assert abs(float(p_out.sum()) - 1.0) < 1e-6, p_out.sum()
    return p_out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="experiments/exp_004_mllm_lora_and_ensemble_audit/results")
    ap.add_argument("--exp3", default="experiments/exp_003_complementary_evidence_probes/results")
    ap.add_argument("--splits", default="experiments/exp_002_comparator_and_gate3/splits")
    ap.add_argument("--cache", default="experiments/exp_002_comparator_and_gate3/cache")
    ap.add_argument("--out", default="experiments/exp_004_mllm_lora_and_ensemble_audit/results")
    args = ap.parse_args()

    res = Path(args.results)
    out = Path(args.out)
    probs = json.loads((res / "mllm_eval_probs.json").read_text(encoding="utf-8"))

    # CV 概率：B0 + S1 + HR2-336 + S3（对齐到 cache 顺序）
    c = torch.load(Path(args.cache) / "val_rank_eval.pt", map_location="cpu")
    ids = [str(s) for s in c["sample_id"]]
    pos = {s: i for i, s in enumerate(ids)}
    p_b0 = softmax(c["logits"].numpy().astype(np.float32))
    parts = [p_b0]
    for nm in ("S1", "HR2-336", "S3"):
        p = Path(args.exp3) / f"logits_{nm}.npz"
        d = np.load(p)
        lg, ids2 = d["logits"].astype(np.float32), [str(s) for s in d["sample_id"]]
        if ids2 != ids:
            m = {s: i for i, s in enumerate(ids2)}
            lg = lg[[m[s] for s in ids]]
        parts.append(softmax(lg))
    p_cv = sum(parts) / len(parts)
    y_all = c["y"].numpy()

    by_task: Dict[str, List[dict]] = {"A": [], "B": []}
    for r in probs:
        by_task[r["task"]].append(r)

    outd: Dict[str, object] = {}
    for task, rows in by_task.items():
        if not rows:
            continue
        idx = [pos[r["query_sid"]] for r in rows]
        y = y_all[idx]
        m_acc = float(np.mean([int(np.argmax(r["p"])) == (r["cands"].index(r["y"])) for r in rows]))
        cv_pred_acc = []
        for r in rows:
            i = pos[r["query_sid"]]
            cv_pred_acc.append(int(p_cv[i].argmax() == r["y"]))
        base_acc = float(np.mean(cv_pred_acc))

        best = None
        for g in np.round(np.arange(0.0, 0.81, 0.1), 2):
            preds = []
            for r in rows:
                i = pos[r["query_sid"]]
                pf = mass_preserving_fuse(p_cv[i], r["cands"], np.asarray(r["p"], dtype=np.float64), float(g))
                preds.append(int(pf.argmax()))
            acc = float(np.mean([p == y[k] for k, p in enumerate(preds)]))
            mf, _ = macro_f1(np.asarray(preds), y)
            w2c = int(sum((p_cv[idx[k]].argmax() != y[k]) and (preds[k] == y[k]) for k in range(len(y))))
            c2w = int(sum((p_cv[idx[k]].argmax() == y[k]) and (preds[k] != y[k]) for k in range(len(y))))
            rec = {"g": float(g), "top1": round(acc, 4), "macro_f1": round(mf, 4),
                   "rescue": w2c, "damage": c2w, "net": w2c - c2w}
            if best is None or rec["macro_f1"] > best["macro_f1"]:
                best = rec
        outd[f"Task{task}"] = {"n": len(rows), "mllm_acc": round(m_acc, 4), "cv_base_acc": round(base_acc, 4),
                               "best_fusion": best, "cand_coverage": len(rows)}
        print(f"[gateF] Task{task}: n={len(rows)} MLLM={m_acc:.4f} CV={base_acc:.4f} best={best}")

    (out / "stage_c_gatef_fusion.json").write_text(json.dumps(outd, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[gateF] → {out/'stage_c_gatef_fusion.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
