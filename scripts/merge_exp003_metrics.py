#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_003 终稿汇总：全变体指标 + 保守概率混合（GATE C）+ Tool Oracle 复核。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from data.jiandu_dataset import resolution_bucket
from data.jiandu_manifest import DEFAULT_MANIFEST, build_index, class_counts, read_rows
from utils.metrics import class_buckets_from_train_counts, compute_all_metrics

NUM_CLASSES = 254
GS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def rows_of(index, split: str, splits_dir: Path) -> List[dict]:
    all_rows = {}
    for sp in ("train_backbone", "train_policy", "val_model"):
        for r in index.rows(sp):
            all_rows[r["sample_id"]] = r
    out = []
    with (splits_dir / f"rows_{split}.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            m = dict(all_rows.get(r["sample_id"], {}))
            m.update(r)
            out.append(m)
    return out


def metrics(logits: np.ndarray, y: np.ndarray, rows: List[dict], counts: List[int]) -> Dict[str, object]:
    freq = [r.get("freq_bucket") or "Medium" for r in rows]
    res = []
    for r in rows:
        if r.get("resolution_bucket"):
            res.append(r["resolution_bucket"])
        elif r.get("width"):
            res.append(resolution_bucket(int(r["width"]), int(r["height"])))
        else:
            res.append("96_160")
    prior = np.asarray(counts, dtype=np.float64)
    prior = np.log(np.clip(prior / prior.sum(), 1e-12, None))
    m = compute_all_metrics(logits, y, [f"c{i}" for i in range(NUM_CLASSES)], freq, res,
                            log_prior=prior, gamma=0.0, num_classes=NUM_CLASSES,
                            class_buckets=class_buckets_from_train_counts(counts),
                            class_train_counts=counts)
    return {k: v for k, v in m.items() if not k.startswith("_")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="experiments/exp_003_complementary_evidence_probes/results")
    ap.add_argument("--splits", default="experiments/exp_002_comparator_and_gate3/splits")
    ap.add_argument("--cache", default="experiments/exp_002_comparator_and_gate3/cache")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    args = ap.parse_args()

    res, spl, cache = Path(args.results), Path(args.splits), Path(args.cache)
    index = build_index(read_rows(args.manifest, verify=False), allow_sealed=False)
    counts = class_counts(index.rows("train_backbone"))
    ev_rows = rows_of(index, "val_rank_eval", spl)
    tune_rows = rows_of(index, "val_rank_tune", spl)

    # B0 从 exp_002 缓存取，按 sample_id 对齐
    def b0(split: str, rows: List[dict]):
        c = torch.load(cache / f"{split}.pt", map_location="cpu")
        ids = [str(s) for s in c["sample_id"]]
        z = c["logits"].numpy().astype(np.float32)
        pos = {s: i for i, s in enumerate(ids)}
        keep = [pos[r["sample_id"]] for r in rows]
        return z[keep], c["y"].numpy()[keep]

    z_tune, y_tune = b0("val_rank_tune", tune_rows)
    z_ev, y_ev = b0("val_rank_eval", ev_rows)
    print(f"[B0] tune={len(y_tune)} eval={len(y_ev)}")

    out: Dict[str, object] = {"B0": metrics(z_ev, y_ev, ev_rows, counts)}
    print(f"[B0] top1={out['B0']['balanced_top1']:.4f} macro={out['B0']['balanced_macro_f1']:.4f}")

    variants = [p.stem.replace("logits_", "").replace("_tune", "")
                for p in sorted(res.glob("logits_*.npz")) if not p.stem.endswith("_tune")]
    fusion = {}
    for name in variants:
        if name == "B0":
            continue
        e = np.load(res / f"logits_{name}.npz")
        t = np.load(res / f"logits_{name}_tune.npz")
        le, lt = e["logits"].astype(np.float32), t["logits"].astype(np.float32)
        out[name] = metrics(le, e["targets"], ev_rows, counts)
        print(f"[{name}] top1={out[name]['balanced_top1']:.4f} macro={out[name]['balanced_macro_f1']:.4f}")

        # 保守概率混合：g 只在 tune 选
        p_b0_t, p_x_t = softmax(z_tune), softmax(lt)
        p_b0_e, p_x_e = softmax(z_ev), softmax(le)
        best = (-1, 0.0, None)
        for g in GS:
            pt = (1 - g) * p_b0_t + g * p_x_t
            m = metrics(np.log(np.clip(pt, 1e-12, None)), y_tune, tune_rows, counts)
            if m["balanced_macro_f1"] > best[0]:
                best = (m["balanced_macro_f1"], g, m)
        g_star = best[1]
        pe = (1 - g_star) * p_b0_e + g_star * p_x_e
        m_ev = metrics(np.log(np.clip(pe, 1e-12, None)), y_ev, ev_rows, counts)
        pred_b0 = z_ev.argmax(1)
        pred_f = pe.argmax(1)
        w2c = int(((pred_b0 != y_ev) & (pred_f == y_ev)).sum())
        c2w = int(((pred_b0 == y_ev) & (pred_f != y_ev)).sum())
        fusion[name] = {"g_star": g_star, "tune_macro_at_g": round(best[0], 4),
                        "eval": {"top1": m_ev["balanced_top1"], "macro_f1": m_ev["balanced_macro_f1"],
                                 "f1_head": m_ev["f1_head"], "f1_medium": m_ev["f1_medium"],
                                 "f1_tail": m_ev["f1_tail"], "identity_err": m_ev["bucket_identity_error"]},
                        "wrong2correct": w2c, "correct2wrong": c2w, "net": w2c - c2w,
                        "gate_c_pass": bool((g_star > 0) and (w2c > c2w))}
        print(f"   fusion g*={g_star}: top1={m_ev['balanced_top1']:.4f} macro={m_ev['balanced_macro_f1']:.4f} "
              f"W→C={w2c} C→W={c2w} net={w2c-c2w}")

    final = {"eval_variants": out, "conservative_fusion": fusion,
             "note": "B0 = A0_80_full(seed42) frozen; val_rank_eval 为 Development Evaluation Set"}
    (res / "stage23_final.json").write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {res/'stage23_final.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
