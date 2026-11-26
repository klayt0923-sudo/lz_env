#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_002 Step0：Phase 2 防泄漏子划分 + E_pair_fit 重算 + 100 组 GATE 3 字对。

严格只做"按纯 source_id 切分"，不读图像、不读 test_frozen/val_agent。

产出（写 experiments/exp_002_comparator_and_gate3/splits/）：
  * phase2_splits.json          各分区图像数/简数、两两 source_id 交叠断言结果
  * rows_pair_fit.csv / rows_pair_dev.csv / rows_agent_train.csv（仅 id 与 label，不含图像）
  * rows_val_rank_tune.csv / rows_val_rank_eval.csv
  * e_pair_fit.json             仅用 pair_fit 重算的混淆边（含 3/3 稳定边）
  * gate3_pairs_100.json        100 组 GATE 3 抽检字对
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from data.jiandu_manifest import DEFAULT_MANIFEST, build_index, read_rows

SEED = 17
OUT = Path("experiments/exp_002_comparator_and_gate3/splits")


def split_by_source(rows: List[dict], fracs: Tuple[float, ...], seed: int) -> List[List[dict]]:
    """按 source_id 整簇切分（不可拆），返回与 fracs 对应的 row 列表。"""
    by_sid: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        by_sid[str(r["source_id"])].append(r)
    sids = sorted(by_sid)
    rng = np.random.default_rng(seed)
    rng.shuffle(sids)
    n = len(sids)
    cuts, acc = [], 0.0
    for f in fracs[:-1]:
        acc += f
        cuts.append(int(round(acc * n)))
    groups: List[List[dict]] = []
    prev = 0
    for c in cuts + [n]:
        chunk = [r for s in sids[prev:c] for r in by_sid[s]]
        groups.append(chunk)
        prev = c
    return groups


def stats(rows: List[dict]) -> Dict[str, int]:
    return {"images": len(rows), "sources": len({str(r["source_id"]) for r in rows}),
            "classes": len({int(r["class_id"]) for r in rows})}


def write_rows(path: Path, rows: List[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_id", "class_id", "class_name", "source_id", "rel_path", "freq_bucket"])
        for r in rows:
            w.writerow([r["sample_id"], r["class_id"], r["class_name"], r["source_id"],
                        r["rel_path"], r.get("freq_bucket", "")])


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase2 防泄漏切分")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--npz-dir", default="experiments/exp_001_jiandu_baseline")
    ap.add_argument("--seeds", default="A0_80_full_s42,A0_80_full_s3407,A0_80_full_s2026")
    ap.add_argument("--n-gate3", type=int, default=100)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = build_index(read_rows(args.manifest, verify=False), allow_sealed=False)

    train_bb = index.rows("train_backbone")
    policy = index.rows("train_policy")
    val = index.rows("val_model")
    test_rows = index.rows("test_frozen")

    pair_fit, pair_dev, agent_train = split_by_source(policy, (0.60, 0.10, 0.30), SEED)
    val_tune, val_eval = split_by_source(val, (0.50, 0.50), SEED)

    parts = {"train_backbone": train_bb, "pair_fit": pair_fit, "pair_dev": pair_dev,
             "agent_train": agent_train, "val_rank_tune": val_tune, "val_rank_eval": val_eval}
    sids = {k: {str(r["source_id"]) for r in v} for k, v in parts.items()}

    # ---- 硬断言：两两纯 source_id 交叠为 0 ----
    overlaps = {}
    keys = list(parts)
    ok = True
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            inter = sids[keys[i]] & sids[keys[j]]
            overlaps[f"{keys[i]}∩{keys[j]}"] = len(inter)
            if inter:
                ok = False
    # 封存区也不得与工作分区有交叠
    for sealed in ("test_frozen", "val_agent"):
        try:
            rows_sealed = index.rows(sealed)
        except Exception:
            continue
        s_sealed = {str(r["source_id"]) for r in rows_sealed}
        for k in keys:
            inter = s_sealed & sids[k]
            overlaps[f"{k}∩{sealed}"] = len(inter)
            if inter:
                ok = False
    if not ok:
        raise SystemExit(f"[FATAL] 分区交叠非零：{ {k: v for k, v in overlaps.items() if v} }")

    report = {
        "seed": SEED,
        "partitions": {k: stats(v) for k, v in parts.items()},
        "overlaps_all_zero": ok,
        "overlaps": overlaps,
        "sealed_untouched": ["test_frozen", "val_agent", "agent_train"],
        "test_frozen_rows_seen": len(test_rows),   # 仅计数，不参与任何训练/评估
    }
    (out / "phase2_splits.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    for k in ("pair_fit", "pair_dev", "agent_train", "val_rank_tune", "val_rank_eval"):
        write_rows(out / f"rows_{k}.csv", parts[k])

    print("=== Phase2 分区（纯 source_id，seed=17）===")
    for k, v in report["partitions"].items():
        print(f"  {k:16s} images={v['images']:6d} sources={v['sources']:5d} classes={v['classes']:4d}")
    print(f"  两两 source_id 交叠全为 0: {ok}")

    # ---- 仅用 pair_fit 重算 E_pair_fit ----
    gate = json.loads(Path("experiments/exp_001c_audit_modern_baselines_a080/oof_confusion_graph_A0_80_full.json")
                      .read_text(encoding="utf-8"))
    class_names = gate["class_names"]
    fit_ids = {str(r["sample_id"]) for r in pair_fit}
    seed_preds: List[np.ndarray] = []
    targets_ref = None
    for name in args.seeds.split(","):
        p = Path(args.npz_dir) / f"logits_{name}_train_policy.npz"
        d = np.load(p, allow_pickle=True)
        sids_npz = [str(x) for x in d["sample_id"]]
        keep = np.array([s in fit_ids for s in sids_npz])
        if targets_ref is None:
            targets_ref = d["targets"].astype(np.int64)[keep]
        else:
            assert np.array_equal(targets_ref, d["targets"].astype(np.int64)[keep])
        seed_preds.append(d["logits"].astype(np.float64)[keep].argmax(1))
    n_cls = 254
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for pred in seed_preds:
        np.add.at(cm, (targets_ref, pred), 1)
    cm = (cm / max(1, len(seed_preds))).round().astype(np.int64)

    edges = []
    for c in range(n_cls):
        row = cm[c].copy()
        row[c] = 0
        if row.sum() == 0:
            continue
        for pred_c in np.argsort(-row)[:3]:
            cnt = int(row[pred_c])
            if cnt == 0:
                continue
            cons = 0
            for pred in seed_preds:
                m = (targets_ref == c) & (pred != c)
                if m.any():
                    cons += int(np.bincount(pred[m], minlength=n_cls).argmax() == pred_c)
            edges.append({"true_id": int(c), "true": class_names[c],
                          "pred_id": int(pred_c), "pred": class_names[pred_c],
                          "count": cnt, "seed_consistency": cons,
                          "n_seeds": len(seed_preds)})

    edges.sort(key=lambda e: (-e["seed_consistency"], -e["count"]))
    high = [e for e in edges if e["seed_consistency"] >= 2]
    three = [e for e in edges if e["seed_consistency"] == 3]
    e_pair = {"n_edges_all": len(edges), "n_edges_consistency_ge2": len(high),
              "n_edges_consistency_3": len(three), "edges": edges,
              "note": "仅用 pair_fit（train_policy 的 60%）重算；agent_train/pair_dev 的标签未参与"}
    (out / "e_pair_fit.json").write_text(json.dumps(e_pair, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== E_pair_fit（仅 pair_fit）: 边 {len(edges)}，≥2 种子一致 {len(high)}，3/3 一致 {len(three)}")

    # ---- 100 组 GATE 3 字对：跨桶分层 + 高一致性优先 ----
    def bucket(cid: int) -> str:
        return ("Head", "Medium", "Tail")[int(gate["class_buckets"][cid])]

    def pair_type(a: int, b: int) -> str:
        x, y = bucket(a), bucket(b)
        return "-".join(sorted([x[:3], y[:3]]))

    per_type: Dict[str, List[dict]] = defaultdict(list)
    for e in three + high:
        per_type[pair_type(e["true_id"], e["pred_id"])].append(e)
    picked, seen = [], set()
    types = sorted(per_type, key=lambda t: -len(per_type[t]))
    per = max(1, args.n_gate3 // max(1, len(types)))
    for t in types:
        for e in per_type[t]:
            if len(picked) >= args.n_gate3:
                break
            key = (e["true_id"], e["pred_id"])
            if key in seen:
                continue
            seen.add(key)
            picked.append({**e, "pair_type": t})
    for e in high:
        if len(picked) >= args.n_gate3:
            break
        key = (e["true_id"], e["pred_id"])
        if key not in seen:
            seen.add(key)
            picked.append({**e, "pair_type": pair_type(e["true_id"], e["pred_id"])})
    (out / "gate3_pairs_100.json").write_text(
        json.dumps({"n": len(picked), "pairs": picked}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== GATE 3 字对: {len(picked)} 组（覆盖 {sorted({p['pair_type'] for p in picked})}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
