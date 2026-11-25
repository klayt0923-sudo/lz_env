#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_001b R0：离线复评（修正桶内 F1）+ Post-hoc Logit Adjustment 扫描。

输入：既有实验导出的 `logits_<exp>_{val_model,test_frozen}.npz`（含 targets/source_id/freq_bucket/resolution_bucket）
输出：`reeval_001b/<exp>.json` + 控制台表格；全部指标按 exp_001b 的严格口径重算：
  * 254×254 全局混淆矩阵 → per-class F1 → 按桶平均，恒等式断言 < 1e-10；
  * Natural（z + logπ）与 Balanced（argmax z）双口径；
  * Post-hoc LA：z_adj = z - τ·logπ，τ ∈ {0,0.1,…,1.0}，τ* 与 T 只在 val_model 上选；
  * Source-level Cluster Bootstrap（同一 source_id 的切片同进同出）。

用法（repo 根目录）：
    PYTHONPATH=. python scripts/reeval_exp001b_offline.py \
        --exp A0_100_nostop:train_full --exp A1_100:train_full \
        --exp A1_80_s42:train_backbone --exp A1_80_s3407:train_backbone \
        --outdir experiments/exp_001b_ce_baseline_3seed
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from data.jiandu_manifest import DEFAULT_MANIFEST, build_index, class_counts, read_rows
from utils.metrics import (class_buckets_from_train_counts, compute_all_metrics,
                           negative_log_likelihood, paired_source_cluster_bootstrap,
                           softmax as np_softmax)

NUM_CLASSES = 254


def load_npz(path: Path) -> Dict[str, np.ndarray]:
    d = np.load(path, allow_pickle=True)
    return {
        "logits": d["logits"].astype(np.float64),
        "targets": d["targets"].astype(np.int64),
        "freq": [str(x) for x in d["freq_bucket"]],
        "res": [str(x) for x in d["resolution_bucket"]],
        "source_id": [str(x) for x in d["source_id"]],
        "sample_id": [str(x) for x in d["sample_id"]],
    }


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    best_nll, best_t = float("inf"), 1.0
    for t in np.linspace(0.5, 5.0, 181):
        nll = negative_log_likelihood(np_softmax(logits / t), targets)
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t


def eval_with(logits: np.ndarray, npz: Dict[str, np.ndarray], log_prior: np.ndarray,
              class_buckets: np.ndarray, train_counts: Sequence[int], gamma: float,
              temperature: float = 1.0) -> Dict[str, object]:
    m = compute_all_metrics(logits / temperature, npz["targets"], [f"c{i}" for i in range(NUM_CLASSES)],
                            npz["freq"], npz["res"], log_prior=log_prior, gamma=gamma,
                            num_classes=NUM_CLASSES, class_buckets=class_buckets,
                            class_train_counts=train_counts)
    return {k: v for k, v in m.items() if not k.startswith("_")}


def main() -> int:
    ap = argparse.ArgumentParser(description="exp_001b 离线复评 + Post-hoc LA 扫描")
    ap.add_argument("--exp", action="append", required=True, help="name:train_split")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--src-dir", default="experiments/exp_001_jiandu_baseline",
                    help="既有 npz 所在目录")
    ap.add_argument("--outdir", default="experiments/exp_001b_ce_baseline_3seed")
    ap.add_argument("--tau-grid", default="0.0:1.0:0.1")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--pair-a", default="", help="Cluster Bootstrap 的 A 实验名")
    ap.add_argument("--pair-b", default="", help="Cluster Bootstrap 的 B 实验名")
    args = ap.parse_args()

    src = Path(args.src_dir)
    outdir = Path(args.outdir) / "reeval"
    outdir.mkdir(parents=True, exist_ok=True)

    lo, hi, step = [float(x) for x in args.tau_grid.split(":")]
    taus = [round(lo + i * step, 3) for i in range(int(round((hi - lo) / step)) + 1)]

    rows = read_rows(args.manifest, verify=False)
    index = build_index(rows, allow_sealed=False)

    results: Dict[str, object] = {"taus": taus, "experiments": {}}
    print(f"{'exp':<16}{'split':<14}{'Top1':>7}{'MacroF1':>9}{'Head':>7}{'Med':>7}{'Tail':>7}"
          f"{'NatF1':>8}{'ECE':>7}{'NLL':>7}{'tau*':>6}{'T*':>6}{'testF1@tau*':>12}")
    for spec in args.exp:
        name, split = spec.split(":")
        vp = src / f"logits_{name}_val_model.npz"
        tp = src / f"logits_{name}_test_frozen.npz"
        if not (vp.is_file() and tp.is_file()):
            print(f"[skip] {name}: 缺 npz（{vp.name} / {tp.name}）")
            continue

        train_counts = class_counts(index.rows(split))
        buckets = class_buckets_from_train_counts(train_counts)
        priors = np.asarray(train_counts, dtype=np.float64)
        priors = priors / priors.sum()
        log_prior = np.log(np.clip(priors, 1e-12, None))

        val, test = load_npz(vp), load_npz(tp)

        # 基线（τ=0）：balanced / natural 双口径
        base_bal = eval_with(test["logits"], test, log_prior, buckets, train_counts, gamma=0.0)
        base_nat = eval_with(test["logits"], test, log_prior, buckets, train_counts, gamma=1.0)

        # Post-hoc τ 扫描：只在 val 上选 τ*（约束 Head/Medium 回撤 <= 0.5pp）
        sweep: List[Dict[str, float]] = []
        base_val = eval_with(val["logits"], val, log_prior, buckets, train_counts, gamma=0.0)
        for tau in taus:
            adj = val["logits"] - tau * log_prior[None, :]
            m = eval_with(adj, val, log_prior, buckets, train_counts, gamma=0.0)
            sweep.append({"tau": tau, "val_top1": round(m["balanced_top1"], 4),
                          "val_macro_f1": round(m["balanced_macro_f1"], 4),
                          "val_f1_head": round(m["f1_head"], 4),
                          "val_f1_medium": round(m["f1_medium"], 4),
                          "val_f1_tail": round(m["f1_tail"], 4)})

        ok = [s for s in sweep
              if s["val_f1_head"] >= base_val["f1_head"] - 0.005
              and s["val_f1_medium"] >= base_val["f1_medium"] - 0.005]
        pick = max(ok or sweep, key=lambda s: s["val_macro_f1"])
        tau_star = pick["tau"]

        adj_test = test["logits"] - tau_star * log_prior[None, :]
        T = fit_temperature(val["logits"] - tau_star * log_prior[None, :], val["targets"])
        post = eval_with(adj_test, test, log_prior, buckets, train_counts, gamma=0.0, temperature=T)

        rec = {
            "train_split": split, "tau_star": tau_star, "T_star": round(T, 3),
            "tau_sweep_val": sweep,
            "test_balanced_tau0": base_bal,
            "test_natural_tau0": base_nat,
            "test_posthoc_la": post,
            "delta_macro_f1_posthoc": round(post["balanced_macro_f1"] - base_bal["balanced_macro_f1"], 4),
            "delta_tail_posthoc": round(post["f1_tail"] - base_bal["f1_tail"], 4),
            "delta_head_posthoc": round(post["f1_head"] - base_bal["f1_head"], 4),
        }
        (outdir / f"{name}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        results["experiments"][name] = {k: v for k, v in rec.items() if k != "tau_sweep_val"}

        print(f"{name:<16}{split:<14}{base_bal['balanced_top1']:>7.4f}{base_bal['balanced_macro_f1']:>9.4f}"
              f"{base_bal['f1_head']:>7.4f}{base_bal['f1_medium']:>7.4f}{base_bal['f1_tail']:>7.4f}"
              f"{base_nat['balanced_macro_f1']:>8.4f}{base_bal['ece']:>7.4f}{base_bal['nll']:>7.4f}"
              f"{tau_star:>6.2f}{T:>6.2f}{post['balanced_macro_f1']:>12.4f}")
        print(f"{'':16}{'  └ 3×3 跨桶':<14}{base_bal['cross_bucket_cm']}")
        print(f"{'':16}{'  └ identity err':<14}{base_bal['bucket_identity_error']:.2e}"
              f"   tail_sub={json.dumps(base_bal.get('tail_sub_buckets', {}), ensure_ascii=False)}")

    # Source-level paired cluster bootstrap
    if args.pair_a and args.pair_b:
        pa = src / f"logits_{args.pair_a}_test_frozen.npz"
        pb = src / f"logits_{args.pair_b}_test_frozen.npz"
        if pa.is_file() and pb.is_file():
            A, B = load_npz(pa), load_npz(pb)
            assert np.array_equal(A["sample_id"], B["sample_id"]), "样本顺序不一致"
            bs = paired_source_cluster_bootstrap(A["targets"], A["logits"].argmax(1),
                                                 B["logits"].argmax(1), A["source_id"],
                                                 NUM_CLASSES, args.n_boot)
            results["cluster_bootstrap"] = {"a": args.pair_a, "b": args.pair_b, **bs}
            print(f"\n[cluster-bootstrap] {args.pair_b} − {args.pair_a}: "
                  f"ΔTop1={bs['top1']['delta_b_minus_a']:+.4f} CI={bs['top1']['ci95']} "
                  f"p={bs['top1']['p_two_sided']}; "
                  f"ΔMacroF1={bs['macro_f1']['delta_b_minus_a']:+.4f} CI={bs['macro_f1']['ci95']} "
                  f"p={bs['macro_f1']['p_two_sided']} (clusters={bs['n_clusters']})")

    out = Path(args.outdir) / "reeval_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[reeval] → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
