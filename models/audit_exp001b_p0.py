#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_001c Step 1：P0 硬审计（双口径 / Post-hoc τ / 步数与 LR 轨迹 / 显著性 / 效率口径）。

产出 `audit_p0.json` 与控制台表格，覆盖 SPEC §3.1 的 P0-1 / P0-2 / P0-3。

用法（repo 根目录）：
    PYTHONPATH=. python scripts/audit_exp001b_p0.py --outdir experiments/exp_001c_audit_modern_baselines_a080
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from data.jiandu_manifest import DEFAULT_MANIFEST, build_index, class_counts, read_rows
from utils.metrics import (class_buckets_from_train_counts, compute_all_metrics,
                           expected_calibration_error, negative_log_likelihood,
                           per_class_f1_from_cm, confusion_matrix, softmax as np_softmax)

NUM_CLASSES = 254
BUCKETS = ("Head", "Medium", "Tail")


# --------------------------------------------------------------------------- #
# P0-1a 合成单元测试
# --------------------------------------------------------------------------- #
def dual_regime_unit_tests() -> Dict[str, object]:
    logits_a = np.array([[5.0, 4.5, 0.0], [4.2, 4.0, 0.0]], dtype=np.float64)
    counts_a = np.array([2000.0, 20.0, 100.0], dtype=np.float64)
    log_pi = np.log(counts_a / counts_a.sum())
    pred_nat = logits_a.argmax(axis=1)
    pred_bal = (logits_a - log_pi[None, :]).argmax(axis=1)
    test_a = {"flipped": int((pred_nat != pred_bal).sum()), "py_pred": pred_nat.tolist(),
              "bal_pred": pred_bal.tolist(),
              "passed": bool(not np.array_equal(pred_nat, pred_bal))}

    logits_b = np.array([[20.0, 1.0, 0.0], [1.0, 20.0, 0.0]], dtype=np.float64)
    pred_nat_b = logits_b.argmax(axis=1)
    pred_bal_b = (logits_b - log_pi[None, :]).argmax(axis=1)
    test_b = {"flipped": int((pred_nat_b != pred_bal_b).sum()),
              "passed": bool(np.array_equal(pred_nat_b, pred_bal_b))}
    return {"test_A": test_a, "test_B": test_b,
            "all_passed": bool(test_a["passed"] and test_b["passed"])}


# --------------------------------------------------------------------------- #
# P0-1b 真实模型双口径审计
# --------------------------------------------------------------------------- #
def load_npz(path: Path) -> Dict[str, np.ndarray]:
    d = np.load(path, allow_pickle=True)
    return {"logits": d["logits"].astype(np.float64), "targets": d["targets"].astype(np.int64),
            "freq": [str(x) for x in d["freq_bucket"]],
            "res": [str(x) for x in d["resolution_bucket"]],
            "source_id": [str(x) for x in d["source_id"]],
            "sample_id": [str(x) for x in d["sample_id"]]}


def dual_regime_real(name: str, npz: Dict[str, np.ndarray], log_prior: np.ndarray,
                     gamma: float) -> Dict[str, object]:
    z = npz["logits"]
    if gamma == 0.0:
        nat = z.argmax(1)
        bal = (z - log_prior[None, :]).argmax(1)
    else:
        bal = z.argmax(1)
        nat = (z + log_prior[None, :]).argmax(1)
    flipped = nat != bal
    freq = np.asarray(npz["freq"])
    by_bucket = {b: int((flipped & (freq == b)).sum()) for b in BUCKETS}
    sample_deltas = (z[0, :] - log_prior) - z[0, :]
    return {
        "gamma": gamma,
        "log_prior_min": float(log_prior.min()), "log_prior_max": float(log_prior.max()),
        "log_prior_std": float(log_prior.std()),
        "flips": int(flipped.sum()), "flip_rate": float(flipped.mean()),
        "flips_by_bucket": by_bucket,
        "first5": [{
            "idx": i,
            "nat_top1": int(nat[i]), "bal_top1": int(bal[i]),
            "z_top1_logit": round(float(z[i].max()), 4),
            "nat_bal_diff_at_top1": round(float((z[i] + 0 * log_prior).max() - (z[i] - log_prior).max()), 4),
        } for i in range(min(5, len(nat)))],
        "prior_effect_on_first_sample": round(float(sample_deltas.max() - sample_deltas.min()), 4),
    }


# --------------------------------------------------------------------------- #
# P0-1c Post-hoc τ 扫描
# --------------------------------------------------------------------------- #
def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.5, 5.0, 181):
        nll = negative_log_likelihood(np_softmax(logits / t), targets)
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t


def metrics_at(logits: np.ndarray, npz: Dict[str, np.ndarray], log_prior: np.ndarray,
               buckets: np.ndarray, train_counts: List[int], tau: float, T: float) -> Dict[str, object]:
    adj = (logits - tau * log_prior[None, :]) / T
    m = compute_all_metrics(adj, npz["targets"], [f"c{i}" for i in range(NUM_CLASSES)],
                            npz["freq"], npz["res"], log_prior=log_prior, gamma=0.0,
                            num_classes=NUM_CLASSES, class_buckets=buckets,
                            class_train_counts=train_counts)
    return {k: v for k, v in m.items() if not k.startswith("_")}


def posthoc_tau_table(name: str, val: Dict[str, np.ndarray], test: Dict[str, np.ndarray],
                      log_prior: np.ndarray, buckets: np.ndarray, train_counts: List[int],
                      taus=(0.0, 0.2, 0.5, 1.0)) -> List[Dict[str, object]]:
    rows = []
    for tau in taus:
        T = fit_temperature(val["logits"] - tau * log_prior[None, :], val["targets"])
        v = metrics_at(val["logits"], val, log_prior, buckets, train_counts, tau, T)
        t = metrics_at(test["logits"], test, log_prior, buckets, train_counts, tau, T)
        rows.append({
            "exp": name, "tau": tau, "T_tau": round(T, 3),
            "val_top1": round(v["balanced_top1"], 4), "val_macro_f1": round(v["balanced_macro_f1"], 4),
            "val_head": round(v["f1_head"], 4), "val_medium": round(v["f1_medium"], 4),
            "val_tail": round(v["f1_tail"], 4),
            "test_top1": round(t["balanced_top1"], 4), "test_macro_f1": round(t["balanced_macro_f1"], 4),
            "test_head": round(t["f1_head"], 4), "test_medium": round(t["f1_medium"], 4),
            "test_tail": round(t["f1_tail"], 4),
            "test_nll": round(t["nll"], 4), "test_ece": round(t["ece"], 4),
        })
    return rows


# --------------------------------------------------------------------------- #
# P0-2 步数 / LR 轨迹审计
# --------------------------------------------------------------------------- #
def _parse_section(name: str, text: str) -> Dict[str, object]:
    m = re.search(r"steps/epoch=(\d+) total_steps=(\d+)", text)
    steps_per_epoch = int(m.group(1)) if m else None
    total_steps = int(m.group(2)) if m else None
    m2 = re.search(r"bs/卡=(\d+) accum=(\d+) world=(\d+)", text)
    micro, accum, world = (int(m2.group(1)), int(m2.group(2)), int(m2.group(3))) if m2 else (None, None, 1)
    lrs = []
    for line in text.splitlines():
        mm = re.search(r"\[train\] epoch=(\d+) step=(\d+) loss=[\d.]+ lr_bb=([\d.eE+-]+)", line)
        if mm:
            lrs.append((int(mm.group(1)), int(mm.group(2)), float(mm.group(3))))
    picks = {}
    for target_epoch in (0, 4, 9, 14):
        seg = [(st, lr) for (e, st, lr) in lrs if e == target_epoch]
        if seg:
            picks[f"epoch_{target_epoch + 1}"] = {
                "lr_first": round(seg[0][1], 10), "lr_mid": round(seg[len(seg) // 2][1], 10),
                "lr_last": round(seg[-1][1], 10),
                "steps_logged": len(seg), "step_first": seg[0][0], "step_last": seg[-1][0]}
    return {
        "steps_per_epoch_from_log": steps_per_epoch, "total_steps_from_log": total_steps,
        "world": world, "micro_batch": micro, "grad_accum": accum,
        "effective_batch": (micro * accum * world) if micro else None,
        "lr_trajectory": picks,
        "train_log_lines": len(lrs),
    }


def audit_steps_and_lr(log_dir: Path, combined_log: Path | None = None) -> Dict[str, object]:
    out: Dict[str, object] = {"experiments": {}, "logs_scanned": [], "source": []}
    for log_path in sorted(glob.glob(str(log_dir / "B_*.log"))):
        name = Path(log_path).stem
        text = Path(log_path).read_text(encoding="utf-8", errors="ignore")
        out["experiments"][name] = _parse_section(name, text)
        out["logs_scanned"].append(str(Path(log_path).name))
        out["source"].append(f"file:{Path(log_path).name}")

    # 回退：从合并日志（orchestrator tee 的完整 stdout）按 "---- FULL <exp>" 切段
    if combined_log is not None and Path(combined_log).is_file():
        text = Path(combined_log).read_text(encoding="utf-8", errors="ignore")
        chunks = re.split(r"\n(?=\[\d{2}:\d{2}:\d{2}\] ---- FULL )", text)
        for chunk in chunks:
            m = re.search(r"---- FULL (\S+) \(arch=", chunk)
            if not m:
                continue
            name = m.group(1)
            if name in out["experiments"]:
                continue
            out["experiments"][name] = _parse_section(name, chunk)
            out["source"].append(f"combined:{name}")
    return out


# --------------------------------------------------------------------------- #
# P0-3 五指标 Cluster Bootstrap
# --------------------------------------------------------------------------- #
def cluster_bootstrap_5(y_true, pred_a, pred_b, sids, n_boot=2000, seed=42, n_cls=NUM_CLASSES):
    y_true = np.asarray(y_true, dtype=np.int64)
    uniq = np.unique(np.asarray([str(x) for x in sids]))
    idx_of = {s: np.flatnonzero(np.asarray([str(x) for x in sids]) == s) for s in uniq}
    rng = np.random.default_rng(seed)

    def five(yt, pred):
        cm = confusion_matrix(yt, pred, n_cls)
        f1, _p, _r = per_class_f1_from_cm(cm)
        b = class_buckets_from_train_counts(COUNTS_GLOBAL) if False else None
        return float((pred == yt).mean()), float(f1.mean()), f1

    a_top1, a_macro, a_f1 = five(y_true, pred_a)
    b_top1, b_macro, b_f1 = five(y_true, pred_b)
    bucket_masks = BUCKET_MASKS_GLOBAL
    deltas = {k: [] for k in ("top1", "macro", "head", "medium", "tail")}
    for _ in range(n_boot):
        sample = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_of[s] for s in sample])
        yt = y_true[idx]
        t1a, ma, f1a = five(yt, pred_a[idx])
        t1b, mb, f1b = five(yt, pred_b[idx])
        deltas["top1"].append(t1b - t1a)
        deltas["macro"].append(mb - ma)
        deltas["head"].append(float(f1b[bucket_masks["Head"]].mean() - f1a[bucket_masks["Head"]].mean()))
        deltas["medium"].append(float(f1b[bucket_masks["Medium"]].mean() - f1a[bucket_masks["Medium"]].mean()))
        deltas["tail"].append(float(f1b[bucket_masks["Tail"]].mean() - f1a[bucket_masks["Tail"]].mean()))

    def pack(base_a, base_b, d):
        d = np.asarray(d)
        lo, hi = np.quantile(d, [0.025, 0.975])
        p = 2.0 * min((d <= 0).mean(), (d >= 0).mean())
        return {"a": round(base_a, 4), "b": round(base_b, 4),
                "delta_b_minus_a": round(base_b - base_a, 4),
                "ci95": [round(float(lo), 4), round(float(hi), 4)],
                "p_two_sided": round(float(min(1.0, p)), 4)}

    return {
        "n_clusters": int(len(uniq)), "n_boot": n_boot,
        "top1": pack(a_top1, b_top1, deltas["top1"]),
        "macro_f1": pack(a_macro, b_macro, deltas["macro"]),
        "f1_head": pack(float(a_f1[bucket_masks["Head"]].mean()), float(b_f1[bucket_masks["Head"]].mean()), deltas["head"]),
        "f1_medium": pack(float(a_f1[bucket_masks["Medium"]].mean()), float(b_f1[bucket_masks["Medium"]].mean()), deltas["medium"]),
        "f1_tail": pack(float(a_f1[bucket_masks["Tail"]].mean()), float(b_f1[bucket_masks["Tail"]].mean()), deltas["tail"]),
    }


COUNTS_GLOBAL: List[int] = []
BUCKET_MASKS_GLOBAL: Dict[str, np.ndarray] = {}


# --------------------------------------------------------------------------- #
# P0-3b 统一次优效率口径
# --------------------------------------------------------------------------- #
def efficiency_table(archs: List[str]) -> List[Dict[str, object]]:
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    from models.backbone_factory import build_model, count_parameters

    rows = []
    for arch in archs:
        try:
            model, meta = build_model(arch, num_classes=NUM_CLASSES,
                                      torch_home=os.environ.get("TORCH_HOME"))
        except Exception as exc:  # noqa: BLE001
            rows.append({"arch": arch, "error": f"{type(exc).__name__}: {str(exc)[:120]}"})
            continue
        params = count_parameters(model)
        model = model.cuda().eval()
        x = torch.randn(1, 3, 224, 224, device="cuda")
        flops = None
        try:
            with torch.no_grad(), FlopCounterMode(display=False) as fc:
                model(x, return_patches=False)
            flops = float(fc.get_total_flops()) / 1e9
        except Exception:  # noqa: BLE001
            flops = None
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        lat = None
        with torch.no_grad():
            for _ in range(50):
                model(x, return_patches=False)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(300):
                model(x, return_patches=False)
            torch.cuda.synchronize()
            lat = (time.perf_counter() - t0) / 300 * 1000
        peak_infer = torch.cuda.max_memory_allocated() / 2 ** 30
        rows.append({"arch": arch, "params_total_M": round(params["total"] / 1e6, 1),
                     "params_trainable_M": round(params["trainable"] / 1e6, 1),
                     "gflops": round(flops, 1) if flops else None,
                     "latency_ms_bs1": round(lat, 2),
                     "infer_peak_mem_gb": round(peak_infer, 2),
                     "embed_dim": meta["embed_dim"], "norm": meta["norm"]})
        del model
        torch.cuda.empty_cache()
    return rows


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="exp_001c P0 审计")
    ap.add_argument("--npz-dir", default="experiments/exp_001_jiandu_baseline")
    ap.add_argument("--log-dir", default="experiments/exp_001b_backbone_benchmark/logs")
    ap.add_argument("--combined-log", default=str(Path.home() / "data/LZ/logs/exp001b_bench.out"))
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--outdir", default="experiments/exp_001c_audit_modern_baselines_a080")
    ap.add_argument("--archs", default="resnet50,convnext_base,swin_base,clip_vitb16,"
                                        "dinov2_b14_full,dinov2_b14_last4,mambaout_base,"
                                        "siglip2_vitb16,eva02_base,dinov2_reg4_full")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--skip-efficiency", action="store_true")
    args = ap.parse_args()

    npz_dir, log_dir, outdir = Path(args.npz_dir), Path(args.log_dir), Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    result: Dict[str, object] = {}

    rows = read_rows(args.manifest, verify=False)
    index = build_index(rows, allow_sealed=False)

    def prior(split: str) -> Tuple[np.ndarray, List[int], np.ndarray]:
        counts = class_counts(index.rows(split))
        p = np.asarray(counts, dtype=np.float64)
        p = p / p.sum()
        return np.log(np.clip(p, 1e-12, None)), counts, class_buckets_from_train_counts(counts)

    global COUNTS_GLOBAL, BUCKET_MASKS_GLOBAL
    COUNTS_GLOBAL = class_counts(index.rows("train_full"))
    buck_full = class_buckets_from_train_counts(COUNTS_GLOBAL)
    BUCKET_MASKS_GLOBAL = {b: (buck_full == i) for i, b in enumerate(BUCKETS)}

    # ---- P0-1 ----
    print("=" * 78)
    print("P0-1a 双口径合成单元测试")
    unit = dual_regime_unit_tests()
    print(json.dumps(unit, ensure_ascii=False))
    result["unit_tests"] = unit
    if not unit["all_passed"]:
        print("!! 单元测试失败，停止")
        return 2

    print("\nP0-1b 真实模型双口径（Balanced vs Natural）")
    dual_real = {}
    for name, split, gamma in [("A0_100_nostop", "train_full", 0.0), ("A1_100", "train_full", 1.0)]:
        p = npz_dir / f"logits_{name}_test_frozen.npz"
        if not p.is_file():
            print(f"[skip] {p} 不存在")
            continue
        lp, _c, _b = prior(split)
        rec = dual_regime_real(name, load_npz(p), lp, gamma)
        dual_real[name] = rec
        print(f"  {name:16s} γ={gamma}  logπ[min={rec['log_prior_min']:.3f} max={rec['log_prior_max']:.3f} "
              f"std={rec['log_prior_std']:.3f}]  翻转 {rec['flips']}/{len(np.load(p)['targets'])} "
              f"({rec['flip_rate']*100:.2f}%)  按桶 {rec['flips_by_bucket']}")
    result["dual_regime_real"] = dual_real

    # ---- P0-1c Post-hoc τ ----
    print("\nP0-1c Post-hoc LA 逐 τ 表（T_τ 只在 val_model 拟合）")
    tau_rows = []
    for name, split in [("A0_100_nostop", "train_full"), ("A1_100", "train_full")]:
        vp = npz_dir / f"logits_{name}_val_model.npz"
        tp = npz_dir / f"logits_{name}_test_frozen.npz"
        if not (vp.is_file() and tp.is_file()):
            continue
        lp, counts, buck = prior(split)
        tau_rows.extend(posthoc_tau_table(name, load_npz(vp), load_npz(tp), lp, buck, counts))
    hdr = f"{'exp':16s}{'tau':>5}{'T':>6}{'valTop1':>9}{'valF1':>8}{'valH':>7}{'valM':>7}{'valT':>7}" \
          f"{'testTop1':>9}{'testF1':>8}{'testH':>7}{'testM':>7}{'testT':>7}{'NLL':>7}{'ECE':>7}"
    print(hdr)
    for r in tau_rows:
        print(f"{r['exp']:16s}{r['tau']:>5.1f}{r['T_tau']:>6.2f}{r['val_top1']:>9.4f}{r['val_macro_f1']:>8.4f}"
              f"{r['val_head']:>7.4f}{r['val_medium']:>7.4f}{r['val_tail']:>7.4f}{r['test_top1']:>9.4f}"
              f"{r['test_macro_f1']:>8.4f}{r['test_head']:>7.4f}{r['test_medium']:>7.4f}{r['test_tail']:>7.4f}"
              f"{r['test_nll']:>7.4f}{r['test_ece']:>7.4f}")
    result["posthoc_tau"] = tau_rows

    # ---- P0-2 ----
    print("\nP0-2 步数与 LR 轨迹审计（exp_001b 日志）")
    combined = Path(args.combined_log)
    steps = audit_steps_and_lr(log_dir, combined)
    print(f"  日志来源：{steps.get('source')}")
    for name, rec in steps["experiments"].items():
        spe = rec["steps_per_epoch_from_log"]
        tot = rec["total_steps_from_log"]
        batches = (spe * rec["grad_accum"]) if (spe and rec["grad_accum"]) else None
        print(f"  {name:26s} batches/ep≈{batches} micro={rec['micro_batch']} accum={rec['grad_accum']} "
              f"eff_batch={rec['effective_batch']} opt_steps/ep={spe} total_opt_steps={tot}")
        for ep, lr in rec["lr_trajectory"].items():
            print(f"      {ep:8s} lr_first={lr['lr_first']:.3e} lr_mid={lr['lr_mid']:.3e} lr_last={lr['lr_last']:.3e}")
    result["steps_lr"] = steps

    # ---- P0-3 ----
    print("\nP0-3 Cluster Bootstrap（5 指标，720 簇 × 2000 次）")
    bs = {}
    base = npz_dir / "logits_B_dinov2_full_test_frozen.npz"
    if base.is_file():
        A = load_npz(base)
        for cand in ("B_convnext_b", "B_swin_b"):
            p = npz_dir / f"logits_{cand}_test_frozen.npz"
            if not p.is_file():
                continue
            B = load_npz(p)
            assert np.array_equal(A["sample_id"], B["sample_id"])
            r = cluster_bootstrap_5(A["targets"], B["logits"].argmax(1), A["logits"].argmax(1),
                                    A["source_id"], args.n_boot)
            bs[cand] = r
            print(f"  dinov2_full vs {cand:14s} ΔTop1={r['top1']['delta_b_minus_a']:+.4f} "
                  f"CI={r['top1']['ci95']} p={r['top1']['p_two_sided']} | "
                  f"ΔMacro={r['macro_f1']['delta_b_minus_a']:+.4f} CI={r['macro_f1']['ci95']} "
                  f"p={r['macro_f1']['p_two_sided']} | ΔTail={r['f1_tail']['delta_b_minus_a']:+.4f} "
                  f"CI={r['f1_tail']['ci95']} p={r['f1_tail']['p_two_sided']}")
    result["cluster_bootstrap"] = bs

    if not args.skip_efficiency:
        print("\nP0-3b 统一效率口径（RTX 3090, bf16, bs=1, 50 warmup + 300 timed）")
        eff = efficiency_table([a.strip() for a in args.archs.split(",") if a.strip()])
        print(f"{'arch':20s}{'Total(M)':>10}{'Train(M)':>10}{'GFLOPs':>9}{'lat(ms)':>9}{'peak(GB)':>10}")
        for r in eff:
            if "error" in r:
                print(f"{r['arch']:20s}  ERROR {r['error']}")
                continue
            print(f"{r['arch']:20s}{r['params_total_M']:>10.1f}{r['params_trainable_M']:>10.1f}"
                  f"{(r['gflops'] or 0):>9.1f}{r['latency_ms_bs1']:>9.2f}{r['infer_peak_mem_gb']:>10.2f}")
        result["efficiency"] = eff

    out = outdir / "audit_p0.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[audit] → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
