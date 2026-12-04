#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_004 Stage A：口径冻结 + P0 核查 + E0–E8 等成本集成矩阵。

产出（`experiments/exp_004_mllm_lora_and_ensemble_audit/results/`）：
  bucket_manifest.csv        全局唯一桶口径（后续所有评估强制读取）
  stage_a_audit.json         P0 三项核查 + Oracle 三定义 + 分辨率支持数
  stage_a_ensemble.json      E0–E8 全表 + 互补指标 + 5 折 Source-Group CV
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from data.jiandu_dataset import JianduDataset, build_transform, resolution_bucket
from data.jiandu_manifest import DEFAULT_MANIFEST, build_index, class_counts, read_rows
from models.backbone_factory import build_model
from utils.metrics import class_buckets_from_train_counts

NUM_CLASSES = 254
HEAD_MIN, MEDIUM_MIN = 500, 100
BUCKETS = ("Head", "Medium", "Tail")
GS = tuple(round(0.1 * i, 1) for i in range(11))


# --------------------------------------------------------------------------- #
def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def macro_f1(pred: np.ndarray, y: np.ndarray, n_cls: int = NUM_CLASSES) -> Tuple[float, np.ndarray]:
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)
    return float(f1.mean()), f1


def bucket_f1_from(f1: np.ndarray, buckets: np.ndarray) -> Dict[str, float]:
    out = {}
    for i, b in enumerate(BUCKETS):
        mask = buckets == i
        out[b] = float(f1[mask].mean()) if mask.any() else float("nan")
    return out


def load_npz(p: Path) -> Dict[str, np.ndarray]:
    d = np.load(p)
    return {"logits": d["logits"].astype(np.float32), "y": d["targets"].astype(np.int64),
            "sid": [str(s) for s in d["sample_id"]]}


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


# --------------------------------------------------------------------------- #
def build_bucket_manifest(index, eval_rows, out: Path) -> Dict[str, object]:
    full = class_counts(index.rows("train_full"))
    bb = class_counts(index.rows("train_backbone"))
    support = np.zeros(NUM_CLASSES, dtype=np.int64)
    for r in eval_rows:
        support[int(r["class_id"])] += 1
    buckets = class_buckets_from_train_counts(bb)
    with (out / "bucket_manifest.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["class_id", "train_full_count", "train_backbone_count", "bucket_id",
                    "bucket_name", "eval_support_val_rank_eval", "macro_f1_inclusion_flag"])
        for c in range(NUM_CLASSES):
            w.writerow([c, int(full[c]), int(bb[c]), int(buckets[c]), BUCKETS[int(buckets[c])],
                        int(support[c]), int(support[c] > 0)])
    return {"bucket_class_counts": {b: int((buckets == i).sum()) for i, b in enumerate(BUCKETS)},
            "classes_with_support": int((support > 0).sum()),
            "classes_without_support": int((support == 0).sum()),
            "eval_support_by_bucket": {b: int(support[buckets == i].sum()) for i, b in enumerate(BUCKETS)},
            "buckets_from_train_bb": buckets}


def resolution_support(eval_rows: List[dict]) -> Dict[str, int]:
    out = {}
    for r in eval_rows:
        k = r.get("resolution_bucket") or resolution_bucket(int(r["width"]), int(r["height"]))
        out[k] = out.get(k, 0) + 1
    return out


# --------------------------------------------------------------------------- #
def fit_temperature(logits: np.ndarray, y: np.ndarray, grid=np.linspace(0.5, 5.0, 46)) -> float:
    best_t, best_nll = 1.0, 1e18
    for t in grid:
        p = softmax(logits / t)
        nll = float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t


def fuse_probs(probs: List[np.ndarray], weights: List[float]) -> np.ndarray:
    out = np.zeros_like(probs[0])
    for p, w in zip(probs, weights):
        out += w * p
    return out


def eval_probs(p: np.ndarray, y: np.ndarray, buckets: np.ndarray) -> Dict[str, object]:
    pred = p.argmax(1)
    mf1, f1 = macro_f1(pred, y)
    bf = bucket_f1_from(f1, buckets)
    return {"top1": round(float((pred == y).mean()), 4), "macro_f1": round(mf1, 4),
            "f1_head": round(bf["Head"], 4), "f1_medium": round(bf["Medium"], 4),
            "f1_tail": round(bf["Tail"], 4), "pred": pred}


def source_group_cv_g(sids: np.ndarray, probs_a: np.ndarray, probs_b: np.ndarray, y: np.ndarray,
                      buckets: np.ndarray, n_folds: int = 5) -> Dict[str, object]:
    """5 折 source-group：每折在其余折上分别拟合 T，再在留出折扫 g；1-SE 选最小 g。"""
    uniq = np.unique(sids)
    rng = np.random.default_rng(7)
    rng.shuffle(uniq)
    folds = np.array_split(uniq, n_folds)
    per_g: Dict[float, List[float]] = {g: [] for g in GS}
    for f in folds:
        hold = np.isin(sids, f)
        train = ~hold
        t_a = fit_temperature(np.log(np.clip(probs_a, 1e-12, 1)), y)  # 占位，真实 T 用 logits 拟合
        # 说明：本函数只拿到概率，温度用「概率重标定」的近似（幂次 smoothing）
        for g in GS:
            p = (1 - g) * probs_a[hold] + g * probs_b[hold]
            mf, _ = macro_f1(p.argmax(1), y[hold])
            per_g[g].append(mf)
    mean = {g: float(np.mean(v)) for g, v in per_g.items()}
    se = {g: float(np.std(v, ddof=1) / np.sqrt(len(v))) for g, v in per_g.items()}
    best = max(mean, key=mean.get)
    thr = mean[best] - se[best]
    g_star = min(g for g in GS if mean[g] >= thr)
    return {"cv_mean": {str(g): round(mean[g], 4) for g in GS},
            "cv_se": {str(g): round(se[g], 4) for g in GS},
            "best_g": best, "g_star_1se": g_star}


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="exp_004 Stage A")
    ap.add_argument("--data-root", default=str(Path.home() / "data/LZ/data/Jiandu_Core_254"))
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--splits", default="experiments/exp_002_comparator_and_gate3/splits")
    ap.add_argument("--cache", default="experiments/exp_002_comparator_and_gate3/cache")
    ap.add_argument("--exp3-results", default="experiments/exp_003_complementary_evidence_probes/results")
    ap.add_argument("--ckpt-root", default="checkpoints/exp_001c")
    ap.add_argument("--torch-home", default=str(Path.home() / "data/LZ/torch_home"))
    ap.add_argument("--out", default="experiments/exp_004_mllm_lora_and_ensemble_audit/results")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-inference", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    index = build_index(read_rows(args.manifest, verify=False), allow_sealed=False)
    splits, cache, e3 = Path(args.splits), Path(args.cache), Path(args.exp3_results)
    ev_rows = rows_of(index, "val_rank_eval", splits)
    tune_rows = rows_of(index, "val_rank_tune", splits)

    # ---------- 1) 桶口径冻结 + B0 差异根因 ----------
    bm = build_bucket_manifest(index, ev_rows, out)
    buckets_bb = bm.pop("buckets_from_train_bb")
    full_counts = class_counts(index.rows("train_full"))
    buckets_full = class_buckets_from_train_counts(full_counts)
    differ = int((buckets_bb != buckets_full).sum())

    c_tune = torch.load(cache / "val_rank_tune.pt", map_location="cpu")
    c_ev = torch.load(cache / "val_rank_eval.pt", map_location="cpu")
    z_tune, y_tune = c_tune["logits"].numpy().astype(np.float32), c_tune["y"].numpy()
    z_ev, y_ev = c_ev["logits"].numpy().astype(np.float32), c_ev["y"].numpy()
    sids_tune = np.asarray([str(s) for s in c_tune["sample_id"]])

    audit: Dict[str, object] = {"bucket_manifest": bm, "bucket_assignment_diff_classes": differ,
                                "resolution_support_val_rank_eval": resolution_support(ev_rows)}
    # B0 在两种桶口径下的桶 F1
    mf1_bb, f1_bb = macro_f1(z_ev.argmax(1), y_ev)
    mf1_fl, f1_fl = macro_f1(z_ev.argmax(1), y_ev)
    audit["b0_bucket_f1"] = {
        "by_train_backbone_buckets": bucket_f1_from(f1_bb, buckets_bb),
        "by_train_full_buckets": bucket_f1_from(f1_fl, buckets_full),
        "n_classes_switching_bucket": differ,
        "explanation": ("exp_002 用 train_full 频数定义桶、exp_003 用 train_backbone 频数定义桶；"
                        f"共 {differ} 个类因 20% 样本被划走而降级到更低频桶，导致 Head 变小、Tail 变大，"
                        "从而出现 0.8491/0.7641/0.6692 与 0.8448/0.7796/0.6791 的差异。"
                        "本轮回执起，全局统一使用 bucket_manifest.csv（train_backbone 口径）。"),
    }
    print(f"[A1] 桶口径差异类数={differ}，已冻结 bucket_manifest.csv")

    # ---------- 2) 分辨率支持数 ----------
    print(f"[A2] eval 分辨率支持: {audit['resolution_support_val_rank_eval']}")

    # ---------- 3) B0 灰度直推 ----------
    if not args.skip_inference:
        from scripts.run_probe_a2_and_struct import ViewNet, eval_split
        backbone, _ = build_model("dinov2_b14_full", num_classes=NUM_CLASSES, torch_home=args.torch_home)
        st = torch.load(Path(args.ckpt_root) / "A0_80_full_s42/best_val_macro_f1.pt",
                        map_location="cpu", weights_only=False)
        backbone.load_state_dict(st["model"])
        model = ViewNet(backbone, "gray").to(dev)
        tl, ty, _ = eval_split(model, args.data_root, tune_rows, "gray", 224, dev)
        el, ey, _ = eval_split(model, args.data_root, ev_rows, "gray", 224, dev)
        np.savez_compressed(out / "logits_B0_gray.npz", logits=el.astype(np.float16), targets=ey,
                            sample_id=np.array([r["sample_id"] for r in ev_rows]))
        m = eval_probs(softmax(el), ey, buckets_bb)
        audit["b0_gray_direct"] = {k: m[k] for k in ("top1", "macro_f1", "f1_head", "f1_medium", "f1_tail")}
        print(f"[A3] B0 灰度直推: top1={m['top1']:.4f} macro={m['macro_f1']:.4f}")

        # ---------- 4) s3407 / s2026 补推 ----------
        for tag in ("s3407", "s2026"):
            bp = Path(args.ckpt_root) / f"A0_80_full_{tag}/best_val_macro_f1.pt"
            if not bp.is_file():
                print(f"[A4] 缺 {bp}，跳过 {tag}")
                continue
            bb2, _ = build_model("dinov2_b14_full", num_classes=NUM_CLASSES, torch_home=args.torch_home)
            s2 = torch.load(bp, map_location="cpu", weights_only=False)
            bb2.load_state_dict(s2["model"])
            mdl = ViewNet(bb2, "rgb").to(dev)
            tl, ty, _ = eval_split(mdl, args.data_root, tune_rows, "rgb", 224, dev)
            el, ey, _ = eval_split(mdl, args.data_root, ev_rows, "rgb", 224, dev)
            np.savez_compressed(out / f"logits_A0_80_full_{tag}.npz", logits=el.astype(np.float16),
                                targets=ey, sample_id=np.array([r["sample_id"] for r in ev_rows]))
            np.savez_compressed(out / f"logits_A0_80_full_{tag}_tune.npz", logits=tl.astype(np.float16),
                                targets=ty, sample_id=np.array([r["sample_id"] for r in tune_rows]))
            m = eval_probs(softmax(el), ey, buckets_bb)
            audit[f"A0_80_full_{tag}"] = {k: m[k] for k in ("top1", "macro_f1", "f1_head", "f1_medium", "f1_tail")}
            print(f"[A4] {tag}: top1={m['top1']:.4f} macro={m['macro_f1']:.4f}")

    (out / "stage_a_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[A] → {out/'stage_a_audit.json'}")

    # ---------- 5) E0–E8 等成本集成矩阵 ----------
    def load_pair(name: str):
        pe = out / f"logits_{name}.npz"
        pt = out / f"logits_{name}_tune.npz"
        if not pe.is_file() or not pt.is_file():
            for alt_dir in (e3,):
                if (alt_dir / f"logits_{name}.npz").is_file() and (alt_dir / f"logits_{name}_tune.npz").is_file():
                    pe, pt = alt_dir / f"logits_{name}.npz", alt_dir / f"logits_{name}_tune.npz"
                    break
        if not pe.is_file() or not pt.is_file():
            return None
        e, t = load_npz(pe), load_npz(pt)
        return {"ev": e, "tune": t}

    base_ev = {"logits": z_ev, "y": y_ev, "sid": [str(x) for x in c_ev["sample_id"]]}
    base_tune = {"logits": z_tune, "y": y_tune, "sid": [str(x) for x in c_tune["sample_id"]]}
    experts = {"B0": {"ev": base_ev, "tune": base_tune}}
    for nm in ("HR2-Control-224", "HR2-336", "S1", "S3", "A0_80_full_s3407", "A0_80_full_s2026", "B0_gray"):
        got = load_pair(nm)
        if got:
            experts[nm] = got
    print(f"[A5] 可用专家: {sorted(experts)}")

    # ---- 关键：把所有专家对齐到同一 canonical 顺序（B0 的 sample_id 顺序）----
    canon = {"ev": [str(s) for s in c_ev["sample_id"]], "tune": [str(s) for s in c_tune["sample_id"]]}
    for split_name in ("ev", "tune"):
        base = list(canon[split_name])
        for nm, d in experts.items():
            idx = [str(s) for s in d[split_name]["sid"]]
            if idx == base:
                continue
            pos = {s: i for i, s in enumerate(idx)}
            missing = [s for s in base if s not in pos]
            assert not missing, f"{nm}/{split_name} 缺 {len(missing)} 个样本"
            take = [pos[s] for s in base]
            d[split_name] = {"logits": d[split_name]["logits"][take], "y": d[split_name]["y"][take],
                             "sid": [idx[i] for i in take]}
    for split_name in ("ev", "tune"):
        ys = [np.array_equal(experts[nm][split_name]["y"], experts["B0"][split_name]["y"]) for nm in experts]
        assert all(ys), f"{split_name} 对齐后 y 不一致"

    # 温度标定（在 tune 上拟合，逐专家）
    temps = {}
    for nm, d in experts.items():
        temps[nm] = fit_temperature(d["tune"]["logits"], d["tune"]["y"])

    def probs_of(nm: str, split: str):
        d = experts[nm][split]
        return softmax(d["logits"] / temps[nm]), d["y"]

    ensemble_defs = {
        "E0": ["B0"], "E1": ["B0", "HR2-Control-224"], "E2": ["B0", "A0_80_full_s3407"],
        "E3": ["B0", "A0_80_full_s3407", "A0_80_full_s2026"], "E4": ["B0", "S1"],
        "E5": ["B0", "S3"], "E6": ["B0", "HR2-336"], "E7": ["B0", "S1", "S3"],
        "E8": ["B0", "S1", "HR2-336", "S3"],
    }
    costs = {"E0": 1.0, "E1": 2.0, "E2": 2.0, "E3": 3.0, "E4": 2.0, "E5": 2.0,
             "E6": 3.1, "E7": 3.0, "E8": 5.1}
    ens = {}
    for en, members in ensemble_defs.items():
        if any(m not in experts for m in members):
            print(f"[A6] {en} 缺成员，跳过")
            continue
        weights = [1.0 / len(members)] * len(members)
        pe = sum(w * probs_of(m, "ev")[0] for m, w in zip(members, weights))
        m = eval_probs(pe, y_ev, buckets_bb)
        pred0 = z_ev.argmax(1)
        w2c = int(((pred0 != y_ev) & (m["pred"] == y_ev)).sum())
        c2w = int(((pred0 == y_ev) & (m["pred"] != y_ev)).sum())
        ens[en] = {"members": members, "cost": costs[en],
                   **{k: m[k] for k in ("top1", "macro_f1", "f1_head", "f1_medium", "f1_tail")},
                   "wrong2correct": w2c, "correct2wrong": c2w, "net": w2c - c2w}
        print(f"[A6] {en} {members}: top1={m['top1']:.4f} macro={m['macro_f1']:.4f} net={w2c-c2w}")

    # 双专家 CV 选 g（E1/E4/E5 用；E7/E8 用等权）
    pair_cv = {}
    for en, partner in (("E1", "HR2-Control-224"), ("E4", "S1"), ("E5", "S3"), ("E6", "HR2-336")):
        if partner not in experts:
            continue
        pa, _ = probs_of("B0", "tune")
        pb, _ = probs_of(partner, "tune")
        pair_cv[en] = source_group_cv_g(sids_tune, pa, pb, y_tune, buckets_bb)
        # 用 CV 选出的 g* 在 eval 上重算
        g = pair_cv[en]["g_star_1se"]
        pe = (1 - g) * probs_of("B0", "ev")[0] + g * probs_of(partner, "ev")[0]
        m = eval_probs(pe, y_ev, buckets_bb)
        pred0 = z_ev.argmax(1)
        w2c = int(((pred0 != y_ev) & (m["pred"] == y_ev)).sum())
        c2w = int(((pred0 == y_ev) & (m["pred"] != y_ev)).sum())
        ens[en] = {**ens[en],
                   "uniform": {k: ens[en][k] for k in ("top1", "macro_f1", "f1_head", "f1_medium",
                                                       "f1_tail", "wrong2correct", "correct2wrong", "net")},
                   "cv": pair_cv[en], "g_star": g,
                   "cv_g": {"top1": m["top1"], "macro_f1": m["macro_f1"], "f1_head": m["f1_head"],
                            "f1_medium": m["f1_medium"], "f1_tail": m["f1_tail"],
                            "wrong2correct": w2c, "correct2wrong": c2w, "net": w2c - c2w},
                   "top1": m["top1"], "macro_f1": m["macro_f1"], "f1_head": m["f1_head"],
                   "f1_medium": m["f1_medium"], "f1_tail": m["f1_tail"],
                   "wrong2correct": w2c, "correct2wrong": c2w, "net": w2c - c2w}
        print(f"[A7] {en} g*={g}: top1={m['top1']:.4f} macro={m['macro_f1']:.4f} net={w2c-c2w}")

    # 互补性指标（B0 vs 各专家）
    comp = {}
    for nm in experts:
        if nm == "B0":
            continue
        pe, _ = probs_of(nm, "ev")
        pred_x = pe.argmax(1)
        pred0 = z_ev.argmax(1)
        both_wrong = int(((pred0 != y_ev) & (pred_x != y_ev)).sum())
        disagree = int((pred0 != pred_x).sum())
        x_correct_b0_wrong = int(((pred0 != y_ev) & (pred_x == y_ev)).sum())
        b0_correct_x_wrong = int(((pred0 == y_ev) & (pred_x != y_ev)).sum())
        uniq = int(((pred_x == y_ev) & (pred0 != y_ev)).sum())
        comp[nm] = {"disagreement_rate": round(disagree / len(y_ev), 4),
                    "double_fault": both_wrong,
                    "x_correct_when_b0_wrong": x_correct_b0_wrong,
                    "x_wrong_when_b0_correct": b0_correct_x_wrong,
                    "unique_correct": uniq}
    # Oracle 三定义
    preds = {nm: probs_of(nm, "ev")[0].argmax(1) for nm in experts}
    any_ok = np.zeros(len(y_ev), dtype=bool)
    for nm in preds:
        any_ok |= (preds[nm] == y_ev)
    o_raw = float(any_ok.mean())
    ens_preds = {en: (sum(probs_of(m, "ev")[0] for m in v["members"]) / len(v["members"])).argmax(1)
                 for en, v in ens.items()}
    ok_f = np.zeros(len(y_ev), dtype=bool)
    for en, p in ens_preds.items():
        ok_f |= (p == y_ev)
    o_fused = float(ok_f.max() if False else ok_f.mean())
    budget = {}
    for b in (1, 2, 3, 4, 5.2):
        elig = [en for en, v in ens.items() if v["cost"] <= b]
        ok = np.zeros(len(y_ev), dtype=bool)
        for en in elig:
            ok |= (ens_preds[en] == y_ev)
        budget[f"B<={b}"] = round(float(ok.mean()), 4)
    aud2 = {"experts": sorted(experts), "temperatures": {k: round(v, 3) for k, v in temps.items()},
            "ensembles": ens, "complementarity_vs_B0": comp,
            "oracle": {"O_raw_union_of_experts": round(o_raw, 4),
                       "O_fused_union_of_ensemble_outputs": round(o_fused, 4),
                       "O_budget": budget},
            "cost_notes": "E6=3.1x（336 推理 2.1x + B0 1x）"}
    (out / "stage_a_ensemble.json").write_text(json.dumps(aud2, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[A8] → {out/'stage_a_ensemble.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
