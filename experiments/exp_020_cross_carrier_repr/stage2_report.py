"""EXP020 Stage 2 终审交付包（纯 CPU 汇总；双口径 + 训练样本量三层分桶）。

两套口径**严格分栏，绝不混谈**：
  A. `Train_Query-only 参数化分类头`：E0 / E1 / E2 / E2-SupCon / E3 —— 只吃训练折查询，无 support。
  B. `support-assisted classification`：768-d Patch-Mean + **与 C1/B2 完全同口径**的 5-shot
     Ridge / 余弦原型闭式头（support 零梯度、零早停、零超参调优；outer query 不参与任何选参）。

训练样本量三层分桶（用于界定 E3 Balanced Softmax 的真实生效区间）：
  L0 `n=0`（零训练查询）、L1 `n=1–2`（近零）、L2 `n=3–9`（稀缺）、L3 `n>=10`（正常）

产出：`stage2_final.json` / `STAGE2_REPORT.md`
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

E20 = Path(__file__).resolve().parent
E19 = E20.parent / "exp_019_routed_visual_verifier"
sys.path.insert(0, str(E20))
from stage1_v2 import frozen_buckets, metrics_block                      # noqa: E402
from stage1_v2_report import (boot_pair, holm, load_e19, load_in_pool,   # noqa: E402
                              REF_C0, REF_C1)

SEEDS = ("42", "43", "44")
SOURCES = ["X", "G", "H", "L"]
ARMS = ("E0", "E1", "E2", "E2-SupCon", "E3")
CF_ARMS = ("E1", "E2", "E2-SupCon", "E3")
STRATA = (("L0_n0", 0, 0), ("L1_n1_2", 1, 2), ("L2_n3_9", 3, 9), ("L3_n10_plus", 10, 10 ** 9))
FOCUS_ZERO = [107, 126, 209]          # 廣/斤/解（H 折 0 训练查询）
N_BOOT = 10000


PRED_JSON2 = E20 / "stage2_predictions.json"


class _View:
    """让 JSON 回退结果也能像 npz 一样被 `x.files` / `x[k]` 访问。"""

    def __init__(self, d: dict) -> None:
        self._d = d
        self.files = list(d.keys())

    def __getitem__(self, k):
        return self._d[k]

    def __contains__(self, k) -> bool:
        return k in self._d


def load_all() -> dict:
    ref = json.loads((E20 / "exp019_reference.json").read_text(encoding="utf-8"))
    split = json.loads((E20 / "stage1_v2_split_ids.json").read_text(encoding="utf-8"))
    prep = json.loads((E20 / "stage1_v2_prep.json").read_text(encoding="utf-8"))
    blob = json.loads(PRED_JSON2.read_text(encoding="utf-8")) if PRED_JSON2.exists() else {}
    y = np.asarray(ref["y"], dtype=np.int64)
    qsrc = np.asarray(ref["qsrc"])
    fold = np.asarray(ref["fold"])
    qgrp = np.asarray(ref["qgrp"])
    labels = np.asarray(ref["labels"], dtype=np.int64)
    buckets = frozen_buckets(y)
    assert len(buckets["tail"]) == len(prep["tail_ids"])

    outer = {s: None for s in SEEDS}
    for s in SEEDS:
        p = E20 / f"stage2_outer_seed{s}_preds.npz"
        if p.exists():
            outer[s] = np.load(p, allow_pickle=True)
        elif blob.get("A_parametric", {}).get(s):
            outer[s] = _View({a: np.asarray(v, dtype=np.int64)
                              for a, v in blob["A_parametric"][s].items()})
    cf = {s: {} for s in SEEDS}
    for s in SEEDS:
        for a in CF_ARMS:
            p = E20 / f"stage2_closedform_seed{s}_{a}_preds.npz"
            if p.exists():
                cf[s][a] = np.load(p, allow_pickle=True)
            elif blob.get("B_support", {}).get(s, {}).get(a):
                cf[s][a] = _View({k: np.asarray(v, dtype=np.int64)
                                  for k, v in blob["B_support"][s][a].items()})
    return dict(ref=ref, split=split, prep=prep, y=y, qsrc=qsrc, fold=fold, qgrp=qgrp,
                labels=labels, buckets=buckets, outer=outer, cf=cf)


def stratum_of_all(D: dict) -> np.ndarray:
    """给每个样本打「其真实类别在所属外层折训练集里的样本量」层号。"""
    y = D["y"]
    strat = np.full(len(y), -1, dtype=np.int64)
    ncount = np.zeros(len(y), dtype=np.int64)
    for k in SOURCES:
        pos = np.asarray(D["split"]["outer"][k]["outer"], dtype=np.int64)
        tr = np.asarray(D["split"]["outer"][k]["train"], dtype=np.int64)
        cnt = Counter(y[tr].tolist())
        for i in pos:
            n = int(cnt.get(int(y[i]), 0))
            ncount[i] = n
            strat[i] = _stratum_index(n)
    assert (strat >= 0).all(), "有样本未被任何折覆盖"
    return strat, ncount


def _stratum_index(n: int) -> int:
    for j, (_, lo, hi) in enumerate(STRATA):
        if lo <= n <= hi:
            return j
    return len(STRATA) - 1


def by_stratum(pred: np.ndarray, D: dict, strat: np.ndarray) -> dict:
    y, labels, buckets = D["y"], D["labels"], D["buckets"]
    out = {}
    lab2i = {int(c): i for i, c in enumerate(labels.tolist())}
    for j, (name, lo, hi) in enumerate(STRATA):
        m = strat == j
        if not m.any():
            out[name] = {"n_samples": 0}
            continue
        mb = metrics_block(pred[m], y[m], labels, buckets)
        cls = sorted({int(c) for c in y[m].tolist()})
        n_zero_f1 = sum(1 for c in cls if _class_f1(pred[m], y[m], c) == 0.0)
        out[name] = {"n_samples": int(m.sum()), "n_classes": len(cls),
                     "top1": mb["top1"], "macro_f1": mb["macro_f1"],
                     "n_classes_f1_zero": int(n_zero_f1),
                     "class_ids": cls if len(cls) <= 20 else cls[:20] + ["…"]}
    return out


def _class_f1(pred, true, c: int) -> float:
    tp = int(((pred == c) & (true == c)).sum())
    fp = int(((pred == c) & (true != c)).sum())
    fn = int(((pred != c) & (true == c)).sum())
    den = 2 * tp + fp + fn
    return (2 * tp / den) if den > 0 else 0.0


def main() -> int:
    D = load_all()
    y, labels, buckets = D["y"], D["labels"], D["buckets"]
    have = [s for s in SEEDS if D["outer"][s] is not None]
    if not have:
        raise SystemExit("缺 stage2_outer_seed*_preds.npz")
    d19 = load_e19()
    b0 = np.asarray(d19["B0"], dtype=np.int64)
    b2 = np.asarray(d19["B2"], dtype=np.int64)
    has_cf = [s for s in have if D["cf"][s]]
    strat, ncount = stratum_of_all(D)
    out: dict = {"meta": {
        "n": int(len(y)), "n_classes": int(len(labels)), "seeds": have,
        "strata": [{"name": n, "range": [lo, hi]} for n, lo, hi in STRATA],
        "caliber_A": "Train_Query-only 参数化分类头（无 support、无闭式头）",
        "caliber_B": "support-assisted：768-d Patch-Mean + 与 C1/B2 同口径 5-shot 闭式头"
                     "（Ridge 与 0 超参余弦原型；support 零梯度、outer query 零参与选参）",
        "n_boot": N_BOOT,
        "h_fold_wording": "在排除极端稀缺/零查询类后，未发现剩余类别整体上的净负向性能差距"
                          "（不使用「H 不存在载体偏移」这类绝对化表述）"}}

    # ---------------- 口径 A：参数化头 ----------------
    mA = {}
    for arm in ARMS:
        per = {}
        for s in have:
            p = np.asarray(D["outer"][s][arm], dtype=np.int64)
            mb = metrics_block(p, y, labels, buckets, per_source=D["qsrc"])
            mb["by_stratum"] = by_stratum(p, D, strat)
            per[s] = mb
        agg = {}
        for k in ("top1", "macro_f1", "weighted_f1", "tail_f1"):
            v = [per[s][k] for s in per]
            agg[k] = {"mean": round(float(np.mean(v)), 6),
                      "std": round(float(np.std(v, ddof=1)), 6) if len(v) > 1 else None}
        strata_mean = {}
        for name, _, _ in STRATA:
            vals = [per[s]["by_stratum"][name] for s in per
                    if per[s]["by_stratum"][name].get("n_samples", 0) > 0]
            strata_mean[name] = {k: (round(float(np.mean([v[k] for v in vals])), 6) if vals else None)
                                 for k in ("n_samples", "n_classes", "top1", "macro_f1",
                                           "n_classes_f1_zero")}
        mA[arm] = {"per_seed": per, "agg": agg, "by_stratum": strata_mean}
    out["caliber_A_parametric"] = mA

    # 参照臂（评测口径一致）
    out["references"] = {
        "C0": dict(REF_C0, note="预训练 Patch-Mean + Ridge；Ridge 由**该折 3 开发来源的 Train_Query** 拟合（非 support）"),
        "C1": dict(REF_C1, note="exp_001c Patch-Mean + Ridge；Ridge 由**该折 3 开发来源的 Train_Query** 拟合（非 support）"),
        "B0": {k: metrics_block(b0, y, labels, buckets)[k]
               for k in ("top1", "macro_f1", "weighted_f1", "tail_f1")},
        "B2": {**{k: metrics_block(b2, y, labels, buckets)[k]
                  for k in ("top1", "macro_f1", "weighted_f1", "tail_f1")},
               "note": ("C3 Ridge：Ridge 由**该折 3 开发来源的 Train_Query** 拟合（非 support），"
                        "判决为**候选池内 argmax**（池覆盖率上界 95.76%），非全局 118 类")},
        "B0_by_stratum": by_stratum(b0, D, strat),
        "B2_by_stratum": by_stratum(b2, D, strat),
        "caliber_notes": {
            "same_eval_set": ("全部参照臂（C0/C1/B0/B2）与全部 E 臂均在**同一个 9,331 题 dev 查询集**上评测；"
                              "差异只在**监督信号与拟合协议**，不存在「评测样本数不同」的问题"),
            "fit_sets": {
                "C0": "Train_Query 拟合 Ridge（预训练特征）",
                "C1": "Train_Query 拟合 Ridge（exp_001c 特征，全局 118 类 argmax）",
                "B0": "5-shot support **余弦原型**（0 超参，无拟合）",
                "B2": "Train_Query 拟合 Ridge（候选池内 argmax）",
                "E*": "Train_Query 训练参数化 118 类头（3 开发来源，已排除 support group）",
                "B-support": "5-shot support 拟合闭式头（Ridge/原型，零梯度）",
                "B-query": "Train_Query 拟合闭式头（与 C1/B2 同拟合集，用于口径对齐）",
            },
            "support_usage_statement": (
                "Support images are used exclusively for internal three-fold regularization "
                "selection and closed-form fitting, without gradient updates or "
                "outer-query-based model selection."),
            "p_value_convention": (
                "全部 10,000 次 Group-Cluster Bootstrap 的 p 值采用 **add-one correction** "
                "p = min(1, 2·(k+1)/(B+1))；当 p < 1e-4 时展示为 `p<0.0001`，"
                "严禁出现精确零值 p。"),
        },
    }

    # ---------------- 口径 B：support-assisted 闭式头 ----------------
    mB = {}
    for s in has_cf:
        mB[s] = {}
        for arm in CF_ARMS:
            z = D["cf"][s].get(arm)
            if z is None:
                continue
            mB[s][arm] = {
                "ridge": metrics_block(np.asarray(z["ridge"], dtype=np.int64), y, labels, buckets),
                "prototype": metrics_block(np.asarray(z["prototype"], dtype=np.int64),
                                           y, labels, buckets)}
    aggB = {}
    for arm in CF_ARMS:
        vals = [mB[s][arm] for s in mB if arm in mB[s]]
        if not vals:
            continue
        aggB[arm] = {h: {k: {"mean": round(float(np.mean([v[h][k] for v in vals])), 6),
                             "std": round(float(np.std([v[h][k] for v in vals], ddof=1)), 6)
                             if len(vals) > 1 else None}
                         for k in ("top1", "macro_f1", "weighted_f1", "tail_f1")}
                     for h in ("ridge", "prototype")}
    out["caliber_B_support_assisted"] = {"per_seed": mB, "agg": aggB}

    # ---------------- 配对 bootstrap ----------------
    qgrp = D["qgrp"]
    boot = {}
    pairs = [("E1", "E0"), ("E2", "E1"), ("E2-SupCon", "E2"), ("E3", "E2"),
             ("E2-SupCon", "E1"), ("E3", "E1"), ("E2", "B0"), ("E3", "B0"), ("E3", "B2")]
    for s in have:
        boot[s] = {}
        for a, b in pairs:
            if a not in D["outer"][s].files:
                continue
            pb = {"B0": b0, "B2": b2}[b] if b in ("B0", "B2") else np.asarray(D["outer"][s][b], dtype=np.int64)
            boot[s][f"{a}_vs_{b}"] = boot_pair(np.asarray(D["outer"][s][a], dtype=np.int64), pb,
                                               y, qgrp, labels, n_boot=N_BOOT, seed=1000 + int(s))
        # 闭式头：E*+Ridge vs C1/B0
        if s in mB:
            for arm in CF_ARMS:
                if arm not in mB[s]:
                    continue
                for ref_name, ref_pred in (("C1", None), ("B0", b0)):
                    if ref_name == "C1":
                        continue          # C1 无逐样本预测（旧产物只有指标），只能比点估计
                    boot[s][f"{arm}+Ridge_vs_B0"] = boot_pair(
                        np.asarray(D["cf"][s][arm]["ridge"], dtype=np.int64), b0, y, qgrp,
                        labels, n_boot=N_BOOT, seed=2000 + int(s))
    out["paired_bootstrap"] = boot

    # ---------------- 逐来源 + Holm ----------------
    per_source, holm_out = {}, {}
    for s in have:
        for a in ARMS:
            pr = np.asarray(D["outer"][s][a], dtype=np.int64)
            key = f"s{s}_{a}_vs_B0"
            per_source[key] = {}
            pv = {}
            for src in SOURCES:
                m = D["qsrc"] == src
                ma = metrics_block(pr[m], y[m], labels, buckets)
                mb0 = metrics_block(b0[m], y[m], labels, buckets)
                bp = boot_pair(pr, b0, y, qgrp, labels, n_boot=2000, seed=3000 + int(s), mask=m)
                per_source[key][src] = {"n": int(m.sum()),
                                        "top1_arm": ma["top1"], "top1_B0": mb0["top1"],
                                        "d_top1_pp": round((ma["top1"] - mb0["top1"]) * 100, 3),
                                        "d_macro_pp": round((ma["macro_f1"] - mb0["macro_f1"]) * 100, 3),
                                        "ci95_macro_pp": bp["macro_f1"]["ci95_pp"],
                                        "p_macro": bp["macro_f1"]["p_add_one"], "p_macro_display": bp["macro_f1"]["p_display"],
                                        "tail_f1_arm": ma["tail_f1"], "tail_f1_B0": mb0["tail_f1"]}
                pv[src] = bp["macro_f1"]["p_add_one"]
            holm_out[key] = holm(pv)
    out["per_source_vs_B0"] = per_source
    out["holm_bonferroni"] = holm_out

    # ---------------- 分桶（Head/Medium/Tail）----------------
    mb0_full = metrics_block(b0, y, labels, buckets)
    buckets_tbl = {}
    for s in have:
        for a in ARMS:
            mb = mA[a]["per_seed"][s]
            buckets_tbl[f"s{s}_{a}"] = {
                b: {"f1_arm": mb[b]["mean_f1"], "f1_B0": mb0_full[b]["mean_f1"],
                    "d_pp": round((mb[b]["mean_f1"] - mb0_full[b]["mean_f1"]) * 100, 3)}
                for b in ("head", "medium", "tail")}
    out["buckets_vs_B0"] = buckets_tbl

    # ---------------- H 折双报（全 118 类 vs 排除 3 个零查询类）----------------
    h_rep = {}
    mh = D["fold"] == "H"
    keep = mh & (~np.isin(y, np.asarray(FOCUS_ZERO, dtype=np.int64)))
    for a in ARMS:
        r, k = {}, {}
        for s in have:
            pr = np.asarray(D["outer"][s][a], dtype=np.int64)
            r[s] = metrics_block(pr[mh], y[mh], labels, buckets)["top1"]
            k[s] = metrics_block(pr[keep], y[keep], labels, buckets)["top1"]
        h_rep[a] = {"top1_all118_foldH": round(float(np.mean(list(r.values()))), 6),
                    "top1_excl_zero_query": round(float(np.mean(list(k.values()))), 6),
                    "n_excluded": int((mh & np.isin(y, np.asarray(FOCUS_ZERO))).sum())}
    h_rep["B0"] = {"top1_all118_foldH": metrics_block(b0[mh], y[mh], labels, buckets)["top1"],
                   "top1_excl_zero_query": metrics_block(b0[keep], y[keep], labels, buckets)["top1"],
                   "n_excluded": h_rep[ARMS[0]]["n_excluded"]}
    out["h_fold_dual_report"] = h_rep

    # ---------------- 内层选参与损失诊断 ----------------
    sel = {}
    for s in have:
        p = E20 / f"stage2_selection_seed{s}.json"
        if p.exists():
            sel[s] = json.loads(p.read_text(encoding="utf-8"))
    out["inner_selection"] = sel
    diag = defaultdict(dict)
    for s in have:
        p = E20 / f"stage2_inner_seed{s}.json"
        if not p.exists():
            continue
        blob = json.loads(p.read_text(encoding="utf-8"))
        for arm in ("E2", "E2-SupCon", "E3"):
            runs = [r for r in blob["runs"] if r["arm"] == arm]
            if not runs:
                continue
            diag[s][arm] = {k: round(float(np.mean([r["diag"][k] for r in runs
                                                    if r["diag"].get(k) is not None])), 6)
                            for k in ("valid_anchor_ratio", "mean_pos_per_anchor",
                                      "n_pos_pairs", "no_pos_batch")
                            if any(r["diag"].get(k) is not None for r in runs)}
    out["loss_diagnostics"] = diag

    # ---------------- 池外救回 ----------------
    in_pool = load_in_pool(y, D["fold"])
    outside = (b0 != y) & (~in_pool)
    rescue = {"n_b0_errors": int((b0 != y).sum()), "n_out_of_pool": int(outside.sum()),
              "per_arm": {}}
    for a in ARMS:
        blk = {}
        for s in have:
            pr = np.asarray(D["outer"][s][a], dtype=np.int64)
            blk[s] = {"rescued": int((outside & (pr == y)).sum()),
                      "rate": round(float((outside & (pr == y)).sum() / max(outside.sum(), 1)), 4),
                      "full_set_rescue": int(((b0 != y) & (pr == y)).sum()),
                      "full_set_damage": int(((b0 == y) & (pr != y)).sum())}
        blk["mean_rescued"] = round(float(np.mean([blk[s]["rescued"] for s in have])), 2)
        rescue["per_arm"][a] = blk
    out["pool_outside_rescue"] = rescue

    (E20 / "stage2_final.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                                           encoding="utf-8")
    print("口径 A（参数化头）pooled：")
    for a in ARMS:
        g = mA[a]["agg"]
        print(f"  {a:11s} top1={g['top1']['mean']:.4f} macro={g['macro_f1']['mean']:.4f} "
              f"tail={g['tail_f1']['mean']:.4f}")
    print("口径 B（5-shot 闭式头）：")
    for a, v in aggB.items():
        print(f"  {a:11s} Ridge top1={v['ridge']['top1']['mean']:.4f} "
              f"macro={v['ridge']['macro_f1']['mean']:.4f} | "
              f"原型 top1={v['prototype']['top1']['mean']:.4f}")
    print("三层分桶（E3）：", json.dumps(mA["E3"]["by_stratum"], ensure_ascii=False)[:400])
    print("written stage2_final.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
