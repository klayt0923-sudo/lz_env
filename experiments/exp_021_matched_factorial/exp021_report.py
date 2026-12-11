"""EXP021 终审交付包（纯 CPU）：2×3 因子主表 + 9 项预登记比较 + Holm + 四层分桶。

预登记比较族（Holm 校正族 = ①–⑥，机制类）：
  ① E3-noContrast vs E3        ② E3-SupCon vs E3-noContrast   ③ E3-SupCon vs E3
  ④ E2 vs E1-DualCE            ⑤ E2-SupCon vs E1-DualCE       ⑥ E2-SupCon vs E2
  ⑦ 最佳 E3-* vs B0   ⑧ 最佳 E3-* vs B2   （外部参照，不计入 Holm 族）
  ⑨ 逐来源 vs B0（诊断）
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

E21 = Path(__file__).resolve().parent
E20 = E21.parent / "exp_020_cross_carrier_repr"
sys.path.insert(0, str(E20))
from stage1_v2 import frozen_buckets, metrics_block            # noqa: E402
from stage1_v2_report import boot_pair, holm, load_e19, load_in_pool  # noqa: E402

SEEDS = ("42", "43", "44")
SOURCES = ["X", "G", "H", "L"]
ARMS = ("E1-DualCE", "E2", "E2-SupCon", "E3-noContrast", "E3", "E3-SupCon")
BS_ARMS = ("E3-noContrast", "E3", "E3-SupCon")
STRATA = (("L0_n0", 0, 0), ("L1_n1_2", 1, 2), ("L2_n3_9", 3, 9), ("L3_n10_plus", 10, 10 ** 9))
FOCUS_ZERO = [107, 126, 209]
N_BOOT = 10000
MECH = [("E3-noContrast", "E3"), ("E3-SupCon", "E3-noContrast"), ("E3-SupCon", "E3"),
        ("E2", "E1-DualCE"), ("E2-SupCon", "E1-DualCE"), ("E2-SupCon", "E2")]


PRED_JSON = E21 / "exp021_predictions.json"


class _View:
    """让纯文本回退结果也能像 npz 一样被 `x.files` / `x[k]` 访问。"""

    def __init__(self, d: dict) -> None:
        self._d = d
        self.files = list(d.keys())

    def __getitem__(self, k):
        return self._d[k]

    def __contains__(self, k) -> bool:
        return k in self._d


def load() -> dict:
    ref = json.loads((E20 / "exp019_reference.json").read_text(encoding="utf-8"))
    split = json.loads((E20 / "stage1_v2_split_ids.json").read_text(encoding="utf-8"))
    prep = json.loads((E20 / "stage1_v2_prep.json").read_text(encoding="utf-8"))
    blob = json.loads(PRED_JSON.read_text(encoding="utf-8")) if PRED_JSON.exists() else {}
    y = np.asarray(ref["y"], dtype=np.int64)
    d = dict(ref=ref, split=split, prep=prep, y=y,
             qsrc=np.asarray(ref["qsrc"]), fold=np.asarray(ref["fold"]),
             qgrp=np.asarray(ref["qgrp"]), labels=np.asarray(ref["labels"], dtype=np.int64),
             buckets=frozen_buckets(y))
    assert set(d["buckets"]["tail"]) == set(prep["tail_ids"])
    d["outer"], d["sel"] = {}, {}
    for s in SEEDS:
        p = E21 / f"exp021_outer_seed{s}_preds.npz"
        if p.exists():
            d["outer"][s] = np.load(p, allow_pickle=True)
        elif blob.get("arms", {}).get(s):
            # 纯文本回退：移走全部 .npz 后仍可完整重算
            d["outer"][s] = _View({a: np.asarray(v, dtype=np.int64)
                                   for a, v in blob["arms"][s].items()})
        q = E21 / f"exp021_selection_seed{s}.json"
        if q.exists():
            d["sel"][s] = json.loads(q.read_text(encoding="utf-8"))
    return d


def strata(D: dict) -> tuple[np.ndarray, np.ndarray]:
    y = D["y"]
    strat = np.full(len(y), -1, dtype=np.int64)
    ncnt = np.zeros(len(y), dtype=np.int64)
    for k in SOURCES:
        pos = np.asarray(D["split"]["outer"][k]["outer"], dtype=np.int64)
        tr = np.asarray(D["split"]["outer"][k]["train"], dtype=np.int64)
        cnt = Counter(y[tr].tolist())
        for i in pos:
            n = int(cnt.get(int(y[i]), 0))
            ncnt[i] = n
            for j, (_, lo, hi) in enumerate(STRATA):
                if lo <= n <= hi:
                    strat[i] = j
                    break
    assert (strat >= 0).all()
    return strat, ncnt


def by_stratum(pred, D, strat) -> dict:
    y, labels, buckets = D["y"], D["labels"], D["buckets"]
    out = {}
    for j, (name, lo, hi) in enumerate(STRATA):
        m = strat == j
        mb = metrics_block(pred[m], y[m], labels, buckets) if m.any() else {"n": 0}
        out[name] = {"n_samples": int(m.sum()), "top1": mb.get("top1"),
                     "macro_f1": mb.get("macro_f1"),
                     "n_classes": len({int(c) for c in y[m].tolist()})}
    return out


def tail_f1_excl(pred, D, exclude_classes, mask=None) -> float | None:
    y, labels = D["y"], D["labels"]
    tail = [c for c in D["buckets"]["tail"] if c not in exclude_classes]
    keep = np.ones(len(y), dtype=bool) if mask is None else mask.copy()
    keep &= ~np.isin(y, np.asarray(exclude_classes, dtype=np.int64))
    if not keep.any():
        return None
    cm = np.zeros((len(labels), len(labels)), np.int64)
    idx = {int(c): i for i, c in enumerate(labels.tolist())}
    pi = np.array([idx.get(int(p), -1) for p in pred[keep]])
    yi = np.array([idx.get(int(t), -1) for t in y[keep]])
    ok = (pi >= 0) & (yi >= 0)
    np.add.at(cm, (yi[ok], pi[ok]), 1)
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
    ids = [idx[c] for c in tail if c in idx and den[idx[c]] > 0]
    return float(f1[ids].mean()) if ids else None


def main() -> int:
    D = load()
    y, labels, buckets = D["y"], D["labels"], D["buckets"]
    have = [s for s in SEEDS if D["outer"].get(s) is not None]
    if not have:
        raise SystemExit("缺 exp021_outer_seed*_preds.npz")
    d19 = load_e19()
    b0 = np.asarray(d19["B0"], dtype=np.int64)
    b2 = np.asarray(d19["B2"], dtype=np.int64)
    strat, ncnt = strata(D)
    out: dict = {"meta": {
        "n": int(len(y)), "n_classes": int(len(labels)), "seeds": have,
        "design": "2×3 匹配双流因子（主损失 CE/BS × 辅助目标 CE/L_CC/L_SupCon），λ=1.0，τ∈{0,0.5,1.0,1.5}",
        "matched": {
            "official_wording": ("Same batch-generation protocol and maximum training budget, with "
                                 "nested arm-specific early stopping and outer training schedules."),
            "optimizer_step_matched": False,
            "compute_matched": False,
            "what_we_actually_share": "同一 (seed,split) 只生成一次 batch 序列并由六臂共用"
                                      "（batch_id_hash 一致）、同一 bs、同一最大 epoch 预算、同一 LoRA/优化器超参",
            "why_not_step_or_flops_matched": [
                "内层早停逐臂不同（patience=3，各臂 best_epoch 独立选出）⇒ 实际消费步数不同",
                "外层用各臂内层选出的 epochs[k] ⇒ 六臂外层步数不同",
                "CE(B) 走 cls 头、对比损失走 metric 头，Heads.forward() 被调用两次 ⇒ 单步 FLOPs 相近但非恒等",
                "batch_id_hash 只证明计划批次序列对齐，不证明实际消费步数相同",
                "门控 2 的 40 条审计记录（36 内层 + 4 外层 seed 42）不等于 72 次外层独立证明",
            ]},
        "p_convention": "add-one correction p=min(1,2(k+1)/(B+1))，p<1e-4 记 <0.0001",
        "n_boot": N_BOOT}}

    # ---------- 主表 ----------
    per = {}
    for s in have:
        per[s] = {a: metrics_block(np.asarray(D["outer"][s][a], dtype=np.int64), y, labels, buckets,
                                   per_source=D["qsrc"]) for a in ARMS if a in D["outer"][s].files}
    table = {}
    for a in ARMS:
        vals = [per[s][a] for s in per if a in per[s]]
        if not vals:
            continue
        table[a] = {k: {"mean": round(float(np.mean([v[k] for v in vals])), 6),
                        "std": round(float(np.std([v[k] for v in vals], ddof=1)), 6)
                        if len(vals) > 1 else None,
                        "per_seed": [v[k] for v in vals]}
                    for k in ("top1", "macro_f1", "weighted_f1", "tail_f1")}
        table[a]["by_stratum"] = {name: {k: (round(float(np.mean([
            by_stratum(np.asarray(D["outer"][s][a], dtype=np.int64), D, strat)[name][k]
            for s in per if a in per[s]])), 6) if len(vals) > 1 else None)
            for k in ("top1", "macro_f1", "n_samples", "n_classes")}
            for name, _, _ in STRATA}
        table[a]["tau_star"] = {s: D["sel"][s]["arms"][a].get("tau_star", 0.0) for s in D["sel"]}
    out["factorial_table"] = table
    out["references"] = {
        "B0": {k: metrics_block(b0, y, labels, buckets)[k]
               for k in ("top1", "macro_f1", "weighted_f1", "tail_f1")},
        "B2": {k: metrics_block(b2, y, labels, buckets)[k]
               for k in ("top1", "macro_f1", "weighted_f1", "tail_f1")},
        "note": "全部参照与 6 臂均在**同一 9,331 题**上评测；差异只在监督/判决协议"
                "（B0=5-shot 原型、B2=Train_Query Ridge + 候选池内 argmax）",
        "interpretation": "对 B0/B2 的比较是**开发阶段描述性定位**，非选择校正后的确认性检验"}

    # ---------- 9 项预登记比较 + Holm ----------
    qgrp = D["qgrp"]
    best_bs = max(BS_ARMS, key=lambda a: table[a]["macro_f1"]["mean"])
    out["best_bs_arm"] = best_bs
    out["best_bs_arm_note"] = (
        "`best_bs_arm` 是**在开发阶段依据外层 pooled Macro-F1 选出**的最高性能候选，"
        "因此其后对 B0/B2 的比较属于**开发阶段描述性结果**，"
        "未经「选择校正」（selection-adjusted）的确认性检验，不得表述为预登记确认性结论。")
    boot, pvals = {}, {}
    for s in have:
        boot[s] = {}
        pairs = list(MECH) + [(best_bs, "B0"), (best_bs, "B2")]
        for a, b in pairs:
            if a not in D["outer"][s].files:
                continue
            pb = {"B0": b0, "B2": b2}.get(b)
            if pb is None:
                pb = np.asarray(D["outer"][s][b], dtype=np.int64)
            boot[s][f"{a}_vs_{b}"] = boot_pair(
                np.asarray(D["outer"][s][a], dtype=np.int64), pb, y, qgrp, labels,
                n_boot=N_BOOT, seed=1000 + int(s))
    # Holm：对机制族 6 项，用三种子的**最大 p**（保守）做族内校正
    for a, b in MECH:
        key = f"{a}_vs_{b}"
        ps = [boot[s][key]["macro_f1"]["p_add_one"] for s in have if key in boot[s]]
        if ps:
            pvals[key] = round(float(max(ps)), 6)
    out["holm_mechanism_family"] = holm(pvals) if pvals else {}
    # 逐种子 Holm（族 = 每种子内的 6 项机制比较）
    out["holm_per_seed"] = {}
    for s in have:
        pv = {f"{a}_vs_{b}": boot[s][f"{a}_vs_{b}"]["macro_f1"]["p_add_one"]
              for a, b in MECH if f"{a}_vs_{b}" in boot[s]}
        if pv:
            out["holm_per_seed"][s] = holm(pv)

    # ---------- 因子主效应（配对差 + bootstrap）----------
    MAIN = {
        "BS_main_effect[E3-noContrast − E1-DualCE]": ("E3-noContrast", "E1-DualCE"),
        "CC_at_CE[E2 − E1-DualCE]": ("E2", "E1-DualCE"),
        "SupCon_at_CE[E2-SupCon − E1-DualCE]": ("E2-SupCon", "E1-DualCE"),
        "CC_at_BS[E3 − E3-noContrast]": ("E3", "E3-noContrast"),
        "SupCon_at_BS[E3-SupCon − E3-noContrast]": ("E3-SupCon", "E3-noContrast"),
        "SupCon_vs_CC_at_BS[E3-SupCon − E3]": ("E3-SupCon", "E3"),
        "SupCon_vs_CC_at_CE[E2-SupCon − E2]": ("E2-SupCon", "E2"),
    }
    out["main_effects"] = {}
    for name, (a, b) in MAIN.items():
        per_seed, d_macro, d_top = {}, [], []
        for s in have:
            if a not in D["outer"][s].files or b not in D["outer"][s].files:
                continue
            r = boot_pair(np.asarray(D["outer"][s][a], dtype=np.int64),
                          np.asarray(D["outer"][s][b], dtype=np.int64), y, qgrp, labels,
                          n_boot=N_BOOT, seed=5000 + int(s))
            per_seed[s] = {"d_macro_pp": r["macro_f1"]["delta_pp"],
                           "ci95_pp": r["macro_f1"]["ci95_pp"],
                           "p_display": r["macro_f1"]["p_display"],
                           "d_top1_pp": r["top1"]["delta_pp"]}
            d_macro.append(r["macro_f1"]["delta_pp"])
            d_top.append(r["top1"]["delta_pp"])
        if per_seed:
            out["main_effects"][name] = {
                "per_seed": per_seed,
                "mean_d_macro_pp": round(float(np.mean(d_macro)), 3),
                "mean_d_top1_pp": round(float(np.mean(d_top)), 3),
                "n_seeds_positive": int(sum(1 for v in d_macro if v > 0)),
                "n_seeds_ci_excludes_zero": int(sum(1 for v in per_seed.values()
                                                     if v["ci95_pp"][0] > 0 or v["ci95_pp"][1] < 0)),
            }
    out["paired_bootstrap"] = boot

    # ---------- 逐来源 + Holm ----------
    src_tbl, src_holm = {}, {}
    for s in have:
        for a in ARMS:
            if a not in D["outer"][s].files:
                continue
            pr = np.asarray(D["outer"][s][a], dtype=np.int64)
            key = f"s{s}_{a}"
            src_tbl[key], pv = {}, {}
            for src in SOURCES:
                m = D["qsrc"] == src
                ma = metrics_block(pr[m], y[m], labels, buckets)
                mb0 = metrics_block(b0[m], y[m], labels, buckets)
                bp = boot_pair(pr, b0, y, qgrp, labels, n_boot=2000, seed=3000 + int(s), mask=m)
                src_tbl[key][src] = {"n": int(m.sum()),
                                     "d_top1_pp": round((ma["top1"] - mb0["top1"]) * 100, 3),
                                     "d_macro_pp": round((ma["macro_f1"] - mb0["macro_f1"]) * 100, 3),
                                     "ci95_macro_pp": bp["macro_f1"]["ci95_pp"],
                                     "p_display": bp["macro_f1"]["p_display"]}
                pv[src] = bp["macro_f1"]["p_add_one"]
            src_holm[key] = holm(pv)
    out["per_source_vs_B0"], out["per_source_holm"] = src_tbl, src_holm

    # ---------- 覆盖对齐 Tail ----------
    cov_tail = {}
    for a in ARMS:
        vals_t27, vals_t30h = [], []
        for s in have:
            if a not in D["outer"][s].files:
                continue
            pr = np.asarray(D["outer"][s][a], dtype=np.int64)
            vals_t27.append(tail_f1_excl(pr, D, FOCUS_ZERO))
            vals_t30h.append(tail_f1_excl(pr, D, FOCUS_ZERO, mask=(D["fold"] != "H")))
        cov_tail[a] = {"tail27_mean": round(float(np.nanmean(vals_t27)), 6),
                       "tail27_excl_H_only": round(float(np.nanmean(vals_t30h)), 6)}
    b0_t27 = tail_f1_excl(b0, D, FOCUS_ZERO)
    b0_t30h = tail_f1_excl(b0, D, FOCUS_ZERO, mask=(D["fold"] != "H"))
    out["coverage_aligned_tail"] = {"excluded_classes": FOCUS_ZERO, "B0_tail27": round(b0_t27, 6),
                                    "B0_tail30_excl_H": round(b0_t30h, 6), "arms": cov_tail}

    # ---------- 池外救回 ----------
    in_pool = load_in_pool(y, D["fold"])
    outside = (b0 != y) & (~in_pool)
    resc = {"n_b0_errors": int((b0 != y).sum()), "n_out_of_pool": int(outside.sum()),
            "per_arm": {}}
    for a in ARMS:
        blk = {}
        for s in have:
            if a not in D["outer"][s].files:
                continue
            pr = np.asarray(D["outer"][s][a], dtype=np.int64)
            blk[s] = {"rescued": int((outside & (pr == y)).sum()),
                      "full_set_rescue": int(((b0 != y) & (pr == y)).sum()),
                      "full_set_damage": int(((b0 == y) & (pr != y)).sum())}
        if blk:
            blk["mean_rescued"] = round(float(np.mean([v["rescued"] for k, v in blk.items()
                                                       if k.isdigit()])), 2)
        resc["per_arm"][a] = blk
    out["pool_outside_rescue"] = resc

    # ---------- 梯度范数诊断 ----------
    runs_p = E21 / "exp021_runs.jsonl"
    grad = {}
    if runs_p.exists():
        recs = [json.loads(l) for l in runs_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        for a in ARMS:
            sub = [r for r in recs if r.get("tag") == "inner" and r["arm"] == a]
            for tau in sorted({r["tau"] for r in sub}):
                ss = [r for r in sub if r["tau"] == tau]
                if not ss:
                    continue
                grad[f"{a}|tau={tau}"] = {
                    "n": len(ss),
                    "grad_norm_mean": round(float(np.mean([r["grad_norm"] for r in ss])), 6),
                    "l_main_mean": round(float(np.mean([r["l_main"] for r in ss])), 6),
                    "l_aux_mean": round(float(np.mean([r["l_aux"] for r in ss])), 6),
                    "anchor_ratio": round(float(np.mean([r["diag"].get("valid_anchor_ratio", 0)
                                                         for r in ss])), 6)}
    out["gradient_diagnostics"] = grad
    out["inner_selection"] = {s: D["sel"][s] for s in D["sel"]}

    (E21 / "exp021_final.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                                           encoding="utf-8")
    print("=== 2×3 因子主表（3 种子均值）===")
    for a in ARMS:
        t = table[a]
        print(f"  {a:14s} top1={t['top1']['mean']:.4f}±{t['top1']['std']:.4f} "
              f"macro={t['macro_f1']['mean']:.4f}±{t['macro_f1']['std']:.4f} "
              f"tail={t['tail_f1']['mean']:.4f}  tau*={set(t['tau_star'].values())}")
    print(f"  {'B0':14s} top1={out['references']['B0']['top1']:.4f} "
          f"macro={out['references']['B0']['macro_f1']:.4f}")
    print(f"  {'B2':14s} top1={out['references']['B2']['top1']:.4f} "
          f"macro={out['references']['B2']['macro_f1']:.4f}")
    print(f"\n最佳 BS 臂 = {best_bs}")
    print("Holm（机制族 6 项）：")
    for k, v in out["holm_mechanism_family"].items():
        print(f"  {k:34s} p_raw={v['p_raw']} p_holm={v['p_holm']} reject={v['reject']}")
    print("\nwritten exp021_final.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
