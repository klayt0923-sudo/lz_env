"""EXP021 残余错题解剖 + 外部参照/逐来源补全（纯 CPU，零 GPU、零重训）。

输出：
  `exp021_extra_diagnostics.json`   —— E3-SupCon/E3-noContrast 对 B0/B2 的配对 Bootstrap + 逐来源
  `exp021_residual_error_anatomy.json` —— E3-SupCon 残余错题构成 + Top-20 混淆对 +
                                          Tail/分层的 Macro-Precision vs Macro-Recall 拆解
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

E21 = Path(__file__).resolve().parent
E20 = E21.parent / "exp_020_cross_carrier_repr"
sys.path.insert(0, str(E20))
from stage1_v2 import frozen_buckets                     # noqa: E402
from stage1_v2_report import boot_pair, holm             # noqa: E402

SEEDS = ("42", "43", "44")
SOURCES = ["X", "G", "H", "L"]
STRATA = (("L0_n0", 0, 0), ("L1_n1_2", 1, 2), ("L2_n3_9", 3, 9), ("L3_n10_plus", 10, 10 ** 9))
FOCUS_ZERO = [107, 126, 209]
N_BOOT = 10000


def load():
    blob = json.loads((E21 / "exp021_predictions.json").read_text(encoding="utf-8"))
    ref = blob["shared"]
    y = np.asarray(ref["y"], dtype=np.int64)
    labels = np.asarray(ref["labels"], dtype=np.int64)
    split = json.loads((E20 / "stage1_v2_split_ids.json").read_text(encoding="utf-8"))
    names = json.loads((E20 / "class_names_118.json").read_text(encoding="utf-8"))["names"]
    strat = np.full(len(y), -1, dtype=np.int64)
    ncnt = np.zeros(len(y), dtype=np.int64)
    for k in SOURCES:
        pos = np.asarray(split["outer"][k]["outer"], dtype=np.int64)
        tr = np.asarray(split["outer"][k]["train"], dtype=np.int64)
        cnt = Counter(y[tr].tolist())
        for i in pos:
            n = int(cnt.get(int(y[i]), 0))
            ncnt[i] = n
            for j, (_, lo, hi) in enumerate(STRATA):
                if lo <= n <= hi:
                    strat[i] = j
                    break
    assert (strat >= 0).all()
    return dict(blob=blob, y=y, labels=labels,
                qsrc=np.asarray(ref["qsrc"]), fold=np.asarray(ref["fold"]),
                qgrp=np.asarray(ref["qgrp"]), b0=np.asarray(ref["B0"], dtype=np.int64),
                b2=np.asarray(ref["B2"], dtype=np.int64),
                buckets=frozen_buckets(y), names={int(k): v for k, v in names.items()},
                strat=strat, ncnt=ncnt)


def prf(pred, true, labels, cls_keep=None, mask=None) -> dict:
    """Macro-Precision / Macro-Recall / Macro-F1（可选类子集与样本掩码）。"""
    if mask is not None:
        pred, true = pred[mask], true[mask]
    idx = {int(c): i for i, c in enumerate(labels.tolist())}
    L = len(labels)
    cm = np.zeros((L, L), np.int64)
    pi = np.array([idx.get(int(p), -1) for p in pred])
    yi = np.array([idx.get(int(t), -1) for t in true])
    ok = (pi >= 0) & (yi >= 0)
    np.add.at(cm, (yi[ok], pi[ok]), 1)
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    den = 2 * tp + fp + fn
    sup = cm.sum(1).astype(float)
    valid = den > 0
    if cls_keep is not None:
        sub = np.zeros(L, bool)
        for c in cls_keep:
            if int(c) in idx:
                sub[idx[int(c)]] = True
        valid &= sub
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
    rec = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0.0)
    f1 = np.where(valid, 2 * tp / np.maximum(den, 1e-12), 0.0)
    return {"macro_precision": round(float(prec[valid].mean()), 6) if valid.any() else None,
            "macro_recall": round(float(rec[valid].mean()), 6) if valid.any() else None,
            "macro_f1": round(float(f1[valid].mean()), 6) if valid.any() else None,
            "n_classes": int(valid.sum()),
            "micro_recall": round(float(tp.sum() / max(sup.sum(), 1)), 6),
            "micro_precision": round(float(tp.sum() / max(cm.sum(), 1)), 6)}


def main() -> int:
    D = load()
    y, labels, buckets, names = D["y"], D["labels"], D["buckets"], D["names"]
    b0, b2, qgrp, qsrc, fold, strat, ncnt = (D["b0"], D["b2"], D["qgrp"], D["qsrc"],
                                             D["fold"], D["strat"], D["ncnt"])
    arms = D["blob"]["arms"]
    A, B = "E3-SupCon", "E3-noContrast"
    tail30 = list(buckets["tail"])

    # ================= 1. 外部参照 + 逐来源 =================
    extra = {"meta": {"n": int(len(y)), "seeds": list(SEEDS),
                      "p_convention": "add-one p=min(1,2(k+1)/(B+1))，<1e-4 记 <0.0001",
                      "n_boot": N_BOOT},
             "external_pairs": {}, "per_source_vs_B0": {}, "holm_per_seed": {}}
    for a in (A, B):
        for ref_name, ref_pred in (("B0", b0), ("B2", b2)):
            key = f"{a}_vs_{ref_name}"
            per = {}
            for s in SEEDS:
                pr = np.asarray(arms[s][a], dtype=np.int64)
                per[s] = boot_pair(pr, ref_pred, y, qgrp, labels, n_boot=N_BOOT, seed=7000 + int(s))
            extra["external_pairs"][key] = {
                "per_seed": per,
                "mean_delta_pp": {m: round(float(np.mean([per[s][m]["delta_pp"] for s in SEEDS])), 3)
                                  for m in ("top1", "macro_f1")},
                "all_seeds_ci_exclude_zero": {
                    m: bool(all(per[s][m]["ci95_pp"][0] > 0 or per[s][m]["ci95_pp"][1] < 0
                                for s in SEEDS)) for m in ("top1", "macro_f1")},
                "p_display": {s: {m: per[s][m]["p_display"] for m in ("top1", "macro_f1")}
                              for s in SEEDS},
            }
        # 逐来源 vs B0
        for s in SEEDS:
            pr = np.asarray(arms[s][a], dtype=np.int64)
            key = f"s{s}_{a}_vs_B0"
            blk, pv = {}, {}
            for src in SOURCES:
                m = qsrc == src
                pr_a = prf(pr, y, labels, mask=m)
                pr_0 = prf(b0, y, labels, mask=m)
                bp = boot_pair(pr, b0, y, qgrp, labels, n_boot=2000, seed=8000 + int(s), mask=m)
                blk[src] = {"n": int(m.sum()),
                            "top1_arm": pr_a["micro_recall"], "top1_B0": pr_0["micro_recall"],
                            "d_top1_pp": round((pr_a["micro_recall"] - pr_0["micro_recall"]) * 100, 3),
                            "d_macro_pp": round((pr_a["macro_f1"] - pr_0["macro_f1"]) * 100, 3),
                            "direction": "positive" if pr_a["macro_f1"] > pr_0["macro_f1"] else "negative",
                            "ci95_macro_pp": bp["macro_f1"]["ci95_pp"],
                            "p_display": bp["macro_f1"]["p_display"]}
                pv[src] = bp["macro_f1"]["p_add_one"]
            extra["per_source_vs_B0"][key] = blk
            extra["holm_per_seed"][key] = holm(pv)
    (E21 / "exp021_extra_diagnostics.json").write_text(
        json.dumps(extra, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ================= 2. 残余错题解剖 =================
    res = {"meta": {"n": int(len(y)), "arms": [A, B], "seeds": list(SEEDS),
                    "strata": [{"name": n, "range": [lo, hi]} for n, lo, hi in STRATA],
                    "tail30_n": len(tail30), "zero_query_classes": FOCUS_ZERO}}

    # 2.1 总体残余错题（3 种子平均）
    err = {a: np.mean([float((np.asarray(arms[s][a], dtype=np.int64) != y).sum())
                       for s in SEEDS]) for a in (A, B)}
    res["overall_errors"] = {a: {"mean_errors": round(err[a], 2),
                                 "error_rate": round(err[a] / len(y), 6)} for a in (A, B)}

    # 2.2 零查询类 vs 可训练类
    zero_mask = np.isin(y, np.asarray(FOCUS_ZERO, dtype=np.int64))
    res["error_split"] = {}
    for a in (A, B):
        z = np.mean([int((np.asarray(arms[s][a], dtype=np.int64)[zero_mask] != y[zero_mask]).sum())
                     for s in SEEDS])
        tot = err[a]
        res["error_split"][a] = {
            "n_zero_query_samples": int(zero_mask.sum()),
            "errors_on_zero_query_classes": round(z, 2),
            "errors_on_trainable_classes": round(tot - z, 2),
            "share_from_zero_query": round(z / max(tot, 1e-9), 4),
        }

    # 2.3 可训练类残余错题的分桶 / 分来源
    trainable = ~zero_mask
    for a in (A, B):
        preds = [np.asarray(arms[s][a], dtype=np.int64) for s in SEEDS]
        bucket_cnt = {b: 0.0 for b in ("head", "medium", "tail")}
        src_cnt = {s: 0.0 for s in SOURCES}
        stratum_cnt = {name: 0.0 for name, _, _ in STRATA}
        for pr in preds:
            bad = (pr != y) & trainable
            for i in np.flatnonzero(bad):
                c = int(y[i])
                bucket_cnt["head" if c in buckets["head"] else
                          ("medium" if c in buckets["medium"] else "tail")] += 1
                src_cnt[str(qsrc[i])] += 1
                for j, (name, _, _) in enumerate(STRATA):
                    if strat[i] == j:
                        stratum_cnt[name] += 1
                        break
        tot = sum(buf for buf in preds[0].shape)  # placeholder
        n_tr_err = res["error_split"][a]["errors_on_trainable_classes"]
        res.setdefault("trainable_residual", {})[a] = {
            "n_errors_trainable_mean": round(n_tr_err, 2),
            "by_bucket": {k: {"n": round(v / len(SEEDS), 2),
                              "share": round(v / len(SEEDS) / max(n_tr_err, 1e-9), 4)}
                          for k, v in bucket_cnt.items()},
            "by_source": {k: {"n": round(v / len(SEEDS), 2),
                              "share": round(v / len(SEEDS) / max(n_tr_err, 1e-9), 4)}
                          for k, v in src_cnt.items()},
            "by_stratum": {k: {"n": round(v / len(SEEDS), 2),
                               "share": round(v / len(SEEDS) / max(n_tr_err, 1e-9), 4)}
                           for k, v in stratum_cnt.items()},
        }

    # 2.4 Top-20 混淆对（可训练类，3 种子平均；双向合并）
    def pairs_of(preds, mask):
        c = Counter()
        for pr in preds:
            bad = (pr != y) & mask
            for i in np.flatnonzero(bad):
                c[(int(y[i]), int(pr[i]))] += 1
        return {k: v / len(preds) for k, v in c.items()}

    pa = pairs_of([np.asarray(arms[s][A], dtype=np.int64) for s in SEEDS], trainable)
    directed = sorted(pa.items(), key=lambda kv: -kv[1])[:20]
    merged = defaultdict(float)
    for (t, p), v in pa.items():
        merged[tuple(sorted((t, p)))] += v
    top20 = []
    n_tr_err = res["error_split"][A]["errors_on_trainable_classes"]
    for (t, p), v in sorted(merged.items(), key=lambda kv: -kv[1])[:20]:
        top20.append({"pair": [int(t), int(p)],
                      "chars": [names.get(int(t), "?"), names.get(int(p), "?")],
                      "error_count_mean": round(v, 2),
                      "share_of_trainable_residual": round(v / max(n_tr_err, 1e-9), 4),
                      "directed_top": int(sorted([(t, p), (p, t)],
                                                 key=lambda k: -pa.get(k, 0))[0][0])})
    top20_sum = sum(x["error_count_mean"] for x in top20)
    res["top20_confusion_pairs_supcon"] = {
        "pairs": top20,
        "sum_of_top20": round(top20_sum, 2),
        "top20_share_of_trainable_residual": round(top20_sum / max(n_tr_err, 1e-9), 4),
        "top20_share_of_all_residual": round(top20_sum / max(err[A], 1e-9), 4),
        "directed_top10": [{"pair": list(k), "chars": [names.get(k[0], "?"), names.get(k[1], "?")],
                            "n": round(v, 2)} for k, v in directed[:10]],
    }

    # 2.5 Precision/Recall 拆解（Tail-30 与各层）
    prf_tbl = {}
    for a in (A, B):
        preds = [np.asarray(arms[s][a], dtype=np.int64) for s in SEEDS]
        blk = {"overall": {}, "tail30": {}, "tail27": {}, "by_stratum": {}}
        for tag, keep, mask in (("overall", None, None),
                                ("tail30", tail30, None),
                                ("tail27", [c for c in tail30 if c not in FOCUS_ZERO], None)):
            r = [prf(pr, y, labels, cls_keep=keep, mask=mask) for pr in preds]
            blk[tag] = {k: round(float(np.mean([x[k] for x in r])), 6) for k in
                        ("macro_precision", "macro_recall", "macro_f1",
                         "micro_precision", "micro_recall")}
        for j, (name, _, _) in enumerate(STRATA):
            m = strat == j
            r = [prf(pr, y, labels, cls_keep=tail30, mask=m) for pr in preds]
            blk["by_stratum"][name] = {
                "n_samples": int(m.sum()),
                "tail_macro_precision": round(float(np.mean([x["macro_precision"] for x in r])), 6),
                "tail_macro_recall": round(float(np.mean([x["macro_recall"] for x in r])), 6),
                "all_macro_precision": round(float(np.mean(
                    [prf(pr, y, labels, mask=m)["macro_precision"] for pr in preds])), 6),
                "all_macro_recall": round(float(np.mean(
                    [prf(pr, y, labels, mask=m)["macro_recall"] for pr in preds])), 6),
                "all_top1": round(float(np.mean([(pr[m] == y[m]).mean() for pr in preds])), 6),
            }
        prf_tbl[a] = blk
    res["precision_recall"] = prf_tbl

    # 2.6 净救回 / 净损伤（A vs B，逐样本）
    resc, dmg = Counter(), Counter()
    resc_cls, dmg_cls = Counter(), Counter()
    for s in SEEDS:
        pa_s = np.asarray(arms[s][A], dtype=np.int64)
        pb_s = np.asarray(arms[s][B], dtype=np.int64)
        ok_a, ok_b = pa_s == y, pb_s == y
        for i in np.flatnonzero(ok_a & ~ok_b):
            resc[(int(y[i]), int(pb_s[i]))] += 1
            resc_cls[int(y[i])] += 1
        for i in np.flatnonzero(ok_b & ~ok_a):
            dmg[(int(y[i]), int(pa_s[i]))] += 1
            dmg_cls[int(y[i])] += 1
    n = len(SEEDS)
    res["net_rescue_damage_vs_noContrast"] = {
        "n_rescued_mean": round(sum(resc.values()) / n, 2),
        "n_damaged_mean": round(sum(dmg.values()) / n, 2),
        "net_mean": round((sum(resc.values()) - sum(dmg.values())) / n, 2),
        "rescued_cls_top10": [{"class_id": int(c), "char": names.get(int(c), "?"),
                               "n": round(v / n, 2)}
                              for c, v in resc_cls.most_common(10)],
        "damaged_cls_top10": [{"class_id": int(c), "char": names.get(int(c), "?"),
                               "n": round(v / n, 2)}
                              for c, v in dmg_cls.most_common(10)],
        "rescued_pairs_top10": [{"pair": list(k), "chars": [names.get(k[0], "?"), names.get(k[1], "?")],
                                 "n": round(v / n, 2)} for k, v in resc.most_common(10)],
        "damaged_pairs_top10": [{"pair": list(k), "chars": [names.get(k[0], "?"), names.get(k[1], "?")],
                                 "n": round(v / n, 2)} for k, v in dmg.most_common(10)],
    }

    (E21 / "exp021_residual_error_anatomy.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ---- 打印摘要 ----
    print("=== 外部参照（Macro-F1 均值 Δpp / 3 种子 CI 全排除 0?）===")
    for k, v in extra["external_pairs"].items():
        print(f"  {k:30s} dTop1={v['mean_delta_pp']['top1']:+.3f} dMacro={v['mean_delta_pp']['macro_f1']:+.3f} "
              f"CI全排除0: top1={v['all_seeds_ci_exclude_zero']['top1']} macro={v['all_seeds_ci_exclude_zero']['macro_f1']}")
    print("\n=== 残余错题 ===")
    for a in (A, B):
        es = res["error_split"][a]
        print(f"  {a:16s} errors={res['overall_errors'][a]['mean_errors']:.1f} "
              f"零查询类={es['errors_on_zero_query_classes']:.0f} "
              f"可训练={es['errors_on_trainable_classes']:.0f} "
              f"(零查询占 {es['share_from_zero_query']*100:.1f}%)")
    tr = res["trainable_residual"][A]
    print("  可训练残余 by bucket:", {k: v["share"] for k, v in tr["by_bucket"].items()})
    print("  可训练残余 by source:", {k: v["share"] for k, v in tr["by_source"].items()})
    print(f"  Top20 混淆对占可训练残余: {res['top20_confusion_pairs_supcon']['top20_share_of_trainable_residual']*100:.1f}%")
    print("\n=== Tail-30 Precision / Recall ===")
    for a in (A, B):
        t = prf_tbl[a]["tail30"]
        print(f"  {a:16s} P={t['macro_precision']:.4f} R={t['macro_recall']:.4f} F1={t['macro_f1']:.4f}")
    print("\n=== 分层（Tail-30 子集）===")
    for name, _, _ in STRATA:
        x, yv = prf_tbl[A]["by_stratum"][name], prf_tbl[B]["by_stratum"][name]
        if x["n_samples"] == 0:
            continue
        print(f"  {name:12s} n={x['n_samples']:5d} | SupCon P={x['tail_macro_precision']:.3f} "
              f"R={x['tail_macro_recall']:.3f} | noContrast P={yv['tail_macro_precision']:.3f} "
              f"R={yv['tail_macro_recall']:.3f}")
    nd = res["net_rescue_damage_vs_noContrast"]
    print(f"\n净救回={nd['n_rescued_mean']} 净损伤={nd['n_damaged_mean']} 净={nd['net_mean']}")
    print("written 2 files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
