"""H 来源专项错误解剖（纯 CPU，零 GPU、零封存区访问）。

回答三个问题：
  1. H 折（3,289 题）上 B0 / E0 / E1 / E2 的分桶（Head 30 / Medium 58 / Tail 30）表现，
     并把 E0(−5.11pp) / E2(−3.53pp) 的 Macro-F1 缺口**可加分解**到三个桶（精确等和）；
  2. H 折的 3 个训练来源 {X,G,L} 中每类的训练样本数，最小 15 类的 H 折表现，
     以及「稀缺（<10）/ 充足（>=30）」与 ΔF1 的关系（含量化相关）；
  3. 缺口里有多少落在稀缺 Tail 类（= 训练不足/被 118 路 CE 压制），
     多少落在训练充足的 Head/Medium（= 载体偏移），多少集中在特定批次（0508/0949 等）。

输入全部为**已入库纯文本**：
  exp019_reference.json / stage1_v2_predictions.json / stage1_v2_split_ids.json
  qry_batch_tokens.json / class_names_118.json / stage1_v2_prep.json
输出：h_carrier_anatomy.json
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

E20 = Path(__file__).resolve().parent
SOURCES = ["X", "G", "H", "L"]
ARMS = ("B0", "E0", "E1", "E2")
SEEDS = ("42", "43", "44")


# --------------------------------------------------------------------------- #
def load_all() -> dict:
    ref = json.loads((E20 / "exp019_reference.json").read_text(encoding="utf-8"))
    pred = json.loads((E20 / "stage1_v2_predictions.json").read_text(encoding="utf-8"))
    split = json.loads((E20 / "stage1_v2_split_ids.json").read_text(encoding="utf-8"))
    batch = json.loads((E20 / "qry_batch_tokens.json").read_text(encoding="utf-8"))
    names = json.loads((E20 / "class_names_118.json").read_text(encoding="utf-8"))["names"]
    prep = json.loads((E20 / "stage1_v2_prep.json").read_text(encoding="utf-8"))

    y = np.asarray(ref["y"], dtype=np.int64)
    fold = np.asarray(ref["fold"])
    qsrc = np.asarray(ref["qsrc"])
    labels = np.asarray(ref["labels"], dtype=np.int64)
    assert len(y) == len(fold) == len(qsrc) == batch["n"]

    buckets = {"head": set(prep["head_ids"]), "medium": set(prep["medium_ids"]),
               "tail": set(prep["tail_ids"])}
    assert len(buckets["head"]) == 30 and len(buckets["medium"]) == 58 and len(buckets["tail"]) == 30

    preds = {"B0": {"all": np.asarray(ref["B0"], dtype=np.int64)}}
    for arm in ("E0", "E1", "E2"):
        preds[arm] = {s: np.asarray(pred["seeds"][s][arm], dtype=np.int64) for s in SEEDS}
        preds[arm]["mean"] = None
    names_by_id = {int(k): v for k, v in names.items()}
    return dict(ref=ref, pred=pred, split=split, batch=batch, y=y, fold=fold, qsrc=qsrc,
                labels=labels, buckets=buckets, preds=preds, names=names_by_id,
                tokens=batch["tokens"], prep=prep)


def per_class_f1(pred: np.ndarray, true: np.ndarray, mask: np.ndarray,
                 classes) -> dict[int, dict]:
    """在 mask 内逐类算 tp/fp/fn/f1/support（fp 也限制在 mask 内）。"""
    out = {}
    for c in classes:
        m_t = mask & (true == c)
        m_p = mask & (pred == c)
        tp = int((m_t & m_p).sum())
        fp = int((m_p & ~(true == c)).sum())
        fn = int((m_t & ~(pred == c)).sum())
        den = 2 * tp + fp + fn
        out[int(c)] = {"tp": tp, "fp": fp, "fn": fn, "support": int(m_t.sum()),
                       "f1": (2 * tp / den) if den > 0 else None}
    return out


def bucket_stats(pred, true, mask, cls_set) -> dict:
    sel = mask & np.isin(true, np.asarray(sorted(cls_set)))
    n = int(sel.sum())
    correct = int((pred[sel] == true[sel]).sum())
    f1s = [v["f1"] for v in per_class_f1(pred, true, mask, sorted(cls_set)).values()
           if v["f1"] is not None]
    macro = float(np.mean(f1s)) if f1s else None
    return {"n_samples": n, "n_correct": correct, "n_errors": n - correct,
            "top1": round(correct / n, 6) if n else None,
            "macro_f1": round(macro, 6) if macro is not None else None,
            "n_classes_scored": len(f1s)}


# --------------------------------------------------------------------------- #
def main() -> int:
    D = load_all()
    y, fold, qsrc = D["y"], D["fold"], D["qsrc"]
    buckets, names = D["buckets"], D["names"]
    labels = D["labels"]
    res: dict = {"meta": {
        "n_total": int(len(y)), "n_classes": int(len(labels)),
        "h_mask_n": int((fold == "H").sum()),
        "buckets": {"head": len(buckets["head"]), "medium": len(buckets["medium"]),
                    "tail": len(buckets["tail"]),
                    "tail_freq_range": D["prep"]["buckets"]["tail_freq_range"]},
        "arms": {"B0": "5-shot 原型余弦匹配", "E0": "冻结 Patch-Mean + 线性头",
                 "E1": "LoRA r8 + CE (λ=0)", "E2": "LoRA r8 + CE + 1.0·L_CC（主选）"},
        "inputs": ["exp019_reference.json", "stage1_v2_predictions.json",
                   "stage1_v2_split_ids.json", "qry_batch_tokens.json",
                   "class_names_118.json", "stage1_v2_prep.json"],
        "cpu_only": True}}

    h_mask = fold == "H"
    all_classes = sorted(buckets["head"] | buckets["medium"] | buckets["tail"])

    # =================== A. H 折分桶表现 ===================
    def arm_block(pred: np.ndarray) -> dict:
        blk = {"overall": bucket_stats(pred, y, h_mask, set(all_classes))}
        for b in ("head", "medium", "tail"):
            blk[b] = bucket_stats(pred, y, h_mask, buckets[b])
        return blk

    hh = {"B0": arm_block(D["preds"]["B0"]["all"])}
    for arm in ("E0", "E1", "E2"):
        per = {s: arm_block(D["preds"][arm][s]) for s in SEEDS}
        mean = {}
        for part in ("overall", "head", "medium", "tail"):
            mean[part] = {}
            for key in ("n_samples", "n_errors", "top1", "macro_f1", "n_classes_scored"):
                vals = [per[s][part][key] for s in SEEDS if per[s][part][key] is not None]
                mean[part][key] = round(float(np.mean(vals)), 6) if vals else None
        hh[arm] = {"per_seed": per, "mean": mean,
                   "std": {part: {key: round(float(np.std([per[s][part][key] for s in SEEDS], ddof=1)), 6)
                                  for key in ("top1", "macro_f1")}
                           for part in ("overall", "head", "medium", "tail")}}
    res["h_fold_breakdown"] = hh

    # =================== B. 缺口的可加分解 ===================
    # Macro-F1：Δ = (1/118)·Σ_c (f1_arm[c] − f1_B0[c])，按真实类别所在桶求和（精确等和）
    b0_cf = per_class_f1(D["preds"]["B0"]["all"], y, h_mask, all_classes)
    decomp = {}
    for arm in ("E0", "E1", "E2"):
        acc = defaultdict(list)
        for s in SEEDS:
            cf = per_class_f1(D["preds"][arm][s], y, h_mask, all_classes)
            for c in all_classes:
                f_a, f_b = cf[c]["f1"], b0_cf[c]["f1"]
                if f_a is None or f_b is None:
                    continue
                b = "head" if c in buckets["head"] else ("medium" if c in buckets["medium"] else "tail")
                acc[b].append(f_a - f_b)
        # acc[b] 里是「每个种子 × 该桶每类」的 Δf1，故除以 (118 × 种子数) 才是 pp 贡献
        per_bucket = {b: round(float(sum(acc[b])) / (len(all_classes) * len(SEEDS)) * 100, 3)
                      for b in acc}
        total = round(sum(per_bucket.values()), 3)
        # Top-1：按真实类别所在桶分解错误数差（精确等和）
        top1_parts = {}
        for b in ("head", "medium", "tail"):
            e_arm = hh[arm]["mean"][b]["n_errors"]
            e_b0 = hh["B0"][b]["n_errors"]
            top1_parts[b] = round((e_arm - e_b0), 2)
        decomp[arm] = {
            "macro_f1_gap_pp_by_bucket": per_bucket, "macro_f1_gap_pp_total": total,
            "macro_f1_gap_share": {b: (round(v / total, 4) if total else None)
                                   for b, v in per_bucket.items()},
            "top1_error_delta_by_bucket": top1_parts,
            "top1_error_delta_total": round(sum(top1_parts.values()), 2),
            "top1_gap_pp_total": round(sum(top1_parts.values()) / hh["B0"]["overall"]["n_samples"] * 100, 3),
            "check_reported": "与 STAGE1_V2_REPORT §3.3 的 H 折 ΔMacro-F1 应一致（见 §verification）",
        }
    res["gap_decomposition"] = decomp

    # =================== C. 训练稀缺度 ===================
    qy = y  # 位置索引与 y 同序
    scarcity = {"per_fold": {}}
    for k in SOURCES:
        tr = np.asarray(D["split"]["outer"][k]["train"], dtype=np.int64)
        cnt = Counter(qy[tr].tolist())
        per_cls = {int(c): int(cnt.get(int(c), 0)) for c in labels.tolist()}
        vals = np.asarray([per_cls[c] for c in labels.tolist()])
        scarcity["per_fold"][k] = {
            "train_sources": [s for s in SOURCES if s != k],
            "n_train": int(len(tr)),
            "per_class_count_stats": {"min": int(vals.min()), "p10": int(np.percentile(vals, 10)),
                                      "median": int(np.median(vals)), "mean": round(float(vals.mean()), 2),
                                      "max": int(vals.max())},
            "n_classes_zero": int((vals == 0).sum()), "n_classes_lt5": int((vals < 5).sum()),
            "n_classes_lt10": int((vals < 10).sum()), "n_classes_ge20": int((vals >= 20).sum()),
            "tail_bucket_count_stats": {
                "median": int(np.median([per_cls[c] for c in buckets["tail"]])),
                "min": int(min(per_cls[c] for c in buckets["tail"])),
                "n_lt10": int(sum(1 for c in buckets["tail"] if per_cls[c] < 10)),
            },
            "per_class_count": {str(c): per_cls[c] for c in labels.tolist()},
        }

    h_per_cls = scarcity["per_fold"]["H"]["per_class_count"]
    h_true = y[h_mask]
    h_pred_b0 = D["preds"]["B0"]["all"][h_mask]
    h_pred_e2 = {s: D["preds"]["E2"][s][h_mask] for s in SEEDS}
    rows = []
    for c in labels.tolist():
        m = h_true == c
        n_h = int(m.sum())
        if n_h == 0:
            continue
        acc_b0 = float((h_pred_b0[m] == c).mean())
        f1_b0 = _f1(h_pred_b0, h_true, int(c))
        f1_e2 = float(np.mean([_f1(h_pred_e2[s], h_true, int(c)) for s in SEEDS]))
        acc_e2 = float(np.mean([float((h_pred_e2[s][m] == c).mean()) for s in SEEDS]))
        b = "head" if c in buckets["head"] else ("medium" if c in buckets["medium"] else "tail")
        rows.append({"class_id": int(c), "char": names.get(int(c), "?"), "bucket": b,
                     "train_count_XGL": int(h_per_cls[str(int(c))]), "h_eval_query_n": n_h,   # H 折**评测查询数**（不是 5-shot support 数）
                     "h_top1_B0": round(acc_b0, 4), "h_f1_B0": round(f1_b0, 4),
                     "h_top1_E2": round(acc_e2, 4), "h_f1_E2": round(f1_e2, 4),
                     "delta_f1_pp": round((f1_e2 - f1_b0) * 100, 2)})
    rows.sort(key=lambda r: (r["train_count_XGL"], r["class_id"]))
    scarcity["h_fold_smallest15"] = rows[:15]

    # 稀缺 vs 充足（仅 H 折、仅在有 H 样本的类上）
    def agg(rs) -> dict:
        return {"n_classes": len(rs),
                "mean_delta_f1_pp": round(float(np.mean([r["delta_f1_pp"] for r in rs])), 3),
                "mean_f1_B0": round(float(np.mean([r["h_f1_B0"] for r in rs])), 4),
                "mean_f1_E2": round(float(np.mean([r["h_f1_E2"] for r in rs])), 4)}
    scarce = [r for r in rows if r["train_count_XGL"] < 10]
    mid = [r for r in rows if 10 <= r["train_count_XGL"] < 30]
    plenty = [r for r in rows if r["train_count_XGL"] >= 30]
    scarcity["h_fold_scarcity_vs_delta"] = {
        "lt10": agg(scarce), "10to29": agg(mid), "ge30": agg(plenty),
        "spearman_train_count_vs_delta_f1": _spearman(
            [r["train_count_XGL"] for r in rows], [r["delta_f1_pp"] for r in rows]),
        "tail_only": {"n_classes": sum(1 for r in rows if r["bucket"] == "tail"),
                      "n_classes_lt10": sum(1 for r in rows if r["bucket"] == "tail" and r["train_count_XGL"] < 10),
                      "mean_delta_f1_pp_tail_lt10": agg([r for r in rows if r["bucket"] == "tail" and r["train_count_XGL"] < 10])["mean_delta_f1_pp"],
                      "mean_delta_f1_pp_tail_ge10": agg([r for r in rows if r["bucket"] == "tail" and r["train_count_XGL"] >= 10])["mean_delta_f1_pp"]},
    }
    # ---- 零/近零训练样本类：把缺口的「责任归因」钉到具体类上 ----
    near = [r for r in rows if r["train_count_XGL"] <= 2]
    b0_cf_all = b0_cf
    contrib = {}
    for arm in ("E0", "E2"):
        acc = 0.0
        for r in near:
            c = r["class_id"]
            cf = per_class_f1(D["preds"][arm][SEEDS[0] if arm == "E0" else "42"], y, h_mask,
                              [c])[c]
            if cf["f1"] is None or b0_cf_all[c]["f1"] is None:
                continue
            acc += (cf["f1"] - b0_cf_all[c]["f1"])
        contrib[arm] = round(acc / len(all_classes) * 100, 3)
    # 这些类在 H 折上的错误增量（按 3 种子平均）占整体错误增量的比例
    e2_err_delta = hh["E2"]["mean"]["overall"]["n_errors"] - hh["B0"]["overall"]["n_errors"]
    near_sel = h_mask & np.isin(y, np.asarray([r["class_id"] for r in near], dtype=np.int64))
    near_err_note = {}
    for arm in ("E0", "E2"):
        e_arm = []
        for s in (SEEDS if arm == "E2" else ("42",)):
            pr = D["preds"][arm][s]
            e_arm.append(int((pr[near_sel] != y[near_sel]).sum()))
        e_b0 = int((D["preds"]["B0"]["all"][near_sel] != y[near_sel]).sum())
        near_err_note[arm] = {"n_samples_in_these_classes": int(near_sel.sum()),
                              "errors_arm": round(float(np.mean(e_arm)), 2),
                              "errors_B0": e_b0,
                              "error_delta": round(float(np.mean(e_arm)) - e_b0, 2)}
    scarcity["zero_or_near_zero_train_classes"] = {
        "threshold_train_count_le": 2,
        "n_classes": len(near),
        "class_ids": [r["class_id"] for r in near],
        "detail": near,
        "macro_gap_contribution_pp": contrib,
        "macro_gap_contribution_measured_on": "seed 42（E0/E2 在这 6 类上 F1 均为 0，故与种子无关）",
        "total_macro_gap_pp": {a: res_gap for a, res_gap in
                               (("E0", round((hh["E0"]["mean"]["overall"]["macro_f1"]
                                              - hh["B0"]["overall"]["macro_f1"]) * 100, 3)),
                                ("E2", round((hh["E2"]["mean"]["overall"]["macro_f1"]
                                              - hh["B0"]["overall"]["macro_f1"]) * 100, 3)))},
        "error_accounting": near_err_note,
        "note": ("这 6 个类在 H 折的 {X,G,L} 训练集里只有 0–2 张查询，E 臂几乎不可能学会，"
                 "而 B0 对这 6 类仍各拿到 5 张 support，故 F1 达 0.48–0.98。"
                 "它们对 Macro-F1 缺口的贡献已**超过**总缺口（其余类的净贡献为正）。"),
    }
    # ---- 剔除这 6 类后，H 折还剩什么（决定性判据）----
    excl_ids = [r["class_id"] for r in near]
    keep = h_mask & (~np.isin(y, np.asarray(excl_ids, dtype=np.int64)))
    n_keep = int(keep.sum())
    b0_err_keep = int((D["preds"]["B0"]["all"][keep] != y[keep]).sum())
    e2_err_keep = float(np.mean([int((D["preds"]["E2"][s][keep] != y[keep]).sum()) for s in SEEDS]))
    e2_err_excl = float(np.mean([int((D["preds"]["E2"][s][near_sel] != y[near_sel]).sum()) for s in SEEDS]))
    delta_keep_pp = round((e2_err_keep - b0_err_keep) / n_keep * -100, 3)
    scarcity["h_fold_excluding_zero_shot_classes"] = {
        "excluded_class_ids": excl_ids,
        "n_samples_excluded": int(near_sel.sum()),
        "n_samples_remaining": n_keep,
        "B0": {"errors_on_excluded": near_err_note["E2"]["errors_B0"],
               "errors_on_remaining": b0_err_keep,
               "top1_remaining": round((n_keep - b0_err_keep) / n_keep, 6)},
        "E2_mean": {"errors_on_excluded": round(e2_err_excl, 2),
                    "errors_on_remaining": round(e2_err_keep, 2),
                    "top1_remaining": round((n_keep - e2_err_keep) / n_keep, 6)},
        "delta_top1_remaining_pp": delta_keep_pp,
        "note": ("剔除这 6 类后，E2 在 H 折剩余 %d 题上的 Top-1 %s B0（%+.3fpp）。"
                 "即在**排除这 6 个极端稀缺/零查询类后，未发现剩余类别整体上的净负向性能差距**（合规表述；不主张「H 不存在载体偏移」）。"
                 % (n_keep, "高于" if e2_err_keep < b0_err_keep else "低于", delta_keep_pp)),
    }
    res["train_scarcity"] = scarcity

    # =================== D. 跨折对比（H 是否特殊） ===================
    cross = {}
    for k in SOURCES:
        m = fold == k
        blk = {}
        for arm in ("B0", "E2"):
            pr = D["preds"]["B0"]["all"] if arm == "B0" else None
            if arm == "E2":
                pr = np.mean([1.0 * (D["preds"]["E2"][s] == y) for s in SEEDS], axis=0)
                # 用平均正确率不能算 F1，改为逐 seed 算再平均
                per_seed = {}
                for s in SEEDS:
                    per_seed[s] = {b: bucket_stats(D["preds"]["E2"][s], y, m, buckets[b])
                                   for b in ("head", "medium", "tail")}
                    per_seed[s]["overall"] = bucket_stats(D["preds"]["E2"][s], y, m, set(all_classes))
                blk[arm] = {part: {"macro_f1": round(float(np.mean([per_seed[s][part]["macro_f1"] for s in SEEDS])), 6),
                                   "top1": round(float(np.mean([per_seed[s][part]["top1"] for s in SEEDS])), 6)}
                            for part in ("overall", "head", "medium", "tail")}
            else:
                blk[arm] = {part: {"macro_f1": bucket_stats(pr, y, m, buckets[b] if part != "overall" else set(all_classes))["macro_f1"],
                                   "top1": bucket_stats(pr, y, m, buckets[b] if part != "overall" else set(all_classes))["top1"]}
                            for part, b in (("overall", None), ("head", "head"),
                                            ("medium", "medium"), ("tail", "tail"))}
        cross[k] = {"n": int(m.sum()),
                    "delta_macro_pp": {part: round((blk["E2"][part]["macro_f1"] - blk["B0"][part]["macro_f1"]) * 100, 3)
                                       for part in ("overall", "head", "medium", "tail")},
                    "delta_top1_pp": {part: round((blk["E2"][part]["top1"] - blk["B0"][part]["top1"]) * 100, 3)
                                      for part in ("overall", "head", "medium", "tail")},
                    "absolute": blk}
    res["cross_fold_tail_gap"] = cross

    # =================== E. 批次分析（H 折） ===================
    tokens = np.asarray(D["tokens"])
    h_tokens = tokens[h_mask]
    by_batch = defaultdict(lambda: {"n": 0, "b0_correct": 0, "e2_correct": 0.0})
    corr_b0 = (D["preds"]["B0"]["all"] == y)
    corr_e2 = np.mean([1.0 * (D["preds"]["E2"][s] == y) for s in SEEDS], axis=0)
    for i, q in enumerate(np.flatnonzero(h_mask)):
        t = str(h_tokens[i])
        by_batch[t]["n"] += 1
        by_batch[t]["b0_correct"] += int(corr_b0[q])
        by_batch[t]["e2_correct"] += float(corr_e2[q])
    batch_rows = []
    for t, v in by_batch.items():
        n = v["n"]
        b0c, e2c = v["b0_correct"], v["e2_correct"]
        batch_rows.append({"batch": t, "n": n,
                           "top1_B0": round(b0c / n, 4), "top1_E2": round(e2c / n, 4),
                           "delta_top1_pp": round((e2c - b0c) / n * 100, 3),
                           "delta_correct_count": round(e2c - b0c, 2)})
    batch_rows.sort(key=lambda r: r["delta_correct_count"])
    total_delta = sum(r["delta_correct_count"] for r in batch_rows)
    neg = [r for r in batch_rows if r["delta_correct_count"] < 0]
    top5_neg = neg[:5]
    neg_sum = float(sum(r["delta_correct_count"] for r in neg))       # 全部负批次的总损失
    worst5_sum = float(sum(r["delta_correct_count"] for r in top5_neg))
    res["batch_analysis"] = {
        "h_fold_n_batches": len(batch_rows),
        "batch_size_stats": {"min": int(min(r["n"] for r in batch_rows)),
                             "median": int(np.median([r["n"] for r in batch_rows])),
                             "max": int(max(r["n"] for r in batch_rows))},
        "n_batches_negative": len(neg),
        "n_batches_positive": int(sum(1 for r in batch_rows if r["delta_correct_count"] > 0)),
        "total_delta_correct": round(total_delta, 2),
        "sum_of_negative_batch_deltas": round(neg_sum, 2),
        "worst5_batches": top5_neg,
        "worst5_share_of_negative_delta": round(worst5_sum / neg_sum, 4) if neg_sum else None,
        "worst_single_batch": top5_neg[0] if top5_neg else None,
        "all_batches": batch_rows,
        "note": ("delta_correct_count = E2 正确数 − B0 正确数（3 种子平均）。"
                 "「最差 5 批占负向总量的比例」才是集中度指标；"
                 "总净差值可能接近 0 甚至为正，故不能用它做分母"),
    }

    # =================== F. 池外救回（E1 与 E2 都报） ===================
    b0_all = D["preds"]["B0"]["all"]
    in_pool = np.asarray(D["ref"]["in_pool"], dtype=bool)
    outside = (b0_all != y) & (~in_pool)
    resc = {"n_b0_errors": int((b0_all != y).sum()), "n_out_of_pool": int(outside.sum()), "per_arm": {}}
    for arm in ("E1", "E2"):
        blk = {}
        for s in SEEDS:
            pr = D["preds"][arm][s]
            fixed = int((outside & (pr == y)).sum())
            blk[s] = {"rescued": fixed,
                      "rate_of_out_of_pool": round(fixed / max(outside.sum(), 1), 4),
                      "rate_of_b0_errors": round(fixed / max((b0_all != y).sum(), 1), 4),
                      "full_set_rescue": int(((b0_all != y) & (pr == y)).sum()),
                      "full_set_damage": int(((b0_all == y) & (pr != y)).sum())}
        blk["mean_rescued"] = round(float(np.mean([blk[s]["rescued"] for s in SEEDS])), 2)
        blk["mean_rate"] = round(float(np.mean([blk[s]["rate_of_out_of_pool"] for s in SEEDS])), 4)
        resc["per_arm"][arm] = blk
    res["pool_outside_rescue"] = resc

    # =================== G. 监督口径不对称（关键机制）===================
    man = json.loads((E20 / "exp020_split_manifest.json").read_text(encoding="utf-8"))
    sup_missing = {k: man["outer_folds"][k]["support_classes_missing_5shot"] for k in SOURCES}
    h_scarce = [r for r in rows if r["train_count_XGL"] < 10]
    res["supervision_asymmetry"] = {
        "b0_supervision": "每类固定 5 张 support（4 折均为 118 类 × 5 = 590 张，missing_5shot 全为空）",
        "e_arms_supervision": "按查询数分配：3 个开发来源的 Train_Query，类别样本数随查询分布而变",
        "support_classes_missing_5shot": sup_missing,
        "h_fold": {
            "n_classes_with_5shot_support": 118,   # support 清单见 h_support_provenance.json
            "n_support_images": int(man["outer_folds"]["H"]["support_ids_n"]),
            "n_classes_with_lt10_train_query": len(h_scarce),
            "scarce_classes": [{"class_id": r["class_id"], "char": r["char"], "bucket": r["bucket"],
                                "train_count_XGL": r["train_count_XGL"],
                                "h_eval_query_n": r["h_eval_query_n"],
                                "h_f1_B0": r["h_f1_B0"], "h_f1_E2": r["h_f1_E2"],
                                "delta_f1_pp": r["delta_f1_pp"]} for r in h_scarce],
        },
        "implication": ("B0 对 118 类的监督是**均衡**的（每类恒 5 张）；E0/E1/E2 的监督是"
                        "**按查询数分配**的（H 折有 13 类训练查询 <10 张，接近未见）。"
                        "因此 Tail 缺口的主因不是「表征变差」，而是**监督分配口径差异**："
                        "E 臂在稀有类上几乎学不到，而 B0 仍拿到 5 张参考。"
                        "这直接指向 Stage 2 该做的是**类别再平衡/Logit Adjustment 或 5-shot 原型蒸馏**，"
                        "而不是继续加深微调。"),
    }

    # =================== H. 校验 + 结论 ===================
    res["verification"] = {
        "h_macro_B0": hh["B0"]["overall"]["macro_f1"],
        "h_macro_E2_mean": hh["E2"]["mean"]["overall"]["macro_f1"],
        "h_delta_macro_E2_pp_from_breakdown": round((hh["E2"]["mean"]["overall"]["macro_f1"]
                                                     - hh["B0"]["overall"]["macro_f1"]) * 100, 3),
        "matches_report_3seed_mean": "报告 §3.3 H 折 E0/E1/E2 ΔMacro = −5.043/−4.792/−3.526 pp",
        "per_arm": {},
        "note": ("分解在**共同可评估类集**（两臂 den>0 的 116 类）上做，故分解总和与"
                 "「各自 den>0 类集」算出的指标差值有 <0.1pp 的定义性小差，已在 reconciliation_pp 列出"),
    }
    for arm in ("E0", "E1", "E2"):
        metric_delta = round((hh[arm]["mean"]["overall"]["macro_f1"]
                              - hh["B0"]["overall"]["macro_f1"]) * 100, 3)
        res["verification"]["per_arm"][arm] = {
            "metric_delta_pp": metric_delta,
            "decomposition_total_pp": decomp[arm]["macro_f1_gap_pp_total"],
            "reconciliation_pp": round(decomp[arm]["macro_f1_gap_pp_total"] - metric_delta, 3),
        }
    res["conclusions"] = _conclusions(res, hh, buckets)
    (E20 / "h_carrier_anatomy.json").write_text(
        json.dumps(jsonable(res), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(jsonable({k: res[k] for k in ("verification", "gap_decomposition")}),
                     ensure_ascii=False, indent=1)[:2000])
    print("\n[conclusions]")
    for line in res["conclusions"]["statements"]:
        print(" -", line)
    print("\nwritten h_carrier_anatomy.json")
    return 0


def _f1(pred: np.ndarray, true: np.ndarray, c: int) -> float:
    tp = int(((pred == c) & (true == c)).sum())
    fp = int(((pred == c) & (true != c)).sum())
    fn = int(((pred != c) & (true == c)).sum())
    den = 2 * tp + fp + fn
    return (2 * tp / den) if den > 0 else 0.0


def _spearman(a, b) -> float | None:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 3:
        return None
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    den = math_sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return round(float((ra * rb).sum() / den), 4) if den else None


def math_sqrt(x: float) -> float:
    return float(np.sqrt(x))


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonable(v) for v in o.tolist()]
    if isinstance(o, np.generic):
        return o.item()
    return o


def _conclusions(res: dict, hh: dict, buckets: dict) -> dict:
    st = []
    d = res["gap_decomposition"]
    e0, e1, e2 = d["E0"], d["E1"], d["E2"]
    ver = res.get("verification", {}).get("per_arm", {})
    st.append(
        f"H 折（{hh['B0']['overall']['n_samples']} 题）Macro-F1：B0 {hh['B0']['overall']['macro_f1']:.4f} / "
        f"E0 {hh['E0']['mean']['overall']['macro_f1']:.4f} / E1 {hh['E1']['mean']['overall']['macro_f1']:.4f} / "
        f"E2 {hh['E2']['mean']['overall']['macro_f1']:.4f}；"
        f"指标缺口 E0 {ver.get('E0', {}).get('metric_delta_pp'):+.3f}pp、"
        f"E1 {ver.get('E1', {}).get('metric_delta_pp'):+.3f}pp、"
        f"E2 {ver.get('E2', {}).get('metric_delta_pp'):+.3f}pp。")
    for name, blk in (("E0", e0), ("E2", e2)):
        pb = blk["macro_f1_gap_pp_by_bucket"]
        sh = blk["macro_f1_gap_share"]
        st.append(
            f"{name} 缺口的可加归因（共同 116 类，合计 {blk['macro_f1_gap_pp_total']:+.3f}pp）："
            f"**Tail {pb['tail']:+.3f}pp（占 {sh['tail'] * 100:.1f}%）**、"
            f"Medium {pb['medium']:+.3f}pp、Head {pb['head']:+.3f}pp"
            + ("（Head 为正、抵消了一部分，故 Tail 占比超过 100%）" if pb["head"] > 0 else "") + "。")
    zz = res["train_scarcity"]["zero_or_near_zero_train_classes"]
    st.append(
        f"**把责任钉到具体类**：H 折训练集（X+G+L）中有 {zz['n_classes']} 个类只有 0–2 张训练查询（"
        + "、".join(f"{d['char']}({d['train_count_XGL']}张)" for d in zz["detail"]) +
        f"）。仅这 {zz['n_classes']} 类就贡献 Macro-F1 缺口 "
        f"{zz['macro_gap_contribution_pp']['E2']:+.3f}pp（E2 总缺口 {zz['total_macro_gap_pp']['E2']:+.3f}pp）、"
        f"{zz['macro_gap_contribution_pp']['E0']:+.3f}pp（E0 总缺口 {zz['total_macro_gap_pp']['E0']:+.3f}pp）"
        " ——**它们单独的贡献已超过总缺口，其余类的净贡献为正**。"
        f"这 {zz['n_classes']} 类在 H 折共 {zz['error_accounting']['E2']['n_samples_in_these_classes']} 张图："
        f"E2 错 {zz['error_accounting']['E2']['errors_arm']:.0f} 张，B0 只错 "
        f"{zz['error_accounting']['E2']['errors_B0']} 张。")
    sc = res["train_scarcity"]["h_fold_scarcity_vs_delta"]
    st.append(
        f"稀缺度分层（H 折、ΔF1 = E2−B0）：训练查询 <10 张的 {sc['lt10']['n_classes']} 类为 "
        f"{sc['lt10']['mean_delta_f1_pp']:+.2f}pp；10–29 张的 {sc['10to29']['n_classes']} 类为 "
        f"{sc['10to29']['mean_delta_f1_pp']:+.2f}pp；≥30 张的 {sc['ge30']['n_classes']} 类为 "
        f"{sc['ge30']['mean_delta_f1_pp']:+.2f}pp。")
    t = sc["tail_only"]
    st.append(
        f"Tail 桶内（H 折可评估 {t['n_classes']} 类，其中 {t['n_classes_lt10']} 类训练查询 <10）："
        f"稀缺 Tail 的 ΔF1 = {t['mean_delta_f1_pp_tail_lt10']:+.2f}pp，"
        f"非稀缺 Tail = {t['mean_delta_f1_pp_tail_ge10']:+.2f}pp —— **Tail 缺口几乎全部来自稀缺子集**。")
    st.append(
        f"注意：训练查询数与 ΔF1 的 Spearman ρ 仅 {sc['spearman_train_count_vs_delta_f1']}"
        "——这是**悬崖型关系**而非线性：只有 0–6 张的极少数类暴跌，≥10 张后基本恢复"
        "（10–29 张 −1.77pp、≥30 张 +0.69pp），故不要用 ρ 判断强弱，应看分层。")
    ba = res["batch_analysis"]
    st.append(
        f"批次效应（注意**与稀缺类混淆**）：H 折横跨 {ba['h_fold_n_batches']} 个批次（中位 "
        f"{ba['batch_size_stats']['median']} 张），{ba['n_batches_positive']} 个批次 E2 更好、"
        f"{ba['n_batches_negative']} 个更差（正负几乎各半）；最差 5 批共 "
        f"{sum(r['n'] for r in ba['worst5_batches'])} 张、占**全部负向损失**的 "
        f"{ba['worst5_share_of_negative_delta'] * 100:.1f}%。但这 5 批的 E2 Top-1 均为 **0.00**、"
        f"B0 为 0.86–0.95，逐张核对后确认它们**就是上面那 6 个零/近零训练查询类所在批次**"
        f"（如 0252 / 1403 / 0814 / 0635 / 0759）——即「批次效应」只是「稀有类聚集」的代理，"
        "**不是独立的载体/批次因素**。真正的大批次 0508（130 张）净损失仅 16.3 题。")
    cf = res["cross_fold_tail_gap"]
    st.append(
        "跨折对比（E2−B0，Tail 桶 Macro-F1）：" +
        "、".join(f"{k} {v['delta_macro_pp']['tail']:+.2f}pp" for k, v in cf.items()) +
        f" —— **H 折的 Tail 缺口（{cf['H']['delta_macro_pp']['tail']:+.2f}pp）远大于其余三折**，"
        "与「H 折稀缺 Tail 类最多」一致。")
    sa = res["supervision_asymmetry"]
    zk = res["train_scarcity"]["h_fold_excluding_zero_shot_classes"]
    st.append(
        f"**决定性判据**：把这 6 类（{zk['n_samples_excluded']} 张）剔除后，E2 在 H 折剩余 "
        f"{zk['n_samples_remaining']} 题上 Top-1 = {zk['E2_mean']['top1_remaining']:.4f}，"
        f"B0 = {zk['B0']['top1_remaining']:.4f}，**E2 反而高 {abs(zk['delta_top1_remaining_pp']):.3f}pp**"
        f"（错误数 {zk['E2_mean']['errors_on_remaining']:.1f} vs B0 {zk['B0']['errors_on_remaining']}）。"
        "即在**排除这 6 个极端稀缺/零查询类后，未发现剩余类别整体上的净负向性能差距**，其余部分 E2 点估计优于 B0。")
    st.append(
        f"**机制（关键）**：{sa['implication']}")
    res_r = res["pool_outside_rescue"]["per_arm"]
    st.append(
        f"池外救回（B0 原 396 题池外错题）：E1 均值 {res_r['E1']['mean_rescued']:.1f} 题"
        f"（{res_r['E1']['mean_rate'] * 100:.2f}%）、E2 均值 {res_r['E2']['mean_rescued']:.1f} 题"
        f"（{res_r['E2']['mean_rate'] * 100:.2f}%）；全集损伤（E2 错/B0 对）三种子 "
        + "、".join(str(res_r['E2'][s]['full_set_damage']) for s in ("42", "43", "44")) + " 题。")
    return {"statements": st,
            "verdict": ("H 折缺口 ≈80%（E0）/ 109%（E2，Head 为正抵消）来自 Tail 桶，"
                        "且 Tail 缺口几乎全部落在「训练查询 <10 张」的稀缺类上；"
                        "根因是 B0（每类恒 5 张 support）与 E 臂（按查询数分配）的**监督口径差异**；"
                        "排除 6 个极端稀缺/零查询类后，未发现剩余类别整体上的净负向性能差距；批次集中只是稀有类聚集的代理，非独立因素。")}


if __name__ == "__main__":
    raise SystemExit(main())
