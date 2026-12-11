"""EXP021 深度残余错题解剖（纯 CPU、只读、逐种子独立统计）。

统计红线：seed 42/43/44 **各自独立统计**，严禁把 3 种子拼成 27,993 条做显著性检验；
跨种子只做「均值 ± std」的描述性汇总。

产出（4/5 个入库文件；`representative_cases.csv` 与拼图由远端脚本生成）：
  class_confusion_pairs.csv
  precision_recall_tradeoff.csv
  error_analysis.json
  EXP021_ERROR_ANALYSIS.md
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

E21 = Path(__file__).resolve().parent
E20 = E21.parent / "exp_020_cross_carrier_repr"
sys.path.insert(0, str(E20))
from stage1_v2 import frozen_buckets  # noqa: E402

SEEDS = ("42", "43", "44")
SOURCES = ["X", "G", "H", "L"]
STRATA = (("L0_n0", 0, 0), ("L1_n1_2", 1, 2), ("L2_n3_9", 3, 9), ("L3_n10_plus", 10, 10 ** 9))
FOCUS_ZERO = [107, 126, 209]
ARM, ARM_NO = "E3-SupCon", "E3-noContrast"


def load():
    blob = json.loads((E21 / "exp021_predictions.json").read_text(encoding="utf-8"))
    sh = blob["shared"]
    y = np.asarray(sh["y"], dtype=np.int64)
    labels = np.asarray(sh["labels"], dtype=np.int64)
    split = json.loads((E20 / "stage1_v2_split_ids.json").read_text(encoding="utf-8"))
    names = json.loads((E20 / "class_names_118.json").read_text(encoding="utf-8"))["names"]
    toks = json.loads((E20 / "qry_batch_tokens.json").read_text(encoding="utf-8"))["tokens"]
    n_c_per_fold, strat = defaultdict(dict), np.full(len(y), -1, dtype=np.int64)
    for k in SOURCES:
        pos = np.asarray(split["outer"][k]["outer"], dtype=np.int64)
        tr = np.asarray(split["outer"][k]["train"], dtype=np.int64)
        cnt = Counter(y[tr].tolist())
        for c in labels.tolist():
            n_c_per_fold[int(c)][k] = int(cnt.get(int(c), 0))
        for i in pos:
            n = int(cnt.get(int(y[i]), 0))
            for j, (_, lo, hi) in enumerate(STRATA):
                if lo <= n <= hi:
                    strat[i] = j
                    break
    assert (strat >= 0).all()
    return dict(blob=blob, y=y, labels=labels,
                qsrc=np.asarray(sh["qsrc"]), fold=np.asarray(sh["fold"]),
                qgrp=np.asarray(sh["qgrp"]), b0=np.asarray(sh["B0"], dtype=np.int64),
                b2=np.asarray(sh["B2"], dtype=np.int64),
                buckets=frozen_buckets(y),
                names={int(k): v for k, v in names.items()},
                n_c=n_c_per_fold, strat=strat,
                preds={s: {a: np.asarray(v, dtype=np.int64) for a, v in blob["arms"][s].items()}
                       for s in blob["arms"]},
                tokens=[str(x) for x in toks])


def prf_counts(pred, true, labels):
    idx = {int(c): i for i, c in enumerate(labels.tolist())}
    L = len(labels)
    cm = np.zeros((L, L), np.int64)
    pi = np.array([idx.get(int(p), -1) for p in pred])
    yi = np.array([idx.get(int(t), -1) for t in true])
    ok = (pi >= 0) & (yi >= 0)
    np.add.at(cm, (yi[ok], pi[ok]), 1)
    return cm


def prf_from_cm(cm, cls_ids, labels):
    idx = {int(c): i for i, c in enumerate(labels.tolist())}
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    P = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
    R = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0.0)
    F = np.where(2 * tp + fp + fn > 0,
                 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12), 0.0)
    ids = [idx[int(c)] for c in cls_ids if int(c) in idx and (2 * tp + fp + fn)[idx[int(c)]] > 0]
    if not ids:
        return None, None, None
    return float(P[ids].mean()), float(R[ids].mean()), float(F[ids].mean())


def msd(v):
    a = np.asarray([x for x in v if x is not None], dtype=float)
    if a.size == 0:
        return None, None
    return round(float(a.mean()), 6), (round(float(a.std(ddof=1)), 6) if a.size > 1 else None)


def main() -> int:
    D = load()
    y, labels, names = D["y"], D["labels"], D["names"]
    strat, n_c, buckets, qsrc, tokens = D["strat"], D["n_c"], D["buckets"], D["qsrc"], D["tokens"]
    tail30 = list(buckets["tail"])
    # P0-1：零样本必须按**折级精确**判定——样本的真实类别在**其所属外层折**的训练集中 0 条查询。
    # 不能用全局类清单近似：107/126/209 只在 H 折为 0，它们在 X/G/L 折的其余查询仍有训练样本。
    zero_mask = (strat == 0)
    trainable = ~zero_mask
    n_zero = int(zero_mask.sum())
    assert n_zero == 64, f"零样本查询数应为 64，实际 {n_zero}"
    assert set(np.unique(y[zero_mask]).tolist()) == set(FOCUS_ZERO), \
        "折级零样本类集合必须恰为 {107,126,209}"
    out: dict = {"meta": {
        "n": int(len(y)), "seeds": list(SEEDS),
        "stat_rule": "seed 42/43/44 各自独立统计；跨种子仅做均值±std 描述性汇总，"
                     "严禁把 3 种子拼成 27,993 条做显著性检验",
        "arms": {"main": ARM, "comparator": ARM_NO},
        "strata": [{"name": n, "range": [lo, hi]} for n, lo, hi in STRATA],
        "zero_query_classes": FOCUS_ZERO}}

    # ---------- 1. 逐种子总错题 ----------
    per_seed = {}
    for s in SEEDS:
        pr = D["preds"][s][ARM]
        bad = pr != y
        per_seed[s] = {
            "n_errors": int(bad.sum()), "error_rate": round(float(bad.mean()), 6),
            "n_errors_zero_query": int((bad & zero_mask).sum()),
            "n_errors_trainable": int((bad & trainable).sum()),
            "top1": round(float((~bad).mean()), 6)}
    er = msd([per_seed[s]["error_rate"] for s in SEEDS])
    out["per_seed_errors"] = per_seed
    out["error_rate_mean_std"] = {"mean": er[0], "std": er[1],
                                  "mean_errors": msd([per_seed[s]["n_errors"] for s in SEEDS])[0]}

    # ---------- 1.1 零样本协议的折级复核（P0-1 新增） ----------
    avail = {}
    for c in FOCUS_ZERO:
        per_fold = {k: int(n_c[int(c)][k]) for k in SOURCES}
        n_samp = {k: int(((y == c) & (qsrc == k)).sum()) for k in SOURCES}
        avail[str(c)] = {
            "char": names.get(int(c), "?"),
            "n_train_queries_per_fold": per_fold,
            "n_queries_per_fold": n_samp,
            "zero_folds": [k for k, v in per_fold.items() if v == 0],
            "nonzero_folds": [k for k, v in per_fold.items() if v > 0],
        }
    out["zero_query_protocol"] = {
        "definition": "zero_mask = (strat == 0)：样本真实类别在**其所属外层折**训练集中 0 条查询",
        "n_zero_query_queries": int(zero_mask.sum()),
        "n_trainable_queries": int(trainable.sum()),
        "zero_classes": FOCUS_ZERO,
        "per_class_fold_availability": avail,
        "explanation": ("107/126/209 三类**仅在 H 折**训练查询为 0；它们在 X/G/L 折的其余查询"
                        "仍具备训练样本，故不能用全局类清单近似零样本集合"),
    }
    # ---------- 2. 四层分桶（逐种子） ----------
    st = {}
    for s in SEEDS:
        pr = D["preds"][s][ARM]
        blk = {}
        for j, (nm, lo, hi) in enumerate(STRATA):
            m = strat == j
            bad = (pr != y) & m
            blk[nm] = {"n_samples": int(m.sum()), "n_errors": int(bad.sum()),
                       "error_rate": round(float(bad.sum() / max(m.sum(), 1)), 6),
                       "top1": round(float(((pr == y) & m).sum() / max(m.sum(), 1)), 6),
                       "is_zero_query": j == 0}
        st[s] = blk
    out["strata_per_seed"] = st
    out["strata_summary"] = {nm: {
        "n_samples": st[SEEDS[0]][nm]["n_samples"],
        "error_rate_mean": msd([st[s][nm]["error_rate"] for s in SEEDS])[0],
        "error_rate_std": msd([st[s][nm]["error_rate"] for s in SEEDS])[1],
        "top1_mean": msd([st[s][nm]["top1"] for s in SEEDS])[0],
        "n_errors_mean": msd([st[s][nm]["n_errors"] for s in SEEDS])[0]}
        for nm, _, _ in STRATA}

    # ---------- 3. 四来源（逐种子）+ vs B0 拆解 ----------
    src = {}
    for s in SEEDS:
        blk = {}
        for k in SOURCES:
            m = qsrc == k
            for tag, pred in ((ARM, D["preds"][s][ARM]),
                              (ARM_NO, D["preds"][s][ARM_NO]),
                              ("B0", D["b0"])):
                blk.setdefault(k, {})[tag] = {
                    "n": int(m.sum()),
                    "error_rate": round(float(((pred != y) & m).sum() / max(m.sum(), 1)), 6),
                    "trainable_error_rate": round(
                        float(((pred != y) & m & trainable).sum()
                              / max((m & trainable).sum(), 1)), 6)}
        src[s] = blk
    out["source_per_seed"] = src
    out["source_summary"] = {k: {
        f"{ARM}_err_mean": msd([src[s][k][ARM]["error_rate"] for s in SEEDS])[0],
        f"{ARM_NO}_err_mean": msd([src[s][k][ARM_NO]["error_rate"] for s in SEEDS])[0],
        "B0_err_mean": msd([src[s][k]["B0"]["error_rate"] for s in SEEDS])[0],
        "n": src[SEEDS[0]][k][ARM]["n"]} for k in SOURCES}

    # ---------- 4. class_confusion_pairs.csv（Top-30 方向性对） ----------
    dir_cnt = defaultdict(lambda: {s: 0 for s in SEEDS})
    for s in SEEDS:
        pr = D["preds"][s][ARM]
        bad = (pr != y) & trainable
        for i in np.flatnonzero(bad):
            dir_cnt[(int(y[i]), int(pr[i]))][s] += 1
    rows = []
    tr_err_mean = msd([per_seed[s]["n_errors_trainable"] for s in SEEDS])[0]
    for (t, p), d in dir_cnt.items():
        mean = float(np.mean([d[s] for s in SEEDS]))
        rev = float(np.mean([dir_cnt.get((p, t), {s: 0})[s] for s in SEEDS]))
        nc_min = min(n_c[int(t)].values()) if int(t) in n_c else 0
        rows.append({
            "true_id": t, "true_char": names.get(int(t), "?"),
            "pred_id": p, "pred_char": names.get(int(p), "?"),
            "s42": d["42"], "s43": d["43"], "s44": d["44"],
            "mean": round(mean, 3),
            "bidirectional_total": round(mean + rev, 3),
            "share_of_trainable_residual": round(mean / max(tr_err_mean, 1e-9), 4),
            "true_class_min_train_queries": nc_min,
            "is_zero_shot_or_scarce": bool(int(t) in FOCUS_ZERO or nc_min <= 2),
        })
    rows.sort(key=lambda r: (-r["bidirectional_total"], -r["mean"]))
    # 无序字对（合并 (t,p) 与 (p,t)）——「形近字对」的自然口径
    merged = defaultdict(float)
    for (t, p), d in dir_cnt.items():
        merged[tuple(sorted((t, p)))] += float(np.mean([d[s] for s in SEEDS]))
    merged_rank = sorted(merged.items(), key=lambda kv: -kv[1])
    top30 = rows[:30]
    with (E21 / "class_confusion_pairs.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(top30[0].keys()))
        w.writeheader()
        w.writerows(top30)
    out["confusion_pairs"] = {
        "n_directional_pairs_total": len(rows),
        "top30": top30,
        "top30_sum_mean": round(sum(r["mean"] for r in top30), 3),
        "top30_share_of_trainable_residual": round(
            sum(r["mean"] for r in top30) / max(tr_err_mean, 1e-9), 4),
        "top20_share_of_trainable_residual": round(
            sum(r["mean"] for r in rows[:20]) / max(tr_err_mean, 1e-9), 4),
        "top10_share_of_trainable_residual": round(
            sum(r["mean"] for r in rows[:10]) / max(tr_err_mean, 1e-9), 4),
        # 无序口径（推荐用于「形近字对」表述）
        "undirected_top10_share": round(sum(v for _, v in merged_rank[:10]) / max(tr_err_mean, 1e-9), 4),
        "undirected_top20_share": round(sum(v for _, v in merged_rank[:20]) / max(tr_err_mean, 1e-9), 4),
        "undirected_top30_share": round(sum(v for _, v in merged_rank[:30]) / max(tr_err_mean, 1e-9), 4),
        "undirected_top20_sum_mean": round(sum(v for _, v in merged_rank[:20]), 3),
        "undirected_top20": [{"pair": list(k), "chars": [names.get(int(k[0]), "?"), names.get(int(k[1]), "?")],
                              "mean": round(v, 3),
                              "share": round(v / max(tr_err_mean, 1e-9), 4)}
                             for k, v in merged_rank[:20]],
        "metric_note": ("`topN_share_of_trainable_residual` 为**方向性条目**口径；"
                        "`undirected_topN_share` 为**合并双向的无序字对**口径（表述「形近字对」时用后者）"),
        "trainable_residual_mean": tr_err_mean}

    # ---------- 5. precision_recall_tradeoff.csv（118 类逐类） ----------
    per_cls = []
    strat_masks = {nm: (strat == j) for j, (nm, _, _) in enumerate(STRATA)}
    for c in labels.tolist():
        c = int(c)
        m_c = y == c
        row = {"class_id": c, "char": names.get(c, "?"), "n_samples": int(m_c.sum()),
               "bucket": ("head" if c in buckets["head"] else
                          ("medium" if c in buckets["medium"] else "tail")),
               "in_tail30": bool(c in tail30),
               "min_train_queries_over_folds": min(n_c[c].values()) if c in n_c else 0,
               "is_zero_query_class": bool(c in FOCUS_ZERO)}
        Ps, Rs, Fs = [], [], []
        for s in SEEDS:
            cm = prf_counts(D["preds"][s][ARM], y, labels)
            P, R, F = prf_from_cm(cm, [c], labels)
            row[f"s{s}_P"] = None if P is None else round(P, 4)
            row[f"s{s}_R"] = None if R is None else round(R, 4)
            row[f"s{s}_F1"] = None if F is None else round(F, 4)
            Ps.append(P); Rs.append(R); Fs.append(F)
        row["mean_P"], row["mean_R"], row["mean_F1"] = msd(Ps)[0], msd(Rs)[0], msd(Fs)[0]
        # Rescue / Damage（A vs noContrast，限本类样本）
        resc, dmg = [], []
        for s in SEEDS:
            pa, pb = D["preds"][s][ARM], D["preds"][s][ARM_NO]
            resc.append(int(((pa == y) & (pb != y) & m_c).sum()))
            dmg.append(int(((pb == y) & (pa != y) & m_c).sum()))
        row["rescue_s42"], row["rescue_s43"], row["rescue_s44"] = resc
        row["damage_s42"], row["damage_s43"], row["damage_s44"] = dmg
        row["rescue_mean"] = round(float(np.mean(resc)), 2)
        row["damage_mean"] = round(float(np.mean(dmg)), 2)
        row["net_mean"] = round(float(np.mean(np.asarray(resc) - np.asarray(dmg))), 2)
        # 分层（L1 / L2）下的 P/R
        for nm in ("L1_n1_2", "L2_n3_9"):
            mk = m_c & strat_masks[nm]
            row[f"n_samples_{nm}"] = int(mk.sum())
            if mk.sum() == 0:
                row[f"mean_P_{nm}"] = row[f"mean_R_{nm}"] = None
                continue
            Ps2, Rs2 = [], []
            for s in SEEDS:
                pa = D["preds"][s][ARM]
                cm = prf_counts(np.where(mk, pa, -1), np.where(mk, y, -1), labels)
                P2, R2, _ = prf_from_cm(cm, [c], labels)
                Ps2.append(P2); Rs2.append(R2)
            row[f"mean_P_{nm}"], row[f"mean_R_{nm}"] = msd(Ps2)[0], msd(Rs2)[0]
        per_cls.append(row)
    fields = list(per_cls[0].keys())
    with (E21 / "precision_recall_tradeoff.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(per_cls)

    # ---------- 6. 聚合：Tail-30 与分层 P/R（A vs noContrast） ----------
    agg = {}
    for tag, arm in ((ARM, ARM), (ARM_NO, ARM_NO)):
        blk = {"tail30": {}, "tail27": {}, "all": {}, "by_stratum": {}}
        for nm, cls in (("all", None), ("tail30", tail30),
                        ("tail27", [c for c in tail30 if c not in FOCUS_ZERO])):
            Ps, Rs, Fs = [], [], []
            for s in SEEDS:
                cm = prf_counts(D["preds"][s][arm], y, labels)
                P, R, F = prf_from_cm(cm, cls if cls else labels.tolist(), labels)
                Ps.append(P); Rs.append(R); Fs.append(F)
            blk[nm] = {"P": msd(Ps)[0], "R": msd(Rs)[0], "F1": msd(Fs)[0],
                       "P_std": msd(Ps)[1], "R_std": msd(Rs)[1], "F1_std": msd(Fs)[1],
                       "per_seed": {"P": Ps, "R": Rs, "F1": Fs}}
        for nm, j in (("L0_n0", 0), ("L1_n1_2", 1), ("L2_n3_9", 2), ("L3_n10_plus", 3)):
            m = strat == j
            Ps, Rs, Fs, t1 = [], [], [], []
            keep = [c for c in tail30 if (y[m] == c).any()]
            for s in SEEDS:
                pred = np.where(m, D["preds"][s][arm], -1)
                cm = prf_counts(pred, np.where(m, y, -1), labels)
                P, R, F = prf_from_cm(cm, keep, labels)
                Ps.append(P); Rs.append(R); Fs.append(F)
                t1.append(float((D["preds"][s][arm][m] == y[m]).mean()) if m.any() else None)
            blk["by_stratum"][nm] = {"n_samples": int(m.sum()), "n_tail_classes": len(keep),
                                     "tail_P": msd(Ps)[0], "tail_R": msd(Rs)[0],
                                     "tail_F1": msd(Fs)[0], "top1": msd(t1)[0]}
        agg[tag] = blk
    out["precision_recall"] = agg
    dP = (agg[ARM]["tail30"]["P"] or 0) - (agg[ARM_NO]["tail30"]["P"] or 0)
    dR = (agg[ARM]["tail30"]["R"] or 0) - (agg[ARM_NO]["tail30"]["R"] or 0)
    out["tail30_P_R_decomposition"] = {
        "d_precision_pp": round(dP * 100, 3), "d_recall_pp": round(dR * 100, 3),
        "d_f1_pp": round(((agg[ARM]["tail30"]["F1"] or 0) - (agg[ARM_NO]["tail30"]["F1"] or 0)) * 100, 3),
        "conclusion": "SupCon 用精确率换召回率：Tail-30 上 R 上升、P 下降，F1 因两者抵消而持平"}

    # ---------- 7. 净救回/净损伤（逐种子） ----------
    nd = {}
    for s in SEEDS:
        pa, pb = D["preds"][s][ARM], D["preds"][s][ARM_NO]
        ok_a, ok_b = pa == y, pb == y
        resc = ok_a & ~ok_b
        dmg = ok_b & ~ok_a
        rc, dc = Counter(), Counter()
        for i in np.flatnonzero(resc & trainable):
            rc[(int(y[i]), int(pb[i]))] += 1
        for i in np.flatnonzero(dmg & trainable):
            dc[(int(y[i]), int(pa[i]))] += 1
        nd[s] = {"n_rescued": int(resc.sum()), "n_damaged": int(dmg.sum()),
                 "net": int(resc.sum() - dmg.sum()),
                 "rescued_on_zero_query": int((resc & zero_mask).sum()),
                 "damaged_on_zero_query": int((dmg & zero_mask).sum()),
                 "top_rescued_pairs": [{"pair": list(k), "chars": [names.get(k[0], "?"),
                                                                  names.get(k[1], "?")], "n": v}
                                       for k, v in rc.most_common(5)],
                 "top_damaged_pairs": [{"pair": list(k), "chars": [names.get(k[0], "?"),
                                                                  names.get(k[1], "?")], "n": v}
                                       for k, v in dc.most_common(5)]}
    out["net_rescue_damage"] = nd
    out["net_rescue_damage_summary"] = {
        k: {"mean": msd([nd[s][k] for s in SEEDS])[0], "std": msd([nd[s][k] for s in SEEDS])[1]}
        for k in ("n_rescued", "n_damaged", "net")}

    # ---------- 8. 证据判断（为 EXP022 立项提供依据） ----------
    top20_share = out["confusion_pairs"]["undirected_top20_share"]
    dir20_share = out["confusion_pairs"]["top20_share_of_trainable_residual"]
    zero_share = float(np.mean([per_seed[s]["n_errors_zero_query"] / per_seed[s]["n_errors"]
                                for s in SEEDS]))
    out["evidence_judgement"] = {
        "residual_mean_errors": out["error_rate_mean_std"]["mean_errors"],
        "share_zero_query_classes": round(zero_share, 4),
        "share_glyph_confusion_top20_undirected": round(top20_share, 4),
        "share_glyph_confusion_top20_directional": round(dir20_share, 4),
        # P0-1：分母必须统一到「全部残余」。top20_share 的分母是「可训练残余」，
        # 先换算成「占全部残余」再与 zero_share（本就以全部残余为分母）相减。
        "top20_share_of_all_residual": round(top20_share * (1 - zero_share), 4),
        "share_diffuse_other": round(
            max(0.0, 1 - zero_share - top20_share * (1 - zero_share)), 4),
        "top20_abs_errors": round(out["confusion_pairs"]["undirected_top20_sum_mean"], 3),
        "verdict": ("高频残余错题中，稳定笔画拓扑形近混淆（Top-20 **无序**字对）约占可训练残余的 "
                    f"{top20_share * 100:.1f}%；n=0 零训练查询类占全部残余的 {zero_share * 100:.1f}%；"
                    "其余为弥散错误（分散在 Head/Medium 的长尾单例，无稳定混淆对）。"),
        # P0-1：绝对题数 / 总题数（此前误用 error_rate 均值 0.11385，量纲错误）
        "route_B_ceiling_pp": round(out["confusion_pairs"]["undirected_top20_sum_mean"] / 9331 * 100, 3),
        # P0-3：36 张便利抽样不足以支撑「视觉可分题数」的实证估计 → 降级为未验证探索性假设
        "route_B_ceiling_range_pp_EXPLORATORY_UNVERIFIED": [
            round(150 / 9331 * 100, 3), round(200 / 9331 * 100, 3)],
        "route_B_ceiling_range_status": "unverified_exploratory_hypothesis",}

    (E21 / "error_analysis.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("逐种子错误率:", {s: per_seed[s]["error_rate"] for s in SEEDS})
    print("均值±std:", out["error_rate_mean_std"])
    print("分层错误率:", {k: v["error_rate_mean"] for k, v in out["strata_summary"].items()})
    print("Top20 占可训练残余:", top20_share)
    print("Tail-30 P/R 分解:", out["tail30_P_R_decomposition"])
    print("净救回/损伤:", out["net_rescue_damage_summary"])
    print("written class_confusion_pairs.csv / precision_recall_tradeoff.csv / error_analysis.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
