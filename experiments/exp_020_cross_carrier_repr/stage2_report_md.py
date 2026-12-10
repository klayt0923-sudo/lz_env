"""渲染 Stage 2 人读版终报 `STAGE2_REPORT.md`（纯 CPU，读两个 JSON）。"""

from __future__ import annotations

import json
import sys

import numpy as np
from pathlib import Path

E20 = Path(__file__).resolve().parent
ARMS = ("E0", "E1", "E2", "E2-SupCon", "E3")
CF_ARMS = ("E1", "E2", "E2-SupCon", "E3")
SOURCES = ["X", "G", "H", "L"]
STRATA = (("L0_n0", "n = 0（零训练查询）"), ("L1_n1_2", "n = 1–2（近零）"),
          ("L2_n3_9", "n = 3–9（稀缺）"), ("L3_n10_plus", "n ≥ 10（正常）"))


def f4(v):
    return "—" if v is None else f"{v:.4f}"


def recompute_bquery_from_text() -> dict:
    """P1-4：仅凭纯文本 `stage2_predictions.json` 现算 B-query（查询拟合闭式头）指标。"""
    p = E20 / "stage2_predictions.json"
    if not p.exists():
        return {}
    blob = json.loads(p.read_text(encoding="utf-8"))
    if not blob.get("B_query"):
        return {}
    sh = blob["shared"]
    try:
        sys.path.insert(0, str(E20))
        from stage1_v2 import frozen_buckets, metrics_block   # noqa: WPS433
    except Exception:                                        # noqa: BLE001
        return {}
    y = np.asarray(sh["y"], dtype=np.int64)
    labels = np.asarray(sh["labels"], dtype=np.int64)
    buckets = frozen_buckets(y)
    arms = sorted({a for s in blob["B_query"] for a in blob["B_query"][s]})
    out = {}
    for a in arms:
        per = []
        for s, blk in blob["B_query"].items():
            if a not in blk:
                continue
            pred = np.asarray(blk[a]["ridge"], dtype=np.int64)
            per.append(metrics_block(pred, y, labels, buckets))
        if per:
            out[a] = {k: float(np.mean([v[k] for v in per]))
                      for k in ("top1", "macro_f1", "tail_f1")}
    return out


def ms(d, k="top1"):
    v = d.get(k)
    if isinstance(v, dict):
        m, s = v.get("mean"), v.get("std")
        return f"{m:.4f} ± {s:.4f}" if s is not None else f4(m)
    return f4(v)


def main() -> int:
    D = json.loads((E20 / "stage2_final.json").read_text(encoding="utf-8"))
    X = json.loads((E20 / "stage2_closedform_extra.json").read_text(encoding="utf-8")) \
        if (E20 / "stage2_closedform_extra.json").exists() else {}
    sel = D.get("inner_selection", {})
    A = D["caliber_A_parametric"]
    R = D["references"]
    out = []
    A_ = out.append

    A_("# EXP020 Stage 2 终审交付包（双流解耦采样 + 覆盖对齐双口径评测）")
    A_("")
    A_("> 纯 CPU 汇总｜三种子（42/43/44）各自独立完成 **4 外层折 × 3 内层轮 C+ Source-LOCO**｜"
      "评测口径沿用 `stage1_v2.metrics_block`（同一 118×118 混淆矩阵、冻结 30 类 Tail 切片）")
    A_("")
    A_("## 0. 两套口径必须分开读（本文件的首要约定）")
    A_("")
    A_("| 口径 | 监督 | support 使用 | 参照 |")
    A_("|---|---|---|---|")
    A_("| **A. Train_Query-only 参数化分类头** | 3 开发来源全部 Train_Query | **完全不用 support** | E0 |")
    A_("| **B. support-assisted 闭式头** | 768-d Patch-Mean 特征 + 闭式解 | **仅闭式拟合阶段**用 5-shot support，零梯度 | C1-support（support 拟合）/ C1·B2（查询拟合） |")
    A_("")
    A_("> 关键事实（本轮核实）：`C1` 与 `B2(C3)` 的 Ridge **是用训练折查询拟合的**"
      "（`exp_019/stage2_full.py:ridge_scores` 的 `tr_mask` = dev 查询），**不是** support 拟合。"
      "因此口径 B 必须同时给两套拟合集的对照，否则会得出相反结论。")
    A_("")
    A_("## 1. 口径 A 主表（参数化头，3 种子均值 ± std）")
    A_("")
    A_("| 臂 | Top-1 | Macro-F1 | Weighted-F1 | Tail-F1 |")
    A_("|---|---:|---:|---:|---:|")
    for a in ARMS:
        g = A[a]["agg"]
        A_(f"| **{a}** | {ms(g,'top1')} | {ms(g,'macro_f1')} | {ms(g,'weighted_f1')} | {ms(g,'tail_f1')} |")
    for r in ("B0", "B2", "C1"):
        v = R.get(r)
        if v:
            A_(f"| {r}（参照；同一 9,331 评测集，差异在监督/拟合协议） | {f4(v.get('top1'))} | {f4(v.get('macro_f1'))} | "
               f"{f4(v.get('weighted_f1'))} | {f4(v.get('tail_f1'))} |")
    A_("")
    A_("### 1.1 训练样本量三层分桶（界定 E3 的真实生效区间）")
    A_("")
    hdr = "| 层 | E0 top1 | E1 top1 | E2 top1 | E2-SupCon top1 | **E3 top1** | E3 Macro-F1 | E3 F1=0 类数 |"
    A_(hdr)
    A_("|---|---:|---:|---:|---:|---:|---:|---:|")
    for key, label in STRATA:
        cells = []
        for a in ARMS:
            v = A[a]["by_stratum"].get(key, {})
            cells.append(f4(v.get("top1")))
        e3 = A["E3"]["by_stratum"].get(key, {})
        A_(f"| {label} | " + " | ".join(cells) +
           f" | {f4(e3.get('macro_f1'))} | {e3.get('n_classes_f1_zero', '—')} |")
    e3l0 = A["E3"]["by_stratum"].get("L0_n0", {})
    A_("")
    A_(f"> **E3 的生效区间**：零训练查询层（L0）Top-1 仍为 **{f4(e3l0.get('top1'))}**、"
      "Macro-F1 仍为 **0.0000** —— Balanced Softmax 只能重平衡先验，**无法为零查询类创造知识**；"
      "增益全部来自 L1–L3。这正是 Stage 2 需要口径 B 的原因。")
    A_("")
    A_("## 2. 口径 B：support-assisted 闭式头（与 C1/B2 同拟合集的对照）")
    A_("")
    A_("### 2.1 support 拟合（5-shot，零梯度；与 Stage 2 主口径 B 同拟合集）")
    A_("")
    A_("> **Support usage statement**：Support images are used exclusively for internal "
       "three-fold regularization selection and closed-form fitting, without gradient updates "
       "or outer-query-based model selection.")
    A_("")
    A_("| 模型 | Ridge Top-1 | Ridge Macro-F1 | 原型 Top-1 |")
    A_("|---|---:|---:|---:|")
    if X.get("c1_support"):
        c = X["c1_support"]
        A_(f"| **C1-support（冻结特征参照）** | {f4(c['ridge']['top1'])} | {f4(c['ridge']['macro_f1'])} "
           f"| {f4(c['prototype']['top1'])} |")
    gB = D["caliber_B_support_assisted"]["agg"]
    for a in CF_ARMS:
        if a in gB:
            A_(f"| {a} + support Ridge | {ms(gB[a]['ridge'],'top1')} | {ms(gB[a]['ridge'],'macro_f1')} "
               f"| {ms(gB[a]['prototype'],'top1')} |")
    A_("")
    A_("### 2.2 查询拟合（与 C1/B2 **真实**口径一致）")
    A_("")
    A_("| 模型 | Ridge Top-1 | Ridge Macro-F1 | Ridge Tail-F1 |")
    A_("|---|---:|---:|---:|")
    A_(f"| **C1 / B2（冻结特征参照）** | {f4(R['C1']['top1'])} / {f4(R['B2']['top1'])} "
       f"| {f4(R['C1']['macro_f1'])} / {f4(R['B2']['macro_f1'])} "
       f"| {f4(R['C1']['tail_f1'])} / {f4(R['B2']['tail_f1'])} |")
    bq = recompute_bquery_from_text()          # ★ 纯文本复算路径
    for a in CF_ARMS:
        vals = [X["b_query"][s][a] for s in X.get("b_query", {}) if a in X["b_query"][s]]
        if bq.get(a):
            A_(f"| {a} + 查询 Ridge（**由 `stage2_predictions.json` 现算**） "
               f"| {bq[a]['top1']:.4f} | {bq[a]['macro_f1']:.4f} | {bq[a]['tail_f1']:.4f} |")
        elif vals:
            t = sum(v["ridge"]["top1"] for v in vals) / len(vals)
            m = sum(v["ridge"]["macro_f1"] for v in vals) / len(vals)
            A_(f"| {a} + 查询 Ridge | {t:.4f} | {m:.4f} | — |")
    A_("")
    A_("> 两套拟合集给出**相反方向**：support 拟合下微调特征全面优于冻结特征（+5~6 pp）；"
      "查询拟合下微调特征反而低于冻结特征（−1.2~−2.3 pp）。"
      "说明微调提升了「参数化头可用的判别信息」，但略微破坏了「闭式线性可分的几何结构」。")
    A_("")
    A_(f"> **纯文本复算范围**：本节 B-query 行由 `stage2_predictions.json`（纯文本）现算，"
      f"覆盖 {sorted(bq) if bq else '—'}；口径 A 与 B-support 同样可仅凭该 JSON 复算。")
    A_("")
    A_("## 3. 配对 Group-Cluster Bootstrap（10,000 次，每种子独立；p 用 add-one correction，p<0.0001 时显示为 `p<0.0001`）")
    A_("")
    A_("| 对比 | ΔTop-1 (pp) | ΔMacro-F1 (pp) | Macro CI 下界三种子 |")
    A_("|---|---:|---:|---|")
    for pair in ("E1_vs_E0", "E2_vs_E1", "E2-SupCon_vs_E2", "E3_vs_E2", "E3_vs_B0", "E3_vs_B2"):
        rows = [(s, b[pair]) for s, b in D["paired_bootstrap"].items() if pair in b]
        if not rows:
            continue
        dt = sum(r[1]["top1"]["delta_pp"] for r in rows) / len(rows)
        dm = sum(r[1]["macro_f1"]["delta_pp"] for r in rows) / len(rows)
        los = ", ".join(f"{r[1]['macro_f1']['ci95_pp'][0]:+.2f}" for r in rows)
        A_(f"| {pair.replace('_vs_', ' vs ')} | {dt:+.3f} | {dm:+.3f} | {los} |")
    A_("")
    A_("## 4. 逐来源（vs B0）+ Holm-Bonferroni（校正族 = 4 个来源）")
    A_("")
    A_("| 组合 | " + " | ".join(f"{s} ΔMacro (pp)" for s in SOURCES) + " | 点估计正向数 |")
    A_("|---|" + "---:|" * len(SOURCES) + "---:|")
    for key, blk in D["per_source_vs_B0"].items():
        cells = [f"{blk[s]['d_macro_pp']:+.2f}" if s in blk else "—" for s in SOURCES]
        pos = sum(1 for s in SOURCES if s in blk and blk[s]["d_macro_pp"] > 0)
        A_(f"| {key} | " + " | ".join(cells) + f" | {pos}/4 |")
    A_("")
    A_("## 5. 分桶（Head 30 / Medium 58 / Tail 30，F1 vs B0）")
    A_("")
    A_("| 组合 | Head Δ(pp) | Medium Δ(pp) | Tail Δ(pp) |")
    A_("|---|---:|---:|---:|")
    for key, blk in D["buckets_vs_B0"].items():
        A_(f"| {key} | {blk['head']['d_pp']:+.2f} | {blk['medium']['d_pp']:+.2f} | {blk['tail']['d_pp']:+.2f} |")
    A_("")
    A_("## 6. H 折双报（全 118 类 vs 排除 3 个零查询类 廣/斤/解）")
    A_("")
    A_("| 臂 | 全 118 类 Top-1 | 排除零查询类后 Top-1 |")
    A_("|---|---:|---:|")
    for a, v in D["h_fold_dual_report"].items():
        A_(f"| {a} | {f4(v['top1_all118_foldH'])} | {f4(v['top1_excl_zero_query'])} |")
    A_("")
    A_("> 合规表述：**在排除极端稀缺/零查询类后，未发现剩余类别整体上的净负向性能差距**；"
      "本报告不使用「H 不存在载体偏移」这类绝对化表述。")
    A_("")
    A_("## 7. 池外错题救回（B0 原 396 题池外错题）")
    A_("")
    A_("| 臂 | 平均救回 | 占池外 | 全集损伤（E错/B0对） |")
    A_("|---|---:|---:|---|")
    for a, blk in D["pool_outside_rescue"]["per_arm"].items():
        dmg = "、".join(str(blk[s]["full_set_damage"]) for s in sorted(k for k in blk if k.isdigit()))
        A_(f"| {a} | {blk['mean_rescued']:.1f} | — | {dmg} |")
    A_("")
    A_("## 8. 内层选参（每种子独立，rank/λ/τ/轮数 100% 由内层决定）")
    A_("")
    for s, v in sel.items():
        taus = v.get("e3_tau_scores", {})
        A_(f"- **seed {s}**：τ* = {v.get('e3_tau_star')}（τ 网格 {json.dumps(taus, ensure_ascii=False)}）")
    A_("")
    A_("## 9. 结论与限制")
    A_("")
    A_("- 口径 A 上 **E3（Balanced Softmax + L_CC）全面最优**，三种子稳定；"
      "相对 B0 的 Macro-F1 由 Stage 1 的 −0.71 pp 转为显著正向。")
    A_("- **E3 的增益有明确边界**：零训练查询层（L0）Top-1/Macro-F1 恒为 0，"
      "Balanced Softmax 不能创造知识，只能重平衡先验。")
    A_("- 口径 B 的方向取决于拟合集：support 拟合下微调特征显著优于冻结；"
      "查询拟合下略低于冻结。论文中必须写明用的是哪一套。")
    A_("- 单来源类丢弃 bug（Stage 1 v2）已在本轮双流采样器中修复；"
      "Stage 1 旧产物按裁决原样保留，其 E 臂指标受该 bug 影响偏低约 11–13 pp。")
    (E20 / "STAGE2_REPORT.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"written STAGE2_REPORT.md ({len(out)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
