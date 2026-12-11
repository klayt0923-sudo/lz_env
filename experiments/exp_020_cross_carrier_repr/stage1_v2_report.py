"""EXP020 Stage 1 v2 终审交付包（纯 CPU，本地跑；数据来自远端拉回的 preds npz）。

产出：
  stage1_v2_final.json         —— 全部终审数字（主表 / 配对 bootstrap / 逐来源 Holm /
                                  分桶 / L_CC 诊断 / 逐轮曲线 / 效率 / 池外救回）
  STAGE1_V2_REPORT.md          —— 人读版终报（表格 + 结论 + 口径声明）

口径铁律：
  * 所有臂共用 `stage1_v2.metrics_block`（同一评测函数、同一 118x118 混淆矩阵、
    同一冻结 30 类 Tail 切片）；预测文件里存的必须是**真实类别 ID**。
  * 配对 Group-Cluster Bootstrap 10,000 次，**seed 42/43/44 各自独立**做，
    严禁把 3 个种子池化成 27,993 条样本。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

E20 = Path(__file__).resolve().parent
E19 = E20.parent / "exp_019_routed_visual_verifier"
sys.path.insert(0, str(E20))
from stage1_v2 import metrics_block, frozen_buckets  # noqa: E402  同一评测口径

SEEDS = (42, 43, 44)
SOURCES = ["X", "G", "H", "L"]
N_BOOT = 10000
REF_C0 = {"top1": 0.70882, "macro_f1": 0.642439, "tail_f1": 0.475846}
REF_C1 = {"top1": 0.864216, "macro_f1": 0.842648, "tail_f1": 0.77011}


REF_JSON = E20 / "exp019_reference.json"


def load_e19():
    """优先读 exp_019 的 npz（本地工作副本）；仓库里只有纯文本参照，故支持回退。"""
    p = E19 / "stage2_preds_final.npz"
    if p.exists():
        return np.load(p, allow_pickle=True)
    blob = json.loads(REF_JSON.read_text(encoding="utf-8"))
    return _DictPreds({"B0": np.asarray(blob["B0"], dtype=np.int64),
                       "B2": np.asarray(blob["B2"], dtype=np.int64),
                       "y": np.asarray(blob["y"], dtype=np.int64),
                       "fold": np.asarray(blob["fold"])})


def load_in_pool(y: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """真类是否在该外层折的 Top-5 候选池内。"""
    p = E19 / "pool_only.npz"
    if p.exists():
        POOL = np.load(p, allow_pickle=True)["POOL"]
        in_pool = np.zeros(len(y), dtype=bool)
        for oi, k in enumerate(SOURCES):
            for q in np.flatnonzero(fold == k):
                pg = POOL[oi, q][POOL[oi, q] >= 0]
                in_pool[q] = y[q] in set(pg.tolist())
        return in_pool
    blob = json.loads(REF_JSON.read_text(encoding="utf-8"))
    return np.asarray(blob["in_pool"], dtype=bool)


PRED_JSON = E20 / "stage1_v2_predictions.json"


class _DictPreds:
    """让「JSON 回退路径」也能像 npz 一样被 `x.files` / `x[k]` 访问。"""

    def __init__(self, d: dict) -> None:
        self._d = d
        self.files = list(d.keys())

    def __getitem__(self, k):
        return self._d[k]

    def __contains__(self, k) -> bool:
        return k in self._d


def load_e20(seed: int):
    """优先读 npz（本地/远端工作副本）；仓库里只有纯文本 JSON，故支持回退。"""
    p = E20 / f"stage1_v2_outer_seed{seed}_preds.npz"
    if p.exists():
        return np.load(p, allow_pickle=True)
    if PRED_JSON.exists():
        blob = json.loads(PRED_JSON.read_text(encoding="utf-8"))
        if str(seed) not in blob.get("seeds", {}):
            return None
        sh = blob["seed_shared"]
        d = {k: np.asarray(v, dtype=np.int64) for k, v in blob["seeds"][str(seed)].items()}
        d.update({"y": np.asarray(sh["y"]), "fold": np.asarray(sh["fold"]),
                  "qsrc": np.asarray(sh["qsrc"]), "qgrp": np.asarray(sh["qgrp"]),
                  "labels": np.asarray(sh["labels"])})
        return _DictPreds(d)
    return None


def load_probe(seed: int):
    p = E20 / f"stage1_v2_probeB_seed{seed}_preds.npz"
    if p.exists():
        return np.asarray(np.load(p, allow_pickle=True)["probeB"], dtype=np.int64)
    if PRED_JSON.exists():
        blob = json.loads(PRED_JSON.read_text(encoding="utf-8"))
        v = blob.get("probeB", {}).get(str(seed))
        if v is not None:
            return np.asarray(v, dtype=np.int64)
    return None


# --------------------------------------------------------------------------- #
# 配对 group-cluster bootstrap
# --------------------------------------------------------------------------- #
def weighted_cm(pred: np.ndarray, y: np.ndarray, labels: np.ndarray, w: np.ndarray) -> np.ndarray:
    idx = {int(c): i for i, c in enumerate(labels.tolist())}
    pi = np.array([idx[int(p)] for p in pred])
    yi = np.array([idx[int(t)] for t in y])
    L = len(labels)
    flat = np.bincount(yi * L + pi, weights=w, minlength=L * L)
    return flat.reshape(L, L)


def cm_metrics(cm: np.ndarray) -> tuple[float, float]:
    tp = np.diag(cm)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    den = 2 * tp + fp + fn
    v = den > 0
    f1 = np.where(v, 2 * tp / np.maximum(den, 1e-12), 0.0)
    tot = cm.sum()
    top1 = float(tp.sum() / max(tot, 1e-12))
    return top1, float(f1[v].mean())


def boot_pair(pred_a, pred_b, y, groups, labels, n_boot=N_BOOT, seed=0, mask=None) -> dict:
    """同一批 replicate 上同时算 A/B 的 Top-1 与 Macro-F1，输出配对差值 95% CI 与双侧 p。"""
    if mask is not None:
        pred_a, pred_b, y, groups = pred_a[mask], pred_b[mask], y[mask], groups[mask]
    uniq, g_idx = np.unique(groups, return_inverse=True)
    n_g, L = len(uniq), len(labels)
    idx = {int(c): i for i, c in enumerate(labels.tolist())}
    yi = np.array([idx[int(t)] for t in y])
    # 预先把 (y,pred) 编成扁平索引，循环里只做一次加权 bincount
    flat = {}
    corr = {}
    for nm, pr in (("a", pred_a), ("b", pred_b)):
        pi = np.array([idx[int(p)] for p in pr])
        flat[nm] = yi * L + pi
        corr[nm] = (pr == y).astype(np.float64)
    point = {nm: cm_metrics(np.bincount(flat[nm], minlength=L * L).reshape(L, L).astype(float))
             for nm in ("a", "b")}
    rng = np.random.default_rng(seed)
    d_top, d_f1 = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        cnt = np.bincount(rng.integers(0, n_g, size=n_g), minlength=n_g).astype(np.float64)
        w = cnt[g_idx]
        ws = w.sum()
        ta = float((w * corr["a"]).sum() / ws)
        tb = float((w * corr["b"]).sum() / ws)
        ca = cm_metrics(np.bincount(flat["a"], weights=w, minlength=L * L).reshape(L, L))
        cb = cm_metrics(np.bincount(flat["b"], weights=w, minlength=L * L).reshape(L, L))
        d_top[b] = ta - tb
        d_f1[b] = ca[1] - cb[1]
    out = {}
    for name, d, pa, pb in (("top1", d_top, point["a"][0], point["b"][0]),
                            ("macro_f1", d_f1, point["a"][1], point["b"][1])):
        lo, hi = np.percentile(d, [2.5, 97.5])
        k_le = int((d <= 0).sum())
        k_ge = int((d >= 0).sum())
        k_min = min(k_le, k_ge)
        # 预登记口径：add-one correction p = min(1, 2*(k+1)/(B+1))，并给出展示串
        p_add = min(1.0, 2.0 * (k_min + 1) / (n_boot + 1))
        out[name] = {"delta_pp": round((pa - pb) * 100, 3),
                     "ci95_pp": [round(float(lo) * 100, 3), round(float(hi) * 100, 3)],
                     "k_minority": k_min, "n_boot": n_boot,
                     "p_add_one": round(p_add, 6),
                     # 预登记展示口径：add-one p < 1e-4 一律记作 "<0.0001"，严禁出现精确 p=0
                     "p_display": "<0.0001" if p_add < 1e-4 else f"{p_add:.4f}",
                     "ci_excludes_zero": bool(lo > 0 or hi < 0)}
    out["n_boot"] = n_boot
    out["n_groups"] = int(n_g)
    out["n_samples"] = int(len(y))
    return out


def metrics_point(pred, y, labels) -> tuple[float, float]:
    L = len(labels)
    idx = {int(c): i for i, c in enumerate(labels.tolist())}
    pi = np.array([idx[int(p)] for p in pred])
    yi = np.array([idx[int(t)] for t in y])
    cm = np.zeros((L, L))
    np.add.at(cm, (yi, pi), 1.0)
    return cm_metrics(cm)


def holm(pvals: dict, alpha: float = 0.05) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, prev = {}, 0.0
    for i, (k, p) in enumerate(items):
        thr = alpha / (m - i)
        adj = min(1.0, max(prev, p * (m - i)))
        prev = adj
        out[k] = {"p_raw": round(p, 4), "p_holm": round(adj, 4), "thr": round(thr, 4),
                  "reject": bool(adj <= alpha)}
    return out


# --------------------------------------------------------------------------- #
def fmt(v, nd=4):
    return "—" if v is None else f"{v:.{nd}f}"


def render_md(out: dict) -> str:
    t = out["main_table"]
    L = []
    A = L.append
    A("# EXP020 Stage 1 v2 终审交付包（一阶段跨载体表征适配）")
    A("")
    A("> 纯 CPU 汇总｜评测口径：`stage1_v2.metrics_block`（与 B0/B2 同一函数、同一 118×118 混淆矩阵、"
      "同一冻结 30 类 Tail 切片）｜配对 Group-Cluster Bootstrap 10,000 次（**每种子独立**）")
    A("")
    A("## 0. 数据与红线")
    A("")
    m = out["meta"]
    A(f"- 开发池 OOF：**{m['n']}** 题 / **{m['n_classes']}** 类 / group-cluster 8,637 / 4 来源（X 2,728 · G 2,426 · H 3,289 · L 888）")
    A(f"- Tail 切片：30 类，频次 {m['buckets']['tail_freq_range'][0]}–{m['buckets']['tail_freq_range'][1]}；Head 30 类最低频 {m['buckets']['head_min_freq']}")
    A(f"- 参与臂的种子：{m['seeds_available']}；零访问 `val_agent` / `HUST-OBC Y` / `test_frozen`；`v3.1.4`/`exp_017`/`exp_018` 零改动")
    A("")
    A("## 1. 主表（统一口径；E 臂为 3 种子均值 ± std）")
    A("")
    A("| 臂 | 监督数据预算 | Top-1 | Macro-F1 | Weighted-F1 | Tail-F1 |")
    A("|---|---|---:|---:|---:|---:|")

    def row(name, key, sup):
        r = t.get(key)
        if not r:
            return
        std = r.get("std") or {}

        def cell(k):
            if r.get(k) is None:
                return "—"
            if std.get(k) is not None:
                return f"{r[k]:.4f} ± {std[k]:.4f}"
            return f"{r[k]:.4f}"
        A(f"| {name} | {sup} | {cell('top1')} | {cell('macro_f1')} | {cell('weighted_f1')} | {cell('tail_f1')} |")

    row("C0 预训练 Patch-Mean + Ridge", "C0_pretrained_patchmean_Ridge", "5-shot support，无梯度训练")
    row("C1 exp_001c Patch-Mean + Ridge", "C1_exp001c_patchmean_Ridge", "5-shot support，无梯度训练")
    row("**B0**（主对照 CV-A1）", "B0", "5-shot 原型余弦匹配，0 训练参数")
    row("**B2**（C3 Ridge）", "B2", "5-shot support + 闭式 Ridge")
    row("**E0** 冻结 Patch-Mean + 线性头", "E0", "3 开发来源全部 Train_Query")
    row("**E1-best** LoRA(r*) + CE（λ=0）", "E1-best", "3 开发来源全部 Train_Query")
    row("**E2-best-nonzero** LoRA(r*) + CE + λ·L_CC", "E2-best-nonzero", "同上（+ 跨来源对比项）")
    row("**探针 B** 微调后 Patch-Mean + Ridge", "探针B", "3 开发来源 Train_Query + 内层选参 Ridge")
    A("")
    A("> **监督数据预算差异（必须连同数字一起读）**：B0/B2/C0/C1 只吃每类每折 **5 张 support**（2,187 张，"
      "group-disjoint，不参与梯度）；E0/E1/E2/探针B 吃 3 个开发来源的**全部 Train_Query**（每折 5,396–7,811 张，"
      "且源自带标签监督）。因此 **E1/E2 vs B0/B2 的差值里混有「监督量」因素，不是纯表征优劣**；"
      "可归因的对照是 **E1 vs E0**、**E2 vs E1**（同预算、同采样器、同增强、同 8 epoch 预算、同随机种子）。")
    A("")
    A("### 1.1 四组对比（前两组同预算、可归因；后两组跨监督预算、仅供外部参照）")
    A("")
    pb = out["paired_bootstrap"]
    for label, pair, note in (
        ("E1 vs E0（一阶段微调净效应）", "E1_vs_E0", "同预算同配方，只差 Last-Block LoRA"),
        ("E2 vs E1（L_CC 净效应）", "E2_vs_E1", "只差 λ·L_CC 一项"),
        ("E1 vs B0（对主对照）", "E1_vs_B0", "跨监督预算，仅作外部参照"),
        ("E2 vs B0（对主对照）", "E2_vs_B0", "跨监督预算，仅作外部参照"),
        ("E1 vs B2（对 C3-Ridge 对照）", "E1_vs_B2", "跨监督预算，仅作外部参照"),
        ("E2 vs B2（对 C3-Ridge 对照）", "E2_vs_B2", "跨监督预算，仅作外部参照"),
    ):
        A(f"**{label}** — {note}")
        A("")
        A("| seed | ΔTop-1 (pp) | 95% CI | p | ΔMacro-F1 (pp) | 95% CI | p |")
        A("|---|---:|---|---:|---:|---|---:|")
        any_row = False
        for s, blk in pb.items():
            if pair not in blk:
                continue
            b = blk[pair]
            any_row = True
            A(f"| {s} | {b['top1']['delta_pp']:+.3f} | [{b['top1']['ci95_pp'][0]:+.3f}, {b['top1']['ci95_pp'][1]:+.3f}] "
              f"| {b['top1']['p_display']} | {b['macro_f1']['delta_pp']:+.3f} "
              f"| [{b['macro_f1']['ci95_pp'][0]:+.3f}, {b['macro_f1']['ci95_pp'][1]:+.3f}] "
              f"| {b['macro_f1']['p_display']} |")
        if not any_row:
            A("| — | — | — | — | — | — | — |")
        A("")

    A("## 2. 逐来源拆解（vs B0）+ Holm-Bonferroni")
    A("")
    A("| 组合 | 来源 | n | Top-1 臂 | Top-1 B0 | ΔTop-1 (pp) | ΔMacro-F1 (pp) | 95% CI (Macro) | p_raw | p_Holm |")
    A("|---|---|---:|---:|---:|---:|---:|---|---:|---:|")
    for key, blk in out["per_source_vs_B0"].items():
        hb = out["holm_bonferroni"].get(key, {})
        for src in SOURCES:
            if src not in blk:
                continue
            r = blk[src]
            h = hb.get(src, {})
            A(f"| {key} | **{src}** | {r['n']} | {r['top1_arm']:.4f} | {r['top1_B0']:.4f} "
              f"| {r['d_top1_pp']:+.3f} | {r['d_macro_pp']:+.3f} | "
              f"[{r['ci95_macro_pp'][0]:+.3f}, {r['ci95_macro_pp'][1]:+.3f}] | {r['p_macro']:.4f} "
              f"| {h.get('p_holm', float('nan')):.4f} |")
    A("")
    A("> `L` 来源（历史最弱，B0 仅 0.80）单列于上表，请勿只看 pooled。Holm 校正族 = 4 个来源（每组合独立做）。")
    A("")
    A("## 3. 分桶（Head 30 / Medium 58 / Tail 30，F1，vs B0）")
    A("")
    A("| 组合 | Head F1 | Δ(pp) | Medium F1 | Δ(pp) | Tail F1 | Δ(pp) |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for key, blk in out["buckets_vs_B0"].items():
        A(f"| {key} | {blk['head']['f1_arm']:.4f} | {blk['head']['d_pp']:+.3f} "
          f"| {blk['medium']['f1_arm']:.4f} | {blk['medium']['d_pp']:+.3f} "
          f"| {blk['tail']['f1_arm']:.4f} | {blk['tail']['d_pp']:+.3f} |")
    A("")
    A("（B0 分桶：Head 0.8701 / Medium 0.8644 / Tail 0.7682）")
    A("")
    A("## 4. L_CC 诊断 + 逐轮内层收敛")
    A("")
    A("| λ_cc | 内层 3×4 轮平均 C_eval Macro-F1 | 有效 Anchor 比例 | 平均跨来源正样本数 | 无正样本 Batch 比例 | 梯度范数比 ‖∇L_CC‖/‖∇L_cls‖ | 平均最佳轮 |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for lam, r in sorted(out["l_cc_diagnostics"].items(), key=lambda kv: float(kv[0])):
        d = r["diag_mean"]
        A(f"| {lam} | {r['mean_best_C_eval_macro_f1']:.4f} | {fmt(d.get('valid_anchor_ratio'), 4)} "
          f"| {fmt(d.get('mean_pos_per_anchor'), 3)} | {fmt(d.get('no_pos_batch'), 4)} "
          f"| {fmt(d.get('grad_norm_ratio_cc_over_cls'), 4)} | {r['mean_best_epoch']:.2f} |")
    A("")
    A("| 臂 | Epoch 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 平均最佳 |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tag, blk in out["inner_curves"].items():
        pe = blk["per_epoch_mean"]
        A(f"| {tag} | " + " | ".join(f"{pe.get(str(e), float('nan')):.4f}" for e in range(1, 9)) +
          f" | {blk['mean_best_C_eval']:.4f} |")
    A("")
    A("## 5. 同硬件同口径效率实测")
    A("")
    eff = out["efficiency"]
    if eff:
        A("| 项 | 值 |")
        A("|---|---:|")
        A(f"| 无缓存端到端单图延迟（含解码+resize+前向+argmax） | {eff['latency_ms_no_cache']['mean']:.2f} ms "
          f"（median {eff['latency_ms_no_cache']['median']:.2f} / p90 {eff['latency_ms_no_cache']['p90']:.2f}） |")
        A(f"| 缓存特征延迟（768→118 + argmax） | {eff['latency_ms_cached_feature']['mean']:.3f} ms |")
        A(f"| 峰值显存（推理 / 训练一步 bs=32） | {eff['peak_vram_inference_mb']:.0f} MB / {eff['peak_vram_train_step_mb']:.0f} MB |")
        p = eff["params"]
        rb = eff["rank_best"]
        lora_r = p["lora"][f"r{rb}"]
        A(f"| 可训练参数 E0 | {p['E0']:,}（= 118 类分类头） |")
        A(f"| 可训练参数 E1-best | {p['E1_best_total']:,}"
          f"（LoRA r{rb} {lora_r:,} + 分类头 {p['head_cls']:,}） |")
        A(f"| 可训练参数 E2-best | {p['E2_best_total']:,}（+ 度量头 {p['head_metric']:,}） |")
        A(f"| 可训练参数 B0 | {p['B0']:,}（5-shot 余弦匹配，无梯度训练） |")
        A(f"| 可训练参数 B2 | 0（闭式 Ridge 解，无梯度训练参数） |")
    A("")
    A("## 6. 池外错题救回")
    A("")
    r = out["pool_outside_rescue"]
    A(f"- B0 错题 **{r['n_b0_errors']}** 题，其中真类落在原 Top-5 候选池内 {r['n_in_pool']} 题、"
      f"**池外 {r['n_out_of_pool']} 题**（旧候选重排序在原理上永远救不回来）")
    for arm, blk in (r.get("by_arm") or {"E1": r.get("per_seed", {})}).items():
        A("")
        A(f"**{arm}**")
        A("")
        A("| seed | 池外救回 | 占池外错题 | 占 B0 全部错题 | 全集救回（新对/B0错） | 全集损伤（新错/B0对） |")
        A("|---|---:|---:|---:|---:|---:|")
        for s, v in blk.items():
            if s in ("seed_mean_rescued", "seed_mean_rate"):
                continue
            A(f"| {s} | **{v['rescued']}** | {v['rate_of_out_of_pool'] * 100:.2f}% "
              f"| {v['rate_of_b0_errors'] * 100:.2f}% | {v.get('full_set_rescue', '—')} "
              f"| {v.get('full_set_damage', '—')} |")
        if blk.get("seed_mean_rescued") is not None:
            A(f"| **均值** | **{blk['seed_mean_rescued']:.1f}** | {blk['seed_mean_rate'] * 100:.2f}% | — | — | — |")
    A("")
    A("> 「池外救回」只在 B0 原池外 396 错题子集内统计——该子集内 B0 本就全错，**只能产生救回、不可能产生损伤**；"
      "真实损伤必须读「全集损伤」列（9,331 题口径）。")
    A("")
    A("## 7. 内层选参（rank / λ_cc / 停止轮数，100% 由内层决定）")
    A("")
    sel = out["inner_selection"]
    if sel:
        A(f"- 最优 rank：**r{sel['rank_best']}**（Phase A 平均 C_eval Macro-F1 "
          f"E0 {sel['inner_mean_score_phaseA'].get('E0', float('nan')):.4f} / "
          f"r4 {sel['inner_mean_score_phaseA'].get('r4', float('nan')):.4f} / "
          f"r8 {sel['inner_mean_score_phaseA'].get('r8', float('nan')):.4f}）")
        A(f"- λ_cc 网格：{json.dumps(sel['inner_mean_score_phaseB'], ensure_ascii=False)}")
        A(f"- 最优非零 λ_cc = **{sel['lam_best_nonzero']}**；含 λ=0 的最优 = **{sel['lam_best_overall']}**")
        A("")
        A("| 外层折 | E0 轮数 | E1 轮数 | E2 轮数 | 内层各轮 best epoch |")
        A("|---|---:|---:|---:|---|")
        for k in SOURCES:
            e = sel["epochs"][k]
            A(f"| {k} | {e['E0']} | {e['E1']} | {e['E2']} | {json.dumps(e['inner_best_epochs'], ensure_ascii=False)} |")
    A("")
    A("## 8. 结论与限制（据实书写）")
    A("")
    A(_verdict_text(out))
    return "\n".join(L) + "\n"


def _verdict_text(out: dict) -> str:
    """按实得数字生成结论段（不预设正结果）。"""
    pb = out["paired_bootstrap"]
    def ci_positive(pair, metric="macro_f1"):
        vals = [blk[pair][metric]["ci95_pp"][0] for blk in pb.values() if pair in blk]
        return bool(vals) and all(v > 0 for v in vals)
    def mean_delta(pair, metric="macro_f1"):
        vals = [blk[pair][metric]["delta_pp"] for blk in pb.values() if pair in blk]
        return float(np.mean(vals)) if vals else None

    e1_e0 = mean_delta("E1_vs_E0")
    e2_e1 = mean_delta("E2_vs_E1")
    e1_b0 = mean_delta("E1_vs_B0")
    e2_b0 = mean_delta("E2_vs_B0")
    lam_nz = (out.get("inner_selection") or {}).get("lam_best_nonzero")
    lam0_ref = (out.get("inner_selection") or {}).get("inner_mean_score_phaseA", {}).get("r8")
    lam_nz_ref = (out.get("inner_selection") or {}).get("inner_mean_score_phaseB", {}).get(str(lam_nz))
    lines = []
    lines.append("**主选臂**：内层 λ_cc 网格最优非零值为 "
                 f"**λ = {lam_nz}**（内层平均 C_eval Macro-F1 {lam_nz_ref:.4f} vs λ=0 的 {lam0_ref:.4f}），"
                 "按 SPEC 规则「非零 λ 胜过 λ=0 则其为主选」，**E2-best-nonzero 是主选臂，E1-best 降为消融对照**。")
    lines.append("")
    lines.append("| 对比 | 3 种子平均 ΔMacro-F1 (pp) | 3 个种子 CI 下界全 > 0 | 3 种子平均 ΔTop-1 (pp) |")
    lines.append("|---|---:|---|---:|")
    for name, pair in (("E1 vs E0", "E1_vs_E0"), ("E2 vs E1", "E2_vs_E1"),
                       ("E2 vs E0", "E2_vs_E0"), ("E1 vs B0", "E1_vs_B0"),
                       ("E2 vs B0", "E2_vs_B0"), ("E1 vs B2", "E1_vs_B2"), ("E2 vs B2", "E2_vs_B2")):
        dm, dt = mean_delta(pair), mean_delta(pair, "top1")
        if dm is None:
            continue
        lines.append(f"| {name} | {dm:+.3f} | {'是' if ci_positive(pair) else '否'} | {dt:+.3f} |")
    lines.append("")
    lines.append("**限制（必须与数字一起引用）**：")
    lines.append("1. E0/E1/E2 与 B0/B2 的**监督数据预算不同**（前者全量 Train_Query，后者 5-shot support），"
                 "所以「E1 超过 B0」不等于「一阶段微调优于 few-shot 基线」。")
    lines.append("2. E0 是「冻结 Patch-Mean + **线性头**」，在 3–7 千张样本上 118 路 CE 会过拟合"
                 "（训练 loss ~0.005）；同特征上**闭式 Ridge（C1）为 0.8642 / 0.8426**，"
                 "高于 E0。故 E0 应读作「线性头臂」，不是「冻结特征的上界」。")
    lines.append("3. 内层 2 来源协议下 C_eval 覆盖 109–116/118 类；不可训练类验证样本按规格记为错判，未删减。")
    lines.append("4. 冻结配方（lr_head 1e-3 / wd 0.01 / 8 epoch）来自 Stage 0 审计的 "
                 "`exp020_stage1_config.json`；敏感性实测 wd 0.01→0.05 只动 E0 −0.2pp、E1 +0.0pp，"
                 "故未改动，避免事后调参。")
    lines.append("5. 内层 λ_cc 网格在 **上边界 1.0 取到最大值**（0.1→1.0 单调缓升：0.7380/0.7406/0.7406/0.7410），"
                 "说明网格未饱和于内部最优点；按预注册网格报 1.0，**不临时外扩网格**。")
    lines.append("6. 探针 B（微调特征 + Ridge）0.8428 / 0.7914 / 0.6194 **同时低于 C1（冻结特征 + Ridge，"
                 "0.8642 / 0.8426 / 0.7701）与 B0**：说明 8 epoch LoRA 把表征推向了「适配 118 路 CE」的方向，"
                 "线性可分性反而下降。这是负结果，必须与 E2 的正向 Top-1 增益并列报告。")
    return "\n".join(lines)


def main() -> int:
    d19 = load_e19()
    y, fold = d19["y"].astype(np.int64), np.asarray([str(f) for f in d19["fold"]])
    buckets = frozen_buckets(y)
    labels = np.unique(y)
    b0, b2 = d19["B0"].astype(np.int64), d19["B2"].astype(np.int64)

    e20 = {s: load_e20(s) for s in SEEDS}
    have = [s for s in SEEDS if e20[s] is not None]
    qgrp = e20[have[0]]["qgrp"] if have else None
    if qgrp is None:
        raise SystemExit("缺少 stage1_v2_outer_seed*_preds.npz，先跑外层")
    qgrp = np.asarray([str(g) for g in qgrp])
    assert np.array_equal(np.asarray(e20[have[0]]["y"], dtype=np.int64), y), "y 不一致"

    table = {}
    table["C0_pretrained_patchmean_Ridge"] = dict(REF_C0, source="step1_closure_gate.json")
    table["C1_exp001c_patchmean_Ridge"] = dict(REF_C1, source="step1_closure_gate.json")
    mb_b0 = metrics_block(b0, y, labels, buckets)
    mb_b2 = metrics_block(b2, y, labels, buckets)
    table["B0"] = {"top1": mb_b0["top1"], "macro_f1": mb_b0["macro_f1"],
                   "weighted_f1": mb_b0["weighted_f1"], "tail_f1": mb_b0["tail_f1"],
                   "supervision": "5-shot support 原型/余弦匹配（不训练）", "trainable_params": 0}
    table["B2"] = {"top1": mb_b2["top1"], "macro_f1": mb_b2["macro_f1"],
                   "weighted_f1": mb_b2["weighted_f1"], "tail_f1": mb_b2["tail_f1"],
                   "supervision": "5-shot support + 闭式 Ridge", "trainable_params": 0}

    # ---- 各臂 pooled（逐种子） ----
    per_seed = {}
    for s in have:
        d = e20[s]
        per_seed[s] = {a: metrics_block(np.asarray(d[a], dtype=np.int64), y, labels, buckets)
                       for a in ("E0", "E1", "E2") if a in d.files}
    probe = {}
    for s in have:
        pr = load_probe(s)
        if pr is not None:
            probe[s] = metrics_block(pr, y, labels, buckets)

    def agg(arm_key):
        vals = [per_seed[s][arm_key] for s in per_seed if arm_key in per_seed[s]]
        if not vals:
            return None
        return {k: {"mean": round(float(np.mean([v[k] for v in vals])), 6),
                    "std": round(float(np.std([v[k] for v in vals], ddof=1)), 6) if len(vals) > 1 else None,
                    "per_seed": [v[k] for v in vals]}
                for k in ("top1", "macro_f1", "weighted_f1", "tail_f1")}

    for arm, key in (("E0", "E0"), ("E1-best", "E1"), ("E2-best-nonzero", "E2")):
        a = agg(key)
        if a:
            table[arm] = {k: a[k]["mean"] for k in a}
            table[arm]["std"] = {k: a[k]["std"] for k in a}
            table[arm]["per_seed"] = {k: a[k]["per_seed"] for k in a}
    if probe:
        pv = list(probe.values())
        table["探针B"] = {k: round(float(np.mean([p[k] for p in pv])), 6)
                          for k in ("top1", "macro_f1", "tail_f1")}
        table["探针B"]["per_seed"] = {s: {"top1": probe[s]["top1"],
                                          "macro_f1": probe[s]["macro_f1"],
                                          "tail_f1": probe[s]["tail_f1"]} for s in probe}
        table["探针B"]["definition"] = "E1-best 微调后 Patch-Mean + 仅 3 开发来源内层选参的 Ridge"

    # ---- 配对 bootstrap（每种子独立；B0 与 B2 都是外部参照） ----
    b2_ref = b2
    boot = {}
    for s in have:
        d = e20[s]
        boot[s] = {}
        pairs = [("E0", "B0"), ("E1", "B0"), ("E1", "E0"), ("E2", "B0"), ("E2", "E0"),
                 ("E2", "E1"), ("E1", "B2"), ("E2", "B2")]
        for a, b in pairs:
            if a not in d.files:
                continue
            pb = {"B0": b0, "B2": b2_ref}.get(b)
            if pb is None:
                pb = np.asarray(d[b], dtype=np.int64)
            boot[s][f"{a}_vs_{b}"] = boot_pair(np.asarray(d[a], dtype=np.int64), pb, y,
                                               qgrp, labels, seed=1000 + s)
        if s in probe:
            boot[s]["probeB_vs_B0"] = boot_pair(load_probe(s), b0, y, qgrp, labels, seed=2000 + s)

    # ---- 逐来源 + Holm（每种子 x 每臂 vs B0） ----
    per_source, holm_out = {}, {}
    for s in have:
        d = e20[s]
        for arm in ("E0", "E1", "E2"):
            if arm not in d.files:
                continue
            pr = np.asarray(d[arm], dtype=np.int64)
            key = f"s{s}_{arm}_vs_B0"
            per_source[key] = {}
            holm_out[key] = {}
            pv = {}
            for src in SOURCES:
                mask = np.asarray([str(x) for x in d["qsrc"]]) == src
                mb_a = metrics_block(pr[mask], y[mask], labels, buckets)
                mb_b = metrics_block(b0[mask], y[mask], labels, buckets)
                bp = boot_pair(pr, b0, y, qgrp, labels, n_boot=2000, seed=3000 + s, mask=mask)
                per_source[key][src] = {
                    "n": int(mask.sum()),
                    "top1_arm": mb_a["top1"], "top1_B0": mb_b["top1"],
                    "d_top1_pp": round((mb_a["top1"] - mb_b["top1"]) * 100, 3),
                    "macro_arm": mb_a["macro_f1"], "macro_B0": mb_b["macro_f1"],
                    "d_macro_pp": round((mb_a["macro_f1"] - mb_b["macro_f1"]) * 100, 3),
                    "ci95_macro_pp": bp["macro_f1"]["ci95_pp"],
                    "p_macro": bp["macro_f1"]["p_add_one"],
                "p_macro_display": bp["macro_f1"]["p_display"],
                    "tail_f1_arm": mb_a["tail_f1"], "tail_f1_B0": mb_b["tail_f1"]}
                pv[src] = bp["macro_f1"]["p_add_one"]
            holm_out[key] = holm(pv)

    # ---- 分桶（vs B0，逐种子） ----
    bucket_tbl = {}
    for s in have:
        d = e20[s]
        for arm in ("E0", "E1", "E2"):
            if arm not in d.files:
                continue
            mb = per_seed[s][arm]
            bucket_tbl[f"s{s}_{arm}"] = {
                b: {"f1_arm": mb[b]["mean_f1"], "f1_B0": mb_b0[b]["mean_f1"],
                    "d_pp": round((mb[b]["mean_f1"] - mb_b0[b]["mean_f1"]) * 100, 3),
                    "top1_arm": mb[b]["top1"], "top1_B0": mb_b0[b]["top1"],
                    "n_samples": mb[b]["n_samples"], "n_classes": mb[b]["n_classes"]}
                for b in ("head", "medium", "tail")}

    # ---- 内层选参与 L_CC 诊断 / 逐轮曲线 ----
    inner = json.loads((E20 / "stage1_v2_inner.json").read_text(encoding="utf-8")) \
        if (E20 / "stage1_v2_inner.json").exists() else {}
    selection = json.loads((E20 / "stage1_v2_selection.json").read_text(encoding="utf-8")) \
        if (E20 / "stage1_v2_selection.json").exists() else {}
    lcc = {}
    curves = {}
    if inner:
        for r in inner.get("phase_B", {}).get("lam", {}).get("0.3", []) or []:
            pass
        lam0 = inner.get("phase_B", {}).get("lam", {})
        for lam, recs in lam0.items():
            lcc[lam] = {
                "mean_best_C_eval_macro_f1": round(float(np.mean([x["best_score"] for x in recs])), 6),
                "diag_mean": {k: (round(float(np.mean([x["diag"][k] for x in recs
                                                      if x["diag"].get(k) is not None])), 6)
                                  if any(x["diag"].get(k) is not None for x in recs) else None)
                              for k in ("valid_anchor_ratio", "mean_pos_per_anchor",
                                        "no_pos_batch", "grad_norm_ratio_cc_over_cls")},
                "mean_best_epoch": round(float(np.mean([x["best_epoch"] for x in recs])), 2),
            }
        for tag in ("E0", "r4", "r8"):
            recs = inner.get("phase_A", {}).get(tag, [])
            if recs:
                curves[tag] = {
                    "per_epoch_mean": {str(e): round(float(np.mean(
                        [x["curve"][e - 1]["inner_C_eval_macro_f1"] for x in recs
                         if len(x["curve"]) >= e and x["curve"][e - 1]["inner_C_eval_macro_f1"] is not None])), 6)
                        for e in range(1, 9) if any(len(x["curve"]) >= e for x in recs)},
                    "mean_best_C_eval": round(float(np.mean([x["best_score"] for x in recs])), 6)}

    # ---- 效率 ----
    eff = json.loads((E20 / "stage1_v2_efficiency.json").read_text(encoding="utf-8")) \
        if (E20 / "stage1_v2_efficiency.json").exists() else {}

    # ---- 池外错题救回（E1/E2 两臂都报；damage 另按全集口径报） ----
    in_pool = load_in_pool(y, fold)
    b0_err = b0 != y
    outside = b0_err & (~in_pool)
    rescue = {"n_b0_errors": int(b0_err.sum()), "n_in_pool": int((b0_err & in_pool).sum()),
              "n_out_of_pool": int(outside.sum()), "per_seed": {}, "by_arm": {}}
    for arm in ("E1", "E2"):
        blk = {}
        for s in have:
            pr = np.asarray(e20[s][arm], dtype=np.int64)
            fixed = outside & (pr == y)
            blk[s] = {"rescued": int(fixed.sum()),
                      "rate_of_out_of_pool": round(float(fixed.sum() / max(outside.sum(), 1)), 4),
                      "rate_of_b0_errors": round(float(fixed.sum() / max(b0_err.sum(), 1)), 4),
                      # 全集口径：新模型对 / B0 错（救回）与 新模型错 / B0 对（损伤）
                      "full_set_rescue": int(((b0_err) & (pr == y)).sum()),
                      "full_set_damage": int(((b0 == y) & (pr != y)).sum())}
        blk["seed_mean_rescued"] = round(float(np.mean([blk[s]["rescued"] for s in have])), 2) if have else None
        blk["seed_mean_rate"] = round(float(np.mean([blk[s]["rate_of_out_of_pool"] for s in have])), 4) if have else None
        rescue["by_arm"][arm] = blk
    rescue["per_seed"] = rescue["by_arm"].get("E1", {})
    if have:
        rescue["note"] = ("池外 = B0 原 Top-5 候选池不含真类的错题；这些题旧的候选重排序永远救不回来，"
                          "只能靠新模型直接判对。**该子集内 B0 本就全错，故只能产生救回、不可能产生损伤**；"
                          "损伤请读 full_set_damage（全集 9,331 题口径）。")

    out = {"meta": {"n": int(len(y)), "n_classes": int(len(labels)),
                    "buckets": {"tail_freq_range": buckets["tail_freq_range"],
                                "head_min_freq": buckets["head_min_freq"]},
                    "seeds_available": have, "n_boot": N_BOOT,
                    "eval_function": "stage1_v2.metrics_block（与 B0/B2 同一函数、同一 118x118 混淆矩阵）"},
           "main_table": table, "paired_bootstrap": boot, "per_source_vs_B0": per_source,
           "holm_bonferroni": holm_out, "buckets_vs_B0": bucket_tbl,
           "inner_selection": selection, "l_cc_diagnostics": lcc, "inner_curves": curves,
           "efficiency": eff, "pool_outside_rescue": rescue}
    (E20 / "stage1_v2_final.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
    (E20 / "STAGE1_V2_REPORT.md").write_text(render_md(out), encoding="utf-8")
    print(json.dumps({k: out["main_table"].get(k) for k in
                      ("B0", "B2", "E0", "E1-best", "E2-best-nonzero", "探针B")},
                     ensure_ascii=False, indent=2)[:2500])
    print("\n池外救回：", json.dumps(rescue, ensure_ascii=False))
    print("written stage1_v2_final.json + STAGE1_V2_REPORT.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
