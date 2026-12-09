"""修复 exp_019 `tail_f1` 语义反转 bug（纯 CPU）。

原 bug：`stage2_full.py:387` 用 `macro_f1(..., min_count=49)` 生成 "tail_f1"，
而 `min_count` 的语义是 `support >= 49` —— 筛出来的是**头部 30 类**（最低频 96），
不是长尾。真实 Tail-F1 应从完整 118x118 混淆矩阵上切**冻结的 30 个 Tail 类**
（频次 15..49）计算。

本脚本：
  1) 从 `stage2_preds_final.npz`（已确认落盘的是真实类别 ID）重建 118x118 混淆矩阵；
  2) 冻结 Tail 切片 = 按频次降序取末 30 类；并与 {count <= 49} 交叉校验必须相等；
  3) 重算每个臂的 full / per-fold tail_f1；
  4) 原地重写 `stage2_results_final.json`，旧值保留在
     `tail_f1_legacy_min_count49`，并在顶层留下 `TAIL_F1_CORRECTION` 说明块。

同时做健全性断言：重算出的 top1 / macro_f1 必须与文件既有值逐位相等，
否则拒绝写入（说明评测口径已被别的东西污染）。
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

E19 = Path(__file__).resolve().parents[1] / "exp_019_routed_visual_verifier"
E20 = Path(__file__).resolve().parent
RES = E19 / "stage2_results_final.json"
ARMS = ["B0", "B1", "B2", "B4", "B5", "B6", "B7"]
FOLDS = ["X", "G", "H", "L"]


def confusion(pred: np.ndarray, y: np.ndarray, labels: np.ndarray) -> np.ndarray:
    idx = {int(c): i for i, c in enumerate(labels.tolist())}
    pi = np.array([idx.get(int(p), -1) for p in pred])
    yi = np.array([idx.get(int(t), -1) for t in y])
    ok = (pi >= 0) & (yi >= 0)
    cm = np.zeros((len(labels), len(labels)), np.int64)
    np.add.at(cm, (yi[ok], pi[ok]), 1)
    return cm


def f1_den(cm: np.ndarray):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
    return f1, den, cm.sum(1).astype(float)


def macro_f1(cm: np.ndarray) -> float:
    f1, den, _ = f1_den(cm)
    v = den > 0
    return float(f1[v].mean())


def tail_f1(cm: np.ndarray, labels: np.ndarray, tail_ids: list[int]) -> float | None:
    """只在 tail 切片内、且 den>0（该折/全集确有样本或误判）的类上取均值。"""
    idx = {int(c): i for i, c in enumerate(labels.tolist())}
    f1, den, _ = f1_den(cm)
    keep = [idx[c] for c in tail_ids if den[idx[c]] > 0]
    if not keep:
        return None
    return float(f1[keep].mean())


def main() -> int:
    D = np.load(E19 / "stage2_preds_final.npz", allow_pickle=True)
    y = D["y"].astype(np.int64)
    fold = np.asarray([str(f) for f in D["fold"]])
    labels = np.unique(y)
    assert len(labels) == 118, f"expected 118 classes, got {len(labels)}"

    cnt = Counter(y.tolist())
    order = sorted(cnt, key=lambda c: -cnt[c])          # 频次降序
    tail30 = sorted(order[-30:], key=lambda c: cnt[c])   # 冻结 Tail 切片（频次升序）
    head30 = order[:30]
    le49 = {c for c, k in cnt.items() if k <= 49}
    assert set(tail30) == le49, "tail 切片与 {count<=49} 不一致，冻结口径冲突"
    assert [cnt[c] for c in tail30] == sorted(cnt[c] for c in tail30), "tail 切片应按频次升序"
    assert cnt[tail30[-1]] <= 49 and cnt[head30[-1]] > 49, "head/tail 边界与 49 口径冲突"

    res = json.loads(RES.read_text(encoding="utf-8"))
    audit = {
        "script": "fix_exp019_tail_f1.py",
        "source_preds": "exp_019_routed_visual_verifier/stage2_preds_final.npz",
        "n": int(len(y)),
        "n_classes": int(len(labels)),
        "tail_slice_size": len(tail30),
        "tail_slice_freq_range": [int(cnt[tail30[0]]), int(cnt[tail30[-1]])],
        "tail_slice_ids": [int(c) for c in tail30],
        "head_slice_min_freq": int(min(cnt[c] for c in head30)),
        "bug": {
            "location": "experiments/exp_019_routed_visual_verifier/stage2_full.py:387",
            "expression": 'macro_f1(p, t, labels, min_count=49)',
            "actual_semantics": "min_count 过滤 support >= 49 -> 选中头部 30 类（最低频 96）",
            "reported_as": "tail_f1（语义反转）",
        },
        "consistency_checks": {},
        "arms": {},
    }

    for arm in ARMS:
        if arm not in D.files:
            continue
        pred = D[arm].astype(np.int64)
        blk = res["summary"].get(arm, {})

        if arm == "B7":
            # npz 里的 B7 列是【修正前】的等价于 B0 的错误臂；文件里的 B7 是修正后的 oracle。
            # 按 stage2_postmortem.py 的口径重建 oracle：真类在 Top-5 池内 -> 取真类，否则退回 B0。
            POOL = np.load(E19 / "pool_only.npz", allow_pickle=True)["POOL"]
            b0 = D["B0"].astype(np.int64)
            in_pool = np.zeros(len(y), dtype=bool)
            for oi, k in enumerate(FOLDS):
                for q in np.flatnonzero(fold == k):
                    pg = POOL[oi, q][POOL[oi, q] >= 0]
                    in_pool[q] = y[q] in set(pg.tolist())
            pred = np.where(in_pool, y, b0)
            oracle_top1 = float((pred == y).mean())
            assert abs(blk["full"]["top1"] - oracle_top1) < 1e-6, "B7 oracle 重建失败"
            audit["b7_reconstruction"] = {
                "method": "pred = y if 真类在 Top-5 池内 else B0（同 stage2_postmortem.py）",
                "pool_coverage": round(float(in_pool.mean()), 6),
                "top1": round(oracle_top1, 6),
                "macro_f1": round(macro_f1(confusion(pred, y, labels)), 6),
            }

        cm_all = confusion(pred, y, labels)
        m_top1 = float((pred == y).mean())
        m_macro = macro_f1(cm_all)
        new_tail = tail_f1(cm_all, labels, tail30)

        old_full = (blk.get("full") or {}).get("tail_f1")
        # 健全性断言：top1 / macro 必须与文件既有值一致（B7 已单独校验）
        if "full" in blk and "top1" in blk["full"]:
            assert abs(blk["full"]["top1"] - m_top1) < 1e-6, f"{arm} top1 不一致"
            assert abs(blk["full"]["macro_f1"] - m_macro) < 1e-6, f"{arm} macro_f1 不一致"
        audit["consistency_checks"][arm] = {
            "top1_recomputed": round(m_top1, 6),
            "macro_f1_recomputed": round(m_macro, 6),
            "matches_file": bool("full" in blk),
        }

        arm_audit = {"full": {"old_min_count49": old_full,
                              "new_frozen_tail30": None if new_tail is None else round(new_tail, 6)},
                     "per_fold": {}}
        if "full" in blk:
            blk["full"]["tail_f1_legacy_min_count49"] = old_full
            blk["full"]["tail_f1"] = None if new_tail is None else round(new_tail, 6)

        for k in FOLDS:
            m = fold == k
            if not m.any():
                continue
            cm_k = confusion(pred[m], y[m], labels)
            tf = tail_f1(cm_k, labels, tail30)
            arm_audit["per_fold"][k] = {
                "old_min_count49": (blk.get(f"fold_{k}") or {}).get("tail_f1"),
                "new_frozen_tail30": None if tf is None else round(tf, 6),
                "n": int(m.sum()),
            }
            if f"fold_{k}" in blk:
                old_k = blk[f"fold_{k}"].get("tail_f1")
                if isinstance(old_k, float) and np.isnan(old_k):
                    old_k = None
                blk[f"fold_{k}"]["tail_f1_legacy_min_count49"] = old_k
                blk[f"fold_{k}"]["tail_f1"] = None if tf is None else round(tf, 6)
        audit["arms"][arm] = arm_audit

    res["TAIL_F1_CORRECTION"] = {
        "fixed_at": "exp_020 step1 tail-f1 debt",
        "bug": audit["bug"],
        "fix": "从完整 118x118 混淆矩阵切冻结的 30 类 Tail（频次 15..49）重算；full 与 per-fold 同步修正",
        "frozen_tail_slice": {"n_classes": 30, "freq_range": audit["tail_slice_freq_range"],
                              "class_ids": audit["tail_slice_ids"],
                              "definition": "pooled 9,331 上按频次降序取末 30 类；与 {count<=49} 完全等价（已断言）"},
        "key_renaming": "原错误值改存 tail_f1_legacy_min_count49，tail_f1 现为真实 Tail-F1（null = 该折 tail 类 den 全为 0）",
        "affected_arms": ARMS,
        "impact": "exp_019 报告里所有 tail_f1 数字（含 B0 0.8580）作废；该列此前实为 Head-F1。"
                  "top1 / macro_f1 / weighted_f1 / gates / bootstrap CI 未受影响（不读 tail_f1）。",
    }

    RES.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (E20 / "exp019_tail_f1_fix.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"frozen tail slice: n=30 freq={audit['tail_slice_freq_range']} ids={audit['tail_slice_ids']}")
    for arm, blk in audit["arms"].items():
        print(f"  {arm}: full {blk['full']['old_min_count49']} -> {blk['full']['new_frozen_tail30']}")
    print("written:", RES)
    print("written:", E20 / "exp019_tail_f1_fix.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
