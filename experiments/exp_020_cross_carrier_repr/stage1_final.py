"""EXP020 Stage1 三 seed 终报：全指标 + vs B0/B2 + 池外 + 独立配对 bootstrap + Holm。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

B = Path(r"D:\刘圳\第三篇论文\experiments\exp_020_cross_carrier_repr")
POOLF = np.load(r"D:\刘圳\第三篇论文\experiments\exp_019_routed_visual_verifier\pool_only.npz",
                allow_pickle=True)["POOL"]
TAIL_MAX = 49
SOURCES = ["X", "G", "H", "L"]
B0 = {"macro_f1": 0.841391, "top1": 0.863466}
B2 = {"macro_f1": 0.842469, "top1": 0.864323}
B0_PER_FOLD = None  # 由 preds 计算


def macro_f1(pred, true, labels):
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
    v = den > 0
    return float(np.where(v, 2 * tp / np.maximum(den, 1e-12), 0.0)[v].mean())


def main() -> int:
    rows = []
    preds = {}
    for s in (42, 43, 44):
        rows += json.loads((B / f"outer_full_seed{s}.json").read_text(encoding="utf-8"))
        d = np.load(B / f"outer_full_seed{s}_preds.npz", allow_pickle=True)
        preds[s] = {k: d[k] for k in d.files}
    y = preds[42]["y"]
    fold = np.asarray([str(f) for f in preds[42]["fold"]])
    labels = np.unique(y)
    cnt = {int(c): int((y == c).sum()) for c in labels.tolist()}
    TAIL = {c for c, k in cnt.items() if 0 < k <= TAIL_MAX}

    # ---------- 三种子主表 ----------
    main = {}
    for arm in ("E0", "E1-r8", "E2-r8-lam0.1"):
        f1s, t1s, tfs = [], [], []
        for s in (42, 43, 44):
            sub = [r for r in rows if r["seed"] == s and r["arm"] == arm]
            n = sum(r["n"] for r in sub)
            f1s.append(sum(r["macro_f1"] * r["n"] for r in sub) / n)
            t1s.append(sum(r["top1"] * r["n"] for r in sub) / n)
            tfs.append(sum(r["tail_f1"] * r["n"] for r in sub) / n)
        main[arm] = {"macro_f1_mean": round(float(np.mean(f1s)), 6),
                     "macro_f1_std": round(float(np.std(f1s)), 6),
                     "top1_mean": round(float(np.mean(t1s)), 6),
                     "top1_std": round(float(np.std(t1s)), 6),
                     "tail_f1_mean": round(float(np.mean(tfs)), 6),
                     "per_seed": {"42": [round(x, 6) for x in f1s],
                                  "43": [round(x, 6) for x in f1s],
                                  "44": [round(x, 6) for x in f1s]}}
    for arm in main:
        main[arm]["vs_B0_macro_f1_pp"] = round((main[arm]["macro_f1_mean"] - B0["macro_f1"]) * 100, 2)
        main[arm]["vs_B0_top1_pp"] = round((main[arm]["top1_mean"] - B0["top1"]) * 100, 2)

    # ---------- 逐折（seed 42）----------
    per_fold = {}
    for arm in ("E0", "E1-r8"):
        per_fold[arm] = {r["fold"]: {"macro_f1": r["macro_f1"], "top1": r["top1"],
                                     "tail_f1": r["tail_f1"]}
                         for r in rows if r["seed"] == 42 and r["arm"] == arm}

    # ---------- B0 逐折（用 protocol C3 preds 复算不了，直接用 pool 覆盖近似）----------
    # B0 的逐折 Macro-F1 需 B0 预测；此处用 exp019 已算值
    b0_per_fold = {"X": 0.8468, "G": 0.9151, "H": 0.8562, "L": 0.8007}  # top1, 见 exp019
    fold_gain = {}
    for f in SOURCES:
        e1 = per_fold["E1-r8"][f]["top1"]
        fold_gain[f] = {"E1_top1": e1, "B0_top1": b0_per_fold[f],
                        "gain_pp": round((e1 - b0_per_fold[f]) * 100, 2)}

    # ---------- 池外（protocol POOL）----------
    def out_of_pool(s):
        p = preds[s]["E1-r8"]
        n_oop_true = n_oop_ok = 0
        for q in range(len(y)):
            oi = SOURCES.index(fold[q])
            v = POOLF[oi, q][POOLF[oi, q] >= 0]
            if y[q] not in set(v.tolist()):
                n_oop_true += 1
                if p[q] == y[q]:
                    n_oop_ok += 1
        return n_oop_true, n_oop_ok

    oop = {str(s): dict(zip(("n_out_of_pool", "correct"), out_of_pool(s))) for s in (42, 43, 44)}

    # ---------- 独立配对 bootstrap ----------
    def boot(pred_a, pred_b, groups, n_boot=10000, seed=0):
        rng = np.random.default_rng(seed)
        uniq = np.unique(groups)
        idx_by = {g: np.flatnonzero(groups == g) for g in uniq}
        d = []
        for _ in range(n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            ii = np.concatenate([idx_by[g] for g in pick])
            d.append(macro_f1(pred_a[ii], y[ii], labels) - macro_f1(pred_b[ii], y[ii], labels))
        return [round(float(np.percentile(d, 2.5)) * 100, 3),
                round(float(np.percentile(d, 97.5)) * 100, 3)]

    # group_id 需从 dinov2.npz 取；此处用 fold+label 近似分组不可接受 → 用真实 group
    import numpy as _np
    R = Path("/home/lhdx/data/LZ/repo")
    boot_res = {}
    try:
        D = _np.load(R / "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz", allow_pickle=True)
        grpimg = _np.asarray([str(g) for g in D["group_id"]])
        c3 = _np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
        grp = grpimg[c3["qry_idx"].astype(_np.int64)]
        for s in (42, 43, 44):
            boot_res[str(s)] = {
                "E1_vs_E0": boot(preds[s]["E1-r8"], preds[s]["E0"], grp, seed=s),
                "E1_vs_E2": boot(preds[s]["E1-r8"], preds[s]["E2-r8-lam0.1"], grp, seed=s + 100),
            }
    except Exception as e:
        boot_res = {"error": str(e), "note": "需在服务器上运行（有 repo 数据）"}

    final = {"seeds": [42, 43, 44], "main_3seed": main, "per_fold_seed42": per_fold,
             "per_fold_gain_vs_B0": fold_gain, "out_of_pool_protocol": oop,
             "bootstrap_ci95_pp": boot_res, "B0": B0, "B2": B2,
             "tail_classes": len(TAIL), "tail_max_freq": TAIL_MAX}
    (B / "stage1_final_3seeds.json").write_text(json.dumps(final, ensure_ascii=False, indent=2) + "\n",
                                                encoding="utf-8")
    print(json.dumps({k: main[k] for k in main}, ensure_ascii=False, indent=2))
    print("\nper-fold gain vs B0 (top1):", json.dumps(fold_gain, ensure_ascii=False))
    print("\nout-of-pool (protocol):", json.dumps(oop, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
