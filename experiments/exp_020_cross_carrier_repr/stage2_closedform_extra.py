"""Stage 2 口径 B 的两个公平参照（纯 CPU + 一次冻结前向，不重训）。

背景（必须澄清）：`C1` / `B2(C3)` 的 Ridge 是**用训练折查询拟合**的
（见 `exp_019/stage2_full.py:ridge_scores`，`tr_mask` = dev 查询），**不是**用 5-shot support 拟合。
因此 Stage 2 里「support 拟合」的闭式头（0.79–0.80）与 C1/B2（0.864）**口径不同、不可直接比**。

本脚本补齐两套可比参照：
  * **C1-support**：冻结 exp_001c 特征 + **support 拟合** Ridge（与 Stage 2 口径 B 完全同拟合集）
  * **B-query**   ：微调特征 + **查询拟合** Ridge（与 C1/B2 完全同拟合集，alpha 固定 1e-2 同 C3）
各自同时给 0 超参余弦原型头，输出 `stage2_closedform_extra.json` 与预测 npz。
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import stage1_v2 as S1
import stage2_dualstream as S2

W = S1.W
SOURCES = S1.SOURCES
SEEDS = ("42", "43", "44")
ARMS = ("E1", "E2", "E2-SupCon", "E3")
ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
C3_ALPHA = 1e-2


def fit(X, Y, alpha):
    A = X.T @ X + alpha * np.eye(X.shape[1], dtype=np.float64)
    return np.linalg.solve(A, X.T @ Y.astype(np.float64))


def norm(M):
    return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)


def main() -> int:
    sd = S1.load_split_raw()
    split = S1.reconstruct_splits(sd)
    buckets = S1.frozen_buckets(sd["qy"])
    labels = sd["labels"]
    lab2i = {int(c): i for i, c in enumerate(labels.tolist())}
    n_all = len(sd["qry"])
    qy = sd["qy"]
    out = {"alphas": list(ALPHAS), "c3_alpha": C3_ALPHA,
           "protocol_note": ("C1/B2 的 Ridge 为**查询拟合**（exp_019/stage2_full.py:ridge_scores）；"
                             "Stage 2 主口径 B 为**support 拟合**。这里补齐同拟合集的对照。"),
           "c1_support": {}, "b_query": {}}

    # ---------- C1-support：冻结 exp_001c 特征 + support 拟合 ----------
    S1.build_image_cache(sd)
    S2.build_support_cache(sd, split)
    cache_ids = np.load(str(S2.SUP_CACHE) + ".ids.npy")
    row_of = S2.support_row_of(cache_ids)
    model, _ = S1.build_model_for_run(None, "cuda:0")
    fsup_frozen = S2.extract_features_from_support(model, None, np.arange(len(cache_ids)))
    del model
    torch.cuda.empty_cache()
    np.savez_compressed(W / "c1support_supfeat.npz", fsup=fsup_frozen.astype(np.float16),
                        ids=cache_ids)
    print(f"[C1-support] 冻结 support 特征 {fsup_frozen.shape}")

    # 需要冻结特征在 dev 查询上的值 -> 从 exp_010a 缓存（与 exp_001c 逐位对齐，cos=1.0）
    patches = np.load(S1.R / "experiments/exp_010a/cache/dinov2_patches.npy", mmap_mode="r")
    fq_frozen = np.stack([np.asarray(patches[int(q)], dtype=np.float32).mean(0) for q in sd["qry"]])
    print(f"[C1-support] 冻结 dev 特征 {fq_frozen.shape}")

    allpred_c1s = np.full(n_all, -1, dtype=np.int64)
    allpred_c1p = np.full(n_all, -1, dtype=np.int64)
    c1s_alpha = {}
    for k in SOURCES:
        te = split["outer"][k]["outer_ids"]
        sup_ids = split["outer"][k]["sup_ids"]
        rows = np.asarray([row_of[int(i)] for i in sup_ids])
        fsup = fsup_frozen[rows].astype(np.float64)
        y_sup = sd["y_img"][sup_ids]
        F = norm(fsup)
        # 原型头
        protos = {int(c): F[y_sup == c].mean(0) for c in np.unique(y_sup).tolist()}
        Pl = np.asarray(sorted(protos), dtype=np.int64)
        P = np.stack([protos[int(c)] for c in Pl.tolist()])
        allpred_c1p[te] = Pl[(norm(fq_frozen[te].astype(np.float64)) @ P.T).argmax(1)]
        # Ridge：alpha 由「support 内 3 折」选（严格只用 support，不看 outer query）
        rng = np.random.default_rng(0)
        folds_s = rng.integers(0, 3, size=len(y_sup))
        best_a, best_acc = ALPHAS[0], -1.0
        for a in ALPHAS:
            num = den = 0
            for f in range(3):
                m_tr, m_va = folds_s != f, folds_s == f
                if m_tr.sum() == 0 or m_va.sum() == 0:
                    continue
                Y = np.zeros((int(m_tr.sum()), len(labels)))
                yy = np.asarray([lab2i[int(c)] for c in y_sup[m_tr]])
                Y[np.arange(len(yy)), yy] = 1.0
                Wr = fit(F[m_tr], Y, a)
                pred = (F[m_va] @ Wr).argmax(1)
                true = np.asarray([lab2i[int(c)] for c in y_sup[m_va]])
                num += int((pred == true).sum()); den += len(true)
            acc = num / max(den, 1)
            if acc > best_acc:
                best_a, best_acc = a, acc
        c1s_alpha[k] = {"alpha": best_a, "support_cv_top1": round(best_acc, 4)}
        Y = np.zeros((len(y_sup), len(labels)))
        yy = np.asarray([lab2i[int(c)] for c in y_sup])
        Y[np.arange(len(yy)), yy] = 1.0
        Wr = fit(F, Y, best_a)
        allpred_c1s[te] = labels[(norm(fq_frozen[te].astype(np.float64)) @ Wr).argmax(1)]
    assert (allpred_c1s >= 0).all() and (allpred_c1p >= 0).all()
    out["c1_support"] = {
        "ridge": S1.metrics_block(allpred_c1s, qy, labels, buckets, per_source=sd["qsrc"]),
        "prototype": S1.metrics_block(allpred_c1p, qy, labels, buckets, per_source=sd["qsrc"]),
        "alpha_per_fold": c1s_alpha}
    np.savez_compressed(W / "stage2_c1support_preds.npz", ridge=allpred_c1s,
                        prototype=allpred_c1p, y=qy, fold=sd["fo"], labels=labels)
    print(f"[C1-support] Ridge top1={out['c1_support']['ridge']['top1']:.4f} "
          f"macro={out['c1_support']['ridge']['macro_f1']:.4f} | "
          f"原型 top1={out['c1_support']['prototype']['top1']:.4f}")

    # ---------- B-query：微调特征 + 查询拟合 Ridge（同 C1/B2 拟合集）----------
    FEAT2 = W / "feat_stage2"
    for s in SEEDS:
        out["b_query"][s] = {}
        for arm in ARMS:
            allpred = np.full(n_all, -1, dtype=np.int64)
            allpred_p = np.full(n_all, -1, dtype=np.int64)
            for k in SOURCES:
                p = FEAT2 / f"s{s}_{arm}_{k}.npz"
                if not p.exists():
                    continue
                z = np.load(p)
                fq = norm(z["fq"].astype(np.float64))
                tr = split["outer"][k]["train_ids"]
                te = split["outer"][k]["outer_ids"]
                Y = np.zeros((len(tr), len(labels)))
                yy = np.asarray([lab2i[int(c)] for c in qy[tr]])
                Y[np.arange(len(yy)), yy] = 1.0
                Wr = fit(fq[tr], Y, C3_ALPHA)
                allpred[te] = labels[(fq[te] @ Wr).argmax(1)]
                # 查询拟合原型头（类均值）
                protos, pl = [], []
                for c in np.unique(qy[tr]).tolist():
                    m = qy[tr] == c
                    if m.sum() == 0:
                        continue
                    protos.append(fq[tr][m].mean(0)); pl.append(int(c))
                P = norm(np.stack(protos))
                allpred_p[te] = np.asarray(pl)[(fq[te] @ P.T).argmax(1)]
            if (allpred >= 0).all():
                out["b_query"][s][arm] = {
                    "ridge": S1.metrics_block(allpred, qy, labels, buckets),
                    "prototype": S1.metrics_block(allpred_p, qy, labels, buckets)}
                print(f"[B-query s{s}] {arm} Ridge top1={out['b_query'][s][arm]['ridge']['top1']:.4f} "
                      f"macro={out['b_query'][s][arm]['ridge']['macro_f1']:.4f}")
                np.savez_compressed(W / f"stage2_bquery_seed{s}_{arm}_preds.npz",
                                    ridge=allpred, prototype=allpred_p, y=qy, fold=sd["fo"])

    (W / "stage2_closedform_extra.json").write_text(
        json.dumps(S1.jsonable(out), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("written stage2_closedform_extra.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
