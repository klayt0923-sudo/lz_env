"""exp_019 Track 1 —— Ink-Geo-CCV：墨水掩码几何对应 + 跨候选残差 Transformer 验证器。

严格 4 折 LOCO（X/G/H/L）：任何标准化统计量、难例 margin 阈值、残差权重 α
都**只在训练折上拟合**，留出折零参与。

特征（每 query × 5 候选；只用前景墨水 patch）：
    masked_r_free, mnn_n, mnn_mean, mnn_max, disp_std,
    q_ink_cov, s_ink_cov, c3_prob, c3_logit, cva1_score, cva1_rank, cva1_margin

模型：5 token（候选）× d=64，2 层 Transformer 编码器 → 每 token 输出残差 Δs
损失：listwise CE（5 类，标签=真类所在序位）+ 难例加权
融合：s_final = zscore(cva1_score) + α · Δs
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

R = Path("/home/lhdx/data/LZ/repo")
WORK = Path("/home/lhdx/r08/exp019")
FEAT_CACHE = WORK / "features_v1.npz"
GRID, PATCH_PX, INK_MIN, TOPK = 16, 14, 0.02, 5


# ---------------------------------------------------------------- 数据
def patch_ink_from_image(path: str) -> np.ndarray:
    from PIL import Image
    im = Image.open(path).convert("L").resize((224, 224), Image.BICUBIC)
    a = np.asarray(im, dtype=np.uint8)
    ink = (a < 128).astype(np.float32)
    b = ink.reshape(GRID, PATCH_PX, GRID, PATCH_PX).mean(axis=(1, 3))
    return b.reshape(-1)


def build_ink_table(paths: list[str]) -> np.ndarray:
    out = np.stack([patch_ink_from_image(p) for p in paths])
    return out.astype(np.float32)


def masked_feats(qf: np.ndarray, sf: np.ndarray, q_ink: np.ndarray, s_ink: np.ndarray) -> dict:
    """单个 (query, support) 对的墨水掩码特征。"""
    q_ok = q_ink >= INK_MIN
    s_ok = s_ink >= INK_MIN
    if not q_ok.any() or not s_ok.any():
        return {"rf": 0.0, "n": 0, "mean": 0.0, "mx": 0.0, "disp": 0.0, "qc": 0.0, "sc": 0.0}
    qn = qf / np.maximum(np.linalg.norm(qf, axis=1, keepdims=True), 1e-12)
    sn = sf / np.maximum(np.linalg.norm(sf, axis=1, keepdims=True), 1e-12)
    M = qn @ sn.T
    Mm = np.where(q_ok[:, None] & s_ok[None, :], M, -np.inf)
    qi = np.argmax(Mm, axis=1)
    si = np.argmax(Mm, axis=0)
    # 互近邻
    pairs = []
    for i in np.flatnonzero(q_ok):
        j = int(qi[i])
        if s_ok[j] and int(si[j]) == i:
            pairs.append((float(M[i, j]), i, j))
    rf = 0.5 * (float(np.max(Mm[q_ok], axis=1).mean()) + float(np.max(Mm[:, s_ok], axis=0).mean()))
    if pairs:
        sims = np.array([p[0] for p in pairs])
        qidx = np.array([p[1] for p in pairs])
        sidx = np.array([p[2] for p in pairs])
        qr, qc = qidx // GRID, qidx % GRID
        sr, sc = sidx // GRID, sidx % GRID
        disp = float(np.std(np.concatenate([qr - sr, qc - sc]))) if len(pairs) > 1 else 0.0
        n, mn, mx = len(pairs), float(sims.mean()), float(sims.max())
        qc_cov = len(set(qidx.tolist())) / max(int(q_ok.sum()), 1)
        sc_cov = len(set(sidx.tolist())) / max(int(s_ok.sum()), 1)
    else:
        n, mn, mx, disp, qc_cov, sc_cov = 0, 0.0, 0.0, 0.0, 0.0, 0.0
    return {"rf": rf, "n": float(n), "mean": mn, "mx": mx, "disp": disp,
            "qc": qc_cov, "sc": sc_cov}


def build_features(force: bool = False) -> dict:
    if FEAT_CACHE.exists() and not force:
        d = np.load(FEAT_CACHE, allow_pickle=True)
        return {k: d[k] for k in d.files}

    c3 = np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
    cv = np.load(Path("/home/lhdx/r08/experiments/exp_018_routed_lora/cva1_margin.npz"), allow_pickle=True)
    D = np.load(R / "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz", allow_pickle=True)
    paths = np.asarray([str(s) for s in D["path"]])
    dy = D["y"].astype(np.int64)
    folds = json.loads((R / "experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json").read_text())
    patches = np.load(R / "experiments/exp_010a/cache/dinov2_patches.npy", mmap_mode="r")

    print("[feat] computing patch ink table for 9613 images ...", flush=True)
    t0 = time.perf_counter()
    ink = build_ink_table(paths.tolist())
    print(f"[feat] ink table done {time.perf_counter()-t0:.0f}s", flush=True)

    p_c3, y, labels = c3["p"].astype(np.float32), c3["y"].astype(np.int64), c3["labels"].astype(np.int64)
    qry_idx = c3["qry_idx"].astype(np.int64)
    fold = np.asarray([str(x) for x in c3["fold"]])
    gid = np.asarray([str(g) for g in c3["group_id"]])
    scores_cv = cv["scores"].astype(np.float32)
    pred_cv = cv["pred"].astype(np.int64)
    margin_cv = cv["margin"].astype(np.float32)

    top5 = np.argsort(-p_c3, axis=1)[:, :5]
    cand_cls = labels[top5]
    support_of = {}
    for held, info in folds.items():
        sup = np.asarray(info["sup"], dtype=np.int64)
        m = {}
        for i in sup:
            m.setdefault(int(dy[i]), []).append(int(i))
        support_of[held] = m

    n = len(y)
    F = np.zeros((n, 5, 7), dtype=np.float32)
    for q in range(n):
        f = fold[q]
        qi = int(qry_idx[q])
        qf = np.asarray(patches[qi], dtype=np.float32)
        q_ink = ink[qi]
        for c in range(5):
            sup_ids = support_of[f][int(cand_cls[q, c])]
            acc = {"rf": [], "n": [], "mean": [], "mx": [], "disp": [], "qc": [], "sc": []}
            for s in sup_ids:
                sf = np.asarray(patches[s], dtype=np.float32)
                d = masked_feats(qf, sf, q_ink, ink[s])
                for k in acc:
                    acc[k].append(d[k])
            F[q, c, 0] = np.mean(acc["rf"])
            F[q, c, 1] = np.mean(acc["n"])
            F[q, c, 2] = np.mean(acc["mean"])
            F[q, c, 3] = np.max(acc["mx"])
            F[q, c, 4] = np.mean(acc["disp"])
            F[q, c, 5] = np.mean(acc["qc"])
            F[q, c, 6] = np.mean(acc["sc"])
        if q % 1000 == 0:
            print(f"  [feat] {q}/{n} {time.perf_counter()-t0:.0f}s", flush=True)

    base = np.stack([
        p_c3[np.arange(n)[:, None], top5],
        np.log(np.clip(p_c3[np.arange(n)[:, None], top5], 1e-12, 1)),
        scores_cv,
        margin_cv[:, None].repeat(5, axis=1),
    ], axis=-1).astype(np.float32)

    out = {"F": F, "base": base, "y": y, "labels": labels, "fold": fold, "gid": gid,
           "cand_cls": cand_cls, "cv_pred": pred_cv, "cv_margin": margin_cv,
           "qry_idx": qry_idx, "top5": top5}
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez(FEAT_CACHE, **out)
    print(f"[feat] saved {FEAT_CACHE}", flush=True)
    return out


# ---------------------------------------------------------------- 模型
def make_model(d_in: int, d: int = 64, layers: int = 2, heads: int = 4, drop: float = 0.3):
    import torch
    import torch.nn as nn

    class CCV(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(d_in, d)
            enc = nn.TransformerEncoderLayer(d_model=d, nhead=heads, dim_feedforward=2 * d,
                                             dropout=drop, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(enc, num_layers=layers)
            self.head = nn.Linear(d, 1)

        def forward(self, x):
            h = self.enc(self.proj(x))
            return self.head(h).squeeze(-1)      # (B,5) residual

    return CCV()


def train_fold(Xtr, ytr, wtr, Xva=None, yva=None, *, seed=0, epochs=60, lr=3e-3, wd=1e-2, drop=0.3):
    import torch
    import torch.nn.functional as Fn

    torch.manual_seed(seed)
    model = make_model(Xtr.shape[-1], drop=drop).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    X = torch.tensor(Xtr, dtype=torch.float32, device="cuda")
    Y = torch.tensor(ytr, dtype=torch.long, device="cuda")
    W = torch.tensor(wtr, dtype=torch.float32, device="cuda")
    model.train()
    for ep in range(epochs):
        opt.zero_grad()
        logits = model(X)
        loss = (Fn.cross_entropy(logits, Y, reduction="none") * W).mean()
        loss.backward()
        opt.step()
    model.eval()
    return model


def predict(model, X):
    import torch
    with torch.no_grad():
        return model(torch.tensor(X, dtype=torch.float32, device="cuda")).cpu().numpy()


# ---------------------------------------------------------------- 评测
def macro_f1(pred, y, labels):
    idx = {int(c): i for i, c in enumerate(labels)}
    pi = np.asarray([idx.get(int(p), -1) for p in pred])
    yi = np.asarray([idx.get(int(t), -1) for t in y])
    L = len(labels)
    cm = np.zeros((L, L), dtype=np.int64)
    ok = (pi >= 0) & (yi >= 0)
    np.add.at(cm, (yi[ok], pi[ok]), 1)
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    den = 2 * tp + fp + fn
    return float(np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0).mean())


def eval_subset(name, pred, y, cv_pred, labels, fold_mask, margin=None, hard_thr=None):
    if hard_thr is not None:
        fold_mask = fold_mask & (margin <= hard_thr)
    n = int(fold_mask.sum())
    if n == 0:
        return None
    p, t = pred[fold_mask], y[fold_mask]
    c = cv_pred[fold_mask]
    acc = float((p == t).mean())
    cacc = float((c == t).mean())
    resc = int(((c != t) & (p == t)).sum())
    dmg = int(((c == t) & (p != t)).sum())
    return {"subset": name, "n": n, "acc": round(acc, 4), "cv_a1_acc": round(cacc, 4),
            "delta_pp": round((acc - cacc) * 100, 2), "macro_f1": round(macro_f1(p, t, labels), 4),
            "rescued": resc, "damaged": dmg, "net": resc - dmg}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-features", action="store_true")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--alpha-grid", default="0.1,0.2,0.5,1.0")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    WORK.mkdir(parents=True, exist_ok=True)
    d = build_features(force=args.force_features)
    F_all, base, y, labels, fold = d["F"], d["base"], d["y"], d["labels"], d["fold"]
    gid, cand_cls, cv_pred, cv_margin = d["gid"], d["cand_cls"], d["cv_pred"], d["cv_margin"]
    n = len(y)

    # 标签 = 真类所在候选序位（不在 Top-5 则 -1，训练时剔除）
    pos = np.full(n, -1, dtype=np.int64)
    for i in range(n):
        w = np.flatnonzero(cand_cls[i] == y[i])
        if len(w):
            pos[i] = int(w[0])

    alphas = [float(x) for x in args.alpha_grid.split(",")]
    folds = sorted(set(fold.tolist()))
    final_pred = np.zeros(n, dtype=np.int64)
    per_fold_log = {}

    for held in folds:
        te = fold == held
        tr = (~te) & (pos >= 0)
        # 标准化：只用训练折
        mu = base[tr].reshape(-1, base.shape[-1]).mean(0)
        sd = base[tr].reshape(-1, base.shape[-1]).std(0) + 1e-9
        fmu = F_all[tr].reshape(-1, F_all.shape[-1]).mean(0)
        fsd = F_all[tr].reshape(-1, F_all.shape[-1]).std(0) + 1e-9
        Xtr = np.concatenate([(F_all[tr] - fmu) / fsd, (base[tr] - mu) / sd], axis=-1)
        Xte = np.concatenate([(F_all[te] - fmu) / fsd, (base[te] - mu) / sd], axis=-1)
        ytr, yte = pos[tr], pos[te]
        ok_te = yte >= 0

        # 难例加权：训练折内的 CV-A1 低 margin 加权
        m_tr = cv_margin[tr]
        hard_w = 1.0 + 2.0 * (m_tr <= np.quantile(m_tr, 0.30))
        w_full = np.ones(n, dtype=np.float32)
        w_full[tr] = hard_w.astype(np.float32)

        # 内层选 α：训练折再切 3 份，留一验证
        tr_folds = [f for f in folds if f != held]
        best_alpha, best_inner = alphas[0], -1.0
        for a in alphas:
            inner_correct, inner_n = 0, 0
            for vf in tr_folds:
                in_tr = tr & (fold != vf)
                in_va = tr & (fold == vf)
                if in_va.sum() == 0:
                    continue
                Xa = np.concatenate([(F_all[in_tr] - fmu) / fsd, (base[in_tr] - mu) / sd], axis=-1)
                Xb = np.concatenate([(F_all[in_va] - fmu) / fsd, (base[in_va] - mu) / sd], axis=-1)
                mdl = train_fold(Xa, pos[in_tr], w_full[in_tr],
                                 epochs=args.epochs, seed=args.seed)
                ds = predict(mdl, Xb)
                s_fin = (base[in_va][:, :, 2] - mu[2]) / (sd[2] if sd[2] else 1) + a * ds
                pick = cand_cls[in_va][np.arange(int(in_va.sum())), s_fin.argmax(1)]
                inner_correct += int((pick == y[in_va]).sum())
                inner_n += int(in_va.sum())
            if inner_n and inner_correct / inner_n > best_inner:
                best_inner, best_alpha = inner_correct / inner_n, a

        model = train_fold(Xtr, ytr, w_full[tr], epochs=args.epochs, seed=args.seed)
        ds = predict(model, Xte)
        s_fin = (base[te][:, :, 2] - mu[2]) / (sd[2] if sd[2] else 1) + best_alpha * ds
        pick = cand_cls[te][np.arange(int(te.sum())), s_fin.argmax(1)]
        final_pred[te] = pick
        # 真类不在 top5 的样本：agent 无法选对 → 记为选 argmax（与其他一致）
        per_fold_log[held] = {"n": int(te.sum()), "alpha": best_alpha,
                              "inner_val_acc": round(best_inner, 4),
                              "acc": round(float((pick == y[te]).mean()), 4),
                              "cv_a1_acc": round(float((cv_pred[te] == y[te]).mean()), 4)}
        print(f"[fold {held}] alpha={best_alpha} inner={best_inner:.4f} "
              f"test_acc={per_fold_log[held]['acc']} cv={per_fold_log[held]['cv_a1_acc']}", flush=True)

    # ---- 汇总 ----
    all_mask = np.ones(n, dtype=bool)
    results = {"full": eval_subset("full_9331", final_pred, y, cv_pred, labels, all_mask)}
    for frac in (0.10, 0.20, 0.30):
        thr = float(np.quantile(cv_margin, frac))     # 注意：这是"全集分位"，仅用于报告口径
        results[f"hard_{int(frac*100)}"] = eval_subset(
            f"hard_{int(frac*100)}", final_pred, y, cv_pred, labels, all_mask, margin=cv_margin, hard_thr=thr)
    per_fold = {f: eval_subset(f"fold_{f}", final_pred, y, cv_pred, labels, fold == f) for f in folds}

    # 配对 bootstrap（按 group 聚类）CI on Δpp (full)
    rng = np.random.default_rng(0)
    uniq = np.unique(gid)
    idx_by = {g: np.flatnonzero(gid == g) for g in uniq}
    deltas = []
    for _ in range(args.boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[g] for g in pick])
        a = float((final_pred[idx] == y[idx]).mean())
        b = float((cv_pred[idx] == y[idx]).mean())
        deltas.append((a - b) * 100)
    ci = [round(float(np.percentile(deltas, 2.5)), 2), round(float(np.percentile(deltas, 97.5)), 2)]

    payload = {
        "experiment": "exp_019 Track1 Ink-Geo-CCV",
        "n": n, "folds": folds, "alpha_grid": alphas,
        "per_fold": per_fold, "per_fold_log": per_fold_log,
        "headline": results,
        "delta_pp_full": results["full"]["delta_pp"],
        "delta_pp_ci95_group_bootstrap": ci,
        "hard_threshold_source": "quantile over full OOF (reporting only); training used train-fold quantile",
        "features": ["masked_r_free", "mnn_n", "mnn_mean", "mnn_max", "disp_std",
                     "q_ink_cov", "s_ink_cov", "c3_prob", "c3_logit", "cva1_score", "cva1_margin"],
    }
    (WORK / "track1_results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
    print(json.dumps({k: results[k] for k in results}, ensure_ascii=False, indent=2))
    print("CI95:", ci)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
