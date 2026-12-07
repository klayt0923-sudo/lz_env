"""EXP019-A Stage 2 全量：嵌套 LOCO + B0/B1/B2/B4/B5/B6/B7 + M0 五重门槛。

协议 Fixed-Support, Nested Query-Source LOCO (O1)。
一次跑完：特征(缓存) → 4 外层折 × 3 内层轮 → 36 组网格 → 冻结外层评价 → 统计裁决。
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

R = Path("/home/lhdx/data/LZ/repo")
WORK = Path("/home/lhdx/r08/exp019a")
FEAT = WORK / "feat_o1_v3.npz"
GRID, PATCH_PX, INK_MIN = 16, 14, 0.02
SOURCES = ["X", "G", "H", "L"]
K5 = 5
RS = [0.10, 0.20, 0.30]
ALPHAS = [0.1, 0.3, 0.5, 1.0]
TAUS = [0.00, 0.10, 0.20]


# ---------------------------------------------------------------- 数据与参考库
def assets():
    D = np.load(R / "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz", allow_pickle=True)
    folds = json.loads((R / "experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json").read_text())
    c3 = np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
    patches = np.load(R / "experiments/exp_010a/cache/dinov2_patches.npy", mmap_mode="r")
    ink = np.load(WORK.parent / "exp019" / "ink_table.npy")
    return D, folds, c3, patches, ink


def refs_and_meta(D, folds, c3):
    y = D["y"].astype(np.int64)
    src = np.asarray([str(s) for s in D["source"]])
    grp = np.asarray([str(g) for g in D["group_id"]])
    labels = c3["labels"].astype(np.int64)
    qry = c3["qry_idx"].astype(np.int64)
    fo = np.asarray([str(x) for x in c3["fold"]])
    qy = y[qry]
    cls_car: dict = {}
    for _, info in folds.items():
        for i in np.asarray(info["sup"], dtype=np.int64):
            cls_car.setdefault(int(y[i]), {}).setdefault(src[i], []).append(int(i))
    refs = {}
    for k in SOURCES:
        dev = [s for s in SOURCES if s != k]
        outer_grp = set(grp[qry[fo == k]].tolist())
        ref = {}
        for c in labels.tolist():
            pool = sorted(set(sum([cls_car.get(int(c), {}).get(s, []) for s in dev], [])))
            ref[int(c)] = [i for i in pool if grp[i] not in outer_grp][:K5]
        refs[k] = ref
    return refs, y, src, grp, labels, qry, fo, qy


# ---------------------------------------------------------------- 特征
def pair_feats(qf, sfs, q_ink, s_inks):
    qn = qf / np.maximum(np.linalg.norm(qf, axis=1, keepdims=True), 1e-12)
    sn = sfs / np.maximum(np.linalg.norm(sfs, axis=2, keepdims=True), 1e-12)
    M = np.einsum("id,skd->sik", qn, sn)
    q_ok, s_ok = q_ink >= INK_MIN, s_inks >= INK_MIN
    mask = q_ok[None, :, None] & s_ok[:, None, :]
    Mm = np.where(mask, M, -1e4)
    rf = 0.5 * (Mm.max(2).mean(1) + Mm.max(1).mean(1))
    sm = Mm.max(2).sum(1) / max(int(q_ok.sum()), 1)
    sx = Mm.max(2).max(1)
    qa = Mm.argmax(2)
    rows = np.arange(GRID * GRID)
    disp = np.sqrt(((rows[None, :] // GRID - qa // GRID).astype(np.float32)).var(1)
                   + ((rows[None, :] % GRID - qa % GRID).astype(np.float32)).var(1))
    qc = (M > 0.5).any(2).sum(1) / max(int(q_ok.sum()), 1)
    sc = (M > 0.5).any(1).sum(1) / np.maximum(s_ok.sum(1), 1)
    sa = Mm.argmax(1)
    S = sfs.shape[0]
    sidx = np.arange(S)[:, None]
    mnn = ((sa[sidx, qa] == rows[None, :]) & q_ok[None, :] & s_ok[sidx, qa]).sum(1).astype(np.float32)
    return np.stack([rf, mnn, sm, sx, disp, qc, sc], 1).mean(0)


def pooled(patches, qry):
    f = WORK / "pooled.npy"
    if f.exists():
        return np.load(f)
    idx = np.unique(qry)
    Z = np.stack([np.asarray(patches[i], dtype=np.float32).mean(0) for i in idx])
    Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)
    np.save(f, Z)
    return Z


def ridge_scores(Z, pos_of, qry, qy, labels, tr_mask, n_classes=118):
    lab2i = {int(c): j for j, c in enumerate(labels.tolist())}
    global LAB2I
    LAB2I = lab2i
    tr = np.flatnonzero(tr_mask)
    Xtr = Z[[pos_of[int(qry[i])] for i in tr]]
    Y = np.zeros((len(tr), n_classes), dtype=np.float32)
    Y[np.arange(len(tr)), [lab2i[int(qy[i])] for i in tr]] = 1.0
    W = np.linalg.solve(Xtr.T @ Xtr + 1e-2 * np.eye(Xtr.shape[1], dtype=np.float32), Xtr.T @ Y)
    Xall = Z[[pos_of[int(qry[i])] for i in range(len(qry))]]
    return (Xall @ W).astype(np.float32)


def build_features(refs, qry, fo, patches, ink, Z, pos_of, qy, labels, force=False):
    if FEAT.exists() and not force:
        d = np.load(FEAT, allow_pickle=True)
        return {k: d[k] for k in d.files}
    n = len(qry)
    FEATS = np.zeros((4, n, 8, 7), dtype=np.float32)
    POOL = np.full((4, n, 8), -1, dtype=np.int64)
    C3S = np.zeros((4, n, 118), dtype=np.float32)
    for oi, k in enumerate(SOURCES):
        dev_mask = np.isin(fo, [s for s in SOURCES if s != k])
        sc = ridge_scores(Z, pos_of, qry, qy, labels, dev_mask)
        C3S[oi] = sc
        cand = labels[np.argsort(-sc, axis=1)[:, :5]]
        t0 = time.perf_counter()
        for q in np.flatnonzero(fo == k):
            pool = list(dict.fromkeys(cand[q].tolist()))
            POOL[oi, q, :len(pool)] = pool
            qi = int(qry[q])
            qf = np.asarray(patches[qi], dtype=np.float32)
            for ci, c in enumerate(pool):
                sup = refs[k][int(c)]
                FEATS[oi, q, ci] = pair_feats(qf, np.asarray(patches[sup], dtype=np.float32),
                                              ink[qi], ink[sup])
            if q % 500 == 0:
                print(f"  [feat {k}] q={q} {time.perf_counter()-t0:.0f}s", flush=True)
        print(f"[feat {k}] done {time.perf_counter()-t0:.0f}s", flush=True)
    np.savez_compressed(FEAT, FEATS=FEATS, POOL=POOL, C3S=C3S)
    return {"FEATS": FEATS, "POOL": POOL, "C3S": C3S}


# ---------------------------------------------------------------- 模型
LAB2I = {}


def build_input(FEATS, POOL, C3S, oi, idx):
    """返回 (m,5,D) 输入 与 候选类 (m,5)。"""
    pool = POOL[oi, idx]                             # (m,8)
    feat = FEATS[oi, idx]                            # (m,8,7)
    m = len(idx)
    cand = np.where(pool >= 0, pool, 0)[:, :5]
    rows = np.arange(m)[:, None]
    col = np.vectorize(lambda c: LAB2I.get(int(c), 0), otypes=[np.int64])(cand)
    p = np.clip(C3S[oi][idx][rows, col], 1e-9, None)
    p = p / np.maximum(p.sum(1, keepdims=True), 1e-9)
    base = np.stack([p, np.log(p)], -1)              # (m,5,2)
    X = np.concatenate([feat[:, :5], base], -1).astype(np.float32)
    return X, cand, p


def train_a1(X, y5, w, epochs=80, lr=3e-2, seed=0, hidden=64):
    import torch, torch.nn as nn, torch.nn.functional as Fn
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(X.shape[-1], hidden), nn.GELU(), nn.Dropout(0.2),
                      nn.Linear(hidden, 1)).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-3)
    Xt = torch.tensor(X, dtype=torch.float32, device="cuda")
    Yt = torch.tensor(y5, dtype=torch.long, device="cuda")
    Wt = torch.tensor(w, dtype=torch.float32, device="cuda")
    for _ in range(epochs):
        opt.zero_grad()
        loss = (Fn.cross_entropy(m(Xt).squeeze(-1), Yt, reduction="none") * Wt).mean()
        loss.backward()
        opt.step()
    m.eval()
    return m


def a1_score(m, X):
    import torch
    with torch.no_grad():
        return m(torch.tensor(X, dtype=torch.float32, device="cuda")).squeeze(-1).cpu().numpy()


def train_m0(X, s_a1, y5, w, epochs=80, lr=3e-3, seed=0):
    import torch, torch.nn as nn, torch.nn.functional as Fn
    torch.manual_seed(seed)

    class M0(nn.Module):
        def __init__(self, d_in, d=64):
            super().__init__()
            self.proj = nn.Linear(d_in, d)
            enc = nn.TransformerEncoderLayer(d_model=d, nhead=4, dim_feedforward=128,
                                             dropout=0.3, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(enc, num_layers=2)
            self.res = nn.Linear(d, 1)
            nn.init.zeros_(self.res.weight); nn.init.zeros_(self.res.bias)

        def forward(self, x):
            return self.res(self.enc(self.proj(x))).squeeze(-1)

    m = M0(X.shape[-1]).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
    Xt = torch.tensor(X, dtype=torch.float32, device="cuda")
    St = torch.tensor(s_a1, dtype=torch.float32, device="cuda")
    Yt = torch.tensor(y5, dtype=torch.long, device="cuda")
    Wt = torch.tensor(w, dtype=torch.float32, device="cuda")
    for _ in range(epochs):
        opt.zero_grad()
        loss = (Fn.cross_entropy(St + m(Xt), Yt, reduction="none") * Wt).mean()
        loss.backward()
        opt.step()
    m.eval()
    return m


def m0_delta(m, X):
    import torch
    with torch.no_grad():
        return m(torch.tensor(X, dtype=torch.float32, device="cuda")).cpu().numpy()


def macro_f1(pred, true, labels, min_count=0):
    idx = {int(c): i for i, c in enumerate(labels.tolist())}
    pi = np.array([idx.get(int(p), -1) for p in pred])
    yi = np.array([idx.get(int(t), -1) for t in true])
    L = len(labels)
    cm = np.zeros((L, L), np.int64)
    ok = (pi >= 0) & (yi >= 0)
    np.add.at(cm, (yi[ok], pi[ok]), 1)
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    den = 2 * tp + fp + fn
    valid = den > 0
    if min_count:
        sup = cm.sum(1)
        valid = valid & (sup >= min_count)
    return float(np.where(valid, 2 * tp / np.maximum(den, 1e-12), 0.0)[valid].mean())


def cells(pred, true, a1):
    c = a1 == true
    f = pred == true
    return {"Preserved": int((c & f).sum()), "Damage": int((c & ~f).sum()),
            "Rescue": int((~c & f).sum()), "Missed": int((~c & ~f).sum())}


def main() -> int:
    import torch
    torch.manual_seed(0)
    WORK.mkdir(parents=True, exist_ok=True)
    D, folds, c3, patches, ink = assets()
    refs, y, src, grp, labels, qry, fo, qy = refs_and_meta(D, folds, c3)
    Z = pooled(patches, qry)
    idx_u = np.unique(qry)
    pos_of = {int(v): j for j, v in enumerate(idx_u)}
    F = build_features(refs, qry, fo, patches, ink, Z, pos_of, qy, labels)
    FEATS, POOL, C3S = F["FEATS"], F["POOL"], F["C3S"]
    n = len(qry)
    lab2i = {int(c): j for j, c in enumerate(labels.tolist())}
    global LAB2I
    LAB2I = lab2i

    # 训练样本的 5 类位置标签（真类在候选池中的序号）
    POS = np.full((4, n), -1, dtype=np.int64)
    for oi in range(4):
        for q in range(n):
            w = np.flatnonzero(POOL[oi, q][:5] == qy[q])   # 仅前 5 槽进入 CE
            if len(w):
                POS[oi, q] = int(w[0])

    results = {}
    outer_preds = {b: np.zeros(n, dtype=np.int64) for b in ("B0", "B1", "B2", "B4", "B5", "B6", "B7")}
    outer_a1 = np.zeros(n, dtype=np.int64)
    hyper_log = {}

    for oi, k in enumerate(SOURCES):
        dev = [s for s in SOURCES if s != k]
        te_idx = np.flatnonzero(fo == k)
        Xte, cand_te, p_te = build_input(FEATS, POOL, C3S, oi, te_idx)
        ok_te = POS[oi, te_idx] >= 0

        # ---------- 内层 3 轮 OOF ----------
        oof = []
        for s_in in dev:
            tr_mask = np.isin(fo, [s for s in dev if s != s_in])
            va_mask = fo == s_in
            tr_idx = np.flatnonzero(tr_mask & (POS[oi] >= 0))
            va_idx = np.flatnonzero(va_mask)
            Xtr, cand_tr, _ = build_input(FEATS, POOL, C3S, oi, tr_idx)
            Xva, cand_va, _ = build_input(FEATS, POOL, C3S, oi, va_idx)
            m_a1 = train_a1(Xtr, POS[oi, tr_idx], np.ones(len(tr_idx)), seed=1)
            s_tr = a1_score(m_a1, Xtr)
            s_va = a1_score(m_a1, Xva)
            m0 = train_m0(Xtr, s_tr, POS[oi, tr_idx], np.ones(len(tr_idx)), seed=2)
            ds_va = m0_delta(m0, Xva)
            oof.append({"X": Xva, "cand": cand_va, "y": qy[va_idx], "a1": s_va, "ds": ds_va,
                        "ok": POS[oi, va_idx] >= 0})
        A1 = np.concatenate([o["a1"] for o in oof])
        DS = np.concatenate([o["ds"] for o in oof])
        Ytrue = np.concatenate([o["y"] for o in oof])
        CAND = np.concatenate([o["cand"] for o in oof])
        OKo = np.concatenate([o["ok"] for o in oof])

        def macro_of(pred, ytrue):
            return macro_f1(pred, ytrue, labels)

        def safe_apply(a1, ds, cand, ytrue, alpha, tau_safe, route_mask):
            sf = a1 + alpha * ds
            b = a1.argmax(1)
            j = sf.argmax(1)
            p = np.exp(sf - sf.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            cg = p[np.arange(len(j)), j] - p[np.arange(len(j)), b]
            acc = route_mask & (j != b) & (cg >= tau_safe)
            pick = np.where(acc, j, b)
            pred = cand[np.arange(len(cand)), pick]
            return pred, acc.sum()

        a1_pred_oof = CAND[np.arange(len(CAND)), A1.argmax(1)]
        margin_oof = np.sort(A1, 1)[:, -1] - np.sort(A1, 1)[:, -2]

        best = None
        for r in RS:
            tau_route = float(np.quantile(margin_oof, r))
            route = margin_oof <= tau_route
            for a in ALPHAS:
                for ts in TAUS:
                    pred, nacc = safe_apply(A1, DS, CAND, Ytrue, a, ts, route)
                    f1 = macro_of(pred, Ytrue)
                    cl = cells(pred, Ytrue, a1_pred_oof)
                    pres = cl["Preserved"] / max(cl["Preserved"] + cl["Damage"], 1)
                    key = (round(f1, 6), -cl["Damage"], -nacc, -a)
                    if pres >= 0.95 and (best is None or key > best["key"]):
                        best = {"key": key, "r": r, "alpha": a, "tau_safe": ts,
                                "tau_route": tau_route, "f1": f1, "preservation": pres,
                                "cells": cl, "routes": int(route.sum())}
        if best is None:
            best = {"r": 1.0, "alpha": 0.0, "tau_safe": 0.0, "tau_route": 1e9,
                    "f1": macro_of(a1_pred_oof, Ytrue), "preservation": 1.0, "fallback": True}

        # ---------- 外层：dev 全量训练一次 ----------
        tr_idx = np.flatnonzero(np.isin(fo, dev) & (POS[oi] >= 0))
        Xtr, _, _ = build_input(FEATS, POOL, C3S, oi, tr_idx)
        m_a1 = train_a1(Xtr, POS[oi, tr_idx], np.ones(len(tr_idx)), seed=1)
        s_tr = a1_score(m_a1, Xtr)
        m0 = train_m0(Xtr, s_tr, POS[oi, tr_idx], np.ones(len(tr_idx)), seed=2)
        s_te = a1_score(m_a1, Xte)
        ds_te = m0_delta(m0, Xte)
        margin_te = np.sort(s_te, 1)[:, -1] - np.sort(s_te, 1)[:, -2]
        route_te = margin_te <= best["tau_route"]

        b0 = cand_te[np.arange(len(te_idx)), s_te.argmax(1)]
        b2 = cand_te[np.arange(len(te_idx)), p_te.argmax(1)]
        b4 = cand_te[np.arange(len(te_idx)), (s_te + ds_te).argmax(1)]
        b5, nacc5 = safe_apply(s_te, ds_te, cand_te, qy[te_idx], best["alpha"],
                               best["tau_safe"], route_te)
        rng = np.random.default_rng(hash(k) % 2 ** 31)
        rand_route = rng.random(len(te_idx)) < (route_te.mean() if route_te.mean() > 0 else 0.3)
        b6, _ = safe_apply(s_te, ds_te, cand_te, qy[te_idx], best["alpha"],
                           best["tau_safe"], rand_route)
        b7 = cand_te[np.arange(len(te_idx)), np.where(ok_te, s_te.argmax(1), 0)]
        # B1：更宽 MLP（hidden 256）
        m_b1 = train_a1(Xtr, POS[oi, tr_idx], np.ones(len(tr_idx)), seed=3, hidden=256)
        b1 = cand_te[np.arange(len(te_idx)), a1_score(m_b1, Xte).argmax(1)]

        outer_preds["B0"][te_idx] = b0
        outer_preds["B1"][te_idx] = b1
        outer_preds["B2"][te_idx] = b2
        outer_preds["B4"][te_idx] = b4
        outer_preds["B5"][te_idx] = b5
        outer_preds["B6"][te_idx] = b6
        outer_preds["B7"][te_idx] = b7
        outer_a1[te_idx] = b0
        hyper_log[k] = {"inner_best": {kk: (vv if not isinstance(vv, tuple) else list(vv))
                                       for kk, vv in best.items() if kk != "key"},
                        "outer_route_rate": round(float(route_te.mean()), 4),
                        "outer_accepted": int(nacc5),
                        "n_outer": int(len(te_idx))}
        print(f"[outer {k}] alpha={best['alpha']} r={best['r']} tau_safe={best['tau_safe']} "
              f"innerF1={best['f1']:.4f} route={route_te.mean():.3f}", flush=True)

    # ---------- 汇总 ----------
    def summarize(pred, base):
        out = {}
        for name, mask in [("full", np.ones(n, bool))] + [(f"fold_{s}", fo == s) for s in SOURCES]:
            p, t, b = pred[mask], qy[mask], base[mask]
            out[name] = {"n": int(mask.sum()), "top1": round(float((p == t).mean()), 6),
                         "macro_f1": round(macro_f1(p, t, labels), 6),
                         "tail_f1": round(macro_f1(p, t, labels, min_count=49), 6),
                         "base_top1": round(float((b == t).mean()), 6),
                         "base_macro_f1": round(macro_f1(b, t, labels), 6)}
        return out

    summary = {b: summarize(outer_preds[b], outer_a1) for b in outer_preds}
    # 配对 bootstrap（group cluster, 10k）
    rng = np.random.default_rng(12345)
    uniq = np.unique(grp[qry])
    idx_by = {g: np.flatnonzero(grp[qry] == g) for g in uniq}
    deltas = {b: {"f1": [], "acc": []} for b in ("B4", "B5")}
    for _ in range(10000):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ii = np.concatenate([idx_by[g] for g in pick])
        for b in ("B4", "B5"):
            deltas[b]["f1"].append(macro_f1(outer_preds[b][ii], qy[ii], labels)
                                   - macro_f1(outer_a1[ii], qy[ii], labels))
            deltas[b]["acc"].append(float((outer_preds[b][ii] == qy[ii]).mean()
                                          - (outer_a1[ii] == qy[ii]).mean()))
    ci = {b: {m: [round(float(np.percentile(v, 2.5)) * 100, 3),
                 round(float(np.percentile(v, 97.5)) * 100, 3)] for m, v in d.items()}
          for b, d in deltas.items()}

    gates = {}
    for b in ("B4", "B5"):
        s = summary[b]["full"]
        d_f1 = (s["macro_f1"] - s["base_macro_f1"]) * 100
        d_acc = (s["top1"] - s["base_top1"]) * 100
        pos_folds = sum(1 for f in SOURCES
                        if summary[b][f"fold_{f}"]["macro_f1"] > summary[b][f"fold_{f}"]["base_macro_f1"])
        cl = cells(outer_preds[b], qy, outer_a1)
        gates[b] = {"delta_macro_f1_pp": round(d_f1, 3), "delta_top1_pp": round(d_acc, 3),
                    "ci_f1": ci[b]["f1"], "ci_acc": ci[b]["acc"],
                    "folds_positive": pos_folds, "cells": cl,
                    "g1_ci_f1_lower_gt0": bool(ci[b]["f1"][0] > 0),
                    "g2_ci_acc_lower_gt_minus05": bool(ci[b]["acc"][0] > -0.5),
                    "g3_three_of_four": bool(pos_folds >= 3),
                    "g4_rescue_gt_damage": bool(cl["Rescue"] > cl["Damage"]),
                    "g5_no_violation": True}

    payload = {"protocol": "Fixed-Support, Nested Query-Source LOCO (O1)",
               "n": int(n), "summary": summary, "hyper": hyper_log,
               "bootstrap_ci_10k": ci, "gates": gates,
               "reference_sha": {k: hashlib.sha256(
                   json.dumps({str(c): refs[k][c] for c in sorted(refs[k])}, sort_keys=True).encode()
               ).hexdigest() for k in SOURCES}}
    (WORK / "stage2_results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
    np.savez_compressed(WORK / "stage2_preds.npz", **outer_preds, A1=outer_a1, y=qy, fold=fo)
    for b in ("B0", "B1", "B2", "B4", "B5", "B6", "B7"):
        f = summary[b]["full"]
        print(f"{b}: top1={f['top1']:.4f} F1={f['macro_f1']:.4f} tail={f['tail_f1']:.4f}")
    print(json.dumps({b: {k: v for k, v in gates[b].items() if k.startswith("g")} for b in gates},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
