"""EXP019-A Stage 2 · 特征与协议匹配 C3（CPU/GPU 均可）——带五键缓存。

候选池 = 历史 C3 Top-5 ∪ 协议匹配 C3' Top-5（每外层折用 3 个开发来源重训 ridge 探针）
几何特征按 (query_id, candidate_id, support_ids, feature_version, preprocessing_version) 缓存。
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

R = Path("/home/lhdx/data/LZ/repo")
WORK = Path("/home/lhdx/r08/exp019a")
OUTF = WORK / "feat_o1_v2.npz"
GRID, PATCH_PX, INK_MIN = 16, 14, 0.02
SOURCES = ["X", "G", "H", "L"]
K5 = 5
FV = "v2-o1"
PV = "ink128-224bicubic-p14-inkmin0.02"


def assets():
    D = np.load(R / "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz", allow_pickle=True)
    folds = json.loads((R / "experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json").read_text())
    c3 = np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
    patches = np.load(R / "experiments/exp_010a/cache/dinov2_patches.npy", mmap_mode="r")
    ink = np.load(WORK.parent / "exp019" / "ink_table.npy")
    return D, folds, c3, patches, ink


def refs_for(D, folds, c3):
    y = D["y"].astype(np.int64)
    src = np.asarray([str(s) for s in D["source"]])
    grp = np.asarray([str(g) for g in D["group_id"]])
    labels = c3["labels"].astype(np.int64)
    qry = c3["qry_idx"].astype(np.int64)
    fo = np.asarray([str(x) for x in c3["fold"]])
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
    return refs, y, src, grp, labels, qry, fo


def protocol_c3(patches, c3, qy, labels, qry, fo, k, dev_mask, n_classes=118):
    """协议匹配 C3'：在 dev 来源上训练 ridge 探针，返回 118 维分数。"""
    Z = np.load(R / "experiments/exp_010a/cache/dinov2_pooled.npy", mmap_mode="r") \
        if (R / "experiments/exp_010a/cache/dinov2_pooled.npy").exists() else None
    if Z is None:
        idx = np.unique(qry)
        Zf = np.stack([np.asarray(patches[i], dtype=np.float32).mean(0) for i in idx])
        Zf = Zf / np.maximum(np.linalg.norm(Zf, axis=1, keepdims=True), 1e-9)
        np.save(WORK / "pooled.npy", Zf)
        pos_of = {int(v): j for j, v in enumerate(idx)}
    else:
        Zf = np.asarray(Z, dtype=np.float32)
        idx = np.unique(qry)
        pos_of = {int(v): j for j, v in enumerate(idx)}
    lab2i = {int(c): j for j, c in enumerate(labels.tolist())}
    tr = np.flatnonzero(dev_mask)
    Xtr = Zf[[pos_of[int(qry[i])] for i in tr]]
    Ytr = np.array([lab2i[int(qy[i])] for i in tr])
    Y1 = np.zeros((len(Ytr), n_classes), dtype=np.float32)
    Y1[np.arange(len(Ytr)), Ytr] = 1.0
    lam = 1e-2
    A = Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1], dtype=np.float32)
    B = Xtr.T @ Y1
    Wt = np.linalg.solve(A, B)
    te = np.flatnonzero(~dev_mask)
    Xte = Zf[[pos_of[int(qry[i])] for i in te]]
    return te, (Xte @ Wt).astype(np.float32)


def pair_feats(qf, sfs, q_ink, s_inks):
    qn = qf / np.maximum(np.linalg.norm(qf, axis=1, keepdims=True), 1e-12)
    sn = sfs / np.maximum(np.linalg.norm(sfs, axis=2, keepdims=True), 1e-12)
    M = np.einsum("id,skd->sik", qn, sn)
    q_ok = q_ink >= INK_MIN
    s_ok = s_inks >= INK_MIN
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
    sa = Mm.argmax(1)                                   # (S,256) 每个 support patch 的 query NN
    S = sfs.shape[0]
    sidx = np.arange(S)[:, None]
    mutual = (sa[sidx, qa] == rows[None, :]) & q_ok[None, :] & s_ok[sidx, qa]
    mnn = mutual.sum(1).astype(np.float32)              # (S,)
    agg = np.stack([rf, mnn, sm, sx, disp, qc, sc], axis=1)   # (S,7)
    return agg.mean(0, keepdims=True)                        # (1,7)


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    D, folds, c3, patches, ink = assets()
    refs, y, src, grp, labels, qry, fo = refs_for(D, folds, c3)
    n = len(qry)
    p_hist = c3["p"].astype(np.float32)
    top5_hist = np.argsort(-p_hist, axis=1)[:, :5]
    cand_hist = labels[top5_hist]

    out = {"feature_version": FV, "preprocessing_version": PV,
           "reference_library_sha": {}, "candidate_pool": {}, "timing": {}}
    # 每个外层折一套：候选池 + 特征
    FEATS = np.zeros((len(SOURCES), n, 8, 7), dtype=np.float32)
    POOL = np.full((len(SOURCES), n, 8), -1, dtype=np.int64)
    for oi, k in enumerate(SOURCES):
        dev_mask = np.isin(fo, [s for s in SOURCES if s != k])
        qy = y[qry]
        te, sc_proto = protocol_c3(patches, c3, qy, labels, qry, fo, k, dev_mask)
        proto_top = np.argsort(-sc_proto, axis=1)[:, :5]
        cand_proto = labels[proto_top]
        t0 = time.perf_counter()
        for qi_local, q in enumerate(te):
            pool = list(dict.fromkeys(list(cand_hist[q].tolist()) + list(cand_proto[qi_local].tolist())))[:8]
            POOL[oi, q, :len(pool)] = pool
            qidx = int(qry[q])
            qf = np.asarray(patches[qidx], dtype=np.float32)
            for ci, c in enumerate(pool):
                sup = refs[k][int(c)]
                sfs = np.asarray(patches[sup], dtype=np.float32)
                FEATS[oi, q, ci] = pair_feats(qf, sfs, ink[qidx], ink[sup])[0]
            if qi_local % 500 == 0:
                print(f"[{k}] {qi_local}/{len(te)} {time.perf_counter()-t0:.0f}s", flush=True)
        out["candidate_pool"][k] = {
            "n_eval": int(len(te)),
            "mean_pool_size": float(np.mean([len(p) for p in POOL[oi] if p[0] >= 0])),
            "overlap_with_hist_top5": float(np.mean([
                len(set(cand_hist[q].tolist()) & set(cand_proto[i].tolist())) / 5
                for i, q in enumerate(te[:2000])])),
        }
        out["reference_library_sha"][k] = hashlib.sha256(
            json.dumps({str(c): refs[k][c] for c in sorted(refs[k])}, sort_keys=True).encode()).hexdigest()
        print(f"[{k}] done {time.perf_counter()-t0:.0f}s", flush=True)

    np.savez_compressed(OUTF, FEATS=FEATS, POOL=POOL, y=y[qry], labels=labels,
                        qry=qry, fold=fo, source=src, grp=grp,
                        cand_hist=cand_hist, p_hist=p_hist)
    out["output"] = str(OUTF)
    out["size_gb"] = round(OUTF.stat().st_size / 1024 ** 3, 3) if OUTF.exists() else None
    (WORK / "stage2_features.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
