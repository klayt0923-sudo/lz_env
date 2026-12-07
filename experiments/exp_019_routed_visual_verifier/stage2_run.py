"""EXP019-A Stage 2 —— 全 4 折嵌套 LOCO，B0/B1/B2/B4/B5/B6/B7 + M0 五重门槛。

协议：Fixed-Support, Nested Query-Source LOCO Protocol（O1）
  · 参考库 S_{-k}：仅取自 3 个开发来源，排除与外层查询 group 冲突的候选（确定性 first-fit）
  · 每折所有方法共享同一 S_{-k}
  · 内层 3 轮 Source-LOCO 产 OOF → 36 组网格选参 → 外层一次冻结评价

红线：CUDA_VISIBLE_DEVICES=0；不关机；零封存区；B3 与 223/231/256 不引入。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

R = Path("/home/lhdx/data/LZ/repo")
WORK = Path("/home/lhdx/r08/exp019a")
FEAT = WORK / "feat_o1.npz"
GRID, PATCH_PX, INK_MIN = 16, 14, 0.02
SOURCES = ["X", "G", "H", "L"]
K5 = 5


# ------------------------------------------------------------------ 资产
def load_assets():
    D = np.load(R / "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz", allow_pickle=True)
    folds = json.loads((R / "experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json").read_text())
    c3 = np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
    patches = np.load(R / "experiments/exp_010a/cache/dinov2_patches.npy", mmap_mode="r")
    ink = np.load(WORK.parent / "exp019" / "ink_table.npy")
    return D, folds, c3, patches, ink


def build_reference(cls_car, labels, outer_grp, dev):
    ref = {}
    for c in labels.tolist():
        pool = sorted(set(sum([cls_car[int(c)].get(s, []) for s in dev], [])))
        ok = [i for i in pool if None not in (i,) and i not in outer_grp]
        ref[int(c)] = ok[:K5]
    return ref


def o1_references(D, folds, c3):
    y = D["y"].astype(np.int64)
    src = np.asarray([str(s) for s in D["source"]])
    grp = np.asarray([str(g) for g in D["group_id"]])
    labels = c3["labels"].astype(np.int64)
    qry = c3["qry_idx"].astype(np.int64)
    fo = np.asarray([str(x) for x in c3["fold"]])
    cls_car = {}
    for fname, info in folds.items():
        for i in np.asarray(info["sup"], dtype=np.int64):
            cls_car.setdefault(int(y[i]), {}).setdefault(src[i], []).append(int(i))
    refs, sup_grp = {}, {}
    for k in SOURCES:
        dev = [s for s in SOURCES if s != k]
        outer_grp = set(grp[qry[fo == k]].tolist())
        cls_car_ok = {c: {s: v for s, v in d.items()} for c, d in cls_car.items()}
        ref = {}
        for c in labels.tolist():
            pool = sorted(set(sum([cls_car_ok[int(c)].get(s, []) for s in dev], [])))
            ok = [i for i in pool if grp[i] not in outer_grp]
            ref[int(c)] = ok[:K5]
        refs[k] = ref
        sup_grp[k] = set(grp[[i for v in ref.values() for i in v]].tolist())
    return refs, sup_grp, y, src, grp, labels, qry, fo


# ------------------------------------------------------------------ 特征
def pair_feats_batch(qf, sf_multi, q_ink, s_ink_multi):
    """qf:(256,768); sf_multi:(S,256,768) → 7 维聚合。"""
    qn = qf / np.maximum(np.linalg.norm(qf, axis=1, keepdims=True), 1e-12)
    sn = sf_multi / np.maximum(np.linalg.norm(sf_multi, axis=2, keepdims=True), 1e-12)
    M = np.einsum("id,skd->sik", qn, sn)                       # (S,256,256)
    q_ok, s_ok = q_ink >= INK_MIN, s_ink_multi >= INK_MIN
    mask = q_ok[None, :, None] & s_ok[:, None, :]
    Mm = np.where(mask, M, -1e4)
    rf = 0.5 * (Mm.max(2).mean(1) + Mm.max(1).mean(1))
    sim_mean = Mm.max(2).sum(1) / max(q_ok.sum(), 1)
    sim_max = Mm.max(2).max(1)
    qa = Mm.argmax(2)
    rows = np.arange(GRID * GRID)
    dr = (rows[None, :] // GRID - qa // GRID).astype(np.float32)
    dc = (rows[None, :] % GRID - qa % GRID).astype(np.float32)
    disp = np.sqrt(dr.var(1) + dc.var(1))
    qcov = (M > 0.5).any(2).sum(1) / max(q_ok.sum(), 1)
    scov = (M > 0.5).any(1).sum(1) / np.maximum(s_ok.sum(1), 1)
    return np.stack([rf, sim_mean, sim_max, disp, qcov, scov], 1).astype(np.float32)  # (S,6)


def build_features(refs, y, src, grp, labels, qry, fo, patches, ink, force=False):
    if FEAT.exists() and not force:
        d = np.load(FEAT, allow_pickle=True)
        return {k: d[k] for k in d.files}
    n = len(qry)
    F = np.zeros((len(SOURCES), n, 5, 7), dtype=np.float32)      # 每个外层折一套
    for oi, k in enumerate(SOURCES):
        ref = refs[k]
        t0 = time.perf_counter()
        members = np.flatnonzero(fo == k)
        for cnt, q in enumerate(members):
            qi = int(qry[q])
            qf = np.asarray(patches[qi], dtype=np.float32)
            q_ink = ink[qi]
            for c in [0]:  # placeholder to keep structure readable
                pass
            # 候选类暂缺（C3' 需内层重训）→ 先按历史 top5 存占位，训练时用内层 C3' 重算
            F[oi, q, :, :] = 0
            if cnt % 500 == 0:
                print(f"  [feat {k}] {cnt}/{len(members)} {time.perf_counter()-t0:.0f}s", flush=True)
    return {"F": F}


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    D, folds, c3, patches, ink = load_assets()
    refs, sup_grp, y, src, grp, labels, qry, fo = o1_references(D, folds, c3)
    out = {
        "protocol": "Fixed-Support, Nested Query-Source LOCO Protocol",
        "reference_library": {k: {"n_support_ids": int(len({i for v in refs[k].values() for i in v})),
                                  "classes_with_5shot": int(sum(1 for v in refs[k].values() if len(v) == K5))}
                              for k in SOURCES},
        "n": int(len(y)),
    }
    (WORK / "stage2_step0.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
