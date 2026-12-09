"""EXP020 Stage1 外层全量评测（多种子 + 三臂 + 保存预测）。"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import numpy as np
import torch

from stage1_train import ImgStore, Heads, load_data, macro_f1
from stage1_e0_outer import train_eval

R = Path("/home/lhdx/data/LZ/repo")
W = Path("/home/lhdx/r08/exp020")
SOURCES = ["X", "G", "H", "L"]
TAIL_MAX = 49


def load_c3():
    return np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)


TAIL_SET = None


def tail_f1(pred_cls, true_cls, labels):
    """完整 118x118 混淆矩阵 → per-class F1 → 对冻结 30 个 Tail 类平均。"""
    global TAIL_SET
    if TAIL_SET is None:
        cnt_all = {int(c): int((true_cls == c).sum()) for c in labels.tolist()}
        TAIL_SET = {c for c, k in cnt_all.items() if 0 < k <= TAIL_MAX}
    tail = TAIL_SET
    idx = {int(c): i for i, c in enumerate(labels.tolist())}
    L = len(labels)
    cm = np.zeros((L, L), np.int64)
    pi = np.array([idx.get(int(p), -1) for p in pred_cls])
    yi = np.array([idx.get(int(t), -1) for t in true_cls])
    ok = (pi >= 0) & (yi >= 0)
    np.add.at(cm, (yi[ok], pi[ok]), 1)
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
    sel = [idx[c] for c in tail if c in idx and den[idx[c]] > 0]
    return float(f1[sel].mean()) if sel else 0.0, len(sel)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arms", default="e0,e1,e2")
    ap.add_argument("--epochs", type=int, default=8)
    args = ap.parse_args()
    dev = "cuda:0"
    paths, y_img, src, grp, labels, qry, fo, man = load_data()
    store = ImgStore(paths)
    qy, qsrc, qgrp = y_img[qry], src[qry], grp[qry]
    lab2i = {int(c): i for i, c in enumerate(labels.tolist())}
    c3 = load_c3()
    p_c3 = c3["p"].astype(np.float32)
    top5 = labels[np.argsort(-p_c3, axis=1)[:, :5]]

    arm_specs = []
    if "e0" in args.arms:
        arm_specs.append(("E0", None, 0.0))
    if "e1" in args.arms:
        arm_specs.append(("E1-r8", 8, 0.0))
    if "e2" in args.arms:
        arm_specs.append(("E2-r8-lam0.1", 8, 0.1))

    rows, preds = [], {}
    for arm, lora_r, lam in arm_specs:
        allpred = np.full(len(qry), -1, dtype=np.int64)
        for k in SOURCES:
            dev_src = [s for s in SOURCES if s != k]
            tr_idx = np.flatnonzero(np.isin(fo, dev_src))
            ev_idx = np.flatnonzero(fo == k)
            t0 = time.perf_counter()
            pr = train_eval(arm, tr_idx, ev_idx, qry, qy, qsrc, qgrp, labels, store, dev,
                            epochs=args.epochs, lora_r=lora_r, lam_cc=lam, seed=args.seed)
            allpred[ev_idx] = pr
            yt = np.array([lab2i[int(qy[i])] for i in ev_idx])
            f1 = macro_f1(pr, yt, labels)
            tf1, ntail = tail_f1(labels[pr], labels[[lab2i[int(qy[i])] for i in ev_idx]].astype(np.int64)
                                 if False else np.array([int(qy[i]) for i in ev_idx]), labels)
            top1 = float((pr == yt).mean())
            out_pool = 0
            for j, i in enumerate(ev_idx):
                if int(qy[i]) not in set(top5[i].tolist()) and int(pr[j]) == lab2i[int(qy[i])]:
                    out_pool += 1
            rows.append({"seed": args.seed, "fold": k, "arm": arm, "lam_cc": lam, "lora_r": lora_r,
                         "n": int(len(ev_idx)), "macro_f1": round(f1, 6), "top1": round(top1, 6),
                         "tail_f1": round(tf1, 6), "n_tail_classes": ntail,
                         "out_of_pool_correct": out_pool,
                         "minutes": round((time.perf_counter() - t0) / 60, 2)})
            print(f"[s{args.seed} {k}] {arm} F1={f1:.4f} top1={top1:.4f} tail={tf1:.4f} "
                  f"oop={out_pool}", flush=True)
            torch.cuda.empty_cache()
        preds[arm] = allpred

    tag = f"outer_full_seed{args.seed}"
    np.savez_compressed(W / f"{tag}_preds.npz", **preds, y=qy, fold=fo, qry=qry)
    (W / f"{tag}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows[-3:], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
