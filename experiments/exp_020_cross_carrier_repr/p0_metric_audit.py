"""P0 指标核查：同一评测函数在 pooled 9,331 上重算，查清 Macro-F1 / Top-1 倒挂。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

E20 = Path(r"D:\刘圳\第三篇论文\experiments\exp_020_cross_carrier_repr")
E19 = Path(r"D:\刘圳\第三篇论文\experiments\exp_019_routed_visual_verifier")


def cm_f1(pred, true, labels):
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
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
    sup = cm.sum(1).astype(float)
    return cm, f1, sup, den


def metrics(pred, true, labels, tail_set, head_set, med_set):
    cm, f1, sup, den = cm_f1(pred, true, labels)
    idx = {int(c): i for i, c in enumerate(labels.tolist())}
    v = den > 0
    macro = float(f1[v].mean())
    weighted = float((f1 * sup).sum() / sup.sum())
    top1 = float((pred == true).mean())

    def bucket(sset):
        iis = [idx[c] for c in sset if c in idx]
        m = np.zeros(len(labels), bool)
        m[iis] = True
        m &= v
        n = int(sup[m].sum())
        acc = 0.0
        cnt = 0
        for c in sset:
            if c not in idx:
                continue
            i = idx[c]
            if sup[i] > 0:
                acc += cm[i, i]
                cnt += sup[i]
        return {"n_samples": n, "top1": round(float(acc / max(cnt, 1)), 6),
                "mean_f1": round(float(f1[m].mean()) if m.any() else 0.0, 6),
                "n_classes": int(m.sum())}

    return {"top1": round(top1, 6), "macro_f1": round(macro, 6),
            "weighted_f1": round(weighted, 6),
            "tail_f1": round(float(f1[[idx[c] for c in tail_set if c in idx and den[idx[c]] > 0]].mean()), 6),
            "head": bucket(head_set), "medium": bucket(med_set), "tail": bucket(tail_set)}


def main() -> int:
    # 真实标签
    d19 = np.load(E19 / "stage2_preds_final.npz", allow_pickle=True)
    y = d19["y"].astype(np.int64)
    labels = np.unique(y)
    cnt = {int(c): int((y == c).sum()) for c in labels.tolist()}
    order = sorted(cnt, key=lambda c: -cnt[c])
    head = set(order[:30])
    tail = set(order[-30:])
    med = set(order[30:88])

    out = {"n": int(len(y)), "n_classes": len(labels),
           "bucket_sizes_samples": {"head": sum(cnt[c] for c in head),
                                    "medium": sum(cnt[c] for c in med),
                                    "tail": sum(cnt[c] for c in tail)},
           "tail_class_freq_range": [min(cnt[c] for c in tail), max(cnt[c] for c in tail)],
           "arms": {}}

    # B0（exp_019 协议匹配 CV-A1）
    b0 = d19["B0"].astype(np.int64)
    out["arms"]["B0"] = metrics(b0, y, labels, tail, head, med)

    for s in (42, 43, 44):
        f = E20 / f"outer_full_seed{s}_preds.npz"
        if not f.exists():
            out["arms"][f"seed{s}"] = {"error": "preds missing"}
            continue
        d = np.load(f, allow_pickle=True)
        blk = {}
        for a in ("E0", "E1-r8", "E2-r8-lam0.1"):
            if a not in d.files:
                continue
            pr = d[a].astype(np.int64)
            # 落盘的是类别【位置索引】0..117，需映回类别 ID
            enc = "class_index"
            assert pr.max() < len(labels) and pr.min() >= 0, "unexpected pred range"
            pr = labels[pr]
            blk[a] = metrics(pr, y, labels, tail, head, med)
            blk[a]["encoding"] = enc
        out["arms"][f"seed{s}"] = blk

    (E20 / "P0_metric_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
    b = out["arms"]["B0"]
    print("B0      :", {k: b[k] for k in ("top1", "macro_f1", "weighted_f1", "tail_f1")})
    for s in (42, 43, 44):
        blk = out["arms"].get(f"seed{s}", {})
        for a in ("E0", "E1-r8", "E2-r8-lam0.1"):
            if a in blk and "top1" in blk[a]:
                r = blk[a]
                print(f"s{s} {a:15s}: top1={r['top1']:.4f} macro={r['macro_f1']:.4f} "
                      f"weighted={r['weighted_f1']:.4f} tail={r['tail_f1']:.4f}")
    print("\nbuckets (seed42 E1):", json.dumps(out["arms"]["seed42"]["E1-r8"]["head"], ensure_ascii=False),
          json.dumps(out["arms"]["seed42"]["E1-r8"]["medium"], ensure_ascii=False),
          json.dumps(out["arms"]["seed42"]["E1-r8"]["tail"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
