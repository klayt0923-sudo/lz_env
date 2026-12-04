#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_009a / Task A：数据审计 + Top-K 召回 + Oracle 上限 + 置信度覆盖（纯分析，不训练）。

数据：
  * `exp_008/cache/dinov2.npz`（9,613 张开发源图像的 z / logits / y / group_id / source / char）
  * `exp_008/results/folds_5shot_cache.json`（**已冻结**的 4 折 5-shot 支持索引）
  * `exp_007/results/crosscarrier_142_review.csv`（129 类与 HUST 频次桶）

产出（`exp_009a/`）：
  audit/data_contract.json, audit/fold_manifest.csv, audit/sha256_manifest.txt
  metrics/topk_recall.json, metrics/oracle_upper_bound.json, metrics/confidence_coverage.json
  pilot/predictions_C3.csv（原始预测数组，可复算所有指标）
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

NUM_CLASSES = 254


# --------------------------------------------------------------------------- #
def sha256_file(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for c in iter(lambda: fh.read(chunk), b""):
            h.update(c)
    return h.hexdigest()


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def per_class_f1(pred: np.ndarray, y: np.ndarray, labels: np.ndarray) -> np.ndarray:
    idx = {c: i for i, c in enumerate(labels)}
    pi = np.asarray([idx.get(int(p), -1) for p in pred])
    yi = np.asarray([idx.get(int(t), -1) for t in y])
    n = len(labels)
    cm = np.zeros((n, n), dtype=np.int64)
    ok = (pi >= 0) & (yi >= 0)
    np.add.at(cm, (yi[ok], pi[ok]), 1)
    tp = np.diag(cm).astype(np.float64)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)


def macro_f1(pred: np.ndarray, y: np.ndarray, labels: np.ndarray) -> float:
    return float(per_class_f1(pred, y, labels).mean())


class LinearProbe:
    """与 exp_008 C3 完全一致：L2 正则多类逻辑回归（C=10）。"""

    def __init__(self, C: float = 10.0):
        self.C = C

    def fit(self, X: np.ndarray, y: np.ndarray, n_cls: int):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        Z = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        t = torch.tensor(y, dtype=torch.long)
        self.W = torch.zeros(Z.shape[1], n_cls, requires_grad=True)
        self.b = torch.zeros(n_cls, requires_grad=True)
        opt = torch.optim.LBFGS([self.W, self.b], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(Z @ self.W + self.b, t) + (1.0 / self.C) * (self.W ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        return self

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        Z = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        with torch.no_grad():
            return (Z @ self.W + self.b).numpy()


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz")
    ap.add_argument("--folds", default="experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json")
    ap.add_argument("--review", default="experiments/exp_007_crosscarrier_data_audit/results/crosscarrier_142_review.csv")
    ap.add_argument("--manifest", default="experiments/exp_007_crosscarrier_data_audit/results/crosscarrier_v1_manifest.csv.gz")
    ap.add_argument("--out", default="experiments/exp_009a")
    ap.add_argument("--routes", default="0.1,0.2,0.3,0.4")
    args = ap.parse_args()

    out = Path(args.out)
    for d in ("audit", "metrics", "pilot", "configs", "logs"):
        (out / d).mkdir(parents=True, exist_ok=True)

    # ---------- 载入 ----------
    d = np.load(args.cache)
    z = d["z"].astype(np.float32)
    logits254 = d["logits"].astype(np.float32)
    y = d["y"].astype(np.int64)
    gid = np.asarray([str(g) for g in d["group_id"]])
    src = np.asarray([str(s) for s in d["source"]])
    char = np.asarray([str(c) for c in d["char"]])
    folds_cache = json.loads(Path(args.folds).read_text(encoding="utf-8"))

    # 129 类
    cnt, bucket = {}, {}
    with Path(args.review).open("r", encoding="utf-8-sig", newline="") as fh:
        rows_rev = [r for r in csv.DictReader(fh)]
    labels = np.asarray(sorted(int(r["class_id"]) for r in rows_rev if int(r["in_unified_10shot"]) == 1), dtype=np.int64)
    for r in rows_rev:
        cnt[int(r["class_id"])] = int(r["hust_total"])
    order = sorted(labels.tolist(), key=lambda c: -cnt.get(c, 0))
    n_lb = len(order)
    for i, c in enumerate(order):
        bucket[c] = "Head" if i < n_lb / 3 else ("Medium" if i < 2 * n_lb / 3 else "Tail")
    lab_index = {int(c): i for i, c in enumerate(labels)}

    # ---------- A1 数据审计 ----------
    print("[A1] 数据审计 …", flush=True)
    audit: Dict[str, object] = {"n_images": int(len(y)), "n_classes": int(n_lb),
                               "classes": labels.tolist(), "sources": sorted(set(src.tolist()))}
    audit["y_source_present"] = bool("Y" in set(src.tolist()))
    assert not audit["y_source_present"], "Y 源混入！"

    per_fold = {}
    all_ok = True
    for held, info in folds_cache.items():
        qry = np.asarray(info["qry_idx"], dtype=np.int64)
        sup = np.asarray(info["sup"], dtype=np.int64)
        sup_cls = y[sup]
        cnt_sup = {int(c): int((sup_cls == c).sum()) for c in labels}
        gids_sup = set(gid[sup].tolist())
        gids_q = set(gid[qry].tolist())
        overlap = gids_sup & gids_q
        src_sup = sorted(set(src[sup].tolist()))
        per_fold[held] = {
            "n_query": int(len(qry)), "n_support": int(len(sup)),
            "support_classes": int(len(set(sup_cls.tolist()))),
            "min_shots": int(min(cnt_sup.values())), "max_shots": int(max(cnt_sup.values())),
            "support_sources": src_sup, "held_source_in_support": bool(held in src_sup),
            "query_source_all_held": bool((src[qry] == held).all()),
            "group_overlap": int(len(overlap)),
            "query_groups": int(len(gids_q)), "support_groups": int(len(gids_sup)),
            "Y_in_support": int((src[sup] == "Y").sum()), "Y_in_query": int((src[qry] == "Y").sum()),
        }
        ok = (per_fold[held]["support_classes"] == n_lb and per_fold[held]["min_shots"] >= 5
              and len(overlap) == 0 and per_fold[held]["query_source_all_held"]
              and not per_fold[held]["held_source_in_support"]
              and per_fold[held]["Y_in_support"] == 0 and per_fold[held]["Y_in_query"] == 0)
        per_fold[held]["pass"] = bool(ok)
        all_ok &= ok
    audit["per_fold"] = per_fold
    audit["folds_all_pass"] = bool(all_ok)

    # 重复检查
    dup_pairs = defaultdict(int)
    for i in range(len(gid)):
        dup_pairs[gid[i]] += 1
    multi = {g: c for g, c in dup_pairs.items() if c > 1}
    audit["duplicate_groups"] = {"n_groups_multi_image": len(multi),
                                 "max_images_in_group": int(max(multi.values()) if multi else 1),
                                 "note": "同 group 多图为近重复，已用于防泄漏，不视为数据错误"}
    audit["query_source_counts"] = {s: int((src == s).sum()) for s in sorted(set(src.tolist()))}
    audit["seeds_in_cache"] = "unknown（folds_5shot_cache.json 未记录 seed，按冻结支持集原样使用）"
    audit["sha256"] = {"cache": sha256_file(Path(args.cache)),
                       "folds_5shot_cache": sha256_file(Path(args.folds)),
                       "review_csv": sha256_file(Path(args.review))}
    # 清单 SHA（解压态）
    if Path(args.manifest).is_file():
        raw = gzip.open(args.manifest, "rb").read()
        audit["sha256"]["crosscarrier_v1_manifest_uncompressed"] = hashlib.sha256(raw).hexdigest()

    # ---------- 复算 C3（冻结 5-shot 支持集）----------
    print("[A1] 复算 C3 …", flush=True)
    preds = {}
    for held, info in folds_cache.items():
        qry = np.asarray(info["qry_idx"], dtype=np.int64)
        sup = np.asarray(info["sup"], dtype=np.int64)
        ys = np.asarray([lab_index[int(c)] for c in y[sup]])
        lp = LinearProbe().fit(z[sup].astype(np.float64), ys, n_lb)
        lg = lp.predict_logits(z[qry].astype(np.float64))
        p = softmax(lg)
        preds[held] = {"qry": qry, "p": p, "pred": labels[p.argmax(1)], "y": y[qry]}

    # ---------- A2 Top-K 召回 ----------
    print("[A2] Top-K 召回 …", flush=True)
    Ks = (1, 3, 5, 10, 20)
    def recall_block(qry: np.ndarray, p: np.ndarray, yy: np.ndarray) -> Dict[str, float]:
        order_p = np.argsort(-p, axis=1)
        rank = np.array([np.where(order_p[i] == lab_index[int(yy[i])])[0][0] if int(yy[i]) in lab_index else 10**6
                         for i in range(len(yy))])
        return {f"top{k}": round(float((rank < k).mean()), 6) for k in Ks}

    topk = {"overall": {}, "per_fold": {}, "per_source": {}, "per_bucket": {}, "macro_by_fold": {}}
    all_q, all_p, all_y = [], [], []
    for held, blk in preds.items():
        all_q.append(blk["qry"]); all_p.append(blk["p"]); all_y.append(blk["y"])
        topk["per_fold"][held] = recall_block(blk["qry"], blk["p"], blk["y"])
    P = np.concatenate(all_p); Y = np.concatenate(all_y); Q = np.concatenate(all_q)
    topk["overall"] = recall_block(Q, P, Y)
    for s in sorted(set(src[Q].tolist())):
        m = src[Q] == s
        topk["per_source"][s] = recall_block(Q[m], P[m], Y[m])
    for b in ("Head", "Medium", "Tail"):
        m = np.asarray([bucket.get(int(v)) == b for v in Y])
        topk["per_bucket"][b] = recall_block(Q[m], P[m], Y[m])
    # 每折各类 recall 的 macro 平均
    for k in Ks:
        vals = [topk["per_fold"][h][f"top{k}"] for h in preds]
        topk["macro_by_fold"][f"top{k}"] = round(float(np.mean(vals)), 6)

    # ---------- A3 Oracle 上限 ----------
    print("[A3] Oracle 上限 …", flush=True)
    def oracle_block(qry, p, yy, K: int, mask: np.ndarray | None = None) -> Dict[str, float]:
        if mask is None:
            mask = np.ones(len(yy), dtype=bool)
        p_m, y_m = p[mask], yy[mask]
        order_p = np.argsort(-p_m, axis=1)[:, :K]
        cand = labels[order_p]
        hit = (cand == y_m[:, None])
        # Oracle：候选内含真类则判对，否则保持 top-1
        pred_or = np.where(hit.any(1), y_m, labels[p_m.argmax(1)])
        return {"n": int(mask.sum()), "top1": round(float((pred_or == y_m).mean()), 6),
                "macro_f1": round(macro_f1(pred_or, y_m, labels), 6),
                "top1_base": round(float((labels[p_m.argmax(1)] == y_m).mean()), 6),
                "macro_f1_base": round(macro_f1(labels[p_m.argmax(1)], y_m, labels), 6)}

    # 置信度（margin = p1 - p2）
    srt = np.sort(P, axis=1)[:, ::-1]
    margin = srt[:, 0] - srt[:, 1]
    oracle = {"C3": oracle_block(Q, P, Y, 1), "top5_oracle": oracle_block(Q, P, Y, 5),
              "top10_oracle": oracle_block(Q, P, Y, 10), "top20_oracle": oracle_block(Q, P, Y, 20)}

    # 低置信度子集：按预注册路由比例取 margin 最低的 q 分位
    routes = [float(x) for x in args.routes.split(",")]
    cov = {}
    for q in routes:
        thr = float(np.quantile(margin, q))
        m = margin <= thr
        cov[f"route_{int(q*100)}pct"] = {
            "threshold_margin": round(thr, 6), "n_samples": int(m.sum()),
            "share": round(float(m.mean()), 6),
            "error_coverage": round(float((labels[P.argmax(1)][m] != Y[m]).sum() / max(1, (labels[P.argmax(1)] != Y).sum())), 6),
            "top5_recall_in_subset": round(float(np.mean([lab_index[int(Y[i])] in np.argsort(-P[i])[:5] for i in np.flatnonzero(m)])), 6),
            "oracle5_in_subset": oracle_block(Q, P, Y, 5, m),
            "oracle10_in_subset": oracle_block(Q, P, Y, 10, m),
            "oracle5_global_gain_pp": round((oracle_block(Q, P, Y, 5, m)["macro_f1"] - oracle["C3"]["macro_f1"]) * 100, 4),
        }
    # 低置信度子集 oracle 对全局 Macro-F1 的真实贡献（只在子集上替换）
    def global_gain(q: float, K: int) -> Dict[str, float]:
        thr = float(np.quantile(margin, q))
        m = margin <= thr
        pred_new = labels[P.argmax(1)].copy()
        order_p = np.argsort(-P[m], axis=1)[:, :K]
        cand = labels[order_p]
        yy = Y[m]
        hit = (cand == yy[:, None])
        pred_new[m] = np.where(hit.any(1), yy, pred_new[m])
        return {"macro_f1": round(macro_f1(pred_new, Y, labels), 6),
                "delta_pp": round((macro_f1(pred_new, Y, labels) - oracle["C3"]["macro_f1"]) * 100, 4),
                "top1": round(float((pred_new == Y).mean()), 6)}

    for q in routes:
        cov[f"route_{int(q*100)}pct"]["global_oracle5"] = global_gain(q, 5)
        cov[f"route_{int(q*100)}pct"]["global_oracle10"] = global_gain(q, 10)

    gate = {
        "C3_macro_f1": oracle["C3"]["macro_f1"], "C3_top1": oracle["C3"]["top1"],
        "best_oracle5_global_delta_pp": max(v["global_oracle5"]["delta_pp"] for v in cov.values()),
        "best_oracle10_global_delta_pp": max(v["global_oracle10"]["delta_pp"] for v in cov.values()),
        "threshold_pp": 2.0,
    }
    gate["pass_x3_0"] = bool(max(gate["best_oracle5_global_delta_pp"], gate["best_oracle10_global_delta_pp"]) >= 2.0)

    # ---------- 写出 ----------
    (out / "audit" / "data_contract.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "audit" / "fold_manifest.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fold", "n_query", "n_support", "support_classes", "min_shots", "group_overlap",
                    "query_source_all_held", "Y_in_support", "Y_in_query", "pass"])
        for h, v in per_fold.items():
            w.writerow([h, v["n_query"], v["n_support"], v["support_classes"], v["min_shots"],
                        v["group_overlap"], v["query_source_all_held"], v["Y_in_support"],
                        v["Y_in_query"], v["pass"]])
    (out / "audit" / "sha256_manifest.txt").write_text(
        "\n".join(f"{k}  {v}" for k, v in audit["sha256"].items()) + "\n", encoding="utf-8")
    (out / "metrics" / "topk_recall.json").write_text(json.dumps(topk, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "metrics" / "oracle_upper_bound.json").write_text(json.dumps(oracle, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "metrics" / "confidence_coverage.json").write_text(json.dumps(cov, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "metrics" / "gate_x3_0.json").write_text(json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8")

    # 原始预测数组（可复算所有指标）
    raw = {"qry_idx": Q, "pred": labels[P.argmax(1)], "y": Y, "p": P.astype(np.float32),
           "margin": margin.astype(np.float32), "source": src[Q], "group_id": gid[Q]}
    np.savez_compressed(out / "pilot" / "predictions_C3.npz", **raw)
    with (out / "pilot" / "predictions_C3.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["qry_idx", "y", "pred", "margin", "source", "group_id", "p_top1", "p_top2", "rank_of_true"])
        order_p = np.argsort(-P, axis=1)
        for i in range(len(Y)):
            rank = int(np.where(order_p[i] == lab_index[int(Y[i])])[0][0]) if int(Y[i]) in lab_index else -1
            w.writerow([int(Q[i]), int(Y[i]), int(labels[P[i].argmax()]), round(float(margin[i]), 6),
                        src[Q[i]], gid[Q[i]], round(float(srt[i, 0]), 6), round(float(srt[i, 1]), 6), rank])

    print(json.dumps({"audit_pass": all_ok, "C3": oracle["C3"], "top5_oracle": oracle["top5_oracle"],
                      "top10_oracle": oracle["top10_oracle"], "gate": gate}, ensure_ascii=False, indent=2))
    print("GATE_X3_0", "PASS" if gate["pass_x3_0"] else "FAIL")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
