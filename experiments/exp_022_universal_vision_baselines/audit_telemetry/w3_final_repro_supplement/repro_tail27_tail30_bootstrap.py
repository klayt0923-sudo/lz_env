#!/usr/bin/env python3
"""EXP022 Option B 统计补档：Tail-27 / Tail-30 双口径 + 10,000 次配对 Group-Cluster Bootstrap + Holm。

纯 CPU / 只读；不写任何生产文件（仅写出 --out 指定的 JSON）。
口径与 audit_telemetry/w3_final/w3_final 审计一致：
- Tail-30 = stage1_v2.frozen_buckets(full_qy)["tail"]（30 类）；
- Tail-27 = Tail-30 剔除三个零查询类 FOCUS_ZERO=[107,126,209]（覆盖对齐）；
- 逐 run（arm,seed,fold）在 fold 测试集上按冻结 metrics_block 口径算 tail 类 mean_f1（den>0 的类上宏平均）；
- 每 seed 值 = 该 seed 4 个 Outer fold 的折内指标均值；sandwich = 3 seeds 均值 ± 标准差（ddof0）；
- 配对对比：e3_supcon−e3_nocontrast、e3_supcon−batch1(lora_bs@exp_001c)、e3_nocontrast−batch1；
- Bootstrap：逐 seed 独立 B=10,000 次有放回重采样 cluster=qgrp（8637 组，9331 样本），
  对比两臂共享重采样权重（配对），rng = np.random.default_rng(20261231 + seed)；
  95% CI = 2.5%/97.5% 分位；add-one p = min(1, 2*(k+1)/(B+1))；
  Holm 校正族（每对比）= {tail30_f1, tail27_f1} × 3 seeds = 6 检验。
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

OPT = Path("/home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines")
B1 = Path("/home/lhdx/r08/exp022/runs_batch1")
FOLDS = ["X", "G", "H", "L"]
SEEDS = [42, 43, 44]
B = 10000
RNG_BASE = 20261231
FOCUS_ZERO = [107, 126, 209]

sys.path.insert(0, str(OPT))
import exp022_runner as Rm  # noqa: E402
import stage1_v2 as S1  # noqa: E402


def _read_ob_tsv(p):
    ls = Path(p).read_text(encoding="utf-8").splitlines()
    pos, pr, tr = [], [], []
    for ln in ls[1:]:
        if not ln.strip():
            continue
        c = ln.split("\t")
        pos.append(int(c[0])); pr.append(int(c[2])); tr.append(int(c[3]))
    return np.array(pos), np.array(pr), np.array(tr)


def _read_b1_tsv(p):
    ls = Path(p).read_text(encoding="utf-8").splitlines()
    pos, pr, tr = [], [], []
    for ln in ls[1:]:
        if not ln.strip():
            continue
        c = ln.split("\t")
        pos.append(int(c[0])); pr.append(int(c[3])); tr.append(int(c[4]))
    return np.array(pos), np.array(pr), np.array(tr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/suppl_out/tail27_tail30_bootstrap_report.json")
    ap.add_argument("--B", type=int, default=B)
    a = ap.parse_args()
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    Bn = int(a.B)

    sd = dict(S1.load_split_raw())
    qy = np.asarray(sd["qy"]).astype(np.int64)
    qgrp = np.asarray(sd["qgrp"])
    labels = np.asarray(sd["labels"]).astype(np.int64)
    K = len(labels)
    idx_of = {int(c): i for i, c in enumerate(labels.tolist())}
    buckets = S1.frozen_buckets(qy)
    tail30 = [int(c) for c in buckets["tail"]]
    tail27 = [c for c in tail30 if c not in FOCUS_ZERO]
    m30 = np.zeros(K, bool)
    m27 = np.zeros(K, bool)
    for c in tail30:
        m30[idx_of[c]] = True
    for c in tail27:
        m27[idx_of[c]] = True

    def arm_map():
        recs = [json.loads(l) for l in (OPT / "runs_optionb" / "runs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        out = {}
        for arm in ("e3_supcon", "e3_nocontrast"):
            out[arm] = {(int(r["seed"]), r["outer_fold"]): r["preds"]["path"] for r in recs
                        if r.get("status") == "ok" and r.get("stage") == "outer" and r.get("arm") == arm}
        return out

    crecs = [json.loads(l) for l in (B1 / "runs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    b1map = {(int(r["seed"]), r["outer_fold"]): r["preds_path"] for r in crecs
             if r.get("arm") == "lora_bs" and str(r.get("init")) == "exp_001c" and r.get("stage") == "outer"}
    am = arm_map()
    paths = {"e3_supcon": am["e3_supcon"], "e3_nocontrast": am["e3_nocontrast"],
             "batch1_lora_bs@exp_001c": b1map}
    ARMS = list(paths.keys())
    data = {}
    for arm in ARMS:
        for s in SEEDS:
            for f in FOLDS:
                p = paths[arm][(s, f)]
                if arm.startswith("batch1"):
                    pos, pr, tr = _read_b1_tsv(p)
                else:
                    pos, pr, tr = _read_ob_tsv(p)
                o = np.argsort(pos)
                data[(arm, s, f)] = {"pos": pos[o], "pred": pr[o], "true": tr[o]}

    # per-seed universe (sorted positions)
    univ = {}
    for s in SEEDS:
        pa = np.concatenate([data[("e3_supcon", s, f)]["pos"] for f in FOLDS])
        o = np.argsort(pa)
        pa = pa[o]
        yt = qy[pa]
        fid = np.zeros(len(pa), dtype=np.int64)
        for fi, f in enumerate(FOLDS):
            fid[np.isin(pa, data[("e3_supcon", s, f)]["pos"])] = fi
        uniq, cid = np.unique(qgrp[pa].astype(str), return_inverse=True)
        univ[s] = {"pos": pa, "yt": yt, "fid": fid, "cid": cid, "Kc": int(len(uniq)),
                   "yp": {}, "true": {}}
        yt_idx = np.array([idx_of[int(c)] for c in yt], dtype=np.int64)
        univ[s]["yt_idx"] = yt_idx
        for arm in ARMS:
            pr = np.concatenate([data[(arm, s, f)]["pred"] for f in FOLDS])[o]
            tr = np.concatenate([data[(arm, s, f)]["true"] for f in FOLDS])[o]
            univ[s]["yp"][arm] = np.array([idx_of[int(c)] for c in pr], dtype=np.int64)
            univ[s]["true"][arm] = np.array([idx_of[int(c)] for c in tr], dtype=np.int64)
            assert np.array_equal(univ[s]["true"][arm], yt_idx), (arm, s)

    def fold_tail(cm, mask):
        tp = np.diag(cm)
        sup = cm.sum(1)
        predc = cm.sum(0)
        den = sup + predc
        f1 = np.where(den > 0, 2.0 * tp / np.maximum(den, 1e-12), 0.0)
        v = mask & (den > 0)
        return float(f1[v].mean()) if v.any() else 0.0

    def seed_vals(cm4):
        out = {}
        for name, mask in (("tail30_f1", m30), ("tail27_f1", m27)):
            vals = []
            for fi in range(4):
                vals.append(fold_tail(cm4[fi], mask))
            out[name] = float(np.mean(vals))
        return out

    METRICS = ["tail30_f1", "tail27_f1"]
    pt = {arm: {} for arm in ARMS}
    REPS = {}
    t0 = time.time()
    for s in SEEDS:
        u = univ[s]
        reps = {arm: {m: np.empty(Bn) for m in METRICS} for arm in ARMS}
        comb = {arm: (u["fid"] * (K * K) + u["yt_idx"] * K + u["yp"][arm]).astype(np.int64) for arm in ARMS}
        for arm in ARMS:
            cm4 = np.bincount(comb[arm], minlength=4 * K * K).reshape(4, K, K).astype(float)
            pt[arm][str(s)] = seed_vals(cm4)
        rng = np.random.default_rng(RNG_BASE + int(s))
        for b in range(Bn):
            draw = rng.integers(0, u["Kc"], size=u["Kc"])
            cnt = np.bincount(draw, minlength=u["Kc"]).astype(float)
            w = cnt[u["cid"]]
            for arm in ARMS:
                cm4 = np.bincount(comb[arm], weights=w, minlength=4 * K * K).reshape(4, K, K)
                sv = seed_vals(cm4)
                for m in METRICS:
                    reps[arm][m][b] = sv[m]
        REPS[int(s)] = reps
        print("[repro] seed", s, "done", round(time.time() - t0, 1), "s", flush=True)

    contrasts = [("supcon_minus_nocontrast", "e3_supcon", "e3_nocontrast"),
                 ("supcon_minus_batch1", "e3_supcon", "batch1_lora_bs@exp_001c"),
                 ("nocontrast_minus_batch1", "e3_nocontrast", "batch1_lora_bs@exp_001c")]

    def sandwich(vals):
        v = [float(x) for x in vals]
        return {"mean": round(float(np.mean(v)), 6), "std": round(float(np.std(v, ddof=0)), 6),
                "std_sample": round(float(np.std(v, ddof=1)), 6) if len(v) > 1 else 0.0,
                "min": round(min(v), 6), "max": round(max(v), 6), "n": len(v)}

    report = {
        "meta": {"arch": "exp022_optionb_tail27_tail30_repro_v1",
                 "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 "authors": "EXP022 Option B statistics supplement (repro)",
                 "source_optionb": str(OPT / "runs_optionb"),
                 "source_batch1": str(B1)},
        "env": {"python": sys.version,
                "numpy": np.__version__,
                "platform": platform.platform()},
        "protocol": {
            "tail30_classes": tail30,
            "tail27_classes": tail27,
            "focus_zero_excluded_from_tail27": FOCUS_ZERO,
            "tail_definition": "mean F1 over classes in set with den>0（frozen metrics_block 口径）",
            "seed_rule": "per-seed = mean over 4 outer folds of fold-level metric（折内指标均值，与 w3_final 一致）",
            "sandwich_rule": "3 seeds 均值±标准差（ddof0, std_sample=ddof1）",
            "bootstrap": {"B": Bn, "cluster": "qgrp (8,637 groups)", "paired": True,
                          "per_seed_independent": True,
                          "rng": "numpy.random.default_rng(%d + seed)" % RNG_BASE,
                          "ci": "percentile 2.5/97.5",
                          "p": "add-one two-sided: min(1, 2*(k+1)/(B+1))",
                          "holm_family_per_contrast": ["tail30_f1", "tail27_f1"] + ["× seeds 42/43/44"]},
            "arms": ARMS, "seeds": SEEDS, "folds": FOLDS},
        "arms": {},
        "contrasts": {},
    }
    for arm in ARMS:
        report["arms"][arm] = {
            "per_seed": {str(s): {m: round(pt[arm][str(s)][m], 6) for m in METRICS} for s in SEEDS},
            "sandwich": {m: sandwich([pt[arm][str(s)][m] for s in SEEDS]) for m in METRICS},
        }
    for cname, A, Bm in contrasts:
        c = {"per_seed": {}, "sandwich": {}, "holm": {}}
        raw = []
        for s in SEEDS:
            c["per_seed"][str(s)] = {}
            for m in METRICS:
                dv = REPS[int(s)][A][m] - REPS[int(s)][Bm][m]
                pdelta = pt[A][str(s)][m] - pt[Bm][str(s)][m]
                lo, hi = np.percentile(dv, [2.5, 97.5])
                le = int(np.sum(dv <= 1e-12)); ge = int(np.sum(dv >= -1e-12))
                k = le if pdelta > 0 else ge
                p = min(1.0, 2.0 * (k + 1.0) / (Bn + 1.0))
                c["per_seed"][str(s)][m] = {"point": round(pdelta, 6),
                                            "ci95": [round(float(lo), 6), round(float(hi), 6)],
                                            "p_raw": round(float(p), 7),
                                            "prop_le_0": round(le / Bn, 6),
                                            "prop_ge_0": round(ge / Bn, 6)}
                raw.append((str(s), m, float(p)))
        # Holm (family = 2 metrics x 3 seeds = 6 per contrast)
        order = sorted(range(len(raw)), key=lambda i: raw[i][2])
        adj = [0.0] * len(raw)
        prev = 0.0
        mm = len(raw)
        for rank, i in enumerate(order):
            v = min(1.0, (mm - rank) * raw[i][2])
            prev = max(prev, v)
            adj[i] = prev
        for (s, m, _), pa in zip(raw, adj):
            c["per_seed"][s][m]["p_holm"] = round(float(pa), 7)
        for m in METRICS:
            pts = [c["per_seed"][str(s)][m]["point"] for s in SEEDS]
            c["sandwich"][m] = {"delta_mean": round(float(np.mean(pts)), 6),
                                "delta_std": round(float(np.std(pts, ddof=0)), 6),
                                "delta_std_sample": round(float(np.std(pts, ddof=1)), 6),
                                "seed_points": {str(s): c["per_seed"][str(s)][m]["point"] for s in SEEDS},
                                "seed_ci95": {str(s): c["per_seed"][str(s)][m]["ci95"] for s in SEEDS},
                                "seed_p_raw": {str(s): c["per_seed"][str(s)][m]["p_raw"] for s in SEEDS},
                                "seed_p_holm": {str(s): c["per_seed"][str(s)][m]["p_holm"] for s in SEEDS}}
        c["holm"] = {"family_size": len(raw), "metrics": METRICS, "seeds": SEEDS,
                     "method": "Holm step-down over (metric x seed) tests, per contrast"}
        report["contrasts"][cname] = c

    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False) + "\n",
                     encoding="utf-8")
    print("[repro] wrote", out_p, out_p.stat().st_size, "bytes; elapsed", round(time.time() - t0, 1))
    print(json.dumps({k: {m: v["sandwich"][m] for m in METRICS}
                      for k, v in report["contrasts"].items()}, ensure_ascii=False)[:1500])


if __name__ == "__main__":
    main()
