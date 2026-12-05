"""q25 审计的纯 CPU 试算（真实 OOF 预测，非封存区）。

用途：在无卡期用**真实** OOF 预测验证 `q25_audit` 的
      · 子集掩码（A = 预测错 ∧ 真类∈Top-5；B = 预测对）
      · 分位数与两类 SHA256
      · 子集隔离 `n_intersection == 0`

**重要口径说明**
    `c3_oof_predictions.npz` 里的 `pred` 是 **C3** 的 OOF 预测（exp_009b pilot 产物），
    不是 H1a/H1b 用的 **CV-A1**。因此本脚本的输出仅用于**验证审计机器可运行**，
    结果中显式标注 `dry_run_predictor="c3"`，**不得**作为 H1a/H1b 的 `q25_A/q25_B` 数值。
    真正的 CV-A1 `q25` 必须在 E11-1 前用对应内层 OOF 预测重算。

用法：
    python exp_017_agent/preflight/run_q25_cpu_audit.py \
        --npz /root/autodl-tmp/data/nonsealed/c3_oof_predictions.npz \
        --out /root/autodl-tmp/data/nonsealed/q25_cpu_audit.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parent))          # experiments/

from exp_017_agent.code import q25_audit  # noqa: E402


def top5_from_probs(p: np.ndarray) -> list[list[int]]:
    return [list(map(int, np.argsort(-row)[:5])) for row in p]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    d = np.load(args.npz, allow_pickle=True)
    p, y, pred, margin, qid, fold = d["p"], d["y"], d["pred"], d["margin"], d["qry_idx"], d["fold"]
    top5 = top5_from_probs(p)

    per_fold = {}
    for f in sorted(set(map(str, fold))):
        m = np.array([str(x) == f for x in fold])
        try:
            res = q25_audit.audit(
                query_ids=qid[m], margins=margin[m], a1_pred=pred[m], label=y[m],
                a1_top5=[top5[i] for i in np.where(m)[0]],
                source=f"c3_oof_fold_{f}", rounds=1, computed_at="dry-run",
            )
        except ValueError as exc:
            per_fold[f] = {"error": str(exc)}
            continue
        per_fold[f] = res

    overall = None
    try:
        overall = q25_audit.audit(
            query_ids=qid, margins=margin, a1_pred=pred, label=y, a1_top5=top5,
            source="c3_oof_all", rounds=1, computed_at="dry-run",
        )
    except ValueError as exc:
        overall = {"error": str(exc)}

    payload = {
        "status": "OK",
        "dry_run_predictor": "c3",
        "warning": "C3 OOF predictions, NOT CV-A1; machinery check only, not H1a/H1b values",
        "n_queries": int(len(y)),
        "n_classes": int(p.shape[1]),
        "per_fold": per_fold,
        "overall": overall,
        "all_pass": all(v.get("pass", False) for v in per_fold.values() if "error" not in v)
                    and overall.get("pass", False),
    }
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "n_queries": payload["n_queries"],
        "folds": {k: {"n_A": v.get("q25_A", {}).get("n_samples"),
                      "n_B": v.get("q25_B", {}).get("n_samples"),
                      "q25_A": v.get("q25_A", {}).get("value"),
                      "q25_B": v.get("q25_B", {}).get("value"),
                      "intersection": v.get("q25_disjoint_check", {}).get("n_intersection"),
                      "pass": v.get("pass")} for k, v in per_fold.items()},
        "all_pass": payload["all_pass"],
    }, ensure_ascii=False, indent=2))
    return 0 if payload["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
