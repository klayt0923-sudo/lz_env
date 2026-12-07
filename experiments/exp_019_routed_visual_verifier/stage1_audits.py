"""Stage 1 其余交付：类清单细节 + 指标恒等式 + M0 参数量与排列等变单测（CPU only）。"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

R = Path("/home/lhdx/data/LZ/repo")
OUT = Path("/home/lhdx/r08/exp019a")
OUT.mkdir(parents=True, exist_ok=True)
SOURCES = ["X", "G", "H", "L"]


def main() -> int:
    D = np.load(R / "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz", allow_pickle=True)
    y = D["y"].astype(np.int64)
    src = np.asarray([str(s) for s in D["source"]])
    char = np.asarray([str(c) for c in D["char"]]) if "char" in D else None
    folds = json.loads((R / "experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json").read_text())
    c3 = np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
    labels = c3["labels"].astype(np.int64)
    cv = np.load(Path("/home/lhdx/r08/experiments/exp_018_routed_lora/cva1_margin.npz"), allow_pickle=True)

    # ---------- 类清单 ----------
    cls_src = defaultdict(lambda: defaultdict(list))
    for fname, info in folds.items():
        for i in np.asarray(info["sup"], dtype=np.int64):
            cls_src[int(y[i])][src[i]].append(int(i))

    detail = []
    for s_out in SOURCES:
        dev = [s for s in SOURCES if s != s_out]
        for s_in in dev:
            tr = [s for s in dev if s != s_in]
            miss1, miss5 = [], []
            for c in labels.tolist():
                n_avail = sum(len(cls_src[int(c)].get(s, [])) for s in tr)
                rec = {"class": int(c), "n_avail": int(n_avail),
                       "by_carrier": {s: len(cls_src[int(c)].get(s, [])) for s in SOURCES}}
                if n_avail == 0:
                    miss1.append(rec)
                if n_avail < 5:
                    miss5.append(rec)
            detail.append({"outer": s_out, "inner_val": s_in, "train_sources": tr,
                           "classes_missing_any": miss1, "classes_missing_5shot": miss5})

    worst = min(detail, key=lambda d: len(d["classes_missing_5shot"]) and -len(d["classes_missing_5shot"]))
    summary = {
        "gate": "STOP",
        "reason": "内层每轮仅剩 2 个训练来源时，部分类别无法构建合法 5-shot 支撑集",
        "rounds": [{"outer": d["outer"], "inner_val": d["inner_val"], "train_sources": d["train_sources"],
                    "n_missing_any": len(d["classes_missing_any"]),
                    "n_missing_5shot": len(d["classes_missing_5shot"]),
                    "missing_any_classes": [m["class"] for m in d["classes_missing_any"]],
                    "missing_5shot_first10": d["classes_missing_5shot"][:10]}
                   for d in detail],
        "worst_round": {"outer": worst["outer"], "inner_val": worst["inner_val"],
                        "train_sources": worst["train_sources"],
                        "n_missing_5shot": len(worst["classes_missing_5shot"])},
        "resolution_options": [
            {"id": "O1", "desc": "把 5-shot 支撑集视为冻结资产（exp_008 协议），内层不重建支撑，只重训 A1 打分器与验证器",
             "leak": "支撑图中可能含内层验证来源的图，但支撑集是评测定义的一部分、不参与拟合",
             "status": "建议采纳，需 GPT/Gemini 确认"},
            {"id": "O2", "desc": "支撑可用不足 5 张的类改用该轮可用的 ≥1 张（有放回补齐）",
             "leak": "改变 5-shot 定义，与历史 CV-A1 不可比",
             "status": "需同时报告 Protocol-matched 与 Historical 两套数字"},
            {"id": "O3", "desc": "内层不做 Source-LOCO，改用 group-based 3 折（按 group 切，不按来源切）",
             "leak": "失去跨载体不变性检验，违背 LOCO 初衷",
             "status": "不推荐"},
        ],
    }
    (OUT / "class_support_detail.json").write_text(
        json.dumps({"summary": summary, "detail": detail}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ---------- 指标恒等式检查 ----------
    pred, yv = cv["pred"].astype(np.int64), cv["y"].astype(np.int64)
    top5 = cv["top5"]
    n = len(yv)
    # 用 Historial CV-A1 自我对照（final == cv）→ 恒等式应给出 Rescue=Damage=0
    a1_ok = pred == yv
    fin_ok = a1_ok.copy()
    Preserved = int((a1_ok & fin_ok).sum())
    Damage = int((a1_ok & ~fin_ok).sum())
    Rescue = int((~a1_ok & fin_ok).sum())
    Missed = int((~a1_ok & ~fin_ok).sum())
    in_pool = np.array([yv[i] in set(top5[i].tolist()) for i in range(n)])
    missed_not_in_pool = int(((~a1_ok) & (~fin_ok) & (~in_pool)).sum())
    missed_in_pool = int(((~a1_ok) & (~fin_ok) & in_pool).sum())
    identity = {
        "n": n,
        "cells": {"Preserved": Preserved, "Damage": Damage, "Rescue": Rescue, "Missed": Missed},
        "sum_equals_n": bool(Preserved + Damage + Rescue + Missed == n),
        "delta_top1_formula": round((Rescue - Damage) / n * 100, 6),
        "delta_top1_actual": round(float(fin_ok.mean() - a1_ok.mean()) * 100, 6),
        "identity_holds": bool(abs((Rescue - Damage) / n - (fin_ok.mean() - a1_ok.mean())) < 1e-12),
        "missed_split": {"not_in_candidate_pool": missed_not_in_pool,
                         "in_pool_but_not_rescued": missed_in_pool},
        "recoverable": int(((~a1_ok) & in_pool).sum()),
        "unrecoverable": int(((~a1_ok) & ~in_pool).sum()),
        "recoverable_rate_of_errors": round(float(((~a1_ok) & in_pool).sum() / (~a1_ok).sum()), 6),
        "top1_acc": round(float(a1_ok.mean()), 6),
        "oracle_top1_if_all_recoverable": round(float((a1_ok.sum() + ((~a1_ok) & in_pool).sum()) / n), 6),
    }
    # 与规格中声明值核对
    identity["spec_claims"] = {"errors": 1872, "recoverable": 821, "rate": 0.4386, "oracle": 0.8874}
    identity["matches_spec"] = bool(
        (~a1_ok).sum() == 1872 and ((~a1_ok) & in_pool).sum() == 821
        and abs(identity["oracle_top1_if_all_recoverable"] - 0.8874) < 1e-4)
    (OUT / "metric_identity_check.json").write_text(json.dumps(identity, ensure_ascii=False, indent=2) + "\n",
                                                    encoding="utf-8")

    # ---------- M0 参数量 + 排列等变单测（CPU） ----------
    import torch
    import torch.nn as nn

    class M0(nn.Module):
        def __init__(self, d_feat=11, d=64, layers=2, heads=4, drop=0.3):
            super().__init__()
            self.proj = nn.Linear(d_feat, d)
            enc = nn.TransformerEncoderLayer(d_model=d, nhead=heads, dim_feedforward=2 * d,
                                             dropout=drop, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(enc, num_layers=layers)
            self.res = nn.Linear(d, 1)
            nn.init.zeros_(self.res.weight)
            nn.init.zeros_(self.res.bias)

        def forward(self, x):
            return self.res(self.enc(self.proj(x))).squeeze(-1)

    torch.manual_seed(0)
    m0 = M0()
    n_params = sum(p.numel() for p in m0.parameters())
    n_train = sum(p.numel() for p in m0.parameters() if p.requires_grad)

    m0.eval()                      # 关掉 dropout，否则等变测试被随机性污染
    B, C, F = 8, 5, 11
    x = torch.randn(B, C, F)
    base = torch.randn(B, C)
    m0.eval()
    with torch.no_grad():
        ds = m0(x)
    # 零初始化 ⇒ Δs 恒为 0
    zero_at_init = bool(torch.allclose(ds, torch.zeros_like(ds), atol=0, rtol=0))

    # 排列等变：任意重排候选槽位后，映射回原 ID 的 Δs 必须一致
    perms = [torch.randperm(C) for _ in range(6)]
    max_diff = 0.0
    # 先打乱权重，保证 Δs 非零
    with torch.no_grad():
        for p in m0.res.parameters():
            p.add_(torch.randn_like(p) * 0.3)
    with torch.no_grad():
        ds = m0(x)
        for perm in perms:
            xp = x[:, perm, :]
            dsp = m0(xp)
            inv = torch.argsort(perm)
            dsp_back = dsp[:, inv]
            max_diff = max(max_diff, float((dsp_back - ds).abs().max()))
    # 逐候选独立打分对照（w/o cross）
    equiv = {
        "parameter_count_exact": int(n_params),
        "trainable_parameter_count": int(n_train),
        "delta_s_zero_at_init": zero_at_init,
        "permutation_equivariance_max_abs_diff": max_diff,
        "tolerance": 1e-5,
        "passes": bool(max_diff < 1e-5),
        "n_permutations_tested": len(perms),
        "note": "无位置编码 ⇒ 候选槽位可交换；零初始化残差头 ⇒ 初始时 Δs≡0，等价于 CV-A1",
    }
    (OUT / "m0_unit_test.json").write_text(json.dumps(equiv, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")

    print(json.dumps(summary["rounds"], ensure_ascii=False)[:600])
    print()
    print(json.dumps(identity, ensure_ascii=False, indent=2))
    print()
    print(json.dumps(equiv, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
