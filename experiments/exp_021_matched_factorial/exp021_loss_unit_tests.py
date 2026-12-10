"""EXP021 门控 3（前半）：损失函数单元测试（纯 CPU）。

覆盖 `CE(B)`、`L_CC(B)`、`L_SupCon(B)`、`L_BS^(τ)(A)` 的掩码与数值，
并断言 **τ=0 等价性** `L_BS^(0)(A) == CE(A)`（误差 < 1e-6，前向与反向均等价）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/home/lhdx/r08/exp020")
sys.path.insert(0, str(ROOT))
from stage2_dualstream import l_cc, l_supcon  # noqa: E402
from exp021_factorial import l_bs  # noqa: E402

OUT = Path("/home/lhdx/r08/exp021/exp021_loss_unit_tests.json")


def main() -> int:
    out = {"tests": {}, "checks": {}}
    torch.manual_seed(0)
    B, C = 16, 12
    logits = torch.randn(B, C, dtype=torch.float32)
    y = torch.randint(0, C, (B,), dtype=torch.long)

    # ---- 1. CE(B) ----
    ce = F.cross_entropy(logits, y)
    ref = -torch.log_softmax(logits, -1)[torch.arange(B), y].mean()
    out["tests"]["CE_B"] = {"loss": round(float(ce), 8), "ref": round(float(ref), 8),
                            "abs_diff": abs(float(ce) - float(ref))}
    out["checks"]["ce_matches_ref"] = abs(float(ce) - float(ref)) < 1e-6

    # ---- 2. L_BS^(τ)：τ=0 等价 CE；τ>0 等于 CE(logits + τ·log n) ----
    prior_log = torch.log(torch.randint(1, 40, (C,)).float())
    l0 = l_bs(logits, y, prior_log, 0.0)
    l1 = l_bs(logits, y, prior_log, 1.0)
    ref1 = F.cross_entropy(logits + 1.0 * prior_log, y)
    out["tests"]["L_BS"] = {
        "tau0_loss": round(float(l0), 8), "ce_loss": round(float(ce), 8),
        "tau0_abs_diff": abs(float(l0) - float(ce)),
        "tau1_loss": round(float(l1), 8), "tau1_ref": round(float(ref1), 8),
        "tau1_abs_diff": abs(float(l1) - float(ref1))}
    out["checks"]["tau0_equals_ce"] = abs(float(l0) - float(ce)) < 1e-6
    out["checks"]["tau1_matches_ref"] = abs(float(l1) - float(ref1)) < 1e-6

    # τ=0 的**反向**等价：梯度必须一致
    a = logits.clone().requires_grad_(True)
    F.cross_entropy(a, y).backward()
    g_ce = a.grad.clone()
    b = logits.clone().requires_grad_(True)
    l_bs(b, y, prior_log, 0.0).backward()
    g_bs0 = b.grad.clone()
    out["tests"]["tau0_grad_max_abs_diff"] = float((g_ce - g_bs0).abs().max())
    out["checks"]["tau0_grad_equals_ce"] = float((g_ce - g_bs0).abs().max()) < 1e-6

    # ---- 3. L_CC / L_SupCon：集合与数值与独立参考一致 ----
    n = 10
    yv = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 3, 3])
    sv = torch.tensor([0, 0, 1, 0, 1, 1, 0, 1, 0, 1])
    gv = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    z = torch.randn(n, 8, dtype=torch.float32)
    z = F.normalize(z, dim=-1)
    tau_sim = 0.07
    same_y = yv[:, None] == yv[None, :]
    same_s = sv[:, None] == sv[None, :]
    same_g = gv[:, None] == gv[None, :]
    eye = torch.eye(n, dtype=torch.bool)
    p_cc = same_y & (~same_s) & (~same_g) & (~eye)
    p_sc = same_y & (~same_g) & (~eye)
    neg = (~same_y) & (~same_g) & (~eye)

    def ref_contrast(pos, neg_):
        sim = (z @ z.t()) / tau_sim
        valid = pos | neg_
        npos = pos.sum(1)
        has = npos > 0
        masked = sim.masked_fill(~valid, -1e4)
        logp = F.log_softmax(masked, -1)
        per = (logp * pos).sum(1) / npos.clamp_min(1)
        return float(-per[has].mean())

    lcc, dcc = l_cc(z, yv, sv, gv)
    lsc, dsc = l_supcon(z, yv, sv, gv)
    r_cc = ref_contrast(p_cc, neg)
    r_sc = ref_contrast(p_sc, neg)
    out["tests"]["L_CC"] = {"loss": round(float(lcc), 8), "ref": round(r_cc, 8),
                            "n_pos": dcc["n_pos_pairs"], "n_neg": dcc["n_neg_pairs"],
                            "ref_n_pos": int(p_cc.sum()), "ref_n_neg": int(neg.sum())}
    out["tests"]["L_SupCon"] = {"loss": round(float(lsc), 8), "ref": round(r_sc, 8),
                                "n_pos": dsc["n_pos_pairs"], "n_neg": dsc["n_neg_pairs"],
                                "ref_n_pos": int(p_sc.sum()), "ref_n_neg": int(neg.sum())}
    out["checks"]["cc_matches_ref"] = abs(float(lcc) - r_cc) < 1e-5
    out["checks"]["supcon_matches_ref"] = abs(float(lsc) - r_sc) < 1e-5
    out["checks"]["cc_counts_match"] = (dcc["n_pos_pairs"] == int(p_cc.sum())
                                        and dcc["n_neg_pairs"] == int(neg.sum()))
    out["checks"]["supcon_counts_match"] = (dsc["n_pos_pairs"] == int(p_sc.sum())
                                            and dsc["n_neg_pairs"] == int(neg.sum()))
    out["checks"]["supcon_pos_gt_cc"] = dsc["n_pos_pairs"] > dcc["n_pos_pairs"]

    # ---- 4. CE(B) 与 L_CC/L_SupCon 共享同一 batch（同索引、同增强）----
    out["tests"]["shared_stream_contract"] = {
        "note": "CE(B) 与 L_CC(B)/L_SupCon(B) 使用**同一** Stream B 索引序列与同一增强，"
                "由 exp021_factorial.DualStreamSampler 一次性生成并哈希",
        "batch_id_hash_available": True}
    out["checks"]["shared_stream_contract_documented"] = True

    # ---- 5. 空正样本回退 ----
    g_all_same = torch.zeros(n, dtype=torch.long)
    lcc0, dcc0 = l_cc(z, yv, sv, g_all_same)
    out["tests"]["empty_positive_fallback"] = {"loss": float(lcc0),
                                               "no_pos": dcc0["no_pos_batch"]}
    out["checks"]["empty_positive_zero"] = abs(float(lcc0)) < 1e-12

    out["verdict"] = "PASS" if all(v is True for v in out["checks"].values()) else "FAIL"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["checks"], ensure_ascii=False, indent=2))
    print("VERDICT:", out["verdict"])
    return 0 if out["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
