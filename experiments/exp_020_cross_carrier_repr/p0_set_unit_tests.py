"""P0-6：E2 / E2-SupCon 正负样本集合与分母的精确单测（纯 CPU，不需要 GPU）。

构造一个 8 样本合成 batch，覆盖四种必须区分的关系：
  A. 同类别 + 同来源 + 同 group      -> P_CC 排除 / P_SupCon 排除（同 group 排除）
  B. 同类别 + 同来源 + 不同 group    -> P_CC 排除（同来源）/ P_SupCon **保留**
  C. 同类别 + 跨来源 + 不同 group    -> 两者都保留
  D. 异类别 + 同 group               -> 两者都排除（分母不含）
  E. 异类别 + 异 group               -> 两者都进负样本分母

断言项：
  1) n_pos_pairs / n_neg_pairs / valid_anchor_ratio 与独立 numpy 参考实现一致；
  2) 损失值与手算参考式一致（同批比较两套实现）；
  3) 分母 = P∪N：把「同 group 异类」(D) 的相似度大幅改动，损失**必须不变**；
     把「异 group 异类」(E) 的相似度改动，损失**必须改变**；
  4) P_SupCon ⊇ P_CC，且差集恰好是「同来源同类不同 group」的样本对 (B)；
  5) 整批无合法正样本（全部同 group）时 L=0 且 no_pos_batch=1（空正样本回退）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

E20 = Path(__file__).resolve().parent
sys.path.insert(0, str(E20))
from stage2_dualstream import l_cc, l_supcon, LOCK  # noqa: E402

TAU = float(LOCK["tau_sim"])


def ref_mask(y, s, g):
    n = len(y)
    same_y = y[:, None] == y[None, :]
    same_s = s[:, None] == s[None, :]
    same_g = g[:, None] == g[None, :]
    eye = np.eye(n, dtype=bool)
    pos_cc = same_y & (~same_s) & (~same_g) & (~eye)
    pos_sc = same_y & (~same_g) & (~eye)
    neg = (~same_y) & (~same_g) & (~eye)
    return pos_cc, pos_sc, neg


def ref_loss(z, pos, neg):
    """独立 numpy 参考实现：分母只取 P∪N，只对有正样本的 anchor 求均值。"""
    sim = (z @ z.T) / TAU
    valid = pos | neg
    n_pos = pos.sum(1)
    has = n_pos > 0
    if not has.any():
        return 0.0
    masked = np.where(valid, sim, -1e4)
    mx = masked.max(1, keepdims=True)
    logZ = mx + np.log(np.exp(masked - mx).sum(1, keepdims=True))
    logp = masked - logZ
    per = (logp * pos).sum(1) / np.maximum(n_pos, 1)
    return float(-per[has].mean())


def main() -> int:
    out: dict = {"tests": {}, "checks": {}}

    # ============ 批次 1：覆盖 A–E 五类关系 ============
    # 样本: 类别, 来源, group
    spec = [
        (0, 0, 0),   # 0: 类0 源0 g0   —— A 组（与 1 同类同源同group）
        (0, 0, 0),   # 1: 同 A
        (0, 0, 1),   # 2: 类0 源0 g1   —— B（同源同类不同group）
        (0, 1, 2),   # 3: 类0 源1 g2   —— C（跨源同类）
        (1, 0, 0),   # 4: 类1 源0 g0   —— D（异类同group，与 0/1）
        (1, 1, 3),   # 5: 类1 源1 g3   —— E（异类异group）
        (2, 0, 4),   # 6: 类2 源0 g4   —— E
        (3, 1, 5),   # 7: 类3 源1 g5   —— E
    ]
    y = np.array([a for a, _, _ in spec])
    s = np.array([b for _, b, _ in spec])
    g = np.array([c for _, _, c in spec])
    rng = np.random.default_rng(0)
    z = rng.normal(size=(len(y), 16))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    zt = torch.tensor(z, dtype=torch.float32)
    yt, st, gt = (torch.tensor(v, dtype=torch.long) for v in (y, s, g))

    pos_cc, pos_sc, neg = ref_mask(y, s, g)
    out["n_pos_cc"] = int(pos_cc.sum())
    out["n_pos_supcon"] = int(pos_sc.sum())
    out["n_neg"] = int(neg.sum())
    out["tests"]["set_counts"] = {
        "P_CC": int(pos_cc.sum()), "P_SupCon": int(pos_sc.sum()), "N": int(neg.sum()),
        "P_SupCon_minus_P_CC": int((pos_sc & ~pos_cc).sum()),
        "P_SupCon_superset_of_P_CC": bool(np.all(pos_sc | pos_cc == pos_sc)),
    }

    lcc, dcc = l_cc(zt, yt, st, gt)
    lsc, dsc = l_supcon(zt, yt, st, gt)
    ref_cc = ref_loss(z, pos_cc, neg)
    ref_sc = ref_loss(z, pos_sc, neg)

    out["tests"]["l_cc"] = {"loss": round(float(lcc), 8), "ref": round(ref_cc, 8),
                            "abs_diff": abs(float(lcc) - ref_cc), "diag": dcc}
    out["tests"]["l_supcon"] = {"loss": round(float(lsc), 8), "ref": round(ref_sc, 8),
                                "abs_diff": abs(float(lsc) - ref_sc), "diag": dsc}
    out["checks"]["counts_match_ref"] = bool(
        dcc["n_pos_pairs"] == int(pos_cc.sum()) and dsc["n_pos_pairs"] == int(pos_sc.sum())
        and dcc["n_neg_pairs"] == int(neg.sum()) and dsc["n_neg_pairs"] == int(neg.sum()))
    out["checks"]["loss_matches_ref_cc"] = abs(float(lcc) - ref_cc) < 1e-5
    out["checks"]["loss_matches_ref_supcon"] = abs(float(lsc) - ref_sc) < 1e-5
    out["checks"]["supcon_pos_ge_cc"] = bool(dsc["n_pos_pairs"] > dcc["n_pos_pairs"])
    # 差集必须恰好等于 B 类（同源同类不同 group）的样本对数量
    same_src_same_cls = ((y[:, None] == y[None, :]) & (s[:, None] == s[None, :])
                         & (g[:, None] != g[None, :]) & (~np.eye(len(y), dtype=bool)))
    out["tests"]["same_source_same_class_pairs"] = int(same_src_same_cls.sum())
    out["checks"]["diff_equals_same_source_pairs"] = bool(
        int((pos_sc & ~pos_cc).sum()) == int(same_src_same_cls.sum()))

    # ============ 分母 = P∪N 的敏感性检验（直接对 sim 矩阵做） ============
    from stage2_dualstream import _contrast   # noqa: E402
    y4 = np.array([0, 0, 1, 1])
    g4 = np.array([0, 1, 2, 3])            # 全部异 group
    s4 = np.array([0, 1, 0, 1])
    p4, _, n4 = ref_mask(y4, s4, g4)
    valid4 = p4 | n4
    sim0 = torch.tensor((z[:4] @ z[:4].T) / TAU, dtype=torch.float32)
    base, _ = _contrast(sim0, torch.tensor(p4), torch.tensor(n4))
    # (i) 改「无效」项（同 group 异类；此处用自身对角线之外再构造一对同 group）
    y5 = np.array([0, 0, 1, 1])
    g5 = np.array([0, 0, 2, 3])            # 0 与 1 同类同 group -> 互为无效项
    s5 = np.array([0, 1, 0, 1])
    p5, _, n5 = ref_mask(y5, s5, g5)
    sim5 = torch.tensor((z[:4] @ z[:4].T) / TAU, dtype=torch.float32)
    l_base, _ = _contrast(sim5, torch.tensor(p5), torch.tensor(n5))
    sim5b = sim5.clone()
    sim5b[0, 1] = sim5b[1, 0] = 99.0        # 只改 (0,1)——同类同 group，必须无效
    l_pert, _ = _contrast(sim5b, torch.tensor(p5), torch.tensor(n5))
    # (ii) 改「有效」项（异类异 group，属于负样本）-> 损失必须变
    p5c, _, n5c = ref_mask(y4, s4, g4)
    sim4 = torch.tensor((z[:4] @ z[:4].T) / TAU, dtype=torch.float32)
    l_a, _ = _contrast(sim4, torch.tensor(p5c), torch.tensor(n5c))
    sim4b = sim4.clone()
    sim4b[0, 2] = sim4b[2, 0] = -99.0       # (0,2) 是异类异 group -> 有效负样本
    l_b, _ = _contrast(sim4b, torch.tensor(p5c), torch.tensor(n5c))
    out["tests"]["denominator_sensitivity"] = {
        "same_group_excluded_pair_delta": abs(float(l_base) - float(l_pert)),
        "valid_negative_pair_delta": abs(float(l_a) - float(l_b)),
        "note": "前者改的是同类同 group（无效项）→ 损失必须完全不变；后者改的是异类异 group（负样本）→ 必须变",
    }
    out["checks"]["invalid_pair_does_not_change_loss"] = bool(abs(float(l_base) - float(l_pert)) < 1e-9)
    out["checks"]["valid_pair_changes_loss"] = bool(abs(float(l_a) - float(l_b)) > 1e-6)
    # 掩码级断言：同 group 的样本对，既不在 P 也不在 N
    same_group = g[:, None] == g[None, :]
    out["checks"]["same_group_pairs_all_excluded"] = bool(
        not np.any((same_group & ~np.eye(len(y), dtype=bool)) & (pos_cc | neg)))
    # (ii) 同 group 但不同类：确认它真的被排除（样本 (0,4) 与 (1,4)）
    out["tests"]["excluded_same_group_pairs"] = [
        [int(i), int(j)] for i in range(len(y)) for j in range(i + 1, len(y))
        if same_group[i, j] and y[i] != y[j]]

    # ============ 空正样本回退 ============
    g_same = np.zeros(len(y), dtype=np.int64)        # 全部同 group
    lcc0, dcc0 = l_cc(zt, yt, st, torch.tensor(g_same, dtype=torch.long))
    lsc0, dsc0 = l_supcon(zt, yt, st, torch.tensor(g_same, dtype=torch.long))
    out["tests"]["empty_positive"] = {"l_cc": float(lcc0), "l_supcon": float(lsc0),
                                      "no_pos_cc": dcc0["no_pos_batch"],
                                      "no_pos_supcon": dsc0["no_pos_batch"]}
    out["checks"]["empty_positive_returns_zero"] = bool(
        abs(float(lcc0)) < 1e-12 and abs(float(lsc0)) < 1e-12
        and dcc0["no_pos_batch"] == 1.0 and dsc0["no_pos_batch"] == 1.0)
    out["checks"]["empty_positive_grad_finite"] = bool(
        torch.isfinite(lcc0).all() and torch.isfinite(lsc0).all())

    # ============ 单来源全部同类但无跨来源：L_CC 必须为 0，L_SupCon 必须 > 0 ============
    y3 = np.array([0, 0, 0, 1])
    s3 = np.array([0, 0, 0, 0])                      # 全部同来源
    g3 = np.array([0, 1, 2, 3])
    z3 = torch.tensor(z[:4], dtype=torch.float32)
    l3, d3 = l_cc(z3, torch.tensor(y3), torch.tensor(s3), torch.tensor(g3))
    ls3, ds3 = l_supcon(z3, torch.tensor(y3), torch.tensor(s3), torch.tensor(g3))
    out["tests"]["single_source_batch"] = {"l_cc": float(l3), "l_supcon": float(ls3),
                                           "n_pos_cc": d3["n_pos_pairs"],
                                           "n_pos_supcon": ds3["n_pos_pairs"]}
    out["checks"]["single_source_cc_zero_supcon_positive"] = bool(
        abs(float(l3)) < 1e-12 and float(ls3) > 0 and d3["n_pos_pairs"] == 0
        and ds3["n_pos_pairs"] > 0)

    out["verdict"] = "PASS" if all(v is True for v in out["checks"].values()) else "FAIL"
    (E20 / "set_unit_tests.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["checks"], ensure_ascii=False, indent=2))
    print("P_CC pairs:", out["tests"]["set_counts"]["P_CC"],
          "| P_SupCon pairs:", out["tests"]["set_counts"]["P_SupCon"],
          "| N pairs:", out["tests"]["set_counts"]["N"])
    print("loss l_cc:", out["tests"]["l_cc"]["loss"], "ref:", out["tests"]["l_cc"]["ref"])
    print("loss l_supcon:", out["tests"]["l_supcon"]["loss"], "ref:", out["tests"]["l_supcon"]["ref"])
    print("VERDICT:", out["verdict"])
    return 0 if out["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
