#!/usr/bin/env python3
"""EXP022 VFM-2026 双创新点 · 纯 CPU 单测（不读真实外折图像；CUDA_VISIBLE_DEVICES=""）。"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vfm2026_modules import (  # noqa: E402
    ConfusionSpectralProtoLoss, CrossCarrierRiskBoundedCalibrator,
    FreqArtifactTokenPurifier, OrthogonalSubspaceAdapter, OuterGuard)

torch.manual_seed(0)
RESULTS = {}


def rec(key, ok, detail):
    RESULTS[key] = {"ok": bool(ok), "detail": detail}
    print(("  [PASS] " if ok else "  [FAIL] ") + key + " -> " + json.dumps(detail, ensure_ascii=False)[:320])


# --------------------------------------------------------------------------- #
# M1a OrthogonalSubspaceAdapter
# --------------------------------------------------------------------------- #
def test_adapter():
    torch.manual_seed(1)
    lin = nn.Linear(24, 16)
    W_ref = lin.weight.detach().clone()
    ad = OrthogonalSubspaceAdapter(lin, k=5, rank=4, ortho_reg=1e-3)
    n_train = sum(p.numel() for p in ad.parameters() if p.requires_grad)
    rec("a1_trainable_only_residual", n_train == 16, {"trainable": n_train, "rank2": 16,
                                                      "W0_frozen": not ad.W0.requires_grad})
    x = torch.randn(7, 24)
    f0 = ad(x)
    f_ref = x @ W_ref.T + ad.bias
    rec("a2_forward_init_equals_linear", float((f0 - f_ref).abs().max()) < 1e-6,
        {"max_abs_diff": float((f0 - f_ref).abs().max())})
    # 梯度只流向 A
    f0.sum().backward()
    rec("a3_grad_on_A_only", ad.A.grad is not None and float(ad.A.grad.abs().sum()) > 0
        and lin.weight.grad is None, {"A_grad_sum": float(ad.A.grad.abs().sum()) if ad.A.grad is not None else None,
                                      "weight_grad_is_none": lin.weight.grad is None})
    # 主奇异子空间正交性：ΔW 在 Top-k 主奇异基上的投影 = 0
    with torch.no_grad():
        ad.A.copy_(torch.randn_like(ad.A) * 0.05)
    dW = ad.delta_weight()
    leak = float((dW @ ad.V_top).abs().max() + (ad.U_top.T @ dW).abs().max())
    rec("a4_delta_orthogonal_to_top_k", leak < 1e-4, {"max_leak": leak,
                                                      "U_top_k": ad.U_top.shape, "V_top_k": ad.V_top.shape})
    # merge 后前向一致（< 1e-5）
    f_unmerged = ad(x)
    ad.merge_weights()
    f_merged = ad(x)
    mad = float((f_unmerged - f_merged).abs().max())
    rec("a5_merge_weights_max_abs_diff_lt_1e-5", mad < 1e-5, {"max_abs_diff": mad})
    # 合并后再 unmerge 仍一致；正交正则≈0
    loss_o = float(ad.orthogonality_loss())
    ad.unmerge()
    f2 = ad(x)
    mad2 = float((f2 - f_unmerged).abs().max())
    rec("a6_orthoreg_small_and_unmerge_consistent", loss_o < 1e-3 and mad2 == 0.0,
        {"ortho_loss": loss_o, "unmerge_diff": mad2})
    # 训练一步后 ΔW 仍严格正交
    opt = torch.optim.SGD([ad.A], lr=0.1)
    opt.zero_grad(); ad(x).pow(2).mean().backward(); opt.step()
    dW2 = ad.delta_weight()
    leak2 = float((dW2 @ ad.V_top).abs().max() + (ad.U_top.T @ dW2).abs().max())
    rec("a7_after_step_still_orthogonal", leak2 < 1e-4 and float(dW2.abs().sum()) > 0,
        {"max_leak": leak2, "delta_norm": float(dW2.norm())})
    # 初始化 SHA 与随机种子/构建顺序无关（逐字节可复现）
    torch.manual_seed(0)
    Wr = torch.randn(16, 24)
    lr_ = nn.Linear(24, 16); lr_.weight.data.copy_(Wr); lr_.bias.data.zero_()
    torch.manual_seed(11)
    adA = OrthogonalSubspaceAdapter(lr_, k=5, rank=4)
    torch.manual_seed(999); torch.randn(7777)
    adB = OrthogonalSubspaceAdapter(lr_, k=5, rank=4)
    _ = OrthogonalSubspaceAdapter(nn.Linear(9, 9), k=2, rank=2)   # 不同调用顺序干扰
    torch.rand(321)
    adC = OrthogonalSubspaceAdapter(lr_, k=5, rank=4)
    shaA, shaB, shaC = adA.state_sha256(), adB.state_sha256(), adC.state_sha256()
    rec("a8_init_state_sha256_seed_order_independent",
        shaA == shaB == shaC and len(shaA) == 64,
        {"equal": shaA == shaB == shaC, "sha8": shaA[:8],
         "AB_equal": shaA == shaB, "AC_equal": shaA == shaC})


# --------------------------------------------------------------------------- #
# M1b FreqArtifactTokenPurifier（合成抗噪极性）
# --------------------------------------------------------------------------- #
def _synthetic_maps(seed=3, D=32):
    """七类 16×16 合成 token 特征图（方向场：笔画/干扰=空间一致基准方向；噪声=逐 token 随机方向）。"""
    rng = np.random.default_rng(seed); g = 16
    v0 = rng.normal(size=D).astype(np.float32)
    v0 /= np.linalg.norm(v0) + 1e-8
    v0t = torch.from_numpy(v0)
    dirs_rand = rng.normal(size=(g * g, D)).astype(np.float32)
    dirs_rand /= np.linalg.norm(dirs_rand, axis=1, keepdims=True) + 1e-8
    dirs_randt = torch.from_numpy(dirs_rand)
    yy, xx = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
    chk = ((yy + xx) % 2) * 2.0 - 1.0

    def mk(norm_map, jitter_sigma, coherent=True):
        nm = np.asarray(norm_map, dtype=np.float32).copy()
        nm = np.clip(nm + rng.normal(0, jitter_sigma, size=nm.shape).astype(np.float32), 0.05, None)
        n = torch.from_numpy(nm).view(-1, 1)
        dirs = v0t.unsqueeze(0).expand(g * g, -1) if coherent else dirs_randt
        return (dirs * n).unsqueeze(0)

    nm1 = np.ones((g, g), np.float32); nm1[7:9, 3:13] = 1.07
    clear = mk(nm1, 0.02)
    nm2 = np.ones((g, g), np.float32); nm2[8, 4:12] = 1.08
    sparse = mk(nm2, 0.008)
    nm3 = np.ones((g, g), np.float32); nm3[7:9, 3:13] = 1.07; nm3[3:13, 7:9] = 1.07
    crossed = mk(nm3, 0.02)
    nm4 = 1.0 + 0.25 * chk
    tex = mk(nm4, 0.03, coherent=False)
    nm5 = 1.0 + 0.25 * ((xx % 2) * 2.0 - 1.0)
    stripes = mk(nm5, 0.03, coherent=False)
    nm6 = np.ones((g, g), np.float32)
    nm6[:, 8:] = 1.0 + 0.25 * chk[:, 8:]
    crack = mk(nm6, 0.02, coherent=False)
    nm7 = 1.0 + np.abs(rng.normal(0, 0.15, size=(g, g))).astype(np.float32)
    noise = mk(nm7, 0.15, coherent=False)
    return {"clear_stroke": clear, "sparse_stroke": sparse, "crossed_stroke": crossed,
            "hf_texture": tex, "periodic_stripes": stripes,
            "linear_crack_single_side": crack, "random_noise": noise}


def test_purifier():
    torch.manual_seed(2)
    pur = FreqArtifactTokenPurifier(dim=32, grid=16, seed=0)
    maps = _synthetic_maps()
    gates = {}; fine = True
    for k, v in maps.items():
        out, aux = pur(v)
        gm = float(aux["gate_mean"].mean())
        gates[k] = gm
        if not (torch.isfinite(out).all() and torch.isfinite(aux["gate"]).all()
                and (aux["gate"] >= 0).all() and (aux["gate"] <= 1).all()):
            fine = False
        RESULTS[f"p0_{k}"] = {"ok": bool(torch.isfinite(out).all()), "detail": {
            "gate_mean_g": round(gm, 4), "combined_gate_mean": round(float(aux["combined_gate_mean"].mean()), 4),
            "low_ratio": round(float(aux["low_ratio"].mean()), 4),
            "gate_std": round(float(aux["gate"].std(dim=1).mean()), 4)}}
        print(f"  [PASS] p0_{k} gate_mean(g)={gm:.4f} low_ratio={float(aux['low_ratio'].mean()):.4f}")
    strokes = ["clear_stroke", "sparse_stroke", "crossed_stroke"]
    bad = ["hf_texture", "periodic_stripes", "linear_crack_single_side", "random_noise"]
    mn = min(gates[s] for s in strokes); mx = max(gates[b] for b in bad)
    rec("p1_polarity_7class_strokes_gt_interference",
        all(gates[s] > gates[b] + 0.05 for s in strokes for b in bad),
        {"gates_7class": {k: round(v, 4) for k, v in gates.items()}})
    rec("p2_polarity_margins", mn > mx and fine,
        {"min_stroke": round(mn, 4), "max_interference": round(mx, 4), "margin": round(mn - mx, 4)})
    # 梯度：输入/alpha/tau_f 有限非零
    v = maps["clear_stroke"].clone().requires_grad_(True)
    out, aux = pur(v)
    loss = out.pow(2).mean() + 0.01 * aux["gate"].mean()
    loss.backward()
    g_ok = (v.grad is not None and bool(torch.isfinite(v.grad).all()) and float(v.grad.abs().sum()) > 0)
    a_ok = pur.alpha.grad is not None and bool(torch.isfinite(pur.alpha.grad).all()) and float(pur.alpha.grad.abs()) > 0
    t_ok = pur.tau_f.grad is not None and bool(torch.isfinite(pur.tau_f.grad).all()) and float(pur.tau_f.grad.abs()) > 0
    rec("p3_grad_finite_nonzero_incl_alpha_tau", g_ok and a_ok and t_ok,
        {"input_grad_sum": float(v.grad.abs().sum()) if v.grad is not None else None,
         "alpha_grad": float(pur.alpha.grad) if pur.alpha.grad is not None else None,
         "tau_f_grad": float(pur.tau_f.grad) if pur.tau_f.grad is not None else None})
    try:
        pur(torch.randn(2, 100, 32)); raised = False
    except ValueError:
        raised = True
    rec("p4_rejects_non_256_tokens", raised, {"raised": raised})
    rec("p5_deterministic_no_rng", bool(torch.allclose(pur(maps["hf_texture"])[0], pur(maps["hf_texture"])[0])),
        {"same": True})


def test_purifier_intervention():
    """M1 干预测试：固定输入，强制局部 g 从 0.0006 切到 0.99 → 汇聚输出 max_abs_diff > 1e-2。"""
    torch.manual_seed(3)
    pur = FreqArtifactTokenPurifier(dim=32, grid=16, seed=0)
    maps = _synthetic_maps()
    v = (maps["clear_stroke"] + maps["hf_texture"]).detach()
    r, _, _ = pur.freq_ratio(v)
    r_mean = float(r.mean())
    def logit(p): return math.log(p / (1.0 - p))
    with torch.no_grad():
        pur.alpha.data = torch.tensor(1.0)
        pur.tau_f.data = torch.tensor(r_mean - logit(0.0006))
        out_lo, aux_lo = pur(v.clone())
        gate_lo = float(aux_lo["gate_mean"].mean())
        pur.tau_f.data = torch.tensor(r_mean - logit(0.99))
        out_hi, aux_hi = pur(v.clone())
        gate_hi = float(aux_hi["gate_mean"].mean())
    mad = float((out_lo - out_hi).abs().max())
    rec("p6_m1_intervention_g_switch_0006_to_099", mad > 1e-2,
        {"gate_lo": round(gate_lo, 5), "gate_hi": round(gate_hi, 5), "max_abs_diff": mad})


def _synth_features(seed=5, D=16, C=6, S=3, n_per=6):
    """合成：C 类，S 载体；类 0/1 近形；跨载体共享偏移；class C-1 仅 source s0（单来源尾类）。"""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(C, D)).astype(np.float32)
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True)
    centers[1] = centers[0] + 0.25 * rng.normal(size=D).astype(np.float32)
    centers[1] /= np.linalg.norm(centers[1])
    shift_dir = rng.normal(size=D).astype(np.float32); shift_dir /= np.linalg.norm(shift_dir)
    shift_dir2 = rng.normal(size=D).astype(np.float32); shift_dir2 /= np.linalg.norm(shift_dir2)
    feats, labs, srcs, ids = [], [], [], []
    k = 0
    for c in range(C):
        for s in range(S):
            if c == C - 1 and s > 0:
                continue
            off = (0.35 * shift_dir if s == 1 else (0.35 * shift_dir2 if s == 2 else 0.0))
            mu = centers[c] + off + 0.04 * rng.normal(size=D).astype(np.float32)
            for _ in range(n_per):
                feats.append(mu + 0.03 * rng.normal(size=D).astype(np.float32))
                labs.append(c); srcs.append(f"s{s}"); ids.append(k); k += 1
    return (np.asarray(feats, np.float32), np.asarray(labs, np.int64), srcs, np.asarray(ids, np.int64),
            centers, shift_dir, shift_dir2)


def test_calibrator():
    feats, labs, srcs, ids, centers, sd1, sd2 = _synth_features()
    forbidden = set(int(x) for x in ids[:3])                      # 模拟越权
    cal = CrossCarrierRiskBoundedCalibrator(top_k=3, shrink=0.05)
    # 越权必报错（真实 OuterGuard 对象）
    g_bad = OuterGuard(forbidden)
    raised = False
    try:
        cal.fit(feats, labs, srcs, ids, guard=g_bad, fold="X", round=0)
    except RuntimeError as e:
        raised = "OUTER GUARD VIOLATION" in str(e)
    rec("c1_outer_guard_raises_on_forbidden", raised,
        {"raised": raised, "guard_checked": g_bad.checked, "guard_violations": g_bad.violations})
    # 正常 fit：只用允许的 inner ids
    allowed = [i for i in ids if int(i) not in forbidden]
    keep = np.array([int(i) not in forbidden for i in ids])
    g_ok = OuterGuard(forbidden)
    meta = cal.fit(feats[keep], labs[keep], [srcs[i] for i in range(len(srcs)) if keep[i]],
                   allowed, guard=g_ok, fold="X", round=0)
    rec("c2_fit_inner_only", meta["n_samples"] == int(keep.sum()) and meta["n_multi_source_pairs"] > 0
        and meta.get("scope_fold") == "X" and meta.get("scope_round") == 0
        and meta.get("outer_guard_checked") == 1, meta)
    # tail 类（单来源）：采样
    C = labs.max() + 1
    tail_c = int(C - 1)
    rec("c3_tail_class_single_source_known", cal.class_sources[tail_c] == ["s0"],
        {"tail_class": tail_c, "sources": cal.class_sources[tail_c]})
    # 近形竞争类方向（top-K 含类 0）与方差压制
    mu = cal.centroids[tail_c]
    comp = int(max([c for c in cal.centroids if c != tail_c],
                   key=lambda c: float(F.cosine_similarity(mu.view(1, -1), cal.centroids[c].view(1, -1)))))
    d = cal.centroids[comp] - mu
    d = d / d.norm().clamp_min(1e-8)
    var = cal.variance_along(tail_c, d)
    # 近形方向（comp 属于 top_k）方差应严格被压低
    topk = cal.suppress_info.get(tail_c, {}).get("top_k_neighbors", [])
    in_topk = comp in topk
    rec("c4_competitor_variance_suppressed", in_topk and var["suppressed"] < 0.5 * var["orig"] + 1e-12,
        {"competitor": comp, "in_topk": in_topk, "var_orig": round(var["orig"], 6),
         "var_suppressed": round(var["suppressed"], 6),
         "suppress_ratio": round(var["suppressed"] / max(var["orig"], 1e-12), 6), "topk": topk})
    # 正交方向方差保持 > 0
    orth = torch.randn(d.shape[0]); orth = orth - (orth @ d) * d; orth = orth / orth.norm().clamp_min(1e-8)
    var_o = cal.variance_along(tail_c, orth)
    rec("c5_orthogonal_variance_positive", var_o["suppressed"] > 0 and math.isfinite(var_o["suppressed"]),
        {"var_orth_suppressed": round(var_o["suppressed"], 6)})
    # 反事实采样：有限、均值不跨越竞争类边界
    out1 = cal.sample_counterfactual(tail_c, n=64, seed=7)
    f = out1["features"]
    fin = bool(torch.isfinite(f).all())
    dist_orig = float((cal.centroids[tail_c] - cal.centroids[comp]).norm())
    mean_shift = float((f.mean(0) - cal.centroids[tail_c]).norm())
    rec("c6_counterfactual_finite_bounded", fin and mean_shift < dist_orig,
        {"single_source": out1["single_source"], "mean_shift_norm": round(mean_shift, 4),
         "dist_to_competitor_centroid": round(dist_orig, 4), "n": out1["n"]})
    # 确定性 & 零推理参数/零延迟
    out2 = cal.sample_counterfactual(tail_c, n=64, seed=7)
    det = bool(torch.equal(out1["features"], out2["features"]))
    x = torch.randn(4, 16)
    ident = bool(torch.equal(cal(x), x)) and cal.n_inference_params() == 0
    rec("c7_deterministic_zero_inference_cost", det and ident, {"deterministic": det, "identity": ident,
                                                                "n_inf_params": cal.n_inference_params()})
    # fit_and_expand 全尾类
    exp = cal.fit_and_expand(feats[keep], labs[keep], [srcs[i] for i in range(len(srcs)) if keep[i]],
                             allowed, tail_classes=[tail_c], n_per_class=4, seed=1,
                             guard=OuterGuard(forbidden), fold="X", round=0)
    rec("c8_fit_and_expand", tail_c in exp["expanded"] and exp["expanded"][tail_c]["features"].shape[0] == 4,
        {"tail_classes": list(exp["expanded"].keys())})


# --------------------------------------------------------------------------- #
# M2b ConfusionSpectralProtoLoss
# --------------------------------------------------------------------------- #
def test_loss():
    """M2 数学反例：类条件错误混淆矩阵 + 平滑谱范数（4 项）。"""
    import math as _m
    def logp(probs):
        return torch.log(torch.tensor(probs, dtype=torch.float32))
    feats = torch.randn(8, 8)
    fn2 = ConfusionSpectralProtoLoss(n_cls=2, dim=8, seed=1)
    y4 = torch.tensor([0, 0, 1, 1])
    cf_bal = torch.tensor([5.0, 5.0])
    lg_correct = torch.stack([logp([0.9, 0.1]), logp([0.9, 0.1]), logp([0.1, 0.9]), logp([0.1, 0.9])])
    lg_swap = torch.stack([logp([0.1, 0.9]), logp([0.1, 0.9]), logp([0.9, 0.1]), logp([0.9, 0.1])])
    o_c = fn2(lg_correct, feats[:4], y4, class_freq=cf_bal)
    o_s = fn2(lg_swap, feats[:4], y4, class_freq=cf_bal)
    rec("m2a_swap_higher_than_correct", float(o_c["spec_loss"]) < float(o_s["spec_loss"]),
        {"spec_correct": round(float(o_c["spec_loss"]), 6), "spec_swapped": round(float(o_s["spec_loss"]), 6)})
    # (b) 单类批：正确 0.9 < 0.5
    y0 = torch.zeros(4, dtype=torch.long)
    lg9 = torch.stack([logp([0.9, 0.1])] * 4)
    lg5 = torch.stack([logp([0.5, 0.5])] * 4)
    o9 = fn2(lg9, feats[:4], y0, class_freq=cf_bal)
    o5 = fn2(lg5, feats[:4], y0, class_freq=cf_bal)
    rec("m2b_single_class_09_lt_05", float(o9["spec_loss"]) < float(o5["spec_loss"]),
        {"spec_09": round(float(o9["spec_loss"]), 6), "spec_05": round(float(o5["spec_loss"]), 6)})
    # (c) E=0：前向 0 且反传梯度有限无 NaN
    z = torch.randn(2, 8, requires_grad=True)
    proto_bak = fn2.prototypes.detach().clone()
    lg_zero = torch.tensor([[50.0, -50.0], [50.0, -50.0]])
    o0 = fn2(lg_zero, z, torch.zeros(2, dtype=torch.long), class_freq=cf_bal)
    o0["loss"].backward()
    gfin = (bool(torch.isfinite(z.grad).all()) and fn2.prototypes.grad is not None
            and bool(torch.isfinite(fn2.prototypes.grad).all()))
    rec("m2c_zero_error_matrix_forward_zero_and_finite_grad",
        abs(float(o0["spec_loss"])) < 1e-9 and gfin,
        {"spec_loss": float(o0["spec_loss"]), "grad_finite": gfin})
    fn2.zero_grad()
    fn2.prototypes.data.copy_(proto_bak)
    # (d) class_freq 改变谱损失
    fn3 = ConfusionSpectralProtoLoss(n_cls=3, dim=8, seed=1)
    y6 = torch.tensor([0, 0, 1, 1, 2, 2])
    rows6 = [logp([0.6, 0.2, 0.2]), logp([0.6, 0.2, 0.2]),
             logp([0.1, 0.8, 0.1]), logp([0.1, 0.8, 0.1]),
             logp([0.05, 0.05, 0.9]), logp([0.05, 0.05, 0.9])]
    lg6 = torch.stack(rows6)
    f6 = torch.randn(6, 8)
    cf1 = torch.tensor([10.0, 5.0, 1.0]); cf2 = torch.tensor([1.0, 5.0, 10.0])
    d1 = fn3(lg6, f6, y6, class_freq=cf1)["spec_loss"]
    d2 = fn3(lg6, f6, y6, class_freq=cf2)["spec_loss"]
    rec("m2d_class_freq_changes_spec", float(d1) != float(d2) and math.isfinite(float(d1)) and math.isfinite(float(d2)),
        {"spec_freq_10_5_1": round(float(d1), 6), "spec_freq_1_5_10": round(float(d2), 6)})
    # (e) 梯度流向 + BS 兼容（全有限非零）
    fn4 = ConfusionSpectralProtoLoss(n_cls=4, dim=8, seed=2)
    enc = torch.nn.Linear(8, 8)
    xin = torch.randn(12, 8); zz = enc(xin); yy = torch.randint(0, 4, (12,))
    lg = zz @ fn4.prototypes.T / 0.1
    freq = torch.tensor([8.0, 6.0, 4.0, 2.0])
    reg = fn4(lg, zz, yy, class_freq=freq)
    bs = torch.nn.functional.cross_entropy(lg + torch.log(freq / freq.sum()).unsqueeze(0), yy)
    tot = bs + 0.1 * reg["loss"]
    tot.backward()
    ok = (bool(torch.isfinite(tot)) and float(tot) > 0 and fn4.prototypes.grad is not None
          and bool(torch.isfinite(fn4.prototypes.grad).all()) and float(fn4.prototypes.grad.abs().sum()) > 0
          and enc.weight.grad is not None and bool(torch.isfinite(enc.weight.grad).all())
          and float(enc.weight.grad.abs().sum()) > 0)
    rec("m2e_grad_flow_and_bs_compatible", ok,
        {"loss": round(float(tot), 5), "spec_loss": round(float(reg["spec_loss"]), 5)})
    # 单来源尾类批不退化为 0/NaN（仅类 3）
    fn5 = ConfusionSpectralProtoLoss(n_cls=4, dim=8, seed=3)
    zt = torch.randn(10, 8, requires_grad=True)
    yt = torch.full((10,), 3, dtype=torch.long)
    ot = fn5(zt @ fn5.prototypes.T / 0.1, zt, yt, class_freq=freq)
    ot["loss"].backward()
    tail_ok = (math.isfinite(float(ot["loss"])) and float(ot["loss"]) > 0
               and ot["loss"].requires_grad and zt.grad is not None and bool(torch.isfinite(zt.grad).all())
               and float(zt.grad.abs().sum()) > 0
               and fn5.prototypes.grad is not None and bool(torch.isfinite(fn5.prototypes.grad).all()))
    rec("m2f_tail_only_batch_not_degenerate", tail_ok, {"loss": round(float(ot["loss"]), 5)})


def main():
    t0 = time.time()
    print("== VFM-2026 proto CPU tests ==")
    for fn in (test_adapter, test_purifier, test_purifier_intervention, test_calibrator, test_loss):
        fn()
    allok = all(v["ok"] for v in RESULTS.values())
    out = {"suite": "vfm2026_proto_cpu_tests", "at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "torch": torch.__version__, "numpy": np.__version__, "elapsed_sec": round(time.time() - t0, 2),
           "n_checks": len(RESULTS), "n_pass": sum(1 for v in RESULTS.values() if v["ok"]),
           "all_pass": allok, "results": RESULTS}
    (HERE / "vfm2026_cpu_tests.json").write_text(json.dumps(out, ensure_ascii=False, indent=1,
                                                             allow_nan=False) + "\n", encoding="utf-8")
    print(f"\n{out['n_pass']}/{out['n_checks']} PASS | VERDICT={'PASS' if allok else 'FAIL'}")
    return 0 if allok else 2


if __name__ == "__main__":
    raise SystemExit(main())
