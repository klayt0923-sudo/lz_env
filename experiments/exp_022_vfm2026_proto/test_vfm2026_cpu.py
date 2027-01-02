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
    """七类 16×16 合成 token 特征图（固定合成，不读真实图像）：
    clear_stroke / sparse_stroke / crossed_stroke / hf_texture / periodic_stripes /
    linear_crack_single_side / random_noise。"""
    rng = np.random.default_rng(seed); g = 16
    base_dir = rng.normal(size=(g * g, D)).astype(np.float32)
    base_dir /= np.linalg.norm(base_dir, axis=1, keepdims=True) + 1e-8
    dirs = torch.from_numpy(base_dir)
    yy, xx = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
    chk = ((yy + xx) % 2) * 2.0 - 1.0

    def mk(norm_map, jitter_sigma=0.0):
        nm = np.asarray(norm_map, dtype=np.float32).copy()
        nm = np.clip(nm + rng.normal(0, jitter_sigma, size=nm.shape).astype(np.float32), 0.05, None)
        return (dirs * torch.from_numpy(nm).view(-1, 1)).unsqueeze(0)

    nm1 = np.ones((g, g), np.float32); nm1[7:9, 3:13] = 1.07
    clear = mk(nm1, 0.02)
    nm2 = np.ones((g, g), np.float32); nm2[8, 4:12] = 1.08
    sparse = mk(nm2, 0.008)
    nm3 = np.ones((g, g), np.float32); nm3[7:9, 3:13] = 1.07; nm3[3:13, 7:9] = 1.07
    crossed = mk(nm3, 0.02)
    nm4 = 1.0 + 0.25 * chk
    tex = mk(nm4, 0.03)
    nm5 = 1.0 + 0.25 * ((xx % 2) * 2.0 - 1.0)
    stripes = mk(nm5, 0.03)
    nm6 = np.ones((g, g), np.float32)
    nm6[:, 8:] = 1.0 + 0.25 * chk[:, 8:]          # 单边高频骨裂/伪影（右半侧）
    crack = mk(nm6, 0.02)
    nm7 = 1.0 + np.abs(rng.normal(0, 0.15, size=(g, g))).astype(np.float32)
    noise = mk(nm7, 0.15)
    return {"clear_stroke": clear, "sparse_stroke": sparse, "crossed_stroke": crossed,
            "hf_texture": tex, "periodic_stripes": stripes,
            "linear_crack_single_side": crack, "random_noise": noise}


def test_purifier():
    torch.manual_seed(2)
    pur = FreqArtifactTokenPurifier(dim=32, grid=16, low_radius=4.0, norm_z0=9.0, norm_tau=1.5,
                                    freq_tau=0.30, freq_tau2=0.04)
    maps = _synthetic_maps()
    gates = {}
    for k, v in maps.items():
        out, aux = pur(v)
        gm = float(aux["gate_mean"].mean())
        gates[k] = gm
        ok_fin = bool(torch.isfinite(out).all() and torch.isfinite(aux["gate"]).all()
                      and (aux["gate"] >= 0).all() and (aux["gate"] <= 1).all())
        RESULTS[f"p0_{k}"] = {"ok": ok_fin, "detail": {"gate_mean": round(gm, 4),
                                                      "gate_norm_mean": round(float(aux["gate_norm_mean"].mean()), 4),
                                                      "low_ratio": round(float(aux["low_ratio"].mean()), 4)}}
        print(f"  [{'PASS' if ok_fin else 'FAIL'}] p0_{k} -> gate_mean={gm:.4f} "
              f"norm={float(aux['gate_norm_mean'].mean()):.4f} low_ratio={float(aux['low_ratio'].mean()):.4f}")
    # 极性（严格）：清晰/稀疏/交叉笔画 显著高于 高频底纹/周期条纹/单边骨裂/随机噪声
    strokes = ["clear_stroke", "sparse_stroke", "crossed_stroke"]
    bad = ["hf_texture", "periodic_stripes", "linear_crack_single_side", "random_noise"]
    min_stroke = min(gates[s] for s in strokes); max_bad = max(gates[b] for b in bad)
    ok_pol = all(gates[s] > gates[b] + 0.05 for s in strokes for b in bad)
    rec("p1_polarity_7class_strokes_gt_interference", ok_pol,
        {"gates_7class": {k: round(v, 4) for k, v in gates.items()}})
    rec("p2_polarity_margins", min_stroke > max_bad,
        {"min_stroke": round(min_stroke, 4), "max_interference": round(max_bad, 4),
         "margin": round(min_stroke - max_bad, 4),
         "stroke_gates": {s: round(gates[s], 4) for s in strokes},
         "interference_gates": {b: round(gates[b], 4) for b in bad}})
    # 反向/梯度：tokens 输入梯度 & 模块参数梯度均有限且非零
    v = maps["clear_stroke"].clone().requires_grad_(True)
    out, aux = pur(v)
    loss = out.pow(2).mean() + 0.01 * aux["gate"].mean()
    loss.backward()
    g_ok = (v.grad is not None and bool(torch.isfinite(v.grad).all()) and float(v.grad.abs().sum()) > 0)
    p_ok = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in pur.parameters())
    rec("p3_grad_finite_nonzero", g_ok and p_ok,
        {"input_grad_sum": float(v.grad.abs().sum()) if v.grad is not None else None,
         "param_grads_finite": p_ok, "n_params": pur.n_trainable()})
    # 形状/错误检查：token 数必须 256；不确定性
    try:
        pur(torch.randn(2, 100, 32)); raised = False
    except ValueError:
        raised = True
    rec("p4_rejects_non_256_tokens", raised, {"raised": raised})
    rec("p5_deterministic_no_rng", bool(torch.allclose(pur(maps["hf_texture"])[0], pur(maps["hf_texture"])[0])),
        {"same": True})


# --------------------------------------------------------------------------- #
# M2a CrossCarrierRiskBoundedCalibrator
# --------------------------------------------------------------------------- #
def _synth_features(seed=5, D=16, C=6, S=3, n_per=6):
    """合成：C 类，S 载体；类别中心近形（类 0 与类 1 很近）；载体间有 system 偏移。"""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(C, D)).astype(np.float32)
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True)
    # 让类 0、1 近形
    centers[1] = centers[0] + 0.25 * rng.normal(size=D).astype(np.float32)
    centers[1] /= np.linalg.norm(centers[1])
    # 跨载体偏移方向（共享）+ 类特异
    shift_dir = rng.normal(size=D).astype(np.float32); shift_dir /= np.linalg.norm(shift_dir)
    shift_dir2 = rng.normal(size=D).astype(np.float32); shift_dir2 /= np.linalg.norm(shift_dir2)
    feats, labs, srcs, ids = [], [], [], []
    k = 0
    for c in range(C):
        for s in range(S):
            # 单来源尾类：让 class C-1 只在 source 0 出现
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
    torch.manual_seed(4)
    C, D, B = 10, 16, 24
    loss_fn = ConfusionSpectralProtoLoss(n_cls=C, dim=D, tau=0.1, conf_w=0.2, align_w=1.0,
                                         sphere_w=0.1, freq_power=0.5, n_power_iter=5)
    # 特征/原型都通过线性层带梯度
    enc = nn.Linear(8, D)
    x = torch.randn(B, 8)
    y = torch.randint(0, C, (B,))
    freq = torch.tensor([20, 15, 12, 10, 8, 6, 5, 4, 3, 2], dtype=torch.float32)
    z = enc(x)
    logits = z @ loss_fn.prototypes.T / 0.1
    out = loss_fn(logits, z, y, class_freq=freq)
    L = out["loss"]
    L.backward()
    fin = bool(torch.isfinite(L)) and all(bool(torch.isfinite(v.detach()).all()) for v in
                                          (z, loss_fn.prototypes, enc.weight, enc.bias))
    g_proto = loss_fn.prototypes.grad
    g_enc = enc.weight.grad
    rec("l1_forward_backward_finite", fin and g_proto is not None and g_enc is not None
        and float(g_proto.abs().sum()) > 0 and float(g_enc.abs().sum()) > 0,
        {"loss": round(float(L), 5), "conf_spec": round(float(out["conf_spec"]), 5),
         "align": round(float(out["align"]), 5), "sphere": round(float(out["sphere"]), 5),
         "grad_proto_sum": float(g_proto.abs().sum()) if g_proto is not None else None,
         "grad_enc_sum": float(g_enc.abs().sum()) if g_enc is not None else None})
    # 单来源尾类批：仅尾类样本 → 不退化为 0/NaN，梯度正常
    loss_fn.zero_grad = None
    loss_fn2 = ConfusionSpectralProtoLoss(n_cls=C, dim=D, tau=0.1, conf_w=0.2, align_w=1.0,
                                          sphere_w=0.1, seed=2)
    enc2 = nn.Linear(8, D)
    x2 = torch.randn(12, 8, requires_grad=True)
    z2 = enc2(x2)
    y2 = torch.full((12,), 9, dtype=torch.long)        # 全为单来源尾类 9
    y2[:3] = 8
    logits2 = z2 @ loss_fn2.prototypes.T / 0.1
    out2 = loss_fn2(logits2, z2, y2, class_freq=freq)
    L2 = out2["loss"]; L2.backward()
    g2 = loss_fn2.prototypes.grad
    tail_ok = (math.isfinite(float(L2)) and float(L2) > 0 and g2 is not None
               and bool(torch.isfinite(g2).all()) and float(g2.abs().sum()) > 0
               and bool(torch.isfinite(x2.grad).all()) and float(x2.grad.abs().sum()) > 0)
    rec("l2_single_source_tail_batch_not_degenerate", tail_ok,
        {"loss": round(float(L2), 6), "fin": bool(torch.isfinite(L2)),
         "grad_proto_sum": float(g2.abs().sum()) if g2 is not None else None,
         "grad_feat_sum": float(x2.grad.abs().sum()) if x2.grad is not None else None})
    # 与 Balanced Softmax 兼容：BS + λ·reg 联合反传
    prior = torch.log(freq / freq.sum())
    enc3 = nn.Linear(8, D); z3 = enc3(torch.randn(17, 8)); y3 = torch.randint(0, C, (17,))
    logits3 = z3 @ loss_fn2.prototypes.T / 0.1
    bs = F.cross_entropy(logits3 + prior.unsqueeze(0), y3)
    reg = loss_fn2(logits3, z3, y3, class_freq=freq)
    tot = bs + 0.1 * reg["loss"]
    tot.backward()
    rec("l3_balanced_softmax_compatible", bool(torch.isfinite(tot)) and float(tot) > 0
        and enc3.weight.grad is not None and float(enc3.weight.grad.abs().sum()) > 0,
        {"bs": round(float(bs), 4), "reg_loss": round(float(reg["loss"]), 4), "total": round(float(tot), 4)})
    # 谱范数近似：行数/尺度检查 & 可微
    M = torch.randn(6, 6)
    s = loss_fn.spectral_norm_approx(M)
    rec("l4_spectral_approx_positive", bool(torch.isfinite(s)) and float(s) >= 0, {"sigma": round(float(s), 5)})
    # 频率加权确实改变谱范数
    loss_fn3 = ConfusionSpectralProtoLoss(n_cls=C, dim=D, freq_power=0.5, seed=0)
    logits4 = torch.randn(32, C)
    z4 = torch.randn(32, D); y4 = torch.randint(0, C, (32,))
    o_no = loss_fn3(logits4, z4, y4, class_freq=None)
    o_w = loss_fn3(logits4, z4, y4, class_freq=freq)
    rec("l5_frequency_weighting_active", float(o_no["loss"]) != float(o_w["loss"]),
        {"loss_no_freq": round(float(o_no["loss"]), 5), "loss_with_freq": round(float(o_w["loss"]), 5)})


def main():
    t0 = time.time()
    print("== VFM-2026 proto CPU tests ==")
    for fn in (test_adapter, test_purifier, test_calibrator, test_loss):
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
