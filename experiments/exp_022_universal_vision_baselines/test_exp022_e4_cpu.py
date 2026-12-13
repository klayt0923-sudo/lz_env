"""EXP022 E4 · PSRG 汇聚头 **14 项强制纯 CPU 合成测试**（零 GPU / 零真实图像）。

红线：`CUDA_VISIBLE_DEVICES=""`、`OMP_NUM_THREADS=4`、`cuda_available == False`；
全程只用内存合成 u8 图像与合成标签，`PA.load_real_u8` 被替换为抛错（真实读取计数恒为 0）；
独立沙箱 `HERE/_e4_ut`，绝不触碰 `runs_optionb*` / `runs_batch1` / `runs_smoke` / EXP020-021。
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np                                                # noqa: E402
import torch                                                      # noqa: E402
import torch.nn.functional as F                                   # noqa: E402

import exp022_e4_psrg as P                                        # noqa: E402
import exp022_e4_runner as E4                                     # noqa: E402
import exp022_optionb_runner as OB                                # noqa: E402
import exp022_pixel_augment as PA                                 # noqa: E402
import exp022_runner as R                                         # noqa: E402

OUT = HERE / "exp022_e4_cpu_tests.json"
res = {"meta": {"arch": "exp022_e4_cpu_tests_v1",
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                "spec_version": P.SPEC_VERSION,
                "cuda_available": None, "gpu_bytes": None, "real_image_reads": 0}}


def rec(k, ok, detail=None):
    res[k] = {"PASS": bool(ok), **({"detail": detail} if detail is not None else {})}
    print(f"  [{'PASS' if ok else 'FAIL'}] {k} -> {json.dumps(detail, ensure_ascii=False)[:260]}",
          flush=True)


def _h(b=2, d=P.DIM, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, P.N_TOKENS, d, generator=g)


def _x01(b=2, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(b, 3, P.IMG, P.IMG, generator=g)


def _sd(n=192, seed=0):
    return OB.load_dataset("synthetic", n, seed=seed)


# --------------------------------------------------------------------------- #
# (1) 禁用汇聚 ⇒ 严格 Mean 等价（且绝不读 CLS）
# --------------------------------------------------------------------------- #
def t1_mean_equivalence():
    h, x01 = _h(), _x01()
    head = P.PoolingHead("mean")
    out, aux = head(h, x01)
    exact = torch.equal(out, h.mean(dim=1))
    n_params = head.n_params()
    bb, heads, _m = P.build_model_e4("exp_001c", "cpu", "e4_attn_ce", backbone_kind="tiny",
                                     seed=11, n_cls=6)
    x = torch.rand(2, 3, P.IMG, P.IMG, generator=torch.Generator().manual_seed(3))
    import stage1_v2 as S1
    ref = S1.patch_mean(bb, x)                              # Option B 的特征口径
    mean_head = P.PoolingHead("mean")
    o = bb(x, return_patches=True)["patches"]
    same_as_option_b = torch.equal(mean_head(o, None)[0], ref) and o.shape[1] == P.N_TOKENS
    rec("e4_1_mean_pooling_strict_equivalence",
        exact and n_params == 0 and same_as_option_b,
        {"bitwise_equal_h_mean": exact, "n_params": n_params,
         "tokens": int(o.shape[1]), "equals_optionb_patch_mean": same_as_option_b,
         "forbid_cls": True, "aux_mode": aux["mode"]})


# --------------------------------------------------------------------------- #
# (2) 256 token ↔ 16×16 像素位置对齐
# --------------------------------------------------------------------------- #
def t2_token_pixel_alignment():
    x01 = _x01(b=1, seed=9)
    pri = P.pixel_prior(x01)
    gray = x01.mean(dim=1, keepdim=True)
    gp = F.pad(gray, (1, 1, 1, 1), mode="reflect")
    kx = P._SOBEL_X.view(1, 1, 3, 3)
    ky = P._SOBEL_Y.view(1, 1, 3, 3)
    errs = []
    for (i, j) in ((0, 0), (0, 15), (7, 3), (15, 15), (8, 8)):
        blk = gp[:, :, i * P.PATCH: i * P.PATCH + P.PATCH + 2,
                 j * P.PATCH: j * P.PATCH + P.PATCH + 2]
        gx = F.conv2d(blk, kx)          # 16×16(含 1px halo) → 14×14，恰为 patch 内像素
        gy = F.conv2d(blk, ky)
        e2 = (gx * gx + gy * gy).mean()
        e_manual = float(torch.sqrt(e2 + P.EPS_PRIOR ** 2) - P.EPS_PRIOR)
        e_token = float(pri["energy"][0, i * P.GRID + j])
        errs.append(abs(e_manual - e_token))
    n_tok = int(pri["phi"].shape[1])
    # token 索引 (i,j) ↔ 像素块 [14i,14i+14) × [14j,14j+14)
    moved = pri["phi"][0].view(P.GRID, P.GRID)
    rec("e4_2_token_pixel_alignment_256",
        n_tok == 256 == P.GRID * P.GRID and max(errs) < 1e-6,
        {"n_tokens": n_tok, "grid": P.GRID, "patch": P.PATCH,
         "max_abs_err_vs_manual_patch_loop": max(errs),
         "probe_index": 3 * P.GRID + 7, "moved_shape": list(moved.shape)})


# --------------------------------------------------------------------------- #
# (3) 常量输入：无 NaN/Inf、无虚假响应
# --------------------------------------------------------------------------- #
def t3_constant_input():
    x01 = torch.full((2, 3, P.IMG, P.IMG), 0.5)
    pri = P.pixel_prior(x01)
    e_max = float(pri["energy"].abs().max())
    phi_max = float(pri["phi"].abs().max())
    eta_max = float(pri["eta"].abs().max())
    h = _h(seed=21)
    head_e = P.PoolingHead("edge", seed=1)
    out_e, aux_e = head_e(h, x01)
    uniform = bool(torch.allclose(aux_e["attn"], torch.full((2, P.N_TOKENS), 1.0 / P.N_TOKENS),
                                  atol=1e-9))
    back_to_mean = bool(torch.allclose(out_e, h.mean(dim=1), atol=1e-6))
    head_p = P.PoolingHead("psrg", seed=2)
    r_p, _ = head_p.scores(h, x01)
    head_s = P.PoolingHead("simple", seed=2)
    r_s, _ = head_s.scores(h, None)
    no_pixel_effect = bool(torch.equal(r_p, r_s))
    out_p, aux_p = head_p(h, x01)
    finite = bool(torch.isfinite(out_p).all() and torch.isfinite(aux_p["r"]).all())
    rec("e4_3_constant_input_no_nan_no_false_response",
        e_max < 1e-9 and phi_max < 1e-12 and eta_max == 0.0 and uniform
        and back_to_mean and no_pixel_effect and finite,
        {"energy_max": e_max, "phi_max": phi_max, "eta_max": eta_max,
         "edge_attention_uniform": uniform, "edge_equals_mean": back_to_mean,
         "psrg==simple_on_constant": no_pixel_effect, "finite": finite})


# --------------------------------------------------------------------------- #
# (4) 灰度反相：极性不变
# --------------------------------------------------------------------------- #
def t4_inversion_polarity():
    x01 = _x01(b=1, seed=31)
    x01 = (x01 * 0.8 + 0.1)                                  # 避免 0/1 边界饱和
    pa = P.pixel_prior(x01)
    pb = P.pixel_prior(1.0 - x01)
    d_e = float((pa["energy"] - pb["energy"]).abs().max())
    d_phi = float((pa["phi"] - pb["phi"]).abs().max())
    d_eta = float((pa["eta"] - pb["eta"]).abs().max())
    h = _h(seed=32)
    head = P.PoolingHead("psrg", seed=3)
    ra, _ = head.scores(h, x01)
    rb, _ = head.scores(h, 1.0 - x01)
    d_r = float((ra - rb).abs().max())
    rec("e4_4_grayscale_inversion_polarity_invariant",
        d_e < 1e-6 and d_phi < 1e-6 and d_eta < 1e-6 and d_r < 1e-6,
        {"d_energy": d_e, "d_phi": d_phi, "d_eta": d_eta, "d_score": d_r})


# --------------------------------------------------------------------------- #
# (5) 合成笔画：局部边缘有效响应
# --------------------------------------------------------------------------- #
def t5_stroke_local_response():
    x01 = torch.zeros(1, 3, P.IMG, P.IMG)
    col0, col1 = 100, 108                                    # 竖条 → patch 列 100//14 = 7
    x01[:, :, :, col0:col1] = 1.0
    pri = P.pixel_prior(x01)
    phi = pri["phi"][0].view(P.GRID, P.GRID)
    bar_col = col0 // P.PATCH
    topv, topi = torch.topk(pri["phi"][0], 16)
    cols = {int(i) % P.GRID for i in topi.tolist()}
    other_max = float(max(phi[:, c].max() for c in range(P.GRID) if c != bar_col))
    bar_min = float(phi[:, bar_col].min())
    rec("e4_5_stroke_local_edge_response",
        cols == {bar_col} and bar_min > 1e-3 and other_max < bar_min * 1e-2,
        {"bar_patch_col": bar_col, "top16_cols": sorted(cols),
         "bar_col_min_phi": round(bar_min, 6), "other_cols_max_phi": other_max,
         "contrast_ratio": round(bar_min / max(other_max, 1e-12), 3)})


# --------------------------------------------------------------------------- #
# (6) 孤立惩罚严格符合公式（有效 8 邻域，非周期）
# --------------------------------------------------------------------------- #
def _ref_isolation(phi: np.ndarray, grid: int = P.GRID) -> tuple:
    p = phi.reshape(grid, grid)
    m = np.zeros_like(p)
    eta = np.zeros_like(p)
    for i in range(grid):
        for j in range(grid):
            nb = [p[i + di, j + dj] for di in (-1, 0, 1) for dj in (-1, 0, 1)
                  if not (di == 0 and dj == 0) and 0 <= i + di < grid and 0 <= j + dj < grid]
            m[i, j] = float(np.mean(nb)) if nb else 0.0
            eta[i, j] = max(0.0, p[i, j] - m[i, j])
    return m.reshape(-1), eta.reshape(-1)


def t6_isolation_penalty_formula():
    g = torch.Generator().manual_seed(41)
    phi = torch.rand(2, P.N_TOKENS, generator=g)
    eta, m = P.isolation_from_phi(phi)
    m_ref, eta_ref = _ref_isolation(phi[0].numpy())
    d_m = float(np.abs(m[0].numpy() - m_ref).max())
    d_eta = float(np.abs(eta[0].numpy() - eta_ref).max())
    # 孤立单点：中心 eta = φ，邻居 eta = 0，角落只有 3 个有效邻居
    iso = torch.zeros(1, P.N_TOKENS)
    iso[0, 5 * P.GRID + 5] = 0.9
    eta_iso, m_iso = P.isolation_from_phi(iso)
    center_ok = abs(float(eta_iso[0, 5 * P.GRID + 5]) - 0.9) < 1e-7
    neigh_ok = abs(float(eta_iso[0, 5 * P.GRID + 6])) < 1e-9
    corner = torch.zeros(1, P.N_TOKENS)
    corner[0, 0] = 0.8
    _e_c, m_c = P.isolation_from_phi(corner)
    # (0,1) 有 5 个有效邻居、(1,1) 有 8 个 ⇒ 分别得 0.8/5 与 0.8/8（非周期、边界只算有效）
    edge_ok = abs(float(m_c[0, 1]) - 0.8 / 5.0) < 1e-7
    inner_ok = abs(float(m_c[0, P.GRID + 1]) - 0.8 / 8.0) < 1e-7
    rec("e4_6_isolation_penalty_formula",
        d_m < 1e-6 and d_eta < 1e-6 and center_ok and neigh_ok and edge_ok and inner_ok,
        {"d_local_mean_vs_ref": d_m, "d_eta_vs_ref": d_eta,
         "isolated_center_eta": round(float(eta_iso[0, 5 * P.GRID + 5]), 6),
         "neighbor_eta_zero": neigh_ok,
         "edge_cell_valid_neighbors": 5, "edge_cell_mean": round(float(m_c[0, 1]), 6),
         "inner_cell_valid_neighbors": 8,
         "inner_cell_mean": round(float(m_c[0, P.GRID + 1]), 6)})


# --------------------------------------------------------------------------- #
# (7) 评分 / 结构 / 融合参数初值均有有效梯度
# --------------------------------------------------------------------------- #
def t7_grads_valid_init():
    h, x01 = _h(seed=51), _x01(seed=52)
    out = {}
    for mode in ("simple", "psrg", "edge"):
        head = P.PoolingHead(mode, seed=7)
        pooled, aux = head(h, x01)
        loss = (pooled ** 2).sum() + (aux["attn"] * torch.arange(P.N_TOKENS).float()).sum() * 1e-3
        head.zero_grad(set_to_none=True)
        loss.backward()
        grads = {n: (None if p.grad is None else float(p.grad.norm()))
                 for n, p in head.named_parameters()}
        ok = all(g is not None and np.isfinite(g) and g > 0 for g in grads.values())
        out[mode] = {"n_params": head.n_params(), "grad_norms": grads, "all_valid": ok,
                     "a": head.a_value(), "c": head.c_value(), "alpha": head.alpha_value()}
    inits_ok = (abs(out["psrg"]["a"] - 1.0) < 1e-6 and abs(out["psrg"]["c"] - 0.5) < 1e-6
                and abs(out["psrg"]["alpha"] - 0.1) < 1e-6)
    rec("e4_7_score_structure_fusion_params_have_valid_grads",
        all(v["all_valid"] for v in out.values()) and inits_ok,
        {"modes": {k: {"n_params": v["n_params"], "all_valid": v["all_valid"],
                       "a": round(v["a"], 6), "c": round(v["c"], 6),
                       "alpha": round(v["alpha"], 6)} for k, v in out.items()},
         "init_locked": inits_ok})


# --------------------------------------------------------------------------- #
# (8) 参数量枚举精确 0/769/771/2
# --------------------------------------------------------------------------- #
def t8_param_counts():
    rep = P.param_report()
    names = {}
    for mode in P.POOL_MODES:
        head = P.PoolingHead(mode, seed=1)
        names[mode] = sorted(n for n, _ in head.named_parameters())
    exact = {m: P.count_params(m) for m in P.POOL_MODES}
    comp_ok = (names["mean"] == [] and names["simple"] == ["theta_alpha", "u"]
               and names["psrg"] == ["theta_a", "theta_alpha", "theta_c", "u"]
               and names["edge"] == ["theta_a", "theta_alpha"])
    rec("e4_8_param_counts_exact",
        exact == P.POOL_PARAM_COUNTS == {"mean": 0, "simple": 769, "psrg": 771, "edge": 2}
        and rep["match"] and comp_ok,
        {"counts": exact, "locked": dict(P.POOL_PARAM_COUNTS), "names": names,
         "composition_ok": comp_ok})


# --------------------------------------------------------------------------- #
# (9) 共享增强：像素先验不重复消耗 generator
# --------------------------------------------------------------------------- #
def t9_no_extra_rng():
    sd = _sd(96)
    prov = OB.make_provider("synthetic", sd, 0)
    bb, heads, _m = P.build_model_e4("exp_001c", "cpu", "e4_psrg_ce", backbone_kind="tiny",
                                     seed=13, n_cls=6)
    pos_a, pos_b = np.arange(0, 8), np.arange(8, 16)
    g1, g2 = R.make_generator(71, "cpu"), R.make_generator(72, "cpu")
    feats = P.tokenized_features(bb, prov, pos_a, pos_b, "cpu", g1, g2)
    st = (g1.get_state().clone(), g2.get_state().clone())
    # 控制组：同一 seed 的干净 generator 走 Option B 的纯输入管线
    c1, c2 = R.make_generator(71, "cpu"), R.make_generator(72, "cpu")
    xa = PA.to_model_input(prov(pos_a), "cpu", c1)
    xb = PA.to_model_input(prov(pos_b), "cpu", c2)
    st_ctrl = (c1.get_state().clone(), c2.get_state().clone())
    same_input = (torch.equal(xa, PA.normalize(feats["x01_a"], "cpu"))
                  and torch.equal(xb, PA.normalize(feats["x01_b"], "cpu")))
    same_rng = bool(torch.equal(st[0], st_ctrl[0]) and torch.equal(st[1], st_ctrl[1]))
    # 先验确定性：同输入两次完全一致
    p1 = P.pixel_prior(feats["x01_a"])
    p2 = P.pixel_prior(feats["x01_a"])
    det = bool(torch.equal(p1["phi"], p2["phi"]) and torch.equal(p1["eta"], p2["eta"]))
    rec("e4_9_shared_augment_no_extra_rng",
        same_input and same_rng and det and feats["tokens_a"].shape[1] == P.N_TOKENS,
        {"augmented_inputs_bitwise_equal": same_input,
         "generator_state_unchanged_by_prior": same_rng,
         "prior_deterministic": det,
         "tokens": list(feats["tokens_a"].shape)})


# --------------------------------------------------------------------------- #
# (10) 双流单次 concat forward（一个 batch 一次前向）
# --------------------------------------------------------------------------- #
def t10_single_concat_forward():
    sd = {"qy": np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64), "n": 8,
          "qgrp": np.array([f"g{i}" for i in range(8)]), "qsrc": np.array(["s"] * 8),
          "fo": np.array(["X"] * 8), "qry": np.arange(8), "labels": [0, 1],
          "y_img": np.array([0, 1, 0, 1, 0, 1, 0, 1]), "fixture": "synthetic"}
    prov = OB.make_provider("synthetic", sd, 0)
    bb, heads, _m = P.build_model_e4("exp_001c", "cpu", "e4_attn_supcon",
                                     backbone_kind="tiny", seed=17, n_cls=2)
    counter = {}
    orig_bb, orig_heads = bb.forward, heads.forward

    def _bb(x, *a, **k):
        counter["backbone_forward_calls"] = counter.get("backbone_forward_calls", 0) + 1
        counter["backbone_batch"] = int(x.shape[0])
        return orig_bb(x, *a, **k)

    def _hd(tokens, x01=None, *a, **k):
        counter["head_forward_calls"] = counter.get("head_forward_calls", 0) + 1
        counter["head_batch"] = int(tokens.shape[0])
        return orig_heads(tokens, x01, *a, **k)

    bb.forward, heads.forward = _bb, _hd
    pairs = [(np.arange(0, 4), np.arange(4, 8)), (np.arange(4, 8), np.arange(0, 4))]
    schedule = {"train_pos": np.arange(8), "schedule_hash": "sched-e4",
                "epochs": [{"epoch": 1, "pairs": pairs, "n_batches": len(pairs),
                            "batch_id_hash": "h1"}]}
    cfg = {"arm": "e4_attn_supcon", "seed": 42, "device": "cpu", "bs": 32,
           "max_epochs": 1, "patience": 3, "min_delta": 1e-3, "augment": True,
           "hyperparams": {"lr_head": 1e-3, "tau": 1.0}}
    out = E4.train_arm_e4(cfg, bb, heads, schedule, prov, sd, np.arange(8), [0, 1],
                          guard=None, va_pos=None)
    ok = (counter.get("backbone_forward_calls") == len(pairs)
          and counter.get("head_forward_calls") == len(pairs)
          and counter.get("backbone_batch") == 8 and counter.get("head_batch") == 8
          and out["epochs_run"] == 1 and out["lora_diag"]["pool_all_updated"] is True)
    rec("e4_10_dual_stream_single_concat_forward", bool(ok),
        {"backbone_forward_calls": counter.get("backbone_forward_calls"),
         "head_forward_calls": counter.get("head_forward_calls"),
         "concat_batch": counter.get("backbone_batch"), "n_batches": len(pairs),
         "pool_params_updated": out["lora_diag"]["pool_all_updated"],
         "pool_params": out["lora_diag"]["pool_param_names"]})


# --------------------------------------------------------------------------- #
# (11) Pooling Head 随 Ckpt 完整保存/重载
# --------------------------------------------------------------------------- #
def t11_ckpt_roundtrip(tmp):
    arm = "e4_psrg_supcon"
    bb, heads, meta = P.build_model_e4("exp_001c", "cpu", arm, backbone_kind="tiny",
                                       seed=23, n_cls=6)
    h, x01 = _h(seed=61), _x01(seed=62)
    lg1, z1, aux1 = heads(h, x01)
    cfg = E4.load_config_e4()
    mode = {"device": "cpu", "fixture": "synthetic", "backbone": "tiny", "max_epochs": 8,
            "patience": 3, "is_cpu_ci_micro": True, "weight_sha256": "b" * 64,
            "weight_name": "synthetic", "bs": 2}
    rec_d = E4.record_base_e4(cfg, stage="outer", arm=arm, seed=42, fold="X", rnd=-1,
                              hyper={"lr_head": 1e-3, "tau": 1.0,
                                     "from_epoch_selection": True},
                              mode=mode, device="cpu")
    rec_d["best_epoch"] = 1
    rec_d["n_train"] = 8
    rec_d["n_val"] = 0
    rec_d["curve"] = [{"epoch": 1, "score": 0.5}]
    payload = {"state": R._clone_state(bb, heads), "lora_r": 8, "heads_metric": True,
               "config": {k: rec_d.get(k) for k in E4.E4_CKPT_IDENTITY_FIELDS},
               "best_epoch": 1, "augment": True, "split_version": R.SPLIT_VERSION,
               "run_identity": E4.canonical_run_identity_e4(rec_d),
               "pool_state": {k: v.detach().cpu().clone()
                              for k, v in heads.pool.state_dict().items()},
               "pool_spec": dict(heads.pool.spec)}
    ck = tmp / "e4_ckpt_roundtrip.pt"
    info = R.save_ckpt(ck, payload)
    back = R.load_ckpt(ck)
    bb2, heads2, _m2 = P.build_model_e4("exp_001c", "cpu", arm, backbone_kind="tiny",
                                        seed=23, n_cls=6)
    R._restore_state(bb2, heads2, back["state"])
    heads2.pool.load_state_dict(back["pool_state"])
    lg2, z2, _aux2 = heads2(h, x01)
    identical = torch.equal(lg1, lg2) and torch.equal(z1, z2)
    ident_errs = E4.ckpt_identity_errors_e4(back, rec_d)
    bad = {k: v for k, v in payload.items() if k != "pool_state"}   # 负测：缺 pool_state
    bad_errs = E4.ckpt_identity_errors_e4(bad, rec_d)
    n_pool = int(sum(np.asarray(v).size for v in back["pool_state"].values()))
    rec("e4_11_pooling_head_ckpt_full_roundtrip",
        identical and not ident_errs and bool(bad_errs) and n_pool == 771
        and back["pool_spec"]["mode"] == "psrg" and info["bytes"] > 0,
        {"bitwise_identical": identical, "ckpt_bytes": info["bytes"],
         "sha256": info["sha256"][:16], "identity_errors": ident_errs,
         "missing_pool_state_rejected": bool(bad_errs),
         "pool_state_params": n_pool, "pool_spec_mode": back["pool_spec"]["mode"],
         "mount": meta["mount"]["n_trainable_tensors"]})


# --------------------------------------------------------------------------- #
# (12) 推理确定性、无随机操作
# --------------------------------------------------------------------------- #
def t12_deterministic_inference():
    sd = _sd(96)
    prov = OB.make_provider("synthetic", sd, 0)
    bb, heads, _m = P.build_model_e4("exp_001c", "cpu", "e4_psrg_ce", backbone_kind="tiny",
                                     seed=29, n_cls=6)
    pos = np.arange(8)
    torch.manual_seed(0)
    p1 = P.predict_positions_e4(bb, heads, prov, pos, list(range(6)), "cpu")
    torch.manual_seed(12345)                                  # 换全局 RNG 再算一次
    st0 = torch.get_rng_state().clone()
    p2 = P.predict_positions_e4(bb, heads, prov, pos, list(range(6)), "cpu")
    st1 = torch.get_rng_state().clone()
    same_pred = p1["pred_index"] == p2["pred_index"] and p1["pred_real_ids"] == p2["pred_real_ids"]
    rng_untouched = bool(torch.equal(st0, st1))
    h, x01 = _h(seed=63), _x01(seed=64)
    lg_a, z_a, _a1 = heads(h, x01)
    lg_b, z_b, _a2 = heads(h, x01)
    o1, o2 = lg_a, lg_b
    rec("e4_12_deterministic_inference_no_random",
        same_pred and rng_untouched and torch.equal(o1, o2) and not heads.training
        and p1["n"] == 8,
        {"same_predictions": same_pred, "rng_state_unchanged": rng_untouched,
         "forward_bitwise_identical": bool(torch.equal(o1, o2)),
         "eval_mode": not heads.training, "n": p1["n"]})


# --------------------------------------------------------------------------- #
# (13) 去像素分支 ⇒ 与 SimpleAttn 数值一致
# --------------------------------------------------------------------------- #
def t13_no_pixel_equals_simple():
    h, x01 = _h(seed=71), _x01(seed=72)
    s = P.PoolingHead("simple", seed=5)
    ps = P.PoolingHead("psrg", seed=5, use_pixel=False)
    same_u = torch.equal(s.u, ps.u)
    out_s, aux_s = s(h, None)
    out_p, aux_p = ps(h, x01)
    bitwise = torch.equal(out_s, out_p)
    attn_same = torch.equal(aux_s["attn"], aux_p["attn"])
    # 对照：打开像素分支后必须**不再一致**（证明该测试有区分力）
    ps_on = P.PoolingHead("psrg", seed=5, use_pixel=True)
    out_on, _ = ps_on(h, x01)
    differs = not torch.allclose(out_on, out_s, atol=1e-9)
    rec("e4_13_no_pixel_branch_equals_simpleattn",
        same_u and bitwise and attn_same and differs,
        {"same_u": same_u, "bitwise_identical": bitwise, "attention_identical": attn_same,
         "pixel_on_differs": differs,
         "max_abs_diff": float((out_on - out_s).abs().max())})


# --------------------------------------------------------------------------- #
# (14) 账本 / 输出 / 协议指纹隔离
# --------------------------------------------------------------------------- #
def t14_isolation(tmp):
    cfg = E4.load_config_e4()
    roots_ok = (cfg["output_dir"] == "runs_e4" and cfg["smoke_dir"] == "runs_e4_smoke"
                and E4.OUT_ROOT_E4.name == "runs_e4")
    proto_diff = E4.e4_protocol_hash() != OB.protocol_hash()
    sb = tmp / "runs_e4"
    old = os.environ.get("EXP022_E4_SANDBOX_ROOT")
    os.environ["EXP022_E4_SANDBOX_ROOT"] = str(sb)
    rejects = {}
    try:
        dirs = E4.ensure_dirs_e4(E4.e4_dirs(sb))
        for tag, bad in (("optionb_runs", HERE / "runs_optionb" / "x"),
                         ("optionb_smoke", HERE / "runs_optionb_smoke" / "x"),
                         ("batch1", HERE / "runs_batch1" / "x"),
                         ("smoke", HERE / "runs_smoke" / "x"),
                         ("sealed_exp020", HERE.parent / "exp_020_cross_carrier_repr" / "x")):
            try:
                E4.e4_guard(bad, HERE)
                rejects[tag] = False
            except E4.E4Error:
                rejects[tag] = True
        mode = {"device": "cpu", "fixture": "synthetic", "backbone": "tiny", "max_epochs": 8,
                "patience": 3, "is_cpu_ci_micro": True, "weight_sha256": "b" * 64,
                "weight_name": "synthetic", "bs": 2}
        rec_d = E4.record_base_e4(cfg, stage="inner", arm="e4_psrg_ce", seed=42, fold="X",
                                  rnd=0, hyper={"lr_head": 1e-3, "tau": 0.5},
                                  mode=mode, device="cpu")
        rec_d.update({"status": "ok", "score": 0.5, "best_epoch": 1, "n_train": 8,
                      "n_val": 4, "curve": [{"epoch": 1, "score": 0.5}]})
        E4.append_record_e4(dirs, rec_d)
        E4.ledger_event_e4(dirs, OB.EV_SESSION_START, session_id="sess-e4-ut",
                           session_start_ts=time.time() - 5)
        done = E4.load_done_e4(dirs)
        ob_done = OB.load_done_ob(dirs["jsonl"], dirs["root"])
        ledger_ok = (Path(dirs["root"]) / OB.LEDGER_NAME).is_file()
        arch_ok = (rec_d["arch"] == E4.ARCH_E4 and rec_d["suite"] == "e4"
                   and rec_d["pool_mode"] == "psrg" and rec_d["aux_kind"] == "ce"
                   and rec_d["protocol_hash"] == E4.e4_protocol_hash())
        dirty = E4.verify_record_artifacts_e4(dict(rec_d, stage="outer"), dirs["root"])
        dirty_ok = (dirty["ok"] is False)
    finally:
        if old is None:
            os.environ.pop("EXP022_E4_SANDBOX_ROOT", None)
        else:
            os.environ["EXP022_E4_SANDBOX_ROOT"] = old
    rec("e4_14_ledger_output_protocol_isolation",
        roots_ok and proto_diff and all(rejects.values()) and len(done) == 1
        and not ob_done and ledger_ok and arch_ok and dirty_ok,
        {"namespaces": [cfg["output_dir"], cfg["smoke_dir"]], "protocol_hash": E4.e4_protocol_hash(),
         "protocol_differs_from_optionb": proto_diff, "path_rejects": rejects,
         "own_done_keys": len(done), "optionb_done_keys": len(ob_done),
         "ledger_in_own_root": ledger_ok, "record_identity_ok": arch_ok,
         "outer_without_ckpt_rejected": dirty_ok})


def main() -> int:
    print("=== EXP022 E4 PSRG 纯 CPU 合成测试（14 项）===", flush=True)
    torch.set_num_threads(4)
    res["meta"]["cuda_available"] = bool(torch.cuda.is_available())
    assert res["meta"]["cuda_available"] is False, "E4 测试禁止 CUDA"
    orig_read = PA.load_real_u8

    def _boom(*a, **k):
        raise AssertionError("E4 测试禁止读取真实图像缓存")
    PA.load_real_u8 = _boom
    tmp = HERE / "_e4_ut"
    try:
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        t1_mean_equivalence()
        t2_token_pixel_alignment()
        t3_constant_input()
        t4_inversion_polarity()
        t5_stroke_local_response()
        t6_isolation_penalty_formula()
        t7_grads_valid_init()
        t8_param_counts()
        t9_no_extra_rng()
        t10_single_concat_forward()
        t11_ckpt_roundtrip(tmp)
        t12_deterministic_inference()
        t13_no_pixel_equals_simple()
        t14_isolation(tmp)
    finally:
        PA.load_real_u8 = orig_read
        shutil.rmtree(tmp, ignore_errors=True)
    res["meta"]["real_image_reads"] = int(OB.REAL_READ_COUNTER["calls"])
    res["meta"]["gpu_bytes"] = int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else 0
    res["pooling_param_report"] = P.param_report()
    n = sum(1 for v in res.values() if isinstance(v, dict) and "PASS" in v)
    nok = sum(1 for v in res.values() if isinstance(v, dict) and v.get("PASS"))
    res["verdict"] = "PASS" if (nok == n == 14 and res["meta"]["real_image_reads"] == 0) else "FAIL"
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"\n{nok}/{n} PASS | VERDICT={res['verdict']} | "
          f"real_image_reads={res['meta']['real_image_reads']} | "
          f"gpu_bytes={res['meta']['gpu_bytes']} | "
          f"pool_params={ {k: P.count_params(k) for k in P.POOL_MODES} }")
    for k, v in res.items():
        if isinstance(v, dict) and v.get("PASS") is False:
            print("  FAIL:", k, json.dumps(v.get("detail"), ensure_ascii=False)[:400])
    return 0 if res["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
