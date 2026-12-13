"""EXP022 E4 · PSRG 汇聚头 **14 项强制纯 CPU 合成测试**（零 GPU / 零真实图像）。

红线：`CUDA_VISIBLE_DEVICES=""`、`OMP_NUM_THREADS=4`、`cuda_available == False`；
全程只用内存合成 u8 图像与合成标签，`PA.load_real_u8` 被替换为抛错（真实读取计数恒为 0）；
独立沙箱 `HERE/_e4_ut`，绝不触碰 `runs_optionb*` / `runs_batch1` / `runs_smoke` / EXP020-021。
"""

from __future__ import annotations

import json
import math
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
                       "a": (None if v["a"] is None else round(v["a"], 6)),
                       "c": (None if v["c"] is None else round(v["c"], 6)),
                       "alpha": round(v["alpha"], 6)} for k, v in out.items()},
         "a_c_missing_is_null": all(out[m]["a"] is None for m in ("simple",))
         and all(out[m]["c"] is None for m in ("simple", "edge")),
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



# =====================================================================================
# RC-SupCon：RC-01..RC-12（双层可靠性归一化）
# =====================================================================================
import exp022_e4_rc_supcon as RC                                  # noqa: E402


def _rc_ref(z, y, g, q, *, temperature=0.07, eps_q=0.1, anchor_weight=True,
            positive_weight=True):
    """**独立参考实现**（float64 循环版）：只用于交叉验证 RC 的公式，不复用其代码。"""
    z64 = z.detach().double()
    n = int(z64.shape[0])
    yy = [int(v) for v in y.tolist()]
    gg = [int(v) for v in g.tolist()]
    qq = [float(v) for v in q.detach().double().tolist()]
    rho = [eps_q + (1.0 - eps_q) * max(0.0, min(1.0, v)) for v in qq]
    sim = (z64 @ z64.t()) / float(temperature)
    li, kappa, pi_all = [], [], []
    for i in range(n):
        P = [j for j in range(n) if yy[j] == yy[i] and gg[j] != gg[i] and j != i]
        N = [j for j in range(n) if yy[j] != yy[i] and gg[j] != gg[i] and j != i]
        if not P:
            li.append(torch.zeros((), dtype=torch.float64))
            kappa.append(0.0)
            pi_all.append({})
            continue
        idx = sorted(P + N)
        s_i = sim[i, idx]
        logp = s_i - torch.logsumexp(s_i, dim=0)
        pos_of = {j: k for k, j in enumerate(idx)}
        if positive_weight:
            w = [math.sqrt(rho[j]) for j in P]
            tot = sum(w)
            pi = {j: w[k] / tot for k, j in enumerate(P)}
        else:
            pi = {j: 1.0 / len(P) for j in P}
        li.append(-sum(pi[j] * logp[pos_of[j]] for j in P))
        kappa.append(rho[i] if anchor_weight else 1.0)
        pi_all.append(pi)
    ksum = sum(kappa)
    if ksum > 0:
        loss = sum((k / ksum) * l for k, l in zip(kappa, li))
        kappa_n = [k / ksum for k in kappa]
    else:
        loss = sum(l * 0.0 for l in li)
        kappa_n = [0.0] * n
    return loss, kappa_n, pi_all


def _mk_batch(n=8, seed=0):
    """可用的 y/g 组合：保证存在 same-y-diff-g 正样本对与 diff-y 负样本对。"""
    torch.manual_seed(seed)
    y = torch.tensor([0, 0, 0, 1, 1, 1, 0, 1])[:n]
    g = torch.tensor([0, 1, 2, 0, 1, 2, 0, 0])[:n]
    z = F.normalize(torch.randn(n, 16, generator=torch.Generator().manual_seed(seed)), dim=-1)
    return z, y, g


def rc_01_phi_minus_eta_identity():
    x01 = _x01(b=1, seed=101)
    x01[:, :, :, 60:74] = 1.0                              # 造几条结构
    pri = P.pixel_prior(x01)
    lhs = pri["phi"] - pri["eta"]
    rhs = torch.minimum(pri["phi"], pri["local_mean"])
    d = float((lhs - rhs).abs().max())
    frac_isolated = float((pri["phi"] > pri["local_mean"]).float().mean())
    # 逐点：isolated ⇒ φ−η == m；否则 == φ
    iso = pri["phi"] > pri["local_mean"]
    ok_iso = float((lhs[iso] - pri["local_mean"][iso]).abs().max()) if bool(iso.any()) else 0.0
    ok_non = float((lhs[~iso] - pri["phi"][~iso]).abs().max()) if bool((~iso).any()) else 0.0
    rec("rc_01_phi_minus_eta_equals_min_phi_m",
        d < 1e-7 and ok_iso < 1e-7 and ok_non < 1e-7,
        {"max_abs_diff": d, "isolated_fraction": round(frac_isolated, 6),
         "isolated_branch_max_err": ok_iso, "non_isolated_branch_max_err": ok_non})


def rc_02_reliability_range():
    outs = {}
    ok = True
    for tag, x01 in (("random", _x01(b=2, seed=102)),
                     ("constant", torch.full((2, 3, P.IMG, P.IMG), 0.37)),
                     ("saturated", torch.ones(2, 3, P.IMG, P.IMG)),
                     ("inverted", 1.0 - _x01(b=2, seed=103))):
        h = _h(seed=104)
        head = P.PoolingHead("psrg", seed=3)
        pooled, aux = head(h, x01)
        q = RC.structure_support_reliability(aux["attn"], aux["phi"], aux["eta"])
        fin = bool(torch.isfinite(q).all())
        rng = float(q.min()) >= 0.0 and float(q.max()) < 1.0
        outs[tag] = {"min": round(float(q.min()), 8), "max": round(float(q.max()), 8),
                     "finite": fin, "in_unit_interval": bool(rng)}
        ok &= fin and rng
    rho = RC.RC_LOCK["eps_q"] + (1 - RC.RC_LOCK["eps_q"]) * torch.tensor([0.0, 0.5, 0.999])
    rec("rc_02_reliability_in_unit_interval_finite",
        ok and float(rho.min()) > 0.0 and float(rho.max()) <= 1.0,
        {"per_input": outs, "rho": [round(float(v), 6) for v in rho],
         "eps_q": RC.RC_LOCK["eps_q"]})


def rc_03_constant_q_equals_frozen_supcon():
    z, y, g = _mk_batch(8, seed=105)
    z1 = z.clone().requires_grad_(True)
    z2 = z.clone().requires_grad_(True)
    l_ob, d_ob = OB.l_supcon(z1, y, g, 0.07)
    g_ob = torch.autograd.grad(l_ob, z1)[0]
    for qc in (0.0, 0.5, 0.9):
        l_rc, d_rc = RC.rc_supcon(z2, y, g, torch.full((8,), qc), temperature=0.07)
        g_rc = torch.autograd.grad(l_rc, z2, retain_graph=True)[0]
        dl = abs(float(l_ob) - float(l_rc))
        dg = float((g_ob - g_rc).abs().max())
        assert dl < 1e-6 and dg < 1e-6, f"constant q={qc}: dloss={dl} dgrad={dg}"
    rec("rc_03_constant_q_equals_frozen_l_supcon",
        abs(float(l_ob) - float(l_rc)) < 1e-6 and d_ob["n_pos_pairs"] == d_rc["n_pos_pairs"]
        and d_ob["n_neg_pairs"] == d_rc["n_neg_pairs"]
        and d_rc["stop_grad_on_reliability"] is True,
        {"l_supcon": round(float(l_ob), 8), "l_rc_last_q": round(float(l_rc), 8),
         "n_pos": d_rc["n_pos_pairs"], "n_neg": d_rc["n_neg_pairs"],
         "q_values_checked": [0.0, 0.5, 0.9]})


def rc_04_stop_grad_blocks_q_branch():
    tokens, x01 = _h(b=8, seed=106), _x01(b=8, seed=107)
    head = P.PoolingHead("psrg", seed=9)
    pooled, aux = head(tokens, x01)                                # [8, 768]
    q_raw = RC.structure_support_reliability(aux["attn"], aux["phi"], aux["eta"])   # [8]
    leaf = torch.tensor(0.0, requires_grad=True)
    q = (0.1 + 0.8 * torch.sigmoid(leaf)) + 0.0 * q_raw           # [8]，经 leaf 的梯度路径
    metric = torch.nn.Linear(P.DIM, 16)
    z = F.normalize(metric(pooled), dim=-1)
    z, y, g = z, torch.tensor([0, 0, 0, 1, 1, 1, 0, 1]), torch.tensor([0, 1, 2, 0, 1, 2, 0, 0])
    l_rc, d_rc = RC.rc_supcon(z, y, g, q, temperature=0.07)
    l_pool = (pooled ** 2).sum() * 1e-3
    (l_rc + l_pool).backward()
    leaf_grad = None if leaf.grad is None else float(leaf.grad.abs().max())
    u_grad = float(head.u.grad.abs().max()) if head.u.grad is not None else 0.0
    alpha_grad = (float(head.theta_alpha.grad.abs().max())
                  if head.theta_alpha.grad is not None else 0.0)
    metric_grad = float(metric.weight.grad.abs().max()) if metric.weight.grad is not None else 0.0
    rec("rc_04_stop_grad_blocks_q_branch_keeps_psrg_metric",
        (leaf_grad is None or leaf_grad == 0.0) and u_grad > 0 and alpha_grad > 0
        and metric_grad > 0 and d_rc["stop_grad_on_reliability"] is True,
        {"q_branch_max_grad": leaf_grad, "pooling_u_max_grad": round(u_grad, 10),
         "pooling_alpha_max_grad": round(alpha_grad, 10),
         "metric_head_max_grad": round(metric_grad, 10),
         "q_requires_grad_before": bool(q.requires_grad)})


def rc_05_low_reliability_anchor_downweighted():
    z, y, g = _mk_batch(8, seed=108)
    q_hi = torch.full((8,), 0.95)
    q_mix = torch.tensor([0.95, 0.95, 0.05, 0.95, 0.05, 0.95, 0.95, 0.05])
    z1, z2 = z.clone().requires_grad_(True), z.clone().requires_grad_(True)
    l_hi, d_hi = RC.rc_supcon(z1, y, g, q_hi)
    l_mix, d_mix = RC.rc_supcon(z2, y, g, q_mix)
    ref_loss, kappa_ref, _pi = _rc_ref(z, y, g, q_mix)
    g_hi = torch.autograd.grad(l_hi, z1)[0]
    g_mix = torch.autograd.grad(l_mix, z2)[0]
    # 低可靠性 Anchor（q=0.05）梯度范数严格小于高可靠性的同批对照
    low = [i for i in range(8) if float(q_mix[i]) < 0.5]
    n_lo_hi = sum(float(g_hi[i].norm()) for i in low) / len(low)
    n_lo_mix = sum(float(g_mix[i].norm()) for i in low) / len(low)
    kappa_ok = all(kappa_ref[i] < kappa_ref[j]
                   for i in low for j in range(8) if float(q_mix[j]) > 0.5)
    rec("rc_05_low_reliability_anchor_downweighted",
        float((l_mix - ref_loss).abs()) < 1e-6 and n_lo_mix < n_lo_hi and kappa_ok
        and d_mix["ess_anchor_ratio"] < d_hi["ess_anchor_ratio"],
        {"loss_vs_ref": round(float((l_mix - ref_loss).abs()), 12),
         "low_q_anchor_grad_norm_uniform_q": round(n_lo_hi, 8),
         "low_q_anchor_grad_norm_mixed_q": round(n_lo_mix, 8),
         "kappa_monotone_with_q": kappa_ok,
         "ess_ratio_uniform": d_hi["ess_anchor_ratio"],
         "ess_ratio_mixed": d_mix["ess_anchor_ratio"]})


def rc_06_low_reliability_positive_downweighted():
    # 单个 Anchor 的两个正样本：q 差 100 倍 ⇒ π 比 == sqrt(ρ 比)
    z = F.normalize(torch.randn(6, 16, generator=torch.Generator().manual_seed(109)), dim=-1)
    # y = [0,0,0,1,1,1], g = [0,1,2,0,1,2]：anchor 0 的正样本 = {1, 2}（恰 2 个）
    y = torch.tensor([0, 0, 0, 1, 1, 1])
    g = torch.tensor([0, 1, 2, 0, 1, 2])
    q = torch.tensor([0.9, 0.9, 0.05, 0.9, 0.9, 0.9])
    loss, diag = RC.rc_supcon(z, y, g, q)
    _l, kappa, pi = _rc_ref(z, y, g, q)
    eps = RC.RC_LOCK["eps_q"]
    rho = [eps + (1 - eps) * float(v) for v in q]
    p_of_0 = pi[0]                                     # anchor 0 的两个正样本 {1, 2}
    assert len(p_of_0) == 2, f"RC-06 需要 2 个正样本，实得 {len(p_of_0)}"
    ratio_obs = max(float(v) for v in p_of_0.values()) / min(float(v) for v in p_of_0.values())
    ratio_exp = math.sqrt(max(rho[1], rho[2]) / min(rho[1], rho[2]))
    # 关闭正样本层 ⇒ q 完全不影响损失
    l_off = RC.rc_supcon(z, y, g, q, positive_weight=False, anchor_weight=False)[0]
    l_off2 = RC.rc_supcon(z, y, g, torch.full((6,), 0.5),
                          positive_weight=False, anchor_weight=False)[0]
    rec("rc_06_low_reliability_positive_downweighted",
        abs(ratio_obs - ratio_exp) < 1e-6 and abs(float((loss - _l).abs())) < 1e-6
        and abs(float(l_off) - float(l_off2)) < 1e-9 and ratio_obs > 1.0,
        {"pi_ratio_observed": round(ratio_obs, 6), "pi_ratio_expected_sqrt_rho": round(ratio_exp, 6),
         "loss_vs_ref": round(float((loss - _l).abs()), 12),
         "positive_weight_off_ignores_q": round(abs(float(l_off) - float(l_off2)), 12)})


def rc_07_single_positive_anchor_still_downweighted():
    z = F.normalize(torch.randn(4, 16, generator=torch.Generator().manual_seed(110)), dim=-1)
    y = torch.tensor([0, 0, 1, 1])
    g = torch.tensor([0, 1, 0, 1])                     # 每个 Anchor 恰好 1 个正样本
    q_hi = torch.full((4,), 0.9)
    q_low = torch.tensor([0.05, 0.9, 0.9, 0.9])
    l_hi, d_hi = RC.rc_supcon(z, y, g, q_hi)
    l_low, d_low = RC.rc_supcon(z, y, g, q_low)
    l_off = RC.rc_supcon(z, y, g, q_low, anchor_weight=False)[0]
    l_off2 = RC.rc_supcon(z, y, g, q_hi, anchor_weight=False)[0]
    pi_all_one = all(len(v) == 1 for v in _rc_ref(z, y, g, q_low)[2] if v)
    rec("rc_07_single_positive_anchor_still_downweighted",
        bool(l_low < l_hi) and abs(float(l_off) - float(l_off2)) < 1e-9 and pi_all_one
        and d_low["kappa"]["min"] < d_hi["kappa"]["min"],
        {"loss_q_high": round(float(l_hi), 8), "loss_q_low": round(float(l_low), 8),
         "loss_anchor_weight_off_low": round(float(l_off), 8),
         "loss_anchor_weight_off_high": round(float(l_off2), 8),
         "kappa_min_high_q": d_hi["kappa"]["min"], "kappa_min_low_q": d_low["kappa"]["min"],
         "pi_all_single": pi_all_one})


def rc_08_no_valid_positive_differentiable_zero():
    z = F.normalize(torch.randn(6, 16, generator=torch.Generator().manual_seed(111)),
                    dim=-1).requires_grad_(True)
    y = torch.arange(6)                                # 全类唯一 ⇒ 无 same-y 对
    g = torch.zeros(6, dtype=torch.long)
    loss, diag = RC.rc_supcon(z, y, g, torch.full((6,), 0.7))
    loss.backward()
    grad_zero = bool((z.grad.abs() < 1e-12).all())
    rec("rc_08_no_valid_positive_differentiable_zero",
        float(loss) == 0.0 and loss.requires_grad and grad_zero
        and diag["n_valid_anchors"] == 0 and diag["no_pos_batch"] == 1.0,
        {"loss": float(loss), "requires_grad": bool(loss.requires_grad),
         "grad_all_zero": grad_zero, "n_valid_anchors": diag["n_valid_anchors"],
         "no_pos_batch": diag["no_pos_batch"]})


def rc_09_same_group_always_excluded():
    z = F.normalize(torch.randn(6, 16, generator=torch.Generator().manual_seed(112)), dim=-1)
    # 同组同类：y=[0,0,1,1,2,2], g=[0,0,1,1,2,2] ⇒ 所有 same-y 对都同组
    y_same = torch.tensor([0, 0, 1, 1, 2, 2])
    g_same = torch.tensor([0, 0, 1, 1, 2, 2])
    l_same, d_same = RC.rc_supcon(z, y_same, g_same, torch.full((6,), 0.6))
    # 混合：另有跨组同类对
    y_mix = torch.tensor([0, 0, 0, 1, 1, 1])
    g_mix = torch.tensor([0, 1, 2, 0, 1, 2])
    l_mix, d_mix = RC.rc_supcon(z, y_mix, g_mix, torch.full((6,), 0.6))
    # 解析计数：每个 i 的正样本数 = (同 y 且异 g 的个数)
    n_pos_exp = sum(int(((y_mix == y_mix[i]) & (g_mix != g_mix[i])).sum()) for i in range(6))
    n_neg_exp = sum(int(((y_mix != y_mix[i]) & (g_mix != g_mix[i])).sum()) for i in range(6))
    n_neg_same_exp = sum(int(((y_same != y_same[i]) & (g_same != g_same[i])).sum())
                         for i in range(6))
    rec("rc_09_same_group_always_excluded",
        float(l_same) == 0.0 and d_same["n_pos_pairs"] == 0
        and d_same["n_neg_pairs"] == n_neg_same_exp
        and d_mix["n_pos_pairs"] == n_pos_exp and d_mix["n_neg_pairs"] == n_neg_exp,
        {"same_group_only_loss": float(l_same), "same_pos": d_same["n_pos_pairs"],
         "same_neg": d_same["n_neg_pairs"], "same_neg_expected": n_neg_same_exp,
         "mixed_pos": d_mix["n_pos_pairs"],
         "mixed_pos_expected": n_pos_exp, "mixed_neg": d_mix["n_neg_pairs"],
         "mixed_neg_expected": n_neg_exp})


class _ProvFlipA:
    """只在 **Stream A 位置** 上扰动像素的 provider（用于验证 q 只取 Stream B）。"""

    def __init__(self, base, a_positions, flip: bool):
        self.base = base
        self.a = set(int(p) for p in a_positions)
        self.flip = bool(flip)

    def __call__(self, positions):
        u8 = self.base(positions)
        if self.flip:
            for k, p in enumerate(np.asarray(positions).tolist()):
                if int(p) in self.a:
                    u8[k] = torch.flip(u8[k], dims=[-1])
        return u8


def rc_10_stream_b_alignment():
    sd = {"qy": np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64), "n": 8,
          "qgrp": np.array([f"g{i}" for i in range(8)]), "qsrc": np.array(["s"] * 8),
          "fo": np.array(["X"] * 8), "qry": np.arange(8), "labels": [0, 1],
          "y_img": np.array([0, 1, 0, 1, 0, 1, 0, 1]), "fixture": "synthetic"}
    base = OB.make_provider("synthetic", sd, 0)
    # 两个 batch 都用 A={0..3}、B={4..7}：保证扰动恒只落在 Stream A，且 LoRA-A 在第二批有梯度
    pairs = [(np.arange(0, 4), np.arange(4, 8))] * 2
    schedule = {"train_pos": np.arange(8), "schedule_hash": "sched-rc10",
                "epochs": [{"epoch": 1, "pairs": pairs, "n_batches": 2, "batch_id_hash": "h"}]}
    cfg = {"arm": "e4_psrg_rc_supcon", "seed": 42, "device": "cpu", "bs": 32,
           "max_epochs": 1, "patience": 3, "min_delta": 1e-3, "augment": True,
           "hyperparams": {"lr_head": 1e-3, "tau": 1.0}}
    outs = []
    for flip in (False, True):
        bb, heads, _m = P.build_model_e4("exp_001c", "cpu", "e4_psrg_rc_supcon",
                                         backbone_kind="tiny", seed=31, n_cls=2)
        prov = _ProvFlipA(base, np.arange(0, 4), flip)
        o = E4.train_arm_e4(cfg, bb, heads, schedule, prov, sd, np.arange(8), [0, 1],
                            guard=None, va_pos=None)
        outs.append(o)
    rc0, rc1 = outs[0]["lora_diag"]["rc"], outs[1]["lora_diag"]["rc"]
    # 首 batch 归因：A 侧扰动**不得**影响 Stream B 的 RC 损失与 q
    l_main0 = float(outs[0]["lora_diag"]["first_l_main"])
    l_main1 = float(outs[1]["lora_diag"]["first_l_main"])
    d_aux = abs(rc0["l_aux_first"] - rc1["l_aux_first"])
    d_q = abs(rc0["q_first"] - rc1["q_first"])
    rec("rc_10_stream_b_alignment",
        rc0 is not None and d_aux < 1e-12 and d_q < 1e-12
        and abs(l_main0 - l_main1) > 1e-8
        and rc0["q_n"] == 4 and rc0["q_source"] == "stream_b",
        {"rc_l_aux_first_A_flip": rc0["l_aux_first"],
         "rc_l_aux_first_A_orig": rc1["l_aux_first"], "delta_rc_loss": d_aux,
         "rc_q_first_flip": rc0["q_first"], "rc_q_first_orig": rc1["q_first"],
         "delta_q": d_q, "l_main_first_flip": round(l_main0, 10),
         "l_main_first_orig": round(l_main1, 10),
         "l_main_first_delta": abs(l_main0 - l_main1),
         "q_n": rc0["q_n"], "q_source": rc0["q_source"]})


def rc_11_psrg_rc_param_count():
    arm = "e4_psrg_rc_supcon"
    spec_ok = P.ARM_SPECS.get(arm) == ("psrg", "rc_supcon")
    bb, heads, meta = P.build_model_e4("exp_001c", "cpu", arm, backbone_kind="tiny",
                                       seed=41, n_cls=6)
    n = int(meta["n_pooling_params"])
    cfg = E4.load_config_e4()
    cfg_ok = (arm in cfg["arms"] and cfg["arm_aux"].get(arm) == "rc_supcon"
              and cfg["arm_pooling"].get(arm) == "psrg")
    rec("rc_11_psrg_rc_param_count_771",
        spec_ok and n == 771 == P.POOL_PARAM_COUNTS["psrg"] and cfg_ok
        and heads.n_pooling_params() == 771,
        {"arm": arm, "pool_mode": P.ARM_SPECS[arm][0], "aux_kind": P.ARM_SPECS[arm][1],
         "n_pooling_params": n, "locked": P.POOL_PARAM_COUNTS["psrg"], "config_wired": cfg_ok})


def rc_12_lora_pooling_metric_real_updates():
    sd = {"qy": np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64), "n": 8,
          "qgrp": np.array([f"g{i}" for i in range(8)]), "qsrc": np.array(["s"] * 8),
          "fo": np.array(["X"] * 8), "qry": np.arange(8), "labels": [0, 1],
          "y_img": np.array([0, 1, 0, 1, 0, 1, 0, 1]), "fixture": "synthetic"}
    prov = OB.make_provider("synthetic", sd, 0)
    pairs = [(np.arange(0, 4), np.arange(4, 8)), (np.arange(4, 8), np.arange(0, 4))]
    schedule = {"train_pos": np.arange(8), "schedule_hash": "sched-rc12",
                "epochs": [{"epoch": 1, "pairs": pairs, "n_batches": 2, "batch_id_hash": "h"}]}
    cfg = {"arm": "e4_psrg_rc_supcon", "seed": 43, "device": "cpu", "bs": 32,
           "max_epochs": 1, "patience": 3, "min_delta": 1e-3, "augment": True,
           "hyperparams": {"lr_head": 1e-3, "tau": 1.0}}
    bb, heads, _m = P.build_model_e4("exp_001c", "cpu", "e4_psrg_rc_supcon",
                                     backbone_kind="tiny", seed=37, n_cls=2)
    o = E4.train_arm_e4(cfg, bb, heads, schedule, prov, sd, np.arange(8), [0, 1],
                        guard=None, va_pos=None)
    d = o["lora_diag"]
    lora_ok = (d["n_lora_tensors"] == 4
               and all(v["grad_mean"] > 0 and v["delta_norm"] > 0
                       for v in d["lora_tensors"].values()))
    pool_ok = d["pool_all_updated"] is True and d["n_pooling_params"] == 771
    metric_delta = float(d["head_param_delta_norm"].get("metric.weight", 0.0))
    cls_delta = float(d["head_param_delta_norm"].get("cls.weight", 0.0))
    rc_diag = d["rc"]
    rec("rc_12_lora_pooling_metric_real_updates",
        lora_ok and pool_ok and metric_delta > 0 and cls_delta > 0
        and rc_diag is not None and rc_diag["stop_grad_on_reliability"] is True
        and rc_diag["version"] == RC.RC_VERSION,
        {"n_lora_tensors": d["n_lora_tensors"],
         "lora_grad_delta": {k.split(".")[-2]: {"grad": v["grad_mean"],
                                                "delta": v["delta_norm"]}
                             for k, v in d["lora_tensors"].items()},
         "pooling_updated": d["pool_all_updated"], "n_pooling_params": d["n_pooling_params"],
         "metric_head_delta": metric_delta, "cls_head_delta": cls_delta,
         "rc_loss_mean": rc_diag["l_aux_mean"], "rc_ess_ratio": rc_diag["ess_anchor_ratio_mean"],
         "rc_stop_grad": rc_diag["stop_grad_on_reliability"]})


def t_rc_all():
    rc_01_phi_minus_eta_identity()
    rc_02_reliability_range()
    rc_03_constant_q_equals_frozen_supcon()
    rc_04_stop_grad_blocks_q_branch()
    rc_05_low_reliability_anchor_downweighted()
    rc_06_low_reliability_positive_downweighted()
    rc_07_single_positive_anchor_still_downweighted()
    rc_08_no_valid_positive_differentiable_zero()
    rc_09_same_group_always_excluded()
    rc_10_stream_b_alignment()
    rc_11_psrg_rc_param_count()
    rc_12_lora_pooling_metric_real_updates()


def main() -> int:
    print("=== EXP022 E4 PSRG + RC-SupCon 纯 CPU 合成测试（26 项）===", flush=True)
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
        t_rc_all()
    finally:
        PA.load_real_u8 = orig_read
        shutil.rmtree(tmp, ignore_errors=True)
    res["meta"]["real_image_reads"] = int(OB.REAL_READ_COUNTER["calls"])
    res["meta"]["gpu_bytes"] = int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else 0
    res["pooling_param_report"] = P.param_report()
    n = sum(1 for v in res.values() if isinstance(v, dict) and "PASS" in v)
    nok = sum(1 for v in res.values() if isinstance(v, dict) and v.get("PASS"))
    res["verdict"] = "PASS" if (nok == n == 26 and res["meta"]["real_image_reads"] == 0) else "FAIL"
    res["meta"]["json_strict"] = {"allow_nan": False, "n_tests": n}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, allow_nan=False) + "\n",
                   encoding="utf-8")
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
