#!/usr/bin/env python3
"""Gate E4-C · 真实开发数据机理诊断（只读；仅用各折 Inner Train/Val，绝不读 Outer 测试折）。

纯 CPU 优先；如 --device cuda:0 则仅 **FP32 前向推理（torch.no_grad）**，无反向/无参数更新，
并记录 GPU 前向墙钟（硬上限 3600s）。eps_q=0.1、stop-grad、冻结 Group Mask 全部沿用冻结实现。

输出三项：
1) Stream B 覆盖度（4 个外折各自的 Inner Train 并集）
2) PSRG 结构汇聚与 q(x) 机理（uniform / pixel-only / full PSRG 三组；真实 4 类 + 合成扰动 + 单来源尾类）
3) RC-SupCon 权重诊断（冻结采样器真实 Stream B batch：rho/kappa/pi 分布、ESS、集中度、无正样本比例）
"""
import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E4DIR = HERE.parent
sys.path.insert(0, str(E4DIR))
sys.path.insert(0, str(E4DIR.parent / "exp_020_cross_carrier_repr"))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import stage1_v2 as S1  # noqa: E402
import exp022_optionb_runner as OB  # noqa: E402
import exp022_runner as R  # noqa: E402
import exp022_pixel_augment as PA  # noqa: E402
import exp022_e4_psrg as P  # noqa: E402
import exp022_e4_rc_supcon as RC  # noqa: E402

FOLDS = ["X", "G", "H", "L"]
SEEDS = [42, 43, 44]
EPS_Q = 0.1
FOCUS_ZERO = [107, 126, 209]


def stats(v, pcts=True):
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None, "p10": None,
                "median": None, "p90": None}
    out = {"n": int(v.size), "mean": round(float(v.mean()), 6),
           "std": round(float(v.std(ddof=0)), 6), "min": round(float(v.min()), 6),
           "max": round(float(v.max()), 6)}
    if pcts:
        out.update({"p10": round(float(np.percentile(v, 10)), 6),
                    "median": round(float(np.median(v)), 6),
                    "p90": round(float(np.percentile(v, 90)), 6)})
    return out


def gini(w):
    w = np.sort(np.asarray(w, dtype=np.float64))
    n = w.size
    if n == 0:
        return None
    s = w.sum()
    if s <= 0:
        return None
    idx = np.arange(1, n + 1)
    return float((2.0 * (idx * w).sum()) / (n * s) - (n + 1.0) / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json-out", required=True)
    ap.add_argument("--md-out", required=True)
    ap.add_argument("--max-gpu-sec", type=float, default=3600.0)
    a = ap.parse_args()
    dev = a.device
    use_gpu = str(dev).startswith("cuda")
    if use_gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(dev)
    t_start = time.perf_counter()
    report = {"meta": {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "device": dev,
                       "torch": torch.__version__, "numpy": np.__version__,
                       "data_boundary": "只用各外折 Inner Train（3 轮 train_ids 并集，⊆ dev sources）与 Inner Val"
                                        "；绝不读取 Outer 测试折"},
              "eps_q": EPS_Q, "focus_zero": FOCUS_ZERO}

    # ---------------- data ----------------
    sd = dict(S1.load_split_raw())
    qy = np.asarray(sd["qy"]).astype(np.int64)
    fo = np.asarray(sd["fo"])
    qgrp = np.asarray([str(x) for x in sd["qgrp"].tolist()], dtype=object)
    labels = np.asarray(sd["labels"]).astype(np.int64)
    buckets = S1.frozen_buckets(qy)
    tail30 = set(int(c) for c in buckets["tail"])
    tail27 = tail30 - set(FOCUS_ZERO)
    split = S1.reconstruct_splits(sd)
    inner_idx = R.inner_index(split)
    outer = {f: R.outer_entry(split, f) for f in FOLDS}

    inner_union = {}
    for f in FOLDS:
        u = set()
        for r in range(3):
            u |= set(int(x) for x in inner_idx[(f, r)]["train_ids"])
        inner_union[f] = np.array(sorted(u), dtype=np.int64)
        assert not (set(inner_union[f].tolist()) & set(int(x) for x in outer[f]["outer_ids"])), f
    print("[diag] inner_union sizes:", {f: int(len(inner_union[f])) for f in FOLDS}, flush=True)

    # ---------------- 1) Stream B coverage ----------------
    cov = {}
    for f in FOLDS:
        tr = inner_union[f]
        pool = defaultdict(lambda: defaultdict(list))
        for p in tr:
            pool[int(qy[p])][str(fo[p])].append(int(p))
        support = {c: len(v) for c, v in pool.items()}
        nsrc = {c: len(d) for c, d in pool.items()}
        cls_present = sorted(pool.keys())
        eligible = sorted(c for c in cls_present if nsrc[c] >= 2)
        single = sorted(c for c in cls_present if nsrc[c] == 1)
        single_tail = sorted(set(single) & tail30)
        single_tail27 = sorted(set(single) & tail27)
        n_tr = int(len(tr))
        elig_samples = int(sum(support[c] for c in eligible))
        single_samples = int(sum(support[c] for c in single))
        # frozen sampler: one epoch of Stream B (seed 42)
        sampler = OB.DualStreamSamplerOB(tr, qy, fo, 42)
        batches = sampler.stream_b()
        cls_draws = defaultdict(int)
        n_rows = 0
        for b in batches:
            for p in b:
                cls_draws[int(qy[p])] += 1
                n_rows += 1
        sampled_classes = sorted(cls_draws.keys())
        never_sampled = sorted(set(cls_present) - set(sampled_classes))
        cov[f] = {
            "n_inner_train": n_tr, "n_classes_present": len(cls_present),
            "support": stats([support[c] for c in cls_present]),
            "n_sources_hist": {k: sum(1 for c in cls_present if nsrc[c] == k) for k in (1, 2, 3, 4)},
            "streamB_eligible_classes": len(eligible),
            "streamB_eligible_ratio_classes": round(len(eligible) / max(len(cls_present), 1), 4),
            "streamB_eligible_samples": elig_samples,
            "streamB_eligible_ratio_samples": round(elig_samples / max(n_tr, 1), 4),
            "single_source_classes": len(single),
            "single_source_ratio_classes": round(len(single) / max(len(cls_present), 1), 4),
            "single_source_samples": single_samples,
            "single_source_tail30": len(single_tail), "single_source_tail30_classes": single_tail,
            "single_source_tail27": len(single_tail27),
            "single_source_classes_list": single,
            "sampler_epoch_seed42": {
                "n_batches": len(batches), "n_rows": n_rows,
                "n_classes_sampled": len(sampled_classes),
                "never_sampled_classes": never_sampled,
                "never_sampled_all_single_source": set(never_sampled) <= set(single),
                "class_draw_freq": {str(c): int(cls_draws.get(c, 0)) for c in eligible},
                "class_draw_freq_stats": stats(list(cls_draws.values())),
            },
        }
    report["stream_b_coverage"] = cov

    # ---------------- 2) PSRG / q ----------------
    u8all = np.load(Path(S1.IMG_CACHE), mmap_mode="r")
    N = int(len(qy))
    head = P.PoolingHead("psrg", dim=P.DIM, seed=0).to(dev).eval()
    M, V = head.u.to(dev), None
    a_val, c_val = float(head.a_tensor().detach()), float(head.c_tensor().detach())
    a_val = 1.0 if a_val is None else a_val
    c_val = 0.5 if c_val is None else c_val
    bb, binfo = R.build_backbone("exp_001c", OB.LOCK_OB["lora_r"], dev=dev)
    bb.eval()
    q_uniform = np.zeros(N); q_pixel = np.zeros(N); q_psrg = np.zeros(N); psi_abs = np.zeros(N)
    phi_mean = np.zeros(N); eta_mean = np.zeros(N); ink = np.zeros(N); bg_tex = np.zeros(N)
    t_fwd0 = time.perf_counter()
    bs = 64 if not use_gpu else 128
    for s in range(0, N, bs):
        idx = np.arange(s, min(s + bs, N))
        u8 = torch.from_numpy(np.stack([np.asarray(u8all[int(p)], dtype=np.uint8) for p in idx]))
        x01 = PA.u8_to_pixels(u8, dev)
        with torch.no_grad():
            pri = P.pixel_prior(x01)
            phi, eta = pri["phi"], pri["eta"]
            x_n = PA.normalize(x01.clone(), dev)
            o = bb(x_n, return_patches=True)
            tok = o["patches"] if isinstance(o, dict) else o
            psi = F.layer_norm(tok, (P.DIM,), weight=None, bias=None) @ head.u.to(dev)
            r_b = psi + a_val * phi - c_val * eta
            r_p = a_val * phi - c_val * eta
            w_b = torch.softmax(r_b / 1.0, dim=-1)
            w_p = torch.softmax(r_p / 1.0, dim=-1)
            dif = phi - eta
            qu = dif.mean(-1)
            qp = (w_p * dif).sum(-1)
            qb = (w_b * dif).sum(-1)
            # image stats
            suf = (u8.to(dev).float() / 255.0)
            ink_b = (suf < 0.5).float().mean(dim=(1, 2))
            g = suf.unsqueeze(1)
            hp = g - F.avg_pool2d(g, kernel_size=3, stride=1, padding=1)
            mask = (g >= 0.75).float()
            num = (hp * hp * mask).sum(dim=(1, 2, 3))
            den = mask.sum(dim=(1, 2, 3)).clamp_min(1.0)
            bg_b = torch.sqrt(num / den)
        q_uniform[idx] = qu.cpu().numpy(); q_pixel[idx] = qp.cpu().numpy()
        q_psrg[idx] = qb.cpu().numpy(); psi_abs[idx] = psi.abs().mean(1).cpu().numpy()
        phi_mean[idx] = phi.mean(1).cpu().numpy(); eta_mean[idx] = eta.mean(1).cpu().numpy()
        ink[idx] = ink_b.cpu().numpy(); bg_tex[idx] = bg_b.cpu().numpy()
    t_fwd = time.perf_counter() - t_fwd0
    print("[diag] forward+prior done %.1fs" % t_fwd, flush=True)

    P50_ink, P10_ink = np.percentile(ink, 50), np.percentile(ink, 10)
    P90_bg = np.percentile(bg_tex, 90)
    P50_bg = np.percentile(bg_tex, 50)
    grp = {
        "all_dev": np.arange(N),
        "clear_stroke": np.where((ink >= P50_ink) & (bg_tex < P50_bg))[0],
        "sparse_stroke": np.where(ink <= P10_ink)[0],
        "hf_bg_texture": np.where(bg_tex >= P90_bg)[0],
    }

    def qblock(ids):
        return {"n": int(len(ids)),
                "phi_mean": stats(phi_mean[ids]), "eta_mean": stats(eta_mean[ids]),
                "q_uniform": stats(q_uniform[ids]), "q_pixel_prior": stats(q_pixel[ids]),
                "q_full_psrg": stats(q_psrg[ids]),
                "psi_abs_mean": stats(psi_abs[ids])}

    qrep = {"thresholds": {"ink_P10": round(float(P10_ink), 6), "ink_P50": round(float(P50_ink), 6),
                           "bg_texture_P50": round(float(P50_bg), 6), "bg_texture_P90": round(float(P90_bg), 6)},
            "a0": round(a_val, 6), "c0": round(c_val, 6),
            "weights": {"uniform": "w_i = 1/256",
                        "pixel_prior": "w = softmax((a0*phi - c0*eta)/1.0)（纯像素结构先验，无语义项）",
                        "full_psrg": "w = softmax((psi + a0*phi - c0*eta)/1.0)；psi = LN0(tokens)·u（u 为 E4 初始化 N(0,0.01^2)）"},
            "groups": {g: qblock(ids) for g, ids in grp.items()}}

    # 合成扰动（在全部 dev 样本上，确定性）
    rng = np.random.default_rng(20270102)
    syn_ids = np.arange(N)
    res_syn = {}
    for kind in ("synth_bg_texture", "synth_noise"):
        qu = np.zeros(N); qp = np.zeros(N); qb = np.zeros(N)
        ph = np.zeros(N); et = np.zeros(N)
        for s in range(0, N, bs):
            idx = np.arange(s, min(s + bs, N))
            u8 = np.stack([np.asarray(u8all[int(p)], dtype=np.uint8) for p in idx]).astype(np.float32)
            g = u8 / 255.0
            yy, xx = np.mgrid[0:224, 0:224]
            if kind == "synth_bg_texture":
                pat = 0.5 + 0.5 * np.sin(2 * np.pi * xx / 8.0) * np.sin(2 * np.pi * yy / 8.0)
                add = (g >= 0.75) * (pat - 0.5) * 2 * 0.12 * 255.0
                u8m = np.clip(u8 + add, 0, 255)
            else:
                nz = rng.normal(0, 0.10 * 255.0, size=(len(idx), 224))
                u8m = np.clip(u8 + nz[:, :, None], 0, 255)
            ut = torch.from_numpy(u8m.astype(np.uint8))
            x01 = PA.u8_to_pixels(ut, dev)
            with torch.no_grad():
                pri = P.pixel_prior(x01); phi, eta = pri["phi"], pri["eta"]
                x_n = PA.normalize(x01.clone(), dev)
                o = bb(x_n, return_patches=True)
                tok = o["patches"] if isinstance(o, dict) else o
                psi = F.layer_norm(tok, (P.DIM,), weight=None, bias=None) @ head.u.to(dev)
                r_b = psi + a_val * phi - c_val * eta
                r_p = a_val * phi - c_val * eta
                w_b = torch.softmax(r_b, dim=-1); w_p = torch.softmax(r_p, dim=-1)
                dif = phi - eta
                qu[idx] = dif.mean(-1).cpu().numpy()
                qp[idx] = (w_p * dif).sum(-1).cpu().numpy()
                qb[idx] = (w_b * dif).sum(-1).cpu().numpy()
                ph[idx] = phi.mean(1).cpu().numpy(); et[idx] = eta.mean(1).cpu().numpy()
        res_syn[kind] = {"phi_mean": stats(ph), "eta_mean": stats(et),
                         "q_uniform": stats(qu), "q_pixel_prior": stats(qp), "q_full_psrg": stats(qb)}
    # 纯随机噪声图像（n=1024）
    rn = 1024
    u8r = torch.from_numpy(rng.integers(0, 256, size=(rn, 224, 224), dtype=np.uint8))
    with torch.no_grad():
        x01 = PA.u8_to_pixels(u8r, dev); pri = P.pixel_prior(x01)
        phi, eta = pri["phi"], pri["eta"]; dif = phi - eta
        q_u = dif.mean(-1); w_p = torch.softmax(a_val * phi - c_val * eta, dim=-1)
        q_p = (w_p * dif).sum(-1)
        tok = (bb(PA.normalize(x01.clone(), dev), return_patches=True))
        tok = tok["patches"] if isinstance(tok, dict) else tok
        psi = F.layer_norm(tok, (P.DIM,), weight=None, bias=None) @ head.u.to(dev)
        q_b = (torch.softmax(psi + a_val * phi - c_val * eta, dim=-1) * dif).sum(-1)
    res_syn["pure_random_noise"] = {"n": rn, "phi_mean": stats(phi.mean(1).cpu().numpy()),
                                    "eta_mean": stats(eta.mean(1).cpu().numpy()),
                                    "q_uniform": stats(q_u.cpu().numpy()),
                                    "q_pixel_prior": stats(q_p.cpu().numpy()),
                                    "q_full_psrg": stats(q_b.cpu().numpy())}
    qrep["synthetic"] = res_syn
    qrep["paired_gain_vs_clean"] = {
        "synth_bg_texture_minus_orig_full_psrg_mean": round(
            float(res_syn["synth_bg_texture"]["q_full_psrg"]["mean"] - qrep["groups"]["all_dev"]["q_full_psrg"]["mean"]), 6),
        "synth_noise_minus_orig_full_psrg_mean": round(
            float(res_syn["synth_noise"]["q_full_psrg"]["mean"] - qrep["groups"]["all_dev"]["q_full_psrg"]["mean"]), 6),
    }
    # 单来源尾类（进不了 Stream B）：Stream A 的 q 分布
    sst_info = {}
    for f in FOLDS:
        tr = inner_union[f]
        pool = defaultdict(lambda: defaultdict(list))
        for p in tr:
            pool[int(qy[p])][str(fo[p])].append(int(p))
        single = [c for c in pool if len(pool[c]) == 1]
        st = [c for c in single if c in tail30]
        pos_ids = [p for c in st for ps in pool[c].values() for p in ps]
        sst_info[f] = {"classes": sorted(int(c) for c in st), "n_samples": len(pos_ids),
                       "kappa": "N/A (not Stream-B eligible: single-source)",
                       "pi": "N/A (not Stream-B eligible: single-source)",
                       "q_uniform": stats(q_uniform[pos_ids]) if pos_ids else None,
                       "q_pixel_prior": stats(q_pixel[pos_ids]) if pos_ids else None,
                       "q_full_psrg": stats(q_psrg[pos_ids]) if pos_ids else None,
                       "phi_mean": stats(phi_mean[pos_ids]) if pos_ids else None}
    qrep["single_source_tail_streamA"] = sst_info
    report["psrg_q"] = qrep

    # ---------------- 3) RC stats on real Stream B batches ----------------
    def batch_rc(bpos):
        p_list = [int(x) for x in bpos]
        y = torch.as_tensor([int(qy[p]) for p in p_list], dtype=torch.long)
        g = [str(qgrp[p]) for p in p_list]
        gn = {v: i for i, v in enumerate(sorted(set(g)))}
        gt = torch.as_tensor([gn[v] for v in g], dtype=torch.long)
        qv = torch.as_tensor(q_psrg[p_list], dtype=torch.float32)
        rho = EPS_Q + (1.0 - EPS_Q) * qv
        same_y = y[:, None] == y[None, :]
        same_g = gt[:, None] == gt[None, :]
        eye = torch.eye(len(p_list), dtype=torch.bool)
        pos = same_y & (~same_g) & (~eye)
        neg = (~same_y) & (~same_g) & (~eye)
        npos = pos.sum(1)
        has = npos > 0
        anchor_rho = rho[has]
        kappa = (anchor_rho / anchor_rho.sum()) if float(anchor_rho.sum()) > 0 else None
        pi_vals = []
        if int(has.sum()) > 0:
            sq = torch.sqrt(rho)
            pn = pos.float() * sq.unsqueeze(0)
            pi = pn / pn.sum(1).clamp_min(1e-12).unsqueeze(1)
            pi_vals = pi[pos].numpy()
        ess = (float((anchor_rho.sum() ** 2) / (anchor_rho ** 2).sum())) if int(has.sum()) > 0 and float((anchor_rho ** 2).sum()) > 0 else 0.0
        k_np = kappa.numpy() if kappa is not None else np.zeros(0)
        top = None
        if k_np.size:
            kk = np.sort(k_np)[::-1]
            m = max(1, int(math.ceil(0.10 * kk.size)))
            top = float(kk[:m].sum())
        return {"n": len(p_list), "n_valid_anchor": int(has.sum()), "n_pos_pairs": int(pos.sum()),
                "n_neg_pairs": int(neg.sum()),
                "same_class_same_group_pairs": int((same_y & same_g & (~eye)).sum()),
                "rho_valid": anchor_rho.numpy(), "kappa": k_np, "pi": np.asarray(pi_vals),
                "ess": ess, "ess_ratio": ess / max(int(has.sum()), 1), "no_pos": int(has.sum()) == 0,
                "top10_share": top, "gini": gini(k_np) if k_np.size else None}

    rc_agg = {"per_fold": {}, "pooled": {}}
    all_rho, all_k, all_pi, all_ess, all_essr, all_top, all_gini = [], [], [], [], [], [], []
    n_batches = 0; n_nopos_batch = 0; n_valid = 0; n_rows = 0; excl_sg = 0
    for f in FOLDS:
        for seed in [42]:
            sampler = OB.DualStreamSamplerOB(inner_union[f], qy, fo, seed)
            batches = sampler.stream_b()
            res = []
            for b in batches:
                r = batch_rc(b)
                res.append(r)
                all_rho.append(r["rho_valid"]); all_k.append(r["kappa"]); all_pi.append(r["pi"])
                all_ess.append(r["ess"]); all_essr.append(r["ess_ratio"])
                if r["top10_share"] is not None:
                    all_top.append(r["top10_share"])
                if r["gini"] is not None:
                    all_gini.append(r["gini"])
                n_batches += 1; n_rows += r["n"]; n_valid += r["n_valid_anchor"]
                excl_sg += r["same_class_same_group_pairs"]
                if r["no_pos"]:
                    n_nopos_batch += 1
            rc_agg["per_fold"][f] = {
                "n_batches": len(batches), "n_rows": sum(r["n"] for r in res),
                "n_valid_anchor": sum(r["n_valid_anchor"] for r in res),
                "no_pos_batch_ratio": round(sum(1 for r in res if r["no_pos"]) / max(len(res), 1), 6),
                "ess_anchor": stats([r["ess"] for r in res]),
                "ess_anchor_ratio": stats([r["ess_ratio"] for r in res]),
                "gini": stats([r["gini"] for r in res if r["gini"] is not None]),
                "top10_share": stats([r["top10_share"] for r in res if r["top10_share"] is not None]),
            }
    if all_k:
        K = np.concatenate(all_k); PI = np.concatenate(all_pi) if all_pi else np.zeros(0)
        RHO = np.concatenate(all_rho)
        rc_agg["pooled"] = {
            "n_batches": n_batches, "n_rows": n_rows, "n_valid_anchor": n_valid,
            "no_pos_batch_ratio": round(n_nopos_batch / max(n_batches, 1), 6),
            "rho": stats(RHO), "kappa": stats(K), "pi": stats(PI[PI > 0] if PI.size else PI),
            "gini_of_kappa_per_batch": stats(all_gini),
            "top10_share_of_kappa_per_batch": stats(all_top),
            "ess_anchor_per_batch": stats(all_ess),
            "ess_anchor_ratio_per_batch": stats(all_essr),
            "same_class_same_group_pairs_excluded_total": int(excl_sg),
            "note": "rho/kappa/pi 仅依赖 q（stop-grad reliability）；z 不参与权重统计；冻结掩码 pos/neg 同 OB.l_supcon",
        }
    report["rc_supcon"] = rc_agg

    # ---------------- wall time & meter ----------------
    wall = time.perf_counter() - t_start
    report["wall_sec"] = {"total": round(wall, 2), "forward_and_prior": round(t_fwd, 2)}
    if use_gpu:
        torch.cuda.synchronize(dev)
        report["gpu"] = {"forward_wall_sec": round(wall, 2),
                         "max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(dev)),
                         "max_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(dev)),
                         "gpu_within_budget": wall <= a.max_gpu_sec,
                         "no_backward_no_param_update": True}
    Path(a.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")

    # ---------------- MD ----------------
    L = []
    L.append("# Gate E4-C · 真实开发数据机理诊断（只读；仅 Inner Train/Val）")
    L.append("")
    L.append("- 时间: %s | 设备: %s | 前向+先验墙钟: %.1fs | 总量字墙钟: %.1fs | 无反向/无参数更新" % (
        report["meta"]["at"], dev, t_fwd, wall))
    L.append("- 数据边界：各外折 Inner Train（3 轮 train_ids 并集，⊆ dev sources）；未读任何 Outer 测试折")
    L.append("")
    L.append("## 1. Stream B 覆盖度（各折 Inner Train）")
    L.append("")
    L.append("| fold | n_train | 类数 | 支持均值 | ≥2来源类数(比例) | 单来源类数(比例) | 单来源∩Tail30 | 单来源∩Tail27 | 未进入 StreamB 的类 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for f in FOLDS:
        c = cov[f]
        L.append("| %s | %d | %d | %.1f | %d (%.3f) | %d (%.3f) | %d %s | %d | %d |" % (
            f, c["n_inner_train"], c["n_classes_present"], c["support"]["mean"],
            c["streamB_eligible_classes"], c["streamB_eligible_ratio_classes"],
            c["single_source_classes"], c["single_source_ratio_classes"],
            c["single_source_tail30"], str(c["single_source_tail30_classes"]),
            c["single_source_tail27"],
            len(c["sampler_epoch_seed42"]["never_sampled_classes"])))
    L.append("")
    L.append("## 2. PSRG 结构汇聚与 q(x)（uniform / 纯像素先验 / full PSRG）")
    L.append("")
    L.append("| group | n | φ_mean | η_mean | q_uniform (mean±std) | q_pixel (mean±std) | q_full_psrg (mean±std) |")
    L.append("|---|---|---|---|---|---|---|")
    for g, v in list(qrep["groups"].items()) + list(res_syn.items()):
        n = v.get("n") or v.get("q_full_psrg", {}).get("n")
        L.append("| %s | %s | %.4f | %.4f | %.4f±%.4f | %.4f±%.4f | %.4f±%.4f |" % (
            g, n, v["phi_mean"]["mean"], v["eta_mean"]["mean"],
            v["q_uniform"]["mean"], v["q_uniform"]["std"],
            v["q_pixel_prior"]["mean"], v["q_pixel_prior"]["std"],
            v["q_full_psrg"]["mean"], v["q_full_psrg"]["std"]))
    L.append("")
    L.append("- 阈值: " + json.dumps(qrep["thresholds"], ensure_ascii=False))
    L.append("- 参数量/权重: a0=%.3f c0=%.3f；ψ 尺度（|ψ| 均值）= %.5f（u~N(0,0.01²) 初始化 ⇒ 初始 full PSRG 主要受像素项支配）" % (
        qrep["a0"], qrep["c0"], qrep["groups"]["all_dev"]["psi_abs_mean"]["mean"]))
    L.append("- 配对比: " + json.dumps(qrep["paired_gain_vs_clean"], ensure_ascii=False))
    L.append("- 单来源尾类（Stream A q 分布；κ/π=N/A）：" + json.dumps(
        {f: {"classes": sst_info[f]["classes"], "n_samples": sst_info[f]["n_samples"],
             "q_full_psrg_mean": (sst_info[f]["q_full_psrg"] or {}).get("mean")} for f in FOLDS},
        ensure_ascii=False))
    L.append("")
    L.append("## 3. RC-SupCon 权重（冻结采样器真实 Stream B batch，4 折 × seed 42）")
    L.append("")
    p = rc_agg["pooled"]
    L.append("- n_batches=%d | n_rows=%d | n_valid_anchor=%d | no_pos_batch_ratio=%.4f | 同组排除对数(same class & same group)=%d" % (
        p["n_batches"], p["n_rows"], p["n_valid_anchor"], p["no_pos_batch_ratio"],
        p["same_class_same_group_pairs_excluded_total"]))
    L.append("- ρ: mean %.4f std %.4f [%.4f, %.4f]" % (p["rho"]["mean"], p["rho"]["std"], p["rho"]["min"], p["rho"]["max"]))
    L.append("- κ: mean %.5f std %.5f [%.5f, %.5f] p10 %.5f med %.5f p90 %.5f" % (
        p["kappa"]["mean"], p["kappa"]["std"], p["kappa"]["min"], p["kappa"]["max"],
        p["kappa"]["p10"], p["kappa"]["median"], p["kappa"]["p90"]))
    L.append("- π: mean %.4f std %.4f [%.4f, %.4f] p10 %.4f med %.4f p90 %.4f" % (
        p["pi"]["mean"], p["pi"]["std"], p["pi"]["min"], p["pi"]["max"],
        p["pi"]["p10"], p["pi"]["median"], p["pi"]["p90"]))
    L.append("- ESS_anchor/batch: mean %.2f (±%.2f, min %.1f max %.1f) | ESS_anchor/|A|: mean %.4f (±%.4f)" % (
        p["ess_anchor_per_batch"]["mean"], p["ess_anchor_per_batch"]["std"],
        p["ess_anchor_per_batch"]["min"], p["ess_anchor_per_batch"]["max"],
        p["ess_anchor_ratio_per_batch"]["mean"], p["ess_anchor_ratio_per_batch"]["std"]))
    L.append("- κ Top-10%% 权重占比: mean %.4f ± %.4f | κ Gini: mean %.4f ± %.4f" % (
        p["top10_share_of_kappa_per_batch"]["mean"], p["top10_share_of_kappa_per_batch"]["std"],
        p["gini_of_kappa_per_batch"]["mean"], p["gini_of_kappa_per_batch"]["std"]))
    Path(a.md_out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.md_out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("[diag] wrote", a.json_out, a.md_out)


if __name__ == "__main__":
    main()
