#!/usr/bin/env python3
"""EXP022 VFM-2026 真实 DINOv2(exp_001c) 接线探针 Runner（纯 CPU 校验；本次不启动 GPU）。

两种模式：
  --stage token-diag  : 逐折独立（单折/单轮 Inner Train r0），真实 DINOv2 16×16 patch tokens +
                       配对合成扰动（高频拓片底纹/随机噪声）+ 纯随机噪声 → FreqArtifactTokenPurifier
                       gate_mean / low_ratio / norm_outlier_suppress 分布 + 旧局部梯度代理极性对比。
  --stage fast-probe  : seed=42、Fold X / Fold L 的 Inner r0，5 条递进臂（LoRA→Ortho→+Purify→+Cal→+ConfSpec）
                       同底座/同 5% warmup/同方案 B 增强/同种子初始化顺序；输出 c_eval Macro-F1 与 Tail-30 F1。
所有读取强制经过真实 OuterGuard（outer_ids 零接触），JSON 严格 allow_nan=False。
本次仅纯 CPU（合成微型 ViT + 真实冻结 split 索引）E2E；真实 GPU 运行留待后续 authorize。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("EXP022_VFM_ROOT", "/home/lhdx/r08/exp022_vfm2026_proto"))
OLD = Path("/home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines")
sys.path.insert(0, str(OLD))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import exp022_runner as R  # noqa: E402
import stage1_v2 as S1  # noqa: E402
import exp022_pixel_augment as PA  # noqa: E402
import vfm2026_modules as V  # noqa: E402

SEEDS = [42]
PROBE_FOLDS = ["X", "L"]
ARMS = ["arm0_lora_bs", "arm1_ortho_bs", "arm2_ortho_purify_bs",
        "arm3_ortho_purify_cal_bs", "arm4_full_vfm2026"]
TAU = 1.0
HEAD_LR = 1e-3
BS = 32
ROLL_BS = True

_TINY = None            # 测试钩子：callable(dev)->TinyVFM（确定性，不消耗全局 RNG）
_U8 = None              # 测试钩子：callable(positions)->uint8 [B,224,224]
_DATA_HOOK = None
_TRAIN_LIMIT = None     # 测试用：限制样本数（None=用全部）
_VAL_LIMIT = None
_PER_CLASS = None       # token-diag 每类样本数（None=默认 64）
_EPOCHS = None          # probe epochs（None=默认 2）


def jdump(o, p):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(p) + ".tmp"
    Path(tmp).write_text(json.dumps(o, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def _sha_tensors(pairs):
    h = hashlib.sha256()
    for n, t in sorted(pairs):
        h.update(n.encode("utf-8"))
        h.update(t.detach().cpu().float().contiguous().numpy().tobytes())
    return h.hexdigest()


def _sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


class Data:
    def __init__(self):
        sd = dict(S1.load_split_raw())
        self.qy = np.asarray(sd["qy"]).astype(np.int64)
        self.fo = np.asarray(sd["fo"])
        self.qgrp = np.asarray([str(x) for x in sd["qgrp"].tolist()], dtype=object)
        self.labels = np.asarray(sd["labels"]).astype(np.int64)
        self.buckets = S1.frozen_buckets(self.qy)
        split = S1.reconstruct_splits(sd)
        self.inner_idx = R.inner_index(split)
        self.outer = {f: R.outer_entry(split, f) for f in ["X", "G", "H", "L"]}
        self.n_cls = len(self.labels)

    def inner_train(self, fold, rnd=0):
        return np.asarray(self.inner_idx[(str(fold), int(rnd))]["train_ids"], dtype=np.int64)

    def inner_val(self, fold, rnd=0):
        return np.asarray(self.inner_idx[(str(fold), int(rnd))]["val_ids"], dtype=np.int64)

    def c_eval(self, fold, rnd=0):
        return self.inner_idx[(str(fold), int(rnd))]["C_eval"]

    def outer_ids(self, fold):
        return set(int(x) for x in self.outer[fold]["outer_ids"])


def load_u8(positions):
    if _U8 is not None:
        return _U8([int(p) for p in positions])
    arr = np.load(Path(S1.IMG_CACHE), mmap_mode="r")
    return torch.from_numpy(np.stack([np.asarray(arr[int(p)], dtype=np.uint8) for p in positions]))


class TinyVFM(nn.Module):
    """测试用微型 ViT（768-d，256 tokens；blocks.11.attn.qkv/proj 可被 LoRA/Ortho 包装）。"""

    def __init__(self, dim=768, grid=16, patch=14, seed=999):
        super().__init__()
        st = torch.get_rng_state()
        try:
            torch.manual_seed(int(seed))
            self.dim, self.grid, self.patch = dim, grid, patch
            self.proj = nn.Linear(3, dim)
            blocks = []
            for i in range(12):
                blk = nn.Module()
                if i == 11:
                    attn = nn.Module()
                    attn.qkv = nn.Linear(dim, dim)
                    attn.proj = nn.Linear(dim, dim)
                    blk.attn = attn
                blocks.append(blk)
            self.blocks = nn.ModuleList(blocks)
        finally:
            torch.set_rng_state(st)

    def forward(self, x, return_patches=True):
        B = int(x.shape[0])
        p = x.view(B, 3, self.grid, self.patch, self.grid, self.patch).mean(dim=(3, 5))
        h = self.proj(p.permute(0, 2, 3, 1).reshape(B, self.grid * self.grid, 3))
        blk = self.blocks[11]
        h = h + blk.attn.proj(torch.tanh(blk.attn.qkv(h)))
        return {"patches": h}


def _find_block11(m, depth=0):
    if hasattr(m, "blocks"):
        return m.blocks[11]
    if depth > 8:
        raise RuntimeError("找不到 blocks.11")
    for attr in ("base_model", "model", "module", "backbone"):
        c = getattr(m, attr, None)
        if c is not None and c is not m:
            try:
                return _find_block11(c, depth + 1)
            except RuntimeError:
                pass
    raise RuntimeError("找不到 blocks.11")


def _install_ortho(model, k=8, rank=8):
    """把 blocks.11.attn.qkv / proj 替换为 OrthogonalSubspaceAdapter（冻结原权重，仅残差 A 可训练）。"""
    blk = _find_block11(model)
    blk.attn.qkv = V.OrthogonalSubspaceAdapter(blk.attn.qkv, k=k, rank=rank)
    blk.attn.proj = V.OrthogonalSubspaceAdapter(blk.attn.proj, k=k, rank=rank)
    return model


def _apply_lora(model, seed):
    from peft import LoraConfig, get_peft_model
    lcfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
                      target_modules=["blocks.11.attn.qkv", "blocks.11.attn.proj"])
    m = get_peft_model(model, lcfg)
    for n, p in m.named_parameters():
        p.requires_grad = bool("lora" in n.lower())
    return m


def build_arm(arm, seed, dev, D, fold, rnd=0):
    """返回 dict(model, head, pieces, init_sha256, head_sha256, info)。种子顺序：先冻结骨干→设种子→建可训练层。"""
    if _TINY is not None:
        model = _TINY(dev)
    else:
        model, _ = R.build_backbone("exp_001c", 0, dev)
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(dev)
    R.set_global_seed(int(seed))                    # 建可训练层前强制设种子
    head = nn.Linear(768, D.n_cls).to(dev)          # 统一共享分类头：同 seed 下 5 臂逐字节相同
    pieces = {}
    lora_or_adapter_sha = None
    if arm == "arm0_lora_bs":
        model = _apply_lora(model, seed)
        model.to(dev)
        lora_or_adapter_sha = _sha_tensors([(n, p) for n, p in model.named_parameters() if "lora" in n.lower()])
        purifier = None; calibrator = None; conf = None; proj = None
    else:
        model = _install_ortho(model)
        model.to(dev)
        A = [p for n, p in model.named_parameters() if ".A" in n]
        lora_or_adapter_sha = _sha_tensors([(f"A{i}", t) for i, t in enumerate(A)])
        purifier = None; calibrator = None; conf = None; proj = None
        if arm in ("arm2_ortho_purify_bs", "arm3_ortho_purify_cal_bs", "arm4_full_vfm2026"):
            purifier = V.FreqArtifactTokenPurifier(dim=768, grid=16, seed=int(seed)).to(dev)
        if arm in ("arm3_ortho_purify_cal_bs", "arm4_full_vfm2026"):
            calibrator = V.CrossCarrierRiskBoundedCalibrator(top_k=3, shrink=0.1)
        if arm == "arm4_full_vfm2026":
            proj = nn.Linear(768, 128).to(dev)
            conf = V.ConfusionSpectralProtoLoss(n_cls=D.n_cls, dim=128, tau=0.1, conf_w=0.2,
                                                align_w=1.0, sphere_w=0.1, seed=int(seed)).to(dev)
    tra = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    head_pairs = [(k, v) for k, v in head.state_dict().items()]
    head_sha = _sha_tensors(head_pairs)
    init_pairs = [(f"m.{n}", p) for n, p in tra] + [(f"h.{k}", v) for k, v in head_pairs]
    for nm, mod in (("purifier", purifier), ("proj", proj), ("conf", conf)):
        if mod is not None:
            for k, v in mod.named_parameters():
                init_pairs.append((f"{nm}.{k}", v))
    init_sha = _sha_tensors(init_pairs)
    info = {"arm": arm, "n_trainable_model": int(sum(p.numel() for _n, p in tra)),
            "n_trainable_head": int(sum(p.numel() for p in head.parameters())),
            "n_trainable_total": int(sum(p.numel() for _, p in init_pairs))}
    return {"model": model, "head": head, "purifier": purifier, "calibrator": calibrator,
            "conf": conf, "proj": proj, "init_sha256": init_sha, "head_sha256": head_sha,
            "adapter_or_lora_sha256": lora_or_adapter_sha, "info": info}


def tokens_of(pkg, u8, guard=None, gen=None, norm=((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))):
    if isinstance(u8, dict):
        _p = u8.get("pos")
        pos = None if _p is None else [int(x) for x in _p]
    else:
        pos = None
    if isinstance(u8, dict):
        u = u8["u8"]
    else:
        u = u8
    if guard is not None and pos is not None:
        guard.check(pos)
    try:
        _dev = next(pkg["model"].parameters()).device
    except Exception:
        _dev = torch.device("cpu")
    x = PA.u8_to_pixels(u.to(_dev), _dev)
    if gen is not None:
        x = PA.pixel_augment(x, gen)
    x = PA.normalize(x, x.device, mean=norm[0], std=norm[1])
    o = pkg["model"](x, return_patches=True)
    tok = o["patches"] if isinstance(o, dict) else o
    return tok


def pool_of(pkg, tok):
    if pkg["purifier"] is not None:
        pooled, aux = pkg["purifier"](tok)
        return pooled, aux
    return tok.mean(1), {"gate_mean": None}


def guard_load_u8(positions, guard):
    """图像读取前强制 OuterGuard；记录 checked_batches。"""
    guard.check(list(positions))
    return load_u8(positions)


def guarded_labels(D, positions, guard):
    """标签读取前强制 OuterGuard（禁止先读全量标签再过滤）；统计 label_checks。"""
    if not hasattr(guard, "label_checks"):
        guard.label_checks = 0
    guard.label_checks += 1
    guard.check(list(positions))
    return D.qy[np.asarray(positions, dtype=np.int64)]


def accum_loss_scale(n_mb, n_win_samples):
    """梯度累积样本等权缩放：微批 loss(mean over mb) × (len(mb) / n_win_samples)。"""
    return float(n_mb) / float(max(int(n_win_samples), 1))


# =========================================================================== #
# Stage 1: token-diag
# =========================================================================== #
def _img_stats(u8):
    arr = u8.float() / 255.0
    ink = (arr < 0.5).float().mean(dim=(1, 2))
    g = arr.unsqueeze(1)
    hp = g - F.avg_pool2d(g, 3, 1, 1)
    m = (g >= 0.75).float()
    bgt = torch.sqrt((hp * hp * m).sum(dim=(1, 2, 3)) / m.sum(dim=(1, 2, 3)).clamp_min(1.0))
    # 旧局部梯度代理：Sobel 梯度能量均值（纯像素）
    gx = g[:, :, :, 1:] - g[:, :, :, :-1]
    gy = g[:, :, 1:, :] - g[:, :, :-1, :]
    old = torch.sqrt((gx[:, :, :-1, :] ** 2 + gy[:, :, :, :-1] ** 2).mean(dim=(1, 2, 3)) + 1e-12)
    return ink, bgt, old


def _synth(u8, mode, seed=0):
    """与真实图配对的合成扰动：tex（亮背景高频底纹）/ noise（高斯）；返回 uint8。"""
    a = u8.float().numpy().copy()
    g = a / 255.0
    yy, xx = np.mgrid[0:224, 0:224]
    if mode == "stripes":
        pat = 0.5 + 0.5 * np.sin(2 * np.pi * xx / 8.0)
        add = (g >= 0.75) * (pat - 0.5) * 2 * 0.12 * 255.0
        a = np.clip(a + add, 0, 255)
    elif mode == "tex":
        pat = 0.5 + 0.5 * np.sin(2 * np.pi * xx / 8.0) * np.sin(2 * np.pi * yy / 8.0)
        add = (g >= 0.75) * (pat - 0.5) * 2 * 0.12 * 255.0
        a = np.clip(a + add, 0, 255)
    else:
        rng = np.random.default_rng(1000 + int(seed))
        nz = rng.normal(0, 0.10 * 255.0, size=(a.shape[0], 224, 1))
        a = np.clip(a + nz + rng.normal(0, 0.10 * 255.0, size=a.shape), 0, 255)
    return torch.from_numpy(a.astype(np.uint8))


def _stat(v):
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None,
                "p10": None, "median": None, "p90": None}
    return {"n": int(v.size), "mean": round(float(v.mean()), 6), "std": round(float(v.std(ddof=0)), 6),
            "min": round(float(v.min()), 6), "max": round(float(v.max()), 6),
            "p10": round(float(np.percentile(v, 10)), 6), "median": round(float(np.median(v)), 6),
            "p90": round(float(np.percentile(v, 90)), 6)}


def stage_token_diag(dev="cpu", out_path=None):
    D = Data() if _DATA_HOOK is None else _DATA_HOOK()
    n_per = 64 if _PER_CLASS is None else int(_PER_CLASS)
    R.set_global_seed(42)
    pkg = {"model": (R.build_backbone("exp_001c", 0, dev)[0] if _TINY is None else _TINY(dev)),
           "purifier": V.FreqArtifactTokenPurifier(dim=768, grid=16, seed=42).to(dev)}
    pkg["model"].eval(); pkg["purifier"].eval()
    out = {"meta": {"stage": "token-diag", "n_per_category": n_per, "device": dev,
                    "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "note": "单折/单轮 Inner r0；所有读取经真实 OuterGuard；合成扰动与真实图配对"},
           "folds": {}, "polarity": {}}
    for fold in ["X", "G", "H", "L"]:
        tr = D.inner_train(fold, 0)
        if _TRAIN_LIMIT is not None:
            tr = tr[:_TRAIN_LIMIT]
        outer = D.outer_ids(fold)
        guard = V.OuterGuard(outer)
        # 用 guard 包裹读取：逐块统计 ink/bgt/旧梯度
        inks, bgts, olds = [], [], []
        for s in range(0, len(tr), 128):
            u = guard_load_u8(tr[s:s + 128], guard)
            ink, bgt, old = _img_stats(u)
            inks.append(ink); bgts.append(bgt); olds.append(old)
        inks = torch.cat(inks).numpy(); bgts = torch.cat(bgts).numpy(); olds = torch.cat(olds).numpy()
        p10, p50 = np.percentile(inks, 10), np.percentile(inks, 50)
        bp50, bp90 = np.percentile(bgts, 50), np.percentile(bgts, 90)
        cat_ids = {
            "clear_stroke": [int(tr[i]) for i in np.where((inks >= p50) & (bgts < bp50))[0][:n_per]],
            "sparse_stroke": [int(tr[i]) for i in np.where(inks <= p10)[0][:n_per]],
            "real_hf_texture": [int(tr[i]) for i in np.where(bgts >= bp90)[0][:n_per]],
        }
        # 单来源尾类（当前折 Inner Train 内）
        from collections import defaultdict
        qy_tr = guarded_labels(D, tr, guard)          # 标签读取前强制 OuterGuard
        pool = defaultdict(lambda: defaultdict(list))
        for _i, p in enumerate(tr):
            pool[int(qy_tr[_i])][str(D.fo[p])].append(int(p))
        tail = set(int(c) for c in D.buckets["tail"])
        sst = [c for c in pool if len(pool[c]) == 1 and c in tail]
        sst_ids = []
        for c in sorted(sst):
            for ps in pool[c].values():
                sst_ids += [int(x) for x in ps]
        cat_ids["single_source_tail"] = sst_ids[:n_per]
        cat_ids["real_clear_tex_pair"] = cat_ids["clear_stroke"][:max(1, min(n_per, 16))]

        res = {}
        with torch.no_grad():
            for name, ids in cat_ids.items():
                if not ids:
                    res[name] = {"n": 0, "gate_mean": None, "low_ratio": None,
                                 "norm_outlier_suppress": None, "gate_std": None}
                    continue
                u = guard_load_u8(np.asarray(ids), guard)
                tok = tokens_of(pkg, {"u8": u, "pos": ids}, guard=None)
                _, aux = pool_of(pkg, tok)
                gn = aux["gate_norm"].mean(dim=-1)
                res[name] = {
                    "n": len(ids),
                    "gate_mean": _stat(aux["gate_mean"].detach().float().cpu().numpy()),
                    "low_ratio": _stat(aux["low_ratio"].detach().float().cpu().numpy()),
                    "norm_outlier_suppress": _stat((1.0 - gn).detach().float().cpu().numpy()),
                    "gate_std": _stat(aux["gate"].detach().float().std(dim=1).cpu().numpy()),
                }
        # 合成扰动（与真实 clear 样本配对）：对任意（含测试微型）模型都跑：用下标映射找到对应 u8
        idx_map = {int(p): i for i, p in enumerate(tr)}
        pair_ids = cat_ids["real_clear_tex_pair"] or [int(x) for x in tr[:min(16, len(tr))]]
        syn_res = {}
        with torch.no_grad():
            for mode in ("tex", "stripes", "noise", "random"):
                if mode == "random":
                    rng = np.random.default_rng(20270102)
                    rn = rng.integers(0, 256, size=(min(n_per, 64), 224, 224), dtype=np.uint8)
                    u = torch.from_numpy(rn)
                else:
                    base = guard_load_u8(np.asarray(pair_ids), guard)
                    u = _synth(base, mode, seed=42)
                tok = tokens_of(pkg, {"u8": u, "pos": None}, guard=None)
                _, aux = pool_of(pkg, tok)
                gn = aux["gate_norm"].mean(dim=-1)
                syn_res[mode] = {
                    "n": int(u.shape[0]),
                    "gate_mean": _stat(aux["gate_mean"].detach().float().cpu().numpy()),
                    "low_ratio": _stat(aux["low_ratio"].detach().float().cpu().numpy()),
                    "norm_outlier_suppress": _stat((1.0 - gn).detach().float().cpu().numpy()),
                    "gate_std": _stat(aux["gate"].detach().float().std(dim=1).cpu().numpy()),
                }
        res["synth_bg_texture"] = syn_res["tex"]; res["synth_periodic_stripes"] = syn_res["stripes"]
        res["synth_noise"] = syn_res["noise"]
        res["pure_random_noise"] = syn_res["random"]
        # 旧局部梯度代理（真实分类别均值）与极性对比
        old_proxy = {}
        for name, ids in cat_ids.items():
            if not ids:
                old_proxy[name] = None; continue
            ii = [idx_map[int(p)] for p in ids]
            old_proxy[name] = round(float(olds[ii].mean()), 6) if len(ii) else None
        old_proxy["synth_bg_texture"] = round(float(_img_stats(torch.from_numpy(
            _synth(guard_load_u8(np.asarray(pair_ids), guard), "tex", 42).numpy()))[2].mean()), 6) if pair_ids else None
        old_proxy["synth_periodic_stripes"] = round(float(_img_stats(torch.from_numpy(
            _synth(guard_load_u8(np.asarray(pair_ids), guard), "stripes", 42).numpy()))[2].mean()), 6) if pair_ids else None
        old_proxy["synth_noise"] = round(float(_img_stats(torch.from_numpy(
            _synth(guard_load_u8(np.asarray(pair_ids), guard), "noise", 42).numpy()))[2].mean()), 6) if pair_ids else None
        # 无直流分量塌缩检查（样本级 gate_mean/low_ratio 方差 vs 类别间跨度）
        gm_means = []; gm_stds = []; lr_stds = []
        for _k, _v in res.items():
            _g = _v.get("gate_mean"); _l = _v.get("low_ratio")
            if isinstance(_g, dict) and _g.get("mean") is not None:
                gm_means.append(float(_g["mean"])); gm_stds.append(float(_g.get("std") or 0.0))
            if isinstance(_l, dict) and _l.get("std") is not None:
                lr_stds.append(float(_l["std"]))
        span = (max(gm_means) - min(gm_means)) if len(gm_means) >= 2 else 0.0
        dc = {"gate_mean_category_span": round(span, 6),
              "max_within_category_gate_std": round(max(gm_stds) if gm_stds else 0.0, 6),
              "max_within_category_low_ratio_std": round(max(lr_stds) if lr_stds else 0.0, 6),
              "no_dc_collapse": bool(span > 0.02 or (max(gm_stds) if gm_stds else 0.0) > 0.005),
              "note": "样本级 gate 方差>0 且类别间有区分度；DC 常量塌缩 = 全样本 gate 完全相同"}
        out["folds"][fold] = {"n_inner_train": int(len(tr)), "thresholds": {
            "ink_p10": round(float(p10), 6), "ink_p50": round(float(p50), 6),
            "bg_tex_p50": round(float(bp50), 6), "bg_tex_p90": round(float(bp90), 6)},
            "n_single_source_tail_classes": len(sst), "categories": res,
            "old_local_gradient_proxy": old_proxy,
            "dc_collapse_check": dc,
            "guard": {"checked_batches": guard.checked, "violations": guard.violations,
                      "label_checks": int(getattr(guard, "label_checks", 0)),
                      "forbidden_n": len(guard.forbidden)}}
    # 极性（跨折平均 gate_mean）：clear/sparse vs hf/tex/noise
    def _gm(fold, cat):
        c = out["folds"][fold]["categories"].get(cat) or {}
        g = c.get("gate_mean")
        return g.get("mean") if isinstance(g, dict) else None
    pol = {}
    for fold in ["X", "G", "H", "L"]:
        vals = {k: _gm(fold, k) for k in ["clear_stroke", "sparse_stroke", "real_hf_texture",
                                           "synth_bg_texture", "pure_random_noise"]}
        vals_ok = all(v is not None for v in vals.values())
        if vals_ok:
            ok = (vals["clear_stroke"] > max(vals["real_hf_texture"], vals["synth_bg_texture"], vals["pure_random_noise"]) + 0.02
                  and vals["sparse_stroke"] > max(vals["real_hf_texture"], vals["synth_bg_texture"], vals["pure_random_noise"]) + 0.02)
        else:
            ok = None
        pol[fold] = {"gate_means": vals, "purifier_polarity_pass": ok,
                     "old_proxy": out["folds"][fold]["old_local_gradient_proxy"]}
    out["polarity"] = pol
    p = Path(out_path) if out_path else (ROOT / "token_diag.json")
    jdump(out, p)
    return out


# =========================================================================== #
# Stage 2: fast-probe（5 臂 × seed42 × Fold X/L × Inner r0）
# =========================================================================== #
def _tail30_f1(pr, tr, labels, buckets, c_eval=None):
    mf1, mb = R._score_block(pr, tr, labels, buckets, c_eval)
    try:
        tf1 = float(mb["tail"]["mean_f1"])
    except Exception:
        cm = S1.confusion(pr, tr, labels); f1, den, sup = S1.f1_parts(cm)
        idx = {int(c): i for i, c in enumerate(labels.tolist())}
        m = np.zeros(len(labels), bool)
        for c in set(int(x) for x in buckets["tail"]):
            m[idx[c]] = True
        v = m & (den > 0)
        tf1 = float(f1[v].mean()) if v.any() else 0.0
    return float(mf1), tf1, mb


def _assert_pred_range(pred_idx, n_cls):
    arr = torch.as_tensor(pred_idx)
    ok = bool((arr >= 0).all()) and bool((arr < int(n_cls)).all())
    assert ok, f"PRED_INDEX_OUT_OF_RANGE min={int(arr.min())} max={int(arr.max())} n_cls={int(n_cls)}"
    return True


def _calibrate_for_train(D, fold, pkg, guard, qy_tr, tr, seed=42):
    """仅当前折/当前轮 Inner Train：拟合校准器 + 按 Inner Train 频次底部 30% 选尾类 + 映射标签反事实。"""
    import hashlib as _hl
    from collections import Counter
    cal = pkg["calibrator"]
    model = pkg["model"]
    model.eval()
    with torch.no_grad():
        fl = []
        for s in range(0, len(tr), 128):
            pos = [int(x) for x in tr[s:s + 128]]
            u = guard_load_u8(np.asarray(pos), guard)
            tok = tokens_of(pkg, {"u8": u, "pos": pos}, guard=None)
            f, _ = pool_of(pkg, tok)
            fl.append(f.detach().cpu().float())
        Ftr = torch.cat(fl)
    meta = cal.fit(Ftr, qy_tr, D.fo[tr], tr, guard=guard, fold=fold, round=0)
    cnt = Counter(int(x) for x in qy_tr)
    order = sorted(cnt.keys(), key=lambda c: (cnt[c], int(c)))
    n_tail = max(1, int(round(0.30 * len(order))))
    tail_classes = order[:n_tail]
    ex_f, ex_y = [], []
    for c in tail_classes:
        out = cal.sample_counterfactual(int(c), n=8, seed=int(seed))
        feats = out["features"].detach().float().cpu()
        mapped = R.pos_to_index([int(c)], D.labels)
        assert len(mapped) == 1
        mi = int(mapped[0])
        assert 0 <= mi < 118 and int(D.labels[mi]) == int(c), "LABEL_MAP_ROUNDTRIP_FAILED"
        ex_f.append(feats); ex_y.append(torch.full((feats.shape[0],), mi, dtype=torch.long))
    cf_feats = torch.cat(ex_f) if ex_f else None
    cf_y = torch.cat(ex_y) if ex_y else None
    h = _hl.sha256()
    for c in sorted(cal.centroids.keys()):
        h.update(int(c).to_bytes(4, "little"))
        h.update(cal.centroids[c].detach().cpu().float().contiguous().numpy().tobytes())
    h.update(cal.sigma_shift.detach().cpu().float().contiguous().numpy().tobytes())
    for c in sorted(cal.suppressed_sigma.keys()):
        h.update(int(c).to_bytes(4, "little"))
        h.update(cal.suppressed_sigma[c].detach().cpu().float().contiguous().numpy().tobytes())
    h.update(json.dumps([int(c) for c in tail_classes]).encode())
    if cf_feats is not None:
        h.update(cf_feats.contiguous().numpy().tobytes())
    cal_meta = dict(meta)
    cal_meta.update({"tail_classes": [int(c) for c in tail_classes],
                     "n_tail_augmented": len(tail_classes),
                     "n_counterfactual": int(cf_feats.shape[0]) if cf_feats is not None else 0,
                     "n_inference_params": cal.n_inference_params(),
                     "cal_fit_sha256": h.hexdigest(),
                     "tail_selection": "inner_train_freq_bottom_30pct"})
    return cf_feats, cf_y, cal_meta


def train_arm(arm, fold, D, dev, epochs, log=None, micro_bs=BS, accum=1):
    seed = 42
    tr = D.inner_train(fold, 0); va = D.inner_val(fold, 0)
    if _TRAIN_LIMIT is not None:
        tr = tr[:_TRAIN_LIMIT]
    if _VAL_LIMIT is not None:
        va = va[:_VAL_LIMIT]
    guard = V.OuterGuard(D.outer_ids(fold))
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize(dev); torch.cuda.reset_peak_memory_stats(dev)
    pkg = build_arm(arm, seed, dev, D, fold, 0)
    model, head = pkg["model"], pkg["head"]
    params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    for nm in ("purifier", "proj", "conf"):
        if pkg.get(nm) is not None:
            params += list(pkg[nm].parameters())
    opt = torch.optim.AdamW(params, lr=HEAD_LR, weight_decay=0.01)
    n_steps = math.ceil(len(tr) / (micro_bs * accum))
    total = max(1, int(epochs) * n_steps)
    warm = max(1, int(round(0.05 * total)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: (st + 1) / warm if st < warm else
        0.5 * (1 + math.cos(math.pi * (st - warm) / max(1, total - warm))))
    qy_tr = guarded_labels(D, tr, guard)
    prior = torch.as_tensor(R.fold_prior_log([int(x) for x in qy_tr], D.labels), dtype=torch.float32, device=dev)
    # 校准器（arm3/4）：仅当前折 Inner Train 特征
    cal_meta = None; cf_feats = None; cf_y = None
    if pkg["calibrator"] is not None:
        cf_feats, cf_y, cal_meta = _calibrate_for_train(D, fold, pkg, guard, qy_tr, tr, seed=seed)
        if cf_feats is not None:
            cf_feats = cf_feats.to(dev); cf_y = cf_y.to(dev)
    R.set_global_seed(seed)                       # 进入训练循环前再次 set_global_seed
    if arm == "arm4_full_vfm2026":
        assert int(accum) == 1, "ARM4_GRAD_ACCUM_MUST_BE_1"
    cf_vec = None
    if arm == "arm4_full_vfm2026":
        from collections import Counter as _C
        _cnt = _C(int(x) for x in qy_tr)
        cf_vec = torch.as_tensor([_cnt.get(int(c), 0) for c in D.labels.tolist()],
                                 dtype=torch.float32, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    aug = R.make_generator(seed + 9001, dev)
    curve = []
    t0 = time.perf_counter()
    for ep in range(1, int(epochs) + 1):
        model.train(); head.train()
        if pkg["purifier"] is not None:
            pkg["purifier"].train()
        perm = torch.randperm(len(tr), generator=gen).numpy()
        tot = 0.0; nb = 0
        micro = [perm[s:s + micro_bs] for s in range(0, len(perm), micro_bs)]
        n_win = (len(micro) + accum - 1) // accum
        for wi in range(n_win):
            win = micro[wi * accum:(wi + 1) * accum]
            n_win_samples = int(sum(len(mb) for mb in win))
            opt.zero_grad(set_to_none=True)
            for mb in win:
                pos = [int(tr[i]) for i in mb]
                mb_y = guarded_labels(D, pos, guard)                 # 标签读取前强制 OuterGuard
                u = guard_load_u8(np.asarray(pos), guard)
                tok = tokens_of(pkg, {"u8": u, "pos": pos}, guard=None, gen=aug)
                f, _ = pool_of(pkg, tok)
                logits = head(f)
                y = torch.as_tensor(R.pos_to_index([int(x) for x in mb_y], D.labels), device=dev)
                loss_mb = F.cross_entropy(R.bsm_logits(logits, prior, TAU), y)
                if pkg["conf"] is not None and pkg["proj"] is not None:
                    reg = pkg["conf"](logits, pkg["proj"](f), y, class_freq=cf_vec)
                    loss_mb = loss_mb + 0.1 * reg["loss"]
                if cf_feats is not None:
                    loss_mb = loss_mb + 0.5 * F.cross_entropy(R.bsm_logits(head(cf_feats), prior, TAU), cf_y)
                # 样本等权加权：mean-over-mb loss × len(mb)/n_win_samples；末窗必 flush（窗口结束即 step）
                (loss_mb * accum_loss_scale(len(mb), n_win_samples)).backward()
                tot += float(loss_mb.detach()); nb += 1
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        # 验证（Inner Val + c_eval）
        model.eval(); head.eval()
        if pkg["purifier"] is not None:
            pkg["purifier"].eval()
        prs = []
        with torch.no_grad():
            for s in range(0, len(va), 128):
                vp = [int(x) for x in va[s:s + 128]]
                u = guard_load_u8(np.asarray(vp), guard)
                tok = tokens_of(pkg, {"u8": u, "pos": vp}, guard=None)
                f, _ = pool_of(pkg, tok)
                prs.extend(head(f).argmax(1).cpu().tolist())
        _assert_pred_range(prs, D.n_cls)
        pred_real = [int(D.labels[i]) for i in prs]
        truth = [int(x) for x in guarded_labels(D, va, guard)]
        mf1, tf1, _ = _tail30_f1(pred_real, truth, D.labels, D.buckets, D.c_eval(fold, 0))
        curve.append({"epoch": ep, "loss": round(tot / max(nb, 1), 6),
                      "val_macro_f1": round(mf1, 6), "val_tail30_f1": (None if tf1 is None else round(tf1, 6))})
    # 推理期 merge 一致性（arm1-4）与额外推理参数
    merge_diff = None
    if arm != "arm0_lora_bs":
        adapters = []
        blk = _find_block11(model)
        adapters = [blk.attn.qkv, blk.attn.proj]
        model.eval()
        with torch.no_grad():
            vp = [int(x) for x in va[:min(len(va), 32)]]
            u = guard_load_u8(np.asarray(vp), guard)
            f_before, _ = pool_of(pkg, tokens_of(pkg, {"u8": u, "pos": vp}, guard=None))
            for ad in adapters:
                ad.merge_weights()
            f_after, _ = pool_of(pkg, tokens_of(pkg, {"u8": u, "pos": vp}, guard=None))
            merge_diff = float((f_before - f_after).abs().max())
    # 单图推理延迟（batching 前向，最多 64 张 val）
    infer_ms = None
    if len(va) > 0:
        import time as _t
        model.eval(); head.eval()
        if pkg["purifier"] is not None:
            pkg["purifier"].eval()
        with torch.no_grad():
            vp = [int(x) for x in va[:min(len(va), 64)]]
            if str(dev).startswith("cuda"):
                torch.cuda.synchronize(dev)
            t_i0 = _t.perf_counter()
            u = guard_load_u8(np.asarray(vp), guard)
            tok = tokens_of(pkg, {"u8": u, "pos": vp}, guard=None)
            f, _ = pool_of(pkg, tok)
            _ = head(f).argmax(1)
            if str(dev).startswith("cuda"):
                torch.cuda.synchronize(dev)
            infer_ms = round((_t.perf_counter() - t_i0) * 1000.0 / max(len(vp), 1), 4)
    peak_alloc = peak_res = None
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize(dev)
        peak_alloc = round(torch.cuda.max_memory_allocated(dev) / 2**30, 4)
        peak_res = round(torch.cuda.max_memory_reserved(dev) / 2**30, 4)
    infer_extra = 0
    if arm == "arm0_lora_bs":
        infer_extra = int(pkg["info"]["n_trainable_model"])
    if pkg["purifier"] is not None:
        infer_extra += int(pkg["purifier"].n_trainable())
    rec = {"stage": "fast-probe", "arm": arm, "fold": fold, "seed": seed, "round": 0,
           "epochs": int(epochs), "n_train": int(len(tr)), "n_val": int(len(va)),
           "curve": curve, "best_epoch": int(max(curve, key=lambda c: c["val_macro_f1"])["epoch"]),
           "wall_sec": round(time.perf_counter() - t0, 3),
           "init_sha256": pkg["init_sha256"], "init_head_sha256": pkg["head_sha256"],
           "adapter_or_lora_sha256": pkg["adapter_or_lora_sha256"],
           "trainable_params": pkg["info"]["n_trainable_total"],
           "trainable_model_params": pkg["info"]["n_trainable_model"],
           "infer_extra_params_after_merge": int(infer_extra),
           "merge_max_abs_diff": merge_diff,
           "warmup_steps": int(warm), "total_steps": int(total),
           "micro_bs": int(micro_bs), "grad_accum": int(accum),
           "peak_alloc_GiB": peak_alloc, "peak_reserved_GiB": peak_res,
           "infer_ms_per_img": infer_ms,
           "calibrator": cal_meta,
           "cal_fit_sha256": (cal_meta or {}).get("cal_fit_sha256"),
           "tail_classes": (cal_meta or {}).get("tail_classes"),
           "n_tail_augmented": (cal_meta or {}).get("n_tail_augmented"),
           "outer_guard": {"checked_batches": guard.checked, "violations": guard.violations,
                           "label_checks": int(getattr(guard, "label_checks", 0)),
                           "forbidden_n": len(guard.forbidden)},
           "precision": "fp32", "augment": "exp022_pixel_augment",
           "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    if log:
        print(f"[probe] {arm} {fold} curve={curve} guard_checked={guard.checked} "
              f"viol={guard.violations} merge_diff={merge_diff}", flush=True)
    return rec


def stage_fast_probe(dev="cpu", out_path=None):
    global ROLL_BS
    D = Data() if _DATA_HOOK is None else _DATA_HOOK()
    epochs = 2 if _EPOCHS is None else int(_EPOCHS)
    recs = []
    for fold in PROBE_FOLDS:
        for arm in ARMS:
            recs.append(train_arm(arm, fold, D, dev, epochs, log=True))
    doc = {"stage": "fast-probe", "meta": {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "device": dev,
                                            "seeds": SEEDS, "folds": PROBE_FOLDS, "arms": ARMS,
                                            "epochs": epochs, "c_eval": "inner r0 C_eval Macro-F1 + Tail-30 F1",
                                            "note": "Probe only (2 epochs, Inner r0, seed42); no Outer read; JSON strict"},
           "runs": recs}
    p = Path(out_path) if out_path else (ROOT / "probe_runs.jsonl")
    if p.suffix == ".jsonl":
        with open(p, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    else:
        jdump(doc, p)
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["token-diag", "fast-probe"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.stage == "token-diag":
        stage_token_diag(a.device, a.out)
    else:
        stage_fast_probe(a.device, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
