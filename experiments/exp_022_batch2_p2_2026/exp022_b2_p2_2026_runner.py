#!/usr/bin/env python3
"""EXP022 Batch 2 P2-2026 Runner（5 个 2025-2026 SOTA × 84 runs = 420 runs；Inner→Select→Outer）。

方法（p2_2026_methods.py，纯 PyTorch 抽取；同底座 DINOv2-B/14 exp_001c、方案 B 增强、FP32、冻结 split）：
 lift_plus : structured LoRA + CosineClassifier + LogitAdjusted 训练损失（grid tau∈{0.5,1.0}）
 soma      : SVD 次奇异子空间适配（blocks.11，grid rank∈{8,16}，支持 merge_weights 零延迟）
 ttr       : 标准 blocks.11 LoRA + TTR hook 级高范数伪影 token 干预（零新增参数；grid ttr_scale∈{0.5,1.0}）
 geco      : GeCo 曲率门控适配器（blocks.11）+ GeCoRegularizer（grid geco_lambda∈{0.05,0.1}）+ BS
 h2t       : H2T 头-尾特征融合（grid rho∈{0.1,0.3}）+ LDAM/DRW 重平衡 + blocks.11 LoRA + BS
公平预算：每方法 2 组合 × 36 Inner + 12 Outer = 84 runs；5 方法合计 420（360 Inner + 60 Outer + 60 Select 组）。
工程规范：图像/标签双通道真实 OuterGuard；骨干先载→set_global_seed→建可训练层→init SHA→训练前再设种子；
5% warmup；不等长微批样本等权(loss×len(mb)/n_win_samples)且末窗 flush；选参严格绑定 exec_version+runner_sha256
防缺网格/重复轮/非法 epoch/缓存篡改（Fail-Closed）；预测格式对齐 runs_optionb/preds；严格 JSON allow_nan=False。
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

ROOT = Path(os.environ.get("EXP022_P2_ROOT", "/home/lhdx/r08/exp022_batch2_p2_2026"))
RUNS = ROOT / "runs"; PREDS = RUNS / "preds"
JSONL = RUNS / "runs.jsonl"; SEL = ROOT / "selection_p2.json"; LOGS = ROOT / "logs"
OLD = Path("/home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines")
sys.path.insert(0, str(OLD)); sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import exp022_runner as R  # noqa: E402
import exp022_pixel_augment as PA  # noqa: E402
import stage1_v2 as S1  # noqa: E402
import p2_2026_methods as M  # noqa: E402

ARCH = "exp022_b2_p2_2026_v1"
EXEC_VERSION = "p2_2026_v1"
SPLIT_VERSION = "exp020_frozen_source_loco_v1"
SEEDS = [42, 43, 44]; FOLDS = ["X", "G", "H", "L"]
BS = 32; MAX_EPOCHS = 8; PATIENCE = 3; MIN_DELTA = 0.001; TAU_BS = 1.0; HEAD_LR = 1e-3; WD = 0.01
_FOLD_ROWS = {"X": 2728, "G": 2426, "H": 3289, "L": 888}
METHODS = ["lift_plus", "soma", "ttr", "geco", "h2t"]
GRID = {
    "lift_plus": [{"tau": 0.5}, {"tau": 1.0}],
    "soma": [{"rank": 8}, {"rank": 16}],
    "ttr": [{"ttr_scale": 0.5}, {"ttr_scale": 1.0}],
    "geco": [{"geco_lambda": 0.05}, {"geco_lambda": 0.1}],
    "h2t": [{"rho": 0.1}, {"rho": 0.3}],
}

_TINY = None; _U8 = None; _DATA_HOOK = None
_TRAIN_LIMIT = None; _VAL_LIMIT = None; _EPOCHS = None
_RUNNER_SHA = None; _RM_LABELS = None


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _runner_sha():
    global _RUNNER_SHA
    if _RUNNER_SHA is None:
        _RUNNER_SHA = sha_file(Path(__file__).resolve())
    return _RUNNER_SHA


def jdump(o, p):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(p) + ".tmp"
    Path(tmp).write_text(json.dumps(o, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def append_rec(rec):
    JSONL.parent.mkdir(parents=True, exist_ok=True)
    with open(JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush(); os.fsync(f.fileno())


def load_recs():
    if not JSONL.is_file():
        return []
    return [json.loads(l) for l in JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]


def _sha_tensors(pairs):
    h = hashlib.sha256()
    for n, t in sorted(pairs):
        h.update(n.encode("utf-8"))
        h.update(t.detach().cpu().float().contiguous().numpy().tobytes())
    return h.hexdigest()


def run_key(method, stage, seed, fold, rnd, combo, epochs, device):
    return json.dumps({"method": method, "stage": stage, "seed": int(seed), "fold": fold,
                       "round": int(rnd), "combo": combo, "epochs": int(epochs),
                       "arch": ARCH, "device": device, "bs": BS,
                       "exec_version": EXEC_VERSION, "runner_sha256": _runner_sha()}, sort_keys=True)


class OuterGuard:
    def __init__(self, forbidden):
        self.f = set(int(x) for x in forbidden)
        self.violations = 0; self.checked_batches = 0; self.label_batches = 0; self.label_checks = 0

    def check(self, pos):
        self.checked_batches += 1
        bad = [int(p) for p in pos if int(p) in self.f]
        if bad:
            self.violations += len(bad)
            raise RuntimeError(f"OUTER GUARD VIOLATION: forbidden ids accessed: {bad[:3]}")


class SelectionError(RuntimeError):
    pass


class Data:
    def __init__(self):
        sd = dict(S1.load_split_raw())
        self.qy = np.asarray(sd["qy"]).astype(np.int64)
        self.fo = np.asarray(sd["fo"])
        self.labels = np.asarray(sd["labels"]).astype(np.int64)
        self.buckets = S1.frozen_buckets(self.qy)
        split = S1.reconstruct_splits(sd)
        self.inner_idx = R.inner_index(split)
        self.outer = {f: R.outer_entry(split, f) for f in FOLDS}
        self.n_cls = len(self.labels)

    def inner_train(self, fold, rnd=0):
        return np.asarray(self.inner_idx[(str(fold), int(rnd))]["train_ids"], dtype=np.int64)

    def inner_val(self, fold, rnd=0):
        return np.asarray(self.inner_idx[(str(fold), int(rnd))]["val_ids"], dtype=np.int64)

    def c_eval(self, fold, rnd=0):
        return self.inner_idx[(str(fold), int(rnd))]["C_eval"]


def load_u8(positions):
    if _U8 is not None:
        return _U8([int(p) for p in positions])
    arr = np.load(Path(S1.IMG_CACHE), mmap_mode="r")
    return torch.from_numpy(np.stack([np.asarray(arr[int(p)], dtype=np.uint8) for p in positions]))


def guard_load_u8(positions, guard):
    guard.check(list(positions))
    return load_u8(positions)


def guarded_labels(D, positions, guard):
    guard.label_checks += 1
    guard.check(list(positions))
    guard.label_batches += 1
    return D.qy[np.asarray(positions, dtype=np.int64)]


def accum_loss_scale(n_mb, n_win_samples):
    return float(n_mb) / float(max(int(n_win_samples), 1))


class TinyP2VFM(nn.Module):
    """测试微型 ViT：blocks[11] 作为模块被调用（TTR hook 可真实触发），attn.qkv/proj 可被 LoRA/适配器包装。"""

    def __init__(self, dim=768, grid=16, patch=14, seed=999):
        super().__init__()
        st = torch.get_rng_state()
        try:
            torch.manual_seed(int(seed))
            self.dim, self.grid, self.patch = dim, grid, patch
            self.proj = nn.Linear(3, dim)
            blocks = []
            for i in range(12):
                if i == 11:
                    attn = nn.Module()
                    attn.qkv = nn.Linear(dim, dim)
                    attn.proj = nn.Linear(dim, dim)
                    blk = nn.Module(); blk.attn = attn; blk.dim = dim
                    def _fwd(h, _blk=blk):
                        t = _blk.attn.qkv(h)
                        return h + _blk.attn.proj(torch.tanh(t))
                    blk.forward = _fwd
                    blocks.append(blk)
                else:
                    blocks.append(nn.Module())
            self.blocks = nn.ModuleList(blocks)
        finally:
            torch.set_rng_state(st)

    def forward(self, x, return_patches=True):
        B = int(x.shape[0])
        p = x.view(B, 3, self.grid, self.patch, self.grid, self.patch).mean(dim=(3, 5))
        h = self.proj(p.permute(0, 2, 3, 1).reshape(B, self.grid * self.grid, 3))
        h = self.blocks[11](h)
        return {"patches": h}


def _find_blocks(m, depth=0):
    if hasattr(m, "blocks"):
        return m.blocks
    if depth > 8:
        raise RuntimeError("blocks not found")
    for a in ("base_model", "model", "module", "backbone"):
        c = getattr(m, a, None)
        if c is not None and c is not m:
            try:
                return _find_blocks(c, depth + 1)
            except RuntimeError:
                pass
    raise RuntimeError("blocks not found")


def _apply_peft_lora(model, seed):
    from peft import LoraConfig, get_peft_model
    lcfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
                      target_modules=["blocks.11.attn.qkv", "blocks.11.attn.proj"])
    m = get_peft_model(model, lcfg)
    for n, p in m.named_parameters():
        p.requires_grad = bool("lora" in n.lower())
    return m


def build_method(method, combo, seed, dev, D):
    if _TINY is not None:
        model = _TINY(dev)
    else:
        model, _ = R.build_backbone("exp_001c", 0, dev)
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(dev)
    R.set_global_seed(int(seed))                    # 建可训练层前强制 set_global_seed
    extra = {}
    hooks = None
    reg = None
    fusion = None
    if method == "lift_plus":
        blk = _find_blocks(model)[11]
        blk.attn.qkv = M.LiftLoRALinear(blk.attn.qkv, r=8, alpha=16.0, dropout=0.05, seed=int(seed))
        blk.attn.proj = M.LiftLoRALinear(blk.attn.proj, r=8, alpha=16.0, dropout=0.05, seed=int(seed))
        head = M.LiftPlusClassifier(768, D.n_cls, mode="cosine", scale=16.0).to(dev)
        loss_kind = "la"
    elif method == "soma":
        blk = _find_blocks(model)[11]
        rk = int(combo.get("rank", 8))
        blk.attn.qkv = M.SomaOrthogonalAdapter(blk.attn.qkv, k=8, rank=rk)
        blk.attn.proj = M.SomaOrthogonalAdapter(blk.attn.proj, k=8, rank=rk)
        head = nn.Linear(768, D.n_cls).to(dev)
        loss_kind = "bs"
    elif method == "ttr":
        model = _apply_peft_lora(model, seed)
        model.to(dev)
        hooks = M.TestTimeRegisterHook(model, blocks=(11,), topk=16, scale=float(combo.get("ttr_scale", 0.5)))
        head = nn.Linear(768, D.n_cls).to(dev)
        loss_kind = "bs"
    elif method == "geco":
        blk = _find_blocks(model)[11]
        blk.attn.qkv = M.GeCoLinearAdapter(blk.attn.qkv, rank=8, alpha=16.0)
        blk.attn.proj = M.GeCoLinearAdapter(blk.attn.proj, rank=8, alpha=16.0)
        reg = M.GeCoRegularizer()
        head = nn.Linear(768, D.n_cls).to(dev)
        loss_kind = "geco"
    elif method == "h2t":
        model = _apply_peft_lora(model, seed)
        model.to(dev)
        fusion = M.H2Tv2Fusion(rho=float(combo.get("rho", 0.3)))
        head = nn.Linear(768, D.n_cls).to(dev)
        loss_kind = "h2t"
    else:
        raise ValueError(method)
    model.to(dev)
    tra = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    model_pairs = [(f"m.{n}", p) for n, p in tra]
    head_pairs = [(f"h.{k}", v) for k, v in head.state_dict().items()]
    reg_pairs = ([(f"reg.{k}", v) for k, v in reg.state_dict().items()] if reg is not None else [])
    fusion_pairs = ([(f"fu.{k}", v) for k, v in fusion.state_dict().items()] if fusion is not None else [])
    init_sha = _sha_tensors(model_pairs + head_pairs + reg_pairs + fusion_pairs)
    head_sha = _sha_tensors(head_pairs)
    adapter_sha = _sha_tensors(model_pairs)
    scale_p = [(n, p) for n, p in model.named_parameters() if "gate" in n or "lora" in n.lower()]
    counts = {"params_model_trainable": int(sum(p.numel() for n, p in tra)),
              "params_head": int(sum(p.numel() for p in head.parameters())),
              "params_total_trainable": int(sum(p.numel() for n, p in tra) + sum(p.numel() for p in head.parameters())
                                            + sum(p.numel() for p in (reg.parameters() if reg is not None else []))
                                            + sum(p.numel() for p in (fusion.parameters() if fusion is not None else []))),
              "init_lora_or_adapter_sha256": adapter_sha, "init_head_sha256": head_sha, "init_sha256": init_sha}
    return {"model": model, "head": head, "loss_kind": loss_kind, "hooks": hooks, "reg": reg,
            "fusion": fusion, "info": counts, "combo": combo}


def _feats(pkg, u8, guard, gen=None, norm=((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))):
    x = PA.u8_to_pixels(u8, next(pkg["model"].parameters()).device)
    if gen is not None:
        x = PA.pixel_augment(x, gen)
    x = PA.normalize(x, x.device, mean=norm[0], std=norm[1])
    o = pkg["model"](x, return_patches=True)
    tok = o["patches"] if isinstance(o, dict) else o
    if pkg["fusion"] is not None:
        return pkg["fusion"](tok)
    return tok.mean(1)


def _time_sec():
    return time.perf_counter()


def train_single(method, stage, seed, fold, rnd, combo, D, dev, epochs, c_eval=None, micro_bs=BS, accum=1):
    """单条 run：Inner(stage=inner，带 c_eval 验证/早停) 或 Outer(stage=outer，固定轮数 + preds)。"""
    tr = D.inner_train(fold, rnd) if stage == "inner" else np.asarray(D.outer[fold]["train_ids"], dtype=np.int64)
    va = None if stage == "outer" else D.inner_val(fold, rnd)
    if stage == "outer":
        te = np.asarray(D.outer[fold]["outer_ids"], dtype=np.int64)
    if _TRAIN_LIMIT is not None:
        tr = tr[:_TRAIN_LIMIT]
    if va is not None and _VAL_LIMIT is not None:
        va = va[:_VAL_LIMIT]
    forbidden = set(int(x) for x in D.outer[fold]["outer_ids"])
    guard = OuterGuard(forbidden)
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize(dev); torch.cuda.reset_peak_memory_stats(dev)
    t0 = _time_sec()
    pkg = build_method(method, combo, seed, dev, D)
    model, head = pkg["model"], pkg["head"]
    kind = pkg["loss_kind"]
    params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    for nm in ("reg", "fusion"):
        if pkg[nm] is not None:
            params += list(pkg[nm].parameters())
    opt = torch.optim.AdamW(params, lr=HEAD_LR, weight_decay=WD)
    n_steps_ep = math.ceil(len(tr) / (micro_bs * accum))
    total_steps = max(1, int(epochs) * n_steps_ep)
    warm = max(1, int(round(0.05 * total_steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: (st + 1) / warm if st < warm else
        0.5 * (1 + math.cos(math.pi * (st - warm) / max(1, total_steps - warm))))
    qy_tr = guarded_labels(D, tr, guard)
    prior = torch.as_tensor(R.fold_prior_log([int(x) for x in qy_tr], D.labels), dtype=torch.float32, device=dev)
    counts = None
    if kind == "h2t":
        from collections import Counter
        cnt = Counter(int(x) for x in qy_tr)
        counts = np.asarray([cnt.get(int(c), 0) for c in D.labels.tolist()], dtype=np.float32)
    R.set_global_seed(int(seed))                     # 训练前再次 set_global_seed
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    aug = R.make_generator(int(seed) + 9001, dev)
    es = R.EarlyStopper(PATIENCE, MIN_DELTA) if va is not None else None
    best_state = None; best_epoch = 0; best_score = None; stopped = False
    curve = []; t_train = 0.0; t_val = 0.0
    for ep in range(1, int(epochs) + 1):
        model.train(); head.train()
        if pkg["reg"] is not None:
            pkg["reg"].train()
        perm = torch.randperm(len(tr), generator=gen).numpy()
        tot = 0.0; nb = 0
        tt0 = _time_sec()
        micro = [perm[s:s + micro_bs] for s in range(0, len(perm), micro_bs)]
        n_win = (len(micro) + accum - 1) // accum
        for wi in range(n_win):
            win = micro[wi * accum:(wi + 1) * accum]
            nws = int(sum(len(mb) for mb in win))
            opt.zero_grad(set_to_none=True)
            for mb in win:
                pos = [int(tr[i]) for i in mb]
                mb_y = guarded_labels(D, pos, guard)
                u = guard_load_u8(np.asarray(pos), guard)
                f = _feats(pkg, u, guard, gen=aug)
                logits = head(f)
                y = torch.as_tensor(R.pos_to_index([int(x) for x in mb_y], D.labels), device=dev)
                if kind == "la":
                    loss = M.lift_logit_adjusted_loss(logits, y, prior, float(combo.get("tau", 1.0)))
                elif kind == "geco":
                    loss = F.cross_entropy(R.bsm_logits(logits, prior, TAU_BS), y)
                    loss = loss + float(combo.get("geco_lambda", 0.1)) * pkg["reg"](f, y)
                elif kind == "h2t":
                    w = None
                    if ep > max(1, int(round(0.5 * epochs))):
                        w = torch.as_tensor((1.0 / (counts + 1.0)) ** 0.5, dtype=torch.float32, device=dev)
                        w = w / w.mean()
                    loss = M.h2t_ldam_loss(logits, y, m_max=0.5, counts=counts, weight=w)
                else:
                    loss = F.cross_entropy(R.bsm_logits(logits, prior, TAU_BS), y)
                (loss * accum_loss_scale(len(mb), nws)).backward()
                tot += float(loss.detach()); nb += 1
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        t_train += _time_sec() - tt0
        # 验证
        score = None
        if va is not None and len(va):
            tv0 = _time_sec()
            model.eval(); head.eval()
            if pkg["reg"] is not None:
                pkg["reg"].eval()
            prs = []
            with torch.no_grad():
                for s in range(0, len(va), 128):
                    vp = [int(x) for x in va[s:s + 128]]
                    u = guard_load_u8(np.asarray(vp), guard)
                    f = _feats(pkg, u, guard, gen=None)
                    prs.extend(head(f).argmax(1).cpu().tolist())
            pred_real = [int(D.labels[i]) for i in prs]
            truth = [int(x) for x in guarded_labels(D, va, guard)]
            score, mb = R._score_block(pred_real, truth, D.labels, D.buckets, c_eval)
            t_val += _time_sec() - tv0
            es.step(ep, score)
            if ep == es.best_epoch:
                best_state = {"bb": {n: p.detach().cpu().clone() for n, p in model.named_parameters()},
                              "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}}
                best_epoch, best_score = ep, score
            if es.patience > 0 and es.bad >= es.patience:
                stopped = True
        curve.append({"epoch": ep, "loss": round(tot / max(nb, 1), 6), "score": (None if score is None else round(float(score), 6))})
        if stopped:
            break
    if va is not None and best_state is not None:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in best_state["bb"]:
                    p.copy_(best_state["bb"][n].to(p.device))
        head.load_state_dict({k: v.to(dev) for k, v in best_state["head"].items()})
    else:
        best_epoch = int(epochs)
        best_score = None
    # 推理期 merge（soma/lift_plus）：merge 前后 pooled 特征 max_abs_diff
    merge_diff = None
    if method in ("soma", "lift_plus") and va is not None and len(va):
        try:
            blk = _find_blocks(model)[11]
            ads = [blk.attn.qkv, blk.attn.proj]
            model.eval(); head.eval()
            with torch.no_grad():
                vp = [int(x) for x in va[:min(len(va), 32)]]
                u = guard_load_u8(np.asarray(vp), guard)
                fb = _feats(pkg, u, guard, gen=None)
                for ad in ads:
                    if hasattr(ad, "merge_weights"):
                        ad.merge_weights()
                fa = _feats(pkg, u, guard, gen=None)
                merge_diff = float((fb - fa).abs().max())
        except Exception:
            merge_diff = None
    # 单图推理延迟
    infer_ms = None
    if va is not None and len(va):
        model.eval(); head.eval()
        vp = [int(x) for x in va[:min(len(va), 64)]]
        with torch.no_grad():
            u = guard_load_u8(np.asarray(vp), guard)
            if str(dev).startswith("cuda"):
                torch.cuda.synchronize(dev)
            ti0 = _time_sec()
            f = _feats(pkg, u, guard, gen=None)
            _ = head(f).argmax(1)
            if str(dev).startswith("cuda"):
                torch.cuda.synchronize(dev)
            infer_ms = round((_time_sec() - ti0) * 1000.0 / max(len(vp), 1), 4)
    peak_alloc = peak_res = None
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize(dev)
        peak_alloc = round(torch.cuda.max_memory_allocated(dev) / 2**30, 4)
        peak_res = round(torch.cuda.max_memory_reserved(dev) / 2**30, 4)
    # 推理额外参数（merge 后概念）：lift/soma=0；ttr=LoRA；geco=adapter；h2t=LoRA
    if method in ("lift_plus", "soma"):
        infer_extra = 0
    elif method == "geco":
        infer_extra = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    else:
        infer_extra = int(sum(p.numel() for n, p in model.named_parameters() if p.requires_grad))
    pinfo = None
    t_inf = 0.0
    if stage == "outer":
        tv0 = _time_sec()
        model.eval(); head.eval()
        preds = []
        with torch.no_grad():
            for s in range(0, len(te), 128):
                vp = [int(x) for x in te[s:s + 128]]
                u = load_u8(np.asarray(vp))            # Outer 最终预测（唯一允许读取测试折图像处）
                f = _feats(pkg, u, guard, gen=None)
                preds.extend(head(f).argmax(1).cpu().tolist())
        t_inf = _time_sec() - tv0
        for pi in preds:
            if not (0 <= int(pi) < int(D.n_cls)):
                raise RuntimeError(f"BAD_PRED_INDEX {pi}")
        path = PREDS / f"p2_{method}_s{int(seed)}_{fold}.tsv"
        path.parent.mkdir(parents=True, exist_ok=True)
        truth = [int(x) for x in D.qy[te]]      # Outer 最终预测标签（对齐 preds 输出）
        lines = ["pos\tpred_index\tpred_real_id\ttrue_real_id"]
        for p_, pi_, t_ in zip(te, preds, truth):
            lines.append(f"{int(p_)}\t{int(pi_)}\t{int(D.labels[int(pi_)])}\t{int(t_)}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        pinfo = {"path": str(path), "bytes": int(path.stat().st_size), "sha256": sha_file(path), "n": int(len(te))}
        infer_ms = round(t_inf * 1000.0 / max(len(te), 1), 4)
    wall = _time_sec() - t0
    hs = pkg["hooks"].stats() if pkg["hooks"] is not None else None
    rec = {"arch": ARCH, "exec_version": EXEC_VERSION, "runner_sha256": _runner_sha(),
           "method": method, "stage": stage, "seed": int(seed), "outer_fold": str(fold),
           "inner_round": int(rnd), "combo": combo, "hyperparams": combo, "status": "ok",
           "n_train": int(len(tr)), "n_val": int(0 if va is None else len(va)),
           "max_epochs": int(epochs), "epochs_run": len(curve), "best_epoch": int(best_epoch),
           "score": (None if best_score is None else round(float(best_score), 6)),
           "curve": curve, "stopped_early": bool(stopped),
           "outer_guard": {"violations": int(guard.violations), "checked_batches": int(guard.checked_batches),
                           "label_batches": int(guard.label_batches), "label_checks": int(guard.label_checks),
                           "forbidden_n": len(forbidden)},
           "device": dev, "fixture": "real", "split_version": SPLIT_VERSION,
           "precision": "fp32", "augment": True, "augment_impl": "exp022_pixel_augment",
           "bs": BS, "micro_bs": int(micro_bs), "grad_accum": int(accum),
           "warmup_steps": int(warm), "total_steps": int(total_steps),
           "timing": {"train_sec": round(t_train, 3), "val_sec": round(t_val, 3),
                      "infer_sec": round(t_inf, 3), "wall_sec": round(wall, 3)},
           "wall_sec": round(wall, 3), "infer_ms_per_img": infer_ms,
           "peak_alloc_GiB": peak_alloc, "peak_reserved_GiB": peak_res,
           "merge_max_abs_diff": merge_diff, "infer_extra_params": int(infer_extra),
           "trainable_params": int(pkg["info"]["params_total_trainable"]),
           "init_sha256": pkg["info"]["init_sha256"], "init_head_sha256": pkg["info"]["init_head_sha256"],
           "init_lora_or_adapter_sha256": pkg["info"]["init_lora_or_adapter_sha256"],
           "ttr_stats": hs, "model_info": pkg["info"], "preds": pinfo,
           "rkey": run_key(method, stage, seed, fold, rnd, combo, epochs, dev),
           "ts": time.time(), "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    return rec


# ---------------- selection (Fail-Closed) ----------------
def _ck(c):
    return json.dumps(c, sort_keys=True)


def inner_group_records(method, recs, seed, fold):
    valid = [r for r in recs if r.get("method") == method and r.get("stage") == "inner"
             and int(r.get("seed", -1)) == int(seed) and r.get("outer_fold") == fold
             and r.get("status") == "ok" and r.get("exec_version") == EXEC_VERSION]
    bad = [r for r in recs if r.get("method") == method and r.get("stage") == "inner"
           and int(r.get("seed", -1)) == int(seed) and r.get("outer_fold") == fold
           and r.get("status") == "ok" and r.get("exec_version") != EXEC_VERSION]
    if bad:
        raise SelectionError(f"OLD_VERSION_RECORDS {method} s{seed} {fold}: {len(bad)}")
    by = {}
    for c in GRID[method]:
        ck = _ck(c)
        rs = [r for r in valid if _ck(r.get("combo") or {}) == ck]
        if not rs:
            raise SelectionError(f"MISSING_CANDIDATE {method} s{seed} {fold} {c}")
        rounds = sorted(int(r.get("inner_round", -1)) for r in rs)
        if len(rs) != 3 or rounds != [0, 1, 2]:
            raise SelectionError(f"BAD_ROUNDS {method} s{seed} {fold} {c} rounds={rounds}")
        if any(r.get("score") is None for r in rs):
            raise SelectionError(f"MISSING_SCORE {method} s{seed} {fold} {c}")
        by[ck] = sorted(rs, key=lambda r: int(r["inner_round"]))
    return by


def select_group(method, recs, seed, fold):
    by = inner_group_records(method, recs, seed, fold)
    means = {k: float(np.mean([float(r["score"]) for r in rs])) for k, rs in by.items()}
    best_k = max(means, key=lambda k: (means[k], k))
    ep = {}
    for r in by[best_k]:
        for c in (r.get("curve") or []):
            if c.get("score") is not None:
                ep.setdefault(int(c["epoch"]), []).append(float(c["score"]))
    mean_ep = {e: float(np.mean(v)) for e, v in ep.items()}
    if not mean_ep:
        raise SelectionError(f"NO_EPOCH_CURVE {method} s{seed} {fold}")
    be = max(mean_ep, key=lambda e: (mean_ep[e], -e))
    return {"combo": json.loads(best_k), "combo_key": best_k, "combo_mean_score": round(means[best_k], 6),
            "best_epoch": int(be), "mean_score_at_best": round(mean_ep[be], 6)}


def recompute_selection(method, recs):
    out = {f"s{s}|{f}": select_group(method, recs, s, f) for s in SEEDS for f in FOLDS}
    if len(out) != len(SEEDS) * len(FOLDS):
        raise SelectionError("SELECT_GROUPS mismatch")
    return out


def verify_or_write_selection(method, recs, path=None):
    path = SEL if path is None else Path(path)
    groups = recompute_selection(method, recs)
    doc = {}
    if path.is_file():
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            raise SelectionError(f"SELECTION_CACHE_UNREADABLE: {e}")
    existing = (doc.get(method) or {}).get("groups")
    if existing is not None and existing != groups:
        raise SelectionError(f"SELECTION_CACHE_TAMPER {method}: on-disk selection != recomputed")
    doc[method] = {"groups": groups, "exec_version": EXEC_VERSION, "runner_sha256": _runner_sha(),
                   "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    jdump(doc, path)
    return groups


def run_method(method, dev, deadline_ts, buffer_sec):
    global _RM_LABELS
    D = Data() if _DATA_HOOK is None else _DATA_HOOK()
    _RM_LABELS = [int(x) for x in D.labels.tolist()]
    recs = load_recs()
    done = {r.get("rkey") for r in recs if r.get("status") == "ok" and r.get("exec_version") == EXEC_VERSION}
    max_ep = 8 if _EPOCHS is None else int(_EPOCHS)
    for seed in SEEDS:
        for fold in FOLDS:
            for rnd in range(3):
                for combo in GRID[method]:
                    rk = run_key(method, "inner", seed, fold, rnd, combo, max_ep, dev)
                    if rk in done:
                        continue
                    rec = train_single(method, "inner", seed, fold, rnd, combo, D, dev, max_ep,
                                       c_eval=D.c_eval(fold, rnd))
                    append_rec(rec); recs.append(rec); done.add(rk)
                    print(f"[run] inner {method} s{seed} {fold} r{rnd} cfg={combo} score={rec['score']} wall={rec['wall_sec']:.1f}s", flush=True)
    try:
        sel = verify_or_write_selection(method, recs)
    except SelectionError as e:
        print(f"[select][FAIL-CLOSED] {method}: {e}", flush=True)
        return 5
    print(f"[select] {method} verified {len(sel)} groups", flush=True)
    for seed in SEEDS:
        for fold in FOLDS:
            s = sel[f"s{seed}|{fold}"]
            combo, be = s["combo"], int(s["best_epoch"])
            rk = run_key(method, "outer", seed, fold, -1, combo, be, dev)
            if rk in done:
                continue
            rec = train_single(method, "outer", seed, fold, -1, combo, D, dev, be, c_eval=None)
            append_rec(rec); recs.append(rec); done.add(rk)
            print(f"[run] outer {method} s{seed} {fold} ep={be} wall={rec['wall_sec']:.1f}s "
                  f"alloc={rec['peak_alloc_GiB']} infer={rec['infer_ms_per_img']}ms/img", flush=True)
    return 0


def dry_run_matrix():
    out = {}
    total_inner = total_outer = 0
    for m in METHODS:
        n_combo = len(GRID[m])
        n_in = 4 * 3 * 3 * n_combo
        out[m] = {"n_combos": n_combo, "n_inner": n_in, "n_outer": 12, "n_total": n_in + 12,
                  "n_select_groups": 12}
        total_inner += n_in; total_outer += 12
    return {"n_runs": total_inner + total_outer, "total_inner": total_inner, "total_outer": total_outer,
            "total_select_groups": 5 * 12, "per_method": out,
            "ok": total_inner == 360 and total_outer == 60 and total_inner + total_outer == 420}


def summary(method, D, recs=None):
    recs = load_recs() if recs is None else recs
    recs = [r for r in recs if r.get("method") == method and r.get("status") == "ok"
            and r.get("exec_version") == EXEC_VERSION]
    outer = [r for r in recs if r["stage"] == "outer"]
    inner = [r for r in recs if r["stage"] == "inner"]
    exp_inner = 4 * 3 * 3 * len(GRID[method])
    checks = {"inner_count_exact": len(inner) == exp_inner}
    pairs = [(int(r["seed"]), r["outer_fold"]) for r in outer]
    checks["outer_12_unique_pairs"] = (len(outer) == 12 and len(set(pairs)) == 12
                                       and set(pairs) == {(s, f) for s in SEEDS for f in FOLDS})
    pf_ok = sha_ok = rows_ok = map_ok = True
    for r in outer:
        f = r["outer_fold"]; pp = Path((r.get("preds") or {}).get("path", ""))
        if not pp.is_file():
            pf_ok = False; continue
        sha_ok &= ((r["preds"] or {}).get("sha256") == sha_file(pp))
        ls = pp.read_text(encoding="utf-8").splitlines()
        exp_n = _FOLD_ROWS[f]
        rows_ok &= (len(ls) > 0 and ls[0] == "pos\tpred_index\tpred_real_id\ttrue_real_id"
                    and len(ls) - 1 == exp_n and int((r["preds"] or {}).get("n", -1)) == exp_n)
        oids = set(int(x) for x in D.outer[f]["outer_ids"])
        pos_ok = lab_ok = idx_ok = True
        if len(ls) - 1 == exp_n:
            ps, pidx, preal, treal = [], [], [], []
            for ln in ls[1:]:
                c = ln.split("\t")
                ps.append(int(c[0])); pidx.append(int(c[1])); preal.append(int(c[2])); treal.append(int(c[3]))
            pos_ok = set(ps) == oids and len(set(ps)) == len(ps)
            lab_ok = (all(int(D.qy[p]) == t for p, t in zip(ps, treal))
                      and all(int(D.labels[i]) == rr for i, rr in zip(pidx, preal)))
            idx_ok = all(0 <= int(i) < int(D.n_cls) for i in pidx)
        map_ok &= (pos_ok and lab_ok and idx_ok)
    checks.update({"pred_files_exist_12": len(outer) == 12 and pf_ok, "pred_sha256_match": sha_ok,
                   "pred_rows_exact_frozen": rows_ok, "sample_ids_labels_consistent": map_ok})
    complete = all(checks.values())
    if not complete:
        return {"method": method, "complete": False, "checks": checks, "n_outer": len(outer),
                "n_inner": len(inner), "expected_inner": exp_inner}
    rows = []
    idx = {int(c): i for i, c in enumerate(D.labels.tolist())}
    tail30 = set(int(c) for c in D.buckets["tail"]); tail27 = tail30 - {107, 126, 209}
    for r in outer:
        ls = Path(r["preds"]["path"]).read_text(encoding="utf-8").splitlines()[1:]
        pr = np.array([int(x.split("\t")[2]) for x in ls]); tr = np.array([int(x.split("\t")[3]) for x in ls])
        mb = S1.metrics_block(pr, tr, D.labels, D.buckets)
        cm = S1.confusion(pr, tr, D.labels); f1, den, sup = S1.f1_parts(cm)
        def bf1(ids):
            m = np.zeros(len(D.labels), bool)
            for c in ids:
                if int(c) in idx:
                    m[idx[int(c)]] = True
            v = m & (den > 0)
            return float(f1[v].mean()) if v.any() else None
        rows.append({"seed": int(r["seed"]), "fold": r["outer_fold"], "macro_f1": float(mb["macro_f1"]),
                     "top1": float(mb["top1"]), "head": float(mb["head"]["mean_f1"]),
                     "medium": float(mb["medium"]["mean_f1"]), "tail30": bf1(sorted(tail30)),
                     "tail27": bf1(sorted(tail27))})
    mean = {k: round(float(np.mean([x[k] for x in rows if x[k] is not None])), 6)
            for k in ["macro_f1", "top1", "head", "medium", "tail30", "tail27"]}
    mi = outer[0].get("model_info") or {}
    inf = [float(r["infer_ms_per_img"]) for r in outer if r.get("infer_ms_per_img")]
    return {"method": method, "complete": True, "checks": checks, "n_outer": len(outer), "n_inner": len(inner),
            "mean_over_12": mean, "trainable_params": outer[0].get("trainable_params"),
            "infer_extra_params": outer[0].get("infer_extra_params"),
            "peak_alloc_GiB": max((r.get("peak_alloc_GiB") or 0) for r in recs),
            "infer_ms_img_mean": round(float(np.mean(inf)), 3) if inf else None,
            "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["dry-run", "method", "summary"])
    ap.add_argument("--method", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--deadline-ts", type=float, default=0.0)
    ap.add_argument("--buffer-sec", type=float, default=1800.0)
    a = ap.parse_args()
    if a.stage == "dry-run":
        r = dry_run_matrix(); jdump(r, LOGS / "dry_run_p2_2026.json")
        print(json.dumps(r, ensure_ascii=False)[:700]); return 0 if r["ok"] else 2
    if a.stage == "summary":
        D = Data() if _DATA_HOOK is None else _DATA_HOOK()
        s = summary(a.method, D)
        jdump(s, LOGS / f"summary_{a.method}.json")
        print(json.dumps({k: v for k, v in s.items() if k != "rows"}, ensure_ascii=False)[:600])
        return 0 if s.get("complete") else 2
    return run_method(a.method, a.device, a.deadline_ts, a.buffer_sec)


if __name__ == "__main__":
    raise SystemExit(main())
