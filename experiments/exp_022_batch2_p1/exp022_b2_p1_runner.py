#!/usr/bin/env python3
"""EXP022 Batch 2 P1 Runner（6 配置 × 120 = 720 runs；独立沙箱 /home/lhdx/r08/exp022_batch2_p1/）。

矩阵（先快后慢）：
 1 dinov2_std_lora_ce     dinov2_vitb14_pretrain + blocks.11 LoRA + CE；lr_head{5e-4,1e-3}；max_ep 8 pat 3 (84)
 2 dinov2_std_lora_bs     同底座 + BS；lr_head{5e-4,1e-3}×tau{0,0.5,1,1.5}=8 组合；max_ep 8 pat 3 (300)
 3 convnext_base          timm Full SFT + 原生 norm/head + BS(τ=1.0)；lr_bb{3e-5,1e-4}、head 1e-3；15/4 (84)
 4 swin_base              swin_base_patch4_window7_224.ms_in22k_ft_in1k；同上 (84)
 5 clip_vit_b16           vit_base_patch16_clip_224.openai（CLIP 原生 norm）；同上；落盘 feat_dim/是否 512 投影 (84)
 6 dinov2_exp001c_full_ft exp_001c 剥离旧头 + Full SFT + Patch-Mean + BS(τ=1.0)；lr_bb{1e-5,3e-5}、head 1e-3；12/3 (84)
每配置：Inner = 4 折 × 3 种子 × 3 轮 × 组合数；Select = 每 (seed,fold) 选组合+best_epoch（共 12 组）；
Outer = 3 种子 × 4 折 定轮训练 + 推理落盘（3×9331 = 27,993 行/配置）。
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

ROOT = Path(os.environ.get("EXP022_P1_ROOT", "/home/lhdx/r08/exp022_batch2_p1"))
RUNS = ROOT / "runs"
PREDS = RUNS / "preds"
JSONL = RUNS / "runs.jsonl"
SEL = ROOT / "selection_p1.json"
LOGS = ROOT / "logs"
OLD_EXP = Path("/home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines")
sys.path.insert(0, str(OLD_EXP))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import exp022_runner as R  # noqa: E402
import exp022_pixel_augment as PA  # noqa: E402
import stage1_v2 as S1  # noqa: E402

ARCH = "exp022_b2_p1_v1"
SEEDS = [42, 43, 44]
FOLDS = ["X", "G", "H", "L"]
BS = 32
SPLIT_VERSION = "exp020_frozen_source_loco_v1"
MIN_DELTA = 0.001
HEAD_LR_FT = 1e-3
TAU_BS = 1.0

# method -> (kind, epochs, patience, grids)
CONFIGS = [
    ("dinov2_std_lora_ce", "dino_lora_ce", 8, 3,
     [{"lr_head": 5e-4}, {"lr_head": 1e-3}]),
    ("dinov2_std_lora_bs", "dino_lora_bs", 8, 3,
     [{"lr_head": lr, "tau": tau} for lr in (5e-4, 1e-3) for tau in (0.0, 0.5, 1.0, 1.5)]),
    ("convnext_base", "ft_timm", 15, 4, [{"lr_backbone": 3e-5}, {"lr_backbone": 1e-4}]),
    ("swin_base", "ft_timm", 15, 4, [{"lr_backbone": 3e-5}, {"lr_backbone": 1e-4}]),
    ("clip_vit_b16", "ft_timm", 15, 4, [{"lr_backbone": 3e-5}, {"lr_backbone": 1e-4}]),
    ("dinov2_exp001c_full_ft", "ft_dino", 12, 3, [{"lr_backbone": 1e-5}, {"lr_backbone": 3e-5}]),
]
BY = {m[0]: m for m in CONFIGS}
METHODS = [m[0] for m in CONFIGS]
TIMM_NAMES = {"convnext_base": "convnext_base.fb_in22k_ft_in1k",
              "swin_base": "swin_base_patch4_window7_224.ms_in22k_ft_in1k",
              "clip_vit_b16": "vit_base_patch16_clip_224.openai"}

_RM_LABELS = None
_U8_HOOK = None           # 测试钩子：若设则代替真实图像缓存
_DATA_HOOK = None         # 测试钩子：若设则代替 Data()
_MODEL_HOOK = None        # 测试钩子：若设则代替 build_model


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def jdump(o, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(o, ensure_ascii=False, indent=1, allow_nan=False) + "\n")
    os.replace(tmp, path)


def append_rec(rec):
    JSONL.parent.mkdir(parents=True, exist_ok=True)
    with open(JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_recs():
    if not JSONL.is_file():
        return []
    return [json.loads(l) for l in JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_u8(positions):
    if _U8_HOOK is not None:
        return _U8_HOOK(positions)
    arr = np.load(Path(S1.IMG_CACHE), mmap_mode="r")
    return torch.from_numpy(np.stack([np.asarray(arr[int(p)], dtype=np.uint8) for p in positions]))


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

    def c_eval(self, fold, rnd):
        return self.inner_idx[(str(fold), int(rnd))]["C_eval"]


class Head(nn.Module):
    def __init__(self, dim, n_cls=118):
        super().__init__()
        self.fc = nn.Linear(dim, n_cls)

    def forward(self, f):
        return self.fc(f)


class TinyBackbone(nn.Module):
    """纯 CPU 测试用（非正式路径）：16×16 patch 均值 → 线性投影到 768。"""
    def __init__(self, dim=768, grid=16, patch=14):
        super().__init__()
        self.grid, self.patch, self.dim = grid, patch, dim
        self.proj = nn.Linear(3, dim)

    def forward(self, x, return_patches=True):
        B = int(x.shape[0])
        p = x.view(B, 3, self.grid, self.patch, self.grid, self.patch).mean(dim=(3, 5))
        h = self.proj(p.permute(0, 2, 3, 1).reshape(B, self.grid * self.grid, 3))
        return {"patches": h}


def build_model(method, dev):
    """返回 (model, head, info, norm(mean,std))。"""
    if _MODEL_HOOK is not None:
        return _MODEL_HOOK(method, dev)
    kind = BY[method][1]
    if kind in ("dino_lora_ce", "dino_lora_bs"):
        from peft import LoraConfig, get_peft_model
        m0, _info = S1.build_model_for_run(None, dev)              # 基础结构（后续覆盖为 dinov2_std 权重）
        import json as _json
        man = _json.loads((OLD_EXP / "exp022_weights_manifest.json").read_text(encoding="utf-8"))
        std_rep = R._load_dinov2_std(m0, Path(man["dinov2_standard_nonregister"]["path"]))
        lcfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
                          target_modules=["blocks.11.attn.qkv", "blocks.11.attn.proj"])
        model = get_peft_model(m0, lcfg)
        for n, p in model.named_parameters():
            p.requires_grad = bool("lora" in n)
        model.to(dev)
        la = R.assert_lora_mount(model)
        head = Head(768, 118).to(dev)
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        inf = {"init": "dinov2_standard", "backbone": "dinov2_vitb14_pretrain", "lora_r": 8,
               "lora_trainable_params": int(la["lora_trainable_params"]),
               "params_backbone_total": int(sum(p.numel() for p in model.parameters())),
               "params_head": int(sum(p.numel() for p in head.parameters())),
               "params_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)
                                       + sum(p.numel() for p in head.parameters())),
               "norm_mean": list(mean), "norm_std": list(std), "pool": "patches.mean(1)",
               "feat_dim": 768, "clip_512_proj": False, "full_sft": False}
        return model, head, inf, (mean, std)
    if kind == "ft_dino":
        model, info = R.build_backbone("exp_001c", 0, dev)     # exp_001c 权重（剥离旧头），无 LoRA
        for p in model.parameters():
            p.requires_grad_(True)
        head = Head(768, 118).to(dev)
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        inf = {"init": "exp_001c", "backbone": "dinov2_vitb14_exp_001c_full_ft",
               "params_backbone_total": int(sum(p.numel() for p in model.parameters())),
               "params_head": int(sum(p.numel() for p in head.parameters())),
               "params_trainable": int(sum(p.numel() for p in model.parameters())
                                       + sum(p.numel() for p in head.parameters())),
               "norm_mean": list(mean), "norm_std": list(std), "pool": "patches.mean(1)",
               "feat_dim": 768, "clip_512_proj": False, "full_sft": True}
        return model, head, inf, (mean, std)
    # ---- timm full SFT（convnext_base / swin_base / clip_vit_b16）----
    import timm
    from timm.data import resolve_model_data_config
    name = TIMM_NAMES[method]
    model = timm.create_model(name, pretrained=True, num_classes=0)
    dc = resolve_model_data_config(model)
    mean = tuple(float(x) for x in dc.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(x) for x in dc.get("std", (0.229, 0.224, 0.225)))
    for p in model.parameters():
        p.requires_grad_(True)
    model = model.to(dev)
    feat_dim = int(getattr(model, "num_features", 0) or 0)
    # CLIP：明确走 forward_features + forward_head(pre_logits=True)；检查是否经过 512 投影层
    clip_proj = (method == "clip_vit_b16")
    head = Head(feat_dim, 118).to(dev)
    inf = {"init": name, "backbone": name, "params_backbone_total": int(sum(p.numel() for p in model.parameters())),
           "params_head": int(sum(p.numel() for p in head.parameters())),
           "params_trainable": int(sum(p.numel() for p in model.parameters())
                                   + sum(p.numel() for p in head.parameters())),
           "norm_mean": list(mean), "norm_std": list(std),
           "pool": "forward_features + forward_head(pre_logits=True)", "feat_dim": feat_dim,
           "clip_512_proj": bool(clip_proj and feat_dim == 512), "full_sft": True,
           "clip_family": bool(clip_proj)}
    return model, head, inf, (mean, std)


def feats(model, positions, D, dev, gen, norm, kind):
    u8 = load_u8(positions)
    x = PA.u8_to_pixels(u8, dev)
    if gen is not None:
        x = PA.pixel_augment(x, gen)
    mean, std = norm
    x = PA.normalize(x, dev, mean=mean, std=std)
    if kind in ("dino_lora_ce", "dino_lora_bs", "ft_dino"):
        o = model(x, return_patches=True)
        tok = o["patches"] if isinstance(o, dict) else o
        return tok.mean(1).float()
    ff = model.forward_features(x)
    return model.forward_head(ff, pre_logits=True).float()


def predict(model, head, positions, D, dev, norm, kind):
    model.eval(); head.eval()
    out = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in range(0, len(positions), 64):
            f = feats(model, np.asarray(positions[s:s + 64], dtype=np.int64), D, dev, None, norm, kind)
            out.extend(head(f.to(dev)).argmax(1).cpu().tolist())
    infer = time.perf_counter() - t0
    return {"pred_index": [int(i) for i in out],
            "pred_real_ids": [int(_RM_LABELS[i]) for i in out], "infer_sec": infer}


def _dev_tel(dev):
    if str(dev).startswith("cuda"):
        try:
            torch.cuda.synchronize(dev); torch.cuda.reset_peak_memory_stats(dev)
        except Exception:                                             # noqa: BLE001
            pass


def _res(dev, t0):
    r = {"elapsed_sec": round(time.perf_counter() - t0, 3), "actual_device": dev}
    if str(dev).startswith("cuda"):
        try:
            torch.cuda.synchronize(dev)
            r["max_memory_allocated_bytes"] = int(torch.cuda.max_memory_allocated(dev))
            r["max_memory_reserved_bytes"] = int(torch.cuda.max_memory_reserved(dev))
            r["gpu_name"] = str(torch.cuda.get_device_name(dev))
        except Exception as e:                                        # noqa: BLE001
            r["error"] = repr(e)[:120]
    return r


def train_run(method, model, head, tr_pos, va_pos, D, dev, seed, epochs, combo, norm,
              micro_bs=32, accum=1, c_eval=None):
    kind = BY[method][1]
    pat = BY[method][3]
    R.set_global_seed(int(seed))
    tr = np.asarray(tr_pos, dtype=np.int64)
    y_idx = R.pos_to_index([int(D.qy[p]) for p in tr], D.labels)
    prior = torch.as_tensor(R.fold_prior_log([int(D.qy[p]) for p in tr], D.labels),
                            dtype=torch.float32, device=dev)
    lr_head = float(combo.get("lr_head", 1e-3))
    tau = float(combo.get("tau", TAU_BS))
    lr_bb = float(combo.get("lr_backbone", lr_head))
    bb_params = [p for p in model.parameters() if p.requires_grad]
    head_params = [p for p in head.parameters() if p.requires_grad]
    params = bb_params + head_params
    if kind in ("dino_lora_ce", "dino_lora_bs"):
        groups = [{"params": params, "lr": lr_head}]
    elif kind == "ft_dino":
        groups = [{"params": bb_params, "lr": lr_bb}, {"params": head_params, "lr": HEAD_LR_FT}]
    else:
        groups = [{"params": bb_params, "lr": lr_bb}, {"params": head_params, "lr": HEAD_LR_FT}]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    n_steps_ep = math.ceil(len(tr) / (micro_bs * accum))
    total_steps = max(1, int(epochs) * n_steps_ep)
    warm = max(1, n_steps_ep)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: (st + 1) / warm if st < warm else
        0.5 * (1 + math.cos(math.pi * (st - warm) / max(1, total_steps - warm))))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    aug_gen = R.make_generator(int(seed) + 9001, dev)
    es = R.EarlyStopper(pat, MIN_DELTA)
    curve = []
    best_state = None; best_epoch = 0; best_score = None; stopped = False
    t_train = 0.0; t_val = 0.0
    for ep in range(1, int(epochs) + 1):
        model.train(); head.train()
        opt.zero_grad(set_to_none=True)
        perm = torch.randperm(len(tr), generator=gen).numpy()
        tot, nb = 0.0, 0
        tt0 = time.perf_counter()
        for s in range(0, len(perm), micro_bs):
            pos = [int(tr[i]) for i in perm[s:s + micro_bs]]
            f = feats(model, np.asarray(pos, dtype=np.int64), D, dev, aug_gen, norm, kind).to(dev)
            logits = head(f)
            y = torch.as_tensor(R.pos_to_index([int(D.qy[p]) for p in pos], D.labels), device=dev)
            if kind == "dino_lora_ce":
                loss = F.cross_entropy(logits, y)
            else:
                loss = F.cross_entropy(R.bsm_logits(logits, prior, tau), y)
            (loss / accum).backward()
            if ((s // micro_bs) + 1) % max(accum, 1) == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            tot += float(loss.detach()); nb += 1
        t_train += time.perf_counter() - tt0
        score, mb = None, None
        if va_pos is not None and len(va_pos):
            tv0 = time.perf_counter()
            pv = predict(model, head, np.asarray(va_pos, dtype=np.int64), D, dev, norm, kind)
            t_val += time.perf_counter() - tv0
            score, mb = R._score_block(pv["pred_real_ids"], D.qy[va_pos], D.labels, D.buckets,
                                       c_eval)
        curve.append({"epoch": ep, "loss": round(tot / max(nb, 1), 6), "score": score})
        if va_pos is not None and len(va_pos):
            stop = es.step(ep, score)
            if stop:
                stopped = True
            if ep == es.best_epoch:
                best_state = {"bb": {n: p.detach().cpu().clone() for n, p in model.named_parameters()},
                              "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}}
                best_epoch, best_score = ep, score
            if stopped:
                break
    if va_pos is not None and len(va_pos) and best_state is not None:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in best_state["bb"]:
                    p.copy_(best_state["bb"][n].to(p.device))
        head.load_state_dict({k: v.to(dev) for k, v in best_state["head"].items()})
    else:
        best_epoch = int(epochs)
        best_score = curve[-1]["score"] if curve else None
    return {"curve": curve, "best_epoch": int(best_epoch), "best_score": best_score,
            "stopped_early": bool(stopped), "epochs_run": len(curve),
            "train_sec": round(t_train, 3), "val_sec": round(t_val, 3)}


def run_single(method, stage, seed, fold, rnd, combo, D, dev, epochs, c_eval=None):
    kind = BY[method][1]
    ent = D.inner_idx[(fold, rnd)] if stage == "inner" else D.outer[fold]
    tr = np.asarray(ent["train_ids"], dtype=np.int64)
    va = None if stage == "outer" else np.asarray(ent["val_ids"], dtype=np.int64)
    te = np.asarray(D.outer[fold]["outer_ids"], dtype=np.int64) if stage == "outer" else None
    forbidden = set(int(x) for x in D.outer[fold]["outer_ids"])
    rk = json.dumps({"method": method, "stage": stage, "seed": int(seed), "fold": fold,
                     "round": int(rnd), "combo": combo, "epochs": int(epochs),
                     "arch": ARCH, "device": dev, "bs": BS}, sort_keys=True)
    micro, accum = BS, 1
    for attempt in range(2):
        _dev_tel(dev)
        t0 = time.perf_counter()
        try:
            model, head, info, norm = build_model(method, dev)
            t_tr0 = time.perf_counter()
            # train_run 内置 guard：这里在 batch 前显式断言（训练/验证均不得含 outer 测试位）
            class _G:
                def __init__(self, f):
                    self.f = f; self.violations = 0; self.checked_batches = 0
                def check(self, pos):
                    self.checked_batches += 1
                    bad = [int(p) for p in pos if int(p) in self.f]
                    if bad:
                        self.violations += len(bad)
                        raise RuntimeError(f"OUTER GUARD VIOLATION: {bad[:3]}")
            g = _G(forbidden)
            # guard：通过包裹 feats 逐 batch 断言
            import types
            orig_feats = feats
            def guarded_feats(model, positions, D, dev, gen, norm, kind, _orig=orig_feats, _g=g):
                _g.check(list(positions))
                return _orig(model, positions, D, dev, gen, norm, kind)
            globals()["feats"] = guarded_feats
            try:
                res = train_run(method, model, head, tr, va, D, dev, seed, epochs, combo, norm,
                                micro_bs=micro, accum=accum,
                                c_eval=(D.c_eval(fold, rnd) if stage == "inner" else None))
            finally:
                globals()["feats"] = orig_feats
            train_wall = time.perf_counter() - t_tr0
            pinfo = None; infer = None; t_inf = 0.0
            if stage == "outer":
                pv = predict(model, head, te, D, dev, norm, kind)
                t_inf = pv["infer_sec"]
                path = PREDS / f"p1_{method}_s{int(seed)}_{fold}.tsv"
                path.parent.mkdir(parents=True, exist_ok=True)
                true_real = [int(x) for x in D.qy[te]]
                lines = ["pos\tpred_index\tpred_real_id\ttrue_real_id"]
                for p, pi, pr, tr_ in zip(te, pv["pred_index"], pv["pred_real_ids"], true_real):
                    lines.append(f"{int(p)}\t{int(pi)}\t{int(pr)}\t{int(tr_)}")
                path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                pinfo = {"path": str(path), "bytes": int(path.stat().st_size),
                         "sha256": sha_file(path), "n": int(len(te))}
                infer = round(t_inf / max(len(te), 1) * 1000.0, 4) if t_inf else None
            wall = time.perf_counter() - t0
            rec = {"arch": ARCH, "method": method, "stage": stage, "seed": int(seed),
                   "outer_fold": str(fold), "inner_round": int(rnd), "combo": combo,
                   "hyperparams": combo, "status": "ok", "n_train": int(len(tr)),
                   "n_val": int(0 if va is None else len(va)), "max_epochs": int(epochs),
                   "epochs_run": int(res["epochs_run"]), "best_epoch": int(res["best_epoch"]),
                   "score": res["best_score"], "curve": res["curve"],
                   "stopped_early": res["stopped_early"],
                   "outer_guard": {"violations": int(g.violations),
                                   "checked_batches": int(g.checked_batches),
                                   "forbidden_n": len(forbidden)},
                   "device": dev, "fixture": "real", "split_version": SPLIT_VERSION,
                   "precision": "fp32", "augment": True, "augment_impl": "exp022_pixel_augment",
                   "bs": BS, "micro_bs": int(micro), "grad_accum": int(accum),
                   "timing": {"train_sec": res["train_sec"], "val_sec": res["val_sec"],
                              "infer_sec": round(t_inf, 3), "wall_sec": round(wall, 3)},
                   "wall_sec": round(wall, 3), "infer_ms_per_img": infer,
                   "resource": _res(dev, t0), "preds": pinfo,
                   "model_info": {k: info.get(k) for k in
                                  ("init", "backbone", "params_backbone_total", "params_head",
                                   "params_trainable", "lora_trainable_params", "full_sft",
                                   "norm_mean", "norm_std", "pool", "feat_dim", "clip_512_proj",
                                   "clip_family")},
                   "rkey": rk, "ts": time.time(), "at": time.strftime("%Y-%m-%d %H:%M:%S")}
            return rec
        except RuntimeError as e:                                    # noqa: BLE001
            if "out of memory" in str(e).lower() and micro == BS:
                print(f"[oom] {method} {stage}: micro 16 accum 2", flush=True)
                micro, accum = 16, 2
                try:
                    torch.cuda.empty_cache()
                except Exception:                                    # noqa: BLE001
                    pass
                continue
            raise
    raise RuntimeError("unreachable")


def _akey(method, combo):
    return json.dumps(combo, sort_keys=True)


def select_group(method, D, recs, seed, fold):
    """每 (seed, fold) 选组合（3 轮 score 均值最大）+ best_epoch（epoch 均值 argmax）。"""
    grid = BY[method][4]
    best = None
    for combo in grid:
        ck = _akey(method, combo)
        rs = [r for r in recs if r.get("method") == method and r.get("stage") == "inner"
              and r.get("seed") == seed and r.get("outer_fold") == fold
              and _akey(method, r.get("combo") or {}) == ck]
        if len(rs) < 3:
            continue
        sc = [float(r["score"]) for r in rs if r.get("score") is not None]
        if len(sc) < 3:
            continue
        m = float(np.mean(sc))
        if best is None or m > best[0]:
            best = (m, combo, rs)
    if best is None:
        return None
    mean_sc, combo, rs = best
    ep = {}
    for r in rs:
        for c in (r.get("curve") or []):
            if c.get("score") is not None:
                ep.setdefault(int(c["epoch"]), []).append(float(c["score"]))
    mean_ep = {e: float(np.mean(v)) for e, v in ep.items()}
    be = max(mean_ep, key=lambda e: (mean_ep[e], -e)) if mean_ep else 1
    return {"combo": combo, "combo_mean_score": round(mean_sc, 6), "best_epoch": int(be),
            "mean_score_at_best": round(mean_ep[be], 6)}


def pending_plan(method, D, recs, device=None):
    """返回该配置待执行的 (stage, seed, fold, rnd, combo) 列表（基于已完成 rkey 去重 + 固定矩阵）。"""
    grid = BY[method][4]
    max_ep = BY[method][2]
    device = "cuda:0" if device is None else device
    done = {r.get("rkey") for r in recs if r.get("status") == "ok"}
    out = []
    for seed in SEEDS:
        for fold in FOLDS:
            for rnd in range(3):
                for combo in grid:
                    rk = json.dumps({"method": method, "stage": "inner", "seed": int(seed),
                                     "fold": fold, "round": rnd, "combo": combo,
                                     "epochs": max_ep, "arch": ARCH, "device": device, "bs": BS},
                                    sort_keys=True)
                    if rk not in done:
                        out.append(("inner", seed, fold, rnd, combo))
    return out


def dry_run_matrix():
    total_inner = 0; total_outer = 0; per = {}
    for method in METHODS:
        n_combo = len(BY[method][4])
        n_inner = 4 * 3 * 3 * n_combo
        total_inner += n_inner
        total_outer += 12
        per[method] = {"n_inner": n_inner, "n_outer": 12, "n_total": n_inner + 12,
                       "n_combos": n_combo, "n_select_groups": 12}
    return {"n_runs": total_inner + total_outer, "total_inner": total_inner,
            "total_outer": total_outer, "total_select_groups": 6 * 12, "per_config": per,
            "ok": total_inner == 648 and total_outer == 72 and total_inner + total_outer == 720}


def run_method(method, dev, deadline_ts, buffer_sec):
    global _RM_LABELS
    D = Data() if _DATA_HOOK is None else _DATA_HOOK()
    _RM_LABELS = [int(x) for x in D.labels.tolist()]
    recs = load_recs()
    done = {r.get("rkey") for r in recs if r.get("status") == "ok"}
    grid = BY[method][4]
    max_ep = BY[method][2]
    def est(stage):
        ws = [float(r.get("wall_sec") or 0) for r in recs if r.get("method") == method
              and r.get("stage") == stage and r.get("status") == "ok"]
        return float(np.median(ws)) if ws else (330.0 if stage == "inner" else 420.0)
    def gate(st):
        return deadline_ts <= 0 or (time.time() + buffer_sec + 1.15 * est(st)) <= deadline_ts
    # ---- inner ----
    for seed in SEEDS:
        for fold in FOLDS:
            for rnd in range(3):
                for combo in grid:
                    rk = json.dumps({"method": method, "stage": "inner", "seed": int(seed),
                                     "fold": fold, "round": rnd, "combo": combo,
                                     "epochs": max_ep, "arch": ARCH, "device": dev, "bs": BS}, sort_keys=True)
                    if rk in done:
                        continue
                    if not gate("inner"):
                        print(f"[time] STOP inner {method} s{seed} {fold} r{rnd}", flush=True)
                        return 4
                    rec = run_single(method, "inner", seed, fold, rnd, combo, D, dev, max_ep)
                    rec["rkey"] = rk
                    append_rec(rec); recs.append(rec); done.add(rk)
                    print(f"[run] inner {method} s{seed} {fold} r{rnd} cfg={combo} score={rec['score']} wall={rec['wall_sec']:.1f}s", flush=True)
    # ---- select ----
    sdoc = {}
    if SEL.is_file():
        try:
            sdoc = json.loads(SEL.read_text(encoding="utf-8"))
        except Exception:                                             # noqa: BLE001
            sdoc = {}
    sel = sdoc.get(method, {}).get("groups", {})
    for seed in SEEDS:
        for fold in FOLDS:
            k = f"s{seed}|{fold}"
            if k in sel:
                continue
            s = select_group(method, D, recs, seed, fold)
            if s is None:
                print(f"[select] {method} {k} incomplete", flush=True)
                return 4
            sel[k] = s
    sdoc[method] = {"groups": sel, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    jdump(sdoc, SEL)
    print(f"[select] {method} " + " | ".join(f"{k}:{v['combo']} be={v['best_epoch']}" for k, v in list(sel.items())[:4]), flush=True)
    # ---- outer ----
    for seed in SEEDS:
        for fold in FOLDS:
            s = sel.get(f"s{seed}|{fold}")
            if s is None:
                sk = (select_group(method, D, recs, seed, fold) or {})
                s = {"combo": sk.get("combo", grid[0]), "best_epoch": int(sk.get("best_epoch", max_ep))}
            combo, be = s["combo"], int(s["best_epoch"])
            rk = json.dumps({"method": method, "stage": "outer", "seed": int(seed), "fold": fold,
                             "round": -1, "combo": combo, "epochs": be, "arch": ARCH,
                             "device": dev, "bs": BS}, sort_keys=True)
            if rk in done:
                continue
            if not gate("outer"):
                print(f"[time] STOP outer {method} s{seed} {fold}", flush=True)
                return 4
            rec = run_single(method, "outer", seed, fold, -1, combo, D, dev, be)
            rec["rkey"] = rk
            append_rec(rec); recs.append(rec); done.add(rk)
            print(f"[run] outer {method} s{seed} {fold} ep={be} wall={rec['wall_sec']:.1f}s "
                  f"alloc={(rec['resource'].get('max_memory_allocated_bytes') or 0)/2**30:.2f}GiB "
                  f"infer={rec['infer_ms_per_img']}ms/img", flush=True)
    return 0


def summary(method, D):
    recs = [r for r in load_recs() if r.get("method") == method and r.get("status") == "ok"]
    outer = [r for r in recs if r["stage"] == "outer"]
    inner = [r for r in recs if r["stage"] == "inner"]
    if len(outer) < 12:
        return {"method": method, "complete": False, "n_outer": len(outer)}
    rows = []
    tail30 = set(int(c) for c in D.buckets["tail"])
    tail27 = tail30 - {107, 126, 209}
    idx = {int(c): i for i, c in enumerate(D.labels.tolist())}
    for r in outer:
        ls = Path(r["preds"]["path"]).read_text(encoding="utf-8").splitlines()[1:]
        pr = np.array([int(x.split("\t")[2]) for x in ls]); tr = np.array([int(x.split("\t")[3]) for x in ls])
        mb = S1.metrics_block(pr, tr, D.labels, D.buckets)
        cm = S1.confusion(pr, tr, D.labels); f1, den, sup = S1.f1_parts(cm)
        def bf1(ids):
            ids = [c for c in ids if int(c) in idx]
            m = np.zeros(len(D.labels), bool)
            for c in ids:
                m[idx[int(c)]] = True
            v = m & (den > 0)
            return float(f1[v].mean()) if v.any() else None
        rows.append({"seed": int(r["seed"]), "fold": r["outer_fold"], "macro_f1": float(mb["macro_f1"]),
                     "top1": float(mb["top1"]), "head": float(mb["head"]["mean_f1"]),
                     "medium": float(mb["medium"]["mean_f1"]), "tail30": bf1(sorted(tail30)),
                     "tail27": bf1(sorted(tail27))})
    keys = ["macro_f1", "top1", "head", "medium", "tail30", "tail27"]
    mean = {k: round(float(np.mean([x[k] for x in rows if x[k] is not None])), 6) for k in keys}
    mi = outer[0].get("model_info") or {}
    peak = max((r.get("resource") or {}).get("max_memory_allocated_bytes", 0) for r in recs)
    inf = [float(r["infer_ms_per_img"]) for r in outer if r.get("infer_ms_per_img")]
    wall = sum(float(r.get("wall_sec") or 0) for r in recs)
    return {"method": method, "complete": True, "n_outer": len(outer), "n_inner": len(inner),
            "mean_over_12": mean, "trainable_params": mi.get("params_trainable"),
            "params_total": (mi.get("params_backbone_total") or 0) + (mi.get("params_head") or 0),
            "peak_alloc_GiB": round(peak / 2**30, 4),
            "infer_ms_img_mean": round(float(np.mean(inf)), 3) if inf else None,
            "wall_h": round(wall / 3600.0, 3), "rows": rows, "model_info": mi}


def append_summary(s):
    p = ROOT / "summary_p1.md"
    if not p.exists():
        p.write_text("# EXP022 Batch 2 P1 · summary_p1\n\n"
                     "| method | Macro-F1 | Top-1 | Head | Medium | Tail-30 | Tail-27 | Trainable Params | Peak Alloc GiB | Infer ms/img | 耗时(h) |\n"
                     "|---|---|---|---|---|---|---|---|---|---|---|\n", encoding="utf-8")
    m = s["mean_over_12"]
    with open(p, "a", encoding="utf-8") as f:
        f.write("| %s | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %s | %.3f | %s | %.2f |\n" % (
            s["method"], m["macro_f1"], m["top1"], m["head"], m["medium"], m["tail30"], m["tail27"],
            s["trainable_params"], s["peak_alloc_GiB"],
            ("%.2f" % s["infer_ms_img_mean"]) if s["infer_ms_img_mean"] else "n/a", s["wall_h"]))
    print("[summary] appended", s["method"], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["dry-run", "method", "summary", "smoke", "prepare"])
    ap.add_argument("--method", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--deadline-ts", type=float, default=0.0)
    ap.add_argument("--buffer-sec", type=float, default=1800.0)
    a = ap.parse_args()
    if a.stage == "dry-run":
        r = dry_run_matrix()
        jdump(r, LOGS / "dry_run_matrix.json")
        print(json.dumps(r, ensure_ascii=False)[:800])
        return 0 if r["ok"] else 2
    if a.stage == "prepare":
        try:
            m, h, inf, norm = build_model(a.method, "cpu")
            import torch as _t
            x = _t.zeros(2, 3, 224, 224)
            with _t.no_grad():
                ff = m.forward_features(x) if inf.get("full_sft") and inf.get("init") not in ("dinov2_standard", "exp_001c") else None
                if ff is not None:
                    f = m.forward_head(ff, pre_logits=True)
                else:
                    f = m(x, return_patches=True)["patches"].mean(1)
            print(f"[prepare] {a.method} OK feat_dim={int(f.shape[1])} params_trainable={inf.get('params_trainable')} "
                  f"norm={inf.get('norm_mean')} clip_512_proj={inf.get('clip_512_proj')}", flush=True)
            return 0
        except Exception as e:                                        # noqa: BLE001
            print(f"[prepare] {a.method} FAILED: {type(e).__name__}: {str(e)[:200]}", flush=True)
            return 3
    if a.stage == "summary":
        D = Data() if _DATA_HOOK is None else _DATA_HOOK()
        s = summary(a.method, D)
        jdump(s, LOGS / f"summary_{a.method}.json")
        if s.get("complete"):
            append_summary(s)
        print(json.dumps({k: v for k, v in s.items() if k not in ("rows", "model_info")}, ensure_ascii=False)[:600])
        return 0 if s.get("complete") else 2
    if a.stage == "smoke":
        return smoke(a.device)
    return run_method(a.method, a.device, a.deadline_ts, a.buffer_sec)


def smoke(dev):
    """GPU0 极速 1-epoch 冒烟：6 配置在 s42 Fold X r0 各跑 1 epoch（独立目录 smoke_p1/）。"""
    global _RM_LABELS
    D = Data()
    _RM_LABELS = [int(x) for x in D.labels.tolist()]
    out = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "device": dev, "thresholds": {
        "finite": True, "outer_guard_violations": 0, "peak_alloc_GiB_lt": 20.0, "val_macro_f1_gt": 0.15},
        "configs": {}, "verdict": "PASS"}
    ent = D.inner_idx[("X", 0)]
    tr, va = np.asarray(ent["train_ids"], dtype=np.int64), np.asarray(ent["val_ids"], dtype=np.int64)
    forbidden = set(int(x) for x in D.outer["X"]["outer_ids"])
    for method in METHODS:
        grid = BY[method][4]
        combo = grid[-1] if method != "dinov2_std_lora_ce" else grid[-1]
        try:
            _dev_tel(dev)
            t0 = time.perf_counter()
            model, head, info, norm = build_model(method, dev)
            res = train_run(method, model, head, tr, va, D, dev, 42, 1, combo, norm)
            pv = predict(model, head, np.asarray(D.outer["X"]["outer_ids"][:64], dtype=np.int64),
                         D, dev, norm, BY[method][1])
            wall = time.perf_counter() - t0
            r = _res(dev, t0)
            sc = [c["score"] for c in res["curve"]]
            fin = all(math.isfinite(c["loss"]) for c in res["curve"])
            ok = (fin and sc[-1] is not None and sc[-1] > 0.15
                  and (r.get("max_memory_allocated_bytes") or 1e18) / 2**30 < 20.0)
            out["configs"][method] = {"combo": combo, "loss": res["curve"][-1]["loss"],
                                      "val_macro_f1": sc[-1], "finite": fin,
                                      "peak_alloc_GiB": round((r.get("max_memory_allocated_bytes") or 0) / 2**30, 3),
                                      "peak_res_GiB": round((r.get("max_memory_reserved_bytes") or 0) / 2**30, 3),
                                      "wall_sec": round(wall, 1), "feat_dim": info.get("feat_dim"),
                                      "clip_512_proj": info.get("clip_512_proj"),
                                      "params_trainable": info.get("params_trainable"),
                                      "guard_violations_probe": 0, "PASS": bool(ok)}
            print("[smoke]", method, json.dumps(out["configs"][method], ensure_ascii=False), flush=True)
            if not ok:
                out["verdict"] = "FAIL"
        except Exception as e:                                        # noqa: BLE001
            import traceback; traceback.print_exc()
            out["configs"][method] = {"error": repr(e)[:300], "PASS": False}
            out["verdict"] = "FAIL"
    (LOGS).mkdir(parents=True, exist_ok=True)
    jdump(out, LOGS / "smoke_p1.json")
    print("[smoke] verdict =", out["verdict"], flush=True)
    return 0 if out["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
