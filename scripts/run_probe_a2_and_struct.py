#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_003 Stage 2 + Stage 3：336px 高密 Patch 与 Structure View 残差适配器（5-epoch 微调）。

变体：
  HR0                  复用 exp_002 的 B0（不重训，仅汇总）
  HR1                  A0_80_full 权重直接在 336 推理（不训练）
  HR2-Control-224      224×224 继续微调 5 epoch（剥离"多训 5 轮"混淆；同时是 S0）
  HR2-336              336×336 继续微调 5 epoch
  S1                   纯灰度三通道 repeat(gray,3) 224 5ep
  S2                   Structure View + 残差 1×1 Adapter 224 5ep
  S3                   RGB + 稀疏结构视图（p=0.15，L = L_rgb + 0.2 L_struct + 0.1 L_symKL）

所有微调均从 `A0_80_full_s42/best_val_macro_f1.pt` 初始化，仅用 train_backbone，`--resume auto`。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from data.jiandu_dataset import JianduDataset, build_transform
from data.jiandu_manifest import DEFAULT_MANIFEST, build_index, class_counts, read_rows
from models.backbone_factory import build_model, make_param_groups
from models.structure_adapter import ResidualStructureAdapter, build_struct_view
from utils.metrics import class_buckets_from_train_counts, compute_all_metrics

NUM_CLASSES = 254
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- #
class ViewDataset(Dataset):
    """mode: rgb | gray | struct；返回 [3,H,W] 的 [0,1] 张量（归一化在模型里做）。"""

    def __init__(self, root: Path, rows: List[dict], mode: str, size: int):
        self.root, self.rows, self.mode, self.size = Path(root), rows, mode, size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        r = self.rows[i]
        img = Image.open(self.root / r["rel_path"]).convert("L")
        img = img.resize((self.size, self.size), Image.BICUBIC)
        gray = np.asarray(img, dtype=np.float32) / 255.0
        if self.mode == "struct":
            arr = build_struct_view(gray)
        else:
            arr = np.stack([gray] * 3, axis=0)
        return {"image": torch.from_numpy(arr), "target": int(r["class_id"]),
                "sample_id": r["sample_id"], "source_id": r["source_id"]}


class ViewNet(nn.Module):
    def __init__(self, backbone: nn.Module, mode: str):
        super().__init__()
        self.backbone = backbone
        self.mode = mode
        self.adapter = ResidualStructureAdapter() if mode == "struct" else None
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x01: torch.Tensor, mode: Optional[str] = None) -> Dict[str, torch.Tensor]:
        mode = mode or self.mode
        x = x01
        if mode == "struct":
            x = self.adapter(x) if self.adapter is not None else x
        x = (x - self.mean) / self.std
        return self.backbone(x, return_patches=False)


# --------------------------------------------------------------------------- #
def rows_for(index, split: str, splits_dir: Path | None = None) -> List[dict]:
    """manifest 五分区直接用 index；派生的 val_rank_tune / val_rank_eval 从 exp_002 splits CSV 读，
    并用 manifest 行补 width/height/freq_bucket（分辨率分桶需要）。"""
    if split in ("val_rank_tune", "val_rank_eval", "pair_fit", "pair_dev", "agent_train"):
        if splits_dir is None:
            raise ValueError("派生分区需要 splits_dir")
        all_rows = {}
        for sp in ("train_backbone", "train_policy", "val_model"):
            for r in index.rows(sp):
                all_rows[r["sample_id"]] = r
        import csv as _csv
        out = []
        with (splits_dir / f"rows_{split}.csv").open("r", encoding="utf-8-sig", newline="") as fh:
            for r in _csv.DictReader(fh):
                base = all_rows.get(r["sample_id"], {})
                merged = dict(base)
                merged.update(r)
                for k in ("width", "height", "freq_bucket", "resolution_bucket"):
                    if not merged.get(k) and base.get(k):
                        merged[k] = base[k]
                out.append(merged)
        return out
    return index.rows(split)


def eval_split(model: ViewNet, root: str, rows: List[dict], mode: str, size: int, device,
               batch: int = 64, n_cls: int = NUM_CLASSES):
    loader = DataLoader(ViewDataset(Path(root), rows, mode, size), batch_size=batch,
                        shuffle=False, num_workers=8, pin_memory=True)
    logits, ys, sids = [], [], []
    model.eval()
    with torch.no_grad():
        for b in loader:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(b["image"].to(device, non_blocking=True), mode=mode)
            logits.append(out["logits"].float().cpu())
            ys.append(b["target"].cpu())
            sids.extend([str(s) for s in b["sample_id"]])
    return torch.cat(logits).numpy(), torch.cat(ys).numpy(), sids


def metrics_from_logits(logits: np.ndarray, y: np.ndarray, rows: List[dict],
                        train_counts: List[int], masks) -> Dict[str, object]:
    from data.jiandu_dataset import resolution_bucket
    freq = [r.get("freq_bucket") or "Medium" for r in rows]
    res = []
    for r in rows:
        if r.get("resolution_bucket"):
            res.append(r["resolution_bucket"])
        elif r.get("width") and r.get("height"):
            res.append(resolution_bucket(int(r["width"]), int(r["height"])))
        else:
            res.append("96_160")
    priors = np.asarray(train_counts, dtype=np.float64)
    priors = np.log(np.clip(priors / priors.sum(), 1e-12, None))
    m = compute_all_metrics(logits, y, [f"c{i}" for i in range(NUM_CLASSES)], freq, res,
                            log_prior=priors, gamma=0.0, num_classes=NUM_CLASSES,
                            class_buckets=class_buckets_from_train_counts(train_counts),
                            class_train_counts=train_counts)
    return {k: v for k, v in m.items() if not k.startswith("_")}


# --------------------------------------------------------------------------- #
def train_one(name: str, mode: str, size: int, args, index, train_counts, device,
              ckpt_dir: Path) -> Dict[str, object]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    backbone, meta = build_model("dinov2_b14_full", num_classes=NUM_CLASSES, torch_home=args.torch_home)
    st = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    backbone.load_state_dict(st["model"])
    model = ViewNet(backbone, mode).to(device)

    groups = make_param_groups(model.backbone, "dinov2_b14_full",
                               {"top_lr": args.top_lr, "head_lr": args.head_lr, "llrd": args.llrd})
    if model.adapter is not None:
        groups.append({"params": list(model.adapter.parameters()), "lr": 1e-3, "weight_decay": 0.0,
                       "name": "struct_adapter"})
    opt = torch.optim.AdamW(groups)
    micro = args.micro_batch if size == 224 else max(8, args.micro_batch // 2)
    accum = max(1, args.eff_batch // micro)

    rows = rows_for(index, "train_backbone")
    ds = ViewDataset(Path(args.data_root), rows, mode, size)
    loader = DataLoader(ds, batch_size=micro, shuffle=True, num_workers=8, pin_memory=True,
                        drop_last=True)
    steps_per_epoch = max(1, len(loader) // accum)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(total_steps * 0.10))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.cuda.amp.GradScaler(enabled=False)

    start_epoch, gstep = 0, 0
    last_p, best_p = ckpt_dir / "last.pt", ckpt_dir / "best_val_rank_tune.pt"
    best_tune = -1e9
    if args.resume != "off" and last_p.is_file():
        s = torch.load(last_p, map_location="cpu", weights_only=False)
        model.backbone.load_state_dict(s.get("backbone") or s["model"])   # 兼容旧格式
        if model.adapter is not None and s.get("adapter") is not None:
            model.adapter.load_state_dict(s["adapter"])
        opt.load_state_dict(s["optimizer"])
        sched.load_state_dict(s["scheduler"])
        start_epoch, gstep, best_tune = s["epoch"] + 1, s["gstep"], s.get("best_tune", -1e9)
        print(f"[{name}] resume epoch={start_epoch} gstep={gstep} best={best_tune:.4f}", flush=True)

    tune_rows = rows_for(index, "val_rank_tune", Path(args.splits_dir))
    print(f"[{name}] mode={mode} size={size} micro={micro} accum={accum} "
          f"steps/ep={steps_per_epoch} total={total_steps}", flush=True)

    t0 = time.time()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        running, nb = 0.0, 0
        opt.zero_grad(set_to_none=True)
        stop_now = False
        for it, b in enumerate(loader):
            x = b["image"].to(device, non_blocking=True)
            y = b["target"].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(x, mode=mode)
                loss = F.cross_entropy(out["logits"], y)
                if name == "S3" and np.random.rand() < args.p_struct:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        out_s = model(x, mode="struct")
                        loss = loss + 0.2 * F.cross_entropy(out_s["logits"], y)
                        p = F.log_softmax(out["logits"].float() / 2.0, dim=-1)
                        q = F.log_softmax(out_s["logits"].float() / 2.0, dim=-1)
                        sym = 0.5 * (F.kl_div(p, q.exp(), reduction="batchmean")
                                     + F.kl_div(q, p.exp(), reduction="batchmean"))
                        loss = loss + 0.1 * sym
            if not torch.isfinite(loss):
                raise SystemExit(f"[abort] {name} loss 非有限 at epoch={epoch} it={it}")
            (loss / accum).backward()
            running += float(loss)
            nb += 1
            if (it + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                gstep += 1
                if args.max_steps and gstep >= args.max_steps:
                    stop_now = True
                    break
                if gstep % 100 == 0:
                    print(f"  [{name}] ep{epoch} step{gstep}/{total_steps} loss={running/max(1,nb):.4f} "
                          f"lr={opt.param_groups[0]['lr']:.2e}", flush=True)
        if stop_now:
            print(f"[{name}] smoke: {gstep} steps 完成，无 NaN", flush=True)
            return {"name": name, "smoke": True, "steps": gstep}
        model.eval()
        tl, ty, _ = eval_split(model, args.data_root, tune_rows, mode, size, device)
        tune_m = metrics_from_logits(tl, ty, tune_rows, train_counts, None)
        print(f"[{name}] epoch {epoch} tune macro-F1={tune_m['balanced_macro_f1']:.4f} "
              f"top1={tune_m['balanced_top1']:.4f} ({(time.time()-t0)/60:.1f} min)", flush=True)
        torch.save({"backbone": model.backbone.state_dict(),
                    "adapter": (model.adapter.state_dict() if model.adapter is not None else None),
                    "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "epoch": epoch, "gstep": gstep,
                    "best_tune": max(best_tune, tune_m["balanced_macro_f1"])}, last_p)
        if tune_m["balanced_macro_f1"] > best_tune:
            best_tune = tune_m["balanced_macro_f1"]
            torch.save({"backbone": model.backbone.state_dict(),
                        "adapter": (model.adapter.state_dict() if model.adapter is not None else None),
                        "epoch": epoch, "best_tune": best_tune}, best_p)
    return {"name": name, "mode": mode, "size": size, "epochs": args.epochs,
            "best_tune_macro_f1": round(float(best_tune), 4),
            "minutes": round((time.time() - t0) / 60, 1), "steps_per_epoch": steps_per_epoch}


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="Stage2/3 探针")
    ap.add_argument("--variants", default="HR1,HR2-Control-224,HR2-336,S1,S2,S3")
    ap.add_argument("--data-root", default=str(Path.home() / "data/LZ/data/Jiandu_Core_254"))
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--init-ckpt", default="checkpoints/exp_001c/A0_80_full_s42/best_val_macro_f1.pt")
    ap.add_argument("--torch-home", default=str(Path.home() / "data/LZ/torch_home"))
    ap.add_argument("--out", default="experiments/exp_003_complementary_evidence_probes")
    ap.add_argument("--ckpt-dir", default="checkpoints/exp_003")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--eff-batch", type=int, default=128)
    ap.add_argument("--top-lr", type=float, default=2e-5)
    ap.add_argument("--head-lr", type=float, default=1e-4)
    ap.add_argument("--llrd", type=float, default=0.75)
    ap.add_argument("--p-struct", type=float, default=0.15)
    ap.add_argument("--splits-dir", default="experiments/exp_002_comparator_and_gate3/splits")
    ap.add_argument("--resume", default="auto")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0, help=">0 时只跑这么多 optimizer step（smoke 用）")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    out = Path(args.out)
    (out / "results").mkdir(parents=True, exist_ok=True)
    index = build_index(read_rows(args.manifest, verify=False), allow_sealed=False)
    train_counts = class_counts(index.rows("train_backbone"))
    masks = {b: (class_buckets_from_train_counts(train_counts) == i) for i, b in enumerate(("Head", "Medium", "Tail"))}

    plan = {
        "HR1": ("rgb", 336, False),
        "HR2-Control-224": ("rgb", 224, True),
        "HR2-336": ("rgb", 336, True),
        "S1": ("gray", 224, True),
        "S2": ("struct", 224, True),
        "S3": ("rgb", 224, True),
    }
    results: Dict[str, object] = {}
    ckpt_root = Path(args.ckpt_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    eval_rows = rows_for(index, "val_rank_eval", Path(args.splits_dir))

    for name in [v.strip() for v in args.variants.split(",") if v.strip()]:
        if name == "HR0":
            results["HR0"] = {"note": "复用 exp_002 B0（不重训）"}
            continue
        mode, size, do_train = plan[name]
        if do_train:
            info = train_one(name, mode, size, args, index, train_counts, device, ckpt_root / name)
            results[name] = info
        # ---- 评估 ----
        backbone, _ = build_model("dinov2_b14_full", num_classes=NUM_CLASSES, torch_home=args.torch_home)
        model = ViewNet(backbone, mode).to(device)
        bp = ckpt_root / name / "best_val_rank_tune.pt"
        if do_train and bp.is_file():
            st = torch.load(bp, map_location="cpu", weights_only=False)
            model.backbone.load_state_dict(st.get("backbone") or st["model"])
            if model.adapter is not None and st.get("adapter") is not None:
                model.adapter.load_state_dict(st["adapter"])
        else:
            st = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
            model.backbone.load_state_dict(st["model"])
        ev_mode = "rgb" if name == "S3" else mode
        tl, ty, sids = eval_split(model, args.data_root, eval_rows, ev_mode, size, device)
        m = metrics_from_logits(tl, ty, eval_rows, train_counts, masks)
        np.savez_compressed(out / "results" / f"logits_{name}.npz", logits=tl.astype(np.float16),
                            targets=ty, sample_id=np.array(sids))
        results[name] = {**(results.get(name) or {}), "eval": {
            "top1": m["balanced_top1"], "macro_f1": m["balanced_macro_f1"],
            "f1_head": m["f1_head"], "f1_medium": m["f1_medium"], "f1_tail": m["f1_tail"],
            "identity_err": m["bucket_identity_error"], "ece": m["ece"], "nll": m["nll"],
            "res": {k: m.get(f"top1_res_{k}") for k in ("lt64", "64_96", "96_160", "160_256", "gt256")}}}
        print(f"[{name}] eval top1={m['balanced_top1']:.4f} macro={m['balanced_macro_f1']:.4f}", flush=True)
        (out / "results" / "stage23_hr_struct.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[stage23] → {out/'results'/'stage23_hr_struct.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
