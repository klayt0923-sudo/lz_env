#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_001：GlyphProbe Phase 1 基线训练/评测脚本（DINOv2-B/14）。

对应 SPEC §4.1 的四组实验：
    A0_100      train_full      标准 CE        seed 42
    A1_100      train_full      Logit-Adj γ=1  seed 42
    A1_80_s42   train_backbone  Logit-Adj γ=1  seed 42
    A1_80_s3407 train_backbone  Logit-Adj γ=1  seed 3407

运行（远程 2×3090）：
    torchrun --nproc_per_node=2 train_baseline.py \
      --exp-name A1_80_s42 --train-split train_backbone --loss logit_adjusted --gamma 1.0 \
      --seed 42 --epochs 15 --batch-size 32 --grad-accum 2 --amp bf16 \
      --data-root "$DATA_ROOT/Jiandu_Core_254" --ckpt-dir checkpoints/exp_001/A1_80_s42

断点续训：`--resume auto`（默认）会从 `<ckpt-dir>/last.pt` 恢复 model/optim/sched/scaler/
epoch/global_step/best_metric/rng，断卡后无损接力。

安全红线：
    * 绝不访问 ``val_agent``（Dataset 层直接抛 SealedSplitError）；
    * 单片显存 ≥ 22 GB、loss 出现 NaN/Inf、或 epoch2 val top1 < 5% → 立即 SystemExit；
    * 不执行任何关机指令（是否关机由外层包装脚本 / 用户决定）。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from data.jiandu_dataset import JianduDataset, build_transform
from data.jiandu_manifest import (DEFAULT_MANIFEST, MANIFEST_SHA256, build_index,
                                  class_counts, read_rows)
from models.backbone_factory import (ARCH_FAMILY, ARCH_LR, build_model,
                                     count_parameters, make_param_groups)
from models.losses import build_criterion, build_log_prior
from utils.metrics import (class_buckets_from_train_counts, compute_all_metrics,
                          format_metrics, negative_log_likelihood, softmax as np_softmax)

MAX_EPOCHS = 15
PATIENCE = 15   # SPEC exp_001b：取消早停（余弦调度中段会误杀）
HARD_LIMIT_HOURS = 7.5
MAX_MEM_GB = 22.0
MIN_EPOCH2_TOP1 = 0.05


# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="GlyphProbe Phase 1 baseline (Jiandu-254 v1.0)")
    ap.add_argument("--exp-name", required=True, help="实验编号，如 A1_80_s42")
    ap.add_argument("--train-split", default="train_full", choices=["train_full", "train_backbone"])
    ap.add_argument("--loss", default="logit_adjusted", choices=["logit_adjusted", "ce"])
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--batch-size", type=int, default=32, help="每卡 batch")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--arch", default="dinov2_b14_last4",
                    choices=sorted(ARCH_FAMILY.keys()),
                    help="骨干类型（含 exp_001c 新增的 2024–2025 前沿架构）")
    ap.add_argument("--top-lr", type=float, default=None, help="覆盖该 arch 的骨干顶层学习率")
    ap.add_argument("--llrd", type=float, default=None, help="覆盖 Layer-wise LR Decay 系数")
    ap.add_argument("--head-lr", type=float, default=None, help="覆盖 proj/head 学习率")
    ap.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "off"])
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--lr-proj", type=float, default=3e-4)
    ap.add_argument("--lr-head", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--grayscale", action="store_true")
    ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT", ""))
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--expected-sha256", default=MANIFEST_SHA256)
    ap.add_argument("--backbone-ckpt", default=os.environ.get("DINOV2_CKPT", ""))
    ap.add_argument("--prefer-timm", action="store_true")
    ap.add_argument("--ckpt-dir", default="checkpoints/exp_001")
    ap.add_argument("--outdir", default="experiments/exp_001_jiandu_baseline")
    ap.add_argument("--resume", default="auto", help="auto | off | 显式 checkpoint 路径")
    ap.add_argument("--smoke", action="store_true", help="冒烟模式：只跑 --max-steps 步")
    ap.add_argument("--max-steps", type=int, default=0, help=">0 时覆盖总步数（冒烟用）")
    ap.add_argument("--allow-test-frozen", action="store_true",
                    help="显式允许评估 test_frozen（默认 False；该分区已标记为 EXPOSED_BENCHMARK_SPLIT）")
    ap.add_argument("--export-logits", action="store_true",
                    help="结束时在 train_policy/val_model/test_frozen 导出预测 logits（A1_80 用）")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-ddp", action="store_true", help="单卡调试")
    ap.add_argument("--eval-only", action="store_true",
                    help="跳过训练，直接评测 --resume 指定的 checkpoint 并导出 logits（补算指标用）")
    return ap.parse_args(argv)


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def rank() -> int:
    return dist.get_rank() if is_dist() else 0


def world_size() -> int:
    return dist.get_world_size() if is_dist() else 1


def is_main() -> bool:
    return rank() == 0


def log(msg: str) -> None:
    if is_main():
        print(msg, flush=True)


def json_safe(obj):
    """把 metrics/pred 等含 numpy 的科学计数结构转成可 JSON 序列化的形式。

    规则：丢弃以下划线开头的内部字段（如 _per_class_f1 / _pred_balanced），
    ndarray → list，numpy 标量 → python 标量，NaN → None。
    """
    import math as _math

    import numpy as _np

    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, _np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, _np.generic):
        obj = obj.item()
    if isinstance(obj, float) and _math.isnan(obj):
        return None
    return obj


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
def build_loaders(args: argparse.Namespace, mean=None, std=None) -> Tuple[DataLoader, DataLoader, List[int]]:
    rows = read_rows(args.manifest, verify=True, expected=args.expected_sha256)
    index = build_index(rows, allow_sealed=False)

    train_ds = JianduDataset(args.data_root, args.train_split, args.manifest, index=index,
                             transform=build_transform(True, args.img_size, args.grayscale, mean=mean, std=std),
                             grayscale=args.grayscale, verify_manifest=False)
    val_ds = JianduDataset(args.data_root, "val_model", args.manifest, index=index,
                           transform=build_transform(False, args.img_size, args.grayscale, mean=mean, std=std),
                           grayscale=args.grayscale, verify_manifest=False)

    sampler = DistributedSampler(train_ds, num_replicas=world_size(), rank=rank(),
                                 shuffle=True, seed=args.seed) if world_size() > 1 else None
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=max(2, args.num_workers // 2),
        pin_memory=True,
    )
    counts = class_counts(train_ds.rows)
    log(f"[data] train={args.train_split} n={len(train_ds)} val_model n={len(val_ds)} "
        f"classes={len(counts)} nonzero_classes={sum(1 for c in counts if c > 0)}")
    log(f"[data] resolution buckets(train)={train_ds.resolution_buckets}")
    return train_loader, val_loader, counts


def move(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = dict(batch)
    out["image"] = batch["image"].to(device, non_blocking=True)
    out["target"] = batch["target"].to(device, non_blocking=True)
    return out


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device,
             class_names: List[str], log_prior: torch.Tensor, gamma: float,
             num_classes: int = 254, class_buckets=None,
             class_train_counts=None) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, List[str], List[str]]:
    model.eval()
    logits_all: List[np.ndarray] = []
    targets_all: List[np.ndarray] = []
    freq_all: List[str] = []
    res_all: List[str] = []
    from data.jiandu_manifest import resolution_bucket

    with torch.no_grad():
        for batch in loader:
            batch = move(batch, device)
            out = model(batch["image"], return_patches=False)
            logits_all.append(out["logits"].float().cpu().numpy())
            targets_all.append(batch["target"].cpu().numpy())
            freq_all.extend(list(batch["freq_bucket"]))
            for w, h in batch["orig_size"].cpu().numpy():
                res_all.append(resolution_bucket(int(w), int(h)))

    logits = np.concatenate(logits_all, 0) if logits_all else np.zeros((0, num_classes))
    targets = np.concatenate(targets_all, 0) if targets_all else np.zeros((0,), dtype=np.int64)
    metrics = compute_all_metrics(logits, targets, class_names, freq_all, res_all,
                                  log_prior=log_prior.cpu().numpy(), gamma=gamma,
                                  num_classes=num_classes,
                                  class_buckets=class_buckets,
                                  class_train_counts=class_train_counts)
    model.train()
    return metrics, logits, targets, freq_all, res_all


def save_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                    scheduler: Any, scaler: Any, epoch: int, global_step: int,
                    best_metric: float, args: argparse.Namespace, extra: Optional[Dict] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = model.module if hasattr(model, "module") else model
    state = {
        "model": raw.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "global_step": global_step,
        "best_metric": best_metric,
        "rng_states": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        "args": vars(args),
        "manifest_sha256": args.expected_sha256,
    }
    if extra:
        state.update(extra)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def resume_path(ckpt_dir: Path, resume: str) -> Optional[Path]:
    if resume.lower() in ("off", "none", "false", "0", ""):
        return None
    if resume.lower() == "auto":
        last = ckpt_dir / "last.pt"
        return last if last.is_file() else None
    p = Path(resume)
    if not p.is_file():
        raise FileNotFoundError(f"--resume 指定的 checkpoint 不存在：{p}")
    return p


# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not args.no_ddp and world_size() == 0 and "RANK" in os.environ:
        dist.init_process_group(backend="nccl", init_method="env://")
    use_ddp = not args.no_ddp and is_dist()

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device(args.device if args.device != "cuda" else "cpu")

    set_seed(args.seed + rank())
    if not args.data_root:
        raise SystemExit("必须通过 $DATA_ROOT 或 --data-root 提供数据根目录")

    ckpt_dir = Path(args.ckpt_dir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    backbone_model, arch_meta = build_model(
        args.arch, num_classes=254,
        pretrained=True, backbone_ckpt=args.backbone_ckpt or None,
        torch_home=os.environ.get("TORCH_HOME"))
    log(f"[arch] {args.arch} family={arch_meta['family']} embed_dim={arch_meta['embed_dim']} "
        f"drop_path={arch_meta['drop_path']} norm={'CLIP' if args.arch == 'clip_vitb16' else 'ImageNet'}")

    train_loader, val_loader, counts = build_loaders(args, mean=arch_meta["mean"], std=arch_meta["std"])
    class_buckets = class_buckets_from_train_counts(counts)
    steps_per_epoch = max(1, len(train_loader) // max(1, args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps > 0:
        total_steps = args.max_steps

    log(f"[setup] exp={args.exp_name} split={args.train_split} loss={args.loss} γ={args.gamma} "
        f"seed={args.seed} epochs={args.epochs} bs/卡={args.batch_size} accum={args.grad_accum} "
        f"world={world_size()} steps/epoch={steps_per_epoch} total_steps={total_steps}")

    # ---- 模型 ----
    model = backbone_model.to(device)
    log(f"[model] {count_parameters(model)}")
    if use_ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=False)

    criterion = build_criterion("ce" if args.loss == "ce" else "logit_adjusted", counts,
                                gamma=args.gamma, num_classes=len(counts),
                                label_smoothing=args.label_smoothing).to(device)
    log_prior = build_log_prior(counts, len(counts))

    raw_model = model.module if hasattr(model, "module") else model
    overrides = {"top_lr": args.top_lr, "head_lr": args.head_lr, "llrd": args.llrd}
    optimizer = torch.optim.AdamW(make_param_groups(raw_model, args.arch, overrides))
    log(f"[optim] {len(optimizer.param_groups)} 个参数组："
        + ", ".join(f"{g.get('name', '?')}:lr={g['lr']:.2e}" for g in optimizer.param_groups))

    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = args.amp != "off" and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and args.amp == "fp16")

    # ---- 断点续训 ----
    start_epoch, global_step, best_metric = 0, 0, -1.0
    ckpt = resume_path(ckpt_dir, args.resume)
    if ckpt is not None:
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if state.get("scheduler") and scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])
        if state.get("scaler") and scaler is not None:
            scaler.load_state_dict(state["scaler"])
        start_epoch = int(state.get("epoch", 0))
        global_step = int(state.get("global_step", 0))
        best_metric = float(state.get("best_metric", -1.0))
        log(f"[resume] 从 {ckpt} 恢复：epoch={start_epoch} step={global_step} best={best_metric:.4f}")
    else:
        log("[resume] 未找到 checkpoint，从头训练")

    _rows = read_rows(args.manifest, verify=False)
    _names = {r["class_id"]: r["class_name"] for r in _rows}
    class_names = [_names[str(i)] for i in range(len(counts))]

    if args.eval_only:
        log("[eval-only] 跳过训练，直接评测 --resume 指定的 checkpoint")
        start_epoch = args.epochs
        if ckpt is None:
            fb = ckpt_dir / "best_val_macro_f1.pt"
            if fb.is_file():
                state = torch.load(fb, map_location="cpu", weights_only=False)
                raw_model.load_state_dict(state["model"])
                best_metric = float(state.get("best_metric", -1.0))
                log("[eval-only] 载入 " + str(fb) + " best=" + f"{best_metric:.4f}")

    n_batches = len(train_loader)
    opt_steps_per_epoch = max(1, n_batches // max(1, args.grad_accum))
    train_audit = {
        "len_train_loader": n_batches,
        "micro_batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch_per_step": args.batch_size * args.grad_accum * world_size(),
        "opt_steps_per_epoch": opt_steps_per_epoch,
        "sched_steps_per_epoch": opt_steps_per_epoch,
        "total_opt_steps": total_steps,
        "warmup_steps": int(total_steps * args.warmup_ratio),
        "dataset_train_size": len(train_loader.dataset),
    }
    log("[audit] " + json.dumps(train_audit, ensure_ascii=False))

    history: List[Dict[str, Any]] = []
    tokens_seen = 0
    t_start = time.time()
    iters_seen = 0

    for epoch in range(start_epoch, args.epochs):
        if world_size() > 1 and isinstance(train_loader.sampler, DistributedSampler):
            train_loader.sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        t_epoch = time.time()

        for it, batch in enumerate(train_loader):
            batch = move(batch, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(batch["image"])
                loss = criterion(out["logits"], batch["target"])
                loss = loss / args.grad_accum

            if not torch.isfinite(loss):
                raise SystemExit(f"[abort] loss 非有限值（{loss.item()}）于 epoch={epoch} it={it}")

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running += float(loss.item()) * args.grad_accum
            iters_seen += 1
            tokens_seen += int(batch["image"].shape[0]) * world_size()

            if (it + 1) % args.grad_accum == 0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 50 == 0:
                    lr_now = optimizer.param_groups[0]["lr"]
                    mem = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
                    log(f"[train] epoch={epoch} step={global_step} loss={running / max(1, it + 1):.4f} "
                        f"lr_bb={lr_now:.2e} mem={mem:.1f}GB")
                    if mem >= MAX_MEM_GB:
                        raise SystemExit(f"[abort] 峰值显存 {mem:.1f}GB ≥ {MAX_MEM_GB}GB")

                if iters_seen == 500:
                    elapsed = time.time() - t_start
                    sps = tokens_seen / max(elapsed, 1e-6)
                    est_hours = (total_steps * args.grad_accum * args.batch_size * world_size()) / max(sps, 1e-6) / 3600
                    log(f"[throughput] {sps:.1f} samples/s → 预估总耗时 {est_hours:.2f} h")
                    if est_hours > HARD_LIMIT_HOURS:
                        new_epochs = max(1, int(args.epochs * HARD_LIMIT_HOURS / est_hours))
                        log(f"[warn] 预估 {est_hours:.2f}h 超红线 {HARD_LIMIT_HOURS}h，"
                            f"epochs {args.epochs} → {new_epochs}")
                        args.epochs = new_epochs
                        total_steps = steps_per_epoch * new_epochs

            if args.max_steps and global_step >= args.max_steps:
                break

        # ---- epoch 结束：验证 ----
        if is_main():
            metrics, logits, targets, freq_b, res_b = evaluate(model, val_loader, device,
                                                               class_names, log_prior, args.gamma,
                                                               len(counts), class_buckets, counts)
            score = metrics["balanced_macro_f1"]
            log(f"[val] epoch={epoch} " + format_metrics(metrics))
            _lrs = [g["lr"] for g in optimizer.param_groups]
            history.append({"epoch": epoch, "step": global_step, "val_model": json_safe(metrics),
                            "seconds": round(time.time() - t_epoch, 1),
                            "lr_max": max(_lrs), "lr_min": min(_lrs),
                            "opt_steps_done": global_step,
                            "sched_steps_done": scheduler.last_epoch,
                            "epoch_audit": train_audit})
            (outdir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")

            if epoch >= 1 and metrics["balanced_top1"] < MIN_EPOCH2_TOP1:
                raise SystemExit(f"[abort] epoch2 val_model top1={metrics['balanced_top1']:.4f} < "
                                 f"{MIN_EPOCH2_TOP1}")

            if score > best_metric:
                best_metric = score
                save_checkpoint(ckpt_dir / "best_val_macro_f1.pt", model, optimizer, scheduler, scaler,
                                epoch, global_step, best_metric, args)
                log(f"[ckpt] 新最优 macro-F1={best_metric:.4f} → best_val_macro_f1.pt")

            save_checkpoint(ckpt_dir / "last.pt", model, optimizer, scheduler, scaler,
                            epoch + 1, global_step, best_metric, args)

            if len(history) - (start_epoch + 1) >= args.patience:
                recent = [h["val_model"]["balanced_macro_f1"] for h in history[-(args.patience + 1):]]
                if max(recent) <= recent[0] + 1e-6:
                    log(f"[early-stop] 连续 {args.patience} epoch 无提升，提前结束")
                    break

        if is_dist():
            dist.barrier()
        if args.max_steps and global_step >= args.max_steps:
            log(f"[smoke] 达到 max_steps={args.max_steps}，跳出")
            break

    # ---- 收尾：best 权重 + test_frozen 一次性评估 + 可选导出 logits ----
    if is_main():
        summary: Dict[str, Any] = {
            "exp_name": args.exp_name, "train_split": args.train_split, "loss": args.loss,
            "gamma": args.gamma, "seed": args.seed, "epochs": args.epochs,
            "global_step": global_step, "best_val_macro_f1": best_metric,
            "world_size": world_size(), "amp": args.amp,
            "manifest_sha256": args.expected_sha256,
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else 0.0,
            "elapsed_min": round((time.time() - t_start) / 60, 2),
        }
        best_path = ckpt_dir / "best_val_macro_f1.pt"
        last_path = ckpt_dir / "last.pt"
        ckpt_audit = {
            "best_exists": best_path.is_file(),
            "last_exists": last_path.is_file(),
            "loaded": None, "loaded_epoch": None, "loaded_best_metric": None,
        }
        if best_path.is_file() and not args.eval_only:
            state = torch.load(best_path, map_location="cpu", weights_only=False)
            raw_model.load_state_dict(state["model"])
            ckpt_audit.update(loaded="best_val_macro_f1.pt",
                              loaded_epoch=int(state.get("epoch", -1)),
                              loaded_best_metric=float(state.get("best_metric", -1.0)))
            log(f"[final] 载入 best checkpoint（epoch={state.get('epoch')}，"
                f"val_macro_f1={state.get('best_metric')}）")
        elif args.eval_only:
            ckpt_audit.update(loaded="--resume 指定文件",
                              loaded_epoch=None,
                              loaded_best_metric=float(best_metric))
        else:
            ckpt_audit.update(loaded="当前权重（警告：best 缺失）")
            log("[WARN] 未找到 best_val_macro_f1.pt，本次评估使用当前权重")

        # 温度标定：只在 val_model 上拟合 T*（最小化 NLL）
        val_metrics, val_logits, val_targets, _, _ = evaluate(
            model, val_loader, device, class_names, log_prior, args.gamma, len(counts),
            class_buckets, counts)
        T_star, val_nll_T, best_nll = 1.0, float("nan"), float("inf")
        for t in np.linspace(0.5, 5.0, 181):
            nll_t = negative_log_likelihood(np_softmax(val_logits / t), val_targets)
            if nll_t < best_nll:
                best_nll, T_star, val_nll_T = float(nll_t), float(t), float(nll_t)
        log(f"[calibration] T*={T_star:.2f}（val NLL={val_nll_T:.4f}）")

        summary["temperature"] = {"T": round(T_star, 3), "val_nll_at_T": round(val_nll_T, 4)}
        summary["checkpoint_audit"] = ckpt_audit
        summary["val_model"] = json_safe(val_metrics)

        if args.allow_test_frozen:
            log("[WARN] --allow-test-frozen 已开启：将评估 test_frozen（该分区为 EXPOSED_BENCHMARK_SPLIT）")
            test_ds = JianduDataset(args.data_root, "test_frozen", args.manifest,
                                    transform=build_transform(False, args.img_size, args.grayscale,
                                                              mean=arch_meta["mean"], std=arch_meta["std"]),
                                    grayscale=args.grayscale, verify_manifest=False)
            test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                                     num_workers=max(2, args.num_workers // 2), pin_memory=True)
            test_metrics, test_logits, test_targets, test_freq, test_res = evaluate(
                model, test_loader, device, class_names, log_prior, args.gamma, len(counts),
                class_buckets, counts)
            calibrated = compute_all_metrics(
                test_logits / T_star, test_targets, class_names, test_freq, test_res,
                log_prior=log_prior.cpu().numpy(), gamma=args.gamma, num_classes=len(counts),
                class_buckets=class_buckets, class_train_counts=None)
            summary["test_frozen"] = json_safe(test_metrics)
            summary["test_frozen_calibrated"] = json_safe(calibrated)
            log("[test_frozen] " + format_metrics(test_metrics))
            log("[test_frozen@T*] " + format_metrics(json_safe(calibrated)))
        else:
            summary["test_frozen"] = {"skipped": True,
                                      "reason": "默认禁用；该分区已标记 EXPOSED_BENCHMARK_SPLIT，"
                                                "需显式 --allow-test-frozen"}
            log("[skip] 未评估 test_frozen（默认行为；如需请显式 --allow-test-frozen）")
        (outdir / f"metrics_{args.exp_name}.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

        if args.export_logits:
            export_splits = ["train_policy", "val_model"]
            if args.allow_test_frozen:
                export_splits.append("test_frozen")
            for split in export_splits:
                ds = JianduDataset(args.data_root, split, args.manifest,
                                   transform=build_transform(False, args.img_size, args.grayscale,
                                                             mean=arch_meta["mean"], std=arch_meta["std"]),
                                   grayscale=args.grayscale, verify_manifest=False)
                loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                                    num_workers=max(2, args.num_workers // 2), pin_memory=True)
                _, logits, targets, freq_b, res_b = evaluate(model, loader, device, class_names,
                                                             log_prior, args.gamma, len(counts))
                npz_path = outdir / f"logits_{args.exp_name}_{split}.npz"
                np.savez_compressed(npz_path, logits=logits, targets=targets,
                                    sample_id=np.array([r["sample_id"] for r in ds.rows]),
                                    source_id=np.array([r["source_id"] for r in ds.rows]),
                                    freq_bucket=np.array(freq_b), resolution_bucket=np.array(res_b))
                log(f"[export] {split}: {logits.shape} → {npz_path}")

    if is_dist():
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
