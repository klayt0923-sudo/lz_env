#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Level 3 特征近重复检测（Phase B 在 GPU 机器上运行，本脚本只产出候选池）。

设计约束（来自 SPEC §3.1 与 GPT 审查意见）：
  * 冻结 DINOv2 ViT-B/14（无 registers），224×224，Bicubic + antialias=True；
  * 特征做 L2 归一化，用余弦相似度找 **跨 split** 近邻（train ↔ val/test），阈值默认 0.98；
  * 每个 query 保留 Top-K（默认 1000）候选，再附加 SSIM / 原图尺寸 / source_id 复核；
  * **只输出候选池，不删任何文件**；是否合并由人工/主控决策。

与 Level 1（SHA256）/ Level 2（pHash≤2）互补：它们抓字节级/低层像素级重复，
本脚本抓“经过缩放、压缩、轻微裁剪后仍高度相似”的样本。

用法（Phase B，lab-3090，建议单卡）：
    python data/audit_dinov2_neardup.py \
        --root "$DATA_ROOT/Jiandu_Core_254" \
        --out  experiments/exp_000b_jiandu_deep_audit/dedup_level3_dinov2_candidates.csv \
        --device cuda:0 --batch-size 256 --cos-threshold 0.98 --topk 1000

    # 先验证环境与显存（不写文件）
    python data/audit_dinov2_neardup.py --root . --dry-run

依赖：torch, torchvision, pillow, numpy（SSIM 用 torch 自实现，不依赖 skimage）。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")


def collect(root: Path) -> List[Tuple[str, str, str, Path]]:
    """返回 [(split, class, source_id, path)]。"""
    items: List[Tuple[str, str, str, Path]] = []
    for split in SPLITS:
        base = root / split
        if not base.is_dir():
            continue
        for cls_dir in sorted(base.iterdir()):
            if not cls_dir.is_dir():
                continue
            for f in sorted(cls_dir.iterdir()):
                if f.suffix.lower() not in IMG_EXTS:
                    continue
                stem = f.stem
                sid = stem.split("_")[0] if "_" in stem else stem
                items.append((split, cls_dir.name, sid, f))
    return items


def load_model(device: str, model_name: str):
    import torch

    model = torch.hub.load("facebookresearch/dinov2", model_name)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def build_transform(size: int = 224):
    from torchvision import transforms

    return transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC,
                          antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def embed(model, tf, paths: Sequence[Path], device: str, batch: int, desc: str) -> "object":
    import torch
    from PIL import Image

    feats = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            chunk = paths[i:i + batch]
            tensors = []
            for p in chunk:
                try:
                    with Image.open(p) as im:
                        tensors.append(tf(im.convert("RGB")))
                except Exception:
                    tensors.append(torch.zeros(3, 224, 224))
            x = torch.stack(tensors).to(device, non_blocking=True)
            f = model(x)
            feats.append(f.float().cpu())
            if (i // batch) % 20 == 0:
                print(f"[dinov2] {desc} {i + len(chunk)}/{len(paths)}", file=sys.stderr)
    out = torch.cat(feats, 0) if feats else torch.zeros(0, 768)
    out = torch.nn.functional.normalize(out, dim=1)
    return out


def ssim_simple(a: Path, b: Path, size: int = 128) -> float:
    """轻量 SSIM（单通道、11x11 均匀窗）；失败返回 -1。"""
    try:
        import numpy as np
        import torch
        from PIL import Image

        def load(p: Path):
            with Image.open(p) as im:
                g = im.convert("L").resize((size, size), 1)
                return torch.from_numpy(np.asarray(g, dtype=np.float32) / 255.0)

        x, y = load(a), load(b)
        k = 11
        w = torch.ones(1, 1, k, k) / (k * k)
        x4, y4 = x[None, None], y[None, None]
        mu_x = torch.nn.functional.conv2d(x4, w)
        mu_y = torch.nn.functional.conv2d(y4, w)
        sx = torch.nn.functional.conv2d(x4 * x4, w) - mu_x ** 2
        sy = torch.nn.functional.conv2d(y4 * y4, w) - mu_y ** 2
        sxy = torch.nn.functional.conv2d(x4 * y4, w) - mu_x * mu_y
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sx + sy + c2))
        return float(s.mean())
    except Exception:
        return -1.0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="DINOv2 跨 split 近重复候选（只出候选池，不删文件）")
    ap.add_argument("--root", required=True, help="Jiandu 数据集根目录（含 train/val/test）")
    ap.add_argument("--out", default="dedup_level3_dinov2_candidates.csv")
    ap.add_argument("--device", default="cuda:0", help="cuda:0 / cpu")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--cos-threshold", type=float, default=0.98)
    ap.add_argument("--topk", type=int, default=1000, help="每个 query 保留的候选数")
    ap.add_argument("--max-pairs-out", type=int, default=200000)
    ap.add_argument("--model", default="dinov2_vitb14", help="dinov2_vitb14（无 registers）")
    ap.add_argument("--dry-run", action="store_true", help="只检查环境与数据规模，不推理")
    args = ap.parse_args(argv)

    root = Path(args.root)
    if not root.is_dir():
        print(f"ERROR: 根目录不存在：{root}", file=sys.stderr)
        return 2
    items = collect(root)
    if not items:
        print("ERROR: 未找到任何图片", file=sys.stderr)
        return 2
    by_split: Dict[str, List[Tuple[str, str, str, Path]]] = {s: [] for s in SPLITS}
    for it in items:
        by_split[it[0]].append(it)
    print(f"[dinov2] 共 {len(items)} 张：train={len(by_split['train'])} "
          f"val={len(by_split['val'])} test={len(by_split['test'])}", file=sys.stderr)

    if args.dry_run:
        try:
            import torch  # noqa: F401

            print(f"[dinov2] torch OK，device={args.device}，cuda={torch.cuda.is_available()}", file=sys.stderr)
        except Exception as exc:
            print(f"[dinov2] torch 不可用：{exc}（Phase B 机器需先装 torch/torchvision）", file=sys.stderr)
        return 0

    import torch

    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    model = load_model(device, args.model)
    tf = build_transform(224)

    ref = by_split["train"]
    queries = by_split["val"] + by_split["test"]
    if not ref or not queries:
        print("ERROR: train 或 val/test 为空，无法做跨 split 比较", file=sys.stderr)
        return 2

    print("[dinov2] 提取 train 特征…", file=sys.stderr)
    f_ref = embed(model, tf, [it[3] for it in ref], device, args.batch_size, "train")
    print("[dinov2] 提取 val/test 特征…", file=sys.stderr)
    f_q = embed(model, tf, [it[3] for it in queries], device, args.batch_size, "query")

    rows: List[Dict[str, object]] = []
    topk = min(args.topk, f_ref.shape[0])
    for start in range(0, f_q.shape[0], args.batch_size):
        qb = f_q[start:start + args.batch_size]
        sims = qb @ f_ref.T
        vals, idx = torch.topk(sims, k=topk, dim=1)
        for qi in range(qb.shape[0]):
            gi = start + qi
            q = queries[gi]
            for k in range(topk):
                c = float(vals[qi, k])
                if c < args.cos_threshold:
                    break
                r = ref[int(idx[qi, k])]
                if r[0] == q[0]:
                    continue                        # 只要跨 split
                s = ssim_simple(q[3], r[3]) if len(rows) < 20000 else -1.0
                rows.append({
                    "query_split": q[0], "query_class": q[1], "query_source_id": q[2],
                    "query_path": str(q[3]), "ref_split": r[0], "ref_class": r[1],
                    "ref_source_id": r[2], "ref_path": str(r[3]),
                    "cosine": round(c, 5), "ssim": round(s, 4),
                    "same_class": q[1] == r[1], "same_source_id": q[2] == r[2],
                })
                if len(rows) >= args.max_pairs_out:
                    break
            if len(rows) >= args.max_pairs_out:
                break
        print(f"[dinov2] 查询 {min(start + args.batch_size, f_q.shape[0])}/{f_q.shape[0]}，候选 {len(rows)}",
              file=sys.stderr)
        if len(rows) >= args.max_pairs_out:
            break

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["query_split", "query_class", "query_source_id", "query_path",
              "ref_split", "ref_class", "ref_source_id", "ref_path",
              "cosine", "ssim", "same_class", "same_source_id"]
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"[dinov2] 候选 {len(rows)} 条 → {out}（只出候选池，未删除任何文件）", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
