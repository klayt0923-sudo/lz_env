#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_008：一次性提取 HUST-OBC 开发源（X/G/H/L）图像的 DINOv2 / ConvNeXt / Swin 特征与零样本 logits。

严格约束：
  * 输入清单必须通过解压态 SHA256 校验（exp_007 冻结版）；
  * 代码硬断言 `official_source != "Y"`（Y 源物理封存，绝不进入特征提取）；
  * 缓存只留服务器（`--out` 目录），不入库。
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

NUM_CLASSES = 254
EXPECTED_SHA = "5c985ca80c0a6057fb4b7517ce00cca84f52b0e25bf264b22ccca795573ddc66"
MODELS = {"dinov2": "dinov2_b14_full", "convnext": "convnext_base", "swin": "swin_base"}
CKPT = {"dinov2": "checkpoints/exp_001c/A0_80_full_s42/best_val_macro_f1.pt",
        "convnext": "checkpoints/exp_006a/best_val_macro_f1.pt",
        "swin": "checkpoints/exp_006a/swin/best_val_macro_f1.pt"}


def load_manifest(path: Path) -> list[dict]:
    raw = gzip.open(path, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    assert sha == EXPECTED_SHA, f"清单 SHA256 不匹配：{sha} != {EXPECTED_SHA}"
    import csv
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    assert rows, "清单为空"
    assert all(r["source"] != "Y" for r in rows), "Y 源出现在清单中！"
    return rows


@torch.no_grad()
def extract(model, rows: list[dict], data_root: Path, meta: dict, dev, batch: int = 64):
    zs, ls, ys, gids = [], [], [], []
    buf, meta_buf = [], []
    def flush():
        if not buf:
            return
        x = torch.stack(buf).to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(x, return_patches=False)
        zs.append(torch.nn.functional.normalize(out["z"].float(), dim=-1).cpu().numpy())
        ls.append(out["logits"].float().cpu().numpy())
        buf.clear()

    for r in rows:
        p = data_root / "HUST-OBC" / r["path"] if not Path(r["path"]).is_absolute() else Path(r["path"])
        if not p.is_file():
            p = Path(r["path"])
        im = Image.open(p).convert("L").resize((224, 224), Image.BICUBIC)
        g = np.asarray(im, dtype=np.float32) / 255.0
        arr = np.stack([g] * 3, axis=0)
        arr = (arr - np.asarray(meta["mean"])[:, None, None]) / np.asarray(meta["std"])[:, None, None]
        buf.append(torch.from_numpy(arr.astype(np.float32)))
        ys.append(int(r["class_id"]))
        gids.append(r["group_id"])
        if len(buf) >= batch:
            flush()
    flush()
    return (np.concatenate(zs), np.concatenate(ls), np.asarray(ys, dtype=np.int64), np.asarray(gids))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="experiments/exp_007_crosscarrier_data_audit/results/crosscarrier_v1_manifest.csv.gz")
    ap.add_argument("--data-root", default=str(Path.home() / "data/LZ/data"))
    ap.add_argument("--torch-home", default=str(Path.home() / "data/LZ/torch_home"))
    ap.add_argument("--out", default="experiments/exp_008_crosscarrier_fewshot_baselines/cache")
    ap.add_argument("--limit", type=int, default=0, help=">0 时仅取前 N 张（冒烟）")
    args = ap.parse_args()

    from models.backbone_factory import build_model
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_manifest(Path(args.manifest))
    if args.limit:
        rows = rows[: args.limit]
    print(f"[extract] 行数 {len(rows)}（Y 源已断言为零）", flush=True)

    dev = torch.device("cuda")
    for tag, arch in MODELS.items():
        ck = Path(CKPT[tag])
        if not ck.is_file():
            print(f"[extract] 缺 {ck}，跳过 {tag}", flush=True)
            continue
        model, meta = build_model(arch, num_classes=NUM_CLASSES, torch_home=args.torch_home)
        st = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        model = model.to(dev).eval()
        z, lg, y, gid = extract(model, rows, Path(args.data_root), meta, dev)
        np.savez_compressed(out / f"{tag}.npz", z=z.astype(np.float16), logits=lg.astype(np.float16),
                            y=y, group_id=gid,
                            path=np.array([r["path"] for r in rows]),
                            source=np.array([r["source"] for r in rows]),
                            char=np.array([r["char"] for r in rows]))
        acc = float((lg.argmax(1) == y).mean())
        print(f"[extract] {tag}: n={len(y)} z={z.shape} logits={lg.shape} 254类零样本Top-1={acc:.4f}", flush=True)
        del model
        torch.cuda.empty_cache()
    (out / "extract_meta.json").write_text(json.dumps({"n": len(rows), "manifest": args.manifest,
                                                       "manifest_sha256": EXPECTED_SHA}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
