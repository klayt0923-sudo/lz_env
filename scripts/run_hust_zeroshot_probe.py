#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_004 Stage D（条件执行）：`Jiandu → HUST` 零样本跨载体探针。

前置条件：`crosscarrier_summary.json` 的 `audit_pass == True`（差额已查清、映射有 ≥50 个可用类）。
两个口径：
  协议 A（Restricted Closed-Set）：只在共同可用类内解码
  协议 B（Unrestricted 254-class）：全 254 类解码
零参数更新、零目标域温度重拟合。
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image

from models.backbone_factory import build_model
from scripts.run_probe_a2_and_struct import ViewNet

NUM_CLASSES = 254
PLAN = {"B0": ("rgb", 224), "S1": ("gray", 224), "S3": ("rgb", 224), "HR2-336": ("rgb", 336)}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def load_tool(name: str, args, dev):
    mode, size = PLAN[name]
    backbone, _ = build_model("dinov2_b14_full", num_classes=NUM_CLASSES, torch_home=args.torch_home)
    st = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    backbone.load_state_dict(st["model"])
    model = ViewNet(backbone, mode).to(dev)
    if name != "B0":
        bp = Path(args.ckpt_dir) / name / "best_val_rank_tune.pt"
        s = torch.load(bp, map_location="cpu", weights_only=False)
        model.backbone.load_state_dict(s.get("backbone") or s["model"])
        if model.adapter is not None and s.get("adapter") is not None:
            model.adapter.load_state_dict(s["adapter"])
    model.eval()
    return model, mode, size


@torch.no_grad()
def predict(model, mode, size, paths: List[Path], dev, batch: int = 32) -> np.ndarray:
    outs = []
    for i in range(0, len(paths), batch):
        imgs = []
        for p in paths[i:i + batch]:
            im = Image.open(p).convert("L").resize((size, size), Image.BICUBIC)
            g = np.asarray(im, dtype=np.float32) / 255.0
            imgs.append(np.stack([g] * 3, axis=0))
        x = torch.from_numpy(np.stack(imgs)).to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(x, mode=mode)
        outs.append(out["logits"].float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hust-root", default=str(Path.home() / "data/LZ/data/HUST-OBC"))
    ap.add_argument("--results", default="experiments/exp_004_mllm_lora_and_ensemble_audit/results")
    ap.add_argument("--init-ckpt", default="checkpoints/exp_001c/A0_80_full_s42/best_val_macro_f1.pt")
    ap.add_argument("--ckpt-dir", default="checkpoints/exp_003")
    ap.add_argument("--torch-home", default=str(Path.home() / "data/LZ/torch_home"))
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="experiments/exp_004_mllm_lora_and_ensemble_audit/results/stage_d_crosscarrier.json")
    args = ap.parse_args()

    res = Path(args.results)
    summ = json.loads((res / "crosscarrier_summary.json").read_text(encoding="utf-8"))
    if not summ.get("audit_pass"):
        out = {"skipped": True, "reason": "HUST 映射审计未通过（可用类 < 50）", "summary": summ}
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[D] 审计未通过，跳过 GPU 探针")
        return 0

    confirm = summ["confirm_source"]
    H = Path(args.hust_root)
    dec = H / "deciphered"
    id2char = json.loads((dec / "ID_to_chinese.json").read_text(encoding="utf-8", errors="ignore"))

    rows = []
    with (res / "crosscarrier_mapping.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["mapping_status"] == "ok":
                rows.append(r)
    print(f"[D] 可用类 {len(rows)}，确认源={confirm}")

    dev = torch.device(args.device)
    rng = np.random.default_rng(5)
    # 目标开发源图像
    files: List[Path] = []
    labels: List[int] = []
    for r in rows:
        jid = int(r["jiandu_class_id"])
        ch = r["char"]
        cand_dirs = [d for d, c in id2char.items() if c == ch and (dec / d).is_dir()]
        picked = []
        for d in cand_dirs:
            for f in (dec / d).iterdir():
                if f.is_file() and f.suffix.lower() in IMG_EXT and f.stem[:1].upper() != confirm:
                    picked.append(f)
        if not picked:
            continue
        if len(picked) > args.per_class:
            picked = [picked[i] for i in rng.choice(len(picked), args.per_class, replace=False)]
        for f in picked:
            files.append(f)
            labels.append(jid)
    y = np.asarray(labels)
    allowed = sorted(set(y.tolist()))
    print(f"[D] 图像 {len(files)}，类别 {len(allowed)}")

    out: Dict[str, object] = {"n_images": len(files), "n_classes": len(allowed), "confirm_source": confirm,
                              "allowed_classes": len(allowed)}
    for name in PLAN:
        model, mode, size = load_tool(name, args, dev)
        lg = predict(model, mode, size, files, dev)
        # 协议 B：全 254 类
        pred_b = lg.argmax(1)
        acc_b = float((pred_b == y).mean())
        # 协议 A：仅在共同类内解码
        sub = lg[:, allowed]
        pred_a = np.asarray(allowed)[sub.argmax(1)]
        acc_a = float((pred_a == y).mean())
        out[name] = {"closed_set_acc": round(acc_a, 4), "open_set_acc": round(acc_b, 4),
                     "n": int(len(y))}
        print(f"[D] {name}: A(closed)={acc_a:.4f} B(open254)={acc_b:.4f}", flush=True)
        del model
        torch.cuda.empty_cache()
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[D] → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
