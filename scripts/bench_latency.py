#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_001b：单骨干的参数量 / 单图延迟 / 吞吐 / 峰值显存基准（GPU1，只读权重）。

用法：
    python scripts/bench_latency.py --arch resnet50 --out /tmp/bench_resnet50.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from models.backbone_factory import build_model, count_parameters


def main() -> int:
    ap = argparse.ArgumentParser(description="骨干延迟/显存基准")
    ap.add_argument("--arch", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--single-iters", type=int, default=20)
    ap.add_argument("--batch-iters", type=int, default=10)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    device = torch.device(args.device)
    model, meta = build_model(args.arch, num_classes=254,
                              torch_home=os.environ.get("TORCH_HOME"))
    model = model.to(device).eval()
    params = count_parameters(model)

    x1 = torch.randn(1, 3, 224, 224, device=device)
    xb = torch.randn(args.batch_size, 3, 224, 224, device=device)

    with torch.no_grad():
        for _ in range(5):
            model(x1, return_patches=False)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(args.single_iters):
            model(x1, return_patches=False)
        torch.cuda.synchronize()
        ms_per_img = (time.time() - t0) / args.single_iters * 1000

        for _ in range(3):
            model(xb, return_patches=False)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(args.batch_iters):
            model(xb, return_patches=False)
        torch.cuda.synchronize()
        sps = args.batch_size * args.batch_iters / (time.time() - t0)

    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    out = {"arch": args.arch, "params_total": params["total"],
           "params_trainable": params["trainable"],
           "latency_ms_per_img_b1": round(ms_per_img, 3),
           "throughput_samples_s_b32": round(sps, 1),
           "peak_mem_gb": round(peak, 2),
           "batch_size": args.batch_size,
           "embed_dim": meta["embed_dim"], "family": meta["family"]}
    print(json.dumps(out, ensure_ascii=False))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
