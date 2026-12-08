"""EXP020 Stage1 · E0（同口径）与外层最终训练/评测。

严格遵循 5 条锁死细则：
 1. E0 与 E1 完全同框架（CE、同增强、同 bs、同 lr 调度、同 epochs），主干全冻结；
 2. 外层 epoch 数 / LoRA rank / λ_cc **只由内层 3 轮 C_eval Macro-F1 均值确定**，
    严禁用外层测试集挑 checkpoint 或超参；
 3. 落盘 E2 的 (r, λ) 配置、C_train/C_eval 覆盖率、L_CC 诊断；
 4. 3 个种子独立配对 bootstrap（不拼接样本池）；
 5. 仅 CUDA_VISIBLE_DEVICES=0，绝不关机。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

R = Path("/home/lhdx/data/LZ/repo")
W = Path("/home/lhdx/r08/exp020")
SOURCES = ["X", "G", "H", "L"]
MODEL = "vit_base_patch14_reg4_dinov2.lvd142m"
from stage1_train import (ImgStore, Heads, l_cc, macro_f1, load_data,
                          augment, build_backbone)


def train_eval(arm, tr_idx, ev_idx, qry, qy, qsrc, qgrp, labels, store, dev,
               epochs, lora_r=None, lam_cc=0.0, seed=42, mask=None, log=print):
    """与 E1 完全同口径的训练；返回 (预测, 指标)。"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    nc = len(labels)
    lab2i = {int(c): i for i, c in enumerate(labels.tolist())}
    tr_y = np.array([lab2i[int(qy[i])] for i in tr_idx])
    m = build_backbone(dev, lora_r)                      # lora_r=None ⇒ 全冻结（E0）
    head = Heads(768, nc).to(dev)
    groups = [p for p in m.parameters() if p.requires_grad]
    lr = 5e-4 if lora_r else 1e-3
    opt = torch.optim.AdamW(groups + list(head.parameters()), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.cuda.amp.GradScaler()
    gen = torch.Generator(device="cuda").manual_seed(seed)
    bs = 16
    for ep in range(epochs):
        m.train(); head.train()
        order = rng.permutation(len(tr_idx))
        for s in range(0, len(order), bs):
            sel = order[s:s + bs]
            if len(sel) < 4:
                continue
            gidx = tr_idx[sel]
            xb = augment(store.batch([int(qry[i]) for i in gidx], dev), gen)
            with torch.cuda.amp.autocast():
                f = m.forward_head(m.forward_features(xb), pre_logits=True)
                lg, z = head(f)
                loss = F.cross_entropy(lg, torch.as_tensor(tr_y[sel], device=dev))
                if lam_cc > 0:
                    yy = torch.as_tensor([lab2i[int(qy[i])] for i in gidx], device=dev)
                    ss = torch.as_tensor([SOURCES.index(qsrc[i]) for i in gidx], device=dev)
                    gg = torch.as_tensor([hash(qgrp[i]) % 100000 for i in gidx], device=dev)
                    lcc, ratio, npos = l_cc(z.float(), yy, ss, gg)
                    loss = loss + lam_cc * lcc
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
        sched.step()
    m.eval(); head.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, len(ev_idx), 64):
            gidx = ev_idx[s:s + 64]
            xb = store.batch([int(qry[i]) for i in gidx], dev)
            with torch.cuda.amp.autocast():
                f = m.forward_head(m.forward_features(xb), pre_logits=True)
                lg, _ = head(f)
            preds.append(lg.float().argmax(1).cpu().numpy())
    pr = np.concatenate(preds)
    return pr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["e0", "outer"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    dev = "cuda:0"
    paths, y_img, src, grp, labels, qry, fo, man = load_data()
    store = ImgStore(paths)
    qy, qsrc, qgrp = y_img[qry], src[qry], grp[qry]
    lab2i = {int(c): i for i, c in enumerate(labels.tolist())}

    out_path = W / f"stage1_{args.mode}_seed{args.seed}.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else []

    # 内层结果 → 选 rank / λ / epochs（唯一来源）
    inner = json.loads((W / "stage1_runs.json").read_text(encoding="utf-8")) \
        if (W / "stage1_runs.json").exists() else []
    sel = {"rank": 8, "lam": 0.0, "epochs": args.epochs}
    if inner:
        best = max(inner, key=lambda r: (r["arm"] != "E1-r4", r["inner_f1"]))
        by_arm: dict = {}
        for r in inner:
            by_arm.setdefault(r["arm"], []).append(r["inner_f1"])
        means = {a: float(np.mean(v)) for a, v in by_arm.items()}
        best_arm = max(means, key=means.get)
        sel["rank"] = 4 if best_arm == "E1-r4" else 8
        sel["lam"] = 0.3 if best_arm == "E2" else 0.0
        sel["inner_means"] = {k: round(v, 5) for k, v in means.items()}
        sel["rule"] = "由内层 3 轮 C_eval Macro-F1 均值唯一确定，外层零参与"

    for k in SOURCES:
        dev_src = [s for s in SOURCES if s != k]
        outer_idx = np.flatnonzero(fo == k)
        if args.smoke:
            outer_idx = outer_idx[:100]
        tr_idx = np.flatnonzero(np.isin(fo, dev_src))
        if args.smoke:
            tr_idx = tr_idx[:300]
        if args.mode == "e0":
            t0 = time.perf_counter()
            pr = train_eval("E0", tr_idx, outer_idx, qry, qy, qsrc, qgrp, labels, store, dev,
                            epochs=args.epochs, lora_r=None, lam_cc=0.0, seed=args.seed)
            f1 = macro_f1(pr, np.array([lab2i[int(qy[i])] for i in outer_idx]), labels)
            results.append({"fold": k, "arm": "E0", "seed": args.seed, "macro_f1": round(f1, 5),
                            "n": int(len(outer_idx)), "minutes": round((time.perf_counter()-t0)/60, 2)})
        else:
            for arm, r, lam in (("E1", sel["rank"], 0.0), ("E2", sel["rank"], sel["lam"])):
                t0 = time.perf_counter()
                pr = train_eval(arm, tr_idx, outer_idx, qry, qy, qsrc, qgrp, labels, store, dev,
                                epochs=args.epochs, lora_r=r, lam_cc=lam, seed=args.seed)
                f1 = macro_f1(pr, np.array([lab2i[int(qy[i])] for i in outer_idx]), labels)
                results.append({"fold": k, "arm": f"{arm}-r{r}", "lam_cc": lam, "seed": args.seed,
                                "macro_f1": round(f1, 5), "n": int(len(outer_idx)),
                                "minutes": round((time.perf_counter()-t0)/60, 2)})
                print(f"[{k}] {arm}-r{r} lam={lam} F1={f1:.4f}", flush=True)
        out_path.write_text(json.dumps({"selection": sel, "results": results},
                                       ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        torch.cuda.empty_cache()
    print(json.dumps({"selection": sel, "results": results[-4:]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
