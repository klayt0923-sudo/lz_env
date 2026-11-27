#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_003：关键局部匹配可视化（< 2 MB）—— query 与最佳 medoid 的残差热图。"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import train_comparator as T
from models.exemplar_local_matcher import bidirectional_soft_match, pos_dist2

NUM_CLASSES = 254


def main() -> int:
    root = Path.home() / "data/LZ/data/Jiandu_Core_254"
    out = Path("experiments/exp_003_complementary_evidence_probes/results")
    bank = torch.load("experiments/exp_003_complementary_evidence_probes/bank/exemplar_bank.pt",
                      map_location="cpu")
    cache = Path("experiments/exp_002_comparator_and_gate3/cache")
    ev = T.load_cache(cache, "val_rank_eval")
    from data.jiandu_manifest import build_index, read_rows
    index = build_index(read_rows("experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz",
                                  verify=False), allow_sealed=False)
    rows = {r["sample_id"]: r for sp in ("train_backbone", "train_policy", "val_model") for r in index.rows(sp)}
    pd2 = pos_dist2(torch.device("cpu"))

    # 取 B0 判错但真类在 top5 的样本
    logits = ev["logits"].numpy()
    y = ev["y"].numpy()
    top5 = np.argsort(-logits, 1)[:, :5]
    picks = [i for i in range(len(y)) if logits.argmax(1)[i] != y[i] and y[i] in top5[i]][:6]

    fig, axes = plt.subplots(len(picks), 3, figsize=(7.5, 2.4 * len(picks)))
    if len(picks) == 1:
        axes = axes[None, :]
    for k, i in enumerate(picks):
        sid = str(ev["sample_id"][i])
        r = rows.get(sid, {})
        qimg = Image.open(root / r["rel_path"]).convert("L").resize((224, 224), Image.BICUBIC)
        cls = int(y[i])
        idx = (bank["class"] == cls).nonzero(as_tuple=True)[0]
        q = F.normalize(ev["patches"][i].float(), dim=-1)
        best = None
        for j in idx.tolist():
            kp = F.normalize(bank["patches"][j].float(), dim=-1)
            e, rev = bidirectional_soft_match(q, kp, bank["w"][j].float(), pd2, 0.5, 0.1)
            if best is None or float(e.mean()) < best[0]:
                best = (float(e.mean()), j, e)
        _, j, e = best
        msid = str(bank["sample_id"][j])
        mimg = Image.open(root / rows[msid]["rel_path"]).convert("L").resize((224, 224), Image.BICUBIC)
        axes[k, 0].imshow(qimg, cmap="gray"); axes[k, 0].set_title(f"query (true={cls})", fontsize=7)
        axes[k, 1].imshow(mimg, cmap="gray"); axes[k, 1].set_title(f"best medoid (res={best[0]:.3f})", fontsize=7)
        im = axes[k, 2].imshow(e.reshape(16, 16).numpy(), cmap="magma")
        axes[k, 2].set_title("patch residual e(i)", fontsize=7)
        plt.colorbar(im, ax=axes[k, 2], fraction=0.046)
        for ax in axes[k]:
            ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    p = out / "exemplar_match_viz.png"
    plt.savefig(p, dpi=110)
    print(f"[viz] → {p} ({p.stat().st_size/1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
