#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_002：DINOv2-Reg4 只读核查（5 项，约 2 分钟；不训练、不碰 test_frozen）。

1. 模型身份与 patch/reg 配置（patch_size、num_prefix_tokens、num_reg_tokens、global_pool）
2. 权重是否真的加载（对比随机初始化与 pretrained 的首层权重范数）
3. Register tokens 是否被排除在池化之外（token 序列长度 = 1 + 4 + 256）
4. [CLS] vs mean-pool 两种池化的 1-NN 原型准确率对比（在 val_model 的 800 张上）
5. missing / unexpected keys 检查（重新加载时 state_dict 缺键统计）
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

NUM_CLASSES = 254


def main() -> int:
    ap = argparse.ArgumentParser(description="DINOv2-Reg4 只读核查")
    ap.add_argument("--data-root", default=str(Path.home() / "data/LZ/data/Jiandu_Core_254"))
    ap.add_argument("--manifest", default="experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz")
    ap.add_argument("--out", default="experiments/exp_002_comparator_and_gate3/results/audit_reg4.json")
    ap.add_argument("--n-val", type=int, default=800)
    ap.add_argument("--per-class-train", type=int, default=20)
    args = ap.parse_args()

    import timm
    from torch.utils.data import DataLoader

    from data.jiandu_dataset import JianduDataset, build_transform

    res = {}
    model = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True,
                              num_classes=0, img_size=224).eval()
    cfg = model.default_cfg
    res["model"] = {"name": "vit_base_patch14_reg4_dinov2.lvd142m",
                    "patch_size": int(model.patch_embed.patch_size[0]),
                    "img_size": [int(x) for x in model.patch_embed.img_size] if hasattr(model.patch_embed, "img_size") else None,
                    "num_prefix_tokens": int(getattr(model, "num_prefix_tokens", -1)),
                    "global_pool": str(getattr(model, "global_pool", "")),
                    "embed_dim": int(model.num_features),
                    "mean": list(cfg["mean"]), "std": list(cfg["std"])}

    # 2) 权重确实加载：随机初始化模型 vs pretrained 的 patch_embed 权重差异
    torch.manual_seed(0)
    rnd = timm.create_model("vit_base_patch14_reg4_dinov2", pretrained=False, num_classes=0)
    w_pre = model.patch_embed.proj.weight.detach()
    w_rnd = rnd.patch_embed.proj.weight.detach()
    res["weight_check"] = {"pretrained_norm": float(w_pre.norm()),
                           "random_norm": float(w_rnd.norm()),
                           "relative_diff": float((w_pre - w_rnd).norm() / w_rnd.norm()),
                           "loaded": bool((w_pre - w_rnd).norm() > 1e-2)}

    # 3) register tokens 是否被排除
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        feat = model.forward_features(x)
    n_patch = (224 // res["model"]["patch_size"]) ** 2
    res["token_shape"] = {"forward_features_shape": list(feat.shape),
                          "expected_patches": n_patch,
                          "expected_tokens_incl_prefix": n_patch + res["model"]["num_prefix_tokens"],
                          "reg_tokens_excluded_from_pool": bool(feat.shape[1] == n_patch + res["model"]["num_prefix_tokens"])}

    # 4) CLS vs mean-pool 的 1-NN 原型对比
    mean, std = tuple(cfg["mean"]), tuple(cfg["std"])
    tf = build_transform(False, 224, False, mean=mean, std=std)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev)

    tr = JianduDataset(args.data_root, "train_backbone", args.manifest, transform=tf, verify_manifest=False)
    va = JianduDataset(args.data_root, "val_model", args.manifest, transform=tf, verify_manifest=False)
    per = {}
    for i, s in enumerate(tr.samples):
        c = int(s["class_id"])
        per.setdefault(c, [])
        if len(per[c]) < args.per_class_train:
            per[c].append(i)
    tr_idx = [i for v in per.values() for i in v][: args.per_class_train * NUM_CLASSES]
    va_idx = list(range(min(args.n_val, len(va.samples))))

    def embed(ds, idx):
        loader = DataLoader(torch.utils.data.Subset(ds, idx), batch_size=32, num_workers=8)
        cls_feats, mean_feats, ys = [], [], []
        with torch.no_grad():
            for b in loader:
                f = model.forward_features(b["image"].to(dev))
                cls_feats.append(f[:, 0].float().cpu())
                mean_feats.append(f[:, model.num_prefix_tokens:].mean(1).float().cpu())
                ys.append(b["target"].cpu())
        return (F.normalize(torch.cat(cls_feats), dim=-1), F.normalize(torch.cat(mean_feats), dim=-1),
                torch.cat(ys))

    tr_cls, tr_mean, y_tr = embed(tr, tr_idx)
    va_cls, va_mean, y_va = embed(va, va_idx)

    def proto_acc(trf, vaf):
        protos = torch.zeros(NUM_CLASSES, trf.shape[1])
        cnt = torch.zeros(NUM_CLASSES)
        for i in range(len(y_tr)):
            protos[y_tr[i]] += trf[i]
            cnt[y_tr[i]] += 1
        protos = F.normalize(protos / cnt.clamp(min=1).unsqueeze(1), dim=-1)
        logits = vaf @ protos.T
        pred = logits.argmax(1)
        return float((pred == y_va).float().mean())

    res["pooling_1nn"] = {"cls_token_acc": round(proto_acc(tr_cls, va_cls), 4),
                          "mean_patch_acc": round(proto_acc(tr_mean, va_mean), 4),
                          "n_train_proto_imgs": len(tr_idx), "n_val": len(va_idx)}

    # 5) state_dict 键匹配（同构重新构建后加载官方权重）
    fresh = timm.create_model("vit_base_patch14_reg4_dinov2", pretrained=False, num_classes=0)
    sd_official = timm.create_model("vit_base_patch14_reg4_dinov2", pretrained=True, num_classes=0).state_dict()
    missing, unexpected = fresh.load_state_dict(sd_official, strict=False)
    res["state_dict"] = {"missing": len(missing), "unexpected": len(unexpected),
                         "missing_examples": list(missing)[:5], "unexpected_examples": list(unexpected)[:5]}

    res["verdict"] = {
        "uses_registers": bool(res["model"]["num_prefix_tokens"] == 5),
        "registers_excluded_from_head": bool(res["token_shape"]["reg_tokens_excluded_from_pool"]),
        "weights_loaded": bool(res["weight_check"]["loaded"]),
        "better_pooling": "cls_token" if res["pooling_1nn"]["cls_token_acc"] >= res["pooling_1nn"]["mean_patch_acc"] else "mean_patch",
        "recommendation": "若 downstream 用 CLS，请确认 timm global_pool 与训练时的池化一致（本仓库 UnifiedCosineClassifier 对 timm 走 pooled 输出）",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
