#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_001b：统一多骨干工厂（5 种强骨干 + 既有 DINOv2 半冻结对照）。

所有架构共用同一个决策头，保证"只有骨干不同"：
    Proj(D -> 512) + L2 归一化 + 余弦分类器（可学习温度 s = clip(exp τ, 10, 30)，τ0 = ln 16）

支持的 arch：
    dinov2_b14_last4   DINOv2-B/14（无 registers），冻结 block0–7，解冻 8–11 + norm   ← exp_001 既有基线
    dinov2_b14_full    同上但 12 层全解冻（LLRD 0.75，顶层 5e-5）
    resnet50           timm resnet50.a1_in1k，全量微调
    convnext_base      timm convnext_base.fb_in22k_ft_in1k，全量 + LLRD 0.8 + drop_path 0.2
    swin_base          timm swin_base_patch4_window7_224.ms_in22k_ft_in1k，全量 + LLRD 0.8 + drop_path 0.2
    clip_vitb16        timm vit_base_patch16_clip_224.openai，全量 + LLRD 0.75（CLIP 归一化）

预处理均值/方差随 arch 返回，CLIP 必须用官方统计量，其余 ImageNet 统计量。
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

TIMM_NAMES = {
    "resnet50": "resnet50.a1_in1k",
    "convnext_base": "convnext_base.fb_in22k_ft_in1k",
    "swin_base": "swin_base_patch4_window7_224.ms_in22k_ft_in1k",
    "clip_vitb16": "vit_base_patch16_clip_224.openai",
}

ARCH_FAMILY = {
    "dinov2_b14_last4": "vit",
    "dinov2_b14_full": "vit",
    "resnet50": "cnn",
    "convnext_base": "convnext",
    "swin_base": "swin",
    "clip_vitb16": "vit",
}

# 默认超参（SPEC §3.2；CNN 不得被人为压低学习率）
ARCH_LR = {
    "dinov2_b14_last4": dict(top_lr=1e-5, head_lr=5e-4, llrd=1.0, wd=0.05),
    "dinov2_b14_full": dict(top_lr=5e-5, head_lr=5e-4, llrd=0.75, wd=0.05),
    "resnet50": dict(top_lr=3e-4, head_lr=1e-3, llrd=1.0, wd=0.05),
    "convnext_base": dict(top_lr=1e-4, head_lr=5e-4, llrd=0.8, wd=0.05),
    "swin_base": dict(top_lr=1e-4, head_lr=5e-4, llrd=0.8, wd=0.05),
    "clip_vitb16": dict(top_lr=5e-5, head_lr=5e-4, llrd=0.75, wd=0.05),
}

ARCH_DROP_PATH = {"convnext_base": 0.2, "swin_base": 0.2}


class UnifiedCosineClassifier(nn.Module):
    """骨干 + 统一余弦温度头（与 exp_001 的 GlyphProbeBaseline 决策头完全一致）。"""

    def __init__(self, backbone: nn.Module, embed_dim: int, num_classes: int = 254,
                 proj_dim: int = 512, init_scale: float = 16.0, is_dinov2: bool = False) -> None:
        super().__init__()
        self.backbone = backbone
        self.is_dinov2 = is_dinov2
        self.proj = nn.Linear(embed_dim, proj_dim)
        self.classifier_weight = nn.Parameter(torch.empty(num_classes, proj_dim))
        nn.init.xavier_uniform_(self.classifier_weight)
        self.log_scale = nn.Parameter(torch.tensor(math.log(init_scale)))

    def forward(self, x: torch.Tensor, return_patches: bool = True) -> Dict[str, torch.Tensor]:
        if self.is_dinov2:
            feats = self.backbone.forward_features(x)
            feat = feats["x_norm_clstoken"]
            patches = feats["x_norm_patchtokens"]
        else:
            feat = self.backbone(x)
            patches = None
        z = F.normalize(self.proj(feat), dim=-1)
        w = F.normalize(self.classifier_weight, dim=-1)
        scale = self.log_scale.exp().clamp(10.0, 30.0)
        out = {"logits": scale * F.linear(z, w), "z": z, "scale": scale}
        if return_patches and patches is not None:
            out["patches"] = patches
        return out


def _load_timm(arch: str, pretrained: bool, drop_path: float) -> nn.Module:
    import timm

    kwargs: Dict[str, Any] = dict(num_classes=0, pretrained=pretrained)
    if drop_path > 0:
        kwargs["drop_path_rate"] = drop_path
    model = timm.create_model(TIMM_NAMES[arch], **kwargs)
    return model


def build_model(arch: str, num_classes: int = 254, proj_dim: int = 512,
                pretrained: bool = True, backbone_ckpt: Optional[str] = None,
                torch_home: Optional[str] = None) -> Tuple[UnifiedCosineClassifier, Dict[str, Any]]:
    """返回 (模型, meta)。meta 含 embed_dim / mean / std / family / drop_path。"""
    if arch not in ARCH_FAMILY:
        raise ValueError(f"未知 arch：{arch}（可选 {sorted(ARCH_FAMILY)}）")

    family = ARCH_FAMILY[arch]
    drop_path = ARCH_DROP_PATH.get(arch, 0.0)

    if arch.startswith("dinov2"):
        from models.glyphprobe_backbone import load_dinov2_vitb14

        backbone = load_dinov2_vitb14(ckpt=backbone_ckpt or None, torch_home=torch_home)
        embed_dim = 768
        is_dinov2 = True
        # 冻结策略
        for p in backbone.parameters():
            p.requires_grad = False
        if arch == "dinov2_b14_full":
            for p in backbone.parameters():
                p.requires_grad = True
        else:  # last4
            for idx, blk in enumerate(backbone.blocks):
                if idx >= 8:
                    for p in blk.parameters():
                        p.requires_grad = True
            if hasattr(backbone, "norm"):
                for p in backbone.norm.parameters():
                    p.requires_grad = True
    else:
        backbone = _load_timm(arch, pretrained, drop_path)
        embed_dim = int(getattr(backbone, "num_features", 0)) or int(backbone.feature_info.channels()[-1])
        is_dinov2 = False
        for p in backbone.parameters():
            p.requires_grad = True

    model = UnifiedCosineClassifier(backbone, embed_dim, num_classes, proj_dim, is_dinov2=is_dinov2)
    mean, std = (CLIP_MEAN, CLIP_STD) if arch == "clip_vitb16" else (IMAGENET_MEAN, IMAGENET_STD)
    meta = {"arch": arch, "family": family, "embed_dim": embed_dim, "drop_path": drop_path,
            "mean": mean, "std": std, "is_dinov2": is_dinov2}
    return model, meta


def _layer_id(name: str, family: str, n_layers: int) -> int:
    if family == "vit":
        m = re.match(r"blocks\.(\d+)\.", name)
        if m:
            return int(m.group(1)) + 1
        return 0 if any(k in name for k in ("patch_embed", "pos_embed", "cls_token", "stem")) else n_layers
    m = re.match(r"(?:stages|layers)\.(\d+)\.", name)
    if m:
        return int(m.group(1)) + 1
    return 0


def make_param_groups(model: UnifiedCosineClassifier, arch: str,
                      lr_overrides: Optional[Dict[str, float]] = None) -> List[Dict[str, Any]]:
    """按架构生成参数组（Layer-wise LR Decay，禁止给 CNN/Swin 配过低 LR）。"""
    cfg = dict(ARCH_LR[arch])
    if lr_overrides:
        cfg.update({k: v for k, v in lr_overrides.items() if v is not None})
    family = ARCH_FAMILY[arch]
    top_lr, head_lr, decay, wd = cfg["top_lr"], cfg["head_lr"], cfg["llrd"], cfg["wd"]

    if family == "cnn":                      # resnet50：单一 backbone 组，全量 3e-4
        bb = [p for p in model.backbone.parameters() if p.requires_grad]
        groups: List[Dict[str, Any]] = [{"params": bb, "lr": top_lr, "weight_decay": wd, "name": "backbone"}]
    else:
        if family == "vit":
            n_layers = len(getattr(model.backbone, "blocks", [])) or 12
        elif family == "convnext":
            n_layers = len(getattr(model.backbone, "stages", [])) or 4
        else:                                 # swin
            n_layers = len(getattr(model.backbone, "layers", [])) or 4

        buckets: Dict[Tuple[int, bool], Dict[str, Any]] = {}
        for name, p in model.backbone.named_parameters():
            if not p.requires_grad:
                continue
            lid = _layer_id(name, family, n_layers)
            no_decay = (p.ndim <= 1) or name.endswith(".bias") or ("pos_embed" in name) or ("cls_token" in name)
            key = (lid, no_decay)
            if key not in buckets:
                scale = decay ** max(0, n_layers - lid)
                buckets[key] = {"params": [], "lr": top_lr * scale,
                                "weight_decay": 0.0 if no_decay else wd,
                                "name": f"layer{lid}{'_nodecay' if no_decay else ''}"}
            buckets[key]["params"].append(p)
        groups = list(buckets.values())

    groups.append({"params": list(model.proj.parameters()), "lr": head_lr, "weight_decay": wd, "name": "proj"})
    groups.append({"params": [model.classifier_weight, model.log_scale], "lr": head_lr,
                   "weight_decay": 0.0, "name": "head"})
    return [g for g in groups if g["params"]]


def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}
