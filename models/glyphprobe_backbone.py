#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_001：GlyphProbe Phase 1 主干的 DINOv2-B/14 封装与余弦温度分类头。

关键约束（SPEC §3.1）：
  * 必须是 **不带 Registers 的 dinov2_vitb14**（`patch_toks` 形状 (B, 256, 768)）；
    若加载到 registers 变体（257 tokens）立即报错，避免"悄悄换了主干"；
  * 冻结 patch_embed / pos_embed / cls_token / blocks.0–7，仅解冻 blocks.8–11 与最终 norm；
  * 分类头 = L2 归一化投影 z∈R^512 + 余弦权重 + 可学习温度 s=clip(exp(τ),10,30)。

权重来源优先级：
  1. `--backbone-ckpt /path/to/dinov2_vitb14.pth`（离线文件，state_dict）
  2. `torch.hub` 缓存（`$TORCH_HOME` 可指向离线目录）
  3. `timm`（`vit_base_patch14_dinov2.lvd142m`）
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchShapeError(AssertionError):
    """patch token 数量不是 256（说明加载到了 registers 变体或输入尺寸不对）。"""


def load_dinov2_vitb14(ckpt: Optional[str] = None, torch_home: Optional[str] = None,
                       prefer_timm: bool = False) -> nn.Module:
    """加载无 registers 的 dinov2_vitb14，并做结构性校验。"""
    model: Optional[nn.Module] = None

    if ckpt:
        path = Path(ckpt)
        if not path.is_file():
            raise FileNotFoundError(f"--backbone-ckpt 不存在：{path}")
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", pretrained=False,
                               trust_repo=True)
        state = torch.load(path, map_location="cpu")
        state = state.get("model", state.get("state_dict", state)) if isinstance(state, dict) else state
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"[backbone] 从 {path} 加载：missing={len(missing)} unexpected={len(unexpected)}")
    elif prefer_timm:
        import timm

        model = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0)
    else:
        if torch_home:
            # 与 torch.hub 默认语义一致：TORCH_HOME 下再套一层 hub/
            torch.hub.set_dir(str(Path(torch_home) / "hub"))
        hub_dir = Path(torch.hub.get_dir())
        local_repo = hub_dir / "facebookresearch_dinov2_main"
        if (local_repo / "hubconf.py").is_file():
            # 完全离线：直接加载本地已缓存的 dinov2 仓库代码（不再访问 GitHub API）
            print(f"[backbone] 使用本地仓库缓存：{local_repo}")
            model = torch.hub.load(str(local_repo), "dinov2_vitb14", source="local", pretrained=True)
        else:
            # 显式指定 ref，避免 torch.hub 去 GitHub API 解析分支（国内网络经常卡死在这里）
            model = torch.hub.load("facebookresearch/dinov2:main", "dinov2_vitb14",
                                   pretrained=True, trust_repo=True)

    assert model is not None
    model.eval()

    # 结构校验：真·registers 变体会带非空 register_tokens（token 数 257）。
    # 注意：非 registers 的 vitb14 也定义了 register_tokens 参数，但其 numel()==0，
    # 所以不能只用 hasattr 判断（v1 代码就曾因此误报）。
    reg = getattr(model, "register_tokens", None)
    n_reg = int(getattr(model, "n_register_tokens", 0) or 0)
    reg_numel = int(reg.numel()) if reg is not None and hasattr(reg, "numel") else 0
    if n_reg > 0 or reg_numel > 0:
        raise PatchShapeError(
            f"加载到的是 dinov2 的 registers 变体（n_register_tokens={n_reg}, numel={reg_numel}），"
            "SPEC 要求无 registers 版本")
    print(f"[backbone] registers=0（非 registers 变体），patch tokens 期望 256")
    n_blocks = len(getattr(model, "blocks", []))
    if n_blocks != 12:
        raise PatchShapeError(f"block 数 {n_blocks} != 12")
    return model


class GlyphProbeBaseline(nn.Module):
    """DINOv2-B/14 + 余弦温度分类头（单塔、无多视图、无正则模块）。"""

    def __init__(self, backbone: nn.Module, num_classes: int = 254, embed_dim: int = 768,
                 proj_dim: int = 512, init_scale: float = 16.0, unfreeze_from: int = 8) -> None:
        super().__init__()
        self.backbone = backbone
        self.num_classes = num_classes
        self.proj_dim = proj_dim

        for p in self.backbone.parameters():
            p.requires_grad = False
        for idx, blk in enumerate(self.backbone.blocks):
            if idx >= unfreeze_from:
                for p in blk.parameters():
                    p.requires_grad = True
        if hasattr(self.backbone, "norm"):
            for p in self.backbone.norm.parameters():
                p.requires_grad = True

        self.proj = nn.Linear(embed_dim, proj_dim)
        self.classifier_weight = nn.Parameter(torch.empty(num_classes, proj_dim))
        nn.init.xavier_uniform_(self.classifier_weight)
        self.log_scale = nn.Parameter(torch.tensor(math.log(init_scale)))

    # ------------------------------------------------------------------ #
    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def param_groups(self, lr_backbone: float = 1e-5, lr_proj: float = 3e-4,
                     lr_cls: float = 5e-4, wd: float = 0.05) -> List[Dict[str, Any]]:
        bb = [p for p in self.backbone.parameters() if p.requires_grad]
        return [
            {"params": bb, "lr": lr_backbone, "weight_decay": wd, "name": "backbone"},
            {"params": list(self.proj.parameters()), "lr": lr_proj, "weight_decay": wd, "name": "proj"},
            {"params": [self.classifier_weight, self.log_scale], "lr": lr_cls,
             "weight_decay": 0.0, "name": "head"},
        ]

    def forward(self, x: torch.Tensor, return_patches: bool = True) -> Dict[str, torch.Tensor]:
        feats = self.backbone.forward_features(x)
        cls_tok = feats["x_norm_clstoken"]           # [B, 768]
        patch_toks = feats["x_norm_patchtokens"]     # [B, 256, 768]
        if return_patches and tuple(patch_toks.shape[1:]) != (256, 768):
            raise PatchShapeError(f"patch tokens {tuple(patch_toks.shape)} != (B,256,768)")

        z = F.normalize(self.proj(cls_tok), dim=-1)
        w = F.normalize(self.classifier_weight, dim=-1)
        scale = self.log_scale.exp().clamp(10.0, 30.0)
        logits = scale * F.linear(z, w)
        out = {"logits": logits, "z": z, "scale": scale}
        if return_patches:
            out["patches"] = patch_toks
        return out


def count_trainable(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}
