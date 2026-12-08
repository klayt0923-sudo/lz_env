"""EXP020 Step1 断言：GPU 单 batch 前向/反向梯度审计（E0 / E1-r4 / E1-r8 / E2）。"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import numpy as np
import torch
import torch.nn as nn
import timm

OUT = Path("/home/lhdx/r08/exp020")
OUT.mkdir(parents=True, exist_ok=True)
SRC = Path("/home/lhdx/data/LZ/repo")


def main() -> int:
    torch.manual_seed(42)
    dev = "cuda:0"
    m = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True,
                          num_classes=0, img_size=224, dynamic_img_size=True).to(dev)
    for p in m.parameters():
        p.requires_grad = False

    class Head(nn.Module):
        def __init__(self, d=768, n=118):
            super().__init__()
            self.cls = nn.Linear(d, n)
            self.metric = nn.Linear(d, 128)

        def forward(self, x):
            return self.cls(x), nn.functional.normalize(self.metric(x), dim=-1)

    head = Head().to(dev)
    report = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}

    x = torch.randn(8, 3, 224, 224, device=dev)

    # ---------- 冻结前向 ----------
    with torch.no_grad():
        feat = m.forward_features(x)
        cls_tok = m.forward_head(feat, pre_logits=True)
    report["frozen_feature_shape"] = list(cls_tok.shape)

    # ---------- E0: 只训 head ----------
    logits, z = head(cls_tok)
    loss = nn.functional.cross_entropy(logits, torch.randint(0, 118, (8,), device=dev))
    loss.backward()
    e0_trainable = sum(p.numel() for p in head.parameters() if p.requires_grad)
    e0_backbone_grad = sum(1 for p in m.parameters() if p.grad is not None)
    report["E0"] = {"trainable": int(e0_trainable), "backbone_params_with_grad": int(e0_backbone_grad),
                    "expected_head": 768 * 118 + 118 + 768 * 128 + 128}
    head.zero_grad(set_to_none=True)

    # ---------- LoRA ----------
    from peft import LoraConfig, get_peft_model

    def build_lora(r):
        cfg = LoraConfig(r=r, lora_alpha=16, lora_dropout=0.05, bias="none",
                         target_modules=["blocks.11.attn.qkv", "blocks.11.attn.proj"])
        pm = get_peft_model(m, cfg)
        return pm

    for tag, r in (("E1-r4", 4), ("E1-r8", 8)):
        torch.manual_seed(42)
        mm = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True,
                               num_classes=0, img_size=224, dynamic_img_size=True).to(dev)
        for p in mm.parameters():
            p.requires_grad = False
        pm = build_lora(r).to(dev)
        # norm 冻结
        for n_, p in pm.named_parameters():
            if n_.endswith("norm.weight") or n_.endswith("norm.bias"):
                p.requires_grad = False
        hd = Head().to(dev)
        feat = pm.forward_features(x)
        ct = pm.forward_head(feat, pre_logits=True)
        lg, _ = hd(ct)
        nn.functional.cross_entropy(lg, torch.randint(0, 118, (8,), device=dev)).backward()
        lora_trainable = sum(p.numel() for p in pm.parameters() if p.requires_grad and "lora_" in n_ or False)
        lora_params = sum(p.numel() for n_, p in pm.named_parameters()
                          if p.requires_grad and "lora" in n_)
        frozen_with_grad = [n_ for n_, p in pm.named_parameters()
                            if (not p.requires_grad) and p.grad is not None and p.grad.abs().sum() > 0]
        report[tag] = {"lora_trainable": int(lora_params),
                       "expected": r * (768 + 2304) + r * (768 + 768),
                       "frozen_params_with_nonzero_grad": frozen_with_grad[:10],
                       "n_frozen_with_grad": len(frozen_with_grad),
                       "head_trainable": int(sum(p.numel() for p in hd.parameters()))}
        del pm, hd
        torch.cuda.empty_cache()

    # ---------- E2: + L_CC 形状检查 ----------
    zz = torch.randn(8, 128, device=dev)
    zz = nn.functional.normalize(zz, dim=-1)
    sim = zz @ zz.T / 0.07
    mask = torch.ones(8, 8, device=dev, dtype=torch.bool)
    mask.fill_diagonal_(False)
    loss_cc = -(torch.log_softmax(sim.masked_fill(~mask, -1e4), dim=-1).sum() / 8)
    report["E2"] = {"sim_shape": list(sim.shape), "loss_cc_value": round(float(loss_cc), 4),
                    "tau": 0.07, "note": "分母仅 P(i)∪N(i)，逐 anchor 归一化"}

    report["grad_audit_pass"] = bool(
        report["E0"]["backbone_params_with_grad"] == 0
        and all(report[t]["n_frozen_with_grad"] == 0 for t in ("E1-r4", "E1-r8")))
    (OUT / "exp020_grad_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                                encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
