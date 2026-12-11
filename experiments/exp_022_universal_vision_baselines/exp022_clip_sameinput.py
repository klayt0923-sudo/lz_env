"""timm ↔ transformers 视觉编码器「同一输入」一致性诊断（并入 `exp022_clip_precheck.json`）。

目的：把「预处理差异」与「实现差异」彻底分开。
- 若同一张量输入下仍不一致 ⇒ 两套实现**不等价**，EXP022 必须只用其中一套（本项目统一用 transformers）。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import timm

W22 = Path("/home/lhdx/r08/exp022")
SNAP = json.loads((W22 / "clip_pull_meta.json").read_text(encoding="utf-8"))["local_path"]


def cos(a, b):
    a = a.detach().float().numpy()
    b = b.detach().float().numpy()
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    c = (a * b).sum(1)
    return {"cos_mean": round(float(c.mean()), 8), "cos_min": round(float(c.min()), 8),
            "max_abs_diff": round(float(np.abs(a - b).max()), 8)}


def main() -> int:
    from transformers import CLIPModel
    tm = timm.create_model("vit_base_patch16_clip_224.openai", pretrained=True,
                           num_classes=0).eval()
    hf = CLIPModel.from_pretrained(SNAP, local_files_only=True).eval()
    torch.manual_seed(0)
    x = torch.randn(8, 3, 224, 224)
    with torch.no_grad():
        pooled_tm = tm(x)
        o = hf.vision_model(pixel_values=x)
        Wp = hf.visual_projection.weight.detach()
        rec = {
            "n_inputs": 8,
            "pre_projection_768d": cos(pooled_tm, o.pooler_output),
            "post_projection_512d": cos(pooled_tm @ Wp.T, o.pooler_output @ Wp.T),
        }
    # 权重逐位比对（证明是同一 checkpoint）
    def eq(a, b):
        if a is None or b is None:
            return "None"
        a, b = a.detach().float(), b.detach().float()
        return "IDENTICAL" if tuple(a.shape) == tuple(b.shape) and \
            float((a - b).abs().max()) < 1e-6 else "DIFFERENT"
    rec["weight_identity"] = {
        "patch_embed": eq(tm.patch_embed.proj.weight,
                          hf.vision_model.embeddings.patch_embedding.weight),
        "class_token": eq(tm.cls_token,
                          hf.vision_model.embeddings.class_embedding.reshape(1, 1, -1)),
        "pre_ln": eq(tm.norm_pre.weight, hf.vision_model.pre_layrnorm.weight),
        "post_ln": eq(tm.norm.weight, hf.vision_model.post_layernorm.weight),
        "block0_ln1": eq(tm.blocks[0].norm1.weight,
                         hf.vision_model.encoder.layers[0].layer_norm1.weight),
        "block0_mlp_fc1": eq(tm.blocks[0].mlp.fc1.weight,
                             hf.vision_model.encoder.layers[0].mlp.fc1.weight),
    }
    rec["verdict"] = ("SAME_WEIGHTS_BUT_NOT_NUMERICALLY_EQUIVALENT"
                      if rec["post_projection_512d"]["cos_mean"] < 0.999
                      else "EQUIVALENT")
    rec["operational_rule"] = (
        "**EXP022 的 CLIP 全链路统一使用 transformers 实现**（视觉塔 + 文本塔同源），"
        "严禁把 timm 视觉特征与 transformers 文本嵌入混用；timm CLIP 仅作独立旁证，不参与正式对比。")
    p = W22 / "exp022_clip_precheck.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["same_input_diagnostic"] = rec
    d["verdict_final"] = rec["verdict"]
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
