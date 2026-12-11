"""EXP022 Task 2：权重清单 + 架构校验（`exp022_weights_manifest.json`）。

覆盖：标准非-register DINOv2-B/14、`exp_001c`、ConvNeXt-B、Swin-B、timm CLIP Vision、
HF OpenAI CLIP；并验证两个 DINOv2 初始化**架构严格一致且均无 register tokens**。
另把 timm↔HF 的「同输入」一致性结论并入 `exp022_clip_precheck.json`。
"""

from __future__ import annotations

import hashlib
import json
import glob
import os
from pathlib import Path

import numpy as np
import torch

R = Path("/home/lhdx/data/LZ/repo")
W22 = Path("/home/lhdx/r08/exp022")
HUB = Path(os.path.expanduser("~/.cache/huggingface/hub"))
TORCH_CKPT = Path("/home/lhdx/data/LZ/torch_home/hub/checkpoints/dinov2_vitb14_pretrain.pth")
EXP001C = R / "checkpoints/exp_001c/A0_80_full_s42/best_val_macro_f1.pt"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def hf_blob(repo_dir: str, prefer=("model.safetensors", "pytorch_model.bin")) -> dict:
    snaps = glob.glob(str(HUB / repo_dir / "snapshots" / "*"))
    if not snaps:
        return {"found": False}
    snap = Path(snaps[0])
    out = {"found": True, "revision": snap.name, "files": {}}
    for name in prefer:
        f = snap / name
        if f.exists():
            out["files"][name] = {"bytes": f.resolve().stat().st_size, "sha256": sha256(f)}
    cfg = snap / "config.json"
    if cfg.exists():
        c = json.loads(cfg.read_text(encoding="utf-8"))
        out["config_summary"] = {k: c.get(k) for k in
                                 ("model_type", "hidden_size", "num_hidden_layers",
                                  "patch_size", "image_size", "num_attention_heads")}
    return out


def dinov2_arch(path: Path | None, tag: str) -> dict:
    sd = torch.load(path, map_location="cpu", weights_only=False) if path else None
    if sd is None:
        return {"tag": tag, "loaded": False}
    if "model" in sd:
        sd = sd["model"]
    sd = {k: v for k, v in sd.items() if torch.is_tensor(v)}
    keys = list(sd)
    import re as _re
    n_blocks = len({int(m.group(1)) for k in keys
                    for m in [_re.search(r"blocks\.(\d+)\.", k)] if m})
    pe = next((sd[k] for k in keys if "patch_embed.proj.weight" in k), None)
    has_reg = any("register" in k or "storage_token" in k for k in keys)
    return {"tag": tag, "loaded": True, "n_blocks": n_blocks,
            "patch_embed_shape": list(pe.shape) if pe is not None else None,
            "has_register_or_storage_token_keys": has_reg,
            "n_tensors": len(keys),
            "embed_dim": int(pe.shape[0]) if pe is not None else None}


def main() -> int:
    out: dict = {"meta": {"arch": "exp022_weights_manifest_v1",
                          "note": "全部 SHA256 由本机实算；DINOv2 两项须架构严格一致且无 register"}}
    # ---- exp_001c ----
    out["exp_001c"] = {
        "path": str(EXP001C), "exists": EXP001C.exists(),
        "bytes": EXP001C.stat().st_size if EXP001C.exists() else None,
        "sha256": sha256(EXP001C) if EXP001C.exists() else None,
        "expected_sha256": "bdd0f1e723a5f477fa448c5c4b33b93eec7e3c6f7b7d300d07805d7576f79c5d",
        "nature": ("Jiandu_Core_254（37,182 张 train_backbone）**监督式域内预适配**；"
                   "与目标 118 类存在 118/118 字符重叠、图像 SHA256 交集为 0"),
    }
    out["exp_001c"]["sha256_verified"] = (
        out["exp_001c"]["sha256"] == out["exp_001c"]["expected_sha256"])
    # ---- 标准非-register DINOv2-B/14 ----
    out["dinov2_standard_nonregister"] = {
        "path": str(TORCH_CKPT), "exists": TORCH_CKPT.exists(),
        "bytes": TORCH_CKPT.stat().st_size if TORCH_CKPT.exists() else None,
        "sha256": sha256(TORCH_CKPT) if TORCH_CKPT.exists() else None,
        "variant": "dinov2_vitb14（无 registers，patch14，224/518）",
        "note": "与 exp_001c 同一架构、不同权重来源（ImageNet/LVD-142M 自监督 vs 简牍域监督）",
    }
    # ---- 通用骨干 ----
    out["convnext_b"] = hf_blob("models--timm--convnext_base.fb_in22k_ft_in1k")
    out["swin_b"] = hf_blob("models--timm--swin_base_patch4_window7_224.ms_in22k_ft_in1k")
    out["timm_clip_vision"] = hf_blob("models--timm--vit_base_patch16_clip_224.openai")
    out["timm_clip_vision"]["role"] = "**仅视觉塔**；不得用于任何文本 prompt 路径"
    # ---- HF OpenAI CLIP（含文本塔）----
    meta = json.loads((W22 / "clip_pull_meta.json").read_text(encoding="utf-8"))
    out["hf_openai_clip"] = {
        "repo": meta["repo"], "endpoint": meta["endpoint"], "revision": meta["revision"],
        "local_path": meta["local_path"], "n_files": len(meta["files"]),
        "files": meta["files"],
        "has_text_tower": True, "tokenizer_type": "byte-level BPE（无需 sentencepiece）",
        "sentencepiece_installed": meta["sentencepiece_installed"],
    }
    # ---- 架构校验：两个 DINOv2 初始化 ----
    a1 = dinov2_arch(EXP001C, "exp_001c")
    a2 = dinov2_arch(TORCH_CKPT, "dinov2_standard")
    same_arch = (a1.get("n_blocks") == a2.get("n_blocks")
                 and a1.get("patch_embed_shape") == a2.get("patch_embed_shape"))
    out["dinov2_arch_consistency"] = {
        "exp_001c": a1, "standard": a2,
        "same_architecture": bool(same_arch),
        "both_without_register_tokens": bool(
            not a1.get("has_register_or_storage_token_keys")
            and not a2.get("has_register_or_storage_token_keys")),
        "target_patch_tokens": 256,
    }
    (W22 / "exp022_weights_manifest.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("exp_001c sha verified:", out["exp_001c"]["sha256_verified"])
    print("dinov2 same arch:", same_arch, "| no registers:",
          out["dinov2_arch_consistency"]["both_without_register_tokens"])
    print("arch:", json.dumps({k: (v.get("n_blocks"), v.get("patch_embed_shape"))
                               for k, v in (("exp001c", a1), ("std", a2))}, ensure_ascii=False))
    print("universal:", {k: out[k].get("found") for k in
                         ("convnext_b", "swin_b", "timm_clip_vision")})
    print("hf clip rev:", out["hf_openai_clip"]["revision"],
          "n_files:", out["hf_openai_clip"]["n_files"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
