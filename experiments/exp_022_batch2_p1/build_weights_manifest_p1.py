#!/usr/bin/env python3
"""P1 weights_manifest：6 套权重 + 冻结资产的精确 SHA256（只读，仅写 manifest）。"""
import glob
import hashlib
import json
import os
import time
from pathlib import Path

OLD = Path("/home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines")
E20 = OLD.parent / "exp_020_cross_carrier_repr"
HOME = Path.home()


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def find_timm(repo):
    d = HOME / ".cache" / "huggingface" / "hub" / f"models--{repo.replace('/', '--')}"
    files = []
    for root, _, fs in os.walk(d):
        for f in fs:
            p = os.path.join(root, f)
            if os.path.islink(p) or True:
                if f.endswith((".safetensors", ".bin")) and os.path.getsize(p) > 10_000_000:
                    files.append(p)
    return sorted(set(files))


man = {"meta": {"arch": "exp022_b2_p1_weights_manifest_v1",
                "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
       "weights": {}, "assets": {}}
wm = json.loads((OLD / "exp022_weights_manifest.json").read_text(encoding="utf-8"))
p_std = wm.get("dinov2_standard_nonregister", {}).get("path")
cands = {
    "dinov2_vitb14_pretrain.pth": str(HOME / "data/LZ/torch_home/hub/checkpoints/dinov2_vitb14_pretrain.pth"),
    "dinov2_standard_nonregister(manifest)": str(p_std),
    "exp_001c(best_val_macro_f1.pt)": "/home/lhdx/data/LZ/repo/checkpoints/exp_001c/A0_80_full_s42/best_val_macro_f1.pt",
}
for k, p in cands.items():
    if p and Path(p).is_file():
        man["weights"][k] = {"path": p, "bytes": Path(p).stat().st_size, "sha256": sha(p)}
    else:
        man["weights"][k] = {"path": p, "exists": False}
for label, repo in (("convnext_base.fb_in22k_ft_in1k", "timm/convnext_base.fb_in22k_ft_in1k"),
                    ("swin_base_patch4_window7_224.ms_in22k_ft_in1k",
                     "timm/swin_base_patch4_window7_224.ms_in22k_ft_in1k"),
                    ("vit_base_patch16_clip_224.openai", "timm/vit_base_patch16_clip_224.openai")):
    fs = find_timm(repo)
    man["weights"][label] = {"files": [{"path": f, "bytes": os.path.getsize(f), "sha256": sha(f)}
                                        for f in fs[:2]] or [{"exists": False}],
                             "cache_dir": str(HOME / ".cache/huggingface/hub" / f"models--{repo.replace('/', '--')}")}
assets = {
    "img_cache": "/home/lhdx/r08/exp020/cache/hust224_gray_u8.npy",
    "split_manifest": "/home/lhdx/r08/exp020/exp020_split_manifest.json",
    "stage1_v2.py": str(E20 / "stage1_v2.py"),
    "exp022_runner.py": str(OLD / "exp022_runner.py"),
    "exp022_optionb_runner.py": str(OLD / "exp022_optionb_runner.py"),
    "exp022_pixel_augment.py": str(OLD / "exp022_pixel_augment.py"),
    "exp022_weights_manifest.json": str(OLD / "exp022_weights_manifest.json"),
    "optionb_selection.json": str(OLD / "runs_optionb" / "selection.json"),
    "optionb_stage_meta.json": str(OLD / "runs_optionb" / "stage_meta.json"),
}
for k, p in assets.items():
    if Path(p).is_file():
        man["assets"][k] = {"path": p, "bytes": Path(p).stat().st_size, "sha256": sha(p)}
    else:
        man["assets"][k] = {"path": p, "exists": False}
out = Path("/home/lhdx/r08/exp022_batch2_p1/weights_manifest_p1.json")
out.write_text(json.dumps(man, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")
print("wrote", out, out.stat().st_size)
for k, v in man["weights"].items():
    print("W", k, v.get("sha256", v.get("exists")), v.get("bytes"))
