"""Step1 硬断言：在线 patch-mean 与缓存 dinov2_patches 的逐样本对齐。"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import numpy as np
import torch
import timm

R = Path("/home/lhdx/data/LZ/repo")
W = Path("/home/lhdx/r08/exp020")


def main() -> int:
    D = np.load(R / "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz", allow_pickle=True)
    c3 = np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
    paths = np.asarray([str(p) for p in D["path"]])
    qry = c3["qry_idx"].astype(np.int64)
    patches = np.load(R / "experiments/exp_010a/cache/dinov2_patches.npy", mmap_mode="r")

    rng = np.random.default_rng(0)
    sel = np.sort(rng.choice(len(qry), size=32, replace=False))

    dev = "cuda:0"
    m = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True,
                          num_classes=0, img_size=224, dynamic_img_size=True).to(dev).eval()
    npre = int(getattr(m, "num_prefix_tokens", -1))
    print("num_prefix_tokens =", npre, "| fc_norm:", getattr(m, "fc_norm", None))

    from PIL import Image
    arr = np.stack([np.asarray(Image.open(paths[int(qry[i])]).convert("L")
                               .resize((224, 224), Image.BICUBIC), dtype=np.uint8) for i in sel])
    x = torch.from_numpy(arr).float().div_(255.0)[:, None].repeat(1, 3, 1, 1).to(dev)
    with torch.no_grad():
        feat = m.forward_features(x)          # (B, 1+npre_reg+256, 768) —— 已含 norm?
        pf_mean = feat[:, npre:].mean(1).float().cpu().numpy()
        cls = feat[:, 0].float().cpu().numpy()
    cached = np.stack([np.asarray(patches[int(qry[i])], dtype=np.float32).mean(0) for i in sel])

    def cmp(a, b, tag):
        an = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
        bn = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
        cos = (an * bn).sum(1)
        mad = np.abs(a - b).max()
        return {"tag": tag, "cos_mean": round(float(cos.mean()), 8),
                "cos_min": round(float(cos.min()), 8), "max_abs_diff": round(float(mad), 6)}

    res = {"num_prefix_tokens": npre,
           "patch_mean_vs_cached": cmp(pf_mean, cached, "forward_features(patch_mean) vs cached mean"),
           "cls_vs_cached": cmp(cls, cached, "CLS vs cached mean")}
    res["pass"] = bool(res["patch_mean_vs_cached"]["cos_mean"] > 0.9999
                       and res["patch_mean_vs_cached"]["max_abs_diff"] < 1e-3)
    (W / "step1_alignment.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
