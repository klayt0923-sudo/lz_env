"""EXP022 数据增强「方案 B」：**像素空间增强**（独立新建，EXP020/EXP021 只读不改）。

背景（GPT/Gemini 6460b3d 审查裁定）：
    EXP020/EXP021 的 `stage1_v2.augment` 作用在**已归一化**张量上并 `clamp(0, 1)`，
    会把全部负值（亮于均值的像素）削平，train/eval 分布被系统性扭曲。
    方案 B 把增强搬到**归一化之前**的 `[0, 1]` 像素域，Normalize 之后再不做任何 clamp。

严格流程（本模块唯一实现）：
    原始像素 `[0, 1]`  →  `pixel_augment`（与 `S1.augment` **同操作、同强度**）
    →  `clamp(0, 1)`  →  模型专属 `normalize`（DINOv2 = ImageNet mean/std）
    →  **严禁**在 Normalize 之后再次 `clamp(0, 1)`

纪律：
* `S1.augment` 在本模块中**仅由审计函数** `legacy_s1_augment_reference()` 只读调用一次，
  用于数值对照；**生产训练路径绝不使用它**（见 `exp022_alignment_audit.py` 静态断言）。
* 本模块不写入 EXP020/EXP021 任何文件。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# 外层 X 标签哨兵：Smoke 隔离加载时把 Outer X 全部测试样本标签物理替换为该值
SENTINEL_LABEL = -999999

# DINOv2 / ImageNet 口径（与 stage1_v2.IMG_MEAN / IMG_STD **只读对齐**，不 import 其增强函数）
IMG_MEAN = (0.485, 0.456, 0.406)
IMG_STD = (0.229, 0.224, 0.225)

# 与 `S1.augment` 完全一致的增强强度（亮度增益 ±20%、偏置 ±0.05、50% 概率加 σ=0.01 高斯噪声）
AUG_SPEC = {
    "version": "exp022_pixel_v1",
    "space": "pixel_float01_before_normalize",
    "gain_amplitude": 0.2,      # gain = 1 + 0.2·u,  u ~ U(-1, 1)  → [0.8, 1.2]
    "bias_amplitude": 0.1,      # bias = 0.1·v,     v ~ U(-0.5, 0.5) → [-0.05, 0.05]
    "noise_std": 0.01,
    "noise_prob": 0.5,
    "post_normalize_clamp": False,
    "forbidden_ops": ["flip", "rotate", "elastic", "cutmix", "mixup"],
    "legacy_reference": "stage1_v2.augment（归一化后 clamp，仅审计对照，生产禁用）",
}


def _mean_std(dev: str):
    """缓存 mean/std 张量（按设备）。"""
    import torch
    key = str(dev)
    if key not in _MEAN_STD:
        _MEAN_STD[key] = (
            torch.tensor(IMG_MEAN, device=dev).view(1, 3, 1, 1),
            torch.tensor(IMG_STD, device=dev).view(1, 3, 1, 1),
        )
    return _MEAN_STD[key]


_MEAN_STD: dict = {}


def u8_to_pixels(u8, dev: str = "cpu"):
    """uint8 `(B, H, W)` 灰度 → float `[0, 1]`、3 通道 `(B, 3, H, W)`。"""
    x = u8.to(dev).float().div_(255.0).unsqueeze(1).repeat(1, 3, 1, 1)
    assert float(x.min()) >= 0.0 and float(x.max()) <= 1.0, "像素域越界（u8/255 应在 [0,1]）"
    return x


def pixel_augment(x01, gen):
    """**像素空间**白名单增强（与 `S1.augment` 同操作同强度），返回严格落在 `[0, 1]` 的张量。"""
    import torch
    if gen is None:
        raise ValueError("pixel_augment 必须显式传入 generator（训练路径专属）")
    b = x01.shape[0]
    gain = 1.0 + AUG_SPEC["gain_amplitude"] * (
        torch.rand(b, 1, 1, 1, device=x01.device, generator=gen) - 0.5) * 2.0
    bias = (torch.rand(b, 1, 1, 1, device=x01.device, generator=gen) - 0.5) * AUG_SPEC["bias_amplitude"]
    x = (x01 * gain + bias).clamp(0.0, 1.0)
    mask = torch.rand(b, 1, 1, 1, device=x01.device, generator=gen) < AUG_SPEC["noise_prob"]
    noise = AUG_SPEC["noise_std"] * torch.randn(x01.shape, device=x01.device, generator=gen)
    return torch.where(mask, (x + noise).clamp(0.0, 1.0), x)


def normalize(x01, dev: str = "cpu", mean=None, std=None):
    """模型专属 Normalize；**归一化之后不做任何 clamp**（方案 B 的核心纪律）。"""
    if mean is None or std is None:
        m, s = _mean_std(dev)
    else:
        import torch
        m = torch.tensor(mean, device=dev).view(1, 3, 1, 1)
        s = torch.tensor(std, device=dev).view(1, 3, 1, 1)
    return (x01 - m) / s


def to_model_input(u8, dev: str = "cpu", gen=None):
    """**唯一**训练/推理输入管线：u8 → [0,1] 像素 →（训练期）增强+clamp → Normalize。"""
    x = u8_to_pixels(u8, dev)
    if gen is not None:
        x = pixel_augment(x, gen)
    return normalize(x, dev)


def legacy_s1_augment_reference(x_norm, gen):
    """**只读对照**：调用 EXP020/EXP021 的 `stage1_v2.augment`（归一化后 clamp），仅用于审计。"""
    import stage1_v2 as S1
    return S1.augment(x_norm, gen)


def distribution_stats(t) -> dict:
    """张量数值分布：min / max / mean / std / 负值比例（逐通道另附）。"""
    import torch
    if not torch.is_tensor(t):
        t = torch.as_tensor(np.asarray(t), dtype=torch.float32)
    x = t.detach().float()
    neg = float((x < 0).float().mean())
    return {"min": round(float(x.min()), 6), "max": round(float(x.max()), 6),
            "mean": round(float(x.mean()), 6), "std": round(float(x.std()), 6),
            "neg_frac": round(neg, 6), "n": int(x.numel()),
            "per_channel": [{"min": round(float(x[:, c].min()), 6),
                             "max": round(float(x[:, c].max()), 6),
                             "mean": round(float(x[:, c].mean()), 6),
                             "std": round(float(x[:, c].std()), 6)} for c in range(min(x.shape[1], 3))]}


def load_real_u8(positions, cache_path=None):
    """从 EXP020 只读图像缓存取真实样本（uint8）。"""
    import torch
    if cache_path is None:
        import stage1_v2 as S1
        cache_path = S1.IMG_CACHE
    arr = np.load(cache_path, mmap_mode="r")
    return torch.from_numpy(np.stack([np.asarray(arr[int(p)], dtype=np.uint8) for p in positions]))


def audit_pipeline(positions, seed: int = 42, dev: str = "cpu") -> dict:
    """增强前后数值分布审计：①原始 [0,1] ②增强+clamp ③Normalize 后 ④旧 S1.augment 对照。"""
    import torch
    gen = torch.Generator(device=("cuda" if str(dev).startswith("cuda") else "cpu"))
    gen.manual_seed(int(seed) + 9001)
    u8 = load_real_u8(positions)
    x01 = u8_to_pixels(u8, dev)
    x_aug = pixel_augment(x01, gen)
    x_norm = normalize(x_aug, dev)
    gen_l = torch.Generator(device=("cuda" if str(dev).startswith("cuda") else "cpu"))
    gen_l.manual_seed(int(seed) + 9001)
    legacy = legacy_s1_augment_reference(normalize(x01, dev), gen_l)   # 旧口径：先归一化再 clamp
    rep = {
        "meta": {"arch": "exp022_augment_distribution_audit_v1", "device": dev,
                 "n_samples": int(len(positions)), "positions": [int(p) for p in positions],
                 "seed": int(seed), "augment_spec": AUG_SPEC,
                 "img_mean": list(IMG_MEAN), "img_std": list(IMG_STD)},
        "stages": {"raw_pixels_0_1": distribution_stats(x01),
                   "augmented_pixels_0_1": distribution_stats(x_aug),
                   "normalized_after_augment": distribution_stats(x_norm),
                   "legacy_normalized_then_s1_augment": distribution_stats(legacy)},
    }
    # ---- 程序化断言（方案 B 的硬约束）----
    st = rep["stages"]
    aug, nrm, raw, leg = (st["augmented_pixels_0_1"], st["normalized_after_augment"],
                          st["raw_pixels_0_1"], st["legacy_normalized_then_s1_augment"])
    checks = {
        "raw_pixels_in_0_1": raw["min"] >= 0.0 and raw["max"] <= 1.0,
        "augmented_pixels_strictly_in_0_1": aug["min"] >= 0.0 and aug["max"] <= 1.0,
        "augmented_actually_changed": abs(aug["mean"] - raw["mean"]) > 1e-6
        or abs(aug["std"] - raw["std"]) > 1e-6,
        "normalized_has_strong_negatives": nrm["min"] < -0.5 and nrm["neg_frac"] > 0.05,
        "normalized_exceeds_1_2": nrm["max"] > 1.2,
        "no_post_normalize_clamp": nrm["min"] < -0.5 and nrm["max"] > 1.2,
        "legacy_is_truncated_to_0_1": leg["min"] >= 0.0 and leg["max"] <= 1.0,
    }
    rep["checks"] = checks
    rep["legacy_vs_pixel_space"] = {
        "normalized_min_legacy": leg["min"], "normalized_min_pixel_space": nrm["min"],
        "normalized_max_legacy": leg["max"], "normalized_max_pixel_space": nrm["max"],
        "neg_frac_legacy": leg["neg_frac"], "neg_frac_pixel_space": nrm["neg_frac"],
        "note": ("旧口径把归一化张量 clamp 到 [0,1] ⇒ 负值全被削平（neg_frac 归零）；"
                 "方案 B 在像素域增强后 Normalize，min<-0.5 且 max>1.2 得到保留"),
    }
    rep["verdict"] = "PASS" if all(checks.values()) else "FAIL"
    return rep


def main() -> int:
    """独立审计入口：取 Outer X Train_Query 前 8 张真实样本跑分布审计。"""
    import argparse
    import sys
    exp022 = Path(__file__).resolve().parent
    sys.path.insert(0, str(exp022))
    import exp022_runner as R
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=str(exp022 / "exp022_augment_distribution_audit.json"))
    a = ap.parse_args()
    import stage1_v2 as S1
    sd = S1.load_split_raw()
    fo = np.asarray(sd["fo"])
    split_file = R.E20 / "stage1_v2_split_ids.json"
    ids = json.loads(split_file.read_text(encoding="utf-8"))["outer"]["X"]["train_ids"]
    positions = np.asarray(ids, dtype=np.int64)[: int(a.n)]
    # 断言样本确实来自 Outer X 的 Train_Query（且与 Outer 测试集不相交）
    outer_test = set(int(i) for i in np.flatnonzero(fo == "X").tolist())
    assert set(int(p) for p in positions).isdisjoint(outer_test), "审计样本混入 Outer X 测试集"
    rep = audit_pipeline(positions, seed=a.seed, dev=R.resolve_device(a.device))
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: rep["stages"][k] for k in rep["stages"]}, ensure_ascii=False, indent=1))
    print(json.dumps({"checks": rep["checks"],
                      "legacy_vs_pixel_space": rep["legacy_vs_pixel_space"],
                      "verdict": rep["verdict"]}, ensure_ascii=False, indent=1))
    return 0 if rep["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
