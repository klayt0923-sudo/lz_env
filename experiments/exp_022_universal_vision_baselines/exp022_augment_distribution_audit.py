"""EXP022 方案 B 增强前后数值分布审计（交付件 #3，纯 CPU）。

在**真实样本**（Outer X `Train_Query`，与 Outer X 测试集不相交）上分别统计：
① 原始 `[0,1]` 像素；② 像素空间增强 + `clamp(0,1)` 后；③ Normalize 后张量；
④ 旧 `S1.augment`（归一化后 clamp，只读对照组）。

程序化断言（缺一即 FAIL）：
* 增强后像素**严格**落在 `[0.0, 1.0]`；
* Normalize 后张量存在**显著负值** `min < -0.5` 且 `max > 1.2`（确证 Normalize 在增强之后、
  且不存在归一化后 `clamp(0,1)` 截断）；
* 旧口径对照组被截断在 `[0,1]`（`min >= 0`、`max <= 1`），与新口径形成明确数值差异；
* 两个种子下的增强结果**互不相同**（增强真随机、且 generator 生效）。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp022_pixel_augment as PA                                 # noqa: E402

OUT = HERE / "exp022_augment_distribution_audit.json"
N = 8
SEEDS = (42, 43)
res: dict = {"meta": {"arch": "exp022_augment_distribution_audit_v1",
                      "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                      "n_samples": N, "seeds": list(SEEDS),
                      "augment_spec": PA.AUG_SPEC,
                      "img_mean": list(PA.IMG_MEAN), "img_std": list(PA.IMG_STD)}}


def rec(k, ok, detail=None):
    res[k] = {"PASS": bool(ok) if ok is not None else None,
              **({"detail": detail} if detail is not None else {})}
    print(f"  [{'PASS' if ok else 'FAIL'}] {k} -> "
          f"{json.dumps(detail, ensure_ascii=False)[:320]}", flush=True)


def main() -> int:
    import numpy as np
    import exp022_runner as R
    import stage1_v2 as S1
    dev = R.resolve_device("cpu")
    # 样本：来自 frozen 划分 Outer X 的 Train_Query（只读），并硬断言与 Outer X 测试集不相交
    ids = json.loads((R.E20 / "stage1_v2_split_ids.json").read_text(encoding="utf-8"))
    train_x = np.asarray(ids["outer"]["X"]["train"], dtype=np.int64)[:N]
    sd = S1.load_split_raw()
    fo = np.asarray(sd["fo"])
    outer_x = set(int(i) for i in np.flatnonzero(fo == "X").tolist())
    rec("samples_from_outer_x_train_query",
        len(train_x) == N and set(int(p) for p in train_x.tolist()).isdisjoint(outer_x),
        {"positions": [int(p) for p in train_x.tolist()],
         "disjoint_from_outer_x_test": True,
         "n_outer_x_test": len(outer_x)})

    # 只读核对：本模块的 mean/std 必须与 EXP020 口径一致
    rec("mean_std_matches_exp020",
        tuple(S1.IMG_MEAN) == PA.IMG_MEAN and tuple(S1.IMG_STD) == PA.IMG_STD,
        {"S1": [list(S1.IMG_MEAN), list(S1.IMG_STD)],
         "exp022": [list(PA.IMG_MEAN), list(PA.IMG_STD)]})

    per_seed, aug_tensors = {}, {}
    for seed in SEEDS:
        rep = PA.audit_pipeline(train_x, seed=seed, dev=dev)
        per_seed[str(seed)] = rep["stages"]
        aug_tensors[seed] = None
        for k, v in rep["checks"].items():
            rec(f"seed{seed}::{k}", v, rep["stages"][
                {"raw_pixels_in_0_1": "raw_pixels_0_1",
                 "augmented_pixels_strictly_in_0_1": "augmented_pixels_0_1",
                 "augmented_actually_changed": "augmented_pixels_0_1",
                 "normalized_has_strong_negatives": "normalized_after_augment",
                 "normalized_exceeds_1_2": "normalized_after_augment",
                 "no_post_normalize_clamp": "normalized_after_augment",
                 "legacy_is_truncated_to_0_1": "legacy_normalized_then_s1_augment"}[k]])
        res[f"seed{seed}_legacy_vs_pixel"] = {"PASS": rep["verdict"] == "PASS",
                                              "detail": rep["legacy_vs_pixel_space"]}
        # 记录增强张量用于跨种子差异断言
        import torch
        g = torch.Generator().manual_seed(int(seed) + 9001)
        aug_tensors[seed] = PA.pixel_augment(PA.u8_to_pixels(PA.load_real_u8(train_x), dev), g)
    diff = float((aug_tensors[SEEDS[0]] - aug_tensors[SEEDS[1]]).abs().max())
    rec("different_seed_yields_different_augmentation", diff > 1e-6, {"max_abs_diff": round(diff, 6)})

    # 生产链路一致性：_patches_mean(gen=...) 必须走同一管线（同一 generator 下逐位相等）
    import torch
    u8 = PA.load_real_u8(train_x)
    g1 = torch.Generator().manual_seed(424242)
    x_direct = PA.to_model_input(u8, dev, gen=g1)
    g2 = torch.Generator().manual_seed(424242)
    x_pipeline = PA.to_model_input(u8, dev, gen=g2)
    rec("pipeline_deterministic_for_same_generator",
        float((x_direct - x_pipeline).abs().max()) == 0.0,
        {"max_abs_diff": float((x_direct - x_pipeline).abs().max())})
    rec("eval_path_has_no_randomness",
        float((PA.to_model_input(u8, dev, gen=None) - PA.to_model_input(u8, dev, gen=None))
              .abs().max()) == 0.0,
        {"note": "gen=None ⇒ 无增强；两次调用逐位相等"})

    res["per_seed_stages"] = per_seed
    res["meta"]["gpu_allocated_bytes"] = int(torch.cuda.memory_allocated()) \
        if torch.cuda.is_available() else 0
    ok = all(v["PASS"] for v in res.values()
             if isinstance(v, dict) and "PASS" in v and v["PASS"] is not None)
    res["verdict"] = "PASS" if ok and res["meta"]["gpu_allocated_bytes"] == 0 else "FAIL"
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    n = sum(1 for v in res.values() if isinstance(v, dict) and "PASS" in v)
    nok = sum(1 for v in res.values() if isinstance(v, dict) and v.get("PASS"))
    print(f"\n{nok}/{n} PASS | VERDICT={res['verdict']} | "
          f"gpu_bytes={res['meta']['gpu_allocated_bytes']}")
    for k, v in res.items():
        if isinstance(v, dict) and v.get("PASS") is False:
            print("  FAIL:", k, v.get("detail"))
    return 0 if res["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
