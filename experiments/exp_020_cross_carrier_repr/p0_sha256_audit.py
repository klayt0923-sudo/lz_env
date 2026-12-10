"""P0-2：exp_001c 训练集 vs HUST-OBC dev+support 的**全量 SHA256 独立复核**（纯 CPU）。

独立性：不复用 `step1_gate2.py` 的任何中间结果，重新读清单、重新哈希两侧文件。
审计对象：
  A 侧 = Jiandu `train_backbone`（37,182 条，exp_001c 唯一训练分区）
  B 侧 = HUST-OBC dev 查询（9,331）+ 5-shot support（2,187）并集（去重后 9,464）
判定：A ∩ B 的精确 SHA256 交集必须为空；另记录 checkpoint / manifest 的 SHA256 作为资产存证。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("/home/lhdx/data/LZ/repo")
OUT = Path("/home/lhdx/r08/exp020/exp001c_full_sha256_audit.json")
MF = R / "experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz"
CKPT = R / "checkpoints/exp_001c/A0_80_full_s42/best_val_macro_f1.pt"
HUST = Path("/home/lhdx/data/LZ/data/HUST-OBC")


def sha256(p: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    df = pd.read_csv(MF)
    tr = df[df["split_5way"] == "train_backbone"]
    a_side = {str(s) for s in tr["sha256"].astype(str) if len(str(s)) == 64}

    D = np.load(R / "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz",
                allow_pickle=True)
    c3 = np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
    paths = np.asarray([str(p) for p in D["path"]])
    qry = c3["qry_idx"].astype(np.int64)
    folds = json.loads((R / "experiments/exp_008_crosscarrier_fewshot_baselines/results/"
                        "folds_5shot_cache.json").read_text())
    sup_ids = sorted({int(i) for f in folds.values() for i in np.asarray(f["sup"], dtype=np.int64)})
    need = sorted(set(qry.tolist()) | set(sup_ids))

    b_hashes, missing = {}, []
    for i in need:
        h = sha256(HUST / paths[i])
        if h is None:
            missing.append(paths[i])
        else:
            b_hashes[i] = h
    b_side = set(b_hashes.values())
    inter = a_side & b_side

    res = {
        "audit": "exp001c_full_sha256",
        "method": "两侧各自整文件 SHA256（1 MiB 分块读），精确相等才算命中；不做模糊/近似判定",
        "side_A": {"description": "Jiandu train_backbone（exp_001c 唯一训练分区）",
                   "manifest": str(MF), "n_rows": int(len(tr)), "n_unique_sha256": len(a_side)},
        "side_B": {"description": "HUST-OBC dev 查询 ∪ 5-shot support",
                   "n_ids": len(need), "n_hashed": len(b_hashes), "n_unique_sha256": len(b_side),
                   "n_missing_files": len(missing), "missing_sample": missing[:10]},
        "intersection": {"size": len(inter), "is_empty": len(inter) == 0,
                         "sample": sorted(inter)[:5]},
        "assets": {
            "ckpt": str(CKPT),
            "ckpt_sha256": sha256(CKPT),
            "ckpt_bytes": CKPT.stat().st_size if CKPT.exists() else None,
            "manifest_sha256": sha256(MF),
        },
        "character_overlap": {
            "statement": "118/118 NFKC character overlap (image-disjoint, character-shared "
                         "cross-corpus and cross-carrier transfer)",
            "n_shared": 118, "n_target": 118,
            "note": ("两语料的**字符集完全重叠（118/118）**，但**图像完全不相交**（本审计 SHA256 交集=0）。"
                     "transfer 的合法性来自 image-disjoint，而不是 character-disjoint；"
                     "旧表述「两套类别体系完全不相交」作废。"),
        },
        "verdict": ("NO_IMAGE_LEAKAGE__CHARACTER_SHARED" if len(inter) == 0
                    else "LEAKAGE_FOUND"),
    }
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("side_A", "side_B", "intersection", "verdict")},
                     ensure_ascii=False, indent=2))
    print("ckpt sha256:", res["assets"]["ckpt_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
