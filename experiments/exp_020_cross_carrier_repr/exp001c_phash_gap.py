"""追查 37,182 SHA vs 37,173 pHash 的 9 条差额（纯 CPU）。

上一轮记录写成「9 条缺 pHash」，实际复算：manifest 中 train_backbone **37,182 行全部
都有可解析的 pHash**，无一缺失。37,173 是 `set(phash)` 的**去重后基数**，
差额 9 = 存在 pHash 完全相同的重复组（pHash 只有 64 bit，平坦/近空图极易碰撞）。

本脚本列出所有重复 pHash 组，并逐组判定是真近重复图（同 sha / 同 group）还是
pHash 退化碰撞（像素统计近空、不同 sha、不同类），供审计定性。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("/home/lhdx/data/LZ/repo")
OUT = Path("/home/lhdx/r08/exp020")
MF = R / "experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz"
ROOTS = [R / "data/Jiandu_Core_254", Path("/home/lhdx/data/LZ/data/Jiandu_Core_254")]


def main() -> int:
    df = pd.read_csv(MF)
    tr = df[df["split_5way"] == "train_backbone"].copy()
    n_rows = int(len(tr))
    ph = tr["phash"].astype(str)
    n_unique = int(ph.nunique())

    dup_mask = ph.duplicated(keep=False)
    dup = tr[dup_mask].copy()
    dup["_ph"] = ph[dup_mask]

    groups = []
    for v, g in dup.groupby("_ph"):
        rows = []
        for _, r in g.iterrows():
            rel = str(r["rel_path"])
            p = None
            for root in ROOTS:
                if (root / rel).exists():
                    p = root / rel
                    break
            info = {"rel_path": rel, "class_name": str(r.get("class_name", "")),
                    "sha256": str(r["sha256"])[:12], "group_id": str(r.get("group_id", "")),
                    "source": str(r.get("source", "")), "file_found": p is not None}
            if p is not None:
                try:
                    from PIL import Image
                    with Image.open(p) as im:
                        a = np.asarray(im.convert("L"), dtype=np.float32)
                    info.update({"size": [int(a.shape[1]), int(a.shape[0])],
                                 "px_mean": round(float(a.mean()), 2),
                                 "px_std": round(float(a.std()), 2),
                                 "ink_ratio": round(float((a < 128).mean()), 4),
                                 "md5_of_file": hashlib.md5(p.read_bytes()).hexdigest()[:12]})
                except Exception as exc:  # noqa: BLE001
                    info["decode_error"] = f"{type(exc).__name__}: {exc}"
            rows.append(info)
        shas = {x["sha256"] for x in rows}
        md5s = {x.get("md5_of_file") for x in rows}
        classes = {x["class_name"] for x in rows}
        groups.append({
            "phash_hex": v,
            "n_rows": len(rows),
            "n_unique_sha256": len(shas),
            "n_unique_md5": len(md5s - {None}),
            "n_classes": len(classes),
            "classes": sorted(classes),
            "exact_duplicate_file": bool(len(md5s - {None}) == 1 and len(rows) > 1),
            "verdict": ("同一文件被登记多次（真重复）" if len(md5s - {None}) == 1 and len(rows) > 1
                        else "不同文件共享同一 pHash（64bit 碰撞 / 近空图退化）"),
            "rows": rows,
        })

    res = {
        "split": "train_backbone",
        "n_rows": n_rows,
        "n_unique_phash": n_unique,
        "gap_n": n_rows - n_unique,
        "gap_explained_by_duplicate_groups": bool(n_rows - n_unique == sum(g["n_rows"] - 1 for g in groups)),
        "n_duplicate_groups": len(groups),
        "n_rows_in_duplicate_groups": int(len(dup)),
        "all_groups_exact_same_file": bool(all(g["exact_duplicate_file"] for g in groups)),
        "correction_of_previous_note": (
            "上一轮把 37,182(行数) 与 37,173(set 基数) 的差额误记为「9 条缺 pHash」。"
            "复算：train_backbone 37,182 行全部有可解析 pHash，无缺失；"
            "差额 9 来自 pHash 去重基数与行数之差。"),
        "groups": groups,
    }
    (OUT / "exp001c_phash_gap.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n",
                                                encoding="utf-8")
    print("MARKER_BEGIN")
    print(json.dumps({k: v for k, v in res.items() if k != "groups"}, ensure_ascii=False, indent=2))
    for g in groups:
        print(json.dumps({k: v for k, v in g.items() if k != "rows"}, ensure_ascii=False))
        for r in g["rows"]:
            print("   ", json.dumps(r, ensure_ascii=False))
    print("MARKER_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
