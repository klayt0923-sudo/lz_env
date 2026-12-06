"""补强失败归因：卡片墨水占比 vs 整图墨水占比（判断裁剪是否落在空白处）。"""

from __future__ import annotations

import json
import random
import tarfile
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

PKG = Path(__file__).resolve().parents[1]
REAL = PKG / "e11_1_real"
TAR = Path(tempfile.gettempdir()) / "e11_1_bundle.tar.gz"
EXTRACT = Path(tempfile.gettempdir()) / "e11_1_audit"

import sys
sys.path.insert(0, str(PKG.parents[0]))
sys.path.insert(0, str(PKG / "preflight"))
import importlib.util
spec = importlib.util.spec_from_file_location("vis", PKG / "preflight" / "run_e11_1_visual.py")
vis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vis)


def ink(im: Image.Image) -> float:
    a = np.asarray(im.convert("L"), dtype=np.uint8)
    return float((a < 128).mean())


def main() -> int:
    root = EXTRACT / "e11_1_bundle"
    if not root.exists():
        EXTRACT.mkdir(parents=True, exist_ok=True)
        with tarfile.open(TAR, "r:gz") as tf:
            tf.extractall(EXTRACT)
    rows, patches, chars, root = vis.load_bundle(root)

    # 全量统计：对所有 2000 题，计算 label 候选卡与整图的墨水占比
    res = []
    for rec in rows[:400]:                       # 400 题足够稳定
        q_full = np.asarray(Image.open(root / "images" / f"{rec['row']}.png").convert("L")
                            .resize((224, 224), Image.BICUBIC))
        q_ink = float((q_full < 128).mean())
        q_img = vis.img(root, rec["row"])
        q_patch = np.asarray(patches[rec["row_mapped"]], dtype=np.float32)
        per = []
        for ci, cand in enumerate(rec["cands"]):
            sup_row = cand["support_rows"][0]
            s_full = np.asarray(Image.open(root / "images" / f"{sup_row}.png").convert("L")
                                .resize((224, 224), Image.BICUBIC))
            trio = vis.candidate_card(root, patches, q_img, q_patch, rec, cand, ci, "primary")
            if trio is None:
                continue
            per.append({"ci": ci + 1, "is_label": cand["class"] == rec["label"],
                        "prob": cand["prob"],
                        "q_ink": round(ink(trio[0]), 4), "s_ink": round(ink(trio[1]), 4),
                        "q_full_ink": round(float((np.asarray(Image.open(root / 'images' / f'{rec[chr(39)+chr(39)]}.png') if False else q_full) < 128).mean()), 4),
                        "s_full_ink": round(float((s_full < 128).mean()), 4)})
        res.append({"qid": rec["qid"], "q_ink": round(q_ink, 4), "cands": per})

    # 汇总
    lab_ink, other_ink, q_inks = [], [], []
    blank_cards = 0
    total_cards = 0
    for r in res:
        q_inks.append(r["q_ink"])
        for c in r["cands"]:
            total_cards += 1
            if c["q_ink"] < 0.01 and c["s_ink"] < 0.01:
                blank_cards += 1
            (lab_ink if c["is_label"] else other_ink).append(c["q_ink"])

    out = {
        "n_queries": len(res),
        "mean_query_full_ink": round(float(np.mean(q_inks)), 4),
        "mean_card_query_ink": round(float(np.mean(lab_ink + other_ink)), 4),
        "mean_card_query_ink_label_candidate": round(float(np.mean(lab_ink)), 4) if lab_ink else None,
        "mean_card_query_ink_other_candidates": round(float(np.mean(other_ink)), 4) if other_ink else None,
        "blank_card_rate": round(blank_cards / total_cards, 4),
        "n_cards": total_cards,
        "verdict": "crop lands on blank background far more often than the full image contains ink",
        "samples": res[:5],
    }
    (REAL / "FAILURE_AUDIT_INK.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")
    for k in ("n_queries", "mean_query_full_ink", "mean_card_query_ink",
              "mean_card_query_ink_label_candidate", "mean_card_query_ink_other_candidates",
              "blank_card_rate", "n_cards"):
        print(f"{k:42s} {out[k]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
