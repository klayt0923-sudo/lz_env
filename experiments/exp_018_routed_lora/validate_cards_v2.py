"""cards_v2 验证：墨水掩码 + 8×8 区域，200 条真实样本上的空白率与样卡导出。"""

from __future__ import annotations

import json
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
from cards_v2 import build_card_v2, blank_rate  # noqa: E402

TAR = Path(tempfile.gettempdir()) / "e11_1_bundle.tar.gz"
EXTRACT = Path(tempfile.gettempdir()) / "e11_1_audit"
BUNDLE = EXTRACT / "e11_1_bundle"


def bundle_root() -> Path:
    if not BUNDLE.exists():
        EXTRACT.mkdir(parents=True, exist_ok=True)
        with tarfile.open(TAR, "r:gz") as tf:
            tf.extractall(EXTRACT)
    return BUNDLE


def load_img(root: Path, row: int) -> np.ndarray:
    im = Image.open(root / "images" / f"{row}.png").convert("L").resize((224, 224), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


def main() -> int:
    root = bundle_root()
    rows = [json.loads(l) for l in (root / "index.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    patches = np.load(root / "patches_subset.npy", mmap_mode="r")

    cards = []
    samples = []
    for rec in rows[:200]:
        q = load_img(root, rec["row"])
        qp = np.asarray(patches[rec["row_mapped"]], dtype=np.float32)
        for ci, cand in enumerate(rec["cands"]):
            sup = [load_img(root, r) for r in cand["support_rows"][:1]]
            sp = [np.asarray(patches[r], dtype=np.float32) for r in cand["support_mapped"][:1]]
            c = build_card_v2(query_img=q, support_imgs=sup, query_patches=qp, support_patches=sp)
            if c is None:
                continue
            cards.append(c)
            if len(samples) < 5 and ci == 0:
                samples.append((rec["qid"], ci, c))

    stats = blank_rate(cards)

    # v1 对照（同一批，2×2 区域、无掩码）用已知结论
    ref = {"v1_both_blank_rate": 0.7105, "v1_mean_q_ink": 0.0636}

    d = OUT / "cards_8x8_ink"
    d.mkdir(parents=True, exist_ok=True)
    for qid, ci, c in samples:
        for tag in ("query", "support", "overlay"):
            (d / f"q{qid}_c{ci}_{tag}.png").write_bytes(c[f"{tag}_png"])

    payload = {
        "n_cards": stats["n"],
        "v2": stats,
        "v1_reference": ref,
        "improvement": {
            "both_blank_rate": f"{ref['v1_both_blank_rate']:.4f} -> {stats['both_blank_rate']:.4f}",
            "mean_q_ink": f"{ref['v1_mean_q_ink']:.4f} -> {stats['mean_q_ink']:.4f}",
        },
        "samples_exported": [{"qid": q, "ci": c} for q, c, _ in samples],
        "config": {"region_patches": 8, "region_px": 112, "out_px": 84,
                   "ink_min": 0.02, "tokens_per_image": 9},
    }
    (OUT / "cards_v2_validation.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                                  encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
