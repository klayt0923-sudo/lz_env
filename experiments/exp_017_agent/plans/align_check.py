"""修正版对齐校验：用卡片真实 primary_pair 的 support_patch_index 重算期望裁剪。"""

from __future__ import annotations

import json
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

PKG = Path(__file__).resolve().parents[1]
REAL = PKG / "e11_1_real"
TAR = Path(tempfile.gettempdir()) / "e11_1_bundle.tar.gz"
EXTRACT = Path(tempfile.gettempdir()) / "e11_1_audit"

sys.path.insert(0, str(PKG.parents[0]))
import importlib.util
spec = importlib.util.spec_from_file_location("vis", PKG / "preflight" / "run_e11_1_visual.py")
vis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vis)
cb = vis.cb


def main() -> int:
    root = EXTRACT / "e11_1_bundle"
    rows, patches, chars, root = vis.load_bundle(root)
    by_qid = {r["qid"]: r for r in rows}

    eps = [json.loads(l) for l in (REAL / "episodes_k1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    picks = eps[:20]

    ok, bad = 0, []
    for e in picks:
        rec = by_qid[e["qid"]]
        q_img = vis.img(root, rec["row"])
        q_patch = np.asarray(patches[rec["row_mapped"]], dtype=np.float32)
        for ci, cand in enumerate(rec["cands"]):
            sup_rows = cand["support_rows"][:1]
            sup_idx = cand["support_mapped"][:1]
            sup_imgs = [vis.img(root, r) for r in sup_rows]
            sup_patch = [np.asarray(patches[r], dtype=np.float32) for r in sup_idx]
            render = cb.build_card(query_id=rec["qid"], candidate=cand["class"],
                                   evidence_id="E" + f"{rec['qid']:08d}{ci:02d}".ljust(32, "0"),
                                   query_img=q_img, support_imgs=sup_imgs,
                                   query_patches=q_patch, support_patches=sup_patch,
                                   scores={"a1_score": cand["prob"]},
                                   feature_version="f", tool_version="t")
            if render is None:
                continue
            sid, q_idx, s_idx = render.card.primary_pair
            expect = cb.upsample(cb.crop_patch(sup_imgs[sid], s_idx))
            same = np.asarray(expect).tobytes() == np.asarray(
                Image.open(__import__("io").BytesIO(render.support_png))).tobytes()
            ok += int(same)
            if not same:
                bad.append({"qid": rec["qid"], "ci": ci + 1, "primary": list(render.card.primary_pair)})

    out = {"n_checked": ok + len(bad), "n_aligned": ok, "n_misaligned": len(bad),
           "misaligned_examples": bad[:5],
           "note": "按 primary_pair.support_patch_index 重算期望裁剪；上一版脚本固定用 patch 0，故 17/50 为误报"}
    (REAL / "ALIGN_CHECK.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
