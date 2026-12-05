"""E11-1 visual 模式的 bundle 加载与证据卡构造。

bundle 结构（由 `export_bundle.py` 在 lab-3090 生成）：
    index.jsonl         每行一个查询：qid / row / fold / label / c3_top1 / cv_a1_pred / in_sub / cands
    patches_subset.npy  (n_rows, 256, 768) float16，行序 = index.jsonl 中的 row_mapped
    images/{row}.png    224×224 图像
    class_char.json     class_id -> 字符
    meta.json

每个候选生成 1 张卡（3 图）：query_crop / support_crop / overlay。
support 取该候选类的 5 张支撑中的第 1 张（主选），其余 4 张仍进入 `attached_pairs` 的候选池。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from exp_017_agent.code import card_builder as cb


@dataclass
class Bundle:
    root: Path
    rows: list[dict]
    patches: np.ndarray
    class_char: dict[str, str]

    @classmethod
    def load(cls, root: str | Path) -> "Bundle":
        root = Path(root)
        rows = []
        with (root / "index.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        patches = np.load(root / "patches_subset.npy", mmap_mode="r")
        class_char = json.loads((root / "class_char.json").read_text(encoding="utf-8"))
        return cls(root=root, rows=rows, patches=patches, class_char=class_char)

    def image(self, row: int) -> np.ndarray:
        img = Image.open(self.root / "images" / f"{row}.png").convert("L").resize((224, 224), Image.BICUBIC)
        arr = np.asarray(img, dtype=np.uint8)
        return np.repeat(arr[:, :, None], 3, axis=2)

    def build_cards(self, rec: dict, outdir: Path, *, tool_version: str = "e11_1") -> list[str]:
        """为一条查询的 5 个候选各生成 1 张卡，返回 15 个 PNG 路径（5×3）。"""
        outdir.mkdir(parents=True, exist_ok=True)
        q_img = self.image(rec["row_mapped"])
        q_patch = np.asarray(self.patches[rec["row_mapped"]], dtype=np.float32)
        paths: list[str] = []
        for ci, cand in enumerate(rec["cands"]):
            sup_idx = cand["support_mapped"]
            sup_imgs = [self.image(r) for r in sup_idx]
            sup_patch = [np.asarray(self.patches[r], dtype=np.float32) for r in sup_idx]
            eid = "E" + f"{rec['qid']:08d}{ci:02d}".ljust(32, "0")
            render = cb.build_card(
                query_id=rec["qid"], candidate=cand["class"], evidence_id=eid,
                query_img=q_img, support_imgs=sup_imgs,
                query_patches=q_patch, support_patches=sup_patch,
                scores={"a1_score": cand["prob"], "a1_margin": 0.0},
                feature_version="dinov2_b14_full|cached", tool_version=tool_version,
            )
            if render is None:
                continue
            base = outdir / f"q{rec['qid']}_c{ci}"
            trio = []
            for tag, blob in (("query", render.query_png), ("support", render.support_png),
                              ("overlay", render.overlay_png)):
                p = Path(f"{base}_{tag}.png")
                p.write_bytes(blob)
                trio.append(str(p))
            paths.extend(trio)
        return paths
