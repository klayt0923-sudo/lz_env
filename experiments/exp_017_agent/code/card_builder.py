"""Visual Evidence Card 确定性生成器（v3.1.4 `evidence_card_generation.md`）。

不变量（与冻结规格逐条对应）
    · 1 条 **valid** `LOCAL_MATCH` → 恰好 1 张卡 → 3 张图（query_crop / support_crop / overlay）
    · 三张图的来源**只由 `primary_pair` 决定**
    · 其余 patch 对进入 `attached_pairs`，**仅元数据、不产图**
    · 降级链：`mutual_nn` → `non_mutual_fallback`(k=1) → `void`（不产卡）
    · 哈希：`sha256(canonical({evidence_id, 3×png_sha256, primary_pair, attached_pairs,
              scores(12 sig), params, versions}))`

本模块只用 numpy + Pillow，**不触碰 GPU / 不加载权重**。
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

from . import canonical
from .constants import (
    CARD_IMG_PX,
    CROP_PX,
    PATCH_GRID,
    PATCH_PX,
    PNG_ENCODER,
    POS_WEIGHT_SIGMA,
    TOPK,
    UPSAMPLE_FACTOR,
)

OVERLAY_LINE_PX = 1
OVERLAY_CROSS_PX = 5
OVERLAY_COLOR = (255, 0, 0)


# --------------------------------------------------------------------------
# 卡片 dataclass（唯一版本，12 字段，与 Schema required 逐项一致）
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class VisualEvidenceCard:
    card_id: str
    evidence_id: str
    query_id: int
    candidate: int
    support_ids: tuple[int, ...]
    primary_pair: tuple[int, int, int]
    attached_pairs: tuple[tuple[int, int, int], ...]
    scores: Mapping[str, float]
    sha256: str
    params: Mapping[str, Any]
    n_images: int = 3
    image_sources: Mapping[str, str] = field(
        default_factory=lambda: {
            "query_crop_from": "primary_pair.query_patch_index",
            "support_crop_from": "primary_pair.support_patch_index_of_support_id",
            "overlay_from": "query_crop + primary_pair",
        }
    )

    def to_dict(self) -> dict:
        return {
            "card_id": self.card_id,
            "evidence_id": self.evidence_id,
            "query_id": self.query_id,
            "candidate": self.candidate,
            "support_ids": list(self.support_ids),
            "primary_pair": list(self.primary_pair),
            "attached_pairs": [list(p) for p in self.attached_pairs],
            "scores": dict(self.scores),
            "sha256": self.sha256,
            "params": dict(self.params),
            "n_images": self.n_images,
            "image_sources": dict(self.image_sources),
        }


@dataclass
class CardRender:
    card: VisualEvidenceCard
    query_png: bytes
    support_png: bytes
    overlay_png: bytes

    def png_sha256(self) -> dict[str, str]:
        return {
            "query": canonical.sha256_hex(self.query_png),
            "support": canonical.sha256_hex(self.support_png),
            "overlay": canonical.sha256_hex(self.overlay_png),
        }


# --------------------------------------------------------------------------
# 匹配
# --------------------------------------------------------------------------
def _l2norm(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, eps)


def similarity_matrix(q: np.ndarray, s: np.ndarray) -> np.ndarray:
    """(256,256) 余弦相似度；输入未归一化。"""
    return _l2norm(q) @ _l2norm(s).T


def mutual_nn_pairs(sims: Sequence[np.ndarray], tie_break: str = "min_index") -> list[tuple[float, int, int, int]]:
    """双向互近邻；并列取**最小索引**。

    非有限（NaN/Inf）的相似度矩阵**不参与匹配**（退化图 → 走降级链）。
    返回 [(score, support_id, q_idx, s_idx), ...]（未排序）。
    """
    if tie_break != "min_index":
        raise ValueError("only tie_break='min_index' is frozen")
    out: list[tuple[float, int, int, int]] = []
    for sid, M in enumerate(sims):
        if not np.all(np.isfinite(M)):
            continue
        q_arg = np.argmax(M, axis=1)          # argmax 取首个最大 → 最小索引
        s_arg = np.argmax(M, axis=0)
        for i in range(M.shape[0]):
            j = int(q_arg[i])
            if int(s_arg[j]) == i:
                out.append((float(M[i, j]), sid, i, j))
    return out


def best_non_mutual(sims: Sequence[np.ndarray]) -> tuple[int, int, int] | None:
    """降级链第 2 级：取全局最优（非互近邻）单对；全非有限时返回 None。

    注：对**有限**相似度矩阵，互近邻集合数学上必非空
    （有限矩阵的严格最大元链必收敛到某个 (i,j) 同时为行列最大），
    因此该分支是**防御性**的，只在数值退化（全 NaN/Inf）时被跳过。
    """
    best: tuple[float, int, int, int] | None = None
    for sid, M in enumerate(sims):
        if not np.all(np.isfinite(M)):
            continue
        idx = np.unravel_index(int(np.argmax(M)), M.shape)   # 首个最大 → 最小索引
        cand = (float(M[idx]), sid, int(idx[0]), int(idx[1]))
        if best is None or (-cand[0], cand[1], cand[2], cand[3]) < (-best[0], best[1], best[2], best[3]):
            best = cand
    if best is None:
        return None
    return (best[1], best[2], best[3])


def frozen_sort(pairs: list[tuple[float, int, int, int]]) -> list[tuple[float, int, int, int]]:
    """排序键 (-similarity, support_id, query_patch_index, support_patch_index)。"""
    return sorted(pairs, key=lambda p: (-p[0], p[1], p[2], p[3]))


def select_pairs(sims: Sequence[np.ndarray], k: int = TOPK) -> tuple[list[tuple[int, int, int]], str]:
    """返回 (patch_pairs, patch_pair_source)。

    降级链（§2.1）：
        1. 互近邻非空            → mutual_nn
        2. 互近邻为空但相似度有限 → non_mutual_fallback（k=1，防御性分支）
        3. 全为 NaN/Inf          → void（空列表 + source='none'）
    """
    pairs = mutual_nn_pairs(sims)
    if pairs:
        return [(sid, i, j) for _, sid, i, j in frozen_sort(pairs)[:k]], "mutual_nn"

    fallback = best_non_mutual(sims)
    if fallback is not None:
        return [fallback], "non_mutual_fallback"
    return [], "none"


def chamfer_r_free(sims: Sequence[np.ndarray]) -> float:
    """r_free = ½[mean_i max_j cos + mean_j max_i cos]，对 5 张支持图取平均。"""
    vals = []
    for M in sims:
        vals.append(0.5 * (float(M.max(axis=1).mean()) + float(M.max(axis=0).mean())))
    return float(np.mean(vals))


def position_weight(q_idx: int, s_idx: int, sigma: float = POS_WEIGHT_SIGMA) -> float:
    qi, qj = divmod(int(q_idx), PATCH_GRID)
    si, sj = divmod(int(s_idx), PATCH_GRID)
    d2 = (qi - si) ** 2 + (qj - sj) ** 2
    return float(np.exp(-d2 / (2.0 * sigma ** 2)))


_POS_W_CACHE: dict[float, np.ndarray] = {}


def position_weight_matrix(sigma: float = POS_WEIGHT_SIGMA) -> np.ndarray:
    """(256,256) 位置权重矩阵，按 sigma 缓存。

    A1 实测：逐元素 Python 循环版 `chamfer_r_pos` 约 **500 ms/次**（65,536 次循环 × 5 支撑），
    完全支配 `ACT-LOCAL` 的工具成本；改为一次矩阵构造 + 逐元素乘后降到 **~1 ms**。
    """
    key = float(sigma)
    if key not in _POS_W_CACHE:
        idx = np.arange(PATCH_GRID * PATCH_GRID)
        rows, cols = idx // PATCH_GRID, idx % PATCH_GRID
        dr = rows[:, None] - rows[None, :]
        dc = cols[:, None] - cols[None, :]
        _POS_W_CACHE[key] = np.exp(-(dr.astype(np.float64) ** 2 + dc.astype(np.float64) ** 2)
                                   / (2.0 * key ** 2)).astype(np.float32)
    return _POS_W_CACHE[key]


def chamfer_r_pos(sims: Sequence[np.ndarray], sigma: float = POS_WEIGHT_SIGMA) -> float:
    W = position_weight_matrix(sigma)
    vals = []
    for M in sims:
        WM = np.asarray(M, dtype=np.float32) * W
        vals.append(0.5 * (float(WM.max(axis=1).mean()) + float(WM.max(axis=0).mean())))
    return float(np.mean(vals))


# --------------------------------------------------------------------------
# 图像处理
# --------------------------------------------------------------------------
def _as_uint8_image(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        raise TypeError(f"image must be uint8, got {arr.dtype}")
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr
    if arr.ndim == 2:
        return np.repeat(arr[:, :, None], 3, axis=2)
    raise ValueError(f"unexpected image shape {arr.shape}")


def patch_origin(patch_index: int) -> tuple[int, int]:
    """patch 左上角像素坐标（16×16, 14px）。"""
    r, c = divmod(int(patch_index), PATCH_GRID)
    return r * PATCH_PX, c * PATCH_PX


def crop_window(patch_index: int, crop_px: int = CROP_PX, img_px: int = PATCH_GRID * PATCH_PX) -> tuple[int, int]:
    """2×2 patch 窗口左上角；越界**向图内平移**（不 padding、不镜像）。"""
    r, c = divmod(int(patch_index), PATCH_GRID)
    top = r * PATCH_PX - (crop_px - PATCH_PX) // 2
    left = c * PATCH_PX - (crop_px - PATCH_PX) // 2
    top = min(max(top, 0), img_px - crop_px)
    left = min(max(left, 0), img_px - crop_px)
    return top, left


def crop_patch(img: np.ndarray, patch_index: int) -> Image.Image:
    arr = _as_uint8_image(img)
    top, left = crop_window(patch_index)
    return Image.fromarray(arr[top:top + CROP_PX, left:left + CROP_PX, :], mode="RGB")


def upsample(img: Image.Image) -> Image.Image:
    return img.resize((CARD_IMG_PX, CARD_IMG_PX), resample=Image.BICUBIC)


def encode_png(img: Image.Image) -> bytes:
    """确定性 PNG：optimize=False、无 EXIF。"""
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def render_overlay(query_crop: Image.Image, query_patch: int, support_patch: int) -> Image.Image:
    """1 px 红框 + 5 px 十字；越界则仅画中心十字；**不绘制文字**。"""
    img = query_crop.copy()
    draw = ImageDraw.Draw(img)
    qr, qc = divmod(int(query_patch), PATCH_GRID)
    sr, sc = divmod(int(support_patch), PATCH_GRID)
    # patch 偏移（放大后每 patch = PATCH_PX * UPSAMPLE_FACTOR）
    step = PATCH_PX * UPSAMPLE_FACTOR
    cx = CARD_IMG_PX // 2 + (sc - qc) * step
    cy = CARD_IMG_PX // 2 + (sr - qr) * step
    half = step // 2
    box = (cx - half, cy - half, cx + half, cy + half)
    inside = box[0] >= 0 and box[1] >= 0 and box[2] < CARD_IMG_PX and box[3] < CARD_IMG_PX
    if inside:
        draw.rectangle(box, outline=OVERLAY_COLOR, width=OVERLAY_LINE_PX)
    # 中心十字（总是绘制）
    c = CARD_IMG_PX // 2
    h = OVERLAY_CROSS_PX // 2
    draw.line([(c - h, c), (c + h, c)], fill=OVERLAY_COLOR, width=OVERLAY_LINE_PX)
    draw.line([(c, c - h), (c, c + h)], fill=OVERLAY_COLOR, width=OVERLAY_LINE_PX)
    return img


# --------------------------------------------------------------------------
# 组装
# --------------------------------------------------------------------------
def card_params(
    feature_version: str,
    tool_version: str,
    patch_pair_source: str,
) -> dict[str, Any]:
    return {
        "backbone": "dinov2_b14_full",
        "input_size": 224,
        "grid": PATCH_GRID,
        "patch_px": PATCH_PX,
        "match": "bidirectional_mutual_nn",
        "tie_break": "min_index",
        "topk": TOPK,
        "sort_key": ["-similarity", "support_id", "query_patch_index", "support_patch_index"],
        "patch_pair_tuple": ["support_id", "query_patch_index", "support_patch_index"],
        "patch_pair_source": patch_pair_source,
        "crop_patches": 2,
        "crop_px": CROP_PX,
        "border": "shift_inside",
        "upsample": {"method": "bicubic", "factor": UPSAMPLE_FACTOR, "size": CARD_IMG_PX},
        "overlay": {"line_px": OVERLAY_LINE_PX, "color": "#FF0000", "cross_px": OVERLAY_CROSS_PX, "text": False},
        "png": {"optimize": False, "exif": False, "encoder": PNG_ENCODER},
        "pos_weight_sigma": POS_WEIGHT_SIGMA,
        "float_digits": canonical.FLOAT_SIG_DIGITS,
        "images_per_card": 3,
        "feature_version": feature_version,
        "tool_version": tool_version,
    }


def build_card(
    *,
    query_id: int,
    candidate: int,
    evidence_id: str,
    query_img: np.ndarray,
    support_imgs: Sequence[np.ndarray],
    query_patches: np.ndarray,
    support_patches: Sequence[np.ndarray],
    scores: Mapping[str, float],
    feature_version: str,
    tool_version: str,
    k: int = TOPK,
) -> CardRender | None:
    """生成一张卡；无有效 patch 对时返回 `None`（= void，不产卡）。"""
    sims = [similarity_matrix(np.asarray(query_patches, dtype=np.float32),
                              np.asarray(s, dtype=np.float32)) for s in support_patches]
    pairs, source = select_pairs(sims, k=k)
    if not pairs:
        return None

    primary = pairs[0]
    attached = tuple(pairs[1:])
    sid, q_idx, s_idx = primary

    q_crop = upsample(crop_patch(query_img, q_idx))
    s_crop = upsample(crop_patch(support_imgs[sid], s_idx))
    overlay = render_overlay(q_crop, q_idx, s_idx)

    query_png, support_png, overlay_png = encode_png(q_crop), encode_png(s_crop), encode_png(overlay)

    params = card_params(feature_version, tool_version, source)
    params["image_sha256"] = {
        "query": canonical.sha256_hex(query_png),
        "support": canonical.sha256_hex(support_png),
        "overlay": canonical.sha256_hex(overlay_png),
    }

    scored = {
        "r_free": float(scores.get("r_free", chamfer_r_free(sims))),
        "r_pos": float(scores.get("r_pos", chamfer_r_pos(sims))),
        "a1_score": float(scores.get("a1_score", 0.0)),
        "a1_margin": float(scores.get("a1_margin", 0.0)),
    }

    payload = {
        "evidence_id": evidence_id,
        "query_crop": params["image_sha256"]["query"],
        "support_crop": params["image_sha256"]["support"],
        "overlay": params["image_sha256"]["overlay"],
        "primary_pair": list(primary),
        "attached_pairs": [list(p) for p in attached],
        "scores": scored,
        "params": params,
        "versions": {"feature": feature_version, "tool": tool_version},
    }
    sha = canonical.sha256_of(payload)
    card = VisualEvidenceCard(
        card_id=canonical.card_id_from_sha(sha),
        evidence_id=evidence_id,
        query_id=int(query_id),
        candidate=int(candidate),
        support_ids=tuple(sorted({p[0] for p in pairs})),
        primary_pair=primary,
        attached_pairs=attached,
        scores=scored,
        sha256=sha,
        params=params,
    )
    return CardRender(card=card, query_png=query_png, support_png=support_png, overlay_png=overlay_png)
