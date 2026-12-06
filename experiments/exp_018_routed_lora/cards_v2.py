"""exp_018 证据卡 v2：墨水掩码匹配 + 8×8 patch 感受野（解决白板坍塌）。

与 `exp_017` 的 v1 卡的差异（**只在本目录生效，不改 exp_017 / 冻结规格**）：

    v1：在全部 256×256 patch 上做双向互近邻 → 空白↔空白 相似度高 → 71% 卡是白板
    v2：1) 先用**像素墨水掩码**剔除背景 patch（14×14 px 内 ink < INK_MIN 视为背景）；
        2) 互近邻只在**双方都含墨**的 patch 上匹配；
        3) 裁剪感受野 2×2 → **8×8 patch（112 px）**，缩放回 84 px（token 仍为 9/图）；
        4) 若没有任何含墨 patch（退化图），走 v1 的 non_mutual → void 降级链。

对外接口与 v1 一致：返回 (query_png, support_png, overlay_png) 三个 PNG 字节。
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw

GRID = 16
PATCH_PX = 14
INK_MIN = 0.02          # patch 内墨像素占比阈值
REGION_PATCHES = 8      # 8×8 patch = 112 px
OUT_PX = 84
TOPK = 5


def patch_ink(img_gray: np.ndarray) -> np.ndarray:
    """(256,) 每个 patch 的墨水占比（像素 < 128 的比例）。"""
    a = np.asarray(img_gray, dtype=np.uint8)
    h = w = GRID * PATCH_PX
    if a.shape[0] != h or a.shape[1] != w:
        raise ValueError(f"image must be {h}×{w}, got {a.shape}")
    ink = (a < 128).astype(np.float32)
    blocks = ink.reshape(GRID, PATCH_PX, GRID, PATCH_PX).mean(axis=(1, 3))
    return blocks.reshape(-1)


def to_gray224(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img)
    if a.ndim == 3:
        a = a.mean(axis=2)
    return a.astype(np.uint8)


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def masked_mnn(q_feat: np.ndarray, s_feat: np.ndarray,
               q_ink: np.ndarray, s_ink: np.ndarray) -> list[tuple[float, int, int]]:
    """墨水掩码下的双向互近邻。返回 [(score, q_idx, s_idx)]。"""
    qf, sf = _l2(q_feat), _l2(s_feat)
    M = qf @ sf.T
    q_ok = q_ink >= INK_MIN
    s_ok = s_ink >= INK_MIN
    if not q_ok.any() or not s_ok.any():
        return []
    Mq = np.where(q_ok[:, None] & s_ok[None, :], M, -np.inf)
    q_arg = np.argmax(Mq, axis=1)
    s_arg = np.argmax(Mq, axis=0)
    out = []
    for i in range(GRID * GRID):
        if not q_ok[i]:
            continue
        j = int(q_arg[i])
        if s_ok[j] and int(s_arg[j]) == i:
            out.append((float(M[i, j]), i, j))
    return out


def frozen_sort(pairs: list[tuple[float, int, int]]) -> list[tuple[float, int, int]]:
    return sorted(pairs, key=lambda p: (-p[0], p[1], p[2]))


def region_crop(img_gray: np.ndarray, patch_index: int, side: int = REGION_PATCHES) -> np.ndarray:
    """以 patch 为中心取 side×side patch 区域，越界向图内平移。"""
    g = GRID
    r, c = divmod(int(patch_index), g)
    half = side // 2
    r0 = min(max(r - half, 0), g - side)
    c0 = min(max(c - half, 0), g - side)
    size = side * PATCH_PX
    return img_gray[r0 * PATCH_PX:r0 * PATCH_PX + size, c0 * PATCH_PX:c0 * PATCH_PX + size]


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    a = arr.astype(np.uint8)
    im = Image.fromarray(a, mode="L").convert("RGB") if a.ndim == 2 else Image.fromarray(a, mode="RGB")
    im.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def build_card_v2(
    *,
    query_img: np.ndarray,            # 224×224（灰或三通道）
    support_imgs: Sequence[np.ndarray],
    query_patches: np.ndarray,        # (256, 768)
    support_patches: Sequence[np.ndarray],
    support_id_hint: int | None = None,
    out_px: int = OUT_PX,
    region_patches: int = REGION_PATCHES,
) -> dict | None:
    """返回 {'query_png','support_png','overlay_png','primary_pair','source','q_ink','s_ink'}。"""
    q_gray = to_gray224(query_img)
    s_grays = [to_gray224(s) for s in support_imgs]
    q_ink = patch_ink(q_gray)
    s_inks = [patch_ink(s) for s in s_grays]

    best: tuple[float, int, int, int] | None = None
    source = "none"
    for sid, (s_feat, s_ink) in enumerate(zip(support_patches, s_inks)):
        pairs = masked_mnn(np.asarray(query_patches, np.float32), np.asarray(s_feat, np.float32),
                           q_ink, s_ink)
        if pairs:
            source = "masked_mnn"
            for score, i, j in frozen_sort(pairs)[:TOPK]:
                cand = (score, sid, i, j)
                if best is None or (-cand[0], cand[1], cand[2], cand[3]) < (-best[0], best[1], best[2], best[3]):
                    best = cand
    if best is None:
        # 退化：全部 patch 无墨 → 取整图中心（仍保证有内容）
        source = "degenerate_center"
        sid = int(support_id_hint or 0)
        best = (0.0, sid, 136, 136)      # 中心 patch

    _, sid, qi, si = best
    q_crop = region_crop(q_gray, qi, region_patches)
    s_crop = region_crop(s_grays[sid], si, region_patches)

    q_img = Image.fromarray(q_crop).resize((out_px, out_px), Image.BICUBIC)
    s_img = Image.fromarray(s_crop).resize((out_px, out_px), Image.BICUBIC)
    ov = q_img.copy().convert("RGB")
    d = ImageDraw.Draw(ov)
    h = out_px // 2
    d.line([(h - 2, h), (h + 2, h)], fill=(255, 0, 0), width=1)
    d.line([(h, h - 2), (h, h + 2)], fill=(255, 0, 0), width=1)

    return {
        "query_png": _png_bytes(np.asarray(q_img)),
        "support_png": _png_bytes(np.asarray(s_img)),
        "overlay_png": _png_bytes(np.asarray(ov)),
        "primary_pair": (sid, qi, si),
        "source": source,
        "q_ink": round(float((q_crop < 128).mean()), 4),
        "s_ink": round(float((s_crop < 128).mean()), 4),
    }


def blank_rate(cards: Sequence[dict], thresh: float = 0.01) -> dict:
    n = len(cards)
    both_blank = sum(1 for c in cards if c["q_ink"] < thresh and c["s_ink"] < thresh)
    q_blank = sum(1 for c in cards if c["q_ink"] < thresh)
    s_blank = sum(1 for c in cards if c["s_ink"] < thresh)
    return {
        "n": n,
        "query_blank_rate": round(q_blank / n, 4),
        "support_blank_rate": round(s_blank / n, 4),
        "both_blank_rate": round(both_blank / n, 4),
        "mean_q_ink": round(float(np.mean([c["q_ink"] for c in cards])), 4),
        "mean_s_ink": round(float(np.mean([c["s_ink"] for c in cards])), 4),
        "degenerate_cards": sum(1 for c in cards if c["source"] == "degenerate_center"),
    }
