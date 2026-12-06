"""exp_018 路线 A 的纯 CPU 预检：

A. 路由天花板测算（真实 dev OOF 9,331，4 折 X/G/H/L）
B. 证据卡分辨率/区域大小对"墨水信息量"与"单卡耗时"的影响
C. 导出 5 张真实 84×84 卡（Query/Support/Overlay）供人工目检

**口径限制（必须先读）**
    我们**没有** CV-A1 的 118 维分数与 margin（`exp012_predictions.npz` 只存了最终预测标签）。
    但 `eval_exp012.py` 的构造是：候选集 = `C3 Top-5`，CV-A1 只在这 5 个里重排。
    因此 **CV-A1 的 Top-5 集合 ≡ C3 的 Top-5 集合**，两者 Top-5 Recall 相同；
    而 CV-A1 自身的 Top1-Top2 margin 无法复原 → 本轮用 **C3 margin** 作代理并显式标注。
"""

from __future__ import annotations

import json
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

PKG = Path(r"D:\刘圳\第三篇论文\experiments")
E17 = PKG / "exp_017_agent"
OUT = PKG / "exp_018_routed_lora"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PKG))
from exp_017_agent.code import card_builder as cb  # noqa: E402

NPZ = OUT / "c3_oof_predictions.npz"
BUNDLE_TAR = Path(tempfile.gettempdir()) / "e11_1_bundle.tar.gz"
EXTRACT = Path(tempfile.gettempdir()) / "e11_1_audit"


# ---------------------------------------------------------------- A. 天花板
def load_c3() -> dict:
    cand = list(E17.rglob("c3_oof_predictions.npz"))
    p = cand[0] if cand else NPZ
    if not p.exists():
        raise SystemExit(f"c3_oof_predictions.npz not found; looked for {NPZ}")
    d = np.load(p, allow_pickle=True)
    return {k: d[k] for k in d.keys()}


def ceiling(d: dict) -> dict:
    p = d["p"].astype(np.float32)
    y = d["y"].astype(np.int64)
    labels = d["labels"].astype(np.int64)
    fold = np.asarray([str(x) for x in d["fold"]])
    margin = d["margin"].astype(np.float32)
    n = len(y)

    top5_idx = np.argsort(-p, axis=1)[:, :5]
    top5_cls = labels[top5_idx]
    top1_cls = labels[np.argmax(p, axis=1)]
    in_top5 = np.array([y[i] in set(top5_cls[i].tolist()) for i in range(n)])
    acc_top1 = float((top1_cls == y).mean())
    recall5 = float(in_top5.mean())

    rows = []
    for frac in (0.10, 0.15, 0.20, 0.30):
        thr = np.quantile(margin, frac)          # margin 越小越难
        hard = margin <= thr
        easy = ~hard
        easy_acc = float((top1_cls[easy] == y[easy]).mean()) if easy.any() else None
        hard_acc = float((top1_cls[hard] == y[hard]).mean()) if hard.any() else None
        hard_r5 = float(in_top5[hard].mean()) if hard.any() else None
        # 理论上限：难例全部救回（但仍受 Top-5 覆盖限制）
        hard_recoverable = in_top5[hard]
        ceiling_acc = float(((top1_cls[easy] == y[easy]).sum() + hard_recoverable.sum()) / n)
        rows.append({
            "hard_fraction": frac,
            "margin_threshold": round(float(thr), 6),
            "n_hard": int(hard.sum()),
            "easy_top1_acc": round(easy_acc, 4),
            "hard_top1_acc": round(hard_acc, 4),
            "hard_top5_recall": round(hard_r5, 4),
            "hard_recoverable_n": int(hard_recoverable.sum()),
            "ceiling_accuracy_if_all_hard_rescued": round(ceiling_acc, 4),
            "gain_pp": round((ceiling_acc - acc_top1) * 100, 2),
        })

    per_fold = {}
    for f in sorted(set(fold.tolist())):
        m = fold == f
        per_fold[f] = {"n": int(m.sum()),
                       "top1": round(float((top1_cls[m] == y[m]).mean()), 4),
                       "top5_recall": round(float(in_top5[m].mean()), 4)}

    return {
        "n": n,
        "c3_top1_acc": round(acc_top1, 4),
        "c3_top5_recall": round(recall5, 4),
        "cv_a1_top5_recall_equiv": "SAME as C3 (candidates are C3 top-5; CV-A1 only re-ranks them)",
        "per_fold": per_fold,
        "hard_split_by_c3_margin": rows,
        "margin_source": "C3 margin (CV-A1 margin not persisted)",
    }


# ---------------------------------------------------- B. 卡片分辨率/区域大小
def region_ink(img: np.ndarray, patch_index: int, patches_side: int) -> tuple[float, np.ndarray]:
    """取以 patch 为中心的 patches_side×patches_side 区域，返回 (墨水占比, 裁剪数组)。"""
    g = 16
    r, c = divmod(int(patch_index), g)
    half = patches_side // 2
    r0 = max(0, min(g - patches_side, r - half))
    c0 = max(0, min(g - patches_side, c - half))
    px = 14
    top, left = r0 * px, c0 * px
    size = patches_side * px
    crop = img[top:top + size, left:left + size]
    return float((crop < 128).mean()), crop


def resolution_study() -> dict:
    root = EXTRACT / "e11_1_bundle" / "e11_1_bundle"
    if not root.exists():
        EXTRACT.mkdir(parents=True, exist_ok=True)
        with tarfile.open(BUNDLE_TAR, "r:gz") as tf:
            tf.extractall(EXTRACT)
        root = EXTRACT / "e11_1_bundle"
    rows = [json.loads(l) for l in (root / "index.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    patches = np.load(root / "patches_subset.npy", mmap_mode="r")

    def load_img(row: int) -> np.ndarray:
        im = Image.open(root / "images" / f"{row}.png").convert("L").resize((224, 224), Image.BICUBIC)
        a = np.asarray(im, dtype=np.uint8)
        return np.repeat(a[:, :, None], 3, axis=2)

    out_rows = []
    for side_patches in (2, 4, 8, 16):
        for out_px in (84, 168, 224):
            inks, times = [], []
            for rec in rows[:120]:
                q = load_img(rec["row"])
                for cand in rec["cands"][:2]:
                    s_img = load_img(cand["support_rows"][0])
                    # 用该候选在卡里实际用的 patch（从 patches 特征无法直接得 patch 索引，
                    # 这里固定用 query/support 的 128 号 patch 作为代表性中心点）
                    ink, crop = region_ink(q, 128, side_patches)
                    inks.append(ink)
                    t0 = time.perf_counter()
                    im = Image.fromarray(crop).resize((out_px, out_px), Image.BICUBIC)
                    im.tobytes()
                    times.append((time.perf_counter() - t0) * 1000)
            tokens = 0
            grid_side = out_px // 14
            if out_px % 28 == 0:
                tokens = (grid_side * grid_side) // 4
            out_rows.append({
                "region_patches": side_patches,
                "region_px": side_patches * 14,
                "region_area_frac": round((side_patches * 14 / 224) ** 2, 4),
                "output_px": out_px,
                "qwen_tokens_per_image": tokens,
                "mean_ink": round(float(np.mean(inks)), 4),
                "blank_rate": round(float(np.mean(np.array(inks) < 0.01)), 4),
                "resize_ms": round(float(np.mean(times)), 3),
            })
    return {"note": "ink 只取决于**区域大小**，与输出分辨率无关；输出分辨率只改像素密度与 token 数",
            "rows": out_rows}


# ------------------------------------------------------------- C. 导出样卡
def export_cards() -> list[str]:
    root = EXTRACT / "e11_1_bundle" / "e11_1_bundle"
    if not root.exists():
        root = EXTRACT / "e11_1_bundle"
    rows = [json.loads(l) for l in (root / "index.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    patches = np.load(root / "patches_subset.npy", mmap_mode="r")

    def load_img(row: int) -> np.ndarray:
        im = Image.open(root / "images" / f"{row}.png").convert("L").resize((224, 224), Image.BICUBIC)
        a = np.asarray(im, dtype=np.uint8)
        return np.repeat(a[:, :, None], 3, axis=2)

    d = OUT / "cards_84"
    d.mkdir(parents=True, exist_ok=True)
    saved = []
    for rec in rows[:5]:
        q = load_img(rec["row"])
        qp = np.asarray(patches[rec["row_mapped"]], dtype=np.float32)
        for ci, cand in enumerate(rec["cands"][:1]):
            sup = [load_img(r) for r in cand["support_rows"][:1]]
            sp = [np.asarray(patches[r], dtype=np.float32) for r in cand["support_mapped"][:1]]
            render = cb.build_card(query_id=rec["qid"], candidate=cand["class"],
                                   evidence_id="E" + f"{rec['qid']:08d}{ci:02d}".ljust(32, "0"),
                                   query_img=q, support_imgs=sup, query_patches=qp,
                                   support_patches=sp, scores={"a1_score": cand["prob"]},
                                   feature_version="f", tool_version="t")
            if render is None:
                continue
            for tag, blob in (("query", render.query_png), ("support", render.support_png),
                              ("overlay", render.overlay_png)):
                p = d / f"q{rec['qid']}_c{ci}_{tag}.png"
                p.write_bytes(blob)
                saved.append(str(p))
    return saved


def main() -> int:
    d = load_c3()
    A = ceiling(d)
    B = resolution_study()
    C = export_cards()

    (OUT / "routeA_ceiling.json").write_text(json.dumps(A, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "resolution_study.json").write_text(json.dumps(B, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = ["# exp_018 路线 A —— 纯 CPU 预检（天花板 + 分辨率）", "",
             "## A. 路由天花板（真实 dev OOF，n=9331）", "",
             f"- C3 Top-1 = **{A['c3_top1_acc']}**；C3 Top-5 Recall = **{A['c3_top5_recall']}**",
             f"- CV-A1 Top-5 Recall：**与 C3 相同**（候选集就是 C3 Top-5，CV-A1 只重排）",
             f"- margin 来源：{A['margin_source']}", "",
             "| 难例比例 | margin 阈值 | 难例 n | 简单集 Top-1 | 难例集 Top-1 | 难例 Top-5 Recall | 难例可救回 n | 理论上限 acc | 增益 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in A["hard_split_by_c3_margin"]:
        lines.append(f"| {int(r['hard_fraction']*100)}% | {r['margin_threshold']} | {r['n_hard']} | "
                     f"{r['easy_top1_acc']} | {r['hard_top1_acc']} | {r['hard_top5_recall']} | "
                     f"{r['hard_recoverable_n']} | **{r['ceiling_accuracy_if_all_hard_rescued']}** | "
                     f"+{r['gain_pp']} pp |")
    lines += ["", "## B. 卡片区域/分辨率（关键：墨水只取决于**区域大小**）", "",
              "| 区域 | 占图面积 | 输出 | token/图 | 平均墨水 | 空白率 | 缩放耗时 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r in B["rows"]:
        lines.append(f"| {r['region_patches']}×{r['region_patches']} patch ({r['region_px']}px) | "
                     f"{r['region_area_frac']} | {r['output_px']}px | {r['qwen_tokens_per_image']} | "
                     f"{r['mean_ink']} | {r['blank_rate']} | {r['resize_ms']} ms |")
    lines += ["", f"> 导出样卡 {len(C)} 张 → `{OUT/'cards_84'}`"]
    (OUT / "PRECHECK_CPU.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
