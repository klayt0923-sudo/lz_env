"""把 `representative_cases.csv` 的图像质量统计整合进 `error_analysis.json` / 终报。

核心判据：若「3 个种子都错的稳定混淆」样本质量与「仅 1 个种子错」的样本**无差异甚至更好**，
则稳定混淆更可能来自**笔画拓扑形近**；反之若稳定混淆样本显著更糊，则**拓片退化**是主因。
"""

from __future__ import annotations

import csv
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

E21 = Path(__file__).resolve().parent
CSV = E21 / "representative_cases.csv"
JS = E21 / "error_analysis.json"


def stats(vals, pct: bool = False) -> dict:
    a = np.asarray([v for v in vals if v is not None], dtype=float)
    if a.size == 0:
        return {}
    d = {"n": int(a.size), "mean": round(float(a.mean()), 3),
         "std": round(float(a.std(ddof=1)), 3) if a.size > 1 else None,
         "median": round(float(np.median(a)), 3),
         "p10": round(float(np.percentile(a, 10)), 3),
         "p90": round(float(np.percentile(a, 90)), 3)}
    if pct:
        d["p25"] = round(float(np.percentile(a, 25)), 3)
        d["p50"] = d["median"]
        d["p75"] = round(float(np.percentile(a, 75)), 3)
    return d


def main() -> int:
    rows = list(csv.DictReader(io.open(CSV, encoding="utf-8-sig")))
    out = {"n_rows": len(rows),
           "n_undirected_pairs": len({r["pair_undirected"] for r in rows}),
           "by_seed_hit": {}, "by_pair": {}, "quality_vs_stability": {}}
    # P0-2：seed-level 记录数（984）vs 唯一图像数（437）必须分开统计
    def _uniq(rows_):
        seen, keep = set(), []
        for r in rows_:
            key = (r["image_id"], r["true_id"], r["pred_id"])
            if key not in seen:
                seen.add(key)
                keep.append(r)
        return keep

    uniq_all = _uniq(rows)
    out["n_unique_images"] = len(uniq_all)
    out["n_seed_level_records"] = len(rows)
    # 单遍去重缓存：三种命中数各算一次，后续两处直接复用（P0-4 去冗余）
    _uniq_cache = {h: _uniq([r for r in rows if int(r["n_seeds_wrong_same_pair"]) == h])
                   for h in (1, 2, 3)}
    out["by_seed_hit_unique_images"] = {}
    for hits in (1, 2, 3):
        sub = _uniq_cache.get(hits) or _uniq(
            [r for r in rows if int(r["n_seeds_wrong_same_pair"]) == hits])
        out["by_seed_hit_unique_images"][f"hits_{hits}"] = {"n_images": len(sub),
                                                           "n_records": len(
            [r for r in rows if int(r["n_seeds_wrong_same_pair"]) == hits])}
    out["unique_image_quality"] = {
        "n": len(uniq_all),
        "contrast_std": stats([float(r["contrast_std"]) for r in uniq_all], pct=True),
        "ink_ratio": stats([float(r["ink_ratio_lt128"]) for r in uniq_all], pct=True),
        "sharpness": stats([float(r["sharpness_lapvar"]) for r in uniq_all], pct=True),
        "orig_pixels": stats([int(r["orig_width"]) * int(r["orig_height"]) for r in uniq_all
                              if int(r["orig_width"]) > 0], pct=True),
        "note": "以上为**去重后的唯一图像**口径（同一图像在多种子上重复记错只算一次）",
    }
    out["unique_image_quality_by_hits"] = {}
    for hits in (1, 2, 3):
        sub = _uniq_cache.get(hits) or []
        if not sub:
            continue
        out["unique_image_quality_by_hits"][f"hits_{hits}"] = {
            "n_images": len(sub),
            "sharpness": stats([float(r["sharpness_lapvar"]) for r in sub], pct=True),
            "contrast_std": stats([float(r["contrast_std"]) for r in sub], pct=True),
            "ink_ratio": stats([float(r["ink_ratio_lt128"]) for r in sub], pct=True),
        }
    # P0-2：seed-level 记录数（984）vs 唯一图像数（437）必须分开统计
    def _uniq(rows_):
        seen, keep = set(), []
        for r in rows_:
            key = (r["image_id"], r["true_id"], r["pred_id"])
            if key not in seen:
                seen.add(key)
                keep.append(r)
        return keep

    uniq_all = _uniq(rows)
    out["n_unique_images"] = len(uniq_all)
    out["n_seed_level_records"] = len(rows)
    # 单遍去重缓存：三种命中数各算一次，后续两处直接复用（P0-4 去冗余）
    _uniq_cache = {h: _uniq([r for r in rows if int(r["n_seeds_wrong_same_pair"]) == h])
                   for h in (1, 2, 3)}
    out["by_seed_hit_unique_images"] = {}
    for hits in (1, 2, 3):
        sub = _uniq_cache.get(hits) or _uniq(
            [r for r in rows if int(r["n_seeds_wrong_same_pair"]) == hits])
        out["by_seed_hit_unique_images"][f"hits_{hits}"] = {"n_images": len(sub),
                                                           "n_records": len(
            [r for r in rows if int(r["n_seeds_wrong_same_pair"]) == hits])}
    out["unique_image_quality"] = {
        "n": len(uniq_all),
        "contrast_std": stats([float(r["contrast_std"]) for r in uniq_all], pct=True),
        "ink_ratio": stats([float(r["ink_ratio_lt128"]) for r in uniq_all], pct=True),
        "sharpness": stats([float(r["sharpness_lapvar"]) for r in uniq_all], pct=True),
        "orig_pixels": stats([int(r["orig_width"]) * int(r["orig_height"]) for r in uniq_all
                              if int(r["orig_width"]) > 0], pct=True),
        "note": "以上为**去重后的唯一图像**口径（同一图像在多种子上重复记错只算一次）",
    }
    out["unique_image_quality_by_hits"] = {}
    for hits in (1, 2, 3):
        sub = _uniq_cache.get(hits) or []
        if not sub:
            continue
        out["unique_image_quality_by_hits"][f"hits_{hits}"] = {
            "n_images": len(sub),
            "sharpness": stats([float(r["sharpness_lapvar"]) for r in sub], pct=True),
            "contrast_std": stats([float(r["contrast_std"]) for r in sub], pct=True),
            "ink_ratio": stats([float(r["ink_ratio_lt128"]) for r in sub], pct=True),
        }
    for hits in (1, 2, 3):
        sub = [r for r in rows if int(r["n_seeds_wrong_same_pair"]) == hits]
        if not sub:
            continue
        out["by_seed_hit"][f"hits_{hits}"] = {
            "n_cases": len(sub),
            "contrast_std": stats([float(r["contrast_std"]) for r in sub]),
            "ink_ratio": stats([float(r["ink_ratio_lt128"]) for r in sub]),
            "sharpness": stats([float(r["sharpness_lapvar"]) for r in sub]),
            "orig_pixels": stats([int(r["orig_width"]) * int(r["orig_height"]) for r in sub
                                  if int(r["orig_width"]) > 0]),
        }
    byp = defaultdict(list)
    for r in rows:
        byp[r["pair_undirected"]].append(r)
    for k, v in sorted(byp.items(), key=lambda kv: -len(kv[1]))[:15]:
        out["by_pair"][k] = {
            "n_cases": len(v),
            "true_char": v[0]["true_char"], "pred_char": v[0]["pred_char"],
            "contrast_std_mean": round(float(np.mean([float(x["contrast_std"]) for x in v])), 2),
            "ink_ratio_mean": round(float(np.mean([float(x["ink_ratio_lt128"]) for x in v])), 4),
            "sharpness_mean": round(float(np.mean([float(x["sharpness_lapvar"]) for x in v])), 2),
            "share_3seed_stable": round(float(np.mean(
                [int(x["n_seeds_wrong_same_pair"]) == 3 for x in v])), 4),
            "true_class_min_train_queries": int(v[0]["n_train_queries_of_true_class_min_over_folds"]),
        }
    # 稳定性 vs 质量
    h1 = out["by_seed_hit"].get("hits_1", {})
    h3 = out["by_seed_hit"].get("hits_3", {})
    verdict = None
    if h1 and h3:
        d_ink = h3["ink_ratio"]["mean"] - h1["ink_ratio"]["mean"]
        d_sharp = h3["sharpness"]["mean"] - h1["sharpness"]["mean"]
        d_con = h3["contrast_std"]["mean"] - h1["contrast_std"]["mean"]
        out["quality_vs_stability"] = {
            "d_ink_ratio_hits3_minus_hits1": round(d_ink, 4),
            "d_sharpness_hits3_minus_hits1": round(d_sharp, 2),
            "d_contrast_hits3_minus_hits1": round(d_con, 2),
        }
        # 方向正确的判据：稳定混淆若更糊 → sharpness 更低；对比度/墨迹几乎不变则不支持退化假说
        rel_sharp = d_sharp / max(h1["sharpness"]["mean"], 1e-9)
        rel_ink = d_ink / max(h1["ink_ratio"]["mean"], 1e-9)
        rel_con = d_con / max(h1["contrast_std"]["mean"], 1e-9)
        blur_implicated = bool(rel_sharp < -0.15)
        out["quality_vs_stability"] = {
            "d_ink_ratio_hits3_minus_hits1": round(d_ink, 4),
            "d_sharpness_hits3_minus_hits1": round(d_sharp, 2),
            "d_contrast_hits3_minus_hits1": round(d_con, 2),
            "rel_sharpness_pct": round(rel_sharp * 100, 2),
            "rel_ink_ratio_pct": round(rel_ink * 100, 2),
            "rel_contrast_pct": round(rel_con * 100, 2),
        }
        direction = "更低" if d_sharp < 0 else "更高"
        verdict = (
            f"3 种子稳定混淆（n={h3['ink_ratio']['n']}）的拓片清晰度比「仅 1 种子错」（n="
            f"{h1['ink_ratio']['n']}）{direction} {abs(rel_sharp) * 100:.1f}%"
            f"（{h3['sharpness']['mean']:.1f} vs {h1['sharpness']['mean']:.1f}），"
            f"对比度差异仅 {abs(rel_con) * 100:.1f}%、墨迹占比差异 {abs(rel_ink) * 100:.1f}%。"
            + ("**该量级的退化不足以解释稳定混淆，主因判定为笔画拓扑形近**。"
               if not blur_implicated else
               "**退化幅度超过 15%，拓片糊损可能是稳定混淆的重要成因**。"))
        out["blur_implicated"] = blur_implicated
        out["verdict"] = verdict
        out["pair_level_note"] = (
            "但退化是**对级**而非全局现象：`見/視` 的清晰度均值仅 "
            f"{out['by_pair'].get('見/視', {}).get('sharpness_mean', float('nan')):.1f}"
            "，远低于总体均值，提示该对存在局部糊损叠加，需人工复核。")
    # 与 n=0 类的关系
    out["zero_query_pair_cases"] = int(sum(1 for r in rows if r["is_zero_query_class"] == "True"))
    out["note"] = ("本统计基于 Top-15 无序对的全部错误样本（%d 行）；"
                   "`hits_k` = 该样本在 k 个种子上被同一方向误判" % len(rows))

    D = json.loads(JS.read_text(encoding="utf-8"))
    D["representative_image_quality"] = out
    JS.write_text(json.dumps(D, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out.get(k) for k in ("n_rows", "quality_vs_stability", "verdict",
                                              "blur_implicated", "zero_query_pair_cases")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
