"""EXP022 Task 1：EXP021 错题分析 4 项 P0 纯 CPU 修正。

P0-1 修正 route_B 上限与 diffuse 占比的分母 bug；
P0-2 在**去重后的唯一图像**上重算图像质量统计（含 P25/P50/P75），区分 seed-level 记录 vs unique images；
P0-3（已在远端 `exp021_case_export.py` 落地）为每行新增 4 个精确折级字段；
P0-4 生成可复核的纯文本视觉审核记录 `visual_review_log.csv`（36 张错判拓片）。
"""

from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

E21 = Path(__file__).resolve().parent.parent / "exp_021_matched_factorial"
PY = sys.executable

# ============================ P0-1 ============================
EA = E21 / "exp021_error_analysis.py"
s = EA.read_text(encoding="utf-8")

OLD = '''        "share_diffuse_other": round(max(0.0, 1 - zero_share - top20_share), 4),'''
NEW = '''        # P0-1：分母必须统一到「全部残余」。top20_share 的分母是「可训练残余」，
        # 先换算成「占全部残余」再与 zero_share（本就以全部残余为分母）相减。
        "top20_share_of_all_residual": round(top20_share * (1 - zero_share), 4),
        "share_diffuse_other": round(
            max(0.0, 1 - zero_share - top20_share * (1 - zero_share)), 4),
        "top20_abs_errors": round(out["confusion_pairs"]["undirected_top20_sum_mean"], 3),'''
if OLD in s:
    s = s.replace(OLD, NEW)
    print("[P0-1a] applied")
else:
    print("[P0-1a] already applied")

OLD2 = '''        "route_B_ceiling_pp": round(top20_share * (1 - zero_share) *
                                    out["error_rate_mean_std"]["mean"] / 9331 * 100, 3)'''
NEW2 = '''        # P0-1：绝对题数 / 总题数（此前误用 error_rate 均值 0.11385，量纲错误）
        "route_B_ceiling_pp": round(out["confusion_pairs"]["undirected_top20_sum_mean"] / 9331 * 100, 3),
        "route_B_ceiling_range_pp_if_only_150_200_separable": [
            round(150 / 9331 * 100, 3), round(200 / 9331 * 100, 3)],'''
if OLD2 in s:
    s = s.replace(OLD2, NEW2)
    print("[P0-1b] applied")
else:
    print("[P0-1b] already applied")
EA.write_text(s, encoding="utf-8")
print("[P0-1] exp021_error_analysis.py patched")

# ============================ P0-2 ============================
QS = E21 / "exp021_quality_stats.py"
s = QS.read_text(encoding="utf-8")

OLD3 = '''    for hits in (1, 2, 3):
        sub = [r for r in rows if int(r["n_seeds_wrong_same_pair"]) == hits]
        if not sub:
            continue
        out["by_seed_hit"][f"hits_{hits}"] = {'''
NEW3 = '''    # P0-2：seed-level 记录数（984）vs 唯一图像数（437）必须分开统计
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
    out["by_seed_hit_unique_images"] = {}
    for hits in (1, 2, 3):
        sub = _uniq([r for r in rows if int(r["n_seeds_wrong_same_pair"]) == hits])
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
        sub = _uniq([r for r in rows if int(r["n_seeds_wrong_same_pair"]) == hits])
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
        out["by_seed_hit"][f"hits_{hits}"] = {'''
if OLD3 in s:
    s = s.replace(OLD3, NEW3)
    print("[P0-2a] applied")
else:
    print("[P0-2a] already applied")

# stats 支持分位数
OLD4 = '''def stats(vals) -> dict:
    a = np.asarray([v for v in vals if v is not None], dtype=float)
    if a.size == 0:
        return {}
    return {"n": int(a.size), "mean": round(float(a.mean()), 3),
            "std": round(float(a.std(ddof=1)), 3) if a.size > 1 else None,
            "median": round(float(np.median(a)), 3),
            "p10": round(float(np.percentile(a, 10)), 3),
            "p90": round(float(np.percentile(a, 90)), 3)}'''
NEW4 = '''def stats(vals, pct: bool = False) -> dict:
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
    return d'''
if OLD4 in s:
    s = s.replace(OLD4, NEW4)
    print("[P0-2b] applied")
else:
    print("[P0-2b] already applied")
QS.write_text(s, encoding="utf-8")
print("[P0-2] exp021_quality_stats.py patched")

# ============================ 重跑 ============================
for script in ("exp021_error_analysis.py", "exp021_quality_stats.py"):
    r = subprocess.run([PY, str(E21 / script)], capture_output=True, text=True, cwd=str(E21))
    print(f"[rerun] {script} -> rc={r.returncode}")
    if r.returncode != 0:
        print(r.stdout[-800:], r.stderr[-800:])
        raise SystemExit(1)

# ============================ P0-4 ============================
SHEET_PAIRS = ["子/巳", "七/甲", "見/視", "寅/廣", "同/用", "寅/矢",
               "新/死", "矢/至", "受/解", "同/自", "斤/河", "叩/如"]
ZERO_GAP_ROWS = {4, 9, 11}          # 寅/廣、受/解、斤/河
HARD_ROWS = {1, 2}
BLUR_ROW = 3
REVIEWER = "internal_team_review (non-paleography-expert)"

rows = list(csv.DictReader(io.open(E21 / "representative_cases.csv", encoding="utf-8-sig")))
by_pair = {}
for r in rows:
    by_pair.setdefault(r["pair_undirected"], []).append(r)

log = []
for i, pair in enumerate(SHEET_PAIRS, 1):
    cand = by_pair.get(pair, [])
    # 复现拼图选择：按 CSV 行序取前 3 个不同 dev_query_pos
    picked, seen = [], set()
    for r in cand:
        p = r["dev_query_pos"]
        if p in seen:
            continue
        seen.add(p)
        picked.append(r)
        if len(picked) == 3:
            break
    for j, r in enumerate(picked, 1):
        if i in HARD_ROWS:
            sep, why = "hard_or_inseparable_homograph", \
                "同一十字/线条构型，仅比例与笔画粗细不同，拓片层面难以区分"
        elif i == BLUR_ROW:
            sep = "hard_or_inseparable_homograph"
            why = ("同为「目 + 跪人」构型；" +
                   ("本样本存在明显灰糊发虚（with_local_blur）" if j == 3
                    else "字形骨架高度相似"))
            if j == 3:
                sep = "hard_or_inseparable_homograph_with_local_blur"
        elif i in ZERO_GAP_ROWS:
            sep, why = "visually_distinct_zero_train_gap", \
                ("字形视觉差异显著（非形近混淆）；该折 true 类训练查询数 = " +
                 r["n_train_true_this_fold"] + "（零训练样本协议缺口）")
        else:
            sep, why = "visually_separable_local_stroke", \
                "输入为干净高对比度黑白线描骨架、无底纹噪声；存在可见局部笔画/部件差异"
        log.append({
            "row_in_contact_sheet": i, "tile_index_in_row": j,
            "class_pair": pair, "image_id": r["image_id"],
            "true_char": r["true_char"], "pred_char": r["pred_char"],
            "outer_fold": r["outer_fold"],
            "n_train_true_this_fold": r["n_train_true_this_fold"],
            "n_train_pred_this_fold": r["n_train_pred_this_fold"],
            "true_class_zero_in_this_fold": r["true_class_zero_in_this_fold"],
            "pred_class_zero_in_this_fold": r["pred_class_zero_in_this_fold"],
            "visual_separability": sep, "rationale": why, "reviewer": REVIEWER,
            "sharpness_lapvar": r["sharpness_lapvar"], "ink_ratio_lt128": r["ink_ratio_lt128"],
            "contrast_std": r["contrast_std"],
        })

with (E21 / "visual_review_log.csv").open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
    w.writeheader()
    w.writerows(log)
print(f"[P0-4] visual_review_log.csv: {len(log)} 行（12 行拼图 × 3 张错判）")

# 汇总回写 error_analysis.json
D = json.loads((E21 / "error_analysis.json").read_text(encoding="utf-8"))
cnt = {}
for r in log:
    cnt[r["visual_separability"]] = cnt.get(r["visual_separability"], 0) + 1
D["visual_review"] = {
    "n_tiles": len(log), "reviewer": REVIEWER,
    "disclaimer": ("该复核为**团队内部非古文字专家**的目视归类，"
                   "严禁表述为「已完成独立古文字专家验证」"),
    "counts_by_separability": cnt,
    "sheet_pairs": SHEET_PAIRS,
    "zero_train_gap_rows": sorted(ZERO_GAP_ROWS),
    "log_file": "visual_review_log.csv",
}
(E21 / "error_analysis.json").write_text(
    json.dumps(D, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

ev = D["evidence_judgement"]
print("\n=== P0-1 校验 ===")
print("  top20_abs_errors:", ev["top20_abs_errors"])
print("  top20_share_of_all_residual:", ev["top20_share_of_all_residual"])
print("  share_diffuse_other:", ev["share_diffuse_other"])
print("  route_B_ceiling_pp:", ev["route_B_ceiling_pp"])
print("  range(150-200):", ev["route_B_ceiling_range_pp_if_only_150_200_separable"])
print("\n=== P0-2 校验 ===")
q = D["representative_image_quality"]
print("  seed-level records:", q["n_seed_level_records"], "| unique images:", q["n_unique_images"])
print("  unique by hits:", q["by_seed_hit_unique_images"])
print("  unique sharpness:", q["unique_image_quality"]["sharpness"])
print("\n=== P0-4 分布 ===", cnt)
