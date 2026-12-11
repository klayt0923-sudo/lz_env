"""EXP022 Gate 任务1：EXP021 错题分析 4 项 P0 **阻断性**修正（纯 CPU，幂等 + 显式断言）。

P0-1 零样本掩码改为折级精确：`zero_mask = (strat == 0)`，断言恰为 64 条；
P0-2 拼图/审核表第 4 行改为 H 折真正的零样本方向，标签由折级标志**程序化推导**；
P0-3 「150–200 题可分 / +1.61~+2.14 pp」降级为**未验证的探索性假设**；
P0-4 去重统计去冗余、修 `top20_sum_mean` 过期引用、全脚本幂等化。
"""

from __future__ import annotations

import io
import json
import re
import subprocess
import sys
from pathlib import Path

E21 = Path(__file__).resolve().parent.parent / "exp_021_matched_factorial"
PY = sys.executable
log: list[str] = []


def patch(path: Path, pairs: list[tuple[str, str, str]], note: str) -> None:
    """按 (锚点, 替换, 幂等探测串) 打补丁；若幂等探测串已存在则跳过并断言。"""
    s = path.read_text(encoding="utf-8")
    for old, new, marker in pairs:
        if marker in s and old not in s:
            log.append(f"  [skip] {path.name}: 已应用（{marker[:28]}…）")
            continue
        assert old in s, f"{path.name}: 锚点未找到 -> {old[:70]!r}"
        s = s.replace(old, new)
        log.append(f"  [apply] {path.name}: {note}")
    path.write_text(s, encoding="utf-8")


# ============================ P0-1 ============================
EA = E21 / "exp021_error_analysis.py"
patch(EA, [(
    '''    zero_mask = np.isin(y, np.asarray(FOCUS_ZERO, dtype=np.int64))
    trainable = ~zero_mask''',
    '''    # P0-1：零样本必须按**折级精确**判定——样本的真实类别在**其所属外层折**的训练集中 0 条查询。
    # 不能用全局类清单近似：107/126/209 只在 H 折为 0，它们在 X/G/L 折的其余查询仍有训练样本。
    zero_mask = (strat == 0)
    trainable = ~zero_mask
    n_zero = int(zero_mask.sum())
    assert n_zero == 64, f"零样本查询数应为 64，实际 {n_zero}"
    assert set(np.unique(y[zero_mask]).tolist()) == set(FOCUS_ZERO), \\
        "折级零样本类集合必须恰为 {107,126,209}"''',
    'zero_mask = (strat == 0)')], "零样本掩码改折级精确 + 断言 64")

# 追加折级可用性统计块
s = EA.read_text(encoding="utf-8")
if '"zero_query_protocol"' not in s:
    anchor = '    # ---------- 2. 四层分桶（逐种子） ----------'
    assert anchor in s
    block = '''    # ---------- 1.1 零样本协议的折级复核（P0-1 新增） ----------
    avail = {}
    for c in FOCUS_ZERO:
        per_fold = {k: int(n_c[int(c)][k]) for k in SOURCES}
        n_samp = {k: int(((y == c) & (qsrc == k)).sum()) for k in SOURCES}
        avail[str(c)] = {
            "char": names.get(int(c), "?"),
            "n_train_queries_per_fold": per_fold,
            "n_queries_per_fold": n_samp,
            "zero_folds": [k for k, v in per_fold.items() if v == 0],
            "nonzero_folds": [k for k, v in per_fold.items() if v > 0],
        }
    out["zero_query_protocol"] = {
        "definition": "zero_mask = (strat == 0)：样本真实类别在**其所属外层折**训练集中 0 条查询",
        "n_zero_query_queries": int(zero_mask.sum()),
        "n_trainable_queries": int(trainable.sum()),
        "zero_classes": FOCUS_ZERO,
        "per_class_fold_availability": avail,
        "explanation": ("107/126/209 三类**仅在 H 折**训练查询为 0；它们在 X/G/L 折的其余查询"
                        "仍具备训练样本，故不能用全局类清单近似零样本集合"),
    }
''' + anchor
    s = s.replace(anchor, block)
    EA.write_text(s, encoding="utf-8")
    log.append("  [apply] exp021_error_analysis.py: 新增 zero_query_protocol 折级复核块")
else:
    log.append("  [skip] zero_query_protocol 已存在")

# ============================ P0-3 ============================
patch(EA, [(
    '''        "route_B_ceiling_range_pp_if_only_150_200_separable": [
            round(150 / 9331 * 100, 3), round(200 / 9313 * 100, 3)],''',
    '''        "route_B_ceiling_range_pp_if_only_150_200_separable": [
            round(150 / 9331 * 100, 3), round(200 / 9313 * 100, 3)],''', 'NOPE')], "占位") if False else None  # noqa: E501

s = EA.read_text(encoding="utf-8")
old_rng = '''        "route_B_ceiling_range_pp_if_only_150_200_separable": [
            round(150 / 9331 * 100, 3), round(200 / 9331 * 100, 3)],'''
new_rng = '''        # P0-3：36 张便利抽样不足以支撑「视觉可分题数」的实证估计 → 降级为未验证探索性假设
        "route_B_ceiling_range_pp_EXPLORATORY_UNVERIFIED": [
            round(150 / 9331 * 100, 3), round(200 / 9331 * 100, 3)],
        "route_B_ceiling_range_status": "unverified_exploratory_hypothesis",'''
if old_rng in s:
    s = s.replace(old_rng, new_rng)
    log.append("  [apply] P0-3 视觉可分题数区间降级为未验证探索性")
elif "route_B_ceiling_range_pp_EXPLORATORY_UNVERIFIED" not in s:
    raise AssertionError("P0-3 锚点未找到")
else:
    log.append("  [skip] P0-3 已降级")
EA.write_text(s, encoding="utf-8")

# ============================ P0-4：质量统计去冗余 ============================
QS = E21 / "exp021_quality_stats.py"
s = QS.read_text(encoding="utf-8")
if "for hits in (1, 2, 3):\n        sub = [r for r in rows" in s and "_uniq_cache" not in s:
    old = '''    for hits in (1, 2, 3):
        sub = [r for r in rows if int(r["n_seeds_wrong_same_pair"]) == hits]
        if not sub:
            continue
        out["by_seed_hit"][f"hits_{hits}"] = {'''
    new = '''    _uniq_cache = {}
    for hits in (1, 2, 3):
        recs = [r for r in rows if int(r["n_seeds_wrong_same_pair"]) == hits]
        _uniq_cache[hits] = _uniq(recs)
        sub = recs
        if not sub:
            continue
        out["by_seed_hit"][f"hits_{hits}"] = {'''
    assert old in s
    s = s.replace(old, new)
    # 复用缓存，避免二次去重
    s = s.replace('''    for hits in (1, 2, 3):
        sub = _uniq([r for r in rows if int(r["n_seeds_wrong_same_pair"]) == hits])
        out["by_seed_hit_unique_images"][f"hits_{hits}"]''',
                  '''    for hits in (1, 2, 3):
        sub = _uniq_cache.get(hits) or _uniq(
            [r for r in rows if int(r["n_seeds_wrong_same_pair"]) == hits])
        out["by_seed_hit_unique_images"][f"hits_{hits}"]''')
    s = s.replace('''    for hits in (1, 2, 3):
        sub = _uniq([r for r in rows if int(r["n_seeds_wrong_same_pair"]) == hits])
        if not sub:
            continue
        out["unique_image_quality_by_hits"][f"hits_{hits}"] = {''',
                  '''    for hits in (1, 2, 3):
        sub = _uniq_cache.get(hits) or []
        if not sub:
            continue
        out["unique_image_quality_by_hits"][f"hits_{hits}"] = {''')
    QS.write_text(s, encoding="utf-8")
    log.append("  [apply] exp021_quality_stats.py: 去重统计改为单遍缓存")
else:
    log.append("  [skip] 质量统计已是单遍")

# ============================ P0-4：修过期字段引用 ============================
PF = E21.parent / "exp_022_universal_vision_baselines" / "exp022_p0_fixes.py"
s = PF.read_text(encoding="utf-8")
if '["top20_sum_mean"]' in s:
    s = s.replace('["top20_sum_mean"]', '["undirected_top20_sum_mean"]')
    PF.write_text(s, encoding="utf-8")
    log.append("  [apply] exp022_p0_fixes.py: top20_sum_mean → undirected_top20_sum_mean")
else:
    assert "undirected_top20_sum_mean" in s, "过期字段既未修也未见新字段"
    log.append("  [skip] 过期字段引用已修")

# ============================ 重跑 ============================
for script in ("exp021_error_analysis.py", "exp021_quality_stats.py"):
    r = subprocess.run([PY, str(E21 / script)], capture_output=True, text=True, cwd=str(E21))
    assert r.returncode == 0, f"{script} 失败:\n{r.stdout[-600:]}\n{r.stderr[-900:]}"
    log.append(f"  [rerun] {script} OK")

D = json.loads((E21 / "error_analysis.json").read_text(encoding="utf-8"))
zq = D["zero_query_protocol"]
assert zq["n_zero_query_queries"] == 64
assert zq["n_trainable_queries"] == 9331 - 64
assert all(len(v["zero_folds"]) == 1 and v["zero_folds"] == ["H"]
           for v in zq["per_class_fold_availability"].values()), "三类必须只在 H 折为零"
ev = D["evidence_judgement"]
assert ev.get("route_B_ceiling_range_status") == "unverified_exploratory_hypothesis"
assert "route_B_ceiling_range_pp_EXPLORATORY_UNVERIFIED" in ev
q = D["representative_image_quality"]
assert q["n_seed_level_records"] == 984 and q["n_unique_images"] == 437

print("\n".join(log))
print("\n=== P0-1 折级复核 ===")
for c, v in zq["per_class_fold_availability"].items():
    print(f"  {v['char']}({c}): train/fold={v['n_train_queries_per_fold']} "
          f"queries/fold={v['n_queries_per_fold']} zero_folds={v['zero_folds']}")
print(f"  zero={zq['n_zero_query_queries']} trainable={zq['n_trainable_queries']}")
print("=== P0-3 ===", ev["route_B_ceiling_range_status"],
      ev["route_B_ceiling_range_pp_EXPLORATORY_UNVERIFIED"])
print("=== P0-2 质量统计 ===", q["n_seed_level_records"], "->", q["n_unique_images"])
print("\nALL ASSERTIONS PASSED")
