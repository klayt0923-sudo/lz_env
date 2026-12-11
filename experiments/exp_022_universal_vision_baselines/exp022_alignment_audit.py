"""EXP022 ⑥ SPEC v1.2 ↔ Config ↔ Dry-Run 三方逐位对齐核对（**真实 Markdown 表格解析**）+ 纯 CPU 复跑。

v1.2 起废除「`"554" in spec` / `"12.84" in spec`」这类字符串包含检查，改为：
1. 解析 SPEC §3.3 预算表的**每一行**，逐行断言 `内层 + 外层 + 推理 = 合计` 与 `小时 = runs × 单次 / 60`；
2. 逐臂逐列与 `exp022_batch1_config.json` / `exp022_batch1_dryrun_manifest.json` 对账；
3. 列加总精确等于 `504 / 48 / 2 / 554` 与 `12.84 h`（并显式断言 SPEC 内不再出现 `553` / `12.92`）；
4. 解析 §3.6 Option B `E3-SupCon` 独立预算表，断言其自身算术自洽且**未与旧增强/Batch 1 混合**；
5. ③⑨ 与 P0/P1 整改项的静态接线断言（AST 级）。
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
SPEC = HERE / "EXP022_UNIVERSAL_BASELINES_SPEC_v1.2.md"
CFG = HERE / "exp022_batch1_config.json"
DRY = HERE / "exp022_batch1_dryrun_manifest.json"
OUT = HERE / "exp022_alignment_audit.json"


def _clean(cell: str) -> str:
    """去掉 Markdown 强调/行内代码/全角标点装饰。"""
    s = cell.strip().replace("**", "").replace("`", "")
    return s.strip()


def _num(cell: str):
    s = _clean(cell).replace(",", "")
    if s in ("—", "-", "–", ""):
        return None
    return float(s) if "." in s else int(s)


def parse_budget_table(spec_text: str, marker: str) -> dict:
    """解析 marker 之后的第一张 Markdown 预算表（表头必须含「内层 runs」）。"""
    if marker not in spec_text:
        raise AssertionError(f"SPEC 缺少表格锚点：{marker}")
    block = spec_text.split(marker, 1)[1]
    lines = block.splitlines()
    hdr = None
    for k, ln in enumerate(lines):
        if ln.strip().startswith("|") and "内层 runs" in ln and "合计 runs" in ln:
            hdr = k
            break
    if hdr is None:
        raise AssertionError(f"{marker} 之后未找到预算表表头")
    header = [_clean(c) for c in lines[hdr].strip().strip("|").split("|")]
    rows, total = [], None
    for ln in lines[hdr + 1:]:
        if not ln.strip().startswith("|"):
            if rows or total is not None:
                break                               # 表格结束（遇到非表格行）
            continue
        cells = [_clean(c) for c in ln.strip().strip("|").split("|")]
        if len(cells) != len(header):
            break                                   # 列数不符 → 表格结束
        if all(set(c) <= set("-: ") or c == "" for c in cells):
            continue                                # 对齐行
        rec = {"cells": cells}
        rec["arm_key"] = (re.findall(r"([A-Za-z0-9_]+@[A-Za-z0-9_]+)", cells[1])
                          or re.findall(r"([a-z0-9_]{6,})", cells[1]) or [None])[0]
        nums = [_num(c) for c in cells[2:]]
        rec.update({"inner": nums[0], "outer": nums[1], "inference": nums[2],
                    "total": nums[3], "per_min": nums[4], "hours": nums[5],
                    "is_total": cells[0] in ("—", "-", "–") or "合计" in cells[1]})
        if rec["is_total"]:
            total = rec
        else:
            rows.append(rec)
    return {"marker": marker, "header": header, "rows": rows, "total": total}


def parse_totals_table(spec_text: str, marker: str) -> dict:
    """解析 §3.5 总预算汇总表（`| 批次 | runs | 小时 |`）。"""
    if marker not in spec_text:
        raise AssertionError(f"SPEC 缺少表格锚点：{marker}")
    block = spec_text.split(marker, 1)[1]
    lines = block.splitlines()
    hdr = None
    for k, ln in enumerate(lines):
        if ln.strip().startswith("|") and "runs" in ln and "小时" in ln and "批次" in ln:
            hdr = k
            break
    if hdr is None:
        raise AssertionError(f"{marker} 之后未找到总表表头")
    rows = []
    for ln in lines[hdr + 1:]:
        if not ln.strip().startswith("|"):
            if rows:
                break
            continue
        cells = [_clean(c) for c in ln.strip().strip("|").split("|")]
        if len(cells) != 3:
            break
        if all(set(c) <= set("-: ") or c == "" for c in cells):
            continue
        rows.append({"label": cells[0], "runs": _num(cells[1]), "hours": _num(cells[2])})
    return {"marker": marker, "rows": rows}


def audit_table(tab: dict, per_min_of, load_arm_counts: dict | None, tol_h: float = 6e-3,
                tol_sum: float = 0.01) -> dict:
    """逐行算术 + 逐臂对账 + 列加总；返回 {checks, detail, sums}。"""
    checks, detail = {}, []
    sums = {"inner": 0, "outer": 0, "inference": 0, "total": 0, "hours": 0.0}
    for r in tab["rows"]:
        key = r["arm_key"]
        row_sum_ok = (r["inner"] + r["outer"] + r["inference"]) == r["total"]
        per = per_min_of(key, r)
        hours_ok = (per is None) or abs(r["hours"] - r["total"] * per / 60.0) <= tol_h
        detail.append({"arm_key": key, "inner": r["inner"], "outer": r["outer"],
                       "inference": r["inference"], "total": r["total"],
                       "per_min": per, "hours": r["hours"],
                       "row_sum_ok": row_sum_ok, "hours_formula_ok": hours_ok,
                       "expect_hours": (None if per is None
                                        else round(r["total"] * per / 60.0, 4))})
        checks[f"row_sum::{key}"] = row_sum_ok
        checks[f"hours_formula::{key}"] = hours_ok
        sums["inner"] += r["inner"]
        sums["outer"] += r["outer"]
        sums["inference"] += r["inference"]
        sums["total"] += r["total"]
        sums["hours"] += r["hours"]
        if load_arm_counts is not None and key in load_arm_counts:
            cfg_n = load_arm_counts[key]
            checks[f"config_counts::{key}"] = (
                cfg_n["inner"] == r["inner"] and cfg_n["outer"] == r["outer"]
                and cfg_n["inference"] == r["inference"])
            detail[-1]["config_counts"] = cfg_n
    tot = tab["total"]
    if tot is not None:
        checks["total_row_matches_column_sums"] = (
            abs(tot["inner"] - sums["inner"]) < 1e-9 and abs(tot["outer"] - sums["outer"]) < 1e-9
            and abs(tot["inference"] - sums["inference"]) < 1e-9
            and abs(tot["total"] - sums["total"]) < 1e-9)
        checks["total_hours_matches_row_sums"] = abs(tot["hours"] - sums["hours"]) <= tol_sum
    return {"checks": checks, "rows": detail, "sums": sums,
            "total_row": (None if tot is None else
                          {k: tot[k] for k in ("inner", "outer", "inference", "total", "hours")}),
            "verdict": "PASS" if all(checks.values()) else "FAIL"}


def main() -> int:
    # 1) 重跑 gen-config / dry-run，确保无旧残留
    r = subprocess.run([PY, str(HERE / "exp022_runner.py"), "--gen-config"],
                       capture_output=True, text=True, cwd=str(HERE))
    assert r.returncode == 0, r.stderr[-500:]
    r = subprocess.run([PY, str(HERE / "exp022_runner.py"), "--dry-run"],
                       capture_output=True, text=True, cwd=str(HERE))
    assert r.returncode == 0, r.stderr[-800:]
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    dry = json.loads(DRY.read_text(encoding="utf-8"))
    spec = SPEC.read_text(encoding="utf-8")
    runner_src = (HERE / "exp022_runner.py").read_text(encoding="utf-8")
    proto = cfg["protocol"]

    # 1.5) 静态接线审计（AST 级，避免字符串锚点误判）
    import ast
    tree = ast.parse(runner_src)
    fdefs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}

    def _seg(name: str) -> str:
        return ast.get_source_segment(runner_src, fdefs[name]) or ""

    def _sig(name: str) -> str:
        return ast.unparse(fdefs[name].args)

    augment_in = [n for n in fdefs if "PA.to_model_input(" in _seg(n)]
    legacy_augment_in_prod = "S1.augment(" in runner_src
    from collections import defaultdict
    grp = defaultdict(list)
    for r in cfg["runs"]:
        if r["stage"] != "inner":
            continue
        key = (r["arm"], r["init"], int(r["seed"]), r["outer_fold"],
               json.dumps(r["hyperparams"], sort_keys=True))
        grp[key].append(int(r["inner_round"]))
    inner_rounds_ok = bool(grp) and all(sorted(v) == [0, 1, 2] for v in grp.values())
    outer_fixed = all(r["max_epochs"] == 8 and r["hyperparams"] == {"from_inner_selection": True}
                      for r in cfg["runs"] if r["stage"] == "outer")
    # P0-1：stage_run 内 set_global_seed 必须出现在 build_backbone 之前
    stage_seg = _seg("stage_run")
    seed_pos = stage_seg.find("set_global_seed(")
    build_pos = stage_seg.find("build_backbone(")
    seed_before_build = 0 <= seed_pos < build_pos

    # 2) 逐路径运行次数（与 config 对账）
    by_arm_stage = Counter((x["arm"], x["init"], x["stage"]) for x in cfg["runs"])
    per_path = {}
    for arm, init in [(b["arm"], b["init"]) for b in cfg["batch1"]]:
        key = f"{arm}@{init}"
        inner = sum(v for (a, i, st), v in by_arm_stage.items()
                    if a == arm and i == init and st == "inner")
        outer = sum(v for (a, i, st), v in by_arm_stage.items()
                    if a == arm and i == init and st == "outer")
        inf = sum(v for (a, i, st), v in by_arm_stage.items()
                  if a == arm and i == init and st == "inference")
        per_path[key] = {"inner_runs": inner, "outer_runs": outer,
                         "inference_runs": inf, "total": inner + outer + inf,
                         "hyper_grid": cfg["arms"][arm]["hyper"],
                         "per_run_minutes": __import__("exp022_runner").PER_MIN[arm],
                         "hours": round((inner + outer + inf)
                                        * __import__("exp022_runner").PER_MIN[arm] / 60, 3)}

    # 3) SPEC §3.3 / §3.6 表格解析 + 逐行断言
    tab1 = parse_budget_table(spec, "<!-- TABLE:batch1_budget -->")
    tab2 = parse_budget_table(spec, "<!-- TABLE:optionb_e3supcon -->")
    tab_b2 = parse_budget_table(spec, "<!-- TABLE:batch2_budget -->")
    tab_tot = parse_totals_table(spec, "<!-- TABLE:totals -->")
    RR = __import__("exp022_runner")
    optionb_per_min = {"e3_supcon_matched": 2.233}
    batch2_per_min = {"dinov2_standard_lora_ce": 1.79, "dinov2_standard_lora_bs": 1.79,
                      "dinov2_fullft_exp001c": 3.58, "clip_sft": 3.58,
                      "convnext_b": 3.58, "swin_b": 3.94}

    def per_min_of(key, row):
        if key in optionb_per_min:
            return optionb_per_min[key]
        if key in batch2_per_min:
            return batch2_per_min[key]
        arm = key.split("@")[0]
        return RR.PER_MIN.get(arm, row["per_min"])

    b1 = audit_table(tab1, per_min_of, {k: {"inner": v["inner_runs"], "outer": v["outer_runs"],
                                            "inference": v["inference_runs"]}
                                        for k, v in per_path.items()})
    ob = audit_table(tab2, per_min_of, None)
    b2 = audit_table(tab_b2, per_min_of, None)
    b1_sums, ob_sums, b2_sums = b1["sums"], ob["sums"], b2["sums"]
    # §3.5 总表逐行算术（分批先舍入后加总的主口径）
    tot_rows = {r["label"]: r for r in tab_tot["rows"]}
    tot_runs = [r["runs"] for r in tab_tot["rows"]]
    tot_hours = [r["hours"] for r in tab_tot["rows"]]

    checks = {
        "runs_config_eq_dryrun": cfg["n_runs"] == dry["n_runs"],
        "budget_config_eq_dryrun": cfg["budget"]["total_hours"] == dry["budget"]["total_hours"],
        "no_null_in_dryrun": "null" not in json.dumps(dry["split_isolation"]),
        "smoke_matrix_separate": cfg["n_smoke_runs"] == len(cfg["smoke_runs"]),
        "batch2_disabled": cfg["batch2"]["enabled"] is False,
        "bs_tau_reuse_forbidden": proto["bs_tau_reuse_forbidden"] is True,
        "per_path_sum_eq_total": sum(v["total"] for v in per_path.values()) == cfg["n_runs"],
        # ---- 表格解析：逐行 + 列加总（替代旧的字符串包含检查）----
        "table_batch1_all_rows_ok": b1["verdict"] == "PASS",
        "table_batch1_sums_504_48_2_554": (b1_sums["inner"], b1_sums["outer"],
                                           b1_sums["inference"], b1_sums["total"])
        == (504, 48, 2, 554),
        "table_batch1_total_row_12_84": b1["total_row"] is not None
        and abs(b1["total_row"]["hours"] - 12.84) <= 6e-3
        and abs(b1_sums["hours"] - cfg["budget"]["total_hours"]) <= 0.01,
        "table_batch1_equals_config": all(
            v for k, v in b1["checks"].items() if k.startswith("config_counts::")),
        "no_553_or_12_92": ("553" not in spec) and ("12.92" not in spec),
        "no_ridge_arm_in_batch1": all("ridge" not in (r["arm_key"] or "") for r in b1["rows"]),
        # ---- Option B：独立预算表算术自洽 + 不与旧增强/Batch1 混合 ----
        "table_optionb_all_rows_ok": ob["verdict"] == "PASS",
        "table_optionb_totals_300_11_17": (ob_sums["inner"], ob_sums["outer"],
                                           ob_sums["inference"], ob_sums["total"])
        == (288, 12, 0, 300) and abs((ob["total_row"] or {}).get("hours", 0) - 11.17) <= 6e-3,
        # ---- §3.4 第二批表：逐行 + 列加总（648/72/0/720, 32.01 h）----
        "table_batch2_all_rows_ok": b2["verdict"] == "PASS",
        "table_batch2_sums_648_72_720": (b2_sums["inner"], b2_sums["outer"],
                                         b2_sums["inference"], b2_sums["total"])
        == (648, 72, 0, 720),
        "table_batch2_total_row_32_01": b2["total_row"] is not None
        and abs(b2["total_row"]["hours"] - 32.01) <= 6e-3,
        # ---- §3.5 总表：逐行与跨表交叉一致（分批先舍入口径）----
        "table_totals_rows_present": len(tab_tot["rows"]) == 6,
        "table_totals_runs_chain": tot_runs == [554, 720, 1274, 300, 1574, 1658]
        and tot_runs[0] + tot_runs[1] == tot_runs[2]
        and tot_runs[2] + tot_runs[3] == tot_runs[4]
        and tot_runs[4] + 84 == tot_runs[5],
        "table_totals_hours_chain": abs(tot_hours[0] + tot_hours[1] - tot_hours[2]) <= 0.01
        and abs(tot_hours[2] + tot_hours[3] - tot_hours[4]) <= 0.01
        and abs(tot_hours[4] + 5.01 - tot_hours[5]) <= 0.01,
        "table_totals_cross_consistent_with_subtables":
            tot_runs[0] == b1_sums["total"] and abs(tot_hours[0] - 12.84) <= 6e-3
            and tot_runs[1] == b2_sums["total"]
            and abs(tot_hours[1] - (b2["total_row"] or {}).get("hours", 0)) <= 6e-3
            and tot_runs[3] == ob_sums["total"]
            and abs(tot_hours[3] - (ob["total_row"] or {}).get("hours", 0)) <= 6e-3,
        "spec_rounding_convention_declared":
            "分批先舍入" in spec and "44.84 / 56.01 / 61.02" in spec,
        "optionb_not_mixed_into_batch1": all(
            r["arm_key"] not in [x["arm_key"] for x in b1["rows"]] for r in ob["rows"]),
        "spec_declares_exp021_frozen": "EXP021 历史结果保持冻结不改" in spec,
        "spec_declares_no_mixing": "新旧增强结果严禁混合统计" in spec,
        "spec_has_grand_total": "56.02" in spec and "24.01" not in spec,
        # ---- ⑨ 早停配方 ----
        "patience3_max8_in_config": proto["patience"] == 3 and proto["max_epochs"] == 8
        and proto["min_delta"] == 1e-3,
        "early_stop_monitor_is_c_eval": proto["early_stop_monitor"] == "inner_C_eval_macro_f1"
        and "C_eval" in proto["nested"]["score_rule"],
        "spec_declares_patience3": "patience=3" in spec or "patience 3" in spec,
        # ---- P0-5 方案 B：像素空间增强唯一入口 ----
        "augment_only_in_pixel_training_forward": augment_in == ["_patches_mean"]
        and not legacy_augment_in_prod,
        "pixel_augment_no_post_normalize_clamp": proto["augment"]["post_normalize_clamp"] is False
        and cfg["protocol"]["augment"]["impl"] == "exp022_pixel_augment.pixel_augment",
        "augment_train_path_passes_gen": "gen" in _sig("forward_features_train")
        and "gen" in _sig("extract_features_aug"),
        "eval_and_infer_path_have_no_gen": "gen" not in _sig("extract_features_eval")
        and "gen" not in _sig("predict_positions"),
        # ---- ⑨/⑫ 早停 + 外层零窥探 ----
        "early_stop_applied_in_both_trainers": "EarlyStopper(" in _seg("train_lora")
        and "_restore_state(" in _seg("train_lora")
        and "EarlyStopper(" in _seg("train_linear_head")
        and "load_state_dict(best_state)" in _seg("train_linear_head"),
        "outer_has_no_validation_branch": "none(outer_train_no_validation)" in runner_src
        and 'max_ep = int(sel["best_epoch"])' in runner_src,
        # ---- P1-1 Frozen 配方与 LoRA 同口径 ----
        "linear_head_full_recipe": all(t in _seg("train_linear_head") for t in
                                       ("AdamW", "0.05 * total_steps", "cosine",
                                        "clip_grad_norm_", "EarlyStopper(")),
        # ---- P0-1 种子前置 ----
        "seed_before_model_init_in_stage_run": seed_before_build,
        # ---- P0-2 Smoke 隔离 ----
        "smoke_isolation_wired": "def load_outer_x_isolated(" in runner_src
        and "def build_outer_x_split(" in runner_src
        and "ISOLATION_BUCKETS" in runner_src
        and "SENTINEL_LABEL" in runner_src,
        "smoke_never_calls_frozen_buckets": ("buckets = S1.frozen_buckets(sd[\"qy\"])"
                                             in runner_src)
        and ("if mode == \"smoke\":\n        sd, iso_entry = load_outer_x_isolated()"
             in runner_src),
        "smoke_clip_from_train_query": "clip_positions_x = train_ids_x[:int(SMOKE_LOCK[\"clip_limit_n\"])]"
        in runner_src,
        # ---- P0-3 Smoke 硬锁 ----
        "smoke_lock_wired": "def assert_smoke_lock(" in runner_src
        and "raise SmokeLockError" in runner_src
        and "smoke_lock = assert_smoke_lock(cfg_all, o, runs)" in runner_src,
        # ---- P0-4 CLIP 设备 ----
        "clip_device_wired": "device" in _sig("clip_zeroshot")
        and "actual_device" in _seg("clip_zeroshot")
        and "verify_clip_bundle(" in _seg("clip_zeroshot"),
        # ---- P1-2 权重绑定 ----
        "weight_binding_per_init": "def weight_binding(" in runner_src
        and "WEIGHT_KEYS = {\"dinov2_standard\": \"dinov2_standard_nonregister\"" in runner_src
        and "weight_binding(man, cfg[\"init\"])" in runner_src,
        # ---- P1-3 遥测 ----
        "resource_telemetry_wired": "class ResourceTelemetry" in runner_src
        and "reset_peak_memory_stats" in runner_src and "max_memory_reserved" in runner_src
        and "with ResourceTelemetry(device)" in runner_src,
        # ---- ③ 嵌套调度 ----
        "nested_inner_split_wired": "def inner_index(" in runner_src
        and 'split.get("inner"' in runner_src and "def inner_entry(" in runner_src,
        "nested_inner_3_sources_per_fold": proto["nested"]["inner_val_per_outer_fold"] == 3,
        "inner_runs_three_rounds_each": inner_rounds_ok and len(grp) == 168
        and sum(len(v) for v in grp.values()) == 504,
        "outer_from_inner_selection_fail_closed": proto["nested"]["selection_fail_closed"] is True
        and "def resolve_outer_selection(" in runner_src
        and "raise InnerSelectionError" in runner_src
        and "def select_inner_params(" in runner_src,
        "outer_fixed_rounds_eight_epochs": outer_fixed,
        "selection_reads_jsonl_only": 'sel.get("source") != "inner_jsonl"' in runner_src,
        # ---- CLIP 记账 ----
        "clip_two_inference_runs": proto["clip"]["n_inference_runs"] == 2
        and proto["clip"]["run_count_per_prompt"] == 1,
    }

    audit = {
        "meta": {"arch": "exp022_alignment_audit_v2",
                 "spec": SPEC.name,
                 "before": {"runs": 698, "hours": 12.12,
                            "reason": "路径 1/2 原为闭式 Ridge（4 个 α 组合）"},
                 "after": {"runs": cfg["n_runs"], "hours": cfg["budget"]["total_hours"],
                           "reason": "路径 1/2 改为可训练 nn.Linear(768,118)+CE"
                                     "（2 个 lr 组合），并采用 linear-head 单次耗时 0.35 min"},
                 "v1_2_fixes": ["Frozen+Linear 术语矛盾清除",
                                "CLIP 记 2 次推理（zh/en 各 1）→ 553/12.92 错账消除",
                                "第二批按同一公式重算 32.01 h",
                                "新增 Option B E3-SupCon 独立预算 11.17 h",
                                "字符串包含检查 → 真实 Markdown 表格解析"]},
        "per_path": per_path,
        "budget": cfg["budget"], "budget_smoke": cfg["budget_smoke"],
        "smoke_runs": cfg["smoke_runs"],
        "budget_tables": {"batch1": {"sums": b1_sums, "total_row": b1["total_row"],
                                     "rows": b1["rows"], "checks": b1["checks"]},
                          "batch2": {"sums": b2_sums, "total_row": b2["total_row"],
                                     "rows": b2["rows"], "checks": b2["checks"]},
                          "optionb_e3supcon": {"sums": ob_sums, "total_row": ob["total_row"],
                                               "rows": ob["rows"], "checks": ob["checks"]},
                          "totals": tab_tot["rows"]},
        "checks": checks,
        "wiring_3_9": {
            "inner_groups": len(grp), "inner_runs_checked": sum(len(v) for v in grp.values()),
            "all_groups_have_rounds_0_1_2": inner_rounds_ok,
            "augment_call_sites": augment_in,
            "signatures": {n: _sig(n) for n in ("forward_features_train", "extract_features_aug",
                                               "extract_features_eval", "predict_positions",
                                               "clip_zeroshot", "weight_binding")},
            "early_stop": {"patience": proto["patience"], "max_epochs": proto["max_epochs"],
                           "min_delta": proto["min_delta"],
                           "monitor": proto["early_stop_monitor"],
                           "best_weight_rollback": True},
            "nested": proto["nested"], "augment": proto["augment"],
            "seed_before_backbone": seed_before_build,
            "smoke_lock": cfg.get("smoke_lock")},
    }
    # ===== 硬断言：分项加总必须自洽 =====
    sum_inner = sum(v["inner_runs"] for v in per_path.values())
    sum_outer = sum(v["outer_runs"] for v in per_path.values())
    sum_inf = sum(v["inference_runs"] for v in per_path.values())
    total = sum_inner + sum_outer + sum_inf
    assert total == cfg["n_runs"] == dry["n_runs"] == 554, \
        f"分项加总不符：{sum_inner}+{sum_outer}+{sum_inf}={total} vs config {cfg['n_runs']}"
    assert (sum_inner, sum_outer, sum_inf) == (504, 48, 2), \
        f"Inner/Outer/Inference 应为 504/48/2，实得 {sum_inner}/{sum_outer}/{sum_inf}"
    assert (b1_sums["inner"], b1_sums["outer"], b1_sums["inference"], b1_sums["total"]) \
        == (504, 48, 2, 554), f"SPEC §3.3 表格列加总不符：{b1_sums}"
    assert abs(b1["total_row"]["hours"] - cfg["budget"]["total_hours"]) <= 6e-3, \
        f"SPEC §3.3 合计小时 {b1['total_row']['hours']} 与 config {cfg['budget']['total_hours']} 不符"
    assert (ob_sums["inner"], ob_sums["outer"], ob_sums["inference"], ob_sums["total"]) \
        == (288, 12, 0, 300), f"SPEC §3.6 Option B 表格列加总不符：{ob_sums}"
    assert dry["checks"].get("counts_504_48_2") is True
    import exp022_runner as RR2
    for k, v in per_path.items():
        arm = k.split("@")[0]
        expect_h = round(v["total"] * RR2.PER_MIN[arm] / 60, 3)
        assert abs(expect_h - v["hours"]) < 1e-3, \
            f"{k} 小时不符：{v['hours']} vs {(v['total'] * RR2.PER_MIN[arm] / 60)}"
    assert "144" not in spec, "SPEC 仍残留旧 Ridge 的 144"
    audit["arithmetic"] = {
        "sum_inner": sum_inner, "sum_outer": sum_outer, "sum_inference": sum_inf,
        "total": total, "expected_total": 554,
        "spec_table_batch1_sums": b1_sums, "spec_table_optionb_sums": ob_sums,
        "per_arm_hours_formula_verified": True,
        "assertions": ("total==554 ∧ inner==504 ∧ outer==48 ∧ inf==2 ∧ "
                       "SPEC §3.3 逐行 inner+outer+inf==total ∧ 逐行 hours==runs*per_min/60 ∧ "
                       "列加总==504/48/2/554 ∧ 合计 12.84 h ∧ §3.6 Option B ==300 runs/11.17 h"),
    }
    audit["verdict"] = "PASS" if all(checks.values()) else "FAIL"
    OUT.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"per_path": per_path, "budget": cfg["budget"],
                      "spec_batch1_table": {"sums": b1_sums, "total_row": b1["total_row"]},
                      "spec_batch2_table": {"sums": b2_sums, "total_row": b2["total_row"]},
                      "spec_optionb_table": {"sums": ob_sums, "total_row": ob["total_row"]},
                      "spec_totals_table": tab_tot["rows"],
                      "checks": checks, "verdict": audit["verdict"]},
                     ensure_ascii=False, indent=1))
    return 0 if audit["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
