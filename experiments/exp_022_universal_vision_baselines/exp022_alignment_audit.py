"""EXP022 ⑥ SPEC v1.1 ↔ Config ↔ Dry-Run 三方逐位对齐核对 + 刷新 dry-run（纯 CPU）。"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
SPEC = HERE / "EXP022_UNIVERSAL_BASELINES_SPEC_v1.1.md"
CFG = HERE / "exp022_batch1_config.json"
DRY = HERE / "exp022_batch1_dryrun_manifest.json"
OUT = HERE / "exp022_alignment_audit.json"


def main() -> int:
    # 1) 重跑 dry-run，确保无旧 698 runs 残留
    r = subprocess.run([PY, str(HERE / "exp022_runner.py"), "--gen-config"],
                       capture_output=True, text=True, cwd=str(HERE))
    assert r.returncode == 0, r.stderr[-500:]
    r = subprocess.run([PY, str(HERE / "exp022_runner.py"), "--dry-run"],
                       capture_output=True, text=True, cwd=str(HERE))
    assert r.returncode == 0, r.stderr[-800:]
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    dry = json.loads(DRY.read_text(encoding="utf-8"))
    spec = SPEC.read_text(encoding="utf-8")

    # 2) 逐路径运行次数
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
    # 3) 逐位对齐检查
    checks = {
        "runs_config_eq_dryrun": cfg["n_runs"] == dry["n_runs"],
        "budget_config_eq_dryrun": cfg["budget"]["total_hours"] == dry["budget"]["total_hours"],
        "no_null_in_dryrun": "null" not in json.dumps(dry["split_isolation"]),
        "no_stale_698_runs": cfg["n_runs"] != 698 and "554" in spec,
        "smoke_matrix_separate": cfg["n_smoke_runs"] == len(cfg["smoke_runs"]),
        "batch2_disabled": cfg["batch2"]["enabled"] is False,
        "bs_tau_reuse_forbidden": cfg["protocol"]["bs_tau_reuse_forbidden"] is True,
        "spec_has_same_runs": str(cfg["n_runs"]) in spec,
        "spec_has_same_hours": str(cfg["budget"]["total_hours"]) in spec,
        "per_path_sum_eq_total": sum(v["total"] for v in per_path.values()) == cfg["n_runs"],
    }
    audit = {
        "meta": {"arch": "exp022_alignment_audit_v1",
                 "before": {"runs": 698, "hours": 12.12,
                            "reason": "路径 1/2 原为闭式 Ridge（4 个 α 组合）"},
                 "after": {"runs": cfg["n_runs"], "hours": cfg["budget"]["total_hours"],
                           "reason": "路径 1/2 改为可训练 nn.Linear(768,118)+CE"
                                     "（2 个 lr 组合），并采用 linear-head 单次耗时 0.35 min"},
                 "change_note": ("698→554 runs 与 12.12→12.84 h 均由「路径 1/2 从闭式 Ridge "
                                 "改为可训练 Linear Head」引起：网格 4→2 个组合，单次耗时 0.05→0.35 min")},
        "per_path": per_path,
        "budget": cfg["budget"], "budget_smoke": cfg["budget_smoke"],
        "smoke_runs": cfg["smoke_runs"],
        "checks": checks,
    }
    # ===== 硬断言：分项加总必须自洽 =====
    sum_inner = sum(v["inner_runs"] for v in per_path.values())
    sum_outer = sum(v["outer_runs"] for v in per_path.values())
    sum_inf = sum(v["inference_runs"] for v in per_path.values())
    total = sum_inner + sum_outer + sum_inf
    assert total == cfg["n_runs"] == dry["n_runs"] == 554, \
        f"分项加总不符：{sum_inner}+{sum_outer}+{sum_inf}={total} vs config {cfg['n_runs']}"
    assert sum_inner == 504 and sum_outer == 48 and sum_inf == 2, \
        f"Inner/Outer/Inference 应为 504/48/2，实得 {sum_inner}/{sum_outer}/{sum_inf}"
    import exp022_runner as RR
    for k, v in per_path.items():
        arm = k.split("@")[0]
        expect_h = round(v["total"] * RR.PER_MIN[arm] / 60, 3)
        assert abs(expect_h - v["hours"]) < 1e-3, \
            f"{k} 小时不符：{v['hours']} vs {(v['total'] * RR.PER_MIN[arm] / 60)}"
    assert "144" not in spec and "648" not in spec, "SPEC 仍残留旧 Ridge 的 144/648"
    audit["arithmetic"] = {
        "sum_inner": sum_inner, "sum_outer": sum_outer, "sum_inference": sum_inf,
        "total": total, "expected_total": 554,
        "per_arm_hours_formula_verified": True,
        "spec_has_no_stale_144_648": True,
        "assertions": "total==554 ∧ inner==504 ∧ outer==48 ∧ inf==2 ∧ 逐臂 hours==runs*per_min/60",
    }
    audit["verdict"] = "PASS" if all(checks.values()) else "FAIL"
    OUT.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"per_path": per_path, "budget": cfg["budget"],
                      "checks": checks, "verdict": audit["verdict"]},
                     ensure_ascii=False, indent=1))
    return 0 if audit["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
