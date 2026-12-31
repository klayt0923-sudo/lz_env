#!/usr/bin/env python3
"""W3 显式状态门禁（Python，非 shell && 串联）。

gate1：Inner 完成门禁（stage_state==INNER_COMPLETE、576 条唯一 ok Inner、
       e3_nocontrast=288 / e3_supcon=288、missing=0 / unexpected=0 / duplicate=0、
       open_attempts=0、历史 362 条摘要完整、全部记录通过产物/一致性校验）。
gate2：Select 门禁（selection.json 完整 24 组有效、距 DEADLINE 仍 > 3600 s、
       432000 s 上限下剩余额度 ≥ 1 条 Outer 估计）。

任一门禁不通过：打印原因并返回非零（由 driver 干净退出，绝不进入下一阶段）。
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

EXP = Path("/home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines")
R = EXP / "runs_optionb"
sys.path.insert(0, str(EXP))
import exp022_optionb_runner as OB  # noqa: E402

MODE = {"device": "cuda:0", "fixture": "real", "backbone": "real", "max_epochs": 8,
        "patience": 3, "is_cpu_ci_micro": False, "weight_sha256": OB.EXP001C_SHA,
        "bs": 32, "n_train": 0, "n_val": 0}


def _dirs() -> dict:
    return {"root": R, "jsonl": R / "runs.jsonl", "ckpt": R / "ckpt", "preds": R / "preds",
            "logs": R / "logs", "selection": R / "selection.json",
            "isolation": R / "isolation_audit.json", "stage_meta": R / "stage_meta.json"}


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def gate1() -> int:
    d = _dirs()
    try:
        st = OB.read_stage_state(d) if OB.state_path(d).exists() else {}
    except Exception as e:                                            # noqa: BLE001
        print("GATE1_FAIL state_read_error=%r at=%s" % (e, _utc()), flush=True)
        return 1
    state = str(st.get("state") or "")
    if state != OB.S_INNER_COMPLETE:
        print("GATE1_FAIL stage_state=%r (need %s) at=%s"
              % (state, OB.S_INNER_COMPLETE, _utc()), flush=True)
        return 1
    cfg = OB.load_config()
    recs = OB.load_records_strict(Path(d["jsonl"]))
    ok = [r for r in recs if r.get("status") == "ok" and r.get("arch") == OB.ARCH_TAG_OB]
    inner = [r for r in ok if str(r.get("stage")) == "inner"]
    outer = [r for r in ok if str(r.get("stage")) == "outer"]
    arms = dict(Counter(str(r.get("arm")) for r in inner))
    exp = OB._expected_by_stage(cfg)["inner"]
    act_ids = [OB.task_identity(dict(r)) for r in inner]
    keys = [OB.resume_key_ob(dict(r)) for r in inner]
    missing = len(set(exp) - set(act_ids))
    unexpected = len(set(act_ids) - set(exp))
    duplicates = len(keys) - len(set(keys))
    opens = len(OB.ledger_open_run_starts(d))
    mig = OB.load_execution_migrations(d)
    hist_expected = str(mig[0].get("runs_sha256_before") or "") if mig else ""
    hist_now = OB.runs_prefix_digest(d, 362)
    hist_ok = bool(mig) and hist_now == hist_expected
    done = OB.load_done_ob(Path(d["jsonl"]), d["root"], expect=OB.expect_from_mode(MODE))
    checks = {"at_utc": _utc(), "stage_state": state,
              "n_ok": len(ok), "n_inner": len(inner), "n_outer": len(outer),
              "expected_inner": len(exp), "arms": arms,
              "missing": missing, "unexpected": unexpected, "duplicates": duplicates,
              "open_attempts": opens, "n_done_validated": len(done),
              "history_362_intact": hist_ok}
    ok_all = (len(ok) == 576 and len(inner) == 576 and len(outer) == 0
              and len(exp) == 576 and arms.get("e3_nocontrast") == 288
              and arms.get("e3_supcon") == 288 and missing == 0 and unexpected == 0
              and duplicates == 0 and opens == 0 and len(done) == 576 and hist_ok)
    print(("GATE1_PASS " if ok_all else "GATE1_FAIL ")
          + json.dumps(checks, ensure_ascii=False, sort_keys=True), flush=True)
    return 0 if ok_all else 1


def gate2(deadline_ts: float) -> int:
    d = _dirs()
    errs = []
    try:
        st = OB.read_stage_state(d) if OB.state_path(d).exists() else {}
    except Exception as e:                                            # noqa: BLE001
        print("GATE2_FAIL state_read_error=%r at=%s" % (e, _utc()), flush=True)
        return 1
    if str(st.get("state") or "") != OB.S_INNER_COMPLETE:
        errs.append("stage_state=%r" % st.get("state"))
    sel_p = Path(d["selection"])
    sel = {}
    if sel_p.is_file():
        try:
            sel = json.loads(sel_p.read_text(encoding="utf-8"))
        except Exception as e:                                        # noqa: BLE001
            errs.append("selection_unreadable=%r" % (e,))
    else:
        errs.append("selection_missing")
    cfg = OB.load_config()
    selections = (sel or {}).get("selections") or {}
    keys = ["%s|s%d|%s" % (a, int(s), f) for a in cfg["arms"] for s in cfg["seeds"]
            for f in cfg["sources"]]
    valid, bad = 0, []
    for k in keys:
        e = selections.get(k)
        if isinstance(e, dict) and "error" not in e and all(
                x in e for x in ("lr_head", "tau", "best_epoch")):
            valid += 1
        else:
            bad.append(k)
    if len(keys) != 24 or valid != 24 or bad:
        errs.append("selection_valid=%d/%d bad=%s" % (valid, len(keys), bad[:3]))
    now = time.time()
    margin = float(deadline_ts) - now
    if not (margin > 3600.0):
        errs.append("deadline_margin=%.0fs<=3600 deadline_ts=%.0f" % (margin, float(deadline_ts)))
    eff = OB.effective_budget(d)
    used = float(OB.session_usage_sec(d, est_sec=900.0)["used_sec"])
    remaining = float(eff["cumulative_budget_sec"]) - used
    est_outer = float(OB.estimate_run_sec(OB._ledger_ok(d), "outer"))
    if remaining <= max(est_outer, 1.0):
        errs.append("remaining=%.1f<=outer_est=%.1f" % (remaining, est_outer))
    info = {"at_utc": _utc(), "stage_state": st.get("state"),
            "n_selection_valid": valid, "n_selection_keys": len(keys),
            "now_ts": round(now, 3), "deadline_ts": float(deadline_ts),
            "seconds_to_deadline": round(margin, 1),
            "budget_cap_sec": eff["cumulative_budget_sec"], "warn_sec": eff["warn_sec"],
            "used_sec": round(used, 3), "remaining_sec": round(remaining, 3),
            "outer_est_sec": round(est_outer, 3), "errors": errs}
    ok_all = not errs
    print(("GATE2_PASS " if ok_all else "GATE2_FAIL ")
          + json.dumps(info, ensure_ascii=False, sort_keys=True), flush=True)
    return 0 if ok_all else 1


if __name__ == "__main__":
    gate = sys.argv[1] if len(sys.argv) > 1 else ""
    try:
        if gate == "gate1":
            rc = gate1()
        elif gate == "gate2":
            rc = gate2(float(sys.argv[2]))
        else:
            print("GATE_FAIL unknown gate %r" % gate, flush=True)
            rc = 2
    except Exception as e:                                            # noqa: BLE001
        import traceback
        print("GATE_%s_EXCEPTION %s: %s" % (gate.upper(), type(e).__name__, e), flush=True)
        traceback.print_exc()
        rc = 2
    sys.exit(rc)
