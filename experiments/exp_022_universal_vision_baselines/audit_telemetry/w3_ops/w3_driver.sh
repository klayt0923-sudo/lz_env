#!/bin/bash
# W3 串行包装（显式 Python 状态门禁：Inner -> Gate1 -> Select -> Gate2 -> Outer）
# 用法： bash w3_driver.sh <VERIFIED_EARLIEST_DEADLINE_TS>
set -u
EXP=/home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines
PY=/home/lhdx/miniconda3/envs/lz_env/bin/python
LOG="$EXP/runs_optionb/w3_driver.log"
DEADLINE_TS="${1:-0}"
cd "$EXP" || exit 9
unset EXP022_OB_CONFIG EXP022_OB_SANDBOX_ROOT EXP022_OB_IMG_CACHE
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export PYTHONPATH="$EXP"

_log() { echo "$(date -u +%FT%TZ) [w3-driver] $*" >> "$LOG"; }

_log "W3_DRIVER_START deadline_ts=$DEADLINE_TS deadline_utc=$(date -u -d @"$DEADLINE_TS" +%FT%TZ)"
_log "W3_DRIVER_ENV CVD=$CUDA_VISIBLE_DEVICES OMP=$OMP_NUM_THREADS PY=$PY"

# ------------------------------ Phase A: Inner ------------------------------
_log "PHASE_A_INNER_START UTC=$(date -u +%FT%TZ)"
"$PY" exp022_optionb_runner.py --stage inner --device cuda:0 --fixture real \
    --backbone real --bs 32 --max-epochs 8 --patience 3 --n-train 0 --n-val 0 \
    --window-id W3 --window-deadline-ts "$DEADLINE_TS" --window-buffer-sec 1800 \
    --cumulative-budget-sec 432000 >> "$LOG" 2>&1
RC_A=$?
_log "PHASE_A_INNER_END rc=$RC_A UTC=$(date -u +%FT%TZ)"

# ------------------------------ Gate 1 (explicit python) ------------------------------
_log "GATE1_START UTC=$(date -u +%FT%TZ)"
"$PY" "$EXP/w3_gate.py" gate1 >> "$LOG" 2>&1
G1=$?
_log "GATE1_END rc=$G1 UTC=$(date -u +%FT%TZ)"
if [ "$G1" -ne 0 ]; then
    _log "GATE1_FAILED -> exit (不进入 Select，不自动重启)"
    exit 0
fi

# ------------------------------ Phase B: Select ------------------------------
_log "SELECT_START_UTC=$(date -u +%FT%TZ)"
"$PY" exp022_optionb_runner.py --stage select --device cuda:0 --fixture real \
    --backbone real --bs 32 --max-epochs 8 --patience 3 --window-id W3-select >> "$LOG" 2>&1
RC_B=$?
_log "SELECT_END_UTC=$(date -u +%FT%TZ) rc=$RC_B"

# ------------------------------ Gate 2 (explicit python) ------------------------------
_log "GATE2_START UTC=$(date -u +%FT%TZ)"
"$PY" "$EXP/w3_gate.py" gate2 "$DEADLINE_TS" >> "$LOG" 2>&1
G2=$?
_log "GATE2_END rc=$G2 UTC=$(date -u +%FT%TZ)"
if [ "$G2" -ne 0 ]; then
    _log "GATE2_FAILED -> exit (不进入 Outer，不自动重启)"
    exit 0
fi

# ------------------------------ Phase C: Outer ------------------------------
_log "PHASE_C_OUTER_START UTC=$(date -u +%FT%TZ)"
"$PY" exp022_optionb_runner.py --stage outer --device cuda:0 --fixture real \
    --backbone real --bs 32 --max-epochs 8 --patience 3 --n-train 0 --n-val 0 \
    --window-id W3-outer --window-deadline-ts "$DEADLINE_TS" --window-buffer-sec 1800 \
    --cumulative-budget-sec 432000 >> "$LOG" 2>&1
RC_C=$?
_log "PHASE_C_OUTER_END rc=$RC_C UTC=$(date -u +%FT%TZ)"

# ------------------------------ Final read-only report ------------------------------
"$PY" - >> "$LOG" 2>&1 <<'PYEOF'
import json, sys
from collections import Counter
from pathlib import Path
EXP = Path("/home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines")
R = EXP / "runs_optionb"
sys.path.insert(0, str(EXP))
import exp022_optionb_runner as OB
st = json.loads((R / "stage_state.json").read_text(encoding="utf-8")) if (R / "stage_state.json").is_file() else {}
recs = OB.load_records_strict(R / "runs.jsonl") if (R / "runs.jsonl").is_file() else []
ok = [r for r in recs if r.get("status") == "ok"]
inner = [r for r in ok if r.get("stage") == "inner"]
outer = [r for r in ok if r.get("stage") == "outer"]
print("W3_FINAL stage_state=%s n_ok=%d n_inner=%d n_outer=%d by_arm=%s" % (
    st.get("state"), len(ok), len(inner), len(outer),
    json.dumps(dict(Counter(str(r.get("arm")) for r in ok)), ensure_ascii=False)))
print("W3_FINAL open_attempts=%d" % len(OB.ledger_open_run_starts({"root": R})))
PYEOF
_log "W3_DRIVER_DONE rc_inner=$RC_A rc_select=$RC_B rc_outer=$RC_C (no auto W4)"
exit 0
