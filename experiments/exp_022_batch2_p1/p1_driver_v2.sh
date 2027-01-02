#!/bin/bash
# p1_driver_v2.sh：与 p1_driver.sh 同参数/顺序/rc=5 Fail-Closed/DEADLINE_TS；新增配置边界主动退出（哨兵 PAUSE_AFTER_CONFIG）。
set -u
EXT=/home/lhdx/r08/exp022_batch2_p1
PY=/home/lhdx/miniconda3/envs/lz_env/bin/python
LOG="$EXT/p1_driver.log"
DEADLINE_TS="${DEADLINE_TS:-1799047566}"
BUFFER_SEC="${BUFFER_SEC:-1800}"
RUNNER_SHA="335a251c4d9bbcc6dffe938ab1b7757a8980ab18d2a6a451297ecd7f2d9bc76d"
cd "$EXT" || exit 9
unset EXP022_OB_CONFIG EXP022_OB_SANDBOX_ROOT EXP022_OB_IMG_CACHE
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
export PYTHONPATH="$EXT:/home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines:/home/lhdx/r08/exp022_optionb/experiments/exp_020_cross_carrier_repr"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
_log() { echo "$(date -u +%FT%TZ) [p1-driver-v2] $*" >> "$LOG"; }
check_pause() {
    local T="$1"
    [ -f "$EXT/PAUSE_AFTER_CONFIG" ] || return 0
    [ "$(tr -d ' \r\n' < "$EXT/PAUSE_AFTER_CONFIG")" = "$T" ] || return 0
    "$PY" -B - "$EXT" "$T" "$RUNNER_SHA" <<'PY'
import json, os, sys, time
p1, m, sha = sys.argv[1], sys.argv[2], sys.argv[3]
rows = []
p = p1 + "/runs/runs.jsonl"
if os.path.exists(p):
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
ok = [r for r in rows if r.get("method") == m and r.get("status") == "ok"
      and r.get("exec_version") == "p1_v2_fixed" and r.get("stage") in ("inner", "outer")]
sm = open(p1 + "/summary_p1.md", encoding="utf-8").read() if os.path.exists(p1 + "/summary_p1.md") else ""
if ("| %s |" % m) in sm and len(ok) >= 84:
    rec = {"paused_after_config": m, "completed_runs": len(ok),
           "total_ok_runs": len([r for r in rows if r.get("status") == "ok"]),
           "runner_sha256": sha, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
           "exec_version": "p1_v2_fixed"}
    tmp = p1 + "/P1_BOUNDARY_PAUSED.json.tmp"
    open(tmp, "w", encoding="utf-8").write(json.dumps(rec, ensure_ascii=False, indent=1, allow_nan=False) + "\n")
    os.replace(tmp, p1 + "/P1_BOUNDARY_PAUSED.json")
    sys.exit(42)
sys.exit(0)
PY
}
_log "DRIVER_V2_START deadline_ts=$DEADLINE_TS buffer=$BUFFER_SEC"
METHODS=(dinov2_std_lora_ce dinov2_std_lora_bs convnext_base swin_base clip_vit_b16 dinov2_exp001c_full_ft)
PREV=""
for M in "${METHODS[@]}"; do
    if [ -n "$PREV" ]; then
        check_pause "$PREV"; [ $? -eq 42 ] && { _log "BOUNDARY_PAUSE after=$PREV before=$M"; exit 0; }
    fi
    NOW=$(date +%s)
    if [ "$DEADLINE_TS" -gt 0 ] && [ $((NOW + BUFFER_SEC)) -ge "$DEADLINE_TS" ]; then _log "TIME_STOP_AT_METHOD_BOUNDARY before=$M"; break; fi
    _log "PREPARE $M UTC=$(date -u +%FT%TZ)"
    timeout 300 "$PY" exp022_b2_p1_runner.py --stage prepare --method "$M" >> "$LOG" 2>&1; PRC=$?
    if [ "$PRC" -ne 0 ]; then _log "SKIP $M prepare_rc=$PRC"; PREV="$M"; continue; fi
    _log "METHOD_START $M UTC=$(date -u +%FT%TZ)"
    "$PY" exp022_b2_p1_runner.py --stage method --method "$M" --device cuda:0 --deadline-ts "$DEADLINE_TS" --buffer-sec "$BUFFER_SEC" >> "$LOG" 2>&1
    RC=$?
    _log "METHOD_END $M rc=$RC UTC=$(date -u +%FT%TZ)"
    if [ "$RC" -eq 0 ]; then
        "$PY" exp022_b2_p1_runner.py --stage summary --method "$M" >> "$LOG" 2>&1
        _log "SUMMARY_APPENDED $M"
        check_pause "$M"; [ $? -eq 42 ] && { _log "BOUNDARY_PAUSE after=$M"; exit 0; }
    elif [ "$RC" -eq 4 ]; then _log "TIME_STOP_INSIDE $M -> break"; break
    elif [ "$RC" -eq 5 ]; then _log "FAIL_CLOSED_SELECTION $M -> break"; break
    else _log "METHOD_ERROR $M rc=$RC -> continue next"; fi
    PREV="$M"
done
_log "DRIVER_V2_DONE UTC=$(date -u +%FT%TZ)"
exit 0
