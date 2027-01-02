#!/bin/bash
# schemeA_relay_v3.sh：无进程强杀/绝不触碰 P1；双状态锁安全 EXIT；Gate1-5 严格短路串联门禁。
set -u
P1=/home/lhdx/r08/exp022_batch2_p1
V=/home/lhdx/r08/exp022_vfm2026_proto
PY=/home/lhdx/miniconda3/envs/lz_env/bin/python
EXPECT_SHA="335a251c4d9bbcc6dffe938ab1b7757a8980ab18d2a6a451297ecd7f2d9bc76d"
LOG="$V/artifacts/schemeA_relay_v3.log"
mkdir -p "$V/artifacts"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$V:$P1:/home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines:/home/lhdx/r08/exp022_optionb/experiments/exp_020_cross_carrier_repr"
export HF_ENDPOINT=https://hf-mirror.com
unset EXP022_OB_CONFIG EXP022_OB_SANDBOX_ROOT EXP022_OB_IMG_CACHE
ENTERED_RELAY=0
RUNNER_SHA_OK=0
_log() { echo "$(date -u +%FT%TZ) [relay-v3] $*" >> "$LOG"; }
gpu0_empty() { [ -z "$(env CUDA_VISIBLE_DEVICES="" nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' \r\n')" ]; }
p1_absent() { ! tmux has-session -t exp022_b2_p1 2>/dev/null; }
restart_p1() {
    gpu0_empty || sleep 5
    rm -f "$P1/PAUSE_AFTER_CONFIG" "$P1/P1_BOUNDARY_PAUSED.json"
    if ! tmux has-session -t exp022_b2_p1 2>/dev/null; then
        tmux new-session -d -s exp022_b2_p1 "cd $P1 && DEADLINE_TS=1799047566 BUFFER_SEC=1800 bash $P1/p1_driver_v2.sh >> $P1/p1_driver.log 2>&1"
    fi
    sleep 60
    _log "P1 restarted: $(tmux has-session -t exp022_b2_p1 2>/dev/null && echo alive || echo dead) GPU0=$(env CUDA_VISIBLE_DEVICES='' nvidia-smi -i 0 --query-gpu=memory.used,utilization.gpu --format=csv,noheader) records=$(wc -l < $P1/runs/runs.jsonl 2>/dev/null)"
}
on_exit() {
    local rc=$?
    _log "EXIT rc=$rc ENTERED_RELAY=$ENTERED_RELAY RUNNER_SHA_OK=$RUNNER_SHA_OK"
    if [ "$ENTERED_RELAY" != "1" ]; then
        _log "NOT_ENTERED: keep PAUSE_AFTER_CONFIG/P1_BOUNDARY_PAUSED.json untouched, do NOT start P1"
        return 0
    fi
    if [ "$RUNNER_SHA_OK" != "1" ]; then
        _log "FAIL_CLOSED_RUNNER_SHA_MISMATCH: keep pause markers, do NOT auto-resume P1"
        return 0
    fi
    if p1_absent && gpu0_empty; then
        _log "safe resume P1 via p1_driver_v2.sh"
        restart_p1 || _log "restart_p1 returned non-zero"
    else
        _log "SKIP_RESUME: P1 session exists or GPU0 not empty"
    fi
    return 0
}
trap on_exit EXIT
_log "V3 start polling (double-state lock)"
while :; do
    b1=0; b2=0
    if [ -f "$P1/P1_BOUNDARY_PAUSED.json" ]; then
        "$PY" -B -c "import json,sys;d=json.load(open('$P1/P1_BOUNDARY_PAUSED.json'));sys.exit(0 if d.get('paused_after_config')=='dinov2_std_lora_ce' and int(d.get('completed_runs',0))==84 else 1)" 2>/dev/null && b1=1
    fi
    if p1_absent && gpu0_empty; then b2=1; fi
    [ "$b1" = "1" ] && [ "$b2" = "1" ] && break
    sleep 15
done
ENTERED_RELAY=1
_log "ENTERED_RELAY=1 (boundary pause valid, P1 absent, GPU0 empty)"
# Gate 1: Runner SHA
SHA_NOW=$(sha256sum "$P1/exp022_b2_p1_runner.py" | cut -d' ' -f1)
if [ "$SHA_NOW" != "$EXPECT_SHA" ]; then
    RUNNER_SHA_OK=0
    _log "GATE1_RUNNER_SHA_MISMATCH expected=$EXPECT_SHA got=$SHA_NOW -> exit 11 (no auto-resume, keep scene)"
    echo "GATE1_RUNNER_SHA_MISMATCH" > "$V/artifacts/schemeA_v3_error.txt"
    exit 11
fi
RUNNER_SHA_OK=1
_log "GATE1_RUNNER_SHA_OK $SHA_NOW"
G1=0; G2="skip"; G3="skip"; G4="skip"; G5="skip"
# Gate 2: readonly audit
"$PY" -B "$P1/audit_p1_readonly.py" --out "$P1/logs/p1_cfg1_audit.json" > "$V/artifacts/schemeA_v3_audit.log" 2>&1
AUD_RC=$?
AUD_OK=$("$PY" -B -c "import json;d=json.load(open('$P1/logs/p1_cfg1_audit.json'));print('1' if d.get('summary',{}).get('ok') is True and len(d.get('errors',[]))==0 else '0')" 2>/dev/null)
if [ "$AUD_RC" = "0" ] && [ "$AUD_OK" = "1" ]; then G2="PASS"; else G2="GATE2_AUDIT_FAIL(rc=$AUD_RC ok=$AUD_OK)"; fi
_log "GATE2 $G2"
if [ "$G2" = "PASS" ]; then
    # Gate 3: CUDA preflight (must not fall back CPU)
    CUDA_VISIBLE_DEVICES=0 timeout 120 "$PY" -B "$V/schemeA_preflight.py" --device cuda --out "$V/artifacts/schemeA_preflight_gpu.json" > "$V/artifacts/schemeA_preflight_gpu.log" 2>&1
    PRC=$?
    POK=$("$PY" -B -c "import json;d=json.load(open('$V/artifacts/schemeA_preflight_gpu.json'));print('1' if d.get('verdict')=='PASS' and str(d.get('meta',{}).get('actual_device','')).startswith('cuda') else '0')" 2>/dev/null)
    if [ "$PRC" = "0" ] && [ "$POK" = "1" ]; then G3="PASS"; else G3="GATE3_PREFLIGHT_FAIL(rc=$PRC ok=$POK)"; fi
    _log "GATE3 $G3"
fi
if [ "$G3" = "PASS" ]; then
    CUDA_VISIBLE_DEVICES=0 timeout 600 "$PY" -B "$V/exp022_vfm2026_probe_runner.py" --stage token-diag --device cuda:0 --out "$V/token_diag.json" > "$V/artifacts/schemeA_token_diag.log" 2>&1
    TD=$?
    if [ "$TD" = "0" ]; then G4="PASS"; else G4="GATE4_TOKEN_DIAG_FAIL_OR_TIMEOUT(rc=$TD)"; fi
    _log "GATE4 $G4"
fi
if [ "$G4" = "PASS" ]; then
    CUDA_VISIBLE_DEVICES=0 timeout 2400 "$PY" -B "$V/exp022_vfm2026_probe_runner.py" --stage fast-probe --device cuda:0 --out "$V/probe_runs.jsonl" > "$V/artifacts/schemeA_fast_probe.log" 2>&1
    FP=$?
    if [ "$FP" = "0" ]; then G5="PASS"; else G5="GATE5_FAST_PROBE_FAIL(rc=$FP)"; fi
    _log "GATE5 $G5"
fi
{
  echo "# SCHEME_A_REPORT (V3 strict gate relay)"
  echo ""
  echo "- at: $(date -u +%FT%TZ)"
  echo "- ENTERED_RELAY=1, boundary pause: dinov2_std_lora_ce 84/84 (p1_driver_v2 active-exit)"
  echo "- Gate1 runner_sha: PASS ($SHA_NOW verified unchanged)"
  echo "- Gate2 audit: $G2 (log artifacts/schemeA_v3_audit.log; report $P1/logs/p1_cfg1_audit.json)"
  echo "- Gate3 CUDA preflight: $G3"
  echo "- Gate4 token-diag: $G4"
  echo "- Gate5 fast-probe: $G5"
  echo "- logs: artifacts/schemeA_preflight_gpu.log / schemeA_token_diag.log / schemeA_fast_probe.log"
  echo "- note: server has no GitHub credentials/proxy; report push must be done from local host (127.0.0.1:7890)."
  [ -f "$V/token_diag.json" ] && echo "## token_diag polarity" && "$PY" -B -c "import json;d=json.load(open('$V/token_diag.json'));print({k:v.get('purifier_polarity_pass') for k,v in d.get('polarity',{}).items()})" 2>/dev/null
  [ -f "$V/probe_runs.jsonl" ] && echo "## fast_probe curves" && "$PY" -B -c "
import json
for l in open('$V/probe_runs.jsonl'):
    r=json.loads(l); print(r.get('arm'), r.get('fold'), (r.get('curve') or [None])[-1])
" 2>/dev/null
} > "$V/SCHEME_A_REPORT.md"
_log "report written; exiting -> guarded EXIT resumes P1"
exit 0
