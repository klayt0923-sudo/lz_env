#!/bin/bash
# schemeA_relay_v2.sh：零强杀（无进程强杀指令）/绝不触碰 P1 进程；轮询边界暂停 -> 只读审计 -> GPU0 预检+探针 -> trap 无损续跑 P1。
set -u
P1=/home/lhdx/r08/exp022_batch2_p1
V=/home/lhdx/r08/exp022_vfm2026_proto
PY=/home/lhdx/miniconda3/envs/lz_env/bin/python
EXPECT_SHA="335a251c4d9bbcc6dffe938ab1b7757a8980ab18d2a6a451297ecd7f2d9bc76d"
LOG="$V/artifacts/schemeA_relay_v2.log"
mkdir -p "$V/artifacts"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$V:$P1:/home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines:/home/lhdx/r08/exp022_optionb/experiments/exp_020_cross_carrier_repr"
export HF_ENDPOINT=https://hf-mirror.com
unset EXP022_OB_CONFIG EXP022_OB_SANDBOX_ROOT EXP022_OB_IMG_CACHE
_log() { echo "$(date -u +%FT%TZ) [relay-v2] $*" >> "$LOG"; }
gpu0_empty() { [ -z "$(env CUDA_VISIBLE_DEVICES="" nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' \r\n')" ]; }
restart_p1() {
    gpu0_empty || sleep 5
    rm -f "$P1/PAUSE_AFTER_CONFIG" "$P1/P1_BOUNDARY_PAUSED.json"
    if ! tmux has-session -t exp022_b2_p1 2>/dev/null; then
        tmux new-session -d -s exp022_b2_p1 "cd $P1 && DEADLINE_TS=1799047566 BUFFER_SEC=1800 bash $P1/p1_driver_v2.sh >> $P1/p1_driver.log 2>&1"
    fi
    sleep 60
    _log "P1 restarted: tmux=$(tmux has-session -t exp022_b2_p1 2>/dev/null && echo alive || echo dead) GPU0=$(env CUDA_VISIBLE_DEVICES="" nvidia-smi -i 0 --query-gpu=memory.used,utilization.gpu --format=csv,noheader) records=$(wc -l < $P1/runs/runs.jsonl)"
}
on_exit() { _log "trap EXIT -> restart P1"; restart_p1 || true; _log "trap done"; }
trap on_exit EXIT
_log "start polling boundary pause"
while :; do
    b1=0; b2=0
    if [ -f "$P1/P1_BOUNDARY_PAUSED.json" ]; then
        "$PY" -B -c "import json,sys;d=json.load(open('$P1/P1_BOUNDARY_PAUSED.json'));sys.exit(0 if d.get('paused_after_config')=='dinov2_std_lora_ce' and int(d.get('completed_runs',0))==84 else 1)" 2>/dev/null && b1=1
    fi
    if ! tmux has-session -t exp022_b2_p1 2>/dev/null && gpu0_empty; then b2=1; fi
    [ "$b1" = "1" ] && [ "$b2" = "1" ] && break
    sleep 15
done
_log "boundary pause detected & GPU0 empty"
SHA_NOW=$(sha256sum "$P1/exp022_b2_p1_runner.py" | cut -d' ' -f1)
if [ "$SHA_NOW" != "$EXPECT_SHA" ]; then _log "RUNNER_SHA_CHANGED $SHA_NOW"; exit 1; fi
_log "runner sha verified"
"$PY" -B "$P1/audit_p1_readonly.py" --out "$P1/logs/p1_cfg1_audit.json" > "$V/artifacts/schemeA_v2_audit.log" 2>&1
_log "audit rc=$?"
PRE=""
"$PY" -B "$V/schemeA_preflight.py" --device cuda --out "$V/artifacts/schemeA_preflight_gpu.json" > "$V/artifacts/schemeA_preflight_gpu.log" 2>&1
PRC=$?
_log "GPU preflight rc=$PRC"
if [ "$PRC" -eq 0 ]; then
    timeout 900 "$PY" -B "$V/exp022_vfm2026_probe_runner.py" --stage token-diag --device cuda:0 --out "$V/token_diag.json" > "$V/artifacts/schemeA_token_diag.log" 2>&1; TD=$?
    timeout 3600 "$PY" -B "$V/exp022_vfm2026_probe_runner.py" --stage fast-probe --device cuda:0 --out "$V/probe_runs.jsonl" > "$V/artifacts/schemeA_fast_probe.log" 2>&1; FP=$?
    PRE="preflight_rc=0 token_diag_rc=$TD fast_probe_rc=$FP"
else
    PRE="preflight_rc=$PRC (skip probes; trap resumes P1)"
fi
_log "$PRE"
{
  echo "# SCHEME_A_REPORT"; echo ""
  echo "- at: $(date -u +%FT%TZ)"
  echo "- boundary pause: P1_BOUNDARY_PAUSED.json (dinov2_std_lora_ce 84/84, p1_driver_v2 active-exit)"
  echo "- runner_sha256: $SHA_NOW (verified unchanged)"
  echo "- audit: $P1/logs/p1_cfg1_audit.json"
  echo "- probe result: $PRE"
  echo "- logs: artifacts/schemeA_preflight_gpu.log / schemeA_token_diag.log / schemeA_fast_probe.log"
  echo "- note: server has no GitHub credentials/proxy; final report push must be done from local host (127.0.0.1:7890)."
  [ -f "$V/token_diag.json" ] && echo "## token_diag polarity" && python3 -c "import json;d=json.load(open('$V/token_diag.json'));print({k:v.get('purifier_polarity_pass') for k,v in d.get('polarity',{}).items()})" 2>/dev/null
  [ -f "$V/probe_runs.jsonl" ] && echo "## fast_probe curves" && python3 -c "
import json
for l in open('$V/probe_runs.jsonl'):
    r=json.loads(l); print(r.get('arm'), r.get('fold'), (r.get('curve') or [None])[-1])
" 2>/dev/null
} > "$V/SCHEME_A_REPORT.md"
_log "report written; exit -> trap restarts P1"
exit 0
