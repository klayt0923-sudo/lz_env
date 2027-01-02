#!/bin/bash
# 方案 A 接力：等 P1 完成 dinov2_std_lora_ce(84/84) -> 单条 run 边界暂定 P1(保留断点) -> 10s CUDA 预检
#        -> 正式 token-diag + fast-probe(GPU0) -> 写 SCHEME_A_REPORT.md -> trap 强制续跑 exp022_b2_p1。
set -u
P1=/home/lhdx/r08/exp022_batch2_p1
V=/home/lhdx/r08/exp022_vfm2026_proto
PY=/home/lhdx/miniconda3/envs/lz_env/bin/python
LOG="$V/artifacts/schemeA_relay.log"
mkdir -p "$V/artifacts"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export HF_ENDPOINT=https://hf-mirror.com
unset EXP022_OB_CONFIG EXP022_OB_SANDBOX_ROOT EXP022_OB_IMG_CACHE
DL=$(grep -m1 '^DEADLINE_TS=' "$P1/P1_LAUNCH.txt" 2>/dev/null | cut -d= -f2); DL=${DL:-1799047566}
restart_p1() {
  if ! tmux has-session -t exp022_b2_p1 2>/dev/null; then
    tmux new-session -d -s exp022_b2_p1 "cd $P1 && DEADLINE_TS=$DL BUFFER_SEC=1800 bash $P1/p1_driver.sh >> $P1/p1_driver.log 2>&1"
  fi
}
on_exit() { restart_p1; echo "$(date -u +%FT%TZ) [relay] trap -> P1 restart checked" >> "$LOG"; }
trap on_exit EXIT
echo "$(date -u +%FT%TZ) [relay] start wait for dinov2_std_lora_ce row in summary_p1.md" >> "$LOG"
while ! grep -q '^| dinov2_std_lora_ce |' "$P1/summary_p1.md" 2>/dev/null; do sleep 30; done
echo "$(date -u +%FT%TZ) [relay] config complete; waiting run boundary to pause P1" >> "$LOG"
N0=$(wc -l < "$P1/runs/runs.jsonl")
while [ "$(wc -l < "$P1/runs/runs.jsonl")" -le "$N0" ]; do sleep 3; done
tmux kill-session -t exp022_b2_p1 2>/dev/null || true
pkill -f exp022_b2_p1_runner.py 2>/dev/null || true
sleep 2
echo "$(date -u +%FT%TZ) [relay] P1 paused; GPU0 mem=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader)" >> "$LOG"
PRE=""
timeout 180 "$PY" -B "$V/schemeA_preflight.py" > "$V/artifacts/schemeA_preflight.log" 2>&1
PRC=$?
echo "$(date -u +%FT%TZ) [relay] preflight rc=$PRC" >> "$LOG"
if [ "$PRC" -eq 0 ]; then
  timeout 900 "$PY" -B "$V/exp022_vfm2026_probe_runner.py" --stage token-diag --device cuda:0 --out "$V/token_diag.json" > "$V/artifacts/schemeA_token_diag.log" 2>&1
  TD=$?
  timeout 3600 "$PY" -B "$V/exp022_vfm2026_probe_runner.py" --stage fast-probe --device cuda:0 --out "$V/probe_runs.jsonl" > "$V/artifacts/schemeA_fast_probe.log" 2>&1
  FP=$?
  PRE="token_diag_rc=$TD fast_probe_rc=$FP"
else
  PRE="preflight_rc=$PRC (skip token-diag/fast-probe)"
fi
{
  echo "# SCHEME_A_REPORT"
  echo ""
  echo "- at: $(date -u +%FT%TZ)"
  echo "- P1 paused at: summary_p1.md dinov2_std_lora_ce row present (84/84)"
  echo "- preflight/run: $PRE"
  echo "- preflight log: artifacts/schemeA_preflight.log"
  echo "- token-diag: token_diag.json (log artifacts/schemeA_token_diag.log)"
  echo "- fast-probe: probe_runs.jsonl (log artifacts/schemeA_fast_probe.log)"
  echo "- P1 auto-resumed by trap: exp022_b2_p1"
  if [ -f "$V/token_diag.json" ]; then echo "## polarity summary"; python3 -c "import json;d=json.load(open('$V/token_diag.json'));print({k:v.get('purifier_polarity_pass') for k,v in d.get('polarity',{}).items()})" 2>/dev/null || true; fi
  if [ -f "$V/probe_runs.jsonl" ]; then echo "## fast-probe curves"; python3 -c "
import json
for l in open('$V/probe_runs.jsonl'):
    r=json.loads(l); print(r['arm'], r['fold'], r['curve'][-1] if r.get('curve') else None)
" 2>/dev/null || true; fi
} > "$V/SCHEME_A_REPORT.md"
echo "$(date -u +%FT%TZ) [relay] done; report written; trap restarts P1" >> "$LOG"
exit 0
