#!/bin/bash
# W3 续跑启动器（预检全 PASS 才启动；复用原 runs_optionb/，自动跳过已完成 run）
# 用法： bash ops/launch_w3.sh [窗口秒数] [累计预算秒] [window_id] [tmux 会话名]
#   默认： 38h          306000          W3            exp022_ob_w3
set -u
PY=/home/lhdx/miniconda3/envs/lz_env/bin/python
EXP=/home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines
WINDOW_SEC="${1:-136800}"          # 38 h
CAP="${2:-306000}"                 # 85 h（正式硬锁上限；>306000 会被 assert_budget_lock 拒绝）
WID="${3:-W3}"
SESS="${4:-exp022_ob_w3}"
WANT=8e6600a86a069ea3b0e047983f6638cd6ef87ec64fe284212b4c160af1175d94
cd "$EXP" || exit 9
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=4
FAIL=0

echo "=== W3 PRECHECK $(date -u +%FT%TZ) ==="
RUN_SHA=$(sha256sum exp022_optionb_runner.py | cut -d' ' -f1)
echo "runner_sha256 = $RUN_SHA"
if [ "$RUN_SHA" = "$WANT" ]; then echo "P1_RUNNER_SHA=PASS"; else echo "P1_RUNNER_SHA=FAIL"; FAIL=1; fi

if pgrep -f "exp022_optionb_runner.py --stage inner" >/dev/null 2>&1; then
  echo "P2_NO_LIVE_RUN=FAIL（已有 inner 进程在跑）"; FAIL=1
else
  echo "P2_NO_LIVE_RUN=PASS"
fi

echo "--- 状态（允许 PAUSED_WINDOW / PAUSED_CUMULATIVE_BUDGET / 以及硬杀后的 INNER_RUNNING）---"
"$PY" - <<EOF
import json, sys
from pathlib import Path
EXP = Path("$EXP"); R = EXP / "runs_optionb"
sys.path.insert(0, str(EXP))
import exp022_optionb_runner as OB
st = json.loads((R / "stage_state.json").read_text(encoding="utf-8"))
ops = OB.ledger_open_run_starts({"root": R})
print("stage_state =", st.get("state"), "| stop_reason =", st.get("stop_reason"),
      "| window =", st.get("window_id"), "| open_attempts =", len(ops))
print("P3_STATE=%s" % ("PASS" if st.get("state") in
      ("PAUSED_WINDOW", "PAUSED_CUMULATIVE_BUDGET", "INNER_RUNNING") and
      (st.get("state") != "INNER_RUNNING" or True) else "FAIL"))
EOF
P3=$("$PY" -c "
import json,sys
from pathlib import Path
EXP=Path('$EXP'); R=EXP/'runs_optionb'
sys.path.insert(0,str(EXP))
import exp022_optionb_runner as OB
st=json.loads((R/'stage_state.json').read_text(encoding='utf-8'))
print('PASS' if st.get('state') in ('PAUSED_WINDOW','PAUSED_CUMULATIVE_BUDGET','INNER_RUNNING') else 'FAIL')
")
[ "$P3" = "PASS" ] || { echo "P3_STATE=FAIL"; FAIL=1; }

echo "--- 7.1 资产只读预检 ---"
"$PY" exp022_optionb_asset_preflight.py --json /tmp/w3_asset_preflight.json > /tmp/w3_asset_preflight.log 2>&1
RCAP=$?
"$PY" -c "
import json
d=json.loads(open('/tmp/w3_asset_preflight.json',encoding='utf-8').read())
print('asset_preflight verdict =', d.get('verdict'))
"
[ "$RCAP" -eq 0 ] && echo "P4_ASSET=PASS" || { echo "P4_ASSET=FAIL"; FAIL=1; }

echo "--- GPU0 空闲 ---"
MEM0=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | tr -d ' ')
U0=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 0)
PROC0=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader | grep -c "$U0" || true)
echo "GPU0 used=${MEM0} MiB compute_procs=$PROC0"
if [ "${MEM0:-99999}" -le 2048 ] && [ "${PROC0:-1}" -eq 0 ]; then echo "P5_GPU0_IDLE=PASS"; else echo "P5_GPU0_IDLE=FAIL"; FAIL=1; fi

if [ "$CAP" -gt 306000 ]; then echo "WARN: CAP=$CAP > 306000 —— assert_budget_lock 会拒绝（需先批准并修改 BUDGET_HARD_MAX_SEC，会破坏 stage_meta 冻结）"; FAIL=1; fi

echo "PRELAUNCH_FAIL=$FAIL"
if [ "$FAIL" -ne 0 ]; then echo "!!! 预检未全 PASS → 不启动 !!!"; exit 1; fi
if tmux has-session -t "$SESS" 2>/dev/null; then echo "tmux $SESS 已存在 → 拒绝启动"; exit 3; fi

DEADLINE_TS=$(($(date +%s) + WINDOW_SEC ))
LAUNCH_UTC=$(date -u +%FT%TZ)
printf 'LAUNCH_UTC=%s\nDEADLINE_TS=%s\nDEADLINE_UTC=%s\nHOST=%s\nWINDOW_ID=%s\nCAP=%s\n' \
  "$LAUNCH_UTC" "$DEADLINE_TS" "$(date -u -d @"$DEADLINE_TS" +%FT%TZ)" "$(hostname)" "$WID" "$CAP" \
  > "$EXP/${WID}_LAUNCH.txt"
echo "LAUNCH_UTC=$LAUNCH_UTC  DEADLINE_TS=$DEADLINE_TS ($(date -u -d @"$DEADLINE_TS" +%FT%TZ))  CAP=$CAP"
tmux new-session -d -s "$SESS" "cd $EXP && export PATH=/home/lhdx/miniconda3/envs/lz_env/bin:\$PATH && unset EXP022_OB_CONFIG EXP022_OB_SANDBOX_ROOT EXP022_OB_IMG_CACHE && CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 python exp022_optionb_runner.py --stage inner --device cuda:0 --fixture real --backbone real --bs 32 --max-epochs 8 --patience 3 --n-train 0 --n-val 0 --window-id ${WID} --window-deadline-ts ${DEADLINE_TS} --window-buffer-sec 1800 --cumulative-budget-sec ${CAP} >> runs_optionb/${WID}_driver.log 2>&1"
sleep 4
tmux ls
ps -eo pid,etime,args | grep -F "exp022_optionb_runner.py --stage inner" | grep -v grep | head -2 | cut -c1-160
