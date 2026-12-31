#!/bin/bash
# 优雅停止当前 inner 窗口（SIGINT → RUN_INTERRUPTED + SESSION_END + PAUSED_WINDOW, exit 0）
# 用法：bash ops/stop_graceful.sh            （默认停 tmux 里正在跑的那一个）
set -u
EXP=/home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines
PY=/home/lhdx/miniconda3/envs/lz_env/bin/python
PID=$(pgrep -f "exp022_optionb_runner.py --stage inner" | head -1)
if [ -z "$PID" ]; then echo "没有正在运行的 inner 进程（可能已暂停）"; exit 0; fi
echo "发送 SIGINT 到 pid=$PID ..."
kill -INT "$PID"
for i in $(seq 1 60); do
  if ! kill -0 "$PID" 2>/dev/null; then break; fi
  sleep 2
done
if kill -0 "$PID" 2>/dev/null; then echo "60s 内未退出，改为 SIGTERM"; kill -TERM "$PID"; sleep 10; fi
echo "--- 结果 ---"
"$PY" - <<EOF
import json, sys
from pathlib import Path
EXP = Path("$EXP"); R = EXP / "runs_optionb"
sys.path.insert(0, str(EXP))
import exp022_optionb_runner as OB
st = json.loads((R / "stage_state.json").read_text(encoding="utf-8"))
print("stage_state:", st.get("state"), "| stop_reason:", st.get("stop_reason"), "| at:", st.get("at"))
print("open_attempts:", len(OB.ledger_open_run_starts({"root": R})))
evs = [json.loads(l) for l in (R / "attempt_ledger.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
from collections import Counter
print("ledger:", dict(Counter(e["event"] for e in evs)))
recs = [json.loads(l) for l in (R / "runs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
ok = [r for r in recs if r.get("status") == "ok"]
print("n_ok:", len(ok), "| per_arm:", dict(Counter(r["arm"] for r in ok)))
EOF
echo "--- tmux ---"; tmux ls 2>&1 | head -3
