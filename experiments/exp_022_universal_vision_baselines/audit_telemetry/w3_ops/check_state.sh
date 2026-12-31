#!/bin/bash
# 只读状态检查（随便什么时候跑）：进度 / 预算 / 状态机 / 未闭尝试 / GPU
set -u
PY=/home/lhdx/miniconda3/envs/lz_env/bin/python
EXP=/home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines
R="$EXP/runs_optionb"
echo "NOW=$(date -u +%FT%TZ)  ($(TZ=Asia/Shanghai date +%FT%T))"
tmux ls 2>&1 | head -3
pgrep -af "exp022_optionb_runner.py --stage inner" | head -2 | cut -c1-120 || echo "no runner process"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader -i 0
"$PY" - <<EOF
import json, statistics, sys, time
from collections import Counter
from pathlib import Path
EXP = Path("$EXP"); R = EXP / "runs_optionb"
sys.path.insert(0, str(EXP))
import exp022_optionb_runner as OB
recs = [json.loads(l) for l in (R / "runs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
ok = [r for r in recs if r.get("status") == "ok"]
print("n_ok =", len(ok), "/576 (%.1f%%)" % (100.0 * len(ok) / 576),
      "| by_arm:", dict(Counter(r["arm"] for r in ok)))
st = json.loads((R / "stage_state.json").read_text(encoding="utf-8"))
print("stage_state:", st.get("state"), "| stop_reason:", st.get("stop_reason"), "| window:", st.get("window_id"))
evs = [json.loads(l) for l in (R / "attempt_ledger.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
print("ledger:", dict(Counter(e["event"] for e in evs)))
print("open_attempts:", len(OB.ledger_open_run_starts({"root": R})),
      "| window_history:", len((R / "window_history.jsonl").read_text(encoding="utf-8").splitlines()))
b = OB.session_usage_sec({"root": R, "jsonl": R / "runs.jsonl"}, est_sec=900.0)
print("budget used = %.1f s (%.2f h) / 306000 (85 h) | remaining %.2f h" % (
    b["used_sec"], b["used_sec"] / 3600, (306000 - b["used_sec"]) / 3600))
print("sessions:", [(d["state"], round(d["wall_sec"], 1)) for d in b["details"]])
sw = [float((r.get("timing_breakdown") or {}).get("wall_sec") or 0)
      for r in ok if r["arm"] == "e3_supcon"][-20:]
if sw:
    print("supcon recent mean wall = %.1f s (%.2f runs/h)" % (
        statistics.mean(sw), 3600.0 / statistics.mean(sw)))
EOF
