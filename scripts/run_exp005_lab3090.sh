#!/usr/bin/env bash
# exp_005 编排：Stage0 审计 → 5 折 CV Agent → 门控判定 →（条件）Vision-LoRA Pilot
# 内建归档时间闸门（08:15 后不再开启新训练）；不含任何电源管理指令。
set -uo pipefail
REPO="$HOME/data/LZ/repo"
OUT_REL="experiments/exp_005_utility_agent_and_conditional_mllm"
export PATH="/home/lhdx/miniconda3/envs/lz_env/bin:/usr/local/bin:/usr/bin:/bin"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export TORCH_HOME="/home/lhdx/data/LZ/torch_home" HF_HOME="/home/lhdx/data/LZ/hf_home"
export PYTHONPATH="$REPO" OMP_NUM_THREADS=8
cd "$REPO" || exit 2
mkdir -p "$OUT_REL"/{logs,results}
say() { echo "[$(date +%H:%M:%S)] $*"; }

# ---------- 归档闸门 ----------
DEADLINE_H=0815
now_h=$(date +%H%M)
gate() {  # 返回 0 表示允许继续
  now_h=$(date +%H%M)
  if (( 10#$now_h >= 10#$DEADLINE_H )); then say "GATE: 已过 08:15 归档线，停止开启新任务"; return 1; fi
  return 0
}

say "===== exp_005 start ====="
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

# ---------- Stage 0：5 折分组 ----------
say "---- Stage0a: 5 折 source_id 分组 ----"
CUDA_VISIBLE_DEVICES="" python data/build_agent_cv_folds.py 2>&1 | tee "$OUT_REL/logs/stage0_folds.log" | tail -3

# ---------- Stage 0：P0 算术修复（CPU） ----------
say "---- Stage0b: E0-E8 算术修复（CPU） ----"
CUDA_VISIBLE_DEVICES="" python scripts/audit_p0_e_and_m3.py --skip-m3 2>&1 | tee "$OUT_REL/logs/stage0_arith.log" | grep -aE '^\[A\]' | tail -12

# ---------- Stage 1：CV Agent ----------
say "---- Stage1: CV-only Utility Agent 5 折 ----"
CUDA_VISIBLE_DEVICES="" python scripts/run_exp005_cv_agent.py 2>&1 | tee "$OUT_REL/logs/stage1_cv.log" | tail -25
say "stage1 rc=${PIPESTATUS[0]}"

# ---------- Stage 0c：M3 全排列（GPU，可失败不影响主线） ----------
if gate; then
  say "---- Stage0c: M3 6 排列审计（GPU） ----"
  CUDA_VISIBLE_DEVICES=1 python scripts/audit_p0_e_and_m3.py 2>&1 | tee "$OUT_REL/logs/stage0_m3perm.log" | grep -aE '^\[B\]' | tail -3
  say "m3 rc=${PIPESTATUS[0]}"
fi

# ---------- Stage 2：门控判定 ----------
say "---- Stage2: 门控判定 ----"
python - "$OUT_REL" <<'PY' 2>&1 | tee "$OUT_REL/logs/stage2_gate.log"
import json, sys
from pathlib import Path
out = Path(sys.argv[1]) / "results"
cv = json.loads((out / "stage1_agent_cv.json").read_text(encoding="utf-8"))
b15 = cv["budgets"]["1.5x"]
p8, p6, p4 = b15["P8"], b15["P6"], b15["P4"]
best_other = max((p6, p4), key=lambda x: x["macro_f1"])
d_macro = (p8["macro_f1"] - best_other["macro_f1"]) * 100
d_top1 = (p8["top1"] - best_other["top1"]) * 100
wins = sum(1 for b in cv["budgets"].values() if b["P8"]["top1"] > max(b["P6"]["top1"], b["P4"]["top1"]))
gate = {
    "d_macro_pp_1.5x": round(d_macro, 4),
    "d_top1_pp_1.5x": round(d_top1, 4),
    "n_budget_wins": wins,
    "pass_macro": d_macro >= 0.5,
    "pass_top1": d_top1 >= -0.2,
    "pass_wins": wins >= 2,
}
gate["PASS"] = bool(gate["pass_macro"] and gate["pass_top1"] and gate["pass_wins"])
print(json.dumps(gate, ensure_ascii=False, indent=2))
(out / "stage2_gate.json").write_text(json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8")
print("GATE_P8", "PASS" if gate["PASS"] else "FAIL")
PY
say "stage2 rc=${PIPESTATUS[0]}"

# ---------- Stage 3：条件 Vision-LoRA Pilot ----------
P8=$(python -c "import json;print(json.load(open('$OUT_REL/results/stage2_gate.json'))['PASS'])" 2>/dev/null || echo False)
if [[ "$P8" == "True" ]] && gate; then
  say "---- Stage3: 条件 Vision-LoRA 50-step 测算 ----"
  CUDA_VISIBLE_DEVICES=1 python scripts/run_exp004b_vision_lora_pilot.py --stage measure \
    2>&1 | tee "$OUT_REL/logs/stage3_measure.log" | tail -12
  say "stage3 measure rc=${PIPESTATUS[0]}"
else
  say "Stage3 SKIPPED（P8=$P8，或已过归档线）"
  echo "{\"skipped\": true, \"p8_pass\": \"$P8\"}" > "$OUT_REL/results/stage3_skipped.json"
fi

say "===== exp_005 done ====="
