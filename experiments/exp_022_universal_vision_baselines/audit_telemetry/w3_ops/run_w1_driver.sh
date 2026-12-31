#!/bin/bash
# EXP022 Option B · 正式 Window 1 驱动器（tmux exp022_ob_w1 内执行）
# 唯一适配：非登录 shell 无 `python`，故把 lz_env 的 bin 前置到 PATH（其余参数与派活单逐字一致）
set -u
EXP=/home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines
DEADLINE_TS="${1:?missing deadline_ts}"
cd "$EXP" || exit 9
unset EXP022_OB_CONFIG EXP022_OB_SANDBOX_ROOT EXP022_OB_IMG_CACHE
export PATH=/home/lhdx/miniconda3/envs/lz_env/bin:$PATH
echo "[driver] start $(date -u +%FT%TZ) deadline_ts=$DEADLINE_TS python=$(command -v python)"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 python exp022_optionb_runner.py \
  --stage inner --device cuda:0 --fixture real --backbone real \
  --bs 32 --max-epochs 8 --patience 3 --n-train 0 --n-val 0 \
  --window-id W1 --window-deadline-ts "${DEADLINE_TS}" \
  --window-buffer-sec 1800 --cumulative-budget-sec 306000 \
  > runs_optionb/w1_driver.log 2>&1
RC=$?
echo "[driver] exit rc=$RC at $(date -u +%FT%TZ)"
exit $RC
