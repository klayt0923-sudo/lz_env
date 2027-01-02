#!/bin/bash
set -u
D=/home/lhdx/r08/exp022_batch2_p1
PY=/home/lhdx/miniconda3/envs/lz_env/bin/python
cd "$D" || exit 9
unset EXP022_OB_CONFIG EXP022_OB_SANDBOX_ROOT EXP022_OB_IMG_CACHE
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$D:/home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines:/home/lhdx/r08/exp022_optionb/experiments/exp_020_cross_carrier_repr"
echo "--- dry-run ---"
CUDA_VISIBLE_DEVICES='' timeout 120 $PY -B exp022_b2_p1_runner.py --stage dry-run 2>&1 | tail -2
echo "--- GPU0 smoke (6 configs × 1 epoch) ---"
nvidia-smi -i 0 --query-gpu=memory.used,utilization.gpu --format=csv,noheader
timeout 1800 $PY -B exp022_b2_p1_runner.py --stage smoke --device cuda:0 > logs/smoke_p1.log 2>&1
echo "smoke_rc=$?"
grep -E '^\[smoke\]' logs/smoke_p1.log | cut -c1-420
nvidia-smi -i 0 --query-gpu=memory.used,utilization.gpu --format=csv,noheader
