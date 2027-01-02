#!/bin/bash
set -u
D=/home/lhdx/r08/exp022_batch2_p1
PY=/home/lhdx/miniconda3/envs/lz_env/bin/python
cd "$D" || exit 9
sed -i 's/\r$//' *.py *.sh 2>/dev/null
unset EXP022_OB_CONFIG EXP022_OB_SANDBOX_ROOT EXP022_OB_IMG_CACHE
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$D:/home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines:/home/lhdx/r08/exp022_optionb/experiments/exp_020_cross_carrier_repr"
timeout 600 $PY -B test_b2_p1_cpu.py > logs/cpu_tests_p1.log 2>&1
echo "tests_rc=$?"
tail -14 logs/cpu_tests_p1.log | cut -c1-230
echo "--- manifest? ---"; ls -la weights_manifest_p1.json 2>/dev/null | head -2
