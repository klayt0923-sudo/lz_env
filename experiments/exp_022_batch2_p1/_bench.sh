#!/bin/bash
set -u
pkill -f test_b2_p1_cpu.py 2>/dev/null || true
pkill -f _p1_setup.sh 2>/dev/null || true
sleep 1
D=/home/lhdx/r08/exp022_batch2_p1
PY=/home/lhdx/miniconda3/envs/lz_env/bin/python
cd "$D" || exit 9
unset EXP022_OB_CONFIG EXP022_OB_SANDBOX_ROOT EXP022_OB_IMG_CACHE
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$D:/home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines:/home/lhdx/r08/exp022_optionb/experiments/exp_020_cross_carrier_repr"
$PY -B - <<'EOF'
import os, time, json, sys
os.environ["EXP022_P1_ROOT"] = "/tmp/p1_bench"
sys.path.insert(0, "/home/lhdx/r08/exp022_batch2_p1")
import numpy as np, torch
import exp022_b2_p1_runner as RN
t0=time.perf_counter()
import test_b2_p1_cpu as T  # noqa  (will run? it has main guard; import fine)
print("import sec", round(time.perf_counter()-t0,2))
RN._MODEL_HOOK = T.tiny_hook(); RN._U8_HOOK = T.u8_hook(11)
D = T.fake_data(); RN._RM_LABELS=[int(x) for x in D.labels.tolist()]
print("fake data ok")
# time components
import exp022_pixel_augment as PA
t=time.perf_counter()
for _ in range(5):
    u8 = RN._U8_HOOK([0,1,2,3]); x = PA.u8_to_pixels(u8, "cpu"); x=PA.pixel_augment(x, RN.R.make_generator(7,"cpu")); x=PA.normalize(x,"cpu")
print("pipeline 5x sec", round(time.perf_counter()-t,3))
t=time.perf_counter()
rec = RN.run_single("dinov2_std_lora_ce", "inner", 42, "X", 0, {"lr_head": 1e-3}, D, "cpu", 2)
print("one run_single(2ep) sec", round(time.perf_counter()-t,2), "wall field", rec["wall_sec"])
EOF
