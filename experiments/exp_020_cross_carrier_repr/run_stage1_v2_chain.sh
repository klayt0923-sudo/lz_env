#!/bin/bash
# EXP020 Stage1 v2 外层 + 探针B + 效率 链条（GPU0 单卡，顺序执行，遇错即停）
set -e
PY=/home/lhdx/miniconda3/envs/lz_env/bin/python
cd /home/lhdx/r08/exp020
export CUDA_VISIBLE_DEVICES=0

echo "=== [1/5] outer seed 42 (save ckpt) ==="
$PY stage1_v2.py --stage outer --seed 42 --save-ckpt
echo "=== [2/5] outer seed 43 ==="
$PY stage1_v2.py --stage outer --seed 43
echo "=== [3/5] outer seed 44 ==="
$PY stage1_v2.py --stage outer --seed 44
echo "=== [4/5] probeB seed 42 ==="
$PY stage1_v2.py --stage probeB --seed 42
echo "=== [5/5] efficiency ==="
$PY stage1_v2.py --stage efficiency
echo "=== CHAIN DONE ==="
