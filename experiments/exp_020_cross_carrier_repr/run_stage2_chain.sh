#!/bin/bash
# EXP020 Stage 2 Phase B 链条（GPU0 单卡，顺序执行，遇错即停）
set -e
PY=/home/lhdx/miniconda3/envs/lz_env/bin/python
cd /home/lhdx/r08/exp020
export CUDA_VISIBLE_DEVICES=0
echo "START $(date '+%F %T')"

for S in 42 43 44; do
  echo "=== [inner $S] $(date '+%T') ==="
  $PY stage2_dualstream.py --stage inner --seed $S
done

echo "=== [outer 42 + ckpt] $(date '+%T') ==="
$PY stage2_dualstream.py --stage outer --seed 42 --save-ckpt
echo "=== [outer 43] $(date '+%T') ==="
$PY stage2_dualstream.py --stage outer --seed 43
echo "=== [outer 44] $(date '+%T') ==="
$PY stage2_dualstream.py --stage outer --seed 44

for S in 42 43 44; do
  echo "=== [closedform $S] $(date '+%T') ==="
  $PY stage2_dualstream.py --stage closedform --seed $S
done

echo "CHAIN DONE $(date '+%F %T')"
