#!/bin/bash
# EXP021 Part 3 全量链条（GPU0 单卡，顺序执行，遇错即停，JSONL 断点续训）
set -e
PY=/home/lhdx/miniconda3/envs/lz_env/bin/python
cd /home/lhdx/r08/exp021
export CUDA_VISIBLE_DEVICES=0
echo "START $(date '+%F %T')"

for S in 42 43 44; do
  echo "=== [inner $S] $(date '+%T') ==="
  $PY exp021_factorial.py --stage inner --seed $S
done

echo "=== [outer 42 + ckpt] $(date '+%T') ==="
$PY exp021_factorial.py --stage outer --seed 42 --save-ckpt
echo "=== [outer 43] $(date '+%T') ==="
$PY exp021_factorial.py --stage outer --seed 43
echo "=== [outer 44] $(date '+%T') ==="
$PY exp021_factorial.py --stage outer --seed 44

echo "=== [isolation recheck] $(date '+%T') ==="
$PY exp021_gate4_isolation.py

echo "CHAIN DONE $(date '+%F %T')"
