#!/usr/bin/env bash
# exp_008：特征提取（GPU1，一次性）→ 0/1/5/10-shot × 5 种子 × 两协议评测
set -uo pipefail
REPO="$HOME/data/LZ/repo"
OUT_REL="experiments/exp_008_crosscarrier_fewshot_baselines"
export PATH="/home/lhdx/miniconda3/envs/lz_env/bin:/usr/local/bin:/usr/bin:/bin"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export CUDA_VISIBLE_DEVICES=1 TORCH_HOME=/home/lhdx/data/LZ/torch_home
export HF_HOME=/home/lhdx/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$REPO" OMP_NUM_THREADS=8
cd "$REPO" || exit 2
mkdir -p "$OUT_REL"/{logs,results,cache}
say() { echo "[$(date +%H:%M:%S)] $*"; }

say "===== exp_008 start ====="
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 | tr -d ' ')
(( USED < 2048 )) || { say "FATAL GPU1 busy ${USED}MiB"; exit 3; }

say "---- 冒烟：20 张特征提取 ----"
python scripts/extract_hust_dev_features.py --limit 20 --out "$OUT_REL/cache_smoke" \
  2>&1 | tee "$OUT_REL/logs/smoke_extract.log" | tail -5
say "smoke rc=${PIPESTATUS[0]}"

say "---- 全量特征提取（9,613 张 × 3 模型）----"
python scripts/extract_hust_dev_features.py 2>&1 | tee "$OUT_REL/logs/extract.log" | tail -8
say "extract rc=${PIPESTATUS[0]}"

say "---- 评测：0/1/5/10-shot × 5 种子 × 协议 A/B ----"
python scripts/run_exp008_fewshot.py 2>&1 | tee "$OUT_REL/logs/eval.log" | tail -30
say "eval rc=${PIPESTATUS[0]}"
say "===== exp_008 done ====="
