#!/usr/bin/env bash
# exp_006A 编排：SMOKE → ConvNeXt_80_s42 → Swin_80_s42 → 导出 → GATE H 审计
set -uo pipefail
REPO="$HOME/data/LZ/repo"
OUT_REL="experiments/exp_006a_hetero_experts_gate_h"
export PATH="/home/lhdx/miniconda3/envs/lz_env/bin:/usr/local/bin:/usr/bin:/bin"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export CUDA_VISIBLE_DEVICES=1 TORCH_HOME=/home/lhdx/data/LZ/torch_home
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/home/lhdx/.cache/huggingface DATA_ROOT="/home/lhdx/data/LZ/data/Jiandu_Core_254"
export PYTHONPATH="$REPO" OMP_NUM_THREADS=8
cd "$REPO" || exit 2
mkdir -p "$OUT_REL"/{logs,results}
say() { echo "[$(date +%H:%M:%S)] $*"; }

say "===== exp_006A start ====="
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 | tr -d ' ')
(( USED < 2048 )) || { say "FATAL GPU1 busy ${USED}MiB"; exit 3; }

# ---------- SMOKE ----------
for ARCH in convnext_base swin_base; do
  say "---- SMOKE ${ARCH} (20 steps) ----"
  python train_baseline.py --exp-name "SMOKE_${ARCH}" --arch "$ARCH" --train-split train_backbone \
    --loss ce --gamma 0 --epochs 1 --patience 15 --batch-size 32 --grad-accum 4 \
    --top-lr 1e-4 --head-lr 5e-4 --llrd 0.8 --seed 42 --smoke --max-steps 20 \
    --ckpt-dir "checkpoints/exp_006a_smoke/${ARCH}" --outdir "$OUT_REL/smoke_${ARCH}" --resume auto \
    2>&1 | tee "$OUT_REL/logs/smoke_${ARCH}.log" | tail -6
  say "smoke ${ARCH} rc=${PIPESTATUS[0]}"
done

# ---------- FULL ----------
say "---- H1: ConvNeXt_80_s42 (15 ep) ----"
python train_baseline.py --exp-name ConvNeXt_80_s42 --arch convnext_base --train-split train_backbone \
  --loss ce --gamma 0 --epochs 15 --patience 15 --batch-size 32 --grad-accum 4 \
  --top-lr 1e-4 --head-lr 5e-4 --llrd 0.8 --seed 42 --resume auto \
  --ckpt-dir checkpoints/exp_006a/convnext --outdir "$OUT_REL/ConvNeXt_80_s42" \
  2>&1 | tee "$OUT_REL/logs/train_convnext.log" | tail -8
say "convnext rc=${PIPESTATUS[0]}"

say "---- H2: Swin_80_s42 (15 ep) ----"
python train_baseline.py --exp-name Swin_80_s42 --arch swin_base --train-split train_backbone \
  --loss ce --gamma 0 --epochs 15 --patience 15 --batch-size 32 --grad-accum 4 \
  --top-lr 1e-4 --head-lr 5e-4 --llrd 0.8 --seed 42 --resume auto \
  --ckpt-dir checkpoints/exp_006a/swin --outdir "$OUT_REL/Swin_80_s42" \
  2>&1 | tee "$OUT_REL/logs/train_swin.log" | tail -8
say "swin rc=${PIPESTATUS[0]}"

# ---------- 导出 + GATE H ----------
say "---- H3: 导出折外 logits + GATE H 审计 ----"
python scripts/audit_exp006a_gate_h.py --export 2>&1 | tee "$OUT_REL/logs/export.log" | tail -12
say "export rc=${PIPESTATUS[0]}"
python scripts/audit_exp006a_gate_h.py --audit 2>&1 | tee "$OUT_REL/logs/gate_h.log" | tail -25
say "gate_h rc=${PIPESTATUS[0]}"
say "===== exp_006A done ====="
