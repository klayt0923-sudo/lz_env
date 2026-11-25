#!/usr/bin/env bash
# =============================================================================
# run_exp001b_lab3090.sh —— exp_001b 一键串行调度（lab-3090，GPU1 单卡）
#
# 顺序：R0 离线复评 → R1 SMOKE → R2/R3 五组 FULL(CE, 15ep, no early stop)
#      → 复评(含新组) + Cluster Bootstrap → R4 折外混淆图 → R5 Level3 DINOv2 近重复审计
#
# 红线：
#   * 只用 CUDA_VISIBLE_DEVICES=1；GPU0 一律不碰；
#   * 本脚本不含、也不允许添加任何关机/重启命令；
#   * 任一阶段失败不静默：记录 rc 并继续下一阶段（训练失败会留下日志）。
# =============================================================================
set -uo pipefail

REPO="$HOME/data/LZ/repo"
OUT_REL="experiments/exp_001b_ce_baseline_3seed"
NPZ_REL="experiments/exp_001_jiandu_baseline"
MANIFEST="experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz"
MANIFEST_SHA="0a03b4828f6201bbe2e6fed84c37e16233fa53478acceab4fd58370cf7348178"

export PATH="/home/lhdx/miniconda3/envs/lz_env/bin:/usr/local/bin:/usr/bin:/bin"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export CUDA_VISIBLE_DEVICES=1
export TORCH_HOME="/home/lhdx/data/LZ/torch_home"
export DATA_ROOT="/home/lhdx/data/LZ/data"
export OMP_NUM_THREADS=8
export PYTHONPATH="$REPO"

cd "$REPO" || exit 2
mkdir -p "$OUT_REL/logs"
LOG="$OUT_REL/logs/orchestrator.log"
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

say "===== exp_001b start ====="
say "GPU=$CUDA_VISIBLE_DEVICES DATA_ROOT=$DATA_ROOT"

# ---- 0) 前置检查 ----
ACTUAL_SHA=$(python - <<PY
import gzip, hashlib
h = hashlib.sha256()
with gzip.open(r"$MANIFEST", "rb") as f:
    for c in iter(lambda: f.read(1 << 20), b""):
        h.update(c)
print(h.hexdigest())
PY
)
[[ "$ACTUAL_SHA" == "$MANIFEST_SHA" ]] || { say "FATAL manifest SHA mismatch $ACTUAL_SHA"; exit 3; }
say "manifest SHA ok ${ACTUAL_SHA:0:16}…"

USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 | tr -d ' ')
(( USED < 2048 )) || { say "FATAL GPU1 already using ${USED}MiB"; exit 3; }
say "GPU1 free (${USED}MiB)"

# ---- R0 离线复评（既有 4 组）----
say "---- R0 离线复评（既有 npz）----"
python scripts/reeval_exp001b_offline.py \
  --exp A0_100_nostop:train_full --exp A1_100:train_full \
  --exp A1_80_s42:train_backbone --exp A1_80_s3407:train_backbone \
  --src-dir "$NPZ_REL" --outdir "$OUT_REL" \
  --pair-a A0_100_nostop --pair-b A1_100 --n-boot 2000 2>&1 | tee "$OUT_REL/logs/R0_reeval.log"
say "R0 rc=$?"

# ---- R1 SMOKE（20 步 + best 核查 + resume）----
say "---- R1 SMOKE ----"
SMOKE_CKPT="checkpoints/exp_001b/SMOKE"
rm -rf "$SMOKE_CKPT"
torchrun --nproc_per_node=1 --master_port=29541 train_baseline.py \
  --exp-name SMOKE --train-split train_backbone --loss ce --gamma 0.0 --seed 42 \
  --epochs 1 --patience 15 --batch-size 32 --grad-accum 1 --num-workers 8 --amp bf16 \
  --data-root "$DATA_ROOT/Jiandu_Core_254" --manifest "$MANIFEST" \
  --ckpt-dir "$SMOKE_CKPT" --outdir "$NPZ_REL" --smoke --max-steps 20 \
  2>&1 | tee "$OUT_REL/logs/R1_smoke1.log"
RC1=${PIPESTATUS[0]}
[[ -f "$SMOKE_CKPT/last.pt" ]] || { say "FATAL smoke did not write last.pt"; exit 3; }
say "smoke#1 rc=$RC1, last.pt ok"

torchrun --nproc_per_node=1 --master_port=29542 train_baseline.py \
  --exp-name SMOKE --train-split train_backbone --loss ce --gamma 0.0 --seed 42 \
  --epochs 1 --patience 15 --batch-size 32 --grad-accum 1 --num-workers 8 --amp bf16 \
  --data-root "$DATA_ROOT/Jiandu_Core_254" --manifest "$MANIFEST" \
  --ckpt-dir "$SMOKE_CKPT" --outdir "$NPZ_REL" --smoke --max-steps 4 --resume auto \
  2>&1 | tee "$OUT_REL/logs/R1_smoke2.log"
grep -q "\[resume\] 从" "$OUT_REL/logs/R1_smoke2.log" || { say "FATAL resume failed"; exit 3; }
say "SMOKE PASS（断点恢复已验证）"

# ---- R2/R3 五组 FULL ----
run_full() {
  local exp="$1" split="$2" seed="$3"
  say "---- FULL $exp (split=$split seed=$seed) ----"
  torchrun --nproc_per_node=1 --master_port=29550 train_baseline.py \
    --exp-name "$exp" --train-split "$split" --loss ce --gamma 0.0 --seed "$seed" \
    --epochs 15 --patience 15 --batch-size 32 --grad-accum 2 --num-workers 8 --amp bf16 \
    --data-root "$DATA_ROOT/Jiandu_Core_254" --manifest "$MANIFEST" \
    --ckpt-dir "checkpoints/exp_001b/$exp" --outdir "$NPZ_REL" \
    --resume auto --export-logits 2>&1 | tee "$OUT_REL/logs/${exp}.log"
  local rc=${PIPESTATUS[0]}
  echo "{\"exp\":\"$exp\",\"seed\":$seed,\"split\":\"$split\",\"rc\":$rc}" >> "$OUT_REL/logs/runs.jsonl"
  say "$exp rc=$rc"
}

run_full A0_80_s42    train_backbone 42
run_full A0_80_s3407  train_backbone 3407
run_full A0_80_s2026  train_backbone 2026
run_full A0_100_s3407 train_full     3407
run_full A0_100_s2026 train_full     2026

# ---- R4 复评（含新组）+ 集群 Bootstrap ----
say "---- R4 复评(全 9 组) + Cluster Bootstrap ----"
python scripts/reeval_exp001b_offline.py \
  --exp A0_100_nostop:train_full --exp A1_100:train_full \
  --exp A1_80_s42:train_backbone --exp A1_80_s3407:train_backbone \
  --exp A0_80_s42:train_backbone --exp A0_80_s3407:train_backbone --exp A0_80_s2026:train_backbone \
  --exp A0_100_s3407:train_full --exp A0_100_s2026:train_full \
  --src-dir "$NPZ_REL" --outdir "$OUT_REL" \
  --pair-a A0_100_nostop --pair-b A1_100 --n-boot 2000 2>&1 | tee "$OUT_REL/logs/R4_reeval_all.log"
say "R4 rc=$?"

# ---- R5 折外混淆图 ----
say "---- R5 A0_80 3 种子折外混淆图 ----"
python scripts/build_oof_confusion_graph.py \
  --seed-exp A0_80_s42 --seed-exp A0_80_s3407 --seed-exp A0_80_s2026 \
  --src-dir "$NPZ_REL" --out "$OUT_REL/oof_confusion_graph_A0_80.json" \
  2>&1 | tee "$OUT_REL/logs/R5_graph.log"
say "R5 rc=$?"

# ---- R6 Level 3 DINOv2 近重复审计 ----
say "---- R6 Level3 DINOv2 近重复审计（只出候选，不删图）----"
python data/audit_dinov2_neardup.py \
  --root "$DATA_ROOT/Jiandu_Core_254" \
  --out "$OUT_REL/logits/../dedup_level3_dinov2_candidates.csv" \
  --device cuda:0 --batch-size 256 --topk 1000 --cos-threshold 0.98 \
  2>&1 | tee "$OUT_REL/logs/R6_dinov2.log"
say "R6 rc=$?"

say "===== exp_001b done ====="
