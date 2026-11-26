#!/usr/bin/env bash
# =============================================================================
# run_exp001b_benchmark_lab3090.sh —— exp_001b 多骨干横向对比（lab-3090，GPU1 单卡）
#
# 顺序：R0 离线复评 → R1 五模型 SMOKE(20 steps + 断点恢复) → 延迟基准
#      → R2~R7 六组 FULL（32×4=128 有效 batch，CE，15ep，无早停）
#      → 汇总主表 + Source-level Cluster Bootstrap
#
# 红线：只用 GPU1；无任何关机/重启指令；GPU0 不碰。
# =============================================================================
set -uo pipefail

REPO="$HOME/data/LZ/repo"
OUT_REL="experiments/exp_001b_backbone_benchmark"
NPZ_REL="experiments/exp_001_jiandu_baseline"
MANIFEST="experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz"
MANIFEST_SHA="0a03b4828f6201bbe2e6fed84c37e16233fa53478acceab4fd58370cf7348178"

export PATH="/home/lhdx/miniconda3/envs/lz_env/bin:/usr/local/bin:/usr/bin:/bin"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export CUDA_VISIBLE_DEVICES=1
export TORCH_HOME="/home/lhdx/data/LZ/torch_home"
export HF_ENDPOINT="https://hf-mirror.com"
export DATA_ROOT="/home/lhdx/data/LZ/data"
export PYTHONPATH="$REPO"
export OMP_NUM_THREADS=8

cd "$REPO" || exit 2
mkdir -p "$OUT_REL/logs"
LOG="$OUT_REL/logs/orchestrator.log"
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

BATCH=32
ACCUM=4          # 有效 batch = 128（SPEC §3.1 要求统一）
EPOCHS=15

say "===== exp_001b backbone benchmark start ====="

ACTUAL_SHA=$(python - <<PY
import gzip, hashlib
h = hashlib.sha256()
with gzip.open(r"$MANIFEST", "rb") as f:
    for c in iter(lambda: f.read(1 << 20), b""):
        h.update(c)
print(h.hexdigest())
PY
)
[[ "$ACTUAL_SHA" == "$MANIFEST_SHA" ]] || { say "FATAL manifest SHA mismatch"; exit 3; }
say "manifest SHA ok ${ACTUAL_SHA:0:16}…"

USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 | tr -d ' ')
(( USED < 2048 )) || { say "FATAL GPU1 busy ${USED}MiB"; exit 3; }
say "GPU1 free (${USED}MiB)"

# ---- R0 离线复评（既有 4 组 npz，修正桶 F1 + Post-hoc LA）----
say "---- R0 离线复评 ----"
python scripts/reeval_exp001b_offline.py \
  --exp A0_100_nostop:train_full --exp A1_100:train_full \
  --exp A1_80_s42:train_backbone --exp A1_80_s3407:train_backbone \
  --src-dir "$NPZ_REL" --outdir "$OUT_REL" \
  --pair-a A0_100_nostop --pair-b A1_100 --n-boot 2000 2>&1 | tee "$OUT_REL/logs/R0_reeval.log"
say "R0 rc=$?"

# ---- R1 五模型 SMOKE ----
run_smoke() {
  local arch="$1"
  say "---- SMOKE $arch ----"
  torchrun --nproc_per_node=1 --master_port=29601 train_baseline.py \
    --arch "$arch" --exp-name "SMOKE_$arch" --train-split train_full --loss ce --gamma 0.0 \
    --seed 42 --epochs 1 --patience 15 --batch-size "$BATCH" --grad-accum 1 --num-workers 8 --amp bf16 \
    --data-root "$DATA_ROOT/Jiandu_Core_254" --manifest "$MANIFEST" \
    --ckpt-dir "checkpoints/exp_001b_smoke/$arch" --outdir "$NPZ_REL" \
    --smoke --max-steps 20 2>&1 | tee "$OUT_REL/logs/smoke_$arch.log"
  local rc=${PIPESTATUS[0]}
  say "SMOKE $arch rc=$rc"
  echo "{\"stage\":\"smoke\",\"arch\":\"$arch\",\"rc\":$rc}" >> "$OUT_REL/logs/runs.jsonl"
}

for a in resnet50 convnext_base swin_base clip_vitb16 dinov2_b14_full dinov2_b14_last4; do
  run_smoke "$a"
done

# 断点恢复自检（用 last4 的 smoke checkpoint 再跑 4 步）
torchrun --nproc_per_node=1 --master_port=29602 train_baseline.py \
  --arch dinov2_b14_last4 --exp-name "SMOKE_dinov2_b14_last4" --train-split train_full --loss ce --gamma 0.0 \
  --seed 42 --epochs 1 --patience 15 --batch-size "$BATCH" --grad-accum 1 --num-workers 8 --amp bf16 \
  --data-root "$DATA_ROOT/Jiandu_Core_254" --manifest "$MANIFEST" \
  --ckpt-dir "checkpoints/exp_001b_smoke/dinov2_b14_last4" --outdir "$NPZ_REL" \
  --smoke --max-steps 4 --resume auto 2>&1 | tee "$OUT_REL/logs/smoke_resume.log"
grep -q "\[resume\] 从" "$OUT_REL/logs/smoke_resume.log" && say "resume 自检通过" || say "WARN resume 自检未命中"

# ---- 延迟/显存基准 ----
for a in resnet50 convnext_base swin_base clip_vitb16 dinov2_b14_full dinov2_b14_last4; do
  python scripts/bench_latency.py --arch "$a" --out "$OUT_REL/latency_${a}.json" \
    2>&1 | tail -2 | tee -a "$OUT_REL/logs/latency.log"
done

# ---- R2~R7 六组 FULL ----
run_full() {
  local arch="$1" exp="$2"
  say "---- FULL $exp (arch=$arch, bs=$BATCH × accum=$ACCUM = 128) ----"
  torchrun --nproc_per_node=1 --master_port=29610 train_baseline.py \
    --arch "$arch" --exp-name "$exp" --train-split train_full --loss ce --gamma 0.0 --seed 42 \
    --epochs "$EPOCHS" --patience 15 --batch-size "$BATCH" --grad-accum "$ACCUM" \
    --num-workers 8 --amp bf16 \
    --data-root "$DATA_ROOT/Jiandu_Core_254" --manifest "$MANIFEST" \
    --ckpt-dir "checkpoints/exp_001b/$exp" --outdir "$NPZ_REL" \
    --resume auto --export-logits 2>&1 | tee "$OUT_REL/logs/${exp}.log"
  local rc=${PIPESTATUS[0]}
  echo "{\"stage\":\"full\",\"exp\":\"$exp\",\"arch\":\"$arch\",\"rc\":$rc}" >> "$OUT_REL/logs/runs.jsonl"
  say "FULL $exp rc=$rc"
  cp -f "$NPZ_REL/metrics_${exp}.json" "$OUT_REL/metrics_${exp}.json" 2>/dev/null || true
}

run_full resnet50        B_resnet50
run_full convnext_base   B_convnext_b
run_full swin_base       B_swin_b
run_full clip_vitb16     B_clip_vitb16
run_full dinov2_b14_full B_dinov2_full
run_full dinov2_b14_last4 B_dinov2_last4_bs128

# ---- 汇总 ----
say "---- 汇总 + Cluster Bootstrap ----"
python scripts/summarize_benchmark.py \
  --outdir "$OUT_REL" --npz-dir "$NPZ_REL" --baseline A0_100_nostop \
  --model B_resnet50:resnet50 --model B_convnext_b:convnext_base --model B_swin_b:swin_base \
  --model B_clip_vitb16:clip_vitb16 --model B_dinov2_full:dinov2_b14_full \
  --model B_dinov2_last4_bs128:dinov2_b14_last4 \
  2>&1 | tee "$OUT_REL/logs/summary.log"
say "summary rc=$?"
say "===== exp_001b backbone benchmark done ====="
