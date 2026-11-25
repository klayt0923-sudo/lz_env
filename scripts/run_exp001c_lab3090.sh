#!/usr/bin/env bash
# =============================================================================
# run_exp001c_lab3090.sh —— exp_001c 全流程（lab-3090，GPU1 单卡）
#   Step1 P0 审计（闸门 1） → Step2 4 个 2024–2025 新骨干 SMOKE+FULL（闸门 2）
#   → Step3 A0_80_full×3 种子 + 折外混淆图 + Level3 近重复审计
# 红线：只用 GPU1；不包含任何关机/重启指令；GPU0 不碰。
# =============================================================================
set -uo pipefail

REPO="$HOME/data/LZ/repo"
OUT_REL="experiments/exp_001c_audit_modern_baselines_a080"
NPZ_REL="experiments/exp_001_jiandu_baseline"
MANIFEST="experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz"
MANIFEST_SHA="0a03b4828f6201bbe2e6fed84c37e16233fa53478acceab4fd58370cf7348178"
VETO="0.7690"          # 闸门 2 阈值：B_dinov2_full val Macro-F1 0.7640 + 0.5pp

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

say "===== exp_001c start ====="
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

# ---------------- Step 1：P0 审计 ----------------
say "---- Step1 P0 审计 ----"
python scripts/audit_exp001b_p0.py --outdir "$OUT_REL" 2>&1 | tee "$OUT_REL/logs/step1_audit.log"
RC1=${PIPESTATUS[0]}
say "Step1 rc=$RC1"
if [[ $RC1 -ne 0 ]]; then
  say "!! 闸门 1：审计失败（rc=$RC1），停止后续训练并上报"
  echo "GATE1_FAILED" > "$OUT_REL/GATE1_FAILED"
  exit 4
fi

# ---------------- Step 2：新骨干 SMOKE + FULL ----------------
run_smoke() {
  local arch="$1"
  say "---- SMOKE $arch ----"
  torchrun --nproc_per_node=1 --master_port=29701 train_baseline.py \
    --arch "$arch" --exp-name "SMOKE_$arch" --train-split train_full --loss ce --gamma 0.0 \
    --seed 42 --epochs 1 --patience 15 --batch-size 32 --grad-accum 1 --num-workers 8 --amp bf16 \
    --data-root "$DATA_ROOT/Jiandu_Core_254" --manifest "$MANIFEST" \
    --ckpt-dir "checkpoints/exp_001c_smoke/$arch" --outdir "$NPZ_REL" \
    --smoke --max-steps 20 2>&1 | tee "$OUT_REL/logs/smoke_$arch.log"
  say "SMOKE $arch rc=${PIPESTATUS[0]}"
}

run_full() {
  local arch="$1" exp="$2" split="$3" seed="$4" epochs="${5:-15}"
  say "---- FULL $exp (arch=$arch split=$split seed=$seed) ----"
  torchrun --nproc_per_node=1 --master_port=29710 train_baseline.py \
    --arch "$arch" --exp-name "$exp" --train-split "$split" --loss ce --gamma 0.0 --seed "$seed" \
    --epochs "$epochs" --patience 15 --batch-size 32 --grad-accum 4 --num-workers 8 --amp bf16 \
    --data-root "$DATA_ROOT/Jiandu_Core_254" --manifest "$MANIFEST" \
    --ckpt-dir "checkpoints/exp_001c/$exp" --outdir "$NPZ_REL" \
    --resume auto --export-logits 2>&1 | tee "$OUT_REL/logs/${exp}.log"
  local rc=${PIPESTATUS[0]}
  echo "{\"exp\":\"$exp\",\"arch\":\"$arch\",\"split\":\"$split\",\"seed\":$seed,\"rc\":$rc}" >> "$OUT_REL/logs/runs.jsonl"
  cp -f "$NPZ_REL/metrics_${exp}.json" "$OUT_REL/metrics_${exp}.json" 2>/dev/null || true
  say "FULL $exp rc=$rc"
}

for a in mambaout_base siglip2_vitb16 eva02_base dinov2_reg4_full; do
  run_smoke "$a"
done

run_full mambaout_base   B_mambaout_b   train_full 42
run_full siglip2_vitb16  B_siglip2_b16  train_full 42
run_full eva02_base      B_eva02_b      train_full 42
run_full dinov2_reg4_full B_dinov2_reg4 train_full 42

# ---------------- 闸门 2：val_model Macro-F1 判定 ----------------
say "---- 闸门 2：val_model Macro-F1 判定（阈值 $VETO）----"
python - "$OUT_REL" "$VETO" <<'PY' 2>&1 | tee -a "$LOG"
import json, sys
from pathlib import Path
out = Path(sys.argv[1]); veto = float(sys.argv[2])
base = 0.7640
tripped = []
rows = []
for f in sorted(out.glob("metrics_B_*.json")):
    d = json.loads(f.read_text(encoding="utf-8"))
    v = (d.get("val_model") or {}).get("balanced_macro_f1")
    if v is None:
        continue
    rows.append((d.get("exp_name"), v))
    if v > veto:
        tripped.append((d.get("exp_name"), v))
for name, v in rows:
    flag = ">VETO" if v > veto else ""
    print(f"  {name:20s} val_macro_f1={v:.4f} (Δ vs dinov2_full {v - base:+.4f}) {flag}")
print(json.dumps({"baseline": base, "veto": veto,
                  "tripped": [{"exp": n, "val_macro_f1": v} for n, v in tripped],
                  "all": [{"exp": n, "val_macro_f1": v} for n, v in rows]}, ensure_ascii=False))
if tripped:
    (out / "GATE2_TRIGGERED.json").write_text(json.dumps(
        {"reason": "new backbone val_model Macro-F1 exceeds B_dinov2_full + 0.5pp",
         "tripped": [{"exp": n, "val_macro_f1": v} for n, v in tripped]}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    sys.exit(9)
PY
RC2=${PIPESTATUS[0]}
say "Gate2 rc=$RC2"
if [[ $RC2 -eq 9 ]]; then
  say "!! 闸门 2 触发：暂停 Step3 并上报"
  exit 0
fi

# ---------------- Step 3：A0_80_full ×3 + 混淆图 + Level3 ----------------
say "---- Step3 A0_80_full 三种子 ----"
run_full dinov2_b14_full A0_80_full_s42   train_backbone 42
run_full dinov2_b14_full A0_80_full_s3407 train_backbone 3407
run_full dinov2_b14_full A0_80_full_s2026 train_backbone 2026

say "---- Step3 折外混淆图 ----"
python scripts/build_oof_confusion_graph.py \
  --seed-exp A0_80_full_s42 --seed-exp A0_80_full_s3407 --seed-exp A0_80_full_s2026 \
  --src-dir "$NPZ_REL" --out "$OUT_REL/oof_confusion_graph_A0_80_full.json" \
  2>&1 | tee "$OUT_REL/logs/step3_oof_graph.log"
say "graph rc=$?"

say "---- Step3 Level3 DINOv2 近重复审计 ----"
python data/audit_dinov2_neardup.py \
  --root "$DATA_ROOT/Jiandu_Core_254" \
  --out "$OUT_REL/level3_dinov2_candidates.csv" \
  --device cuda:0 --batch-size 128 --topk 1000 --cos-threshold 0.98 \
  2>&1 | tee "$OUT_REL/logs/step3_level3.log"
say "level3 rc=$?"
cp -f "$OUT_REL/level3_dinov2_candidates.json" "$OUT_REL/" 2>/dev/null || true

say "===== exp_001c done ====="
