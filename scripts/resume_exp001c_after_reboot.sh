#!/usr/bin/env bash
# =============================================================================
# resume_exp001c_after_reboot.sh —— 安全检查关机后的一键续跑
#   * 跳过已完成的实验（按 metrics_*.json 判定）
#   * B_eva02_b 用 --resume auto 从 last.pt（epoch 13）续训
#   * B_dinov2_reg4 全新训练
#   * 4 组齐后做闸门 2 判定
#   * 最后重跑 P0 审计刷新效率表（GFLOPs / latency / params）
# 红线：只用 GPU1；无任何关机/重启指令。
# =============================================================================
set -uo pipefail

REPO="$HOME/data/LZ/repo"
OUT_REL="experiments/exp_001c_audit_modern_baselines_a080"
NPZ_REL="experiments/exp_001_jiandu_baseline"
MANIFEST="experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz"
MANIFEST_SHA="0a03b4828f6201bbe2e6fed84c37e16233fa53478acceab4fd58370cf7348178"
VETO="0.7690"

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
LOG="$OUT_REL/logs/resume.log"
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

say "===== resume exp_001c after reboot ====="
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
say "manifest SHA ok"

USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 | tr -d ' ')
(( USED < 2048 )) || { say "FATAL GPU1 busy ${USED}MiB"; exit 3; }
say "GPU1 free (${USED}MiB)"

run_full() {
  local arch="$1" exp="$2"
  if [[ -f "$OUT_REL/metrics_${exp}.json" ]]; then
    say "SKIP $exp（已有 metrics）"
    return 0
  fi
  say "---- FULL $exp (arch=$arch, resume auto) ----"
  torchrun --nproc_per_node=1 --master_port=29820 train_baseline.py \
    --arch "$arch" --exp-name "$exp" --train-split train_full --loss ce --gamma 0.0 --seed 42 \
    --epochs 15 --patience 15 --batch-size 32 --grad-accum 4 --num-workers 8 --amp bf16 \
    --data-root "$DATA_ROOT/Jiandu_Core_254" --manifest "$MANIFEST" \
    --ckpt-dir "checkpoints/exp_001c/$exp" --outdir "$NPZ_REL" \
    --resume auto --export-logits 2>&1 | tee "$OUT_REL/logs/${exp}.log"
  local rc=${PIPESTATUS[0]}
  echo "{\"exp\":\"$exp\",\"arch\":\"$arch\",\"rc\":$rc,\"resumed\":true}" >> "$OUT_REL/logs/runs.jsonl"
  cp -f "$NPZ_REL/metrics_${exp}.json" "$OUT_REL/metrics_${exp}.json" 2>/dev/null || true
  say "FULL $exp rc=$rc"
}

# 已完成的会自动跳过；这里按依赖顺序列出 4 个
run_full mambaout_base    B_mambaout_b
run_full siglip2_vitb16   B_siglip2_b16
run_full eva02_base       B_eva02_b
run_full dinov2_reg4_full B_dinov2_reg4

# 闸门 2（强制校验 4 组都在）
say "---- 闸门 2 判定（要求 4 组 metrics 齐全）----"
python - "$OUT_REL" "$VETO" <<'PY' 2>&1 | tee -a "$LOG"
import json, sys
from pathlib import Path
out = Path(sys.argv[1]); veto = float(sys.argv[2]); base = 0.7640
need = ["B_mambaout_b", "B_siglip2_b16", "B_eva02_b", "B_dinov2_reg4"]
rows, missing = [], []
for n in need:
    f = out / f"metrics_{n}.json"
    if not f.is_file():
        missing.append(n); continue
    d = json.loads(f.read_text(encoding="utf-8"))
    v = (d.get("val_model") or {}).get("balanced_macro_f1")
    rows.append((n, v))
for n, v in rows:
    print(f"  {n:20s} val_macro_f1={v:.4f} (Δ vs dinov2_full {v-base:+.4f}) {'>VETO' if v>veto else ''}")
tripped = [{"exp": n, "val_macro_f1": v} for n, v in rows if v and v > veto]
res = {"baseline": base, "veto": veto, "rows": [{"exp": n, "val_macro_f1": v} for n, v in rows],
       "missing": missing, "tripped": tripped}
(out / "gate2_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False))
if missing:
    print(f"!! 闸门 2 无法判定：缺 {missing}")
    sys.exit(7)
print("GATE2 " + ("TRIGGERED -> 暂停并上报" if tripped else "PASSED"))
PY
say "Gate2 rc=$?"

# 刷新 P0 审计（效率表含修正后的 dinov2_reg4_full）
say "---- 重跑 P0 审计刷新效率表 ----"
python scripts/audit_exp001b_p0.py --outdir "$OUT_REL" 2>&1 | tee "$OUT_REL/logs/audit_refresh.log" | tail -20
say "audit rc=$?"

say "===== resume done ====="
