#!/usr/bin/env bash
# =============================================================================
# run_exp001_lab3090.sh —— exp_001 GlyphProbe Phase 1 一键上机脚本（2×RTX 3090）
#
# 流程：环境检查 → nvidia-smi 双卡空闲闸门 → 清单 SHA256 校验 → SMOKE（20 步 + 断点续训自检）
#       → 顺序跑 4 组 FULL（A0_100 / A1_100 / A1_80_s42 / A1_80_s3407）→ 汇总 JSON
#
# 红线：
#   * 只使用 CUDA_VISIBLE_DEVICES=0,1，占用 >2 GiB 直接中止，绝不抢卡；
#   * **本脚本不含、也不允许添加任何关机/重启命令**（lab-3090 多人共享，见 AGENT_RULES §1 红线）；
#   * 冒烟未通过绝不进入 FULL。
#
# 用法：
#   bash scripts/run_exp001_lab3090.sh                 # 全套（smoke + 4 组 full）
#   bash scripts/run_exp001_lab3090.sh --smoke-only    # 只跑冒烟
#   bash scripts/run_exp001_lab3090.sh --skip-smoke    # 跳过冒烟（不推荐）
#   DATA_ROOT=/data/lz bash scripts/run_exp001_lab3090.sh
# =============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}" || exit 2

GPUS="${GPUS:-0,1}"
NPROC="${NPROC:-2}"
CONDA_ENV="${CONDA_ENV:-}"
DATA_ROOT="${DATA_ROOT:-}"
MANIFEST="${MANIFEST:-experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz}"
MANIFEST_SHA="${MANIFEST_SHA:-0a03b4828f6201bbe2e6fed84c37e16233fa53478acceab4fd58370cf7348178}"
CKPT_ROOT="${CKPT_ROOT:-checkpoints/exp_001}"
OUT_ROOT="${OUT_ROOT:-experiments/exp_001_jiandu_baseline}"
EPOCHS="${EPOCHS:-15}"
BATCH="${BATCH:-32}"
ACCUM="${ACCUM:-2}"
WORKERS="${WORKERS:-8}"
AMP="${AMP:-bf16}"
MAX_GPU_MEM_MB="${MAX_GPU_MEM_MB:-2048}"
SMOKE_STEPS="${SMOKE_STEPS:-20}"

SMOKE_ONLY=0
SKIP_SMOKE=0
for a in "$@"; do
  case "$a" in
    --smoke-only) SMOKE_ONLY=1 ;;
    --skip-smoke) SKIP_SMOKE=1 ;;
    -h|--help) sed -n '2,26p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "ERROR: 未知参数 $a" >&2; exit 2 ;;
  esac
done

info() { echo "[exp001] $*"; }
die()  { echo "[exp001][ERROR] $*" >&2; exit 2; }

# --------------------------------------------------------------------------- #
# 0) 环境
# --------------------------------------------------------------------------- #
if [[ -n "$CONDA_ENV" ]]; then
  # shellcheck disable=SC1091
  source "$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh" 2>/dev/null || true
  conda activate "$CONDA_ENV" || die "conda activate ${CONDA_ENV} 失败"
  info "conda env = ${CONDA_ENV}"
fi
[[ -n "$DATA_ROOT" ]] || die "未设置 \$DATA_ROOT（禁止硬编码绝对路径）"
[[ -d "${DATA_ROOT}/Jiandu_Core_254" ]] || die "找不到 ${DATA_ROOT}/Jiandu_Core_254"
[[ -f "$MANIFEST" ]] || die "找不到清单 ${MANIFEST}"
export CUDA_VISIBLE_DEVICES="$GPUS"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

mkdir -p "$CKPT_ROOT" "$OUT_ROOT/logs"
info "DATA_ROOT=${DATA_ROOT} (数据集: ${DATA_ROOT}/Jiandu_Core_254) GPUS=${GPUS} NPROC=${NPROC} manifest=${MANIFEST}"

# --------------------------------------------------------------------------- #
# 1) 清单 SHA256（解压态权威口径）
# --------------------------------------------------------------------------- #
ACTUAL_SHA="$(python - <<PY
import gzip, hashlib
p = r"${MANIFEST}"
op = gzip.open if p.endswith(".gz") else open
h = hashlib.sha256()
with op(p, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
print(h.hexdigest())
PY
)"
[[ "$ACTUAL_SHA" == "$MANIFEST_SHA" ]] || die "清单 SHA256 不符：actual=${ACTUAL_SHA} expected=${MANIFEST_SHA}"
info "✅ 清单 SHA256 校验通过：${ACTUAL_SHA:0:16}…"

# --------------------------------------------------------------------------- #
# 2) GPU 闸门（每张卡已用显存必须 < 2 GiB）
# --------------------------------------------------------------------------- #
command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi 不可用"
IFS=',' read -r -a GPU_ARR <<< "$GPUS"
for g in "${GPU_ARR[@]}"; do
  used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" 2>/dev/null | tr -d ' ' | head -1)"
  [[ -n "$used" ]] || die "读不到 GPU $g 状态"
  info "GPU $g 已用 ${used} MiB"
  if (( used > MAX_GPU_MEM_MB )); then
    die "GPU $g 已被占用 ${used} MiB（>${MAX_GPU_MEM_MB} MiB）——严禁抢卡，等空档再来"
  fi
done
info "✅ 双卡空闲检查通过"

# --------------------------------------------------------------------------- #
# 3) SMOKE：20 步 + checkpoint + 断点续训自检
# --------------------------------------------------------------------------- #
run_torchrun() {
  local exp="$1"; shift
  torchrun --nproc_per_node="$NPROC" --master_port="${MASTER_PORT:-29531}" \
    train_baseline.py --exp-name "$exp" --data-root "${DATA_ROOT}/Jiandu_Core_254" --manifest "$MANIFEST" \
    --ckpt-dir "${CKPT_ROOT}/${exp}" --outdir "$OUT_ROOT" \
    "$@"
}

smoke_pass=1
if [[ "$SKIP_SMOKE" -eq 0 ]]; then
  SMOKE_CKPT="${CKPT_ROOT}/SMOKE"
  rm -rf "$SMOKE_CKPT"
  info "── SMOKE 1/2：跑 ${SMOKE_STEPS} 步并保存 checkpoint"
  run_torchrun SMOKE --train-split train_backbone --loss logit_adjusted --gamma 1.0 \
    --seed 42 --epochs 1 --batch-size "$BATCH" --grad-accum 1 --num-workers "$WORKERS" \
    --amp "$AMP" --smoke --max-steps "$SMOKE_STEPS" 2>&1 | tee "$OUT_ROOT/logs/smoke_1.log"
  [[ "${PIPESTATUS[0]}" -eq 0 ]] || smoke_pass=0
  [[ -f "${SMOKE_CKPT}/last.pt" ]] || { info "❌ SMOKE 未写出 last.pt"; smoke_pass=0; }

  if [[ "$smoke_pass" -eq 1 ]]; then
    info "── SMOKE 2/2：--resume auto 再跑 4 步，验证续训"
    run_torchrun SMOKE --train-split train_backbone --loss logit_adjusted --gamma 1.0 \
      --seed 42 --epochs 1 --batch-size "$BATCH" --grad-accum 1 --num-workers "$WORKERS" \
      --amp "$AMP" --smoke --max-steps 4 --resume auto 2>&1 | tee "$OUT_ROOT/logs/smoke_2.log"
    [[ "${PIPESTATUS[0]}" -eq 0 ]] || smoke_pass=0
    grep -q "\[resume\] 从" "$OUT_ROOT/logs/smoke_2.log" || { info "❌ 未检测到续训日志"; smoke_pass=0; }
  fi

  if [[ "$smoke_pass" -eq 1 ]]; then
    info "✅ SMOKE 通过"
  else
    die "SMOKE 未通过，禁止进入 FULL（日志：$OUT_ROOT/logs/smoke_*.log）"
  fi
fi

if [[ "$SMOKE_ONLY" -eq 1 ]]; then
  info "仅冒烟模式，结束"
  exit 0
fi

# --------------------------------------------------------------------------- #
# 4) FULL：4 组实验
# --------------------------------------------------------------------------- #
run_full() {
  local exp="$1" split="$2" loss="$3" gamma="$4" seed="$5"
  info "── FULL ${exp}（split=${split}, loss=${loss}, γ=${gamma}, seed=${seed}）"
  local t0; t0=$(date +%s)
  run_torchrun "$exp" --train-split "$split" --loss "$loss" --gamma "$gamma" --seed "$seed" \
    --epochs "$EPOCHS" --batch-size "$BATCH" --grad-accum "$ACCUM" --num-workers "$WORKERS" \
    --amp "$AMP" --resume auto --export-logits 2>&1 | tee "$OUT_ROOT/logs/${exp}.log"
  local rc="${PIPESTATUS[0]}"
  local t1; t1=$(date +%s)
  echo "{\"exp\":\"${exp}\",\"rc\":${rc},\"minutes\":$(( (t1 - t0) / 60 ))}" >> "$OUT_ROOT/logs/summary.jsonl"
  [[ "$rc" -eq 0 ]] || info "⚠️ ${exp} 退出码 ${rc}（已记录，继续下一组）"
}

run_full A0_100      train_full     ce             0.0  42
run_full A1_100      train_full     logit_adjusted 1.0  42
run_full A1_80_s42   train_backbone logit_adjusted 1.0  42
run_full A1_80_s3407 train_backbone logit_adjusted 1.0  3407

# --------------------------------------------------------------------------- #
# 5) 汇总
# --------------------------------------------------------------------------- #
python - <<PY
import json, glob, os
out = "${OUT_ROOT}"
rows = []
for p in sorted(glob.glob(os.path.join(out, "metrics_*.json"))):
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    tm = d.get("test_frozen", {})
    rows.append({
        "exp": d.get("exp_name"), "split": d.get("train_split"), "loss": d.get("loss"),
        "gamma": d.get("gamma"), "seed": d.get("seed"),
        "best_val_macro_f1": d.get("best_val_macro_f1"),
        "test_balanced_top1": tm.get("balanced_top1"),
        "test_balanced_macro_f1": tm.get("balanced_macro_f1"),
        "test_f1_tail": tm.get("f1_tail"),
        "peak_mem_gb": d.get("peak_mem_gb"), "elapsed_min": d.get("elapsed_min"),
    })
summary = os.path.join(out, "summary_final.json")
with open(summary, "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=2)
print(json.dumps(rows, ensure_ascii=False, indent=2))
print("summary →", summary)
PY

info "✅ 全部实验结束（全程未下发任何关机/重启指令）"
