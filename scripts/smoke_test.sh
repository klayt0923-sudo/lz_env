#!/usr/bin/env bash
# =============================================================================
# smoke_test.sh —— 预约时段前必须跑通的 2-step 冒烟测试
#
# 目的：把「Debug 时间」压到非占用卡时段。冒烟只做一件事——用极小步数把
#       数据加载 → 前向 → 反向 → 优化器 step → 验证 → 存 checkpoint 全链路走一遍，
#       确认没有语法 / 维度 / OOM 报错，然后才允许开正式全量训练（AGENT_RULES 铁律 2）。
#
# 用法：
#   bash scripts/smoke_test.sh --exp E001 --config configs/exp_001.yaml --gpu 2
#   bash scripts/smoke_test.sh --exp E001 --train-cmd "python -m src.train" --module src.train
#   bash scripts/smoke_test.sh --exp E001 --dry-run          # 只打印将要执行的命令
#
# 产物：
#   experiments/<E>/logs/smoke_<时间戳>.log        完整日志
#   experiments/<E>/logs/smoke_result_<时间戳>.json 结构化结论（make_receipt.py 会读）
#
# 退出码：0 = PASS；1 = FAIL；2 = 环境不满足（GPU 被占用、缺参数等）
# =============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

EXP=""
CONFIG=""
TRAIN_CMD="${TRAIN_CMD:-python src/train.py}"
MODULE=""
SRC_DIR="src"
GPU=""
CKPT_DIR=""
STEPS="2"
LIMIT_TRAIN="8"
LIMIT_DEV="8"
MAX_USED_MB="${SMOKE_MAX_USED_MB:-2000}"
ALLOW_BUSY=0
DRY_RUN=0
EXTRA_ARGS=()

die()   { echo "ERROR: $*" >&2; exit 2; }
info()  { echo "[smoke] $*"; }
usage() { sed -n '3,28p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --exp)         EXP="$2"; shift 2 ;;
    --config)      CONFIG="$2"; shift 2 ;;
    --train-cmd)   TRAIN_CMD="$2"; shift 2 ;;
    --module)      MODULE="$2"; shift 2 ;;
    --src-dir)     SRC_DIR="$2"; shift 2 ;;
    --gpu)         GPU="$2"; shift 2 ;;
    --ckpt-dir)    CKPT_DIR="$2"; shift 2 ;;
    --steps)       STEPS="$2"; shift 2 ;;
    --limit-train) LIMIT_TRAIN="$2"; shift 2 ;;
    --limit-dev)   LIMIT_DEV="$2"; shift 2 ;;
    --max-used-mb) MAX_USED_MB="$2"; shift 2 ;;
    --allow-busy)  ALLOW_BUSY=1; shift ;;
    --dry-run)     DRY_RUN=1; shift ;;
    -h|--help)     usage ;;
    --)            shift; EXTRA_ARGS=("$@"); break ;;
    *)             die "未知参数：$1（--help 查看用法）" ;;
  esac
done

[[ -n "$EXP" ]] || die "必须指定 --exp（如 E001 或 experiments/E001）"
EXP_DIR="${EXP}"
[[ -d "${REPO_ROOT}/${EXP_DIR}" ]] || EXP_DIR="experiments/${EXP}"
[[ -d "${REPO_ROOT}/${EXP_DIR}" ]] || die "找不到实验目录：${EXP}"
EXP_ID="$(basename "${EXP_DIR}")"
LOG_DIR="${REPO_ROOT}/${EXP_DIR}/logs"
mkdir -p "$LOG_DIR"
TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_DIR}/smoke_${TS}.log"
JSON_FILE="${LOG_DIR}/smoke_result_${TS}.json"

[[ -n "$GPU" ]] && export CUDA_VISIBLE_DEVICES="$GPU"

# ---------- GPU 占用检查：预约前不该在别人占用的卡上试 ----------
gpu_note="未检测"
if command -v nvidia-smi >/dev/null 2>&1; then
  used_mb="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${GPU:-0}" 2>/dev/null | tr -d ' ' | head -1)"
  if [[ -n "${used_mb:-}" ]]; then
    gpu_note="${used_mb} MiB 已用"
    if (( used_mb > MAX_USED_MB )) && [[ "$ALLOW_BUSY" -eq 0 ]]; then
      echo "ERROR: GPU ${GPU:-0} 已用 ${used_mb} MiB > 阈值 ${MAX_USED_MB} MiB，疑似被占用。" >&2
      echo "       换一张空闲卡，或确认是你自己的进程后加 --allow-busy。" >&2
      exit 2
    fi
  fi
fi

info "实验=${EXP_ID}  GPU=${CUDA_VISIBLE_DEVICES:-未指定}  (${gpu_note})"
info "步数=${STEPS}  limit_train=${LIMIT_TRAIN}  limit_dev=${LIMIT_DEV}"

# ---------- S1: 语法 / 导入检查 ----------
s1_pass=0; s1_detail="未执行（未指定 --module / --src-dir 下无 .py）"
if [[ -n "$MODULE" ]]; then
  if PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" python -c "import ${MODULE}" >/dev/null 2>&1; then
    s1_pass=1; s1_detail="import ${MODULE} OK"
  else
    s1_detail="import ${MODULE} 失败"
  fi
elif [[ -d "${REPO_ROOT}/${SRC_DIR}" ]]; then
  py_files="$(find "${REPO_ROOT}/${SRC_DIR}" -name '*.py' -type f 2>/dev/null | head -200)"
  if [[ -n "$py_files" ]]; then
    # shellcheck disable=SC2086
    if python -m py_compile $py_files 2>/dev/null; then
      s1_pass=1; s1_detail="py_compile 通过（$(echo "$py_files" | wc -l | tr -d ' ') 个文件）"
    else
      s1_detail="py_compile 失败（存在语法错误）"
    fi
  fi
fi

# ---------- 组装训练命令 ----------
CMD="${TRAIN_CMD}"
[[ -n "$CONFIG" ]] && CMD="${CMD} --config ${CONFIG}"

# 续训逻辑：冒烟测试永远从头，避免污染真实 checkpoint
RESUME_ARGS="--resume off"
if [[ "${TRAIN_CMD}" == *"train"* ]]; then
  CMD="${CMD} --max-steps ${STEPS} --limit-train ${LIMIT_TRAIN} --limit-dev ${LIMIT_DEV} ${RESUME_ARGS}"
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD="${CMD} $(printf '%q ' "${EXTRA_ARGS[@]}")"
fi

info "命令：${CMD}"
if [[ "$DRY_RUN" -eq 1 ]]; then
  info "--dry-run：不执行"
  exit 0
fi

# ---------- 执行 ----------
start_epoch="$(date +%s)"
{
  echo "===== SMOKE TEST ${EXP_ID} @ $(date -Is) ====="
  echo "CMD: ${CMD}"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
  echo "-----------------------------------------------"
} > "$LOG_FILE"

# shellcheck disable=SC2086
( cd "${REPO_ROOT}" && eval "${CMD}" ) 2>&1 | tee -a "$LOG_FILE"
rc="${PIPESTATUS[0]}"
dur="$(( $(date +%s) - start_epoch ))"

# ---------- 结果判定 ----------
s3_pass=1; s3_detail="无 shape/size mismatch"
grep -qiE 'shape mismatch|size mismatch|expected .* got|dimension' "$LOG_FILE" && { s3_pass=0; s3_detail="检测到维度不匹配"; }

s4_pass=1; s4_detail="无 OOM"
if grep -qiE 'out of memory|OutOfMemoryError' "$LOG_FILE"; then s4_pass=0; s4_detail="检测到 CUDA OOM"; fi

s2_pass=0; s2_detail="日志中未看到 batch/样本相关输出"
grep -qiE 'batch|sample|dataloader|loaded .* (images|samples)' "$LOG_FILE" && { s2_pass=1; s2_detail="数据加载有输出"; }

s5_pass=0; s5_detail="未指定 --ckpt-dir"
if [[ -n "$CKPT_DIR" ]]; then
  if compgen -G "${REPO_ROOT}/${CKPT_DIR}/*" >/dev/null 2>&1 || compgen -G "${CKPT_DIR}/*" >/dev/null 2>&1; then
    s5_pass=1; s5_detail="checkpoint 已写出"
  else
    s5_detail="20 步内未写出 checkpoint（可能每 N 步才存）"
  fi
fi

s6_pass=0; s6_detail="未看到评测/指标输出"
grep -qiE 'eval|metric|accuracy|acc=|f1|dev' "$LOG_FILE" && { s6_pass=1; s6_detail="评测链路有输出"; }

s7_pass=0; s7_detail="需人工验证（--resume auto 接力）"

trace_pass=1
grep -q 'Traceback (most recent call last)' "$LOG_FILE" && trace_pass=0

fatal=0
(( rc != 0 )) && fatal=1
(( trace_pass == 0 )) && fatal=1
(( s3_pass == 0 )) && fatal=1
(( s4_pass == 0 )) && fatal=1

if (( fatal == 0 )); then
  verdict="PASS"
else
  verdict="FAIL"
fi

cat > "$JSON_FILE" <<JSON
{
  "exp": "${EXP_ID}",
  "timestamp": "$(date -Is)",
  "verdict": "${verdict}",
  "pass": $([[ "$verdict" == "PASS" ]] && echo true || echo false),
  "exit_code": ${rc},
  "duration_sec": ${dur},
  "gpu": "${CUDA_VISIBLE_DEVICES:-}",
  "steps": ${STEPS},
  "command": $(printf '%s' "${CMD}" | python -c 'import json,sys;print(json.dumps(sys.stdin.read()))' 2>/dev/null || echo '""'),
  "log": "${LOG_DIR#${REPO_ROOT}/}/$(basename "${LOG_FILE}")",
  "checks": [
    {"id": "S1", "name": "语法/导入", "pass": $([[ $s1_pass -eq 1 ]] && echo true || echo false), "detail": $(printf '%s' "$s1_detail" | python -c 'import json,sys;print(json.dumps(sys.stdin.read()))')},
    {"id": "S2", "name": "数据加载", "pass": $([[ $s2_pass -eq 1 ]] && echo true || echo false), "detail": $(printf '%s' "$s2_detail" | python -c 'import json,sys;print(json.dumps(sys.stdin.read()))')},
    {"id": "S3", "name": "维度对齐", "pass": $([[ $s3_pass -eq 1 ]] && echo true || echo false), "detail": $(printf '%s' "$s3_detail" | python -c 'import json,sys;print(json.dumps(sys.stdin.read()))')},
    {"id": "S4", "name": "显存/无 OOM", "pass": $([[ $s4_pass -eq 1 ]] && echo true || echo false), "detail": $(printf '%s' "$s4_detail" | python -c 'import json,sys;print(json.dumps(sys.stdin.read()))')},
    {"id": "S5", "name": "checkpoint 写出", "pass": $([[ $s5_pass -eq 1 ]] && echo true || echo false), "detail": $(printf '%s' "$s5_detail" | python -c 'import json,sys;print(json.dumps(sys.stdin.read()))')},
    {"id": "S6", "name": "评测链路", "pass": $([[ $s6_pass -eq 1 ]] && echo true || echo false), "detail": $(printf '%s' "$s6_detail" | python -c 'import json,sys;print(json.dumps(sys.stdin.read()))')},
    {"id": "S7", "name": "断点续训", "pass": $([[ $s7_pass -eq 1 ]] && echo true || echo false), "detail": "$s7_detail"}
  ]
}
JSON

# 最新一份结论同步到实验目录根部，便于随分支入库（logs/ 被 gitignore）
cp -f "$JSON_FILE" "${REPO_ROOT}/${EXP_DIR}/smoke_result.json" 2>/dev/null || true

{
  echo "-----------------------------------------------"
  echo "SMOKE CHECKS: S1=$s1_pass S2=$s2_pass S3=$s3_pass S4=$s4_pass S5=$s5_pass S6=$s6_pass S7=$s7_pass"
  echo "EXIT=${rc} DURATION=${dur}s"
  echo "SMOKE: ${verdict}"
} | tee -a "$LOG_FILE"

echo
if [[ "$verdict" == "PASS" ]]; then
  info "✅ 冒烟通过，可以进预约时段跑全量："
  echo "     bash scripts/run_and_shutdown.sh --exp ${EXP_ID} --config ${CONFIG:-<config>} --gpu ${CUDA_VISIBLE_DEVICES:-0}"
else
  info "❌ 冒烟失败。先看日志定位（不要占着算力 Debug）："
  echo "     tail -n 80 ${LOG_FILE}"
  echo "     ${JSON_FILE}"
fi
exit $([[ "$verdict" == "PASS" ]] && echo 0 || echo 1)
