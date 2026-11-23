#!/usr/bin/env bash
# =============================================================================
# run_and_shutdown.sh —— AutoDL / 实验室 远程自包含长实验启动脚本
#
# 一句话：**训练 → 自动回执 → 自动提交推送 → 自动关机止损**，成功失败都执行收尾。
#          专治两种烧钱场景：① 半夜跑完空扣费 ② 本地合盖断 SSH 导致回执没写。
#
# 用法（在远程机器上，建议 tmux 内执行；本地请用 scripts/launch_remote.sh 派活）：
#   bash scripts/run_and_shutdown.sh --exp E001 --config configs/exp_001.yaml
#   bash scripts/run_and_shutdown.sh --exp E001 --config configs/exp_001.yaml --gpu 2 --no-shutdown
#   bash scripts/run_and_shutdown.sh --exp E001 --config configs/exp_001.yaml --dry-run
#
# 关键行为：
#   1. 自动续训：默认 --resume auto，捞 checkpoints/<E>/ 下最新存档无损接力（可用 --no-resume 关掉）。
#   2. 无条件收尾：训练正常结束、报错、被 Ctrl-C、被 kill 都会走 finish()。
#   3. 回执先落盘再推送：push 失败会重试 3 次；仍失败也不阻塞关机（回执已在本地仓库）。
#   4. 关机前留 15 秒缓冲，并在 logs/run_meta.json 记录关机决定，便于事后审计。
#
# 退出码：训练进程的退出码（收尾失败不影响该值）。
# =============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}" || exit 2

EXP=""
CONFIG=""
TRAIN_CMD="${TRAIN_CMD:-python src/train.py}"
GPU="${DSH_GPU:-}"
CKPT_DIR=""
LOG_PATH=""
RESUME_MODE="auto"
DO_PUSH=1
DO_SHUTDOWN=1
DRY_RUN=0
SHUTDOWN_DELAY="${SHUTDOWN_DELAY:-15}"
EXTRA_ARGS=()

info() { echo "[run] $*"; }
die()  { echo "ERROR: $*" >&2; exit 2; }
usage() { sed -n '3,26p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --exp)         EXP="$2"; shift 2 ;;
    --config)      CONFIG="$2"; shift 2 ;;
    --train-cmd)   TRAIN_CMD="$2"; shift 2 ;;
    --gpu)         GPU="$2"; shift 2 ;;
    --ckpt-dir)    CKPT_DIR="$2"; shift 2 ;;
    --log)         LOG_PATH="$2"; shift 2 ;;
    --resume)      RESUME_MODE="$2"; shift 2 ;;
    --no-resume)   RESUME_MODE="off"; shift ;;
    --no-push)     DO_PUSH=0; shift ;;
    --no-shutdown) DO_SHUTDOWN=0; shift ;;
    --dry-run)     DRY_RUN=1; DO_SHUTDOWN=0; DO_PUSH=0; shift ;;
    -h|--help)     usage ;;
    --)            shift; EXTRA_ARGS=("$@"); break ;;
    *)             die "未知参数：$1（--help 查看用法）" ;;
  esac
done

[[ -n "$EXP" ]] || die "必须指定 --exp"
EXP_DIR="${EXP}"; [[ -d "$EXP_DIR" ]] || EXP_DIR="experiments/${EXP}"
[[ -d "$EXP_DIR" ]] || die "找不到实验目录：${EXP}"
EXP_ID="$(basename "$EXP_DIR")"
LOG_DIR="${EXP_DIR}/logs"
mkdir -p "$LOG_DIR" "${CKPT_DIR:-checkpoints/${EXP_ID}}"
[[ -n "$CKPT_DIR" ]] || CKPT_DIR="checkpoints/${EXP_ID}"
[[ -n "$GPU" ]] && export CUDA_VISIBLE_DEVICES="$GPU"

TS="$(date +%Y%m%d_%H%M%S)"
[[ -n "$LOG_PATH" ]] || LOG_PATH="${LOG_DIR}/train_${TS}.log"
META="${LOG_DIR}/run_meta_${TS}.json"

RC=127
STARTED_AT="$(date -Is)"
FINISHED_AT=""
RECEIPT_RC=""
PUSH_STATUS="skipped"
SHUTDOWN_STATUS="skipped"

# --------------------------------------------------------------------------- #
# 续训参数解析（复用 ensure_resume.py，失败不阻塞训练）
# --------------------------------------------------------------------------- #
RESUME_ARG=""
if [[ "$RESUME_MODE" == "off" ]]; then
  RESUME_ARG="--resume off"
  info "续训：关闭（从头训练）"
else
  RESOLVED="$(python scripts/ensure_resume.py --ckpt-dir "$CKPT_DIR" --mode auto 2>/dev/null)"
  if [[ -n "$RESOLVED" ]]; then
    RESUME_ARG="--resume ${RESOLVED}"
    info "续训：auto → 从 ${RESOLVED} 接力"
  else
    RESUME_ARG="--resume off"
    info "续训：auto 未找到 checkpoint，从头训练"
  fi
fi

CMD="${TRAIN_CMD}"
[[ -n "$CONFIG" ]] && CMD="${CMD} --config ${CONFIG}"
CMD="${CMD} ${RESUME_ARG}"
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD="${CMD} $(printf '%q ' "${EXTRA_ARGS[@]}")"
fi

info "实验=${EXP_ID}  机器=$(hostname)  GPU=${CUDA_VISIBLE_DEVICES:-未指定}"
info "日志=${LOG_PATH}"
info "命令=${CMD}"

if [[ "$DRY_RUN" -eq 1 ]]; then
  info "--dry-run：不执行训练、不推送、不关机"
  echo "$CMD"
  exit 0
fi

# --------------------------------------------------------------------------- #
# 收尾：无论怎么结束都会执行一次
# --------------------------------------------------------------------------- #
finish() {
  local signal="${1:-EXIT}"
  FINISHED_AT="$(date -Is)"
  trap - EXIT INT TERM HUP   # 防止重入

  echo "===== FINISH (${signal}) rc=${RC} @ ${FINISHED_AT} =====" | tee -a "$LOG_PATH"

  # 1) 回执必须落盘（make_receipt 内部会读日志/commit/diff）
  if [[ -f "${EXP_DIR}/SPEC.md" || -f scripts/make_receipt.py ]]; then
    python scripts/make_receipt.py \
      --exp "$EXP_ID" \
      --log "$LOG_PATH" \
      --exit-code "$RC" \
      $( [[ "$DO_PUSH" -eq 1 ]] && echo "--commit-and-push" ) \
      2>&1 | tee -a "$LOG_PATH"
    RECEIPT_RC=$?
  else
    RECEIPT_RC="skipped"
  fi

  # 2) 显式记录推送结果（make_receipt 已尝试 push；这里只做审计标注）
  if [[ "$DO_PUSH" -eq 1 ]]; then
    if git status --porcelain | grep -q .; then
      PUSH_STATUS="dirty-working-tree（回执已提交，其余改动未提交）"
    else
      PUSH_STATUS="done-or-pending（见上方 make_receipt 输出）"
    fi
  fi

  # 3) 审计文件（不入库）
  cat > "$META" <<JSON
{
  "exp": "${EXP_ID}",
  "host": "$(hostname)",
  "gpu": "${CUDA_VISIBLE_DEVICES:-}",
  "command": $(printf '%s' "${CMD}" | python -c 'import json,sys;print(json.dumps(sys.stdin.read()))' 2>/dev/null || echo '""'),
  "started_at": "${STARTED_AT}",
  "finished_at": "${FINISHED_AT}",
  "exit_code": ${RC},
  "signal": "${signal}",
  "receipt_exit": "${RECEIPT_RC}",
  "push": "${PUSH_STATUS}",
  "shutdown": "${SHUTDOWN_STATUS}"
}
JSON

  # 4) 关机止损：绝不空烧
  if [[ "$DO_SHUTDOWN" -eq 1 ]]; then
    SHUTDOWN_STATUS="scheduled（${SHUTDOWN_DELAY}s 后）"
    info "训练结束，${SHUTDOWN_DELAY} 秒后关机止损。要取消请立刻执行：shutdown -c"
    sync
    sleep "$SHUTDOWN_DELAY"
    if command -v shutdown >/dev/null 2>&1; then
      shutdown -h now || sudo shutdown -h now || true
    else
      info "本机没有 shutdown 命令（可能是 AutoDL 无卡模式/容器），跳过"
      SHUTDOWN_STATUS="unsupported"
    fi
  else
    info "未开启自动关机（--no-shutdown 或 --dry-run）"
  fi

  exit "$RC"
}

trap 'RC=$?; finish EXIT' EXIT
trap 'RC=130; finish INT'  INT
trap 'RC=143; finish TERM' TERM
trap 'RC=129; finish HUP'  HUP

# --------------------------------------------------------------------------- #
# 正式训练（tee 保证本地断连也不丢日志）
# --------------------------------------------------------------------------- #
{
  echo "===== TRAIN START ${EXP_ID} @ ${STARTED_AT} ====="
  echo "HOST=$(hostname)  GPU=${CUDA_VISIBLE_DEVICES:-<unset>}"
  echo "CMD=${CMD}"
  echo "-----------------------------------------------"
} > "$LOG_PATH"

# shellcheck disable=SC2086
eval "${CMD}" 2>&1 | tee -a "$LOG_PATH"
RC="${PIPESTATUS[0]}"

echo "===== TRAIN END rc=${RC} @ $(date -Is) =====" | tee -a "$LOG_PATH"
exit "$RC"
