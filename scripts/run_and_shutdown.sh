#!/usr/bin/env bash
# =============================================================================
# run_and_shutdown.sh —— 远程自包含长实验启动脚本（AGENT_RULES §3.5）
#
# 一句话：**训练 → 提交前门禁 → 自动回执 → 提交推送 →（仅 AutoDL）强制关机**。
#          成功、报错、Ctrl-C、被 kill 都会走 finish()，不会留下“跑完了还在计费”的机器。
#
# 机器红线（脚本内置，不是靠记性）：
#   lab-3090   多人共享、免费预约 → **永不关机**，shutdown 请求会被直接拒绝
#   autodl-gpu 按小时计费         → 默认跑完 shutdown -h now
#
# 用法：
#   bash scripts/run_and_shutdown.sh --exp exp_001_baseline --config configs/exp_001.yaml --role autodl
#   bash scripts/run_and_shutdown.sh --exp exp_001_baseline --config configs/exp_001.yaml --role lab --gpu 2
#   bash scripts/run_and_shutdown.sh --exp exp_001_baseline --config configs/exp_001.yaml --dry-run
#
# 退出码：训练进程退出码（收尾失败不改写该值）。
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
CONDA_ENV="${CONDA_ENV:-}"
ROLE="${DSH_MACHINE_ROLE:-auto}"
DO_PUSH=1
DO_SHUTDOWN="auto"        # auto | on | off
DRY_RUN=0
SHUTDOWN_DELAY="${SHUTDOWN_DELAY:-15}"
EXTRA_ARGS=()

info() { echo "[run] $*"; }
warn() { echo "[run][WARN] $*" >&2; }
die()  { echo "ERROR: $*" >&2; exit 2; }
usage() { sed -n '3,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --exp)         EXP="$2"; shift 2 ;;
    --config)      CONFIG="$2"; shift 2 ;;
    --train-cmd)   TRAIN_CMD="$2"; shift 2 ;;
    --gpu)         GPU="$2"; shift 2 ;;
    --ckpt-dir)    CKPT_DIR="$2"; shift 2 ;;
    --log)         LOG_PATH="$2"; shift 2 ;;
    --conda-env)   CONDA_ENV="$2"; shift 2 ;;
    --role)        ROLE="$2"; shift 2 ;;
    --resume)      RESUME_MODE="$2"; shift 2 ;;
    --no-resume)   RESUME_MODE="off"; shift ;;
    --no-push)     DO_PUSH=0; shift ;;
    --shutdown)    DO_SHUTDOWN="on"; shift ;;
    --no-shutdown) DO_SHUTDOWN="off"; shift ;;
    --dry-run)     DRY_RUN=1; DO_SHUTDOWN="off"; DO_PUSH=0; shift ;;
    -h|--help)     usage ;;
    --)            shift; EXTRA_ARGS=("$@"); break ;;
    *)             die "未知参数：$1（--help 查看用法）" ;;
  esac
done

[[ -n "$EXP" ]] || die "必须指定 --exp（如 exp_001_baseline）"
EXP_DIR="${EXP}"; [[ -d "$EXP_DIR" ]] || EXP_DIR="experiments/${EXP}"
[[ -d "$EXP_DIR" ]] || die "找不到实验目录：${EXP}"
EXP_ID="$(basename "$EXP_DIR")"
LOG_DIR="${EXP_DIR}/logs"; mkdir -p "$LOG_DIR"
[[ -n "$CKPT_DIR" ]] || CKPT_DIR="checkpoints/${EXP_ID}"
mkdir -p "$CKPT_DIR"
[[ -n "$GPU" ]] && export CUDA_VISIBLE_DEVICES="$GPU"

# --------------------------------------------------------------------------- #
# 机器角色判定 + 安全阀（关机红线）
# --------------------------------------------------------------------------- #
HOSTNAME_SH="$(hostname 2>/dev/null || echo unknown)"
if [[ "$ROLE" == "auto" ]]; then
  case "${HOSTNAME_SH,,}:${REPO_ROOT,,}" in
    *lab*|*3090*)                       ROLE="lab" ;;
    *autodl*|*/root/autodl-tmp*)        ROLE="autodl" ;;
    *)                                  ROLE="unknown" ;;
  esac
fi
case "$ROLE" in
  lab)
    if [[ "$DO_SHUTDOWN" == "on" ]]; then
      warn "lab-3090 是多人共享预约服务器，AGENT_RULES §1 严禁关机/重启 —— 已强制忽略 --shutdown"
    fi
    DO_SHUTDOWN="off"
    ;;
  autodl)
    [[ "$DO_SHUTDOWN" == "auto" ]] && DO_SHUTDOWN="on"
    ;;
  *)
    if [[ "$DO_SHUTDOWN" == "auto" ]]; then
      warn "无法从主机名判定机器角色（hostname=${HOSTNAME_SH}），默认**不关机**；确认是 AutoDL 请加 --role autodl"
      DO_SHUTDOWN="off"
    fi
    ;;
esac

# --------------------------------------------------------------------------- #
# Conda 环境（远程必须显式激活，避免 base 环境依赖错乱）
# --------------------------------------------------------------------------- #
CONDA_PREFIX_CMD=""
if [[ -n "$CONDA_ENV" ]]; then
  CONDA_PREFIX_CMD="source \"\$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh\" && conda activate ${CONDA_ENV} && "
  info "Conda 环境：${CONDA_ENV}"
else
  warn "未指定 --conda-env，沿用当前 shell 环境（远程建议显式指定，如 --conda-env lz）"
fi
[[ -n "${DATA_ROOT:-}" ]] || warn "未检测到 \$DATA_ROOT，配置里的数据路径需自行保证（AGENT_RULES §1 禁止写死绝对路径）"

# --------------------------------------------------------------------------- #
# 续训参数解析
# --------------------------------------------------------------------------- #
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

CMD="${CONDA_PREFIX_CMD}${TRAIN_CMD}"
[[ -n "$CONFIG" ]] && CMD="${CMD} --config ${CONFIG}"
CMD="${CMD} ${RESUME_ARG}"
[[ ${#EXTRA_ARGS[@]} -gt 0 ]] && CMD="${CMD} $(printf '%q ' "${EXTRA_ARGS[@]}")"

TS="$(date +%Y%m%d_%H%M%S)"
[[ -n "$LOG_PATH" ]] || LOG_PATH="${LOG_DIR}/train_${TS}.log"
META="${LOG_DIR}/run_meta_${TS}.json"
STARTED_AT="$(date -Is)"
FINISHED_AT=""
RC=127
RECEIPT_RC=""
GUARD_STATUS="skipped"
PUSH_STATUS="skipped"
SHUTDOWN_STATUS="skipped"

info "实验=${EXP_ID}  主机=${HOSTNAME_SH}  角色=${ROLE}  GPU=${CUDA_VISIBLE_DEVICES:-未指定}"
info "日志=${LOG_PATH}"
info "命令=${CMD}"

if [[ "$DRY_RUN" -eq 1 ]]; then
  info "--dry-run：不训练、不提交、不推送、不关机"
  echo "$CMD"
  exit 0
fi

# --------------------------------------------------------------------------- #
# 收尾（成功失败都执行；trap 防重入）
# --------------------------------------------------------------------------- #
finish() {
  local signal="${1:-EXIT}"
  FINISHED_AT="$(date -Is)"
  trap - EXIT INT TERM HUP

  echo "===== FINISH (${signal}) rc=${RC} @ ${FINISHED_AT} =====" | tee -a "$LOG_PATH"

  # 1) 提交前门禁 → 回执 → 提交推送（make_receipt 内部也会再跑一次 guard）
  if [[ -f scripts/make_receipt.py ]]; then
    python scripts/guard_commit.py --quiet-pass 2>&1 | tee -a "$LOG_PATH"
    GUARD_STATUS="$?"
    python scripts/make_receipt.py \
      --exp "$EXP_ID" \
      --log "$LOG_PATH" \
      --exit-code "$RC" \
      $( [[ "$DO_PUSH" -eq 1 ]] && echo "--commit-and-push" ) \
      2>&1 | tee -a "$LOG_PATH"
    RECEIPT_RC="${PIPESTATUS[0]}"
  else
    RECEIPT_RC="skipped"
  fi

  [[ "$DO_PUSH" -eq 1 ]] && PUSH_STATUS="attempted（结果见上方 make_receipt 输出）" || PUSH_STATUS="skipped"

  # 2) 审计文件（不进 Git）
  cat > "$META" <<JSON
{
  "exp": "${EXP_ID}",
  "host": "${HOSTNAME_SH}",
  "role": "${ROLE}",
  "gpu": "${CUDA_VISIBLE_DEVICES:-}",
  "conda_env": "${CONDA_ENV}",
  "command": $(printf '%s' "${CMD}" | python -c 'import json,sys;print(json.dumps(sys.stdin.read()))' 2>/dev/null || echo '""'),
  "started_at": "${STARTED_AT}",
  "finished_at": "${FINISHED_AT}",
  "exit_code": ${RC},
  "signal": "${signal}",
  "guard_status": "${GUARD_STATUS}",
  "receipt_exit": "${RECEIPT_RC}",
  "push": "${PUSH_STATUS}",
  "shutdown": "${SHUTDOWN_STATUS}"
}
JSON

  # 3) 关机止损（lab 已在上面被强制关掉）
  if [[ "$DO_SHUTDOWN" == "on" ]]; then
    SHUTDOWN_STATUS="scheduled（${SHUTDOWN_DELAY}s 后）"
    info "训练结束，${SHUTDOWN_DELAY} 秒后关机止损。取消：shutdown -c"
    sync
    sleep "$SHUTDOWN_DELAY"
    if command -v shutdown >/dev/null 2>&1; then
      shutdown -h now || true
    elif command -v poweroff >/dev/null 2>&1; then
      poweroff || true
    else
      warn "本机没有 shutdown/poweroff（容器内），跳过关机"
      SHUTDOWN_STATUS="unsupported"
    fi
  else
    info "不关机（role=${ROLE} / --no-shutdown / --dry-run）"
  fi

  exit "$RC"
}

trap 'RC=$?; finish EXIT' EXIT
trap 'RC=130; finish INT'  INT
trap 'RC=143; finish TERM' TERM
trap 'RC=129; finish HUP'  HUP

# --------------------------------------------------------------------------- #
# 正式训练
# --------------------------------------------------------------------------- #
{
  echo "===== TRAIN START ${EXP_ID} @ ${STARTED_AT} ====="
  echo "HOST=${HOSTNAME_SH}  ROLE=${ROLE}  GPU=${CUDA_VISIBLE_DEVICES:-<unset>}  CONDA=${CONDA_ENV:-<none>}"
  echo "CMD=${CMD}"
  echo "-----------------------------------------------"
} > "$LOG_PATH"

eval "${CMD}" 2>&1 | tee -a "$LOG_PATH"
RC="${PIPESTATUS[0]}"

echo "===== TRAIN END rc=${RC} @ $(date -Is) =====" | tee -a "$LOG_PATH"
exit "$RC"
