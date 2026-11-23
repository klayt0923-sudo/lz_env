#!/usr/bin/env bash
# =============================================================================
# launch_remote.sh —— 本地 DSH 按 AGENT_RULES §3 一键派活（方式 A）
#
# 做的事（对应铁律 §3 第 3 步与第 5 步）：
#   ① SSH 连通性预检
#   ② 远程 `git fetch/checkout/pull` 指定实验分支
#   ③ **远程显卡占用检查**：lab-3090 指定卡已用 > 2GB 立即中止（严禁抢卡）
#   ④ tmux 后台拉起 run_and_shutdown.sh（含 conda 环境、resume auto、收尾关机）
#
# 用法：
#   # AutoDL（付钱卡，跑完自动关机）
#   bash scripts/launch_remote.sh --target autodl-gpu --role autodl \
#        --exp exp_001_baseline --config configs/exp_001.yaml --conda-env lz
#
#   # 实验室 3090（免费预约卡，永不关机）
#   bash scripts/launch_remote.sh --target lab-3090 --role lab \
#        --exp exp_001_baseline --config configs/exp_001.yaml --conda-env lz --gpu 2
#
#   # 先看会执行什么
#   bash scripts/launch_remote.sh --target lab-3090 --exp exp_001_baseline --dry-run
#
# 退出码：0 已派活；2 前置检查失败（SSH 不通 / 工作区脏 / 卡被占 / 远程启动失败）
# =============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

TARGET=""
ROLE="auto"
EXP=""
CONFIG=""
GPU=""
CONDA_ENV="${CONDA_ENV:-}"
REMOTE_DIR="${REMOTE_DIR:-}"
TRAIN_CMD="${TRAIN_CMD:-python src/train.py}"
SESSION=""
DO_SHUTDOWN="auto"
PUSH_LOCAL=1
DRY_RUN=0
MAX_USED_MB="${MAX_USED_MB:-2048}"
EXTRA_ARGS=()

info() { echo "[launch] $*"; }
die()  { echo "ERROR: $*" >&2; exit 2; }
usage() { sed -n '3,25p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target)      TARGET="$2"; shift 2 ;;
    --role)        ROLE="$2"; shift 2 ;;
    --exp)         EXP="$2"; shift 2 ;;
    --config)      CONFIG="$2"; shift 2 ;;
    --gpu)         GPU="$2"; shift 2 ;;
    --conda-env)   CONDA_ENV="$2"; shift 2 ;;
    --remote-dir)  REMOTE_DIR="$2"; shift 2 ;;
    --train-cmd)   TRAIN_CMD="$2"; shift 2 ;;
    --session)     SESSION="$2"; shift 2 ;;
    --max-used-mb) MAX_USED_MB="$2"; shift 2 ;;
    --shutdown)    DO_SHUTDOWN="on"; shift ;;
    --no-shutdown) DO_SHUTDOWN="off"; shift ;;
    --no-push)     PUSH_LOCAL=0; shift ;;
    --dry-run)     DRY_RUN=1; shift ;;
    -h|--help)     usage ;;
    --)            shift; EXTRA_ARGS=("$@"); break ;;
    *)             die "未知参数：$1（--help 查看用法）" ;;
  esac
done

[[ -n "$TARGET" ]] || die "必须指定 --target（lab-3090 / autodl-gpu）"
[[ -n "$EXP" ]]    || die "必须指定 --exp（如 exp_001_baseline）"
EXP_ID="$(basename "$EXP")"
[[ -n "$SESSION" ]] || SESSION="exp_${EXP_ID#exp_}_$(date +%H%M%S)"
BRANCH="$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || echo main)"

# 从别名反推角色，避免 lab 上误关机
if [[ "$ROLE" == "auto" ]]; then
  case "$TARGET" in
    *lab*|*3090*) ROLE="lab" ;;
    *autodl*)     ROLE="autodl" ;;
    *)            ROLE="unknown" ;;
  esac
fi

# 从别名反推远程目录（可在 ~/.ssh/config 里用 SetEnv 覆盖，也可 --remote-dir）
if [[ -z "$REMOTE_DIR" ]]; then
  case "$ROLE" in
    lab)    REMOTE_DIR="~/projects/lz_env" ;;
    autodl) REMOTE_DIR="/root/autodl-tmp/lz_env" ;;
    *)      REMOTE_DIR="~/projects/lz_env" ;;
  esac
fi

info "目标=${TARGET}  角色=${ROLE}  分支=${BRANCH}  远端目录=${REMOTE_DIR}"
info "实验=${EXP_ID}  conda=${CONDA_ENV:-<沿用>}  GPU=${GPU:-全部}  关机=${DO_SHUTDOWN}"

# ---------- ① SSH 连通性 ----------
if [[ "$DRY_RUN" -eq 0 ]]; then
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$TARGET" true 2>/dev/null \
    || die "ssh $TARGET 不通。检查 ~/.ssh/config、密钥与 IP/端口；自测：ssh $TARGET 'hostname'"
  info "SSH 连通"
fi

# ---------- ③ 远程显卡占用检查（lab 红线：>2GB 直接中止） ----------
if [[ -n "$GPU" ]]; then
  if [[ "$DRY_RUN" -eq 0 ]]; then
    used="$(ssh -o BatchMode=yes "$TARGET" "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i ${GPU} 2>/dev/null | tr -d ' ' | head -1")"
    if [[ -n "${used:-}" ]]; then
      info "GPU ${GPU} 已用 ${used} MiB（阈值 ${MAX_USED_MB} MiB）"
      if (( used > MAX_USED_MB )); then
        if [[ "$ROLE" == "lab" ]]; then
          die "lab-3090 上 GPU ${GPU} 已用 ${used} MiB > ${MAX_USED_MB} MiB，疑似被占用。AGENT_RULES 严禁抢卡，已中止。请换卡或等空档。"
        else
          die "GPU ${GPU} 已被占用 ${used} MiB（>${MAX_USED_MB} MiB）。确认是自己的残留进程后再派活，或换卡。"
        fi
      fi
    else
      info "⚠️ 读不到 GPU ${GPU} 占用（nvidia-smi 不可用或无卡模式），请自行确认"
    fi
  else
    info "[dry-run] 将检查 GPU ${GPU} 占用（阈值 ${MAX_USED_MB} MiB）"
  fi
fi

# ---------- ② 本地代码入库 ----------
if [[ "$PUSH_LOCAL" -eq 1 ]]; then
  if git -C "$REPO_ROOT" status --porcelain | grep -q .; then
    echo "ERROR: 本地工作区有未提交改动（AGENT_RULES §3.2 要求先提交再派活）：" >&2
    git -C "$REPO_ROOT" status --short >&2
    exit 2
  fi
  if [[ "$DRY_RUN" -eq 0 ]]; then
    info "推送 ${BRANCH} → origin"
    git -C "$REPO_ROOT" push -u origin "$BRANCH" || die "git push 失败"
  else
    info "[dry-run] git push -u origin ${BRANCH}"
  fi
fi

# ---------- ④ 组装远程命令 ----------
REMOTE_SCRIPT="bash scripts/run_and_shutdown.sh --exp '${EXP_ID}' --train-cmd '${TRAIN_CMD}' --role ${ROLE}"
[[ -n "$CONFIG" ]]    && REMOTE_SCRIPT="${REMOTE_SCRIPT} --config '${CONFIG}'"
[[ -n "$GPU" ]]       && REMOTE_SCRIPT="${REMOTE_SCRIPT} --gpu ${GPU}"
[[ -n "$CONDA_ENV" ]] && REMOTE_SCRIPT="${REMOTE_SCRIPT} --conda-env ${CONDA_ENV}"
case "$DO_SHUTDOWN" in
  on)  REMOTE_SCRIPT="${REMOTE_SCRIPT} --shutdown" ;;
  off) REMOTE_SCRIPT="${REMOTE_SCRIPT} --no-shutdown" ;;
esac
[[ ${#EXTRA_ARGS[@]} -gt 0 ]] && REMOTE_SCRIPT="${REMOTE_SCRIPT} -- $(printf '%q ' "${EXTRA_ARGS[@]}")"

REMOTE_BOOTSTRAP="cd ${REMOTE_DIR} && git fetch origin && git checkout ${BRANCH} && git pull --ff-only origin ${BRANCH} && mkdir -p 'experiments/${EXP_ID}/logs' && tmux new-session -d -s ${SESSION} \"${REMOTE_SCRIPT}\" && echo '--- tmux 已启动 ---' && tmux ls"

info "远程命令：${REMOTE_BOOTSTRAP}"
if [[ "$DRY_RUN" -eq 1 ]]; then
  info "--dry-run：不实际执行"
  exit 0
fi

# ---------- ⑤ 派活 ----------
ssh -o BatchMode=yes -o ConnectTimeout=15 "$TARGET" "$REMOTE_BOOTSTRAP"
rc=$?
if [[ $rc -ne 0 ]]; then
  echo "ERROR: 远程启动失败（exit ${rc}）。排查：--remote-dir 是否正确、tmux 是否安装、磁盘是否满、分支是否已推送。" >&2
  exit 2
fi

cat <<EOF

=====================================================================
 已派活 ✅  role=${ROLE}
 看进度 ：ssh ${TARGET} -t 'tmux attach -t ${SESSION}'
 看日志 ：ssh ${TARGET} -t 'tail -f ${REMOTE_DIR}/experiments/${EXP_ID}/logs/train_*.log'
 取回执 ：git pull && cat experiments/${EXP_ID}/RECEIPT.md
 关机   ：$([[ "$ROLE" == "lab" ]] && echo "lab-3090 红线：永不关机" || ([[ "$DO_SHUTDOWN" != "off" ]] && echo "AutoDL：跑完自动 shutdown -h now" || echo "已关闭"))
=====================================================================
EOF
