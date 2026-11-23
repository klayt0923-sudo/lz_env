#!/usr/bin/env bash
# =============================================================================
# launch_remote.sh —— 本地 DSH 一键派活到远程机器（实验室 3090 / AutoDL）
#
# 让「本地改代码 → 远程跑训练」变成一条命令，两台机器的操作体验完全一致：
#   本地 git push  →  远程 git pull  →  tmux 后台拉起 run_and_shutdown.sh  →  训练完自动回执+推送+关机
#
# 用法：
#   # 实验室 3090（免费卡时，跑完不关机）
#   bash scripts/launch_remote.sh --target lab-3090 --exp E001 --config configs/exp_001.yaml \
#        --gpu 2 --no-shutdown
#
#   # AutoDL（付费卡时，跑完立刻关机）
#   bash scripts/launch_remote.sh --target autodl-gpu --exp E001 --config configs/exp_001.yaml
#
#   # 只看会执行什么（强烈建议第一次先 --dry-run）
#   bash scripts/launch_remote.sh --target autodl-gpu --exp E001 --config configs/exp_001.yaml --dry-run
#
# 前置：本地 ~/.ssh/config 里已配好 Host 别名（见 README「双机别名」一节），
#       远程对应目录已是同一仓库的 clone 且已 git fetch origin。
# 退出码：0 已成功派活；2 前置检查失败（SSH 不通 / 本地脏 / 远程拉取失败）。
# =============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

TARGET=""
EXP=""
CONFIG=""
GPU=""
REMOTE_DIR="${REMOTE_DIR:-~/projects/lz_env}"
TRAIN_CMD="${TRAIN_CMD:-python src/train.py}"
SESSION=""
DO_SHUTDOWN=1
PUSH_LOCAL=1
DRY_RUN=0
EXTRA_ARGS=()

info() { echo "[launch] $*"; }
die()  { echo "ERROR: $*" >&2; exit 2; }
usage() { sed -n '3,27p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target)      TARGET="$2"; shift 2 ;;
    --exp)         EXP="$2"; shift 2 ;;
    --config)      CONFIG="$2"; shift 2 ;;
    --gpu)         GPU="$2"; shift 2 ;;
    --remote-dir)  REMOTE_DIR="$2"; shift 2 ;;
    --train-cmd)   TRAIN_CMD="$2"; shift 2 ;;
    --session)     SESSION="$2"; shift 2 ;;
    --no-shutdown) DO_SHUTDOWN=0; shift ;;
    --no-push)     PUSH_LOCAL=0; shift ;;
    --dry-run)     DRY_RUN=1; shift ;;
    -h|--help)     usage ;;
    --)            shift; EXTRA_ARGS=("$@"); break ;;
    *)             die "未知参数：$1（--help 查看用法）" ;;
  esac
done

[[ -n "$TARGET" ]] || die "必须指定 --target（如 lab-3090 / autodl-gpu）"
[[ -n "$EXP" ]]    || die "必须指定 --exp（如 E001）"
EXP_ID="$(basename "$EXP")"
[[ -n "$SESSION" ]] || SESSION="exp_${EXP_ID//[^A-Za-z0-9_]/_}_$(date +%H%M%S)"

BRANCH="$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || echo main)"

# ---------- 1. SSH 连通性（早点失败，别等到半夜） ----------
if ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$TARGET" true 2>/dev/null; then
  echo "ERROR: ssh $TARGET 不通。检查 ~/.ssh/config 的 Host 块、密钥与远端 IP/端口。" >&2
  echo "       自测：ssh $TARGET 'hostname && nvidia-smi -L'" >&2
  exit 2
fi
info "SSH ${TARGET} 连通"

# ---------- 2. 本地代码入库 ----------
if [[ "$PUSH_LOCAL" -eq 1 ]]; then
  if git -C "$REPO_ROOT" status --porcelain | grep -q .; then
    echo "ERROR: 本地工作区有未提交改动，先提交（或加 --no-push 自行处理）：" >&2
    git -C "$REPO_ROOT" status --short >&2
    exit 2
  fi
  if [[ "$DRY_RUN" -eq 0 ]]; then
    info "推送本地 ${BRANCH} 到 origin"
    git -C "$REPO_ROOT" push -u origin "$BRANCH" || die "git push 失败"
  else
    info "[dry-run] git push -u origin ${BRANCH}"
  fi
fi

# ---------- 3. 组装远程命令 ----------
REMOTE_SCRIPT="bash scripts/run_and_shutdown.sh --exp ${EXP_ID} --train-cmd '${TRAIN_CMD}'"
[[ -n "$CONFIG" ]] && REMOTE_SCRIPT="${REMOTE_SCRIPT} --config ${CONFIG}"
[[ -n "$GPU" ]]    && REMOTE_SCRIPT="${REMOTE_SCRIPT} --gpu ${GPU}"
[[ "$DO_SHUTDOWN" -eq 0 ]] && REMOTE_SCRIPT="${REMOTE_SCRIPT} --no-shutdown"
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  REMOTE_SCRIPT="${REMOTE_SCRIPT} -- $(printf '%q ' "${EXTRA_ARGS[@]}")"
fi

REMOTE_BOOTSTRAP="cd ${REMOTE_DIR} && git fetch origin && git checkout ${BRANCH} && git pull --ff-only origin ${BRANCH} && mkdir -p experiments/${EXP_ID}/logs && tmux new-session -d -s ${SESSION} '${REMOTE_SCRIPT}' && echo '--- tmux 已启动 ---' && tmux ls"

info "远端目录：${REMOTE_DIR}   分支：${BRANCH}   tmux 会话：${SESSION}"
info "远程命令：${REMOTE_BOOTSTRAP}"

if [[ "$DRY_RUN" -eq 1 ]]; then
  info "--dry-run：不实际执行"
  exit 0
fi

# ---------- 4. 派活 ----------
ssh -o BatchMode=yes -o ConnectTimeout=15 "$TARGET" "$REMOTE_BOOTSTRAP"
rc=$?
if [[ $rc -ne 0 ]]; then
  echo "ERROR: 远程启动失败（exit ${rc}）。常见原因：远端目录不对（--remote-dir）、tmux 未安装、磁盘满。" >&2
  exit 2
fi

cat <<EOF

=====================================================================
 已派活 ✅
 看进度 ：ssh ${TARGET} -t 'tmux attach -t ${SESSION}'
 看日志 ：ssh ${TARGET} -t 'tail -f ${REMOTE_DIR}/experiments/${EXP_ID}/logs/train_*.log'
 确认回执：git pull && cat experiments/${EXP_ID}/RECEIPT.md
 自动关机：$([[ "$DO_SHUTDOWN" -eq 1 ]] && echo "开启（训练结束→回执推送→关机）" || echo "关闭")
 现在可以合盖睡觉，训练与收尾都在远端 tmux 里进行。
=====================================================================
EOF
