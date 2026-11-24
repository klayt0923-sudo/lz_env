#!/usr/bin/env bash
# =============================================================================
# fetch_and_verify_data.sh —— exp_000 Phase B：远程数据拉取与校验（lab-3090，纯 CPU/IO）
#
# 职责：
#   ① 环境检查：$DATA_ROOT 是否存在、可用磁盘 >= 30 GB、$DATA_ROOT 可写
#   ② 网络探测：modelscope.cn / figshare.com / github.com / huggingface.co
#   ③ 拉取 HUST-OBC：ModelScope git → ModelScope SDK → Figshare v3 直链（逐级回退）
#   ④ 解压 + 目录规范化 + 完整性校验（deciphered/、undeciphered/、ID_to_chinese.json、chinese_to_ID.json）
#   ⑤ 输出机器可读的拉取报告，供 make_receipt.py 引用
#
# 红线（AGENT_RULES）：
#   * 纯 CPU/IO 任务，本脚本**从不**设置 CUDA_VISIBLE_DEVICES，也不启动训练；
#   * **严禁 shutdown / reboot**（lab-3090 为多人共享预约服务器）；
#   * 断点续传：git 走增量 pull，curl 走 -C -，wget 走 -c；
#   * 单源 15 分钟超时、速度 < 200 KB/s 自动换源；全部源失败就退出码 3，不死循环重试。
#
# 用法：
#   DRY_RUN=1 bash scripts/fetch_and_verify_data.sh      # 只探测，不下载（推荐先跑这个）
#   bash scripts/fetch_and_verify_data.sh               # 正式拉取
#   DATA_ROOT=/data/lz bash scripts/fetch_and_verify_data.sh --force
#
# 退出码：0 成功；2 校验失败；3 网络/源全部不可用；4 环境不满足（磁盘/权限）
# =============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DRY_RUN="${DRY_RUN:-0}"
FORCE=0
TIMEOUT_SEC="${TIMEOUT_SEC:-900}"          # 单源 15 分钟
MIN_SPEED_KB="${MIN_SPEED_KB:-200}"        # 低于此速度换源
MIN_DISK_GB="${MIN_DISK_GB:-30}"
REPORT_DIR="${REPO_ROOT}/experiments/exp_000_data_prep"
LOG_DIR="${REPORT_DIR}/logs"
TS="$(date +%Y%m%d_%H%M%S)"
LOG="${LOG_DIR}/fetch_${TS}.log"
REPORT="${REPORT_DIR}/fetch_report_${TS}.json"

MODELSCOPE_GIT="https://www.modelscope.cn/datasets/wpj2003/HUST-OBC.git"
FIGSHARE_ARTICLE="25040543"
FIGSHARE_API="https://api.figshare.com/v2/articles/${FIGSHARE_ARTICLE}"

info()  { echo "[fetch] $*" | tee -a "$LOG"; }
warn()  { echo "[fetch][WARN] $*" | tee -a "$LOG" >&2; }
die()   { echo "[fetch][ERROR] $*" | tee -a "$LOG" >&2; exit "${2:-2}"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --force) FORCE=1; shift ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    -h|--help) sed -n '2,30p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "未知参数：$1" ;;
  esac
done

mkdir -p "$LOG_DIR"
: > "$LOG"
info "===== HUST-OBC fetch & verify @ $(date -Is) ====="
info "DRY_RUN=${DRY_RUN} FORCE=${FORCE} TIMEOUT=${TIMEOUT_SEC}s MIN_SPEED=${MIN_SPEED_KB}KB/s"

# --------------------------------------------------------------------------- #
# ① 环境检查
# --------------------------------------------------------------------------- #
if [[ -z "${DATA_ROOT:-}" ]]; then
  die "未设置 \$DATA_ROOT。请先 export DATA_ROOT=/your/data/root（AGENT_RULES §1 禁止写死个人绝对路径）" 4
fi
mkdir -p "$DATA_ROOT" 2>/dev/null || die "无法创建/写入 \$DATA_ROOT=${DATA_ROOT}" 4
[[ -w "$DATA_ROOT" ]] || die "\$DATA_ROOT=${DATA_ROOT} 不可写" 4

avail_kb="$(df -Pk "$DATA_ROOT" 2>/dev/null | awk 'NR==2 {print $4}')"
avail_gb=$(( ${avail_kb:-0} / 1024 / 1024 ))
info "DATA_ROOT=${DATA_ROOT}  可用空间=${avail_gb} GB（要求 >= ${MIN_DISK_GB} GB）"
(( avail_gb >= MIN_DISK_GB )) || die "磁盘不足：${avail_gb} GB < ${MIN_DISK_GB} GB" 4

# --------------------------------------------------------------------------- #
# ② 网络探测
# --------------------------------------------------------------------------- #
probe() {
  local host="$1" url="$2" code
  code="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 25 -L "$url" 2>/dev/null || echo 000)"
  if [[ "$code" =~ ^(2|3) ]]; then info "  探测 ${host}: HTTP ${code} ✅"; return 0; fi
  warn "  探测 ${host}: HTTP ${code} ❌"; return 1
}

info "网络探测："
NET_OK=0
probe modelscope  "https://www.modelscope.cn" && NET_OK=1
probe figshare    "https://api.figshare.com/v2/articles/${FIGSHARE_ARTICLE}" && NET_OK=1
probe github      "https://github.com/Pengjie-W/HUST-OBC" && NET_OK=1
probe huggingface "https://huggingface.co" || true

if [[ "$NET_OK" -eq 0 ]]; then
  die "所有数据源均不可达（防火墙/代理问题）。已记录探测日志于 ${LOG}，请上报主控，不要重试。" 3
fi

TARGET="${DATA_ROOT}/HUST-OBC"
if [[ "$DRY_RUN" == "1" ]]; then
  info "DRY_RUN=1：跳过下载。目标目录将是 ${TARGET}"
  cat > "$REPORT" <<JSON
{"phase":"B-0 探测","dry_run":true,"data_root":"${DATA_ROOT}","disk_avail_gb":${avail_gb},"target":"${TARGET}","network_ok":${NET_OK},"timestamp":"$(date -Is)"}
JSON
  info "报告：${REPORT}"
  exit 0
fi

# --------------------------------------------------------------------------- #
# ④ 校验函数
# --------------------------------------------------------------------------- #
verify() {
  local dir="$1" missing=() n_dec n_und
  [[ -d "${dir}/deciphered" ]] || missing+=("deciphered/")
  [[ -d "${dir}/undeciphered" ]] || missing+=("undeciphered/")
  [[ -f "${dir}/ID_to_chinese.json" || -f "${dir}/deciphered/ID_to_chinese.json" ]] || missing+=("ID_to_chinese.json")
  [[ -f "${dir}/chinese_to_ID.json" || -f "${dir}/deciphered/chinese_to_ID.json" ]] || missing+=("chinese_to_ID.json")

  n_dec=$(find "${dir}" -path '*deciphered*' -type f 2>/dev/null | wc -l | tr -d ' ')
  n_und=$(find "${dir}" -path '*undeciphered*' -type f 2>/dev/null | wc -l | tr -d ' ')
  info "  校验：deciphered 文件=${n_dec}  undeciphered 文件=${n_und}  缺项=${#missing[@]}"

  cat > "$REPORT" <<JSON
{"phase":"B-1 拉取校验","dry_run":false,"data_root":"${DATA_ROOT}","target":"${dir}","disk_avail_gb":${avail_gb},"network_ok":${NET_OK},"deciphered_files":${n_dec},"undeciphered_files":${n_und},"missing":$(printf '%s' "$(printf '%s\n' "${missing[@]:-}")" | python3 -c 'import sys,json;print(json.dumps([l.strip() for l in sys.stdin if l.strip()],ensure_ascii=False))' 2>/dev/null || echo '[]'),"timestamp":"$(date -Is)"}
JSON

  if [[ ${#missing[@]} -gt 0 ]]; then
    warn "缺少关键路径：${missing[*]}"
    return 1
  fi
  (( n_dec > 0 )) || { warn "deciphered/ 为空"; return 1; }
  return 0
}

# --------------------------------------------------------------------------- #
# ③ 多源拉取
# --------------------------------------------------------------------------- #
try_modelscope_git() {
  local dest="$1"
  info "源 1/3：ModelScope git clone/pull"
  if [[ -d "${dest}/.git" ]]; then
    ( cd "$dest" && git pull --ff-only ) || return 1
  else
    rm -rf "${dest}.tmp" 2>/dev/null
    GIT_LFS_SKIP_SMUDGE=0 timeout "${TIMEOUT_SEC}" \
      git clone --depth 1 "$MODELSCOPE_GIT" "${dest}.tmp" || return 1
    mkdir -p "$dest" && cp -rf "${dest}.tmp/." "$dest/" && rm -rf "${dest}.tmp"
  fi
  return 0
}

try_modelscope_sdk() {
  local dest="$1"
  info "源 2/3：ModelScope SDK"
  command -v python3 >/dev/null 2>&1 || { warn "  无 python3，跳过"; return 1; }
  python3 - <<PY || return 1
import sys
try:
    from modelscope.msdatasets import MsDataset
except Exception as e:
    print(f"modelscope SDK 不可用: {e}", file=sys.stderr); sys.exit(1)
try:
    ds = MsDataset.load('wpj2003/HUST-OBC', cache_dir='${dest}')
    print(f"SDK 加载完成: {ds}")
except Exception as e:
    print(f"SDK 加载失败: {e}", file=sys.stderr); sys.exit(1)
PY
}

try_figshare() {
  local dest="$1"
  info "源 3/3：Figshare v3 直链（DOI 10.6084/m9.figshare.${FIGSHARE_ARTICLE}）"
  command -v python3 >/dev/null 2>&1 || { warn "  无 python3，跳过"; return 1; }
  local urls
  urls="$(curl -sS --max-time 30 "$FIGSHARE_API" | python3 -c '
import json,sys
try:
    d=json.load(sys.stdin)
except Exception:
    sys.exit(1)
for f in d.get("files",[]):
    print(f.get("download_url",""))
' 2>/dev/null)"
  [[ -n "$urls" ]] || { warn "  Figshare API 未返回可下载文件"; return 1; }

  mkdir -p "${dest}/_dl"
  local ok=1
  while IFS= read -r u; do
    [[ -n "$u" ]] || continue
    local fn; fn="$(basename "${u%%\?*}")"
    info "  下载 ${fn}"
    curl -L -C - --max-time "${TIMEOUT_SEC}" \
         --speed-limit "${MIN_SPEED_KB}k" --speed-time 60 \
         -o "${dest}/_dl/${fn}" "$u" || ok=0
  done <<< "$urls"

  # 解压所有归档
  local found=0
  for f in "${dest}/_dl"/*; do
    [[ -f "$f" ]] || continue
    case "$f" in
      *.zip) unzip -o -q "$f" -d "$dest" 2>/dev/null && found=1 ;;
      *.tar|*.tar.gz|*.tgz) tar -xf "$f" -C "$dest" 2>/dev/null && found=1 ;;
    esac
  done
  (( found == 1 )) || { warn "  未解压出任何内容"; return 1; }

  # 若解压后多一层目录，规范化
  local inner
  inner="$(find "$dest" -maxdepth 3 -type d -name deciphered | head -1)"
  if [[ -n "$inner" && "$inner" != "${dest}/deciphered" ]]; then
    local parent; parent="$(dirname "$inner")"
    info "  规范化目录：${parent} → ${dest}"
    cp -rf "${parent}/." "$dest/" 2>/dev/null || true
  fi
  (( ok == 1 )) || warn "  部分文件下载未完成（可重跑本脚本续传）"
  return 0
}

info "目标目录：${TARGET}"
if [[ -d "${TARGET}/deciphered" && "$FORCE" -eq 0 ]]; then
  info "检测到已存在 deciphered/，跳过下载，直接校验（--force 可强制重拉）"
else
  got=0
  try_modelscope_git "$TARGET" && got=1 || warn "源 1 失败，回退"
  if [[ "$got" -eq 0 ]]; then try_modelscope_sdk "$TARGET" && got=1 || warn "源 2 失败，回退"; fi
  if [[ "$got" -eq 0 ]]; then try_figshare "$TARGET" && got=1 || true; fi
  if [[ "$got" -eq 0 && ! -d "${TARGET}/deciphered" ]]; then
    die "三个源均失败：网络可能被阻断。日志见 ${LOG}，请上报主控，勿重试死循环。" 3
  fi
fi

# --------------------------------------------------------------------------- #
# ⑤ 校验
# --------------------------------------------------------------------------- #
if verify "$TARGET"; then
  info "✅ HUST-OBC 校验通过：${TARGET}"
  info "报告：${REPORT}"
  exit 0
else
  warn "❌ HUST-OBC 校验未通过：${TARGET}"
  warn "   报告：${REPORT}"
  exit 2
fi
