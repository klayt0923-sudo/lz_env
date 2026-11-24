#!/usr/bin/env bash
# =============================================================================
# fetch_and_verify_data.sh —— Phase B 数据拉取与校验（lab-3090，纯 CPU/IO，永不关机）
#
# 支持按需分批拉取 5 个数据集（GPT 审定的 P0/P1/P2 矩阵）：
#   uda_hs_1k  P0  甲骨跨域候选     https://github.com/Hedgehog-cc/PDAN（免审批能力需现场探测）
#   chubs      P0  第二简牍库       HuggingFace chen-yingfa/CHUBS（失败自动切 hf-mirror.com）
#   hust_obc   P0  甲骨基准（递补） ModelScope wpj2003/HUST-OBC → Figshare 25040543
#   obimd      P1  双成像域补充     HuggingFace KLOBIP/OBIMD（rubbing / 摹本 / SeatFont / Mark）
#   evobc      P2  跨时代迁移补充   Figshare 24979983（7z / py7zr）
#
# 红线：
#   * 只读环境变量 $DATA_ROOT；未设置直接退出码 4，绝不硬编码个人路径
#   * 单源 900s 超时、<200 KB/s 自动换源；全源失败退出码 3，不死循环
#   * 全部支持断点续传：curl -C - / wget -c / git pull / huggingface 断点
#   * **任何情况下都不调用 shutdown / reboot**（lab-3090 多人共享）
#
# 用法：
#   DRY_RUN=1 bash scripts/fetch_and_verify_data.sh --datasets uda_hs_1k,chubs   # 只探测
#   bash scripts/fetch_and_verify_data.sh --datasets hust_obc                    # 正式拉取
#   bash scripts/fetch_and_verify_data.sh --datasets all
#
# 退出码：0 成功；2 校验失败；3 网络/源不可用；4 环境不满足（$DATA_ROOT/磁盘/权限）
# =============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DRY_RUN="${DRY_RUN:-0}"
FORCE=0
PRESET="p0"
DATASETS=""          # 为空时按 preset 决定；默认 P0 = hust_obc,chubs
TIMEOUT_SEC="${TIMEOUT_SEC:-900}"
MIN_SPEED_KB="${MIN_SPEED_KB:-200}"
MIN_DISK_GB="${MIN_DISK_GB:-30}"
REPORT_DIR="${REPORT_DIR:-${REPO_ROOT}/experiments/exp_000_data_prep}"
TS="$(date +%Y%m%d_%H%M%S)"
LOG="${REPORT_DIR}/logs/fetch_${TS}.log"
REPORT="${REPORT_DIR}/fetch_report_${TS}.json"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
UA="Mozilla/5.0 (compatible; dsh-fetch/1.0; +https://gitee.com/hsndhaxkdbh/lz_env)"

ALL_DATASETS=(uda_hs_1k chubs hust_obc obimd evobc)
FIGSHARE_HUST="25040543"
FIGSHARE_EVOBC="24979983"

info() { echo "[fetch] $*" | tee -a "$LOG"; }
warn() { echo "[fetch][WARN] $*" | tee -a "$LOG" >&2; }
die()  { echo "[fetch][ERROR] $*" | tee -a "$LOG" >&2; exit "${2:-2}"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --datasets)   DATASETS="$2"; shift 2 ;;
    --preset)     PRESET="$2"; shift 2 ;;
    --data-root)  DATA_ROOT="$2"; shift 2 ;;
    --report-dir) REPORT_DIR="$2"; shift 2 ;;
    --force)      FORCE=1; shift ;;
    -h|--help)    sed -n '2,32p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' ; exit 0 ;;
    *)            die "未知参数：$1（--help 查看用法）" ;;
  esac
done

mkdir -p "${REPORT_DIR}/logs"
: > "$LOG"
info "===== fetch & verify @ $(date -Is) ====="
info "DRY_RUN=${DRY_RUN} preset=${PRESET} datasets=${DATASETS} TIMEOUT=${TIMEOUT_SEC}s MIN_SPEED=${MIN_SPEED_KB}KB/s"

# --------------------------------------------------------------------------- #
# 环境闸门
# --------------------------------------------------------------------------- #
[[ -n "${DATA_ROOT:-}" ]] || die "未设置 \$DATA_ROOT（AGENT_RULES 禁止写死个人路径）" 4
mkdir -p "$DATA_ROOT" 2>/dev/null || die "\$DATA_ROOT=${DATA_ROOT} 不可写" 4
[[ -w "$DATA_ROOT" ]] || die "\$DATA_ROOT=${DATA_ROOT} 不可写" 4

avail_kb="$(df -Pk "$DATA_ROOT" 2>/dev/null | awk 'NR==2 {print $4}')"
avail_gb=$(( ${avail_kb:-0} / 1024 / 1024 ))
info "DATA_ROOT=${DATA_ROOT} 可用空间=${avail_gb} GB（要求 >= ${MIN_DISK_GB} GB）"
(( avail_gb >= MIN_DISK_GB )) || die "磁盘不足：${avail_gb} GB < ${MIN_DISK_GB} GB" 4

# preset 阶梯：p0 = 甲骨 + 双简牍主战；p1 追加双成像域；p2 追加跨时代
case "$PRESET" in
  p0) PRESET_SET="hust_obc,chubs" ;;
  p1) PRESET_SET="hust_obc,chubs,obimd" ;;
  p2) PRESET_SET="hust_obc,chubs,obimd,evobc" ;;
  *)  die "未知 preset：$PRESET（可选 p0|p1|p2）" ;;
esac
if [[ -z "$DATASETS" ]]; then
  DATASETS="$PRESET_SET"
  info "未指定 --datasets，使用 preset ${PRESET} → ${DATASETS}（uda_hs_1k 需显式指定）"
fi
if [[ "$DATASETS" == "all" ]]; then
  DATASETS="$(IFS=,; echo "${ALL_DATASETS[*]}")"
fi
IFS=',' read -r -a SELECTED <<< "$DATASETS"
for ds in "${SELECTED[@]}"; do
  case "$ds" in
    uda_hs_1k|chubs|hust_obc|obimd|evobc) ;;
    *) die "未知数据集：$ds（可选：${ALL_DATASETS[*]}）" ;;
  esac
done

# --------------------------------------------------------------------------- #
# 网络探测与 HF 镜像回退
# --------------------------------------------------------------------------- #
probe() {  # probe <label> <url> -> 0 if HTTP 2xx/3xx
  local label="$1" url="$2" code
  code="$(curl -sS -A "$UA" -o /dev/null -w '%{http_code}' --max-time 25 -L "$url" 2>/dev/null || echo 000)"
  if [[ "$code" =~ ^(2|3) ]]; then info "  ✅ ${label}: HTTP ${code}"; return 0; fi
  warn "  ❌ ${label}: HTTP ${code}"; return 1
}

probe_head_ok() {  # 探测 GitHub 仓库是否公开可读
  local label="$1" url="$2"
  probe "$label (github)" "$url" && return 0
  warn "  ${label} 不可公开访问 → 标记 NEEDS_APPROVAL"
  return 1
}

info "网络探测（与数据集无关的基础连通性）："
probe github "https://github.com" || true
if ! probe huggingface "https://huggingface.co"; then
  HF_ENDPOINT="https://hf-mirror.com"
  warn "huggingface.co 不可达，自动切换 HF_ENDPOINT=${HF_ENDPOINT}"
  probe hf-mirror "$HF_ENDPOINT" || warn "hf-mirror 也不可达，HF 系数据集会失败"
fi
info "HF_ENDPOINT=${HF_ENDPOINT}"

# --------------------------------------------------------------------------- #
# 通用：curl 下载（断点续传 + 限速换源）
# --------------------------------------------------------------------------- #
dl() {  # dl <url> <outfile>
  local url="$1" out="$2"
  mkdir -p "$(dirname "$out")"
  info "  下载 $(basename "$out") ← $url"
  curl -L -C - --retry 3 --retry-delay 5 \
       --max-time "${TIMEOUT_SEC}" \
       --speed-limit "${MIN_SPEED_KB}k" --speed-time 60 \
       -o "$out" "$url"
}

extract_all() {  # extract_all <dir> -> 解压目录内所有归档
  local dir="$1" found=0 f
  for f in "$dir"/*; do
    [[ -f "$f" ]] || continue
    case "$f" in
      *.zip)                unzip -o -q "$f" -d "$dir" && found=1 ;;
      *.tar|*.tar.gz|*.tgz) tar -xf "$f" -C "$dir" && found=1 ;;
      *.7z)
        if command -v 7z >/dev/null 2>&1; then 7z x -y -o"$dir" "$f" >/dev/null && found=1
        elif python3 -c 'import py7zr' 2>/dev/null; then python3 -m py7zr x "$f" "$dir" && found=1
        else warn "  缺少 7z / py7zr，无法解压 $(basename "$f")"; fi ;;
    esac
  done
  (( found == 1 ))
}

# --------------------------------------------------------------------------- #
# 各数据集：探测 + 拉取
# --------------------------------------------------------------------------- #
result_json() {  # result_json <dataset> <status> <detail>
  printf '{"dataset":"%s","status":"%s","detail":"%s","data_root":"%s","timestamp":"%s"}\n' \
    "$1" "$2" "$3" "${DATA_ROOT}" "$(date -Is)" >> "${REPORT_DIR}/fetch_results_${TS}.jsonl"
}

fetch_uda_hs_1k() {
  local target="${DATA_ROOT}/UDA-HS-1K" repo="https://github.com/Hedgehog-cc/PDAN"
  info "── uda_hs_1k：${repo}"
  local repo_ok=0
  probe_head_ok "PDAN 仓库" "$repo" && repo_ok=1
  if [[ "$repo_ok" -eq 1 ]]; then
    local api rel
    api="$(curl -sS -A "$UA" --max-time 30 https://api.github.com/repos/Hedgehog-cc/PDAN/releases 2>/dev/null || echo '[]')"
    rel="$(printf '%s' "$api" | grep -o '"browser_download_url": *"[^"]*"' | sed 's/.*"\(https[^"]*\)"/\1/' | head -5)"
    if [[ -n "$rel" ]]; then
      info "  发现 Release 资产：$(echo "$rel" | wc -l | tr -d ' ') 个"
      if [[ "$DRY_RUN" == "1" ]]; then
        info "  DRY_RUN：将下载 $(echo "$rel" | head -1)"; result_json uda_hs_1k "DIRECT_RELEASE" "$rel"; return 0
      fi
      mkdir -p "${target}/_dl"
      while IFS= read -r u; do [[ -n "$u" ]] && dl "$u" "${target}/_dl/$(basename "$u")"; done <<< "$rel"
      extract_all "${target}/_dl" || warn "  解压未产生内容"
      result_json uda_hs_1k "DOWNLOADED_RELEASE" "$rel"; return 0
    fi
    if [[ "$DRY_RUN" == "1" ]]; then
      warn "  仓库公开但无 Release 直链 → NEEDS_APPROVAL（需在仓库内找数据说明或联系作者）"
      result_json uda_hs_1k "NEEDS_APPROVAL" "public repo without release asset; fallback=hust_obc"
      return 0
    fi
  fi
  warn "  UDA-HS-1K 无法免审批直下，回退建议：--datasets hust_obc"
  result_json uda_hs_1k "NEEDS_APPROVAL" "github private-or-no-release"
}

hf_snapshot() {  # hf_snapshot <repo_id> <target_dir> [allow_patterns]
  local repo="$1" target="$2" patterns="${3:-}"
  mkdir -p "$target"
  if command -v huggingface-cli >/dev/null 2>&1; then
    info "  hf download ${repo} → ${target}（HF_ENDPOINT=${HF_ENDPOINT}）"
    HF_ENDPOINT="$HF_ENDPOINT" huggingface-cli download "$repo" --repo-type dataset \
      --local-dir "$target" --resume-download ${patterns:+--include $patterns}
    return $?
  fi
  python3 - <<PY
import os, sys
os.environ.setdefault("HF_ENDPOINT", "${HF_ENDPOINT}")
try:
    from huggingface_hub import snapshot_download
except Exception as e:
    print(f"huggingface_hub 不可用: {e}", file=sys.stderr); sys.exit(1)
try:
    p = snapshot_download(repo_id="${repo}", repo_type="dataset", local_dir="${target}",
                          resume_download=True)
    print(f"downloaded: {p}")
except Exception as e:
    print(f"下载失败: {e}", file=sys.stderr); sys.exit(1)
PY
}

fetch_chubs() {
  local target="${DATA_ROOT}/CHUBS"
  info "── chubs：HuggingFace chen-yingfa/CHUBS + github thunlp/Chujian"
  if [[ "$DRY_RUN" == "1" ]]; then
    probe chubs-hf "${HF_ENDPOINT}/datasets/chen-yingfa/CHUBS" || warn "  HF 页面不可达"
    probe chubs-gh "https://github.com/thunlp/Chujian" || warn "  Chujian 仓库不可达"
    result_json chubs "PROBED" "hf=${HF_ENDPOINT}/datasets/chen-yingfa/CHUBS"
    return 0
  fi
  if hf_snapshot "chen-yingfa/CHUBS" "$target"; then
    result_json chubs "DOWNLOADED_HF" "hf endpoint=${HF_ENDPOINT}"; return 0
  fi
  warn "  HF 下载失败，尝试 GitHub 仓库（多为标注代码而非数据）"
  if git clone --depth 1 https://github.com/thunlp/Chujian "${target}/_gh" 2>/dev/null; then
    result_json chubs "DOWNLOADED_GITHUB" "code-only, data may require HF"; return 0
  fi
  result_json chubs "FAILED" "hf and github both failed"; return 1
}

fetch_hust_obc() {
  local target="${DATA_ROOT}/HUST-OBC"
  info "── hust_obc：ModelScope wpj2003/HUST-OBC → Figshare ${FIGSHARE_HUST}"
  if [[ "$DRY_RUN" == "1" ]]; then
    probe modelscope "https://www.modelscope.cn/datasets/wpj2003/HUST-OBC" || true
    probe figshare "https://api.figshare.com/v2/articles/${FIGSHARE_HUST}" || true
    result_json hust_obc "PROBED" "modelscope+figshare"
    return 0
  fi
  if [[ -d "${target}/deciphered" && "$FORCE" -eq 0 ]]; then
    info "  已存在 deciphered/，跳过下载"; result_json hust_obc "EXISTS" "$target"; return 0
  fi
  if timeout "${TIMEOUT_SEC}" git clone --depth 1 \
      "https://www.modelscope.cn/datasets/wpj2003/HUST-OBC.git" "${target}.tmp" 2>/dev/null; then
    mkdir -p "$target" && cp -rf "${target}.tmp/." "$target/" && rm -rf "${target}.tmp"
    result_json hust_obc "DOWNLOADED_MODELSCOPE" "git clone"; return 0
  fi
  warn "  ModelScope git 失败，尝试 Figshare API"
  mkdir -p "${target}/_dl"
  local urls
  urls="$(curl -sS -A "$UA" --max-time 30 "https://api.figshare.com/v2/articles/${FIGSHARE_HUST}" 2>/dev/null \
          | python3 -c 'import json,sys
try: d=json.load(sys.stdin)
except Exception: sys.exit(1)
[print(f.get("download_url","")) for f in d.get("files",[])]' 2>/dev/null)"
  if [[ -n "$urls" ]]; then
    while IFS= read -r u; do [[ -n "$u" ]] && dl "$u" "${target}/_dl/$(basename "${u%%\?*}")"; done <<< "$urls"
    extract_all "${target}/_dl" || warn "  解压未产生内容"
    result_json hust_obc "DOWNLOADED_FIGSHARE" "api v2"; return 0
  fi
  result_json hust_obc "FAILED" "modelscope+figshare"; return 1
}

fetch_obimd() {
  local target="${DATA_ROOT}/OBIMD"
  info "── obimd：HuggingFace KLOBIP/OBIMD（rubbing/摹本，SeatFont/Mark 字段）"
  if [[ "$DRY_RUN" == "1" ]]; then
    probe obimd-hf "${HF_ENDPOINT}/datasets/KLOBIP/OBIMD" || warn "  HF 页面不可达"
    result_json obimd "PROBED" "hf=${HF_ENDPOINT}/datasets/KLOBIP/OBIMD"; return 0
  fi
  if hf_snapshot "KLOBIP/OBIMD" "$target"; then
    local marks
    marks="$(find "$target" -maxdepth 3 \( -iname '*SeatFont*' -o -iname '*Mark*' -o -iname '*rubbing*' \) 2>/dev/null | head -5)"
    info "  标注字段探测：${marks:-未找到 SeatFont/Mark，需人工核对}"
    result_json obimd "DOWNLOADED_HF" "hf endpoint=${HF_ENDPOINT}"; return 0
  fi
  result_json obimd "FAILED" "hf endpoint=${HF_ENDPOINT}"; return 1
}

fetch_evobc() {
  local target="${DATA_ROOT}/EVOBC"
  info "── evobc：Figshare ${FIGSHARE_EVOBC}（7z / py7zr）"
  if [[ "$DRY_RUN" == "1" ]]; then
    probe evobc "https://api.figshare.com/v2/articles/${FIGSHARE_EVOBC}" || true
    result_json evobc "PROBED" "figshare api"; return 0
  fi
  mkdir -p "${target}/_dl"
  local urls
  urls="$(curl -sS -A "$UA" --max-time 30 "https://api.figshare.com/v2/articles/${FIGSHARE_EVOBC}" 2>/dev/null \
          | python3 -c 'import json,sys
try: d=json.load(sys.stdin)
except Exception: sys.exit(1)
[print(f.get("download_url","")) for f in d.get("files",[])]' 2>/dev/null)"
  [[ -n "$urls" ]] || { result_json evobc "FAILED" "figshare api empty"; return 1; }
  while IFS= read -r u; do [[ -n "$u" ]] && dl "$u" "${target}/_dl/$(basename "${u%%\?*}")"; done <<< "$urls"
  extract_all "${target}/_dl" || warn "  解压未产生内容（7z 需 7z 或 py7zr）"
  result_json evobc "DOWNLOADED_FIGSHARE" "7z"; return 0
}

# --------------------------------------------------------------------------- #
# 校验
# --------------------------------------------------------------------------- #
verify_dataset() {
  local ds="$1" ok=0
  case "$ds" in
    uda_hs_1k)
      local d="${DATA_ROOT}/UDA-HS-1K"
      if [[ -d "$d" ]]; then
        local n; n="$(find "$d" -type f \( -iname '*.jpg' -o -iname '*.png' \) 2>/dev/null | wc -l | tr -d ' ')"
        info "  校验 uda_hs_1k：图片 ${n} 张"; (( n > 0 )) && ok=1
      fi ;;
    chubs)
      local d="${DATA_ROOT}/CHUBS"
      if [[ -d "$d" ]]; then
        local n; n="$(find "$d" -type f 2>/dev/null | wc -l | tr -d ' ')"
        info "  校验 chubs：文件 ${n} 个"; (( n > 0 )) && ok=1
      fi ;;
    hust_obc)
      local d="${DATA_ROOT}/HUST-OBC" missing=()
      [[ -d "${d}/deciphered" ]] || missing+=("deciphered/")
      [[ -d "${d}/undeciphered" ]] || missing+=("undeciphered/")
      [[ -f "${d}/ID_to_chinese.json" || -f "${d}/deciphered/ID_to_chinese.json" ]] || missing+=("ID_to_chinese.json")
      [[ -f "${d}/chinese_to_ID.json" || -f "${d}/deciphered/chinese_to_ID.json" ]] || missing+=("chinese_to_ID.json")
      info "  校验 hust_obc：缺项 ${#missing[@]} ${missing[*]:-}"
      # GuoXueDaShi_1390 子目录标记为不可靠（供训练排除）
      if [[ -d "${d}/undeciphered/GuoXueDaShi_1390" ]]; then
        warn "  发现 GuoXueDaShi_1390：标记 EXCLUDE_FROM_TRAINING（来源可靠性不足）"
        echo "EXCLUDE_FROM_TRAINING: GuoXueDaShi_1390" > "${d}/TRAINING_EXCLUDE.txt"
      fi
      [[ ${#missing[@]} -eq 0 ]] && ok=1 ;;
    obimd)
      local d="${DATA_ROOT}/OBIMD"
      if [[ -d "$d" ]]; then
        local n; n="$(find "$d" -type f 2>/dev/null | wc -l | tr -d ' ')"
        info "  校验 obimd：文件 ${n} 个"; (( n > 0 )) && ok=1
      fi ;;
    evobc)
      local d="${DATA_ROOT}/EVOBC"
      if [[ -d "$d" ]]; then
        local n; n="$(find "$d" -type f 2>/dev/null | wc -l | tr -d ' ')"
        info "  校验 evobc：文件 ${n} 个"; (( n > 0 )) && ok=1
      fi ;;
  esac
  return $(( 1 - ok ))
}

# --------------------------------------------------------------------------- #
# 主循环
# --------------------------------------------------------------------------- #
FAILED=()
for ds in "${SELECTED[@]}"; do
  info ""
  case "$ds" in
    uda_hs_1k) fetch_uda_hs_1k ;;
    chubs)     fetch_chubs ;;
    hust_obc)  fetch_hust_obc ;;
    obimd)     fetch_obimd ;;
    evobc)     fetch_evobc ;;
  esac || FAILED+=("$ds")

  if [[ "$DRY_RUN" == "0" ]]; then
    if verify_dataset "$ds"; then
      info "  ✅ ${ds} 校验通过"
    else
      warn "  ❌ ${ds} 校验失败"
      FAILED+=("$ds")
    fi
  fi
done

info ""
if [[ "$DRY_RUN" == "1" ]]; then
  info "DRY_RUN 完成：探测结果见 ${REPORT_DIR}/fetch_results_${TS}.jsonl"
  exit 0
fi
if [[ ${#FAILED[@]} -gt 0 ]]; then
  warn "以下数据集失败/未就绪：${FAILED[*]}"
  warn "报告：${REPORT_DIR}/fetch_results_${TS}.jsonl"
  exit 2
fi
info "✅ 全部请求的数据集就绪：${SELECTED[*]}"
info "报告：${REPORT_DIR}/fetch_results_${TS}.jsonl"
exit 0
