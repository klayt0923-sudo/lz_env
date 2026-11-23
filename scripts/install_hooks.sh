#!/usr/bin/env bash
# =============================================================================
# install_hooks.sh —— 安装 git pre-commit 门禁（scripts/guard_commit.py）
#
# 效果：每次 `git commit` 前自动检查暂存区，重资产/大文件（>10MB）直接拦截，
#       把 AGENT_RULES §2.2 从“靠自觉”变成“物理拦截”。
#
# 用法：
#   bash scripts/install_hooks.sh            # 安装
#   bash scripts/install_hooks.sh --uninstall
#   bash scripts/install_hooks.sh --status
# =============================================================================
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOOK="${REPO_ROOT}/.git/hooks/pre-commit"

# 找一个可用的 python（远程 Linux 常见 python3，本地 Windows 也能命中）
PY=""
for cand in python3 python; do
  if command -v "$cand" >/dev/null 2>&1; then PY="$cand"; break; fi
done

case "${1:-install}" in
  --uninstall|uninstall)
    if [[ -f "$HOOK" ]] && grep -q 'guard_commit.py' "$HOOK" 2>/dev/null; then
      rm -f "$HOOK"; echo "[hook] 已移除 pre-commit 门禁"
    else
      echo "[hook] 没有由本脚本安装的 pre-commit（未改动）"
    fi
    exit 0 ;;
  --status|status)
    if [[ -f "$HOOK" ]]; then echo "[hook] 已存在：$HOOK"; grep -q 'guard_commit.py' "$HOOK" && echo "[hook] 是本仓库的 guard 门禁" || echo "[hook] 但内容不是 guard_commit.py"; else echo "[hook] 未安装"; fi
    exit 0 ;;
esac

[[ -n "$PY" ]] || { echo "ERROR: 找不到 python/python3，无法安装门禁" >&2; exit 2; }
[[ -d "${REPO_ROOT}/.git" ]] || { echo "ERROR: ${REPO_ROOT} 不是 git 仓库" >&2; exit 2; }

cat > "$HOOK" <<'EOF'
#!/usr/bin/env bash
# 由 scripts/install_hooks.sh 安装：拦截重资产与大文件（AGENT_RULES §2.2）
# 注意：Windows 上 python3 可能是 Microsoft Store 的占位程序，必须实际执行验证。
set -uo pipefail
cd "$(git rev-parse --show-toplevel)" || exit 1
for p in "${DSH_PYTHON:-}" python3 python py; do
  [ -n "$p" ] || continue
  if command -v "$p" >/dev/null 2>&1 && "$p" -c 'import sys' >/dev/null 2>&1; then
    exec "$p" scripts/guard_commit.py --quiet-pass
  fi
done
echo "[hook] 找不到可用的 python，跳过提交门禁（请手动跑 scripts/guard_commit.py）" >&2
exit 0
EOF
chmod +x "$HOOK"

echo "[hook] ✅ 已安装 pre-commit 门禁：${HOOK}"
echo "[hook] 自测： python scripts/guard_commit.py"
