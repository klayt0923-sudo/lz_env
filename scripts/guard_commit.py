#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""提交前门禁：挡住重资产、大文件与隐私文件进入 Git 历史。

规则（对应 AGENT_RULES §2.2「严禁提交重资产与大文件」）：

1. 命中禁止路径（`数据集/ data/ datasets/ checkpoints/ wandb/ runs/ logs/`、`.env*`）→ 拒绝；
2. 命中禁止扩展名（权重 / 音视频 / 归档）→ 拒绝；
3. **任何单文件 > 10MB 一律拒绝**，唯一例外是 `figures/` 下的图（png/jpg/svg/pdf），且单图 ≤ 5MB；
4. 只检查**暂存区**（`git diff --cached`），并用 index blob 的真实大小判断，不受工作区改动影响。

用法：
    python scripts/guard_commit.py                 # 检查暂存区，违规退出 1
    python scripts/guard_commit.py --quiet-pass     # 通过时安静（给 pre-commit hook 用）
    python scripts/guard_commit.py --all-tracked    # 体检已入库文件（历史体检）

安装为 git hook：`bash scripts/install_hooks.sh`
"""

from __future__ import annotations

import argparse
import fnmatch
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

# 禁止入库的路径前缀（相对仓库根）
FORBIDDEN_DIRS = (
    "数据集/", "data/", "datasets/", "checkpoints/", "wandb/", "runs/", "logs/",
    "outputs/", "secrets/", "credentials/",
)
# 禁止入库的扩展名
FORBIDDEN_EXT = {
    ".pt", ".pth", ".ckpt", ".bin", ".safetensors", ".onnx", ".h5", ".hdf5",
    ".npy", ".npz", ".pkl", ".pickle", ".tar", ".gz", ".tgz", ".zip", ".7z", ".rar",
    ".wav", ".flac", ".mp3", ".mp4", ".avi", ".mov", ".mkv", ".webm",
    ".pdf", ".pptx", ".ppt", ".docx", ".xlsx",
    ".pem", ".key",
}
# 图表例外：允许入库，但单图有更小的体积上限
FIGURE_DIRS = ("figures/", "paper/figures/")
FIGURE_EXT = {".png", ".jpg", ".jpeg", ".svg", ".webp", ".pdf"}

MAX_FILE_MB = 10.0
MAX_FIGURE_MB = 5.0


def sh(args: List[str], timeout: int = 60) -> str:
    try:
        out = subprocess.run(args, cwd=str(REPO_ROOT), capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=timeout)
        return (out.stdout or "").strip()
    except Exception:
        return ""


def staged_files() -> List[str]:
    diff = sh(["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"])
    return [ln.strip() for ln in diff.splitlines() if ln.strip()]


def tracked_files() -> List[str]:
    out = sh(["git", "ls-files"])
    return [ln.strip() for ln in out.splitlines() if ln.strip()]


def blob_size(path: str, staged: bool) -> int:
    """返回 index 中该文件的字节数（staged）或工作区文件大小。"""
    if staged:
        meta = sh(["git", "ls-files", "-s", "--", path])
        if meta:
            parts = meta.split()
            if len(parts) >= 4:
                sha = parts[1]
                raw = sh(["git", "cat-file", "-s", sha])
                if raw.isdigit():
                    return int(raw)
    try:
        return (REPO_ROOT / path).stat().st_size
    except OSError:
        return 0


def is_figure(path: str) -> bool:
    p = path.replace("\\", "/")
    return any(p.startswith(d) for d in FIGURE_DIRS) and Path(p).suffix.lower() in FIGURE_EXT


def is_forbidden(path: str) -> Tuple[bool, str]:
    p = path.replace("\\", "/")
    # 数据目录里只允许“代码/说明”，原始数据一律禁止
    if p.startswith("data/") or "/data/" in p:
        if Path(p).suffix.lower() in {".py", ".md", ".sh", ".yaml", ".yml"}:
            return False, ""
        return True, "禁止路径 data/（仅允许 *.py/*.md/*.sh/*.yaml）"
    for d in FORBIDDEN_DIRS:
        if p.startswith(d) or f"/{d}" in p:
            return True, f"禁止路径 {d}"
    if "/" not in p and p.startswith(".env"):
        return True, "隐私配置 .env"
    if p.startswith(".env"):
        return True, "隐私配置 .env"
    # 冻结清单允许确定性压缩包（.csv.gz / .json.gz 属于轻量元数据）
    if p.endswith((".csv.gz", ".json.gz")):
        return False, ""
    ext = Path(p).suffix.lower()
    if ext in FORBIDDEN_EXT and not is_figure(p):
        return True, f"禁止扩展名 {ext}"
    return False, ""


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="提交前门禁：拦截大文件与重资产")
    ap.add_argument("--quiet-pass", action="store_true", help="通过时不打印")
    ap.add_argument("--all-tracked", action="store_true", help="检查已入库文件而非暂存区")
    ap.add_argument("--max-mb", type=float, default=MAX_FILE_MB, help="单文件上限（MB，默认 10）")
    ap.add_argument("--figure-max-mb", type=float, default=MAX_FIGURE_MB, help="单图上限（MB，默认 5）")
    args = ap.parse_args(argv)

    files = tracked_files() if args.all_tracked else staged_files()
    if not files:
        if not args.quiet_pass:
            print("[guard] 暂存区为空，无需检查")
        return 0

    violations: List[str] = []
    for f in files:
        bad, why = is_forbidden(f)
        size = blob_size(f, staged=not args.all_tracked)
        mb = size / (1024 * 1024)

        if bad:
            violations.append(f"  ✗ {f}  （{why}，{mb:.2f} MB）— 执行 `git restore --staged {f}` 移出暂存区")
            continue
        if is_figure(f):
            if mb > args.figure_max_mb:
                violations.append(f"  ✗ {f}  （图表 {mb:.2f} MB > {args.figure_max_mb} MB）— 压缩到 5MB 以内再提交")
            continue
        if mb > args.max_mb:
            violations.append(f"  ✗ {f}  （{mb:.2f} MB > {args.max_mb} MB）— AGENT_RULES §2.2 禁止提交")

    if violations:
        print("\n[guard] ❌ 提交被拦截，共 {} 项违规：".format(len(violations)), file=sys.stderr)
        print("\n".join(violations), file=sys.stderr)
        print("\n如果确认是误报（例如必须入库的小样本），把它加进 .gitignore 的例外，"
              "或先用 `git restore --staged <file>` 移出暂存区。", file=sys.stderr)
        return 1

    if not args.quiet_pass:
        heaviest = max(files, key=lambda x: blob_size(x, staged=not args.all_tracked))
        size = blob_size(heaviest, staged=not args.all_tracked) / (1024 * 1024)
        print(f"[guard] ✅ 通过：{len(files)} 个文件，最大 {heaviest}（{size:.2f} MB）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
