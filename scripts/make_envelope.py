#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成跨智能体信封（DSH → Gemini），见 AGENT_RULES §5。

每次任务完成（冒烟通过 / 实验结束 / 连续 3 轮修 Bug 失败）都要在回复末尾贴一个
独立的 markdown 代码块，让用户一键复制给 Gemini。本脚本负责把碎信息拼成那个块。

用法：
    # 冒烟汇报（读 smoke_result.json + 冒烟日志尾部）
    python scripts/make_envelope.py --exp exp_001_baseline --stage smoke

    # 实验回执（整份 RECEIPT.md）
    python scripts/make_envelope.py --exp exp_001_baseline --stage receipt

    # 异常求助（traceback + 上下文 + 改动文件）
    python scripts/make_envelope.py --exp exp_001_baseline --stage help --log experiments/exp_001_baseline/logs/train_x.log

    # 阶段自动判定：有 traceback → help，有 RECEIPT → receipt，只剩冒烟结果 → smoke
    python scripts/make_envelope.py --exp exp_001_baseline

输出即为可复制的 markdown 代码块（含开头方括号头与结尾“下一步请 Gemini”）。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
STAGE_CN = {
    "smoke": "冒烟汇报",
    "receipt": "实验回执",
    "help": "异常求助",
}


def sh(args: List[str]) -> str:
    try:
        r = subprocess.run(args, cwd=str(REPO_ROOT), capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=30)
        return (r.stdout or "").strip()
    except Exception:
        return ""


def newest(paths: List[Path]) -> Optional[Path]:
    items = [p for p in paths if p.is_file()]
    return max(items, key=lambda p: p.stat().st_mtime) if items else None


def read(path: Optional[Path], limit_lines: int = 0) -> str:
    if path is None or not path.is_file():
        return ""
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return ""
    if limit_lines and len(text.splitlines()) > limit_lines:
        lines = text.splitlines()
        text = "\n".join([f"...（前面省略 {len(lines) - limit_lines} 行）...", *lines[-limit_lines:]])
    return text.rstrip()


def detect_stage(exp_dir: Path) -> str:
    logs = sorted((exp_dir / "logs").glob("*.log")) if (exp_dir / "logs").is_dir() else []
    for log in sorted(logs, key=lambda p: p.stat().st_mtime, reverse=True)[:3]:
        txt = read(log, 400)
        if "Traceback (most recent call last)" in txt:
            return "help"
    if (exp_dir / "RECEIPT.md").is_file():
        return "receipt"
    if (exp_dir / "smoke_result.json").is_file():
        return "smoke"
    return "smoke"


def smoke_summary(exp_dir: Path) -> str:
    j = exp_dir / "smoke_result.json"
    if not j.is_file():
        logs = sorted((exp_dir / "logs").glob("smoke_*.log"))
        return read(newest(logs), 60) or "（未找到冒烟结果）"
    try:
        data = json.loads(j.read_text(encoding="utf-8-sig"))
    except Exception:
        return read(j, 60)
    lines = [
        f"判定: {data.get('verdict', '?')}    退出码: {data.get('exit_code', '?')}    耗时: {data.get('duration_sec', '?')}s",
        f"GPU: CUDA_VISIBLE_DEVICES={data.get('gpu', '')}    步数: {data.get('steps', '?')}",
        f"命令: {data.get('command', '')}",
        "",
        "| 检查 | 名称 | 结果 | 备注 |",
        "|---|---|---|---|",
    ]
    for c in data.get("checks", []):
        lines.append(f"| {c.get('id')} | {c.get('name')} | {'PASS' if c.get('pass') else 'FAIL'} | {c.get('detail', '')} |")
    log = exp_dir / "logs" / Path(str(data.get("log", ""))).name
    tail = read(log if log.is_file() else newest(sorted((exp_dir / "logs").glob("smoke_*.log"))), 25)
    if tail:
        lines += ["", "```text", tail, "```"]
    return "\n".join(lines)


def help_summary(exp_dir: Path, log: Optional[Path]) -> str:
    if log is None:
        log = newest(sorted((exp_dir / "logs").glob("*.log")))
    text = read(log, 0)
    tb = ""
    if "Traceback (most recent call last)" in text:
        lines = text.splitlines()
        idx = max(i for i, ln in enumerate(lines) if "Traceback (most recent call last)" in ln)
        tb = "\n".join(lines[idx:][-40:])
    else:
        tb = read(log, 40)

    sha = sh(["git", "rev-parse", "--short", "HEAD"]) or "?"
    branch = sh(["git", "rev-parse", "--abbrev-ref", "HEAD"]) or "?"
    changed = sh(["git", "diff", "--name-only", "HEAD~1..HEAD"]) or "（无法获取）"
    stat = sh(["git", "diff", "--stat", "HEAD~1..HEAD"]) or ""

    return "\n".join([
        f"分支: {branch}    最近提交: {sha}",
        f"日志: {log}",
        "",
        "**报错栈（尾部 40 行）**",
        "```text",
        tb or "（日志里没有 traceback）",
        "```",
        "",
        "**本次改动文件**",
        "```text",
        changed,
        stat,
        "```",
        "",
        "**已尝试的修复**（DSH 自填，最多 3 轮）",
        "1. `<改了什么 → 结果>`",
        "2. `...`",
        "3. `...`",
    ])


def sanitize(text: str) -> str:
    """去掉正文里的三反引号围栏，避免提前关闭外层 ```markdown 块。

    信封整体必须是一个独立的 markdown 代码块；正文（日志、RECEIPT）里自带的
    ```text / ```bash 围栏会让外层在复制粘贴后提前闭合。这里把围栏行去掉、
    代码内容缩进 4 空格，语义不变、观感不变，但不会再打断外层。
    """
    out: List[str] = []
    in_code = False
    for ln in text.splitlines():
        if ln.strip().startswith("```"):
            in_code = not in_code
            out.append("")
            continue
        cleaned = ln.replace("```", "'''")
        out.append(("    " + cleaned) if in_code else cleaned)
    return "\n".join(out)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="生成 DSH → Gemini 跨智能体信封")
    ap.add_argument("--exp", required=True, help="实验目录名，如 exp_001_baseline")
    ap.add_argument("--stage", default="auto", choices=["auto", "smoke", "receipt", "help"])
    ap.add_argument("--log", default="", help="异常求助用的日志路径（默认取最新 train_*.log）")
    ap.add_argument("--max-lines", type=int, default=0, help="回执正文最大行数（0=不截断）")
    ap.add_argument("--body", default="", help="替换正文：给一句话摘要或自定义内容")
    ap.add_argument("--no-sanitize", action="store_true", help="调试用：保留正文里的三反引号围栏（会打断信封）")
    args = ap.parse_args(argv)

    exp_dir = REPO_ROOT / "experiments" / args.exp
    if not exp_dir.is_dir() and (REPO_ROOT / args.exp).is_dir():
        exp_dir = REPO_ROOT / args.exp
    if not exp_dir.is_dir():
        print(f"ERROR: 找不到实验目录 {exp_dir}", file=sys.stderr)
        return 2

    stage = detect_stage(exp_dir) if args.stage == "auto" else args.stage
    if args.body:
        body = args.body
    elif stage == "receipt":
        body = read(exp_dir / "RECEIPT.md", args.max_lines) or "（RECEIPT.md 尚未生成）"
    elif stage == "help":
        body = help_summary(exp_dir, Path(args.log) if args.log else None)
    else:
        body = smoke_summary(exp_dir)

    body = body if args.no_sanitize else sanitize(body)
    print("```markdown")
    print(f"[FROM: DSH -> TO: Gemini | 阶段: {STAGE_CN[stage]} | 实验: {args.exp}]")
    print(body)
    print("下一步请 Gemini：分析上述结果，决定进入下一轮 SPEC 迭代或合并成文。")
    print("```")
    return 0


if __name__ == "__main__":
    sys.exit(main())
