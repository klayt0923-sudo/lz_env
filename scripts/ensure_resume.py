#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""断点续训解析器 —— 训练脚本里的 `--resume auto` 就靠它。

设计目标（预约制算力：实验室 3090 分时段、AutoDL 按小时计费）：

1. **零依赖**：只用标准库，任何 Python ≥3.8 环境可直接跑，不需要 torch。
2. **确定性**：按「训练步数 > 文件名 > mtime」排序，绝不随机挑文件。
3. **失败安全**：找不到 checkpoint 时返回“从头训练”，不抛异常打断启动脚本。
4. **可被训练代码直接 import**，也可作为 CLI 给 bash 脚本用。

典型的训练脚本接入方式：

    from scripts.ensure_resume import resolve_resume

    ckpt, step = resolve_resume("checkpoints/E001", args.resume)   # args.resume 可为 "auto"/"off"/路径
    if ckpt is None:
        model = build_model()
        global_step = 0
    else:
        state = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(state["model"])
        global_step = state.get("global_step", step)

命令行用法（bash 启动脚本里最常用）：

    # 打印解析出的 checkpoint 路径（没有则退出码 2，stdout 为空）
    CKPT=$(python scripts/ensure_resume.py --ckpt-dir checkpoints/E001 --mode auto)

    # 给训练命令拼参数
    python scripts/ensure_resume.py --ckpt-dir checkpoints/E001 --mode auto --format export
    # -> RESUME_FROM=checkpoints/E001/last.ckpt

    # 看机器可读信息，便于写日志
    python scripts/ensure_resume.py --ckpt-dir checkpoints/E001 --mode auto --format json
    # -> {"mode": "auto", "resume": "...", "step": 3200, "all": [...]}

退出码约定：
    0  找到 checkpoint（或显式路径存在）
    1  参数/环境错误
    2  没有可用 checkpoint（正常情况：从头开始训练）
    3  显式指定的路径不存在
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

# 视为“训练存档”的扩展名。新增格式在这里加即可。
CKPT_SUFFIXES: Tuple[str, ...] = (
    ".ckpt",
    ".pt",
    ".pth",
    ".bin",
    ".safetensors",
    ".tar",
)

# 文件名里的步数：优先匹配 step/iter/epoch 前缀，其次匹配裸数字。
# 例：step_3200.ckpt / epoch-4.pt / last.ckpt / 000012.ckpt
_STEP_PATTERNS = (
    re.compile(r"(?:step|steps|iter|iters|it|epoch|ep|global_step)[-_=]?(\d+)", re.I),
    re.compile(r"(?:^|[^0-9])(\d{2,})(?:[^0-9]|$)"),
)

# 这些名字优先被视作“最新”，因为它们通常由训练框架在每次保存时覆盖写入。
_LATEST_NAMES = ("last", "latest", "newest", "final", "last_model", "checkpoint_last")


def parse_step(path: Path) -> int:
    """从文件名解析训练步数；解析不到返回 -1（排序时最靠后）。"""
    name = path.stem
    for pat in _STEP_PATTERNS:
        m = pat.search(name)
        if m:
            try:
                return int(m.group(1))
            except ValueError:
                continue
    # 形如 last / latest 的“滚动存档”：给一个人为中等的步数，靠 mtime 决胜负
    if name.lower() in _LATEST_NAMES:
        return 0
    return -1


def iter_checkpoints(
    ckpt_dir: os.PathLike | str,
    suffixes: Sequence[str] = CKPT_SUFFIXES,
    recursive: bool = False,
) -> Iterable[Path]:
    """枚举目录下的 checkpoint 文件（跳过目录、临时文件和隐藏文件）。"""
    root = Path(ckpt_dir)
    if not root.is_dir():
        return
    walker = root.rglob("*") if recursive else root.glob("*")
    for p in walker:
        if not p.is_file():
            continue
        if p.name.startswith(".") or p.name.endswith(".tmp") or p.name.endswith(".part"):
            continue
        if p.suffix.lower() in suffixes:
            yield p


def latest_checkpoint(
    ckpt_dir: os.PathLike | str,
    suffixes: Sequence[str] = CKPT_SUFFIXES,
    recursive: bool = False,
    prefer: Sequence[str] = _LATEST_NAMES,
) -> Optional[Tuple[Path, int]]:
    """返回 (最新 checkpoint 路径, 步数)；没有则返回 None。

    排序键：`(优先名命中, 解析出的步数, mtime, 文件名)`
    —— 先照顾 `last.ckpt` 这类滚动存档，再比步数，最后用 mtime 兜底，
    保证“同名覆盖写”的框架也能选对文件，且结果可复现。
    """
    cands: List[Tuple[int, int, int, str, Path, int]] = []
    for p in iter_checkpoints(ckpt_dir, suffixes, recursive):
        step = parse_step(p)
        stem_l = p.stem.lower()
        is_pref = 1 if any(stem_l == n or stem_l.startswith(n + "_") or stem_l.startswith(n + "-") for n in prefer) else 0
        try:
            mtime_ns = p.stat().st_mtime_ns
        except OSError:
            mtime_ns = 0
        cands.append((is_pref, step, mtime_ns, p.name, p, step))

    if not cands:
        return None

    # 两级排序：优先名 > 步数 > mtime > 文件名
    cands.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
    best = cands[-1]
    return best[4], best[5]


def resolve_resume(
    ckpt_dir: os.PathLike | str,
    mode: str = "auto",
    suffixes: Sequence[str] = CKPT_SUFFIXES,
    recursive: bool = False,
    verbose: bool = True,
) -> Tuple[Optional[Path], int]:
    """把 `--resume` 的取值解析成 (checkpoint 路径, 起始步数)。

    mode 取值：
        "auto" / "latest" / "1" / "true"  -> 自动挑最新 checkpoint
        "off" / "none" / "0" / "false" / "" -> 不续训，从头开始
        "<路径>"                            -> 使用该路径（不存在则返回 None）
    """
    mode_raw = "" if mode is None else str(mode)
    mode = mode_raw.strip()

    def log(msg: str) -> None:
        if verbose:
            print(f"[ensure_resume] {msg}", file=sys.stderr)

    if mode.lower() in ("", "off", "none", "no", "0", "false", "scratch", "from_scratch"):
        log("mode=off，从头训练")
        return None, 0

    if mode.lower() in ("auto", "latest", "last", "yes", "1", "true", "resume"):
        found = latest_checkpoint(ckpt_dir, suffixes, recursive)
        if found is None:
            log(f"mode=auto，但 {ckpt_dir} 下没有可用 checkpoint → 从头训练")
            return None, 0
        ckpt, step = found
        log(f"mode=auto → 续训自 {ckpt}（step={step}）")
        return ckpt, step

    # 显式路径
    p = Path(os.path.expanduser(mode))
    if p.is_file():
        log(f"mode=explicit → {p}（step={parse_step(p)}）")
        return p, parse_step(p)
    log(f"指定的 checkpoint 不存在：{p}")
    return None, 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="解析 --resume auto：找到最新的训练 checkpoint（零依赖，可在训练脚本或 bash 中调用）",
    )
    ap.add_argument("--ckpt-dir", required=True, help="checkpoint 目录，例如 checkpoints/E001")
    ap.add_argument("--mode", default="auto", help='auto | off | 显式路径（默认 auto）')
    ap.add_argument("--pattern", default=None,
                    help='自定义扩展名过滤，逗号分隔，例如 ".ckpt,.pt"（默认覆盖常见格式）')
    ap.add_argument("--recursive", action="store_true", help="递归搜索子目录")
    ap.add_argument("--format", default="path", choices=["path", "export", "json"],
                    help="path=只打印路径；export=打印 RESUME_FROM=...；json=完整信息")
    ap.add_argument("--quiet", action="store_true", help="不打印 stderr 说明")
    args = ap.parse_args(argv)

    suffixes = CKPT_SUFFIXES
    if args.pattern:
        suffixes = tuple(
            s.strip() if s.strip().startswith(".") else "." + s.strip()
            for s in args.pattern.split(",")
            if s.strip()
        )

    ckpt, step = resolve_resume(
        args.ckpt_dir,
        args.mode,
        suffixes=suffixes,
        recursive=args.recursive,
        verbose=not args.quiet,
    )

    explicit = args.mode.strip().lower() not in (
        "", "off", "none", "no", "0", "false", "scratch", "from_scratch",
        "auto", "latest", "last", "yes", "1", "true", "resume",
    )

    if args.format == "json":
        payload = {
            "mode": "explicit" if explicit else ("auto" if ckpt is not None else "off"),
            "resume": str(ckpt) if ckpt else None,
            "step": step,
            "ckpt_dir": str(args.ckpt_dir),
            "all": [str(p) for p in iter_checkpoints(args.ckpt_dir, suffixes, args.recursive)],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif ckpt is not None:
        if args.format == "export":
            print(f'RESUME_FROM="{ckpt}"')
            print(f"RESUME_STEP={step}")
        else:
            print(str(ckpt))

    if ckpt is not None:
        return 0
    return 3 if explicit else 2


if __name__ == "__main__":
    sys.exit(main())
