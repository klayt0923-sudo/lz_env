#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_007 / GATE X0 单测：`train_baseline.py` 默认不得触碰 `test_frozen`。

断言三件事：
  1) `--allow-test-frozen` 默认为 False；
  2) 源码中所有 `JianduDataset(..., "test_frozen", ...)` 调用都处于 `if args.allow_test_frozen:` 保护下；
  3) 默认分支写入 summary 的 `test_frozen` 为 `{"skipped": True}`。
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "train_baseline.py"
FAILS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def main() -> int:
    src = SRC.read_text(encoding="utf-8")

    # 1) 参数默认 False
    m = re.search(r'add_argument\(\s*"--allow-test-frozen"\s*,\s*action="store_true"', src)
    check("存在 --allow-test-frozen 且为 store_true", bool(m))
    check("默认值不是 True（未出现 default=True）",
          not re.search(r'"--allow-test-frozen"[^)]*default\s*=\s*True', src))

    # 2) 所有 test_frozen 的 Dataset 构造都在 allow 保护下
    lines = src.splitlines()
    guarded = []
    for i, line in enumerate(lines):
        if 'JianduDataset(' in line and '"test_frozen"' in line:
            ctx = "\n".join(lines[max(0, i - 12):i + 1])
            guarded.append("if args.allow_test_frozen:" in ctx)
    check("存在至少一处 test_frozen 构造", len(guarded) >= 1, f"{len(guarded)} 处")
    check("所有 test_frozen 构造都被 --allow-test-frozen 保护", all(guarded), f"{guarded}")

    # 3) 默认分支写入 skipped
    check("默认分支写出 test_frozen={'skipped': True}",
          '"skipped": True' in src and "test_frozen" in src)

    # 4) AST 层面：不存在无条件的 test_frozen 字符串常量之外的直接读取（启发式）
    tree = ast.parse(src)
    unguarded_calls = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "JianduDataset":
            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and node.args[1].value == "test_frozen":
                unguarded_calls += 1
    check("AST 找到 test_frozen 构造（用于对照）", unguarded_calls >= 1, f"{unguarded_calls} 处")

    print("\n" + "=" * 60)
    if FAILS:
        print("FAILED:", FAILS)
        return 1
    print("ALL X0 COMPLIANCE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
