"""E11-0 放行守卫。

**任何 GPU 相关脚本必须先过此守卫**：
    环境变量 `EXP017_E11_0_RELEASE` 必须存在，且形如 `E11-0-GRANTED-<ISO 日期>`。
    否则脚本以退出码 2 结束，且**不写任何产物、不导入 torch、不触碰 CUDA**。

释放令示例：
    $env:EXP017_E11_0_RELEASE = "E11-0-GRANTED-2026-12-07T14:40+08:00"
"""

from __future__ import annotations

import os
import re
import sys
from datetime import datetime, timezone

RELEASE_ENV = "EXP017_E11_0_RELEASE"
RELEASE_PATTERN = re.compile(r"^E11-0-GRANTED-(\d{4}-\d{2}-\d{2})")


class NotReleased(RuntimeError):
    pass


def release_token() -> str | None:
    token = os.environ.get(RELEASE_ENV)
    if not token:
        return None
    if not RELEASE_PATTERN.match(token):
        raise NotReleased(f"{RELEASE_ENV} present but malformed: {token!r}")
    return token


def require_release(script: str) -> str:
    token = release_token()
    if token is None:
        sys.stderr.write(
            f"[E11-0 BLOCKED] {script}: no GPU release.\n"
            f"  set {RELEASE_ENV}=E11-0-GRANTED-<YYYY-MM-DD> after the reservation is confirmed.\n"
            "  this run did NOT import torch and did NOT touch CUDA.\n"
        )
        raise SystemExit(2)
    return token


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
