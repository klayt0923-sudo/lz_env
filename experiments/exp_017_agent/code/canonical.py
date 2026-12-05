"""规范化序列化与哈希（v3.1.4 §ID/序列化纪律）。

规范（与规格逐字一致）：
    canonical = json.dumps(obj, sort_keys=True, separators=(',', ':'),
                           ensure_ascii=False, allow_nan=False)
    浮点在序列化前四舍五入到 12 位有效数字。
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

FLOAT_SIG_DIGITS = 12


def round_sig(x: float, sig: int = FLOAT_SIG_DIGITS) -> float:
    """四舍五入到 sig 位有效数字；0.0 与特殊值原样返回。"""
    if not isinstance(x, float):
        x = float(x)
    if x == 0.0 or not math.isfinite(x):
        return x
    digits = sig - int(math.floor(math.log10(abs(x)))) - 1
    return round(x, digits)


def _normalise(obj: Any) -> Any:
    """递归：float → 12 位有效数字；tuple/list → list；dict 保持原键。"""
    if isinstance(obj, float):
        return round_sig(obj)
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return obj
    if isinstance(obj, dict):
        return {k: _normalise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalise(v) for v in obj]
    if hasattr(obj, "item"):  # numpy 标量
        return _normalise(obj.item())
    raise TypeError(f"cannot canonicalise {type(obj)!r}")


def canonical_json(obj: Any) -> str:
    """返回 canonical 字符串（不含结尾换行）。"""
    return json.dumps(
        _normalise(obj),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def canonical_bytes(obj: Any) -> bytes:
    return canonical_json(obj).encode("utf-8")


def sha256_hex(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def sha256_of(obj: Any) -> str:
    """对任意可规范化对象求 SHA256。"""
    return sha256_hex(canonical_bytes(obj))


def evidence_id(
    kind: str,
    candidate: int,
    query_id: int,
    support_ids,
    action_params: dict,
    tool_version: str,
) -> str:
    """E + sha256(canonical({kind,candidate,query_id,sorted(support_ids),
    canonical_action_params,tool_version}))[:32]"""
    payload = {
        "kind": kind,
        "candidate": int(candidate),
        "query_id": int(query_id),
        "support_ids": sorted(int(s) for s in support_ids),
        "action_params": action_params,
        "tool_version": tool_version,
    }
    return "E" + sha256_of(payload)[:32]


def dedup_key(action: str, candidate, input_evidence_ids, action_params: dict) -> str:
    """(action, candidate, canonical_input_evidence_ids, canonical_action_params)."""
    payload = {
        "action": action,
        "candidate": None if candidate is None else int(candidate),
        "input_evidence_ids": tuple(sorted(set(input_evidence_ids or ()))),
        "action_params": action_params,
    }
    return sha256_of(payload)


def card_id_from_sha(sha: str) -> str:
    return "C" + sha[:32]
