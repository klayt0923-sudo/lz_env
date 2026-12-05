"""冻结 Schema 的加载与校验入口。

**重要（F-7 已知问题，不改冻结文件）**
    冻结的 `Agent_Action_Schema.json` 把 `$comment` 写成 **字符串数组**，
    而 JSON Schema 规范要求 `$comment` 为字符串 → `Draft202012Validator.check_schema()`
    会判该 schema 本身不合法（实例校验不受影响，因为 `$comment` 是注解）。
    本模块的处理：
      1. 加载时把 `$comment` 抽到旁路 `annotations`，校验用副本（`$comment` 置为拼接串）；
      2. 因此 `check_schema` 可通过，实例校验语义不变；
      3. 该问题登记为 errata F-7（需 GPT 裁决是否解冻修改，**本轮不自行修改冻结文件**）。
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import mini_schema

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "spec" / "Agent_Action_Schema.json"

HAS_JSONSCHEMA = True
try:  # pragma: no cover - 环境相关
    import jsonschema as _js
except Exception:  # pragma: no cover
    _js = None
    HAS_JSONSCHEMA = False


@dataclass
class FrozenSchema:
    raw: dict                      # 冻结文件原样（含数组 $comment）
    annotations: list[str]         # 旁路保存的 $comment 行
    validation_copy: dict          # $comment 已规范化为字符串的副本
    engines: list[str] = field(default_factory=list)

    def validate(self, instance: Any, engine: str = "auto") -> list[str]:
        """返回错误消息列表（空 = 通过）。engine ∈ {auto, jsonschema, mini}。"""
        if engine == "auto":
            engine = "jsonschema" if HAS_JSONSCHEMA else "mini"
        if engine == "jsonschema":
            if not HAS_JSONSCHEMA:
                raise RuntimeError("jsonschema not installed")
            v = _js.Draft202012Validator(self.validation_copy)
            return [
                f"{'/'.join(map(str, e.absolute_path)) or '$'}: {e.message}"
                for e in sorted(v.iter_errors(instance), key=lambda e: list(e.absolute_path))
            ]
        if engine == "mini":
            return mini_schema.validate(instance, self.validation_copy)
        raise ValueError(f"unknown engine {engine!r}")

    def check_meta(self) -> list[str]:
        """Schema 自身合法性检查（会先规范化 $comment）。"""
        problems: list[str] = []
        if HAS_JSONSCHEMA:
            try:
                _js.Draft202012Validator.check_schema(self.validation_copy)
            except Exception as exc:  # pragma: no cover
                problems.append(f"jsonschema meta: {exc}")
        # 内置引擎：解析全部 $ref
        try:
            v = mini_schema.Validator(self.validation_copy)
            def walk(node, path="$"):
                if isinstance(node, dict):
                    if "$ref" in node:
                        v._resolve(node["$ref"])
                    for k, sub in node.items():
                        walk(sub, f"{path}.{k}")
                elif isinstance(node, list):
                    for i, sub in enumerate(node):
                        walk(sub, f"{path}[{i}]")
            walk(self.validation_copy)
        except Exception as exc:
            problems.append(f"mini meta: {exc}")
        return problems


def load(path: Path | str = SCHEMA_PATH) -> FrozenSchema:
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    comment = raw.get("$comment")
    if isinstance(comment, list):
        annotations = [str(x) for x in comment]
    elif isinstance(comment, str):
        annotations = comment.splitlines()
    else:
        annotations = []

    vc = copy.deepcopy(raw)
    vc["$comment"] = "\n".join(annotations)      # 规范化为字符串（F-7 workaround）
    return FrozenSchema(raw=raw, annotations=annotations, validation_copy=vc,
                        engines=["jsonschema"] if HAS_JSONSCHEMA else ["mini"])


def defs_count(fs: FrozenSchema) -> int:
    return len(fs.raw.get("$defs", {}))
