"""内置最小 JSON Schema 校验器（Draft 2020-12 子集）。

为什么需要它：lab-3090 的实验环境不保证安装 `jsonschema`，而 E11-0 必须能在
"零额外依赖"下完成 Schema 校验。本模块只实现冻结 Schema 实际用到的关键字：

    $ref(仅本地 #/$defs/...)、type、enum、const、pattern、minLength、maxLength、
    minimum、maximum、minItems、maxItems、uniqueItems、prefixItems、items、
    minProperties、maxProperties、required、properties、additionalProperties(bool)、
    allOf、anyOf、oneOf、not、if/then/else

语义与 Draft 2020-12 一致（`if` 不通过时 `then` 不生效；`oneOf` 要求恰一个分支通过）。
"""

from __future__ import annotations

import re
from typing import Any, Iterable

TYPE_MAP = {
    "object": dict,
    "array": list,
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "null": type(None),
}


class SchemaError(ValueError):
    """Schema 自身不合法（非实例不合法）。"""


def _is_type(value: Any, name: str) -> bool:
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if name == "boolean":
        return isinstance(value, bool)
    if name == "null":
        return value is None
    expected = TYPE_MAP.get(name)
    if expected is None:
        raise SchemaError(f"unknown type {name!r}")
    if name == "object":
        return isinstance(value, dict)
    if name == "array":
        return isinstance(value, list)
    if name == "string":
        return isinstance(value, str)
    return isinstance(value, expected)


def _json_equal(a: Any, b: Any) -> bool:
    """JSON 相等语义：bool 与 int 不相等；list/dict 逐元素。"""
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    return a == b


class Validator:
    def __init__(self, schema: dict):
        self.root = schema

    # -- 对外 ---------------------------------------------------------------
    def iter_errors(self, instance: Any) -> Iterable[str]:
        yield from self._validate(instance, self.root, "$")

    def is_valid(self, instance: Any) -> bool:
        return next(self.iter_errors(instance), None) is None

    # -- 内部 ---------------------------------------------------------------
    def _resolve(self, ref: str) -> dict:
        if not ref.startswith("#/"):
            raise SchemaError(f"only local refs supported, got {ref!r}")
        node: Any = self.root
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, dict) or part not in node:
                raise SchemaError(f"unresolvable ref {ref!r}")
            node = node[part]
        return node

    def _validate(self, inst: Any, sch: Any, path: str) -> Iterable[str]:
        if sch is True or sch == {}:
            return
        if sch is False:
            yield f"{path}: forbidden"
            return
        if not isinstance(sch, dict):
            raise SchemaError(f"{path}: schema node must be object/bool")

        if "$ref" in sch:
            yield from self._validate(inst, self._resolve(sch["$ref"]), path)
            # 同一层可并存其它关键字（本 schema 未使用，但按规范继续校验）
            rest = {k: v for k, v in sch.items() if k != "$ref"}
            if rest:
                yield from self._validate(inst, rest, path)
            return

        # type
        if "type" in sch:
            types = sch["type"] if isinstance(sch["type"], list) else [sch["type"]]
            if not any(_is_type(inst, t) for t in types):
                yield f"{path}: expected type {types}, got {type(inst).__name__}"

        # const / enum
        if "const" in sch and not _json_equal(inst, sch["const"]):
            yield f"{path}: expected const {sch['const']!r}, got {inst!r}"
        if "enum" in sch and not any(_json_equal(inst, v) for v in sch["enum"]):
            yield f"{path}: {inst!r} not in enum {sch['enum']!r}"

        # string
        if isinstance(inst, str):
            if "pattern" in sch and re.search(sch["pattern"], inst) is None:
                yield f"{path}: {inst!r} does not match {sch['pattern']!r}"
            if "minLength" in sch and len(inst) < sch["minLength"]:
                yield f"{path}: shorter than {sch['minLength']}"
            if "maxLength" in sch and len(inst) > sch["maxLength"]:
                yield f"{path}: longer than {sch['maxLength']}"

        # numeric
        if isinstance(inst, (int, float)) and not isinstance(inst, bool):
            if "minimum" in sch and inst < sch["minimum"]:
                yield f"{path}: {inst} < minimum {sch['minimum']}"
            if "maximum" in sch and inst > sch["maximum"]:
                yield f"{path}: {inst} > maximum {sch['maximum']}"

        # array
        if isinstance(inst, list):
            if "minItems" in sch and len(inst) < sch["minItems"]:
                yield f"{path}: fewer than {sch['minItems']} items"
            if "maxItems" in sch and len(inst) > sch["maxItems"]:
                yield f"{path}: more than {sch['maxItems']} items"
            if sch.get("uniqueItems"):
                seen = []
                for item in inst:
                    if any(_json_equal(item, s) for s in seen):
                        yield f"{path}: duplicate item {item!r}"
                        break
                    seen.append(item)
            prefix = sch.get("prefixItems") or []
            for i, sub in enumerate(prefix[: len(inst)]):
                yield from self._validate(inst[i], sub, f"{path}[{i}]")
            items = sch.get("items")
            if items is not None:
                start = len(prefix)
                for i in range(start, len(inst)):
                    yield from self._validate(inst[i], items, f"{path}[{i}]")

        # object
        if isinstance(inst, dict):
            if "minProperties" in sch and len(inst) < sch["minProperties"]:
                yield f"{path}: fewer than {sch['minProperties']} properties"
            if "maxProperties" in sch and len(inst) > sch["maxProperties"]:
                yield f"{path}: more than {sch['maxProperties']} properties"
            for key in sch.get("required", []):
                if key not in inst:
                    yield f"{path}: missing required property {key!r}"
            props = sch.get("properties", {})
            for key, sub in props.items():
                if key in inst:
                    yield from self._validate(inst[key], sub, f"{path}.{key}")
            if sch.get("additionalProperties") is False:
                for key in inst:
                    if key not in props:
                        yield f"{path}: additional property {key!r} not allowed"

        # combinators
        for sub in sch.get("allOf", []):
            yield from self._validate(inst, sub, path)

        if "anyOf" in sch:
            if not any(self.is_valid_sub(inst, sub) for sub in sch["anyOf"]):
                yield f"{path}: does not match anyOf"

        if "oneOf" in sch:
            hits = sum(1 for sub in sch["oneOf"] if self.is_valid_sub(inst, sub))
            if hits != 1:
                yield f"{path}: matched {hits} of oneOf branches (need exactly 1)"

        if "not" in sch and self.is_valid_sub(inst, sch["not"]):
            yield f"{path}: matches forbidden 'not' schema"

        if "if" in sch:
            branch = "then" if self.is_valid_sub(inst, sch["if"]) else "else"
            if branch in sch:
                yield from self._validate(inst, sch[branch], path)

    def is_valid_sub(self, inst: Any, sch: Any) -> bool:
        return next(self._validate(inst, sch, "$"), None) is None


def validate(instance: Any, schema: dict) -> list[str]:
    """返回错误列表（空 = 通过）。"""
    return list(Validator(schema).iter_errors(instance))
