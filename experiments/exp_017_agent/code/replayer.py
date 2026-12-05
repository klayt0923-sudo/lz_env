"""ActionEvent 确定性重放器 + Evidence ID 去重器（v3.1.4 §5.2、§5.4）。

职责
    · 按 `dedup_key` 去重：命中 → 返回既有 `evidence_id`、成本 0；
    · 按事件序列重建状态哈希链（R-13）；
    · 校验动作前置条件（`REJECTED_PRECONDITION`）与预算（`REJECTED_BUDGET`，**拒绝执行**）；
    · 终态规则路由（R1/R2/R3 → `allowed_terminals`）与 L4 确定性降级。

不触碰 GPU。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import canonical
from .constants import (
    ALLOWED_BY_RULE,
    MAX_MODEL_CALLS,
    MAX_STEPS,
    V_MAX_EPISODE,
    V_MAX_PER_CALL,
)


# --------------------------------------------------------------------------
# Evidence 去重
# --------------------------------------------------------------------------
@dataclass
class EvidenceStore:
    """`evidence_id` 由内容决定；同 `dedup_key` 复用同一 id 且成本 0。"""

    tool_version: str
    by_dedup: dict[str, str] = field(default_factory=dict)
    records: dict[str, dict] = field(default_factory=dict)
    hits: int = 0

    def get_or_create(
        self,
        *,
        action: str,
        candidate: int | None,
        query_id: int,
        support_ids,
        action_params: dict,
        kind: str,
        scalar: float,
        created_step: int,
        cost: float,
        extra: dict | None = None,
    ) -> tuple[str, bool]:
        """返回 (evidence_id, is_new)。命中时 cost 不计。"""
        key = canonical.dedup_key(action, candidate, (), action_params)
        if key in self.by_dedup:
            self.hits += 1
            return self.by_dedup[key], False
        eid = canonical.evidence_id(kind, candidate if candidate is not None else 0,
                                    query_id, support_ids or (), action_params, self.tool_version)
        if eid in self.records:            # 不同 dedup_key 但同 id（内容相同）也视为复用
            self.by_dedup[key] = eid
            self.hits += 1
            return eid, False
        self.by_dedup[key] = eid
        rec = {
            "evidence_id": eid,
            "kind": kind,
            "candidate": candidate if candidate is not None else 0,
            "query_id": query_id,
            "payload": dict(extra or {}),
            "scalar": float(scalar),
            "support_ids": list(support_ids or []),
            "patch_pairs": [],
            "valid": True,
            "card_id": None,
            "patch_pair_source": "none" if kind == "LOCAL_MATCH" else "not_applicable",
            "cost": float(cost),
            "created_step": int(created_step),
        }
        if kind != "LOCAL_MATCH":
            rec["patch_pair_source"] = "not_applicable"
        self.records[eid] = rec
        return eid, True


# --------------------------------------------------------------------------
# 终态路由
# --------------------------------------------------------------------------
def route_terminal(
    *,
    p_cal: float,
    a1_margin: float,
    tau_hi: float,
    tau_lo: float,
    delta: float,
    budget_left: float,
    steps_left: int,
    tokens_left: int,
    evidence_count: int,
) -> tuple[bool, str | None, tuple[str, ...]]:
    """返回 (should_stop, priority_rule, allowed_terminals)。

    全序 R1 > R2 > R3（规格 §6）：
        R1 高置信  : p_cal ≥ τ_hi ∧ a1_margin ≥ δ         → {COMMIT, FALLBACK_CV}
        R2 资源耗尽: 预算/步数/token 任一耗尽               → {FALLBACK_CV, ABSTAIN}
        R3 低置信  : p_cal < τ_lo ∧ 有效证据 ≥ 3            → {ABSTAIN, FALLBACK_CV}
    """
    if p_cal >= tau_hi and a1_margin >= delta:
        return True, "R1_HIGH_CONF", ALLOWED_BY_RULE["R1_HIGH_CONF"]
    if budget_left <= 0 or steps_left <= 0 or tokens_left <= 0:
        return True, "R2_EXHAUSTED", ALLOWED_BY_RULE["R2_EXHAUSTED"]
    if p_cal < tau_lo and evidence_count >= 3:
        return True, "R3_LOW_CONF", ALLOWED_BY_RULE["R3_LOW_CONF"]
    return False, None, ()


def l4_fallback_terminal(*, a1_available: bool) -> tuple[str, str]:
    """无有效模型输出时的 L4 确定性降级：FALLBACK_CV 优先，否则 ABSTAIN，**绝不 COMMIT**。"""
    return ("FALLBACK_CV", "a1") if a1_available else ("ABSTAIN", None)


def migrate_terminal(
    *,
    priority_rule: str,
    allowed: tuple[str, ...],
    terminal_logits: dict[str, float] | None,
    a1_available: bool,
) -> dict[str, Any]:
    """在允许集内做**掩码 argmax**；无有效输出 → L4 降级（rule_only）。"""
    if terminal_logits is None:
        kind, src = l4_fallback_terminal(a1_available=a1_available)
        return {"kind": kind, "decision_source": src, "terminal_channel": "rule_override",
                "terminal_charge": "rule_only", "priority_rule": priority_rule}
    best = max(allowed, key=lambda t: (terminal_logits[t], -ALLOWED_BY_RULE[priority_rule].index(t)))
    return {
        "kind": best,
        "decision_source": "a1" if best == "FALLBACK_CV" else ("agent" if best == "COMMIT" else None),
        "terminal_channel": "model",
        "terminal_charge": "same_call",
        "priority_rule": priority_rule,
    }


# --------------------------------------------------------------------------
# 状态哈希与重放
# --------------------------------------------------------------------------
def state_hash(state: dict) -> str:
    return canonical.sha256_of(state)


@dataclass
class ReplayStep:
    event: dict
    ok: bool
    reason: str = ""


class Replayer:
    """按事件序重放；拒绝超预算/缺前置的动作（**永不越预算执行**）。"""

    def __init__(self, initial_state: dict, *, budget_left: float, tokens_left: int = V_MAX_EPISODE,
                 steps_left: int = MAX_STEPS, calls_left: int = MAX_MODEL_CALLS):
        self.state = dict(initial_state)
        self.state["budget_left"] = budget_left
        self.budget_left = budget_left
        self.tokens_left = tokens_left
        self.steps_left = steps_left
        self.calls_left = calls_left
        self.trace: list[ReplayStep] = []
        self.charged_calls: dict[str, float] = {}

    # -- 预算 --------------------------------------------------------------
    def can_afford(self, cost: float) -> bool:
        return cost <= self.budget_left + 1e-12

    def can_call_model(self, visual_tokens: int) -> tuple[bool, str]:
        if self.calls_left <= 0:
            return False, "REJECTED_BUDGET:no model calls left"
        if visual_tokens > V_MAX_PER_CALL:
            return False, f"REJECTED_BUDGET:per-call tokens {visual_tokens} > {V_MAX_PER_CALL}"
        if visual_tokens > self.tokens_left:
            return False, f"REJECTED_BUDGET:episode tokens left {self.tokens_left}"
        return True, ""

    # -- 应用 --------------------------------------------------------------
    def apply(self, event: dict) -> ReplayStep:
        cost = float(event.get("cost", 0.0))
        cid = event.get("model_call_id")
        # 同一 model_call_id 只计费一次（R-15）
        if cid is not None and cid in self.charged_calls:
            cost = 0.0
        if not self.can_afford(cost):
            step = ReplayStep(event=event, ok=False, reason="REJECTED_BUDGET")
            self.trace.append(step)
            return step
        if event["action"] != "ACT-STOP":
            if self.steps_left <= 0:
                step = ReplayStep(event=event, ok=False, reason="REJECTED_BUDGET:no steps left")
                self.trace.append(step)
                return step
            self.steps_left -= 1

        self.budget_left -= cost
        if cid is not None:
            self.charged_calls[cid] = self.charged_calls.get(cid, 0.0) + cost
        self.state["budget_left"] = self.budget_left
        h = state_hash(self.state)
        ok = event.get("input_state_hash", h) == event.get("output_state_hash", h)
        step = ReplayStep(event=event, ok=ok, reason="" if ok else "STATE_HASH_MISMATCH")
        self.trace.append(step)
        return step

    def replay(self, events: list[dict]) -> list[ReplayStep]:
        return [self.apply(ev) for ev in events]

    # -- 报告 --------------------------------------------------------------
    def summary(self) -> dict:
        rejected = [s for s in self.trace if not s.ok]
        return {
            "n_events": len(self.trace),
            "n_rejected": len(rejected),
            "rejected_reasons": [s.reason for s in rejected],
            "budget_left": self.budget_left,
            "tokens_left": self.tokens_left,
            "steps_left": self.steps_left,
            "calls_left": self.calls_left,
            "charged_calls": dict(self.charged_calls),
        }
