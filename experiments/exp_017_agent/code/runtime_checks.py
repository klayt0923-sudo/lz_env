"""R-1 ~ R-20 运行时断言（v3.1.4 §"RUNTIME-ONLY INVARIANTS"）。

与 JSON Schema 的分工：
    Schema 负责**结构**（必填、类型、枚举、互斥）；
    本模块负责**算术与跨对象一致性**（计数、Token、账本、状态链、1:1 绑定）。

入口：`validate_episode(episode, ctx)` → `list[Violation]`。
`ctx` 提供 episode 外部事实（`a1_pred`、`agent_top1`、`variant`），因为 Schema 里没有这些字段。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from .constants import (
    ALLOWED_BY_RULE,
    MAX_EVENTS,
    MAX_MODEL_CALLS,
    N_IMAGE_PER_CARD,
    V_MAX_EPISODE,
    V_MAX_PER_CALL,
)


@dataclass(frozen=True)
class Violation:
    rule: str
    message: str

    def __str__(self) -> str:  # pragma: no cover - 展示用
        return f"[{self.rule}] {self.message}"


@dataclass
class EpisodeContext:
    """episode 之外的事实（来自 CV-A1 内层缓存，不进 Schema）。"""

    a1_pred: int | None = None
    agent_top1: int | None = None
    variant: str = "P4"           # P0/P1/P2/P3/P4/P5
    expect_c4_invalid: bool = False
    extra: dict[str, Any] | None = None


# --------------------------------------------------------------------------
# 工具
# --------------------------------------------------------------------------
def _ev_terminals(events: list[dict]) -> list[dict]:
    return [e for e in events if e.get("action") == "ACT-STOP"]


def _local_match_evidence(episode: dict) -> list[dict]:
    return [e for e in episode.get("evidence", []) if e.get("kind") == "LOCAL_MATCH"]


def _cards(episode: dict) -> list[dict]:
    return list(episode.get("cards", []))


def _ledger(episode: dict) -> list[dict]:
    return list(episode.get("call_ledger", []))


# --------------------------------------------------------------------------
# 计数类 R-1 ~ R-6
# --------------------------------------------------------------------------
def r1_n_card(ep: dict, ctx: EpisodeContext) -> list[Violation]:
    vb = ep["visual_budget"]
    if vb["n_card"] != vb["n_local_match_valid"]:
        return [Violation("R-1", f"n_card({vb['n_card']}) != n_local_match_valid({vb['n_local_match_valid']})")]
    if vb["n_card"] != len(_local_match_evidence(ep)) - _void_local_matches(ep):
        return [Violation("R-1", "n_card != (#valid LOCAL_MATCH evidence)")]
    return []


def _void_local_matches(ep: dict) -> int:
    return sum(1 for e in _local_match_evidence(ep) if not e.get("valid", True))


def r2_n_image_unique(ep: dict, ctx: EpisodeContext) -> list[Violation]:
    """图像哈希来源优先级：`card.params.image_sha256` → 卡片顶层三键。

    卡片本身只有 12 字段（Schema `additionalProperties: false`），
    因此三张图的 sha256 落在 `params.image_sha256`，并参与卡片哈希。
    """
    vb = ep["visual_budget"]
    hashes: set[str] = set()
    for card in _cards(ep):
        img = (card.get("params") or {}).get("image_sha256") or {}
        got = False
        for key in ("query", "support", "overlay"):
            if key in img:
                hashes.add(img[key])
                got = True
        if not got:
            for key in ("query_crop_sha256", "support_crop_sha256", "overlay_sha256"):
                if key in card:
                    hashes.add(card[key])
    if hashes:
        if vb["n_image_unique"] != len(hashes):
            return [Violation("R-2", f"n_image_unique({vb['n_image_unique']}) != distinct sha({len(hashes)})")]
    elif vb["n_image_unique"] > N_IMAGE_PER_CARD * vb["n_card"]:
        return [Violation("R-2", "n_image_unique exceeds 3*n_card without card hashes")]
    if vb["n_image_unique"] > N_IMAGE_PER_CARD * vb["n_card"]:
        return [Violation("R-2", f"n_image_unique({vb['n_image_unique']}) > 3*n_card"
                                  f"({N_IMAGE_PER_CARD * vb['n_card']})")]
    return []


def r3_image_processed(ep: dict, ctx: EpisodeContext) -> list[Violation]:
    vb = ep["visual_budget"]
    n_card = vb["n_card"]
    hits = vb["image_cache_hits"]
    processed = vb["n_image_processed"]
    out: list[Violation] = []
    if vb["image_embedding_cache"]:
        if vb.get("image_cache_scope") != "episode":
            out.append(Violation("R-3", "cache on but image_cache_scope != 'episode'"))
        if vb.get("image_cache_key") != "sha256(image_png_bytes)":
            out.append(Violation("R-3", "cache on but image_cache_key mismatch"))
        if processed != N_IMAGE_PER_CARD * n_card - hits:
            out.append(Violation("R-3", f"cache on: processed({processed}) != 3*n_card-hits"
                                         f"({N_IMAGE_PER_CARD * n_card - hits})"))
    else:
        if vb.get("image_cache_scope") != "off":
            out.append(Violation("R-3", "cache off but image_cache_scope != 'off'"))
        if hits != 0:
            out.append(Violation("R-3", "cache off but image_cache_hits != 0"))
        if processed != N_IMAGE_PER_CARD * n_card:
            out.append(Violation("R-3", f"cache off: processed({processed}) != 3*n_card"
                                         f"({N_IMAGE_PER_CARD * n_card})"))
    if processed + hits != N_IMAGE_PER_CARD * n_card:
        out.append(Violation("R-3", f"processed({processed}) + hits({hits}) != 3*n_card"
                                     f"({N_IMAGE_PER_CARD * n_card})"))
    return out


def r4_v_used_total(ep: dict, ctx: EpisodeContext) -> list[Violation]:
    vb = ep["visual_budget"]
    if vb["v_used_total"] != sum(vb["per_call_visual_tokens"]):
        return [Violation("R-4", f"v_used_total({vb['v_used_total']}) != sum(per_call)"
                                  f"({sum(vb['per_call_visual_tokens'])})")]
    return []


def r5_calls_align(ep: dict, ctx: EpisodeContext) -> list[Violation]:
    vb = ep["visual_budget"]
    out: list[Violation] = []
    if len(vb["per_call_visual_tokens"]) != vb["n_model_calls"]:
        out.append(Violation("R-5", f"len(per_call)({len(vb['per_call_visual_tokens'])})"
                                    f" != n_model_calls({vb['n_model_calls']})"))
    if vb["n_model_calls"] != len(_ledger(ep)):
        out.append(Violation("R-5", f"n_model_calls({vb['n_model_calls']})"
                                    f" != len(call_ledger)({len(_ledger(ep))})"))
    return out


def r6_caps(ep: dict, ctx: EpisodeContext) -> list[Violation]:
    vb = ep["visual_budget"]
    out: list[Violation] = []
    for i, tok in enumerate(vb["per_call_visual_tokens"]):
        if tok > V_MAX_PER_CALL:
            out.append(Violation("R-6", f"per_call[{i}]={tok} > {V_MAX_PER_CALL}"))
    if vb["v_used_total"] > V_MAX_EPISODE:
        out.append(Violation("R-6", f"v_used_total={vb['v_used_total']} > {V_MAX_EPISODE}"))
    if vb["n_model_calls"] > MAX_MODEL_CALLS:
        out.append(Violation("R-6", f"n_model_calls={vb['n_model_calls']} > {MAX_MODEL_CALLS}"))
    if len(ep.get("events", [])) > MAX_EVENTS:
        out.append(Violation("R-6", f"events={len(ep.get('events', []))} > {MAX_EVENTS}"))
    for i, row in enumerate(_ledger(ep)):
        if row["visual_tokens"] > V_MAX_PER_CALL:
            out.append(Violation("R-6", f"ledger[{i}].visual_tokens={row['visual_tokens']} > {V_MAX_PER_CALL}"))
    return out


# --------------------------------------------------------------------------
# 事件 ↔ 模型输出 R-7 ~ R-8
# --------------------------------------------------------------------------
def r7_action_match(ep: dict, ctx: EpisodeContext) -> list[Violation]:
    out: list[Violation] = []
    for i, ev in enumerate(ep.get("events", [])):
        out_norm = ev.get("normalized_output")
        if out_norm is None:
            continue
        if ev["action"] != out_norm["action_head"]["action"]:
            out.append(Violation("R-7", f"event[{i}].action={ev['action']!r} != "
                                        f"normalized_output.action={out_norm['action_head']['action']!r}"))
    return out


def r8_params_match(ep: dict, ctx: EpisodeContext) -> list[Violation]:
    out: list[Violation] = []
    for i, ev in enumerate(ep.get("events", [])):
        out_norm = ev.get("normalized_output")
        if out_norm is None:
            continue
        if ev["action_params"] != out_norm["action_head"]["params"]:
            out.append(Violation("R-8", f"event[{i}].action_params != normalized_output.params"))
    return out


# --------------------------------------------------------------------------
# 终态 R-9 ~ R-12
# --------------------------------------------------------------------------
def r9_commit(ep: dict, ctx: EpisodeContext) -> list[Violation]:
    term = ep["terminal"]
    if term["kind"] != "COMMIT":
        return []
    out: list[Violation] = []
    if term.get("decision_source") != "agent":
        out.append(Violation("R-9", "COMMIT requires decision_source='agent'"))
    if term.get("decision") is None:
        out.append(Violation("R-9", "COMMIT requires integer decision"))
    elif ctx.agent_top1 is not None and term["decision"] != ctx.agent_top1:
        out.append(Violation("R-9", f"COMMIT decision({term['decision']}) != agent top-1({ctx.agent_top1})"))
    return out


def r10_fallback(ep: dict, ctx: EpisodeContext) -> list[Violation]:
    term = ep["terminal"]
    if term["kind"] != "FALLBACK_CV":
        return []
    out: list[Violation] = []
    if term.get("decision_source") != "a1":
        out.append(Violation("R-10", "FALLBACK_CV requires decision_source='a1'"))
    if term.get("decision") is None:
        out.append(Violation("R-10", "FALLBACK_CV requires integer decision"))
    elif ctx.a1_pred is not None and term["decision"] != ctx.a1_pred:
        out.append(Violation("R-10", f"FALLBACK decision({term['decision']}) != a1_pred({ctx.a1_pred})"))
    return out


def r11_abstain(ep: dict, ctx: EpisodeContext) -> list[Violation]:
    term = ep["terminal"]
    if term["kind"] != "ABSTAIN":
        return []
    if term.get("decision") is not None:
        return [Violation("R-11", "ABSTAIN requires decision == null")]
    return []


def r12_allowed_terminals(ep: dict, ctx: EpisodeContext) -> list[Violation]:
    term = ep["terminal"]
    out: list[Violation] = []
    rule = term["priority_rule"]
    if rule not in ALLOWED_BY_RULE:
        return [Violation("R-12", f"unknown priority_rule {rule!r}")]
    expected = set(ALLOWED_BY_RULE[rule])
    if term["kind"] not in expected:
        out.append(Violation("R-12", f"terminal {term['kind']!r} not in allowed {sorted(expected)} for {rule}"))
    allowed_from_decision = _last_allowed_set(ep)
    if allowed_from_decision is not None and set(allowed_from_decision) != expected:
        out.append(Violation("R-12", f"decision.allowed_terminals({sorted(allowed_from_decision)})"
                                     f" != rule table({sorted(expected)})"))
    return out


def _last_allowed_set(ep: dict) -> list[str] | None:
    for ev in reversed(ep.get("events", [])):
        out_norm = ev.get("normalized_output")
        if out_norm is not None:
            return list(out_norm["terminal_head"]["allowed_terminals"])
    return None


# --------------------------------------------------------------------------
# 状态链 / 卡片子集 R-13 ~ R-14
# --------------------------------------------------------------------------
def r13_state_chain(ep: dict, ctx: EpisodeContext) -> list[Violation]:
    events = ep.get("events", [])
    out: list[Violation] = []
    for i in range(len(events) - 1):
        if events[i]["output_state_hash"] != events[i + 1]["input_state_hash"]:
            out.append(Violation("R-13", f"event[{i}].output_state_hash != event[{i + 1}].input_state_hash"))
    return out


def r14_card_subset(ep: dict, ctx: EpisodeContext) -> list[Violation]:
    known = {c["sha256"] for c in _cards(ep)}
    out: list[Violation] = []
    for i, ev in enumerate(ep.get("events", [])):
        for h in ev.get("visual_card_hashes", []):
            if known and h not in known:
                out.append(Violation("R-14", f"event[{i}] references card hash {h[:12]}… not in episode cards"))
    return out


# --------------------------------------------------------------------------
# 成本 / 账本 R-15 ~ R-16、R-19 ~ R-20
# --------------------------------------------------------------------------
def r15_cost_by_call(ep: dict, ctx: EpisodeContext) -> list[Violation]:
    """同一 model_call_id 的成本只允许计一次；事件层 cost 之和不得超过账本层成本之和。"""
    out: list[Violation] = []
    ledger_cost: dict[str, float] = {}
    for row in _ledger(ep):
        ledger_cost[row["model_call_id"]] = ledger_cost.get(row["model_call_id"], 0.0) + float(row["cost"])
    event_cost: dict[str, float] = {}
    for ev in ep.get("events", []):
        cid = ev.get("model_call_id")
        if cid is None:
            continue
        event_cost[cid] = event_cost.get(cid, 0.0) + float(ev.get("cost", 0.0))
    for cid, cost in event_cost.items():
        if cid not in ledger_cost:
            out.append(Violation("R-15", f"event references model_call_id {cid!r} absent from call_ledger"))
        elif cost > ledger_cost[cid] + 1e-9:
            out.append(Violation("R-15", f"events charge {cost} for call {cid!r} > ledger {ledger_cost[cid]}"))
    # same_call 的 ACT-STOP 不得新增账本行（见 R-16a 的账本面）
    return out


def r16_terminal_charge(ep: dict, ctx: EpisodeContext) -> list[Violation]:
    out: list[Violation] = []
    stops = _ev_terminals(ep.get("events", []))
    if not stops:
        return [Violation("R-16", "episode has no ACT-STOP event")]
    if len(stops) > 1:
        out.append(Violation("R-16", f"episode has {len(stops)} ACT-STOP events (need exactly 1)"))
    stop = stops[-1]
    charge = stop["terminal_charge"]
    channel = ep["terminal"]["terminal_channel"]
    terminal_cid = stop.get("model_call_id")
    ledger = _ledger(ep)

    if charge == "none":
        out.append(Violation("R-16", "ACT-STOP must not use terminal_charge='none'"))

    if charge == "same_call":
        if channel != "model":
            out.append(Violation("R-16a", f"same_call requires channel='model', got {channel!r}"))
        prev_cid = _prev_decision_cid(ep)
        if terminal_cid is None:
            out.append(Violation("R-16a", "same_call requires non-null model_call_id"))
        elif prev_cid is not None and terminal_cid != prev_cid:
            out.append(Violation("R-16a", f"same_call must reuse previous id {prev_cid!r}, got {terminal_cid!r}"))
        if any(r["model_call_id"] == terminal_cid and r["purpose"] == "terminal_extra" for r in ledger):
            out.append(Violation("R-16a", "same_call must not add a terminal_extra ledger row"))

    elif charge == "extra_call":
        if channel != "model":
            out.append(Violation("R-16b", f"extra_call requires channel='model', got {channel!r}"))
        if terminal_cid is None:
            out.append(Violation("R-16b", "extra_call requires a new model_call_id"))
        else:
            if terminal_cid == _prev_decision_cid(ep):
                out.append(Violation("R-16b", "extra_call must use a NEW model_call_id"))
            rows = [r for r in ledger if r["model_call_id"] == terminal_cid and r["purpose"] == "terminal_extra"]
            if len(rows) != 1:
                out.append(Violation("R-16b", f"extra_call requires exactly 1 terminal_extra row, got {len(rows)}"))

    elif charge == "rule_only":
        if channel != "rule_override":
            out.append(Violation("R-16c", f"rule_only requires channel='rule_override', got {channel!r}"))
        if terminal_cid is not None:
            out.append(Violation("R-16c", "rule_only requires model_call_id == null"))
        if any(r["model_call_id"] == terminal_cid for r in ledger if terminal_cid is not None):
            out.append(Violation("R-16c", "rule_only must not own a ledger row"))
        if stop.get("purpose") in ("decision", "terminal_extra", "retry"):
            out.append(Violation("R-16c", "rule_only event must not be a model call"))
        for field in ("raw_model_response", "normalized_output", "prompt_hash", "decoding_config"):
            if stop.get(field) is not None:
                out.append(Violation("R-16c", f"rule_only requires {field} == null"))

    else:
        out.append(Violation("R-16", f"unknown terminal_charge {charge!r}"))
    return out


def _prev_decision_cid(ep: dict) -> str | None:
    for ev in reversed(ep.get("events", [])):
        if ev["action"] != "ACT-STOP" and ev.get("model_call_id"):
            return ev["model_call_id"]
    return None


def r19_retry_ledger(ep: dict, ctx: EpisodeContext) -> list[Violation]:
    out: list[Violation] = []
    ledger = _ledger(ep)
    seen: dict[tuple[str, int, int], int] = {}
    attempts: dict[int, set[int]] = {}
    for row in ledger:
        key = (row["model_call_id"], row["step_id"], row["attempt"])
        seen[key] = seen.get(key, 0) + 1
        attempts.setdefault(row["step_id"], set()).add(row["attempt"])
    for (cid, step, attempt), n in seen.items():
        if n > 1:
            out.append(Violation("R-19", f"ledger has {n} rows for ({cid!r},{step},{attempt})"))
    for row in ledger:
        if row["purpose"] == "retry" and row["attempt"] != 2:
            out.append(Violation("R-19", f"purpose='retry' must have attempt=2, got {row['attempt']}"))
    for step, att in attempts.items():
        if 2 in att and 1 not in att:
            out.append(Violation("R-19", f"step {step} has attempt=2 but no attempt=1"))
    # 事件引用的每个 model_call_id 必须在账本中存在
    for ev in ep.get("events", []):
        cid = ev.get("model_call_id")
        if cid is not None and not any(r["model_call_id"] == cid for r in ledger):
            out.append(Violation("R-19", f"event model_call_id {cid!r} missing from ledger"))
    return out


def r20_p1_single_call(ep: dict, ctx: EpisodeContext) -> list[Violation]:
    if ctx.variant != "P1":
        return []
    vb = ep["visual_budget"]
    out: list[Violation] = []
    if vb["n_model_calls"] > 1:
        out.append(Violation("R-20", f"P1 allows <=1 model call, got {vb['n_model_calls']}"))
    if any(r["purpose"] == "retry" for r in _ledger(ep)):
        out.append(Violation("R-20", "P1 must not retry (parse failure -> C4_INVALID)"))
    return out


# --------------------------------------------------------------------------
# Evidence ↔ Card R-17 ~ R-18
# --------------------------------------------------------------------------
def r17_evidence_card_binding(ep: dict, ctx: EpisodeContext) -> list[Violation]:
    out: list[Violation] = []
    cards = _cards(ep)
    by_evidence = {c["evidence_id"]: c for c in cards}
    evidence = list(ep.get("evidence", []))
    by_id = {e["evidence_id"]: e for e in evidence}

    for e in evidence:
        kind = e["kind"]
        valid = e.get("valid", True)
        if kind == "LOCAL_MATCH":
            if valid:
                if e.get("card_id") is None:
                    out.append(Violation("R-17", f"valid LOCAL_MATCH {e['evidence_id'][:10]}… has card_id=null"))
                elif e["card_id"] not in {c["card_id"] for c in cards}:
                    out.append(Violation("R-17", f"card_id {e['card_id'][:10]}… does not resolve to a card"))
                elif by_evidence.get(e["evidence_id"], {}).get("card_id") != e["card_id"]:
                    out.append(Violation("R-17", f"card.evidence_id points elsewhere for {e['evidence_id'][:10]}…"))
            else:
                if e.get("card_id") is not None:
                    out.append(Violation("R-17", "void LOCAL_MATCH must have card_id=null"))
                if e.get("patch_pairs"):
                    out.append(Violation("R-17", "void LOCAL_MATCH must have empty patch_pairs"))
                if e.get("patch_pair_source") != "none":
                    out.append(Violation("R-17", "void LOCAL_MATCH requires patch_pair_source='none'"))
        else:
            if e.get("card_id") is not None:
                out.append(Violation("R-17", f"{kind} must not own a card"))
            if e.get("patch_pairs"):
                out.append(Violation("R-17", f"{kind} must have empty patch_pairs"))
            if e.get("patch_pair_source") != "not_applicable":
                out.append(Violation("R-17", f"{kind} requires patch_pair_source='not_applicable'"))

    for c in cards:
        ev = by_id.get(c["evidence_id"])
        if ev is None:
            out.append(Violation("R-17", f"card {c['card_id'][:10]}… references unknown evidence"))
            continue
        if ev["kind"] != "LOCAL_MATCH" or not ev.get("valid", True):
            out.append(Violation("R-17", f"card {c['card_id'][:10]}… bound to non-cardable evidence"))
        if ev.get("card_id") != c["card_id"]:
            out.append(Violation("R-17", f"evidence.card_id != card.card_id for {c['card_id'][:10]}…"))
    return out


def r18_card_derivation(ep: dict, ctx: EpisodeContext) -> list[Violation]:
    out: list[Violation] = []
    by_id = {e["evidence_id"]: e for e in ep.get("evidence", [])}
    for c in _cards(ep):
        ev = by_id.get(c["evidence_id"])
        if ev is None:
            continue
        pairs = ev.get("patch_pairs") or []
        if not pairs:
            out.append(Violation("R-18", f"card {c['card_id'][:10]}… has no patch_pairs on evidence"))
            continue
        if list(c["primary_pair"]) != list(pairs[0]):
            out.append(Violation("R-18", "primary_pair != patch_pairs[0]"))
        if [list(p) for p in c["attached_pairs"]] != [list(p) for p in pairs[1:]]:
            out.append(Violation("R-18", "attached_pairs != patch_pairs[1:]"))
        expect_support = sorted({p[0] for p in pairs})
        if list(c["support_ids"]) != expect_support:
            out.append(Violation("R-18", f"support_ids {c['support_ids']} != derived {expect_support}"))
        if c["query_id"] != ev["query_id"]:
            out.append(Violation("R-18", "card.query_id != evidence.query_id"))
        if c["candidate"] != ev["candidate"]:
            out.append(Violation("R-18", "card.candidate != evidence.candidate"))
        if c["n_images"] != N_IMAGE_PER_CARD:
            out.append(Violation("R-18", f"n_images({c['n_images']}) != 3"))
    return out


# --------------------------------------------------------------------------
# 汇总
# --------------------------------------------------------------------------
RULES = [
    r1_n_card, r2_n_image_unique, r3_image_processed, r4_v_used_total, r5_calls_align,
    r6_caps, r7_action_match, r8_params_match, r9_commit, r10_fallback, r11_abstain,
    r12_allowed_terminals, r13_state_chain, r14_card_subset, r15_cost_by_call,
    r16_terminal_charge, r17_evidence_card_binding, r18_card_derivation,
    r19_retry_ledger, r20_p1_single_call,
]


def validate_episode(episode: dict, ctx: EpisodeContext | None = None) -> list[Violation]:
    ctx = ctx or EpisodeContext()
    out: list[Violation] = []
    for check in RULES:
        try:
            out.extend(check(episode, ctx))
        except KeyError as exc:
            out.append(Violation(check.__name__, f"missing field {exc}"))
    return out


def rule_names() -> list[str]:
    names: list[str] = []
    for fn in RULES:
        label = fn.__name__[1:].split("_")[0]
        names.append(f"R-{label}")
    return names
