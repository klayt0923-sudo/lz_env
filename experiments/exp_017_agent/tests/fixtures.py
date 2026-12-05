"""测试夹具：构造 Schema 合法的合成 EpisodeLog（含 evidence / cards 侧车）。

所有数据均为合成，**不读取任何真实数据集或封存区**。
"""

from __future__ import annotations

import copy
import io
from typing import Any

import numpy as np
from PIL import Image

from exp_017_agent.code import canonical
from exp_017_agent.code.card_builder import (
    build_card,
    card_params,
    encode_png,
    crop_patch,
    render_overlay,
    upsample,
)

TOOL_VERSION = "exp017-codegen-0.1.0"
FEATURE_VERSION = "dinov2_b14_full|synthetic"


def state_hash(state: dict) -> str:
    return canonical.sha256_of(state)


def synth_image(seed: int = 0, size: int = 224) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8))


def synth_card(
    *,
    query_id: int = 11,
    candidate: int = 3,
    evidence_id: str = "E" + "a" * 32,
    seed: int = 0,
    valid: bool = True,
) -> tuple[dict, dict]:
    """返回 (evidence_dict, card_dict)；valid=False 时返回 void 证据 + 无卡。"""
    if not valid:
        ev = {
            "evidence_id": evidence_id,
            "kind": "LOCAL_MATCH",
            "candidate": candidate,
            "query_id": query_id,
            "payload": {},
            "scalar": 0.0,
            "support_ids": [],
            "patch_pairs": [],
            "valid": False,
            "card_id": None,
            "patch_pair_source": "none",
            "cost": 0.1,
            "created_step": 0,
        }
        return ev, None

    rng = np.random.default_rng(seed)
    q_img = synth_image(seed)
    s_imgs = [synth_image(seed + 100 + i) for i in range(5)]
    q_p = rng.normal(size=(256, 768)).astype(np.float32)
    s_p = [rng.normal(size=(256, 768)).astype(np.float32) for _ in range(5)]
    # 植入 3 个强对应，确保互近邻非空
    for k, (qi, sj) in enumerate([(10, 20), (80, 90), (200, 210)]):
        s_p[0][sj] = q_p[qi] + 0.01 * rng.normal(size=768).astype(np.float32)

    render = build_card(
        query_id=query_id,
        candidate=candidate,
        evidence_id=evidence_id,
        query_img=q_img,
        support_imgs=s_imgs,
        query_patches=q_p,
        support_patches=s_p,
        scores={"a1_score": 0.8, "a1_margin": 0.12},
        feature_version=FEATURE_VERSION,
        tool_version=TOOL_VERSION,
    )
    assert render is not None
    card = render.card.to_dict()
    ev = {
        "evidence_id": evidence_id,
        "kind": "LOCAL_MATCH",
        "candidate": candidate,
        "query_id": query_id,
        "payload": {},
        "scalar": 0.42,
        "support_ids": list(card["support_ids"]),
        "patch_pairs": [list(card["primary_pair"])] + [list(p) for p in card["attached_pairs"]],
        "valid": True,
        "card_id": card["card_id"],
        "patch_pair_source": card["params"]["patch_pair_source"],
        "cost": 0.1,
        "created_step": 0,
    }
    return ev, card


def decision(*, should_stop: bool, action: str, params: dict, allowed, terminal=None,
             decision_val=None, decision_source=None, channel=None, charge=None,
             priority_rule=None, p_cal: float = 0.4) -> dict:
    return {
        "action_head": {"action": action, "params": params},
        "terminal_head": {
            "should_stop": should_stop,
            "allowed_terminals": list(allowed),
            "terminal": terminal,
            "decision": decision_val,
            "decision_source": decision_source,
            "terminal_channel": channel,
            "terminal_charge": charge,
            "priority_rule": priority_rule,
            "p_cal": p_cal,
        },
        "truncated": False,
    }


def event(
    *,
    event_id: str,
    step_id: int,
    action: str,
    params: dict,
    cost: float,
    input_hash: str,
    output_hash: str,
    model_call_id: str | None,
    terminal_charge: str,
    normalized_output: dict | None = None,
    visual_card_hashes=None,
    status: str = "OK",
    a1_pred: int = 7,
) -> dict:
    is_stop = action == "ACT-STOP"
    return {
        "event_id": event_id,
        "step_id": step_id,
        "action": action,
        "input_evidence_ids": [],
        "output_evidence_ids": [],
        "candidate_ids": [],
        "action_params": params,
        "cost": cost,
        "latency_ms": 1.0,
        "status": status,
        "input_state_hash": input_hash,
        "output_state_hash": output_hash,
        "visual_card_hashes": visual_card_hashes or [],
        "tool_result_hashes": [],
        "feature_version": FEATURE_VERSION,
        "tool_version": TOOL_VERSION,
        "model_version": "qwen2.5-vl-7b|synthetic",
        "prompt_hash": None if terminal_charge == "rule_only" else "b" * 64,
        "decoding_config": None if terminal_charge == "rule_only" else {
            "temperature": 0.0, "top_p": 1.0, "max_new_tokens": 256, "do_sample": False,
        },
        "raw_model_response": None if terminal_charge == "rule_only" else "{\"action\":\"ACT-STOP\"}",
        "normalized_output": None if terminal_charge == "rule_only" else normalized_output,
        "model_call_id": model_call_id,
        "terminal_charge": terminal_charge,
    }


def ledger_row(model_call_id: str, step_id: int, attempt: int, tokens: int, cost: float,
               purpose: str) -> dict:
    return {
        "model_call_id": model_call_id,
        "step_id": step_id,
        "attempt": attempt,
        "visual_tokens": tokens,
        "cost": cost,
        "purpose": purpose,
    }


def valid_episode(*, a1_pred: int = 7) -> dict:
    """一个通过全部 R-1~R-20 的最小 episode（1 张卡、2 个事件、1 次模型调用）。"""
    ev, card = synth_card()
    s0 = {"query_id": 11, "budget_left": 8.0, "step": 0}
    h0 = state_hash(s0)
    s1 = {"query_id": 11, "budget_left": 7.5, "step": 1}
    h1 = state_hash(s1)
    s2 = {"query_id": 11, "budget_left": 7.0, "step": 2}
    h2 = state_hash(s2)

    local_dec = decision(should_stop=False, action="ACT-LOCAL",
                         params={"candidate": 3, "support_ids": [0]},
                         allowed=[], p_cal=0.3)
    stop_dec = decision(should_stop=True, action="ACT-STOP", params={},
                        allowed=["FALLBACK_CV", "ABSTAIN"], terminal="FALLBACK_CV",
                        decision_val=a1_pred, decision_source="a1", channel="model",
                        charge="same_call", priority_rule="R2_EXHAUSTED", p_cal=0.4)

    events = [
        event(event_id="EV000001", step_id=0, action="ACT-LOCAL",
              params={"candidate": 3, "support_ids": [0]}, cost=0.5,
              input_hash=h0, output_hash=h1, model_call_id="MC001",
              terminal_charge="none", normalized_output=local_dec,
              visual_card_hashes=[card["sha256"]]),
        event(event_id="EV000002", step_id=1, action="ACT-STOP", params={}, cost=0.5,
              input_hash=h1, output_hash=h2, model_call_id="MC001",
              terminal_charge="same_call", normalized_output=stop_dec),
    ]

    return {
        "query_id": 11,
        "fold": "X",
        "protocol_version": "exp_017_agent_v3.1.4",
        "initial_state": {
            "a1_pred": a1_pred,
            "a1_top5": [a1_pred, 4, 5, 6, 8],
            "a1_scores": [0.9, 0.8, 0.7, 0.6, 0.5],
            "a1_margin": 0.12,
            "c3_top5": [a1_pred, 4, 5, 6, 8],
            "c3_probs": [0.5, 0.2, 0.1, 0.1, 0.1],
            "rank_disagreement": False,
            "budget_left": 8.0,
        },
        "visual_budget": {
            "n_evidence": 1,
            "n_local_match": 1,
            "n_local_match_valid": 1,
            "n_card": 1,
            "n_image_unique": 3,
            "n_image_processed": 3,
            "image_embedding_cache": False,
            "image_cache_scope": "off",
            "image_cache_key": "sha256(image_png_bytes)",
            "image_cache_hits": 0,
            "v_used_total": 100,
            "per_call_visual_tokens": [100],
            "n_model_calls": 1,
            "v_max_episode": 1536,
            "v_max_per_call": 512,
        },
        "events": events,
        "terminal": {
            "kind": "FALLBACK_CV",
            "decision": a1_pred,
            "decision_source": "a1",
            "terminal_channel": "model",
            "terminal_charge": "same_call",
            "priority_rule": "R2_EXHAUSTED",
            "p_cal": 0.4,
        },
        "call_ledger": [ledger_row("MC001", 0, 1, 100, 1.0, "decision")],
        "evidence": [ev],
        "cards": [card],
    }


def clone(ep: dict) -> dict:
    return copy.deepcopy(ep)


def png_size(data: bytes) -> tuple[int, int]:
    return Image.open(io.BytesIO(data)).size
