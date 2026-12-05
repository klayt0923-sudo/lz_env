"""Schema 校验测试：正反例 + 双引擎一致性 + 元校验。"""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from exp_017_agent.code import constants, schema_validate  # noqa: E402

FS = schema_validate.load()
HAS_JS = schema_validate.HAS_JSONSCHEMA


def agent_decision(**over) -> dict:
    base = {
        "action_head": {"action": "ACT-LOCAL", "params": {"candidate": 7, "support_ids": [0, 2]}},
        "terminal_head": {
            "should_stop": False, "allowed_terminals": [], "terminal": None,
            "decision": None, "decision_source": None, "terminal_channel": None,
            "terminal_charge": "none", "priority_rule": None, "p_cal": 0.5,
        },
        "truncated": False,
    }
    base.update(over)
    return base


def stop_decision(terminal: str, *, allowed, decision_val, source, channel, charge,
                  priority_rule="R1_HIGH_CONF", p_cal=0.9) -> dict:
    return {
        "action_head": {"action": "ACT-STOP", "params": {}},
        "terminal_head": {
            "should_stop": True, "allowed_terminals": list(allowed), "terminal": terminal,
            "decision": decision_val, "decision_source": source, "terminal_channel": channel,
            "terminal_charge": charge, "priority_rule": priority_rule, "p_cal": p_cal,
        },
        "truncated": False,
    }


class TestSchemaMeta(unittest.TestCase):
    def test_defs_count_is_21(self):
        self.assertEqual(schema_validate.defs_count(FS), 21)

    def test_meta_valid_after_comment_normalisation(self):
        problems = FS.check_meta()
        self.assertEqual(problems, [], problems)

    def test_raw_comment_is_array_known_issue(self):
        """F-7：冻结文件把 $comment 写成数组（规范要求字符串）。"""
        self.assertIsInstance(FS.raw["$comment"], list)
        self.assertGreaterEqual(len(FS.raw["$comment"]), 20)

    def test_annotations_have_r1_to_r20(self):
        joined = "\n".join(FS.annotations)
        for i in range(1, 21):
            self.assertIn(f"R-{i}", joined)


class TestPositiveCases(unittest.TestCase):
    def _assert_valid(self, inst: dict):
        errs = FS.validate(inst, engine="mini")
        self.assertEqual(errs, [], errs)
        if HAS_JS:
            errs2 = FS.validate(inst, engine="jsonschema")
            self.assertEqual(errs2, [], errs2)

    def test_commit(self):
        self._assert_valid(stop_decision("COMMIT", allowed=["COMMIT", "FALLBACK_CV"], decision_val=5,
                                         source="agent", channel="model", charge="same_call"))

    def test_fallback(self):
        self._assert_valid(stop_decision("FALLBACK_CV", allowed=["FALLBACK_CV", "ABSTAIN"], decision_val=7,
                                         source="a1", channel="rule_override", charge="rule_only",
                                         priority_rule="R2_EXHAUSTED", p_cal=0.3))

    def test_abstain(self):
        self._assert_valid(stop_decision("ABSTAIN", allowed=["ABSTAIN", "FALLBACK_CV"], decision_val=None,
                                         source=None, channel="model", charge="extra_call",
                                         priority_rule="R3_LOW_CONF", p_cal=0.1))

    def test_local_action(self):
        self._assert_valid(agent_decision())

    def test_verify_action(self):
        self._assert_valid(agent_decision(action_head={
            "action": "ACT-VERIFY",
            "params": {"candidate": 7, "evidence_ids": ["E" + "a" * 32, "E" + "b" * 32]},
        }))


class TestNegativeCases(unittest.TestCase):
    """6 条反例（E11-0 必跑清单）。"""

    def _assert_invalid(self, inst: dict, label: str):
        errs = FS.validate(inst, engine="mini")
        self.assertTrue(errs, f"{label}: mini engine accepted an invalid instance")
        if HAS_JS:
            errs2 = FS.validate(inst, engine="jsonschema")
            self.assertTrue(errs2, f"{label}: jsonschema accepted an invalid instance")

    def test_stop_with_nonempty_params(self):
        bad = agent_decision(action_head={"action": "ACT-STOP", "params": {"terminal": "COMMIT"}})
        self._assert_invalid(bad, "ACT-STOP with params")

    def test_local_missing_support_ids(self):
        bad = agent_decision(action_head={"action": "ACT-LOCAL", "params": {"candidate": 7}})
        self._assert_invalid(bad, "ACT-LOCAL missing support_ids")

    def test_should_stop_true_but_local(self):
        bad = agent_decision()
        bad["terminal_head"].update({"should_stop": True, "terminal": "COMMIT",
                                     "decision": 5, "decision_source": "agent",
                                     "terminal_channel": "model", "terminal_charge": "same_call",
                                     "allowed_terminals": ["COMMIT"], "priority_rule": "R1_HIGH_CONF"})
        self._assert_invalid(bad, "should_stop=true with ACT-LOCAL")

    def test_fallback_with_agent_source(self):
        bad = stop_decision("FALLBACK_CV", allowed=["FALLBACK_CV", "ABSTAIN"], decision_val=7,
                            source="agent", channel="rule_override", charge="rule_only",
                            priority_rule="R2_EXHAUSTED")
        self._assert_invalid(bad, "FALLBACK_CV with decision_source='agent'")

    def test_should_stop_false_but_allowed_nonempty(self):
        bad = agent_decision()
        bad["terminal_head"]["allowed_terminals"] = ["COMMIT"]
        self._assert_invalid(bad, "should_stop=false with allowed_terminals")

    def test_abstain_with_integer_decision(self):
        bad = stop_decision("ABSTAIN", allowed=["ABSTAIN", "FALLBACK_CV"], decision_val=3,
                            source=None, channel="model", charge="same_call",
                            priority_rule="R3_LOW_CONF")
        self._assert_invalid(bad, "ABSTAIN with integer decision")


class TestActionEventBinding(unittest.TestCase):
    def base_event(self, **over) -> dict:
        ev = {
            "event_id": "EV000001", "step_id": 0, "action": "ACT-LOCAL",
            "input_evidence_ids": [], "output_evidence_ids": [], "candidate_ids": [7],
            "action_params": {"candidate": 7, "support_ids": [0]},
            "cost": 0.5, "latency_ms": 1.0, "status": "OK",
            "input_state_hash": "a" * 64, "output_state_hash": "b" * 64,
            "visual_card_hashes": [], "tool_result_hashes": [],
            "feature_version": "f", "tool_version": "t", "model_version": "m",
            "prompt_hash": None, "decoding_config": None, "raw_model_response": None,
            "normalized_output": None, "model_call_id": None, "terminal_charge": "none",
        }
        ev.update(over)
        return ev

    def test_required_is_23(self):
        req = FS.raw["$defs"]["ActionEvent"]["required"]
        self.assertEqual(len(req), 23)
        self.assertIn("model_call_id", req)
        self.assertIn("terminal_charge", req)

    def test_rule_only_stop(self):
        ev = self.base_event(action="ACT-STOP", action_params={}, terminal_charge="rule_only",
                             model_call_id=None)
        self.assertEqual(FS.validate(ev, engine="mini"), [])

    def test_same_call_needs_model_call_id(self):
        ev = self.base_event(action="ACT-STOP", action_params={}, terminal_charge="same_call",
                             model_call_id=None)
        self.assertTrue(FS.validate(ev, engine="mini"))

    def test_rule_only_rejects_model_call_id(self):
        ev = self.base_event(action="ACT-STOP", action_params={}, terminal_charge="rule_only",
                             model_call_id="MC1")
        self.assertTrue(FS.validate(ev, engine="mini"))

    def test_rule_only_rejects_normalized_output(self):
        ev = self.base_event(action="ACT-STOP", action_params={}, terminal_charge="rule_only",
                             normalized_output=agent_decision(), model_call_id=None)
        self.assertTrue(FS.validate(ev, engine="mini"))

    def test_none_charge_rejects_stop(self):
        ev = self.base_event(action="ACT-STOP", action_params={}, terminal_charge="none")
        self.assertTrue(FS.validate(ev, engine="mini"))

    def test_local_with_verify_params_is_rejected(self):
        ev = self.base_event(action="ACT-LOCAL",
                             action_params={"candidate": 7, "evidence_ids": ["E" + "a" * 32]})
        self.assertTrue(FS.validate(ev, engine="mini"))


class TestEvidenceCardRules(unittest.TestCase):
    def evidence(self, **over) -> dict:
        ev = {
            "evidence_id": "E" + "a" * 32, "kind": "LOCAL_MATCH", "candidate": 3, "query_id": 11,
            "payload": {}, "scalar": 0.4, "support_ids": [0],
            "patch_pairs": [[0, 10, 20]], "valid": True, "card_id": "C" + "b" * 32,
            "patch_pair_source": "mutual_nn", "cost": 0.1, "created_step": 0,
        }
        ev.update(over)
        return ev

    def test_valid_local_match(self):
        self.assertEqual(FS.validate(self.evidence(), engine="mini"), [])

    def test_void_local_match(self):
        ev = self.evidence(valid=False, card_id=None, patch_pairs=[], patch_pair_source="none")
        self.assertEqual(FS.validate(ev, engine="mini"), [])

    def test_non_card_kind(self):
        ev = self.evidence(kind="GLOBAL", card_id=None, patch_pairs=[],
                           patch_pair_source="not_applicable")
        self.assertEqual(FS.validate(ev, engine="mini"), [])

    def test_non_card_kind_must_not_own_card(self):
        ev = self.evidence(kind="SUPPORT_RETRIEVAL", patch_pair_source="not_applicable")
        self.assertTrue(FS.validate(ev, engine="mini"))

    def test_patch_pair_source_required(self):
        ev = self.evidence()
        del ev["patch_pair_source"]
        self.assertTrue(FS.validate(ev, engine="mini"))

    def test_card_has_12_fields(self):
        req = FS.raw["$defs"]["VisualEvidenceCard"]["required"]
        self.assertEqual(len(req), 12)


class TestConstantsMatchFrozenSpec(unittest.TestCase):
    def test_terminal_rule_table(self):
        self.assertEqual(constants.ALLOWED_BY_RULE["R1_HIGH_CONF"], ("COMMIT", "FALLBACK_CV"))
        self.assertEqual(constants.ALLOWED_BY_RULE["R2_EXHAUSTED"], ("FALLBACK_CV", "ABSTAIN"))
        self.assertEqual(constants.ALLOWED_BY_RULE["R3_LOW_CONF"], ("ABSTAIN", "FALLBACK_CV"))

    def test_caps(self):
        self.assertEqual(constants.V_MAX_EPISODE, 1536)
        self.assertEqual(constants.V_MAX_PER_CALL, 512)
        self.assertEqual(constants.MAX_MODEL_CALLS, 7)
        self.assertEqual(constants.MAX_EVENTS, 7)
        self.assertEqual(constants.MAX_STEPS, 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
