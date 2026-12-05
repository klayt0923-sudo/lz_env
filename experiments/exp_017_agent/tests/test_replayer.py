"""重放器 / 去重器 / 终态路由测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from exp_017_agent.code import canonical, replayer  # noqa: E402


class TestEvidenceDedup(unittest.TestCase):
    def test_same_request_returns_same_id(self):
        store = replayer.EvidenceStore(tool_version="t")
        a, new_a = store.get_or_create(action="ACT-LOCAL", candidate=3, query_id=11,
                                       support_ids=[0], action_params={"candidate": 3},
                                       kind="LOCAL_MATCH", scalar=0.1, created_step=0, cost=0.2)
        b, new_b = store.get_or_create(action="ACT-LOCAL", candidate=3, query_id=11,
                                       support_ids=[0], action_params={"candidate": 3},
                                       kind="LOCAL_MATCH", scalar=0.1, created_step=0, cost=0.2)
        self.assertEqual(a, b)
        self.assertTrue(new_a)
        self.assertFalse(new_b)
        self.assertEqual(store.hits, 1)

    def test_hit_costs_zero(self):
        store = replayer.EvidenceStore(tool_version="t")
        store.get_or_create(action="ACT-RETRIEVE", candidate=1, query_id=1, support_ids=[0],
                            action_params={"candidate": 1}, kind="SUPPORT_RETRIEVAL",
                            scalar=0.0, created_step=0, cost=0.3)
        _, is_new = store.get_or_create(action="ACT-RETRIEVE", candidate=1, query_id=1,
                                        support_ids=[0], action_params={"candidate": 1},
                                        kind="SUPPORT_RETRIEVAL", scalar=0.0, created_step=1, cost=0.3)
        self.assertFalse(is_new)
        self.assertEqual(len(store.records), 1)

    def test_different_params_new_id(self):
        store = replayer.EvidenceStore(tool_version="t")
        a, _ = store.get_or_create(action="ACT-LOCAL", candidate=3, query_id=1, support_ids=[0],
                                   action_params={"candidate": 3, "support_ids": [0]},
                                   kind="LOCAL_MATCH", scalar=0.0, created_step=0, cost=0.1)
        b, _ = store.get_or_create(action="ACT-LOCAL", candidate=3, query_id=1, support_ids=[0, 1],
                                   action_params={"candidate": 3, "support_ids": [0, 1]},
                                   kind="LOCAL_MATCH", scalar=0.0, created_step=1, cost=0.1)
        self.assertNotEqual(a, b)

    def test_evidence_id_format(self):
        eid = canonical.evidence_id("LOCAL_MATCH", 3, 11, [0, 1], {"candidate": 3}, "t")
        self.assertTrue(eid.startswith("E"))
        self.assertEqual(len(eid), 33)


class TestBudget(unittest.TestCase):
    def test_over_budget_rejected_and_not_executed(self):
        r = replayer.Replayer({"query_id": 1}, budget_left=0.5)
        ev = {"action": "ACT-LOCAL", "cost": 1.0, "model_call_id": "MC1",
              "input_state_hash": "x", "output_state_hash": "x"}
        step = r.apply(ev)
        self.assertFalse(step.ok)
        self.assertIn("REJECTED_BUDGET", step.reason)
        self.assertEqual(r.budget_left, 0.5)       # 未被扣减 → 未执行

    def test_same_call_charged_once(self):
        r = replayer.Replayer({"query_id": 1}, budget_left=10.0)
        for _ in range(2):
            r.apply({"action": "ACT-LOCAL", "cost": 1.0, "model_call_id": "MC1",
                     "input_state_hash": "x", "output_state_hash": "x"})
        self.assertAlmostEqual(r.budget_left, 9.0)
        self.assertAlmostEqual(r.charged_calls["MC1"], 1.0)

    def test_steps_exhaustion_blocks_action(self):
        r = replayer.Replayer({"query_id": 1}, budget_left=10.0, steps_left=0)
        step = r.apply({"action": "ACT-LOCAL", "cost": 0.1, "model_call_id": "MC1",
                        "input_state_hash": "x", "output_state_hash": "x"})
        self.assertFalse(step.ok)
        self.assertIn("no steps left", step.reason)

    def test_stop_does_not_consume_step(self):
        r = replayer.Replayer({"query_id": 1}, budget_left=10.0, steps_left=1)
        r.apply({"action": "ACT-STOP", "cost": 0.1, "model_call_id": None,
                 "input_state_hash": "x", "output_state_hash": "x"})
        self.assertEqual(r.steps_left, 1)


class TestTerminalRouting(unittest.TestCase):
    def test_r1_high_conf(self):
        stop, rule, allowed = replayer.route_terminal(
            p_cal=0.9, a1_margin=0.5, tau_hi=0.8, tau_lo=0.4, delta=0.1,
            budget_left=5, steps_left=5, tokens_left=1000, evidence_count=1)
        self.assertTrue(stop)
        self.assertEqual(rule, "R1_HIGH_CONF")
        self.assertEqual(set(allowed), {"COMMIT", "FALLBACK_CV"})

    def test_r1_beats_r2(self):
        stop, rule, _ = replayer.route_terminal(
            p_cal=0.9, a1_margin=0.5, tau_hi=0.8, tau_lo=0.4, delta=0.1,
            budget_left=0, steps_left=0, tokens_left=0, evidence_count=1)
        self.assertTrue(stop)
        self.assertEqual(rule, "R1_HIGH_CONF")     # 全序：R1 优先

    def test_r2_exhausted(self):
        stop, rule, allowed = replayer.route_terminal(
            p_cal=0.5, a1_margin=0.05, tau_hi=0.8, tau_lo=0.4, delta=0.1,
            budget_left=0, steps_left=2, tokens_left=100, evidence_count=2)
        self.assertTrue(stop)
        self.assertEqual(rule, "R2_EXHAUSTED")
        self.assertEqual(set(allowed), {"FALLBACK_CV", "ABSTAIN"})

    def test_r3_low_conf(self):
        stop, rule, allowed = replayer.route_terminal(
            p_cal=0.1, a1_margin=0.05, tau_hi=0.8, tau_lo=0.4, delta=0.1,
            budget_left=5, steps_left=5, tokens_left=1000, evidence_count=3)
        self.assertTrue(stop)
        self.assertEqual(rule, "R3_LOW_CONF")
        self.assertEqual(set(allowed), {"ABSTAIN", "FALLBACK_CV"})

    def test_continue(self):
        stop, rule, allowed = replayer.route_terminal(
            p_cal=0.5, a1_margin=0.05, tau_hi=0.8, tau_lo=0.4, delta=0.1,
            budget_left=5, steps_left=5, tokens_left=1000, evidence_count=1)
        self.assertFalse(stop)
        self.assertIsNone(rule)
        self.assertEqual(allowed, ())


class TestL4Fallback(unittest.TestCase):
    def test_never_commit(self):
        for a1 in (True, False):
            kind, src = replayer.l4_fallback_terminal(a1_available=a1)
            self.assertNotEqual(kind, "COMMIT")

    def test_prefers_fallback_when_a1_available(self):
        self.assertEqual(replayer.l4_fallback_terminal(a1_available=True), ("FALLBACK_CV", "a1"))

    def test_abstain_when_no_a1(self):
        self.assertEqual(replayer.l4_fallback_terminal(a1_available=False), ("ABSTAIN", None))

    def test_masked_argmax_respects_allowed(self):
        term = replayer.migrate_terminal(
            priority_rule="R2_EXHAUSTED", allowed=("FALLBACK_CV", "ABSTAIN"),
            terminal_logits={"COMMIT": 9.0, "FALLBACK_CV": 0.2, "ABSTAIN": 0.9},
            a1_available=True)
        self.assertEqual(term["kind"], "ABSTAIN")     # COMMIT 被掩码掉
        self.assertEqual(term["terminal_channel"], "model")
        self.assertEqual(term["terminal_charge"], "same_call")

    def test_no_logits_goes_rule_override(self):
        term = replayer.migrate_terminal(priority_rule="R2_EXHAUSTED",
                                         allowed=("FALLBACK_CV", "ABSTAIN"),
                                         terminal_logits=None, a1_available=True)
        self.assertEqual(term["terminal_channel"], "rule_override")
        self.assertEqual(term["terminal_charge"], "rule_only")


if __name__ == "__main__":
    unittest.main(verbosity=2)
