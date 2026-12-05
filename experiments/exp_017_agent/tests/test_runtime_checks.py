"""R-1 ~ R-20 运行时断言测试：有效 episode 零违规 + 每条规则均可被触发。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from exp_017_agent.code import runtime_checks as rc  # noqa: E402
from exp_017_agent.tests import fixtures as fx  # noqa: E402


class TestValidEpisode(unittest.TestCase):
    def test_valid_episode_has_no_violation(self):
        ep = fx.valid_episode()
        ctx = rc.EpisodeContext(a1_pred=7, agent_top1=7, variant="P4")
        violations = rc.validate_episode(ep, ctx)
        self.assertEqual([str(v) for v in violations], [])

    def test_rules_listed_20(self):
        self.assertEqual(len(rc.RULES), 20)


class TestEachRuleTriggers(unittest.TestCase):
    """每条规则至少有一个可触发的变异（100% 捕获）。"""

    def _mut(self, fn, ctx=None):
        ep = fx.valid_episode()
        fn(ep)
        ctx = ctx or rc.EpisodeContext(a1_pred=7, agent_top1=7)
        return {v.rule for v in rc.validate_episode(ep, ctx)}

    def test_r1(self):
        self.assertIn("R-1", self._mut(lambda ep: ep["visual_budget"].update({"n_card": 2})))

    def test_r2(self):
        self.assertIn("R-2", self._mut(lambda ep: ep["visual_budget"].update({"n_image_unique": 5})))

    def test_r3_cache_off(self):
        self.assertIn("R-3", self._mut(lambda ep: ep["visual_budget"].update({"n_image_processed": 9})))

    def test_r3_cache_on(self):
        def mutate(ep):
            ep["visual_budget"].update({
                "image_embedding_cache": True, "image_cache_scope": "episode",
                "image_cache_hits": 1, "n_image_processed": 3,
            })
        self.assertIn("R-3", self._mut(mutate))

    def test_r3_cache_on_ok(self):
        def mutate(ep):
            ep["visual_budget"].update({
                "image_embedding_cache": True, "image_cache_scope": "episode",
                "image_cache_hits": 1, "n_image_processed": 2, "n_image_unique": 2,
            })
        violations = self._mut(mutate)
        self.assertNotIn("R-3", violations)

    def test_r4(self):
        self.assertIn("R-4", self._mut(lambda ep: ep["visual_budget"].update({"v_used_total": 999})))

    def test_r5(self):
        self.assertIn("R-5", self._mut(lambda ep: ep["visual_budget"].update({"n_model_calls": 3})))

    def test_r6(self):
        def mutate(ep):
            ep["visual_budget"].update({"v_used_total": 2000, "per_call_visual_tokens": [2000]})
        self.assertIn("R-6", self._mut(mutate))

    def test_r7(self):
        def mutate(ep):
            ep["events"][0]["normalized_output"]["action_head"]["action"] = "ACT-VERIFY"
            ep["events"][0]["normalized_output"]["action_head"]["params"] = {
                "candidate": 3, "evidence_ids": ["E" + "a" * 32, "E" + "b" * 32]}
        self.assertIn("R-7", self._mut(mutate))

    def test_r8(self):
        def mutate(ep):
            ep["events"][0]["action_params"] = {"candidate": 3, "support_ids": [0, 1]}
        self.assertIn("R-8", self._mut(mutate))

    def test_r9(self):
        def mutate(ep):
            ep["terminal"].update({"kind": "COMMIT", "decision": 3, "decision_source": "agent"})
        self.assertIn("R-9", self._mut(mutate))

    def test_r10(self):
        def mutate(ep):
            ep["terminal"].update({"decision": 99})
        self.assertIn("R-10", self._mut(mutate))

    def test_r11(self):
        def mutate(ep):
            ep["terminal"].update({"kind": "ABSTAIN", "decision": 5, "decision_source": None})
        self.assertIn("R-11", self._mut(mutate))

    def test_r12(self):
        def mutate(ep):
            ep["terminal"]["kind"] = "COMMIT"        # 不在 R2 的允许集内
            ep["terminal"].update({"decision": 7, "decision_source": "agent"})
        self.assertIn("R-12", self._mut(mutate))

    def test_r13(self):
        def mutate(ep):
            ep["events"][1]["input_state_hash"] = "c" * 64
        self.assertIn("R-13", self._mut(mutate))

    def test_r14(self):
        def mutate(ep):
            ep["events"][0]["visual_card_hashes"] = ["d" * 64]
        self.assertIn("R-14", self._mut(mutate))

    def test_r15(self):
        def mutate(ep):
            ep["events"][0]["cost"] = 5.0            # 事件层成本 > 账本
        self.assertIn("R-15", self._mut(mutate))

    def test_r16a_same_call_wrong_id(self):
        def mutate(ep):
            ep["events"][1]["model_call_id"] = "MC999"
        self.assertIn("R-16a", self._mut(mutate))

    def test_r16b_extra_call_needs_new_id(self):
        def mutate(ep):
            ep["terminal"]["terminal_charge"] = "extra_call"
            ep["events"][1]["terminal_charge"] = "extra_call"
        self.assertIn("R-16b", self._mut(mutate))

    def test_r16c_rule_only_with_model_id(self):
        def mutate(ep):
            ep["terminal"].update({"terminal_channel": "rule_override", "terminal_charge": "rule_only"})
            ep["events"][1].update({"terminal_charge": "rule_only", "model_call_id": "MC001"})
        self.assertIn("R-16c", self._mut(mutate))

    def test_r17(self):
        def mutate(ep):
            ep["evidence"][0]["card_id"] = None
        self.assertIn("R-17", self._mut(mutate))

    def test_r17_void_with_card(self):
        def mutate(ep):
            ep["evidence"][0]["valid"] = False
        self.assertIn("R-17", self._mut(mutate))

    def test_r18(self):
        def mutate(ep):
            ep["cards"][0]["primary_pair"] = [1, 2, 3]
        self.assertIn("R-18", self._mut(mutate))

    def test_r19(self):
        def mutate(ep):
            # attempt=2 但同 step 无 attempt=1 → 违规
            ep["call_ledger"].append(fx.ledger_row("MC002", 5, 2, 50, 0.2, "retry"))
            ep["visual_budget"].update({"n_model_calls": 2, "per_call_visual_tokens": [100, 50],
                                        "v_used_total": 150})
        self.assertIn("R-19", self._mut(mutate))

    def test_r19_legit_retry_ok(self):
        def mutate(ep):
            ep["call_ledger"].append(fx.ledger_row("MC001", 0, 2, 50, 0.2, "retry"))
            ep["visual_budget"].update({"n_model_calls": 2, "per_call_visual_tokens": [100, 50],
                                        "v_used_total": 150})
        rules = self._mut(mutate)
        self.assertNotIn("R-19", rules)

    def test_r20(self):
        def mutate(ep):
            ep["visual_budget"].update({"n_model_calls": 2, "per_call_visual_tokens": [100, 50],
                                        "v_used_total": 150})
            ep["call_ledger"].append(fx.ledger_row("MC002", 1, 1, 50, 0.2, "decision"))
            ep["events"][1]["model_call_id"] = "MC002"
        ctx = rc.EpisodeContext(a1_pred=7, agent_top1=7, variant="P1")
        ep = fx.valid_episode()
        mutate(ep)
        rules = {v.rule for v in rc.validate_episode(ep, ctx)}
        self.assertIn("R-20", rules)

    def test_r20_not_applied_to_p4(self):
        def mutate(ep):
            ep["visual_budget"].update({"n_model_calls": 2, "per_call_visual_tokens": [100, 50],
                                        "v_used_total": 150})
            ep["call_ledger"].append(fx.ledger_row("MC002", 1, 1, 50, 0.2, "decision"))
            ep["events"][1]["model_call_id"] = "MC002"
        ep = fx.valid_episode()
        mutate(ep)
        ctx = rc.EpisodeContext(a1_pred=7, agent_top1=7, variant="P4")
        rules = {v.rule for v in rc.validate_episode(ep, ctx)}
        self.assertNotIn("R-20", rules)


class TestViolationReporting(unittest.TestCase):
    def test_every_rule_has_a_trigger(self):
        """汇总：R-1..R-20 全部可触发（100% 捕获）。"""
        triggered: set[str] = set()
        base = fx.valid_episode()
        ctx = rc.EpisodeContext(a1_pred=7, agent_top1=7, variant="P1")

        mutations = [
            lambda ep: ep["visual_budget"].update({"n_card": 2}),
            lambda ep: ep["visual_budget"].update({"n_image_unique": 5}),
            lambda ep: ep["visual_budget"].update({"n_image_processed": 9}),
            lambda ep: ep["visual_budget"].update({"v_used_total": 999}),
            lambda ep: ep["visual_budget"].update({"n_model_calls": 3}),
            lambda ep: ep["visual_budget"].update({"v_used_total": 2000, "per_call_visual_tokens": [2000]}),
            lambda ep: ep["events"][0]["normalized_output"]["action_head"].update({"action": "ACT-VERIFY"}),
            lambda ep: ep["events"][0].update({"action_params": {"candidate": 3, "support_ids": [0, 1]}}),
            lambda ep: ep["terminal"].update({"kind": "COMMIT", "decision": 3, "decision_source": "agent"}),
            lambda ep: ep["terminal"].update({"decision": 99}),
            lambda ep: ep["terminal"].update({"kind": "ABSTAIN", "decision": 5, "decision_source": None}),
            lambda ep: ep["terminal"].update({"kind": "COMMIT", "decision": 7, "decision_source": "agent"}),
            lambda ep: ep["events"][1].update({"input_state_hash": "c" * 64}),
            lambda ep: ep["events"][0].update({"visual_card_hashes": ["d" * 64]}),
            lambda ep: ep["events"][0].update({"cost": 5.0}),
            lambda ep: ep["events"][1].update({"model_call_id": "MC999"}),
            lambda ep: ep["evidence"][0].update({"card_id": None}),
            lambda ep: ep["cards"][0].update({"primary_pair": [1, 2, 3]}),
            lambda ep: ep["call_ledger"].append(fx.ledger_row("MC002", 5, 2, 50, 0.2, "retry")),
        ]
        for mut in mutations:
            ep = fx.clone(base)
            mut(ep)
            triggered |= {v.rule for v in rc.validate_episode(ep, ctx)}

        expected = {f"R-{i}" for i in range(1, 21)} | {"R-16a", "R-16b", "R-16c"}
        missing = {e for e in expected if e not in triggered and not e.startswith("R-16")}
        self.assertEqual(missing, set(), f"rules never triggered: {missing}")
        self.assertTrue({"R-16a", "R-16b", "R-16c"} & triggered)


if __name__ == "__main__":
    unittest.main(verbosity=2)
