"""等变性 / 互换一致性 / q25 审计测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from exp_017_agent.code import card_builder as cb  # noqa: E402
from exp_017_agent.code import equivariance as eq  # noqa: E402
from exp_017_agent.code import q25_audit  # noqa: E402


class TestPermutationEquivariance(unittest.TestCase):
    def test_card_level_full_permutations(self):
        """120 种候选排列：映射回原候选后 patch_pairs/scores 完全一致。"""
        rng = np.random.default_rng(0)
        base_q = rng.normal(size=(256, 64)).astype(np.float32)
        per_candidate = {}
        for cid in range(5):
            s = [rng.normal(size=(256, 64)).astype(np.float32) for _ in range(2)]
            s[0][10] = base_q[20] + 0.01 * rng.normal(size=64).astype(np.float32)
            per_candidate[cid] = s

        def build(order):
            out = {}
            for pos, cid in enumerate(order):
                sims = [cb.similarity_matrix(base_q, s) for s in per_candidate[cid]]
                pairs, _ = cb.select_pairs(sims)
                out[cid] = (pairs, {"r_free": cb.chamfer_r_free(sims)})
            return out

        res = eq.card_equivariance(build, n_candidates=5)
        self.assertEqual(res["n_permutations"], 120)
        self.assertTrue(res["pass"], res["examples"])

    def test_decision_level(self):
        def decide(order):
            # 决策只依赖候选自身特征，与槽位无关 → 一致率应 1.0
            score = {0: 0.9, 1: 0.4, 2: 0.7, 3: 0.2, 4: 0.5}
            return max(order, key=lambda c: score[c])

        res = eq.decision_equivariance(decide, n_candidates=5, threshold=0.99)
        self.assertAlmostEqual(res["rate"], 1.0)
        self.assertTrue(res["pass"])

    def test_slot_biased_decision_is_caught(self):
        def decide(order):
            return order[0]          # 永远选第一个槽位 → 槽位偏置

        res = eq.decision_equivariance(decide, n_candidates=5, threshold=0.99)
        self.assertFalse(res["pass"])
        self.assertLess(res["rate"], 0.99)


class TestSwapConsistency(unittest.TestCase):
    def test_r_free_symmetric(self):
        rng = np.random.default_rng(1)
        q = rng.normal(size=(256, 64)).astype(np.float32)
        s = rng.normal(size=(256, 64)).astype(np.float32)
        res = eq.swap_consistency(q, s)
        self.assertLessEqual(res["abs_diff"], 1e-6)
        self.assertTrue(res["pass"])

    def test_detects_asymmetric_implementation(self):
        rng = np.random.default_rng(2)
        q = rng.normal(size=(256, 64)).astype(np.float32)
        s = rng.normal(size=(256, 64)).astype(np.float32)
        S = cb.similarity_matrix(q, s)
        forward = float(S.max(axis=1).mean())          # 单向（错误实现）
        backward = float(S.T.max(axis=1).mean())
        self.assertGreater(abs(forward - backward), 1e-6)


class TestQ25Audit(unittest.TestCase):
    def make_data(self, n=400, seed=0):
        rng = np.random.default_rng(seed)
        qid = np.arange(n)
        margins = rng.uniform(0, 1, size=n)
        label = rng.integers(0, 118, size=n)
        # A1 正确率约 80%，制造 A / B 两个子集
        correct = rng.random(n) < 0.8
        a1_pred = np.where(correct, label, (label + 1) % 118)
        a1_top5 = [[int(label[i]) if correct[i] else (int(label[i]) + k) % 118 for k in range(5)]
                   for i in range(n)]
        return qid, margins, a1_pred, label, a1_top5

    def test_subset_masks_disjoint(self):
        qid, margins, a1_pred, label, top5 = self.make_data()
        mask_a, mask_b = q25_audit.subset_masks(a1_pred=a1_pred, label=label, a1_top5=top5)
        self.assertEqual(int((mask_a & mask_b).sum()), 0)
        self.assertGreater(int(mask_a.sum()), 0)
        self.assertGreater(int(mask_b.sum()), 0)

    def test_audit_pass(self):
        qid, margins, a1_pred, label, top5 = self.make_data()
        res = q25_audit.audit(query_ids=qid, margins=margins, a1_pred=a1_pred, label=label,
                              a1_top5=top5, source="inner_oof_fold_X", rounds=3,
                              computed_at="2026-01-01T00:00:00Z")
        self.assertTrue(res["pass"], res["checks"])
        self.assertEqual(res["q25_disjoint_check"]["n_intersection"], 0)
        self.assertNotEqual(res["q25_A"]["hash_of_sorted_pairs"], res["q25_B"]["hash_of_sorted_pairs"])
        self.assertNotEqual(res["q25_A"]["query_id_set_sha256"], res["q25_B"]["query_id_set_sha256"])

    def test_numeric_equality_is_not_failure(self):
        """q25_A == q25_B 属数值巧合，不算失败。"""
        qid = np.arange(100)
        margins = np.ones(100) * 0.5          # 所有 margin 相同 → 两分位必然相等
        label = np.arange(100) % 10
        a1_pred = np.where(np.arange(100) < 80, label, (label + 1) % 10)
        top5 = [[int(label[i])] + [0, 1, 2, 3] for i in range(100)]
        res = q25_audit.audit(query_ids=qid, margins=margins, a1_pred=a1_pred, label=label,
                              a1_top5=top5, source="s")
        self.assertEqual(res["q25_A"]["value"], res["q25_B"]["value"])
        self.assertTrue(res["checks"]["numeric_equal_allowed"])
        self.assertTrue(res["pass"])          # 数值相等不影响通过

    def test_overlapping_subset_fails(self):
        qid = np.arange(50)
        margins = np.linspace(0, 1, 50)
        label = np.arange(50) % 5
        a1_pred = label.copy()                # 全对 → mask_A 为空
        top5 = [[int(label[i])] + [0, 1, 2] for i in range(50)]
        with self.assertRaises(ValueError):
            q25_audit.audit(query_ids=qid, margins=margins, a1_pred=a1_pred, label=label,
                            a1_top5=top5, source="s")

    def test_same_array_twice_is_detected(self):
        rec = q25_audit.compute_q25(name="q25_A", query_ids=[1, 2, 3], margins=[0.1, 0.2, 0.3],
                                    mask=[True, True, True], source="s")
        dup = q25_audit.compute_q25(name="q25_B", query_ids=[1, 2, 3], margins=[0.1, 0.2, 0.3],
                                    mask=[True, True, True], source="s")
        self.assertEqual(rec.hash_of_sorted_pairs, dup.hash_of_sorted_pairs)
        self.assertFalse(q25_audit.check_disjoint(rec, dup)["pass"])

    def test_hash_is_sorted_by_query_id(self):
        a = q25_audit.compute_q25(name="q25_A", query_ids=[3, 1, 2], margins=[0.3, 0.1, 0.2],
                                  mask=[True, True, True], source="s")
        b = q25_audit.compute_q25(name="q25_A", query_ids=[1, 2, 3], margins=[0.1, 0.2, 0.3],
                                  mask=[True, True, True], source="s")
        self.assertEqual(a.hash_of_sorted_pairs, b.hash_of_sorted_pairs)


if __name__ == "__main__":
    unittest.main(verbosity=2)
