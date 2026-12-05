"""Evidence Card 生成器测试：确定性、降级链、排序键、图像规格、Schema 合法。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from exp_017_agent.code import card_builder as cb  # noqa: E402
from exp_017_agent.code import schema_validate  # noqa: E402
from exp_017_agent.code.constants import CARD_IMG_PX, PATCH_GRID  # noqa: E402
from exp_017_agent.tests import fixtures as fx  # noqa: E402

FS = schema_validate.load()


def make_inputs(seed: int = 0, n_support: int = 5, plant: bool = True):
    rng = np.random.default_rng(seed)
    q_img = fx.synth_image(seed)
    s_imgs = [fx.synth_image(seed + 100 + i) for i in range(n_support)]
    q_p = rng.normal(size=(256, 768)).astype(np.float32)
    s_p = [rng.normal(size=(256, 768)).astype(np.float32) for _ in range(n_support)]
    planted = []
    if plant:
        for qi, sj in [(10, 20), (80, 90), (200, 210)]:
            s_p[0][sj] = q_p[qi] + 0.01 * rng.normal(size=768).astype(np.float32)
            planted.append((qi, sj))
    return q_img, s_imgs, q_p, s_p, planted


class TestDeterminism(unittest.TestCase):
    def test_same_input_same_sha(self):
        q_img, s_imgs, q_p, s_p, _ = make_inputs()
        a = cb.build_card(query_id=1, candidate=0, evidence_id="E" + "a" * 32,
                          query_img=q_img, support_imgs=s_imgs, query_patches=q_p,
                          support_patches=s_p, scores={"r_free": 0.3},
                          feature_version="f", tool_version="t")
        b = cb.build_card(query_id=1, candidate=0, evidence_id="E" + "a" * 32,
                          query_img=q_img, support_imgs=s_imgs, query_patches=q_p,
                          support_patches=s_p, scores={"r_free": 0.3},
                          feature_version="f", tool_version="t")
        self.assertEqual(a.card.sha256, b.card.sha256)
        self.assertEqual(a.card.card_id, b.card.card_id)
        self.assertEqual(a.query_png, b.query_png)

    def test_three_pngs_distinct(self):
        q_img, s_imgs, q_p, s_p, _ = make_inputs()
        r = cb.build_card(query_id=1, candidate=0, evidence_id="E" + "a" * 32,
                          query_img=q_img, support_imgs=s_imgs, query_patches=q_p,
                          support_patches=s_p, scores={}, feature_version="f", tool_version="t")
        shas = r.png_sha256()
        self.assertEqual(len(set(shas.values())), 3)


class TestMatching(unittest.TestCase):
    def test_planted_correspondence_found(self):
        _, _, q_p, s_p, planted = make_inputs()
        sims = [cb.similarity_matrix(q_p, s) for s in s_p]
        pairs, source = cb.select_pairs(sims)
        self.assertEqual(source, "mutual_nn")
        found = {(i, j) for sid, i, j in pairs if sid == 0}
        for qi, sj in planted:
            self.assertIn((qi, sj), found, "planted pair missing from Top-k")

    def test_sort_key_frozen(self):
        pairs = [(0.9, 0, 5, 6), (0.9, 0, 5, 7), (0.95, 1, 1, 1)]
        ordered = cb.frozen_sort(pairs)
        self.assertEqual(ordered[0], (0.95, 1, 1, 1))       # 分数优先
        self.assertEqual(ordered[1][3], 6)                   # 同分 → 小 s_idx 先
        self.assertEqual(ordered[2][3], 7)

    def test_tie_break_min_index(self):
        M = np.zeros((256, 256), dtype=np.float32)
        M[3, 4] = 1.0
        M[3, 5] = 1.0                                        # 同一行并列
        pairs = cb.mutual_nn_pairs([M])
        self.assertIn((1.0, 0, 3, 4), pairs)
        self.assertNotIn((1.0, 0, 3, 5), pairs)

    def test_topk_truncation(self):
        _, _, q_p, s_p, _ = make_inputs()
        sims = [cb.similarity_matrix(q_p, s) for s in s_p]
        pairs, _ = cb.select_pairs(sims, k=5)
        self.assertLessEqual(len(pairs), 5)


class TestDegradationChain(unittest.TestCase):
    def test_mutual_always_exists_for_finite_matrix(self):
        """有限相似度矩阵上互近邻**必非空**（严格最大元链收敛）。

        因此 `non_mutual_fallback` 是**防御性分支**，正常工作路径不会触发。
        """
        rng = np.random.default_rng(7)
        for seed in range(5):
            M = rng.normal(size=(256, 256)).astype(np.float32)
            _, source = cb.select_pairs([M])
            self.assertEqual(source, "mutual_nn")

    def test_non_mutual_helper_returns_global_best(self):
        M = np.zeros((256, 256), dtype=np.float32)
        M[3, 4] = 0.7
        M[5, 6] = 0.9
        self.assertEqual(cb.best_non_mutual([M]), (0, 5, 6))

    def test_non_mutual_helper_none_when_all_nan(self):
        M = np.full((256, 256), np.nan, dtype=np.float32)
        self.assertIsNone(cb.best_non_mutual([M]))

    def test_void_when_all_nan(self):
        M = np.full((256, 256), np.nan, dtype=np.float32)
        pairs, source = cb.select_pairs([M])
        self.assertEqual(pairs, [])
        self.assertEqual(source, "none")

    def test_nan_support_skipped_others_used(self):
        good = np.zeros((256, 256), dtype=np.float32)
        good[1, 2] = 0.8
        bad = np.full((256, 256), np.nan, dtype=np.float32)
        pairs, source = cb.select_pairs([bad, good])
        self.assertEqual(source, "mutual_nn")
        self.assertTrue(all(sid == 1 for sid, _, _ in pairs))

    def test_build_returns_none_for_void(self):
        q_img, s_imgs, q_p, _, _ = make_inputs()
        nan_s = [np.full((256, 768), np.nan, dtype=np.float32)]
        r = cb.build_card(query_id=1, candidate=0, evidence_id="E" + "a" * 32,
                          query_img=q_img, support_imgs=s_imgs[:1], query_patches=q_p,
                          support_patches=nan_s, scores={}, feature_version="f", tool_version="t")
        self.assertIsNone(r)


class TestImageSpec(unittest.TestCase):
    def test_card_images_are_84(self):
        q_img, s_imgs, q_p, s_p, _ = make_inputs()
        r = cb.build_card(query_id=1, candidate=0, evidence_id="E" + "a" * 32,
                          query_img=q_img, support_imgs=s_imgs, query_patches=q_p,
                          support_patches=s_p, scores={}, feature_version="f", tool_version="t")
        for png in (r.query_png, r.support_png, r.overlay_png):
            self.assertEqual(fx.png_size(png), (CARD_IMG_PX, CARD_IMG_PX))

    def test_crop_window_shift_inside(self):
        for p in (0, 15, 240, 255):
            top, left = cb.crop_window(p)
            self.assertGreaterEqual(top, 0)
            self.assertGreaterEqual(left, 0)
            self.assertLessEqual(top + 28, 224)
            self.assertLessEqual(left + 28, 224)

    def test_overlay_has_red_pixels(self):
        crop = cb.upsample(cb.crop_patch(fx.synth_image(0), 10))
        img = cb.render_overlay(crop, 10, 10)
        arr = np.asarray(img)
        red = (arr[:, :, 0] > 200) & (arr[:, :, 1] < 60) & (arr[:, :, 2] < 60)
        self.assertTrue(red.any())

    def test_card_has_12_fields(self):
        q_img, s_imgs, q_p, s_p, _ = make_inputs()
        r = cb.build_card(query_id=1, candidate=0, evidence_id="E" + "a" * 32,
                          query_img=q_img, support_imgs=s_imgs, query_patches=q_p,
                          support_patches=s_p, scores={}, feature_version="f", tool_version="t")
        self.assertEqual(len(r.card.to_dict()), 12)


class TestSchemaCompliance(unittest.TestCase):
    def test_card_validates(self):
        q_img, s_imgs, q_p, s_p, _ = make_inputs()
        r = cb.build_card(query_id=1, candidate=0, evidence_id="E" + "a" * 32,
                          query_img=q_img, support_imgs=s_imgs, query_patches=q_p,
                          support_patches=s_p, scores={}, feature_version="f", tool_version="t")
        errs = FS.validate(r.card.to_dict(), engine="mini")
        self.assertEqual(errs, [], errs)

    def test_card_with_attached_pairs_validates(self):
        ev, card = fx.synth_card()
        self.assertEqual(FS.validate(card, engine="mini"), [])
        self.assertGreaterEqual(len(card["attached_pairs"]), 0)


class TestChamfer(unittest.TestCase):
    def test_r_free_symmetric(self):
        rng = np.random.default_rng(3)
        a = rng.normal(size=(256, 64)).astype(np.float32)
        b = rng.normal(size=(256, 64)).astype(np.float32)
        f = cb.chamfer_r_free([cb.similarity_matrix(a, b)])
        g = cb.chamfer_r_free([cb.similarity_matrix(b, a)])
        self.assertLessEqual(abs(f - g), 1e-6)

    def test_r_pos_not_symmetric_required(self):
        rng = np.random.default_rng(4)
        a = rng.normal(size=(256, 32)).astype(np.float32)
        b = rng.normal(size=(256, 32)).astype(np.float32)
        # r_pos 只要可计算即可；不要求对称
        v = cb.chamfer_r_pos([cb.similarity_matrix(a, b)])
        self.assertTrue(np.isfinite(v))


if __name__ == "__main__":
    unittest.main(verbosity=2)
