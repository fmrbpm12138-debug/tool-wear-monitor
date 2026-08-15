from __future__ import annotations

import unittest

import numpy as np

from src.remaining_life import estimate_remaining_life
from src.wear_curve import build_full_lifecycle_prediction


class RemainingLifeTests(unittest.TestCase):
    def _result(self, seed=7):
        cuts = np.arange(1, 316)
        rng = np.random.default_rng(seed)
        raw = 35 + 0.18 * cuts + 0.0011 * cuts ** 2 + rng.normal(0, 4, len(cuts))
        return build_full_lifecycle_prediction(cuts, raw)

    def test_per_model_threshold_cuts_computed(self):
        result = self._result()
        self.assertEqual(
            set(result.threshold_cuts_by_model), {"linear", "quadratic", "exponential"},
        )
        for name, cut in result.threshold_cuts_by_model.items():
            if cut is not None:
                self.assertGreater(cut, 315)
                self.assertLessEqual(cut, 600)

    def test_remaining_life_point_and_interval(self):
        result = self._result()
        rul = estimate_remaining_life(result, 200)
        self.assertEqual(rul["stop_cut"], result.threshold_cut)
        self.assertEqual(rul["remaining_cuts"], max(0, result.threshold_cut - 200))
        lo, hi = rul["interval"]
        self.assertIsNotNone(lo)
        self.assertIsNotNone(hi)
        self.assertLessEqual(lo, hi)
        self.assertLessEqual(lo, rul["stop_cut"])
        self.assertGreaterEqual(hi, rul["stop_cut"])

    def test_remaining_life_after_stop_is_zero(self):
        result = self._result()
        rul = estimate_remaining_life(result, 600)
        self.assertEqual(rul["remaining_cuts"], 0)
        self.assertEqual(rul["stop_cut"], result.threshold_cut)

    def test_no_threshold_reached(self):
        cuts = np.arange(1, 316)
        rng = np.random.default_rng(9)
        raw = 30 + 0.05 * cuts + rng.normal(0, 2, len(cuts))  # 600 前不会到 200
        result = build_full_lifecycle_prediction(cuts, raw)
        rul = estimate_remaining_life(result, 100)
        self.assertIsNone(rul["stop_cut"])
        self.assertEqual(rul["remaining_cuts"], 0)
        self.assertEqual(rul["interval"], (None, None))


if __name__ == "__main__":
    unittest.main()
