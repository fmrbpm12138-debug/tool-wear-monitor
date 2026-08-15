from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import load_multisensor_csv
from src.model import load_model_artifact, predict_phm2010
from src.phm2010 import FEATURE_COLUMNS
from src.phm2010_features import extract_phm2010_features, resolve_channels

ROOT = Path(__file__).resolve().parents[1]


def _synthetic_window(n=2000, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 2000.0
    return pd.DataFrame({
        "timestamp": t,
        "force": 120 + 8 * rng.normal(size=n),
        "force_x": 100 + 8 * rng.normal(size=n),
        "force_y": 80 + 6 * rng.normal(size=n),
        "vibration": 0.4 + 0.1 * rng.normal(size=n),
        "vib_x": 0.35 + 0.1 * rng.normal(size=n),
        "vib_y": 0.30 + 0.08 * rng.normal(size=n),
        "ae": 0.1 + 0.05 * rng.normal(size=n),
    })


class PHM2010FeatureExtractionTests(unittest.TestCase):
    def test_feature_names_match_model_input(self):
        features, warnings = extract_phm2010_features(_synthetic_window())
        self.assertEqual(list(features.columns), list(FEATURE_COLUMNS))
        self.assertEqual(warnings, [])
        self.assertEqual(features.shape, (1, 12))

    def test_four_channel_extraction_is_deterministic_and_finite(self):
        win = _synthetic_window()
        f1, _ = extract_phm2010_features(win)
        f2, _ = extract_phm2010_features(win)
        pd.testing.assert_frame_equal(f1, f2)
        self.assertTrue(np.isfinite(f1.to_numpy(dtype=float)).all())

    def test_three_channel_fallback_reports_warnings(self):
        win = _synthetic_window().drop(columns=["force_x", "force_y", "vib_x", "vib_y"])
        channel_map, warnings = resolve_channels(win)
        self.assertEqual(channel_map["force_x"], "force")
        self.assertEqual(channel_map["vib_y"], "vibration")
        self.assertGreaterEqual(len(warnings), 2)
        features, _ = extract_phm2010_features(win)
        self.assertEqual(list(features.columns), list(FEATURE_COLUMNS))
        self.assertTrue(np.isfinite(features.to_numpy(dtype=float)).all())

    def test_empty_window_rejected(self):
        with self.assertRaises(ValueError):
            extract_phm2010_features(pd.DataFrame(columns=["force_x", "force_y"]))

    def test_real_model_scores_demo_window(self):
        demo = load_multisensor_csv(ROOT / "data" / "demo_multisensor.csv")
        window = demo.iloc[:2000]
        features, warnings = extract_phm2010_features(window)
        artifact = load_model_artifact(ROOT / "models" / "phm2010_wear_regressor.joblib")
        result = predict_phm2010(features, artifact)
        self.assertGreater(result["wear_um"], 0.0)
        self.assertIn(result["wear_stage"], {"初期磨损", "正常磨损", "急剧磨损"})
        self.assertEqual(warnings, [])  # demo 现在带 4 通道


if __name__ == "__main__":
    unittest.main()
