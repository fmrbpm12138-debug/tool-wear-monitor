from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import load_multisensor_csv
from src.model import load_model_artifact, predict_phm2010
from src.phm2010 import FEATURE_COLUMNS
from src.phm2010_features import (
    FEATURE_COLUMNS_27DIM,
    extract_features_27dim,
    extract_phm2010_features,
    resolve_channels,
)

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
        # 真模型推理：27 维主口径提取 + 已训练 GBDT（12 维提取器仅作历史兼容保留）
        demo = load_multisensor_csv(ROOT / "data" / "demo_multisensor.csv")
        window = demo.iloc[:2000]
        features, warnings = extract_features_27dim(window)
        self.assertEqual(warnings, [])  # demo 含 force_x/vib_x/ae
        artifact = load_model_artifact(ROOT / "models" / "phm2010_wear_regressor.joblib")
        result = predict_phm2010(features, artifact)
        self.assertGreater(result["wear_um"], 0.0)
        self.assertIn(result["wear_stage"], {"初期磨损", "正常磨损", "急剧磨损"})

    def test_27dim_extractor_matches_model_input(self):
        # 主口径 27 维提取：与 artifact feature_columns 完全一致
        demo = load_multisensor_csv(ROOT / "data" / "demo_multisensor.csv")
        window = demo.iloc[:2000]
        features, warnings = extract_features_27dim(window)
        self.assertEqual(list(features.columns), FEATURE_COLUMNS_27DIM)
        self.assertEqual(warnings, [])
        artifact = load_model_artifact(ROOT / "models" / "phm2010_wear_regressor.joblib")
        self.assertEqual(artifact["feature_columns"], FEATURE_COLUMNS_27DIM)
        result = predict_phm2010(features, artifact)
        self.assertTrue(np.isfinite(result["wear_um"]))

    def test_27dim_three_channel_fallback(self):
        win = _synthetic_window().drop(columns=["force_x", "force_y", "vib_x", "vib_y"])
        features, warnings = extract_features_27dim(win)
        self.assertEqual(list(features.columns), FEATURE_COLUMNS_27DIM)
        self.assertGreaterEqual(len(warnings), 2)
        self.assertTrue(np.isfinite(features.to_numpy(dtype=float)).all())


if __name__ == "__main__":
    unittest.main()
