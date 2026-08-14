from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import load_multisensor_csv, summarize_data
from src.feature_extraction import extract_basic_features
from src.fusion import feature_concatenation
from src.preprocessing import lowpass_filter, slice_window, zscore_normalize


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.project_root = Path(__file__).resolve().parents[1]
        cls.demo = load_multisensor_csv(cls.project_root / "data" / "demo_multisensor.csv")

    def test_demo_metadata(self):
        info = summarize_data(self.demo)
        self.assertEqual(info["rows"], 16000)
        self.assertAlmostEqual(info["sample_rate_hz"], 2000.0, places=3)

    def test_window_preprocess_features_and_fusion(self):
        window = slice_window(self.demo, 0.0, 1.0)
        filtered = lowpass_filter(window, sample_rate_hz=2000.0, cutoff_hz=300.0)
        normalized = zscore_normalize(filtered)
        frames = [extract_basic_features(normalized, columns=[col]) for col in ("force", "vibration", "ae")]
        fused = feature_concatenation(*frames)
        self.assertEqual(len(window), 2001)
        self.assertEqual(fused.shape, (1, 27))
        self.assertTrue(np.isfinite(fused.to_numpy()).all())

    def test_invalid_csv_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "bad.csv"
            pd.DataFrame({"timestamp": [0, 1], "force": [1, 2]}).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Missing required columns"):
                load_multisensor_csv(path)

    def test_empty_window_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "No samples"):
            slice_window(self.demo, 20.0, 21.0)


if __name__ == "__main__":
    unittest.main()
