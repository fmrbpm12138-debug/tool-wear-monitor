from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from src.model import load_model_artifact, predict_phm2010
from src.phm2010 import (
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    FIELD_LABELS,
    build_wear_projection,
    load_feature_dataset,
    load_phm2010_features,
)
from src.phm2010_features import FEATURE_COLUMNS_27DIM


class PHM2010AITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        cls.data = load_feature_dataset(
            cls.root / "data" / "phm2010" / "train_features_27dim.csv",
            FEATURE_COLUMNS_27DIM,
        )
        cls.artifact = load_model_artifact(cls.root / "models" / "phm2010_wear_regressor.joblib")
        cls.metrics = json.loads((cls.root / "reports" / "phm2010_metrics.json").read_text(encoding="utf-8"))

    def test_real_dataset_shape_and_groups(self):
        self.assertEqual(self.data.shape[0], 945)
        self.assertEqual(self.data["cutter"].value_counts().to_dict(), {"c1": 315, "c4": 315, "c6": 315})
        self.assertEqual(len(FEATURE_COLUMNS_27DIM), 27)
        self.assertTrue(np.isfinite(self.data[FEATURE_COLUMNS_27DIM].to_numpy()).all())

    def test_artifact_and_prediction(self):
        # 主口径已切换为自算 27 维特征
        self.assertEqual(self.artifact["feature_columns"], FEATURE_COLUMNS_27DIM)
        self.assertEqual(self.artifact["feature_set"], "27dim")
        result = predict_phm2010(self.data.iloc[[0]], self.artifact)
        self.assertTrue(np.isfinite(result["wear_um"]))
        self.assertIn(result["wear_stage"], {"初期磨损", "正常磨损", "急剧磨损"})

    def test_stage_classifier_and_config_in_artifact(self):
        self.assertIn("stage_classifier", self.artifact)
        self.assertIn("stage_method", self.artifact)
        self.assertIn("experiment_config", self.artifact)
        self.assertIn("stage_accuracy", self.artifact)
        # 当前部署方式为阈值规则（分类器未超越阈值规则）
        self.assertEqual(self.artifact["stage_method"], "threshold")
        self.assertGreater(
            self.artifact["stage_accuracy"]["threshold_rule"],
            self.artifact["stage_accuracy"]["classifier"],
        )
        self.assertEqual(
            self.artifact["experiment_config"]["features"], FEATURE_COLUMNS_27DIM,
        )
        self.assertEqual(self.artifact["experiment_config"]["random_seed"], 42)

    def test_stage_classifier_metrics_persisted(self):
        self.assertIn("stage_classifier_validation", self.metrics)
        self.assertIn("overall", self.metrics["stage_classifier_validation"])
        self.assertIn("accuracy", self.metrics["stage_classifier_validation"]["overall"])
        self.assertIn("experiment_config", self.metrics)

    def test_all_display_fields_have_chinese_labels(self):
        self.assertEqual(set(FEATURE_LABELS), set(FEATURE_COLUMNS))
        self.assertEqual(FIELD_LABELS["cutter"], "刀具编号")
        self.assertEqual(FIELD_LABELS["cut"], "切削次数")
        self.assertEqual(FIELD_LABELS["max_wear"], "真实最大磨损（μm）")

    def test_cross_cutter_validation_quality(self):
        selected = self.metrics["selected_model"]
        overall = self.metrics["validation"][selected]["overall"]
        self.assertLess(overall["mae_um"], 20.0)
        self.assertGreater(overall["r2"], 0.70)
        self.assertGreater(overall["stage_accuracy"], 0.75)

    def test_projection_reaches_rapid_wear_for_c1(self):
        c1 = self.data[self.data["cutter"] == "c1"]
        projection, info = build_wear_projection(c1)
        self.assertEqual(int(projection["cut"].max()), 600)
        self.assertGreater(float(projection["projected_wear_um"].iloc[-1]), 200.0)
        self.assertGreater(info["threshold_cut"], 315)
        self.assertLessEqual(info["threshold_cut"], 600)


if __name__ == "__main__":
    unittest.main()
