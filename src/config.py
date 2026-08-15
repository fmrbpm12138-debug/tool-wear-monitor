"""实验配置记录（可复现性）。

训练脚本会把该配置写入模型 artifact 与 ``reports/experiment_config.json``，
推理时据此校验特征列表与数据来源，保证实验结果可复现。
"""
from __future__ import annotations


def build_experiment_config(
    feature_columns: list[str],
    random_seed: int,
    thresholds_um: list[float],
) -> dict:
    """Build the reproducible experiment configuration dict."""
    return {
        "data": {
            "source": "PHM2010 CNC 铣削刀具磨损任务",
            "feature_file": "data/phm2010/train_features.csv",
            "sample_count": 945,
            "cutters": ["c1", "c4", "c6"],
            "cuts_per_cutter": 315,
        },
        "features": list(feature_columns),
        "random_seed": random_seed,
        "stage_thresholds_um": [float(v) for v in thresholds_um],
        "validation_protocol": "Leave-one-cutter-out cross-validation; "
                               "cut is metadata, not a model feature.",
        "regressor_models": ["gradient_boosting", "random_forest"],
        "stage_classifier": {
            "type": "ExtraTreesClassifier",
            "n_estimators": 300,
            "min_samples_leaf": 3,
        },
    }
