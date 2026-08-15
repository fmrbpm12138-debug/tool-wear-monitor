from __future__ import annotations

import math
from pathlib import Path

import joblib
import pandas as pd

from src.phm2010 import wear_stage


def placeholder_prediction(feature_df: pd.DataFrame) -> dict:
    """Temporary deterministic placeholder for the synthetic CSV diagnostics tab.

    It is NOT a scientific model. It only proves that the software pipeline can
    pass features into a prediction component. Replace it with a trained baseline.
    """
    rms_cols = [c for c in feature_df.columns if c.endswith("_rms")]
    score = float(feature_df[rms_cols].mean(axis=1).iloc[0]) if rms_cols else 0.0
    vb = 0.08 + 0.035 * math.tanh(score)
    if vb < 0.10:
        stage = "初期磨损"
    elif vb < 0.20:
        stage = "正常磨损"
    else:
        stage = "急剧磨损"
    return {"wear_stage": stage, "vb_mm": round(vb, 4), "note": "占位输出，非科研模型"}


def load_model_artifact(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Trained model not found: {path}")
    artifact = joblib.load(path)
    required = {"model", "feature_columns", "model_name", "validation_metrics"}
    missing = required.difference(artifact)
    if missing:
        raise ValueError(f"Invalid model artifact, missing: {sorted(missing)}")
    return artifact


def predict_phm2010(feature_df: pd.DataFrame, artifact: dict) -> dict:
    columns = artifact["feature_columns"]
    missing = set(columns).difference(feature_df.columns)
    if missing:
        raise ValueError(f"Prediction input is missing features: {sorted(missing)}")
    wear_um = float(artifact["model"].predict(feature_df[columns])[0])
    # 磨损阶段：按训练期择优结果选择（默认阈值规则；分类器仅在超越阈值规则时启用）。
    # 同时返回分类器结果，供界面做"分类器 vs 阈值"对照展示。
    classifier_stage = None
    if "stage_classifier" in artifact:
        classifier_stage = str(artifact["stage_classifier"].predict(feature_df[columns])[0])
    if artifact.get("stage_method") == "classifier" and classifier_stage is not None:
        stage = classifier_stage
        stage_source = "classifier"
    else:
        stage = wear_stage(wear_um)
        stage_source = "threshold"
    return {
        "wear_um": wear_um,
        "vb_mm": wear_um / 1000.0,
        "wear_stage": stage,
        "stage_source": stage_source,
        "stage_classifier_prediction": classifier_stage,
        "model_name": artifact["model_name"],
    }
