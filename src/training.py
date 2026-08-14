from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.phm2010 import FEATURE_COLUMNS, dataset_summary, load_phm2010_features, wear_stage


RANDOM_SEED = 42


def make_model(name: str):
    if name == "gradient_boosting":
        return GradientBoostingRegressor(
            random_state=RANDOM_SEED,
            n_estimators=250,
            learning_rate=0.035,
            max_depth=2,
            loss="huber",
        )
    if name == "random_forest":
        return RandomForestRegressor(
            random_state=RANDOM_SEED,
            n_estimators=350,
            min_samples_leaf=3,
            max_features=0.8,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model: {name}")


def regression_metrics(y_true, y_pred) -> dict:
    return {
        "mae_um": float(mean_absolute_error(y_true, y_pred)),
        "rmse_um": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": float(r2_score(y_true, y_pred)),
        "stage_accuracy": float(
            np.mean([wear_stage(a) == wear_stage(b) for a, b in zip(y_true, y_pred)])
        ),
    }


def leave_one_cutter_out(df: pd.DataFrame, model_name: str) -> tuple[pd.DataFrame, dict]:
    rows = []
    fold_metrics = {}
    for cutter in sorted(df["cutter"].unique()):
        train = df[df["cutter"] != cutter]
        test = df[df["cutter"] == cutter]
        model = make_model(model_name)
        model.fit(train[FEATURE_COLUMNS], train["max_wear"])
        prediction = model.predict(test[FEATURE_COLUMNS])
        fold_metrics[cutter] = regression_metrics(test["max_wear"], prediction)
        fold = test[["cutter", "cut", "max_wear"]].copy()
        fold["prediction_um"] = prediction
        fold["actual_stage"] = fold["max_wear"].map(wear_stage)
        fold["predicted_stage"] = fold["prediction_um"].map(wear_stage)
        fold["model"] = model_name
        rows.append(fold)
    predictions = pd.concat(rows, ignore_index=True)
    overall = regression_metrics(predictions["max_wear"], predictions["prediction_um"])
    return predictions, {"overall": overall, "folds": fold_metrics}


def train_and_save(data_path: str | Path, model_dir: str | Path, report_dir: str | Path) -> dict:
    df = load_phm2010_features(data_path)
    model_dir = Path(model_dir)
    report_dir = Path(report_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    candidates = {}
    prediction_frames = []
    for name in ("gradient_boosting", "random_forest"):
        predictions, metrics = leave_one_cutter_out(df, name)
        candidates[name] = metrics
        prediction_frames.append(predictions)

    best_name = min(candidates, key=lambda name: candidates[name]["overall"]["mae_um"])
    final_model = make_model(best_name)
    final_model.fit(df[FEATURE_COLUMNS], df["max_wear"])
    artifact = {
        "model": final_model,
        "model_name": best_name,
        "feature_columns": FEATURE_COLUMNS,
        "wear_unit": "um",
        "stage_thresholds_um": [100.0, 200.0],
        "random_seed": RANDOM_SEED,
        "training_summary": dataset_summary(df),
        "validation_metrics": candidates[best_name],
    }
    model_path = model_dir / "phm2010_wear_regressor.joblib"
    joblib.dump(artifact, model_path)

    all_predictions = pd.concat(prediction_frames, ignore_index=True)
    all_predictions.to_csv(report_dir / "phm2010_loco_predictions.csv", index=False)
    metrics = {
        "dataset": dataset_summary(df),
        "validation": candidates,
        "selected_model": best_name,
        "model_path": str(model_path),
        "validation_protocol": "Leave-one-cutter-out cross-validation; cut is metadata, not a model feature.",
    }
    (report_dir / "phm2010_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metrics
