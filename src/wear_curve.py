from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning, curve_fit
from sklearn.isotonic import IsotonicRegression


MODEL_LABELS = {
    "linear": "线性退化",
    "quadratic": "二次加速退化",
    "exponential": "指数加速退化",
}
MODEL_COMPLEXITY = ("linear", "quadratic", "exponential")


@dataclass(frozen=True)
class WearCurveResult:
    observed: pd.DataFrame
    future: pd.DataFrame
    full: pd.DataFrame
    selected_model: str
    selected_model_label: str
    validation_mae_um: float
    validation_rmse_um: float
    candidate_metrics: dict[str, dict[str, float | bool]]
    threshold_cut: int | None
    threshold_cuts_by_model: dict[str, int | None] = None
    predicted_wear_at_600_um: float = float("nan")


def _linear(h, intercept, slope):
    return intercept + slope * h


def _quadratic(h, intercept, slope, acceleration):
    return intercept + slope * h + acceleration * h ** 2


def _exponential(h, intercept, scale, rate):
    return intercept + scale * np.expm1(rate * h)


def _fit_candidate(model_name: str, cuts: np.ndarray, wear: np.ndarray) -> tuple[np.ndarray, float]:
    origin = float(cuts[0])
    h = cuts - origin
    intercept_guess = float(wear[0])
    slope_guess = max(float((wear[-1] - wear[0]) / max(h[-1], 1.0)), 1e-5)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        if model_name == "linear":
            params, _ = curve_fit(
                _linear, h, wear,
                p0=[intercept_guess, slope_guess],
                bounds=([0.0, 0.0], [2000.0, 5.0]),
                maxfev=20000,
            )
        elif model_name == "quadratic":
            params, _ = curve_fit(
                _quadratic, h, wear,
                p0=[intercept_guess, slope_guess, 1e-5],
                bounds=([0.0, 0.0, 0.0], [2000.0, 5.0, 0.01]),
                maxfev=30000,
            )
        elif model_name == "exponential":
            params, _ = curve_fit(
                _exponential, h, wear,
                p0=[intercept_guess, max(float(wear[-1] - wear[0]), 1.0), 0.005],
                bounds=([0.0, 0.0, 1e-6], [2000.0, 1000.0, 0.02]),
                maxfev=50000,
            )
        else:
            raise ValueError(f"Unknown degradation model: {model_name}")
    return params, origin


def _predict_candidate(
    model_name: str, params: np.ndarray, origin: float, cuts: np.ndarray,
) -> np.ndarray:
    h = cuts - origin
    if model_name == "linear":
        return _linear(h, *params)
    if model_name == "quadratic":
        return _quadratic(h, *params)
    return _exponential(h, *params)


def _extend_from_endpoint(
    model_name: str,
    params: np.ndarray,
    origin: float,
    last_cut: int,
    last_wear: float,
    future_cuts: np.ndarray,
) -> np.ndarray:
    delta = future_cuts - last_cut
    elapsed = last_cut - origin
    if model_name == "linear":
        slope = float(params[1])
        extension = last_wear + slope * delta
    elif model_name == "quadratic":
        slope_at_end = float(params[1] + 2.0 * params[2] * elapsed)
        extension = last_wear + slope_at_end * delta + params[2] * delta ** 2
    else:
        scale_at_end = float(params[1] * np.exp(params[2] * elapsed))
        extension = last_wear + scale_at_end * np.expm1(params[2] * delta)
    return np.maximum.accumulate(extension)


def _monotonic_prediction(cuts: np.ndarray, raw_prediction: np.ndarray) -> np.ndarray:
    robust = pd.Series(raw_prediction).rolling(
        window=9, center=True, min_periods=1,
    ).median().to_numpy(dtype=float)
    isotonic = IsotonicRegression(increasing=True, out_of_bounds="clip")
    return isotonic.fit_transform(cuts, robust)


def _fit_final_robust(
    model_name: str, cuts: np.ndarray, wear: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Fit the selected model with graceful degradation.

    Falls back to a monotone linear least-squares fit, and finally to a
    constant extension, so a single failed ``curve_fit`` never breaks the
    lifecycle chart (requirement: handle model-fit failure by degradation).
    """
    try:
        return _fit_candidate(model_name, cuts, wear)
    except (RuntimeError, ValueError, FloatingPointError):
        try:
            origin = float(cuts[0])
            h = cuts - origin
            slope, intercept = np.polyfit(h, wear, 1)
            return np.array([float(intercept), max(float(slope), 0.0)]), origin
        except (ValueError, FloatingPointError):
            return np.array([float(wear[-1]), 0.0]), float(cuts[0])


def build_full_lifecycle_prediction(
    cuts,
    raw_prediction_um,
    *,
    last_observed_cut: int = 315,
    max_cut: int = 600,
    rapid_wear_threshold_um: float = 200.0,
) -> WearCurveResult:
    cuts = np.asarray(cuts, dtype=float)
    raw_prediction = np.asarray(raw_prediction_um, dtype=float)
    if cuts.ndim != 1 or raw_prediction.ndim != 1 or len(cuts) != len(raw_prediction):
        raise ValueError("cuts and raw_prediction_um must be equally sized 1-D arrays")
    if len(cuts) < 60 or not np.isfinite(raw_prediction).all():
        raise ValueError("at least 60 finite prediction samples are required")
    if int(cuts[-1]) != last_observed_cut:
        raise ValueError("prediction history must end at last_observed_cut")

    monotonic = _monotonic_prediction(cuts, raw_prediction)
    tail_size = min(120, max(60, len(cuts) // 3))
    validation_size = max(20, tail_size // 5)
    tail_cuts = cuts[-tail_size:]
    tail_wear = monotonic[-tail_size:]
    train_cuts = tail_cuts[:-validation_size]
    train_wear = tail_wear[:-validation_size]
    validation_cuts = tail_cuts[-validation_size:]
    validation_wear = tail_wear[-validation_size:]

    candidate_metrics: dict[str, dict[str, float | bool]] = {}
    fitted_on_training: dict[str, tuple[np.ndarray, float]] = {}
    plausible_limit = max(1000.0, float(monotonic[-1]) * 5.0)
    future_for_check = np.arange(last_observed_cut + 1, max_cut + 1, dtype=float)

    for model_name in MODEL_COMPLEXITY:
        try:
            params, origin = _fit_candidate(model_name, train_cuts, train_wear)
            validation_prediction = _predict_candidate(
                model_name, params, origin, validation_cuts,
            )
            mae = float(np.mean(np.abs(validation_prediction - validation_wear)))
            rmse = float(np.sqrt(np.mean((validation_prediction - validation_wear) ** 2)))
            # BIC（贝叶斯信息准则）：n·ln(RSS/n) + k·ln(n)，用于模型选择诊断
            # （Nguyen et al., RESS 2018；AIC/BIC 同源思想）
            residuals = train_wear - _predict_candidate(model_name, params, origin, train_cuts)
            n, k = len(train_cuts), len(params)
            rss = float(np.sum(residuals ** 2))
            bic = float(n * np.log(max(rss, 1e-12) / n) + k * np.log(n))
            preliminary_extension = _extend_from_endpoint(
                model_name, params, origin, last_observed_cut,
                float(monotonic[-1]), future_for_check,
            )
            plausible = bool(
                np.isfinite(preliminary_extension).all()
                and preliminary_extension[-1] <= plausible_limit
                and np.all(np.diff(preliminary_extension) >= -1e-9)
            )
            fitted_on_training[model_name] = (params, origin)
        except (RuntimeError, ValueError, FloatingPointError):
            mae, rmse, plausible = float("inf"), float("inf"), False
            bic = float("inf")
        candidate_metrics[model_name] = {
            "mae_um": mae,
            "rmse_um": rmse,
            "bic": bic,
            "plausible": plausible,
        }

    plausible_models = [
        name for name in MODEL_COMPLEXITY
        if candidate_metrics[name]["plausible"]
    ]
    if not plausible_models:
        plausible_models = ["linear"]
    best_mae = min(float(candidate_metrics[name]["mae_um"]) for name in plausible_models)
    tolerance = best_mae * 1.05 + 1e-9
    selected_model = next(
        name for name in MODEL_COMPLEXITY
        if name in plausible_models
        and float(candidate_metrics[name]["mae_um"]) <= tolerance
    )

    final_params, final_origin = _fit_final_robust(selected_model, tail_cuts, tail_wear)
    future_cuts = np.arange(last_observed_cut + 1, max_cut + 1, dtype=float)
    future_prediction = _extend_from_endpoint(
        selected_model, final_params, final_origin, last_observed_cut,
        float(monotonic[-1]), future_cuts,
    )
    if not np.isfinite(future_prediction).all():
        # Degradation: never let numeric overflow poison the future curve.
        future_prediction = np.full(len(future_cuts), float(monotonic[-1]))
    future_prediction = np.maximum.accumulate(future_prediction)
    observed = pd.DataFrame({
        "cut": cuts.astype(int),
        "prediction_um": monotonic,
    })
    future = pd.DataFrame({
        "cut": future_cuts.astype(int),
        "prediction_um": future_prediction,
    })
    full = pd.concat([observed, future], ignore_index=True)
    threshold_rows = full[full["prediction_um"] >= rapid_wear_threshold_um]
    threshold_cut = int(threshold_rows["cut"].iloc[0]) if not threshold_rows.empty else None

    # 三候选模型的停用点（RUL 区间用）：各自在尾部数据上重拟合后外推取首次越阈刀次
    threshold_cuts_by_model: dict[str, int | None] = {}
    for model_name in MODEL_COMPLEXITY:
        try:
            params, origin = _fit_final_robust(model_name, tail_cuts, tail_wear)
            extension = _extend_from_endpoint(
                model_name, params, origin, last_observed_cut,
                float(monotonic[-1]), future_cuts,
            )
            if not np.isfinite(extension).all():
                extension = np.full(len(future_cuts), float(monotonic[-1]))
            extension = np.maximum.accumulate(extension)
            crossed = np.flatnonzero(extension >= rapid_wear_threshold_um)
            threshold_cuts_by_model[model_name] = (
                int(future_cuts[crossed[0]]) if crossed.size else None
            )
        except (RuntimeError, ValueError, FloatingPointError):
            threshold_cuts_by_model[model_name] = None

    selected_metrics = candidate_metrics[selected_model]
    return WearCurveResult(
        observed=observed,
        future=future,
        full=full,
        selected_model=selected_model,
        selected_model_label=MODEL_LABELS[selected_model],
        validation_mae_um=float(selected_metrics["mae_um"]),
        validation_rmse_um=float(selected_metrics["rmse_um"]),
        candidate_metrics=candidate_metrics,
        threshold_cut=threshold_cut,
        threshold_cuts_by_model=threshold_cuts_by_model,
        predicted_wear_at_600_um=float(full["prediction_um"].iloc[-1]),
    )
