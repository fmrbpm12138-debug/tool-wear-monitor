from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "vib_x_std",
    "vib_x_max",
    "force_x_p2p",
    "force_y_mean",
    "force_x_max",
    "vib_y_std",
    "force_y_max",
    "vib_x_kurtosis",
    "vib_y_kurtosis",
    "force_y_kurtosis",
    "force_y_skewness",
    "force_x_kurtosis",
]
META_COLUMNS = ["cut", "cutter", "max_wear"]

FEATURE_LABELS = {
    "vib_x_std": "X向振动标准差",
    "vib_x_max": "X向振动最大值",
    "force_x_p2p": "X向切削力峰峰值",
    "force_y_mean": "Y向切削力均值",
    "force_x_max": "X向切削力最大值",
    "vib_y_std": "Y向振动标准差",
    "force_y_max": "Y向切削力最大值",
    "vib_x_kurtosis": "X向振动峭度",
    "vib_y_kurtosis": "Y向振动峭度",
    "force_y_kurtosis": "Y向切削力峭度",
    "force_y_skewness": "Y向切削力偏度",
    "force_x_kurtosis": "X向切削力峭度",
}

FIELD_LABELS = {
    "cutter": "刀具编号",
    "cut": "切削次数",
    "max_wear": "真实最大磨损（μm）",
    **FEATURE_LABELS,
}

RAPID_WEAR_THRESHOLD_UM = 200.0
MAX_PROJECTION_CUT = 600


def load_phm2010_features(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"PHM2010 feature file not found: {path}")
    df = pd.read_csv(path)
    required = set(FEATURE_COLUMNS + META_COLUMNS)
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"PHM2010 file is missing columns: {sorted(missing)}")
    df = df.copy()
    for col in FEATURE_COLUMNS + ["cut", "max_wear"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[FEATURE_COLUMNS + ["cut", "max_wear"]].isna().any().any():
        raise ValueError("PHM2010 file contains invalid numeric values")
    df["cutter"] = df["cutter"].astype(str)
    if df.duplicated(["cutter", "cut"]).any():
        raise ValueError("PHM2010 file contains duplicate cutter/cut rows")
    return df.sort_values(["cutter", "cut"]).reset_index(drop=True)


def load_feature_dataset(
    path: str | Path,
    feature_columns: list[str],
    meta_columns: tuple[str, ...] = META_COLUMNS,
) -> pd.DataFrame:
    """Generic loader for a feature dataset with arbitrary feature columns.

    Used by the 27-dim main pipeline (``train_features_27dim.csv``) while the
    12-dim legacy file keeps ``load_phm2010_features``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Feature file not found: {path}")
    df = pd.read_csv(path)
    required = set(feature_columns) | set(meta_columns)
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Feature file is missing columns: {sorted(missing)}")
    df = df.copy()
    for col in list(feature_columns) + ["cut", "max_wear"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[list(feature_columns) + ["cut", "max_wear"]].isna().any().any():
        raise ValueError("Feature file contains invalid numeric values")
    df["cutter"] = df["cutter"].astype(str)
    if df.duplicated(["cutter", "cut"]).any():
        raise ValueError("Feature file contains duplicate cutter/cut rows")
    return df.sort_values(["cutter", "cut"]).reset_index(drop=True)


def wear_stage(wear_um: float) -> str:
    if wear_um < 100.0:
        return "初期磨损"
    if wear_um < 200.0:
        return "正常磨损"
    return "急剧磨损"


def dataset_summary(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "cutters": sorted(df["cutter"].unique().tolist()),
        "cuts_per_cutter": df.groupby("cutter").size().astype(int).to_dict(),
        "wear_min_um": float(df["max_wear"].min()),
        "wear_max_um": float(df["max_wear"].max()),
        "feature_count": len(FEATURE_COLUMNS),
    }


def build_wear_projection(
    cutter_df: pd.DataFrame,
    max_cut: int = MAX_PROJECTION_CUT,
    tail_size: int = 80,
    threshold_um: float = RAPID_WEAR_THRESHOLD_UM,
) -> tuple[pd.DataFrame, dict]:
    """Extend the measured wear curve with a clearly marked late-life projection."""
    ordered = cutter_df.sort_values("cut").reset_index(drop=True)
    if ordered.empty:
        raise ValueError("Cannot project an empty cutter history")
    last_cut = int(ordered["cut"].iloc[-1])
    last_wear = float(ordered["max_wear"].iloc[-1])
    tail = ordered.tail(min(tail_size, len(ordered)))
    slope = float(np.polyfit(tail["cut"], tail["max_wear"], 1)[0])
    slope = max(slope, 0.0)

    future_cuts = np.arange(last_cut, int(max_cut) + 1, dtype=int)
    projected_wear = last_wear + slope * (future_cuts - last_cut)
    projection = pd.DataFrame({"cut": future_cuts, "projected_wear_um": projected_wear})

    crossed = ordered[ordered["max_wear"] >= threshold_um]
    if not crossed.empty:
        threshold_cut = int(crossed["cut"].iloc[0])
        threshold_source = "真实测量"
    elif slope > 0:
        threshold_cut = int(np.ceil(last_cut + (threshold_um - last_wear) / slope))
        threshold_source = "趋势外推"
    else:
        threshold_cut = None
        threshold_source = "未达到"
    if threshold_cut is not None and threshold_cut > max_cut:
        threshold_source = "超出显示范围"

    return projection, {
        "last_real_cut": last_cut,
        "last_real_wear_um": last_wear,
        "tail_size": int(len(tail)),
        "late_life_slope_um_per_cut": slope,
        "threshold_um": float(threshold_um),
        "threshold_cut": threshold_cut,
        "threshold_source": threshold_source,
    }
