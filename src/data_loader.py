from __future__ import annotations

from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = {"timestamp", "force", "vibration", "ae"}


def load_multisensor_csv(path: str | Path) -> pd.DataFrame:
    """Load one synchronized multisensor CSV.

    Expected columns: timestamp, force, vibration, ae.
    Optional columns such as vb and wear_stage are preserved.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("CSV contains no data rows")
    df = df.copy()
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    if df["timestamp"].isna().any():
        raise ValueError("timestamp must contain numeric seconds")
    for col in REQUIRED_COLUMNS - {"timestamp"}:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().all():
            raise ValueError(f"Signal column '{col}' contains no numeric values")
    df = df.dropna(subset=list(REQUIRED_COLUMNS)).sort_values("timestamp")
    df = df.drop_duplicates("timestamp").reset_index(drop=True)
    if len(df) < 2:
        raise ValueError("At least two valid timestamped rows are required")
    if (df["timestamp"].diff().dropna() <= 0).any():
        raise ValueError("timestamp must be strictly increasing after deduplication")
    return df


def summarize_data(df: pd.DataFrame) -> dict:
    """Return lightweight metadata used by the UI."""
    if len(df) < 2:
        sample_rate = None
    else:
        dt = df["timestamp"].diff().dropna().median()
        sample_rate = None if dt <= 0 else 1.0 / dt

    return {
        "rows": len(df),
        "duration_s": float(df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]) if len(df) else 0.0,
        "sample_rate_hz": float(sample_rate) if sample_rate is not None else None,
        "columns": list(df.columns),
    }
