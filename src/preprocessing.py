from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

SIGNAL_COLUMNS = ["force", "vibration", "ae"]


def zscore_normalize(df: pd.DataFrame, columns=SIGNAL_COLUMNS) -> pd.DataFrame:
    """Z-score normalize selected signal columns."""
    out = df.copy()
    for col in columns:
        x = out[col].to_numpy(dtype=float)
        std = np.std(x)
        out[col] = 0.0 if std == 0 else (x - np.mean(x)) / std
    return out


def lowpass_filter(df: pd.DataFrame, sample_rate_hz: float, cutoff_hz: float = 200.0,
                   order: int = 4, columns=SIGNAL_COLUMNS) -> pd.DataFrame:
    """Apply a Butterworth low-pass filter.

    Diagnostics note: cutoff is only a demo parameter. Real cutoff values must be selected
    from sensor bandwidth, sampling frequency, machining frequency content, and experiments.
    """
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive")
    nyquist = sample_rate_hz / 2.0
    if cutoff_hz >= nyquist:
        raise ValueError(f"cutoff_hz must be below Nyquist frequency ({nyquist:.2f} Hz)")

    b, a = butter(order, cutoff_hz / nyquist, btype="low")
    out = df.copy()
    for col in columns:
        x = out[col].to_numpy(dtype=float)
        if len(x) > max(len(a), len(b)) * 3:
            out[col] = filtfilt(b, a, x)
    return out


def slice_window(df: pd.DataFrame, start_s: float, end_s: float) -> pd.DataFrame:
    """Select a time window from synchronized data."""
    if end_s <= start_s:
        raise ValueError("end_s must be greater than start_s")
    out = df[(df["timestamp"] >= start_s) & (df["timestamp"] <= end_s)].reset_index(drop=True)
    if out.empty:
        raise ValueError(f"No samples in requested window [{start_s}, {end_s}] s")
    return out
