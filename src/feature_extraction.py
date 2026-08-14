from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

SIGNAL_COLUMNS = ["force", "vibration", "ae"]


def extract_basic_features(df: pd.DataFrame, columns=SIGNAL_COLUMNS) -> pd.DataFrame:
    """Extract a compact time-domain and frequency-domain feature set."""
    features = {}
    for col in columns:
        x = df[col].to_numpy(dtype=float)
        if len(x) == 0:
            raise ValueError("Cannot extract features from an empty window")
        features[f"{col}_mean"] = float(np.mean(x))
        features[f"{col}_std"] = float(np.std(x))
        features[f"{col}_rms"] = float(np.sqrt(np.mean(x ** 2)))
        features[f"{col}_peak"] = float(np.max(np.abs(x)))
        features[f"{col}_ptp"] = float(np.ptp(x))
        x_std = float(np.std(x))
        features[f"{col}_skew"] = float(skew(x, bias=False)) if len(x) > 2 and x_std > 0 else 0.0
        features[f"{col}_kurtosis"] = (
            float(kurtosis(x, fisher=False, bias=False)) if len(x) > 3 and x_std > 0 else 0.0
        )
        centered = x - np.mean(x)
        spectrum = np.abs(np.fft.rfft(centered))
        freqs = np.fft.rfftfreq(len(x), d=_sample_interval(df))
        if len(spectrum) > 1:
            spectrum[0] = 0.0
            features[f"{col}_dominant_freq_hz"] = float(freqs[np.argmax(spectrum)])
            features[f"{col}_spectral_energy"] = float(np.mean(spectrum ** 2))
        else:
            features[f"{col}_dominant_freq_hz"] = 0.0
            features[f"{col}_spectral_energy"] = 0.0
    return pd.DataFrame([features])


def _sample_interval(df: pd.DataFrame) -> float:
    if "timestamp" not in df or len(df) < 2:
        return 1.0
    dt = float(np.median(np.diff(df["timestamp"].to_numpy(dtype=float))))
    return dt if dt > 0 else 1.0
