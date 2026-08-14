from __future__ import annotations

import pandas as pd


def feature_concatenation(*feature_frames: pd.DataFrame) -> pd.DataFrame:
    """Baseline feature-level fusion by concatenation.

    This is deliberately simple and serves as the comparison baseline for later
    adaptive/cross-modal fusion research.
    """
    if not feature_frames:
        raise ValueError("At least one feature frame is required")
    if any(len(f) != len(feature_frames[0]) for f in feature_frames):
        raise ValueError("All feature frames must have the same row count")
    return pd.concat([f.reset_index(drop=True) for f in feature_frames], axis=1)
