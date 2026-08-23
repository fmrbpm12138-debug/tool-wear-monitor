from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training import train_and_save  # noqa: E402

# 27 维主口径特征列（力/振动/声发射 × 9 维）
FEATURE_COLUMNS_27DIM = [
    f"{channel}_{stat}"
    for channel in ("force", "vibration", "ae")
    for stat in ("mean", "std", "rms", "peak", "ptp", "skew", "kurtosis",
                 "dominant_freq_hz", "spectral_energy")
]


def main() -> None:
    use_27dim = "--27dim" in sys.argv
    if use_27dim:
        result = train_and_save(
            ROOT / "data" / "phm2010" / "train_features_27dim.csv",
            ROOT / "models",
            ROOT / "reports",
            feature_columns=FEATURE_COLUMNS_27DIM,
            feature_set="27dim",
        )
    else:
        result = train_and_save(
            ROOT / "data" / "phm2010" / "train_features.csv",
            ROOT / "models",
            ROOT / "reports",
            feature_columns=None,
            feature_set="12dim",
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
