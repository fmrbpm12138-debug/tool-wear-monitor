from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training import train_and_save


if __name__ == "__main__":
    result = train_and_save(
        ROOT / "data" / "phm2010" / "train_features.csv",
        ROOT / "models",
        ROOT / "reports",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
