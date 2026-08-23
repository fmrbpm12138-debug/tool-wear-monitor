"""特征口径对比：12 维（第三方） vs 18 维（自算力+振动） vs 27 维（自算含 AE）。

同一套留一刀具协议，输出 reports/compare_feature_sets.json。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.phm2010 import FEATURE_COLUMNS, load_feature_dataset, load_phm2010_features  # noqa: E402
from src.training import leave_one_cutter_out  # noqa: E402

FEATURE_COLUMNS_27DIM = [
    f"{channel}_{stat}"
    for channel in ("force", "vibration", "ae")
    for stat in ("mean", "std", "rms", "peak", "ptp", "skew", "kurtosis",
                 "dominant_freq_hz", "spectral_energy")
]
FEATURE_COLUMNS_18DIM = [c for c in FEATURE_COLUMNS_27DIM if not c.startswith("ae_")]


def main() -> None:
    df12 = load_phm2010_features(ROOT / "data" / "phm2010" / "train_features.csv")
    df27 = load_feature_dataset(
        ROOT / "data" / "phm2010" / "train_features_27dim.csv", FEATURE_COLUMNS_27DIM,
    )
    sets = [
        ("12dim", df12, list(FEATURE_COLUMNS)),
        ("18dim", df27, FEATURE_COLUMNS_18DIM),
        ("27dim", df27, FEATURE_COLUMNS_27DIM),
    ]
    results = {}
    for name, df, cols in sets:
        _, metrics = leave_one_cutter_out(df, "gradient_boosting", cols)
        results[name] = {
            "feature_count": len(cols),
            "overall": metrics["overall"],
            "folds": metrics["folds"],
        }
        o = metrics["overall"]
        print(f"{name}({len(cols)}维): MAE={o['mae_um']:.2f}  RMSE={o['rmse_um']:.2f}  "
              f"R2={o['r2']:.3f}  阶段准确率={o['stage_accuracy']:.4f}")
        for c, f in metrics["folds"].items():
            print(f"    {c}: MAE={f['mae_um']:.2f} 阶段准确率={f['stage_accuracy']:.3f}")

    out = ROOT / "reports" / "compare_feature_sets.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写出 {out}")


if __name__ == "__main__":
    main()
