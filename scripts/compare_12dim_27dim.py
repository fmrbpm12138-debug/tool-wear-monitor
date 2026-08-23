"""27 维主口径 vs 12 维口径对比实验。

用同一套留一刀具验证协议分别训练 12 维（原 train_features.csv）与
27 维（train_features_27dim.csv）模型，输出对比指标到 reports/compare_12dim_27dim.json，
并在控制台打印结论。不改变任何已部署模型（对比用临时模型）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.phm2010 import FEATURE_COLUMNS, load_feature_dataset, load_phm2010_features  # noqa: E402
from src.training import leave_one_cutter_out, make_model  # noqa: E402

FEATURE_COLUMNS_27DIM = [
    f"{channel}_{stat}"
    for channel in ("force", "vibration", "ae")
    for stat in ("mean", "std", "rms", "peak", "ptp", "skew", "kurtosis",
                 "dominant_freq_hz", "spectral_energy")
]


def main() -> None:
    df12 = load_phm2010_features(ROOT / "data" / "phm2010" / "train_features.csv")
    df27 = load_feature_dataset(
        ROOT / "data" / "phm2010" / "train_features_27dim.csv", FEATURE_COLUMNS_27DIM,
    )
    print(f"12维数据集：{df12.shape}；27维数据集：{df27.shape}")

    results = {}
    for name, df, cols in (
        ("12dim", df12, list(FEATURE_COLUMNS)),
        ("27dim", df27, FEATURE_COLUMNS_27DIM),
    ):
        _, metrics = leave_one_cutter_out(df, "gradient_boosting", cols)
        results[name] = metrics["overall"]
        print(
            f"{name}: MAE={metrics['overall']['mae_um']:.2f}  "
            f"RMSE={metrics['overall']['rmse_um']:.2f}  "
            f"R2={metrics['overall']['r2']:.3f}  阶段准确率={metrics['overall']['stage_accuracy']:.4f}"
        )
        for cutter, fold in metrics["folds"].items():
            print(f"    {cutter}: MAE={fold['mae_um']:.2f} 阶段准确率={fold['stage_accuracy']:.3f}")

    out = ROOT / "reports" / "compare_12dim_27dim.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写出 {out}")


if __name__ == "__main__":
    main()
