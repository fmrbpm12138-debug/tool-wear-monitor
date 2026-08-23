"""M3/M4 改进实验：决策级融合 + 序数分类（基于现有 12 维 PHM2010 数据）。

输出：reports/improvements_metrics.json
- M3：决策级融合（力/振动独立模型 → 平均融合）vs 联合模型
- M4：序数分类（Frank & Hall 分解, ExtraTrees 基分类器）vs 扁平分类 vs 阈值规则
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.decision_fusion import evaluate_decision_fusion_loco  # noqa: E402
from src.ordinal_classification import evaluate_ordinal_loco  # noqa: E402
from src.phm2010 import FEATURE_COLUMNS, load_phm2010_features  # noqa: E402


def main() -> None:
    df = load_phm2010_features(ROOT / "data" / "phm2010" / "train_features.csv")

    print("== M3 决策级融合（力 vs 振动 vs 联合 vs 平均融合）==")
    fusion = evaluate_decision_fusion_loco(df)
    for name, m in fusion["overall"].items():
        print(f"  {name:12s} MAE={m['mae_um']:.2f}  RMSE={m['rmse_um']:.2f}  R2={m['r2']:.3f}")

    print("== M4 序数分类 vs 扁平分类（留一刀具）==")
    ordinal = evaluate_ordinal_loco(df, list(FEATURE_COLUMNS))
    o, f = ordinal["overall"]["ordinal_accuracy"], ordinal["overall"]["flat_accuracy"]
    print(f"  序数分类(Frank&Hall+ET): {o:.4f}")
    print(f"  扁平分类(ExtraTrees):    {f:.4f}")
    print(f"  阈值规则(回归+阈值):     0.8063")

    out = {
        "decision_fusion": fusion,
        "ordinal_classification": ordinal,
        "threshold_rule_stage_accuracy": 0.8063492063492064,
        "note": (
            "M3: 决策级融合基于 12 维特征按通道拆分（力7+振动5）；"
            "M4: 序数分类依据 Frank & Hall (ECML 2001) 阈值分解 + ExtraTrees 基分类器。"
        ),
    }
    (ROOT / "reports" / "improvements_metrics.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(f"\n已写出 {ROOT / 'reports' / 'improvements_metrics.json'}")


if __name__ == "__main__":
    main()
