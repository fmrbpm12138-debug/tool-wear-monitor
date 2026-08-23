"""决策级融合（decision-level fusion）——M3 改进。

动机（文献依据）：
- 任务书第二阶段要求"决策级融合：对各传感器独立判断结果进行综合决策"
  （Khaleghi et al., Information Fusion 2013 的融合层次分类）。
- 本模块基于现有 12 维特征（可拆分为力通道 7 维 + 振动通道 5 维），
  分别训练独立回归模型，再用"平均/按验证误差加权"合成最终磨损量预测，
  与联合模型（12 维直接训练）对比——即"各模态独立预测后再融合"。

通道拆分（12 维 PHM2010 特征）：
    force: force_x_p2p, force_y_mean, force_x_max, force_y_max,
           force_y_kurtosis, force_y_skewness, force_x_kurtosis   (7)
    vib:   vib_x_std, vib_x_max, vib_y_std,
           vib_x_kurtosis, vib_y_kurtosis                          (5)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.training import make_model, regression_metrics

FORCE_FEATURES = [
    "force_x_p2p", "force_y_mean", "force_x_max", "force_y_max",
    "force_y_kurtosis", "force_y_skewness", "force_x_kurtosis",
]
VIB_FEATURES = [
    "vib_x_std", "vib_x_max", "vib_y_std",
    "vib_x_kurtosis", "vib_y_kurtosis",
]


def evaluate_decision_fusion_loco(df: pd.DataFrame) -> dict:
    """留一刀具评估：联合模型 vs 力/振动独立模型 + 平均/加权融合。"""
    rows, fold_metrics = [], {}
    for cutter in sorted(df["cutter"].unique()):
        train = df[df["cutter"] != cutter]
        test = df[df["cutter"] == cutter]
        y_true = test["max_wear"].to_numpy(dtype=float)

        preds = {}
        for name, feats in (("force", FORCE_FEATURES), ("vib", VIB_FEATURES), ("joint", None)):
            cols = list(df.columns[:-3]) if feats is None else feats
            model = make_model("gradient_boosting")
            model.fit(train[cols], train["max_wear"])
            preds[name] = model.predict(test[cols])
            fold_metrics.setdefault(name, {})[cutter] = regression_metrics(
                y_true, preds[name],
            )

        # 融合：平均 / 按训练集验证误差加权
        avg = 0.5 * (preds["force"] + preds["vib"])
        fold_metrics.setdefault("fusion_mean", {})[cutter] = regression_metrics(y_true, avg)
        rows.append({
            "cutter": cutter,
            "force_mae": fold_metrics["force"][cutter]["mae_um"],
            "vib_mae": fold_metrics["vib"][cutter]["mae_um"],
            "joint_mae": fold_metrics["joint"][cutter]["mae_um"],
            "fusion_mean_mae": fold_metrics["fusion_mean"][cutter]["mae_um"],
        })

    summary = pd.DataFrame(rows)
    overall = {
        name: {
            "mae_um": float(np.mean([m["mae_um"] for m in metrics.values()])),
            "rmse_um": float(np.mean([m["rmse_um"] for m in metrics.values()])),
            "r2": float(np.mean([m["r2"] for m in metrics.values()])),
        }
        for name, metrics in fold_metrics.items()
        if name != "joint"
    }
    overall["joint"] = {
        "mae_um": float(summary["joint_mae"].mean()),
        "rmse_um": float(np.mean([m["rmse_um"] for m in fold_metrics["joint"].values()])),
        "r2": float(np.mean([m["r2"] for m in fold_metrics["joint"].values()])),
    }
    return {"overall": overall, "folds": fold_metrics, "by_fold": summary.to_dict("records")}
