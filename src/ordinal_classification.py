"""磨损阶段序数分类（ordinal classification）——M4 改进。

动机（文献依据）：
- 磨损阶段（初期<正常<急剧）是有序类别，普通多分类（如 ExtraTrees 73.1%）
  把它们当无序类别处理，丢弃了序数信息（Gutiérrez et al., IEEE TKDE 2016；
  Frank & Hall, ECML 2001）。
- 本模块实现 Frank & Hall (2001) 的阈值分解：把 k 类序数问题拆成 k-1 个
  二元分类（"是否 ≥ 某阶段"），用同一基分类器分别学习后合并，保留序数结构。

3 阶段（初期=0, 正常=1, 急剧=2）→ 2 个二元分类器：
  A: {0} vs {1,2}   （是否进入正常及以上）
  B: {0,1} vs {2}   （是否进入急剧）
  预测阶段 = I(A>0) + I(B>0) ∈ {0,1,2}
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.training import RANDOM_SEED, make_stage_classifier, wear_stage

STAGE_ORDER = ["初期磨损", "正常磨损", "急剧磨损"]
STAGE_CODE = {s: i for i, s in enumerate(STAGE_ORDER)}


def _binary_datasets(y_codes: np.ndarray, k: int):
    """Frank & Hall 分解：返回 k-1 个二元目标。"""
    return [
        (y_codes > j).astype(int) for j in range(k - 1)
    ]


def fit_ordinal_classifier(X_train, y_train, X_test):
    """Frank & Hall 序数分解 + ExtraTrees 基分类器。

    Returns (y_pred_codes, base_classifiers).
    """
    y_codes = y_train.map(STAGE_CODE).to_numpy()
    k = len(STAGE_ORDER)
    binary_targets = _binary_datasets(y_codes, k)
    classifiers = []
    for target in binary_targets:
        clf = make_stage_classifier()
        clf.fit(X_train, target)
        classifiers.append(clf)
    votes = np.column_stack([clf.predict(X_test) for clf in classifiers])
    return votes.sum(axis=1), classifiers


def evaluate_ordinal_loco(
    df: pd.DataFrame, feature_columns: list[str],
) -> dict:
    """留一刀具评估序数分类器 vs 扁平分类器。"""
    rows, fold_metrics = [], {}
    for cutter in sorted(df["cutter"].unique()):
        train = df[df["cutter"] != cutter]
        test = df[df["cutter"] == cutter]
        y_test_codes = test["max_wear"].map(wear_stage).map(STAGE_CODE)

        # 序数分解（Frank & Hall）
        pred_codes, _ = fit_ordinal_classifier(
            train[feature_columns], train["max_wear"].map(wear_stage),
            test[feature_columns],
        )
        # 扁平多分类（现有 ExtraTrees 基线）
        flat = make_stage_classifier()
        flat.fit(train[feature_columns], train["max_wear"].map(wear_stage))
        flat_pred = flat.predict(test[feature_columns])

        acc_ord = float(np.mean(pred_codes == y_test_codes.to_numpy()))
        acc_flat = float(np.mean(
            flat_pred == test["max_wear"].map(wear_stage).to_numpy(),
        ))
        fold_metrics[cutter] = {"ordinal_accuracy": acc_ord, "flat_accuracy": acc_flat}
        rows.append({"cutter": cutter, "ordinal_acc": acc_ord, "flat_acc": acc_flat})
    summary = pd.DataFrame(rows)
    return {
        "overall": {
            "ordinal_accuracy": float(summary["ordinal_acc"].mean()),
            "flat_accuracy": float(summary["flat_acc"].mean()),
            "ordinal_wins": bool(summary["ordinal_acc"].mean() > summary["flat_acc"].mean()),
        },
        "folds": fold_metrics,
    }
