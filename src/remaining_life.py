"""剩余寿命（RUL）估计：三候选退化模型停用点区间 + 贝叶斯模型加权。

基于 ``build_full_lifecycle_prediction`` 生成的各模型停用刀次，给出：
- 点估计：选定模型的停用点（``stop_cut``）；
- 区间估计：三模型停用点 [min, max]（表达模型选择带来的不确定性）；
- 加权估计：按 BIC 权重（w ∝ exp(-BIC/2)，贝叶斯模型平均思想，
  Jia & Zhang 2019, SAFEPROCESS；Nguyen et al., RESS 2018）合成加权停用点。
"""
from __future__ import annotations

import numpy as np


def estimate_remaining_life(lifecycle_prediction, current_cut: int) -> dict:
    """Estimate remaining cutting passes before the stop threshold.

    Returns a dict with ``stop_cut`` (point estimate), ``remaining_cuts``,
    ``interval`` (min/max across the three candidate models), ``by_model``,
    and BMA-weighted ``weighted_stop_cut`` / ``bma_weights``.
    """
    by_model = dict(lifecycle_prediction.threshold_cuts_by_model or {})
    candidate_metrics = lifecycle_prediction.candidate_metrics or {}
    crossings = [int(c) for c in by_model.values() if c is not None]
    point = lifecycle_prediction.threshold_cut
    interval = (min(crossings), max(crossings)) if crossings else (None, None)
    remaining = 0 if point is None else max(0, int(point) - int(current_cut))

    # 贝叶斯模型平均权重：w ∝ exp(-BIC/2)，仅对可达停用点的模型
    bic_values = {
        name: float(metrics.get("bic", float("inf")))
        for name, metrics in candidate_metrics.items()
    }
    usable = [
        name for name, cut in by_model.items()
        if cut is not None and np.isfinite(bic_values.get(name, np.inf))
    ]
    weights: dict[str, float] = {}
    if usable:
        raw_w = {name: float(np.exp(-0.5 * bic_values[name])) for name in usable}
        total = float(sum(raw_w.values()))
        if total > 0:
            weights = {name: w / total for name, w in raw_w.items()}
    weighted_stop_cut = (
        float(sum(weights[n] * by_model[n] for n in weights))
        if weights and all(by_model[n] is not None for n in weights) else None
    )

    return {
        "stop_cut": point,
        "remaining_cuts": remaining,
        "interval": interval,
        "by_model": by_model,
        "bic": bic_values,
        "bma_weights": weights,
        "weighted_stop_cut": weighted_stop_cut,
    }
