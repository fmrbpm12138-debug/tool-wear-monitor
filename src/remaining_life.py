"""剩余寿命（RUL）估计：三候选退化模型停用点区间。

基于 ``build_full_lifecycle_prediction`` 生成的各模型停用刀次，给出
点估计（选定模型的停用点）与区间估计（三模型停用点 [min, max]）。
"""
from __future__ import annotations


def estimate_remaining_life(lifecycle_prediction, current_cut: int) -> dict:
    """Estimate remaining cutting passes before the stop threshold.

    Returns a dict with ``stop_cut`` (point estimate), ``remaining_cuts``,
    ``interval`` (min/max across the three candidate models) and ``by_model``.
    """
    by_model = dict(lifecycle_prediction.threshold_cuts_by_model or {})
    crossings = [int(c) for c in by_model.values() if c is not None]
    point = lifecycle_prediction.threshold_cut
    interval = (min(crossings), max(crossings)) if crossings else (None, None)
    remaining = 0 if point is None else max(0, int(point) - int(current_cut))
    return {
        "stop_cut": point,
        "remaining_cuts": remaining,
        "interval": interval,
        "by_model": by_model,
    }
