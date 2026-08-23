"""PHM2010-compatible window feature extraction.

The trained Gradient Boosting model consumes the 12 statistical features that
were computed per cutting pass from the PHM2010 high-frequency data
(see ``data/phm2010/SOURCE.md``).  This module reproduces the same feature
definitions on an arbitrary synchronised window so that a user's own CSV
(4-channel preferred: ``force_x/force_y/vib_x/vib_y``) can be scored by the
real model instead of a placeholder.

Channel resolution:
- Preferred: columns ``force_x``, ``force_y``, ``vib_x``, ``vib_y``.
- Fallback (3-channel ``force/vibration``): approximate ``force_x=force_y=force``
  and ``vib_x=vib_y=vibration``; the caller must surface the approximation
  warning in the UI (the model was trained on PHM2010 X/Y channels).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.feature_extraction import extract_basic_features
from src.phm2010 import FEATURE_COLUMNS

FOUR_CHANNEL_COLUMNS = ["force_x", "force_y", "vib_x", "vib_y"]

# 27 维主口径特征列（与训练完全一致：force/vibration/ae × 9 维）
FEATURE_COLUMNS_27DIM = [
    f"{channel}_{stat}"
    for channel in ("force", "vibration", "ae")
    for stat in ("mean", "std", "rms", "peak", "ptp", "skew", "kurtosis",
                 "dominant_freq_hz", "spectral_energy")
]


def extract_features_27dim(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Compute the 27-dim main-pipeline features from one synchronised window.

    通道映射与训练一致：force←force_x（缺省用 force）、vibration←vib_x
    （缺省用 vibration）、ae←ae。返回 (27维特征表, 通道提示)。
    """
    warnings: list[str] = []
    channel_map = {}
    for chan, preferred, fallback in (
        ("force", "force_x", "force"),
        ("vibration", "vib_x", "vibration"),
        ("ae", "ae", "ae"),
    ):
        if preferred in df.columns:
            channel_map[chan] = preferred
        elif fallback in df.columns:
            channel_map[chan] = fallback
            warnings.append(
                f"缺少 {preferred} 分量：已用 {fallback} 近似，特征与训练分布可能不一致"
            )
        else:
            raise ValueError(f"缺少特征提取所需通道：{preferred}/{fallback}")
    feats: dict[str, float] = {}
    for chan, col in channel_map.items():
        # 先按列名选单列再改名，避免与已有同名通道列冲突（如 force 与 force_x 并存）
        single = df[[col]].rename(columns={col: chan})
        one = extract_basic_features(single, columns=[chan])
        feats.update(one.iloc[0].to_dict())
    frame = pd.DataFrame([feats])[FEATURE_COLUMNS_27DIM]
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("27 维特征提取产生非有限值")
    return frame, warnings


def resolve_channels(df: pd.DataFrame) -> tuple[dict[str, str], list[str]]:
    """Map the four model channels to DataFrame columns.

    Returns ``(channel_map, warnings)`` where ``channel_map`` maps
    ``force_x/force_y/vib_x/vib_y`` to actual column names, and ``warnings``
    lists human-readable notes about any approximate fallback used.
    """
    if all(col in df.columns for col in FOUR_CHANNEL_COLUMNS):
        return {c: c for c in FOUR_CHANNEL_COLUMNS}, []

    warnings: list[str] = []
    if "force_x" in df.columns and "force_y" in df.columns:
        force_x, force_y = "force_x", "force_y"
    else:
        force_x = force_y = "force"
        warnings.append(
            "缺少 force_x/force_y 分量：已用 force 近似映射到两个方向，"
            "特征与 PHM2010 训练分布不完全一致"
        )
    if "vib_x" in df.columns and "vib_y" in df.columns:
        vib_x, vib_y = "vib_x", "vib_y"
    else:
        vib_x = vib_y = "vibration"
        warnings.append(
            "缺少 vib_x/vib_y 分量：已用 vibration 近似映射到两个方向，"
            "特征与 PHM2010 训练分布不完全一致"
        )
    return {
        "force_x": force_x,
        "force_y": force_y,
        "vib_x": vib_x,
        "vib_y": vib_y,
    }, warnings


def extract_phm2010_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Compute the 12 PHM2010 features from one synchronised window.

    Returns ``(features_df, warnings)`` where ``features_df`` has exactly the
    columns in ``FEATURE_COLUMNS`` (same names as ``train_features.csv``) and
    one row for the window.
    """
    channel_map, warnings = resolve_channels(df)
    missing = sorted({col for col in channel_map.values() if col not in df.columns})
    if missing:
        raise ValueError(
            f"缺少特征提取所需信号通道：{missing}（需要 force_x/force_y/vib_x/vib_y，"
            "或至少 force/vibration 作为近似映射）"
        )
    fx = df[channel_map["force_x"]].to_numpy(dtype=float)
    fy = df[channel_map["force_y"]].to_numpy(dtype=float)
    vx = df[channel_map["vib_x"]].to_numpy(dtype=float)
    vy = df[channel_map["vib_y"]].to_numpy(dtype=float)
    if any(len(x) == 0 for x in (fx, fy, vx, vy)):
        raise ValueError("Cannot extract features from an empty window")

    def _kurtosis(x: np.ndarray) -> float:
        std = float(np.std(x))
        if std == 0:
            return 0.0
        return float(np.mean((x - np.mean(x)) ** 4) / std ** 4)

    def _skewness(x: np.ndarray) -> float:
        std = float(np.std(x))
        if std == 0:
            return 0.0
        return float(np.mean((x - np.mean(x)) ** 3) / std ** 3)

    features = {
        "vib_x_std": float(np.std(vx)),
        "vib_x_max": float(np.max(vx)),
        "force_x_p2p": float(np.ptp(fx)),
        "force_y_mean": float(np.mean(fy)),
        "force_x_max": float(np.max(fx)),
        "vib_y_std": float(np.std(vy)),
        "force_y_max": float(np.max(fy)),
        "vib_x_kurtosis": _kurtosis(vx),
        "vib_y_kurtosis": _kurtosis(vy),
        "force_y_kurtosis": _kurtosis(fy),
        "force_y_skewness": _skewness(fy),
        "force_x_kurtosis": _kurtosis(fx),
    }
    frame = pd.DataFrame([features])
    if list(frame.columns) != list(FEATURE_COLUMNS):
        frame = frame[FEATURE_COLUMNS]
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("PHM2010 feature extraction produced non-finite values")
    return frame, warnings
