"""从 PHM2010 原始高频数据构建 27 维特征数据集（主口径）。

数据来源（用户已放置）：data/phm2010/{c1,c4,c6}/c_<tool>_<cut>.csv
（每刀 315 个切削文件，无表头，7 列 = force_x, force_y, force_z, vib_x, vib_y, vib_z, AE）。
已用已知 12 维特征值交叉校验列映射（force_x_max=3.744、force_y_max=10.724、
vib_x_max=0.33、vib_y_std≈0.076 与特征表一致）。

通道映射（27 维主口径）：
    force     ← force_x（列0）
    vibration ← vib_x（列3）
    ae        ← smcAE（列6）

磨损标签复用 data/phm2010/train_features.csv（cut, cutter, max_wear），
保证与 12 维口径标签完全一致，仅特征来源不同。

输出：data/phm2010/train_features_27dim.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.feature_extraction import extract_basic_features  # noqa: E402

LABELS_CSV = ROOT / "data" / "phm2010" / "train_features.csv"
OUT_CSV = ROOT / "data" / "phm2010" / "train_features_27dim.csv"

# 列位置 → 通道（本镜像 7 列无表头）
POSITIONAL_CHANNELS = {
    0: "force_x", 1: "force_y", 2: "force_z",
    3: "vib_x", 4: "vib_y", 5: "vib_z", 6: "ae",
}
CHANNEL_TO_COL = {"force": "force_x", "vibration": "vib_x", "ae": "ae"}


def _raw_dirs() -> dict[str, Path]:
    """按优先级查找原始数据目录，返回 {CUTTER: Path}。"""
    candidates = [
        ROOT / "data" / "phm2010_raw",
        ROOT / "data" / "phm2010",
    ]
    found: dict[str, Path] = {}
    for base in candidates:
        for name in ("c1", "c4", "c6", "C1", "C4", "C6"):
            d = base / name
            if d.exists() and any(d.glob("*.csv")):
                found[name.lower()] = d
    return found


def _cut_number(path: Path) -> int:
    """从文件名提取刀次：取最后一个数字段（c_1_001.csv → 1）。"""
    groups = [g for g in path.stem.split("_") if g.isdigit()]
    return int(groups[-1]) if groups else 0


def _read_raw(path: Path) -> pd.DataFrame:
    """读原始文件并校验列映射。无表头时按位置映射。"""
    df = pd.read_csv(path, header=None)
    if df.shape[1] != 7:
        raise ValueError(f"{path.name}: 期望 7 列，实际 {df.shape[1]} 列")
    df.columns = [POSITIONAL_CHANNELS[i] for i in range(7)]
    return df


def build_dataset() -> pd.DataFrame:
    tool_dirs = _raw_dirs()
    if not tool_dirs:
        raise FileNotFoundError(
            "未找到原始数据：请把 c1/c4/c6 文件夹放到 data/phm2010/ 或 data/phm2010_raw/"
        )
    print(f"发现刀具目录：{sorted(tool_dirs)}")
    labels = pd.read_csv(LABELS_CSV, usecols=["cut", "cutter", "max_wear"])

    rows, seen_warn = [], set()
    for cutter, tool_dir in sorted(tool_dirs.items()):
        cut_files = sorted(tool_dir.glob("*.csv"), key=_cut_number)
        print(f"  {cutter}: {len(cut_files)} 个切削文件")
        per_cut = labels[labels["cutter"] == cutter].set_index("cut")["max_wear"]
        for idx, path in enumerate(cut_files, start=1):
            cut_no = _cut_number(path)
            if cut_no != idx:
                raise ValueError(f"{path.name}: 刀次编号与顺序不一致（期望 {idx}，实际 {cut_no}）")
            raw = _read_raw(path)
            # 27 维：force(force_x) / vibration(vib_x) / ae 各 9 维
            feats: dict[str, float] = {}
            for chan, col in CHANNEL_TO_COL.items():
                one = extract_basic_features(
                    raw.rename(columns={col: chan}), columns=[chan],
                )
                feats.update(one.iloc[0].to_dict())
            wear = float(per_cut.get(cut_no, np.nan))
            rows.append({**feats, "cut": cut_no, "cutter": cutter, "max_wear": wear})
            if idx == 1:
                # 用已知 12 维特征值做映射校验
                print(f"    首切校验：force_x_std={feats['force_std']:.4f} "
                      f"(期望≈0.085)，vib_x_std={feats['vibration_std']:.4f} "
                      f"(期望≈0.076)，ae_std={feats['ae_std']:.4f}")
            if idx % 60 == 0:
                print(f"    已处理 {idx}/{len(cut_files)}")
    df = pd.DataFrame(rows).dropna(subset=["max_wear"])
    print(f"完成：{len(df)} 行 × {df.shape[1]} 列")
    return df


if __name__ == "__main__":
    df = build_dataset()
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"已写出 {OUT_CSV}（{len(df)} 行）")
