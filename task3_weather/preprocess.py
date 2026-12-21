"""构造滚动单步预测窗口，所有划分按预测目标的时间顺序。"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TARGET = "CO2 (ppm)"
HISTORY = 12


@dataclass
class Weather:
    grid: pd.DataFrame
    times: pd.DatetimeIndex
    x: np.ndarray
    y: np.ndarray
    train_end: int
    valid_end: int
    audit: dict

    @property
    def last(self):
        return self.x[:, -1, -1]

    def standardize(self):
        # 每个滞后位置和气象指标独立标准化，统计量只来自训练输入。
        train = self.x[:self.train_end]
        mean = train.mean(axis=0)
        scale = train.std(axis=0)
        return (self.x - mean) / np.where(scale > 0, scale, 1)


def make_windows(grid):
    """目标行只取 CO2，既不引入未来气象量，也不跨越缺口拼接历史。"""
    windows = np.lib.stride_tricks.sliding_window_view(
        grid.to_numpy(dtype="float64"), HISTORY + 1, axis=0
    ).transpose(0, 2, 1)
    x, y = windows[:, :HISTORY], windows[:, HISTORY, -1]
    keep = np.isfinite(x).all(axis=(1, 2)) & np.isfinite(y)
    return grid.index[HISTORY:][keep], x[keep], y[keep]


def prepare(path):
    path = Path(path)
    df = pd.read_csv(path)
    df.index = pd.to_datetime(df.pop("date"), format="%Y/%m/%d %H:%M", errors="raise")
    if df.index.hasnans or len(df.columns) != 21 or TARGET not in df:
        raise ValueError("需要有效时间戳及 21 个气象指标（含 CO2 (ppm)）")
    df = df[[c for c in df if c != TARGET] + [TARGET]].sort_index(kind="stable")
    duplicate = df.index.duplicated(keep="first")
    if (df.index.duplicated(keep=False).any()
            and df.groupby(level=0).nunique(dropna=False).gt(1).any().any()):
        raise ValueError("重复时间点的观测值不一致，请先核实原始数据")
    counts = df.eq(-9999).sum()
    clean = df.loc[~duplicate].replace(-9999, np.nan)
    grid = clean.asfreq("10min")
    if not clean.index.isin(grid.index).all():
        raise ValueError("存在偏离 10 分钟采样网格的时间点")
    times, x, y = make_windows(grid)
    n = len(y)
    a, b = int(n * 0.70), int(n * 0.85)
    if min(a, b - a, n - b) < 2:
        raise ValueError("有效窗口不足")
    audit = {
        "source_sha256": sha256(path.read_bytes()).hexdigest(),
        "rows": len(df), "features": len(df.columns), "history": HISTORY,
        "sentinels": counts[counts > 0].to_dict(),
        "duplicate_times_removed": df.index[duplicate].astype(str).tolist(),
        "missing_timestamps": grid.index.difference(clean.index).astype(str).tolist(),
        "grid_rows": len(grid), "candidate_windows": len(grid) - HISTORY,
        "excluded_windows": len(grid) - HISTORY - n, "valid_windows": n,
        "splits": {
            name: {"count": hi-lo, "first_target": str(times[lo]), "last_target": str(times[hi-1])}
            for name, lo, hi in (("train", 0, a), ("validation", a, b), ("test", b, n))
        }
    }
    return Weather(grid, times, x, y, a, b, audit)
