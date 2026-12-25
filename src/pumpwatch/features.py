"""Features that look only backwards in time.

Each value in a row is computed from that row and the rows before it, so a model trained on
these features can be run on a live stream without knowing the future.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def lagged_features(sensors: pd.DataFrame, windows: Sequence[str]) -> pd.DataFrame:
    """The current value of each sensor, its trailing means, and its change from them.

    For a window ``w``: ``<sensor>__mean_<w>`` is the mean over the last ``w`` (current row
    included) and ``<sensor>__delta_<w>`` the current value minus that mean. A slow drift
    shows in the long means, a sudden change in the deltas.
    """
    if not isinstance(sensors.index, pd.DatetimeIndex):
        raise TypeError("the sensors need a DatetimeIndex")
    parts = {f"{column}__now": sensors[column] for column in sensors.columns}
    for window in windows:
        means = sensors.rolling(window, min_periods=1).mean()
        for column in sensors.columns:
            parts[f"{column}__mean_{window}"] = means[column]
            parts[f"{column}__delta_{window}"] = sensors[column] - means[column]
    return pd.DataFrame(parts, index=sensors.index)


def robust_scale(train: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Median and interquartile range of each column, to be fitted on training data only.

    A column whose IQR is zero gets its standard deviation instead, and 1 if that is zero too,
    so that dividing by the scale never breaks.
    """
    centre = train.median()
    spread = train.quantile(0.75) - train.quantile(0.25)
    fallback = train.std().where(train.std() > 0, 1.0)
    spread = spread.where(spread > 0, fallback).fillna(1.0)
    return centre, spread


def recent_median(sensors: pd.DataFrame, normal: pd.Series, span: str, gap: str) -> pd.DataFrame:
    """Each sensor's median over ``span`` of normal operation that ended ``gap`` ago.

    The reference a reading is compared with: recent enough to follow the slow drifts of the
    pump, and ``gap`` old so that a change that is building up does not hide in its own
    reference. Readings taken while the pump was down are left out.
    """
    if not isinstance(sensors.index, pd.DatetimeIndex) or sensors.index.freq is None:
        raise TypeError("the sensors need a DatetimeIndex with a fixed frequency")
    step = pd.Timedelta(sensors.index.freq.nanos, unit="ns")
    shift = int(pd.Timedelta(gap) / step)
    minimum = max(1, int(pd.Timedelta(span) / step) // 4)
    earlier = sensors.where(normal, axis=0).shift(shift)
    return earlier.rolling(span, min_periods=minimum).median()


def change_score(
    sensors: pd.DataFrame, reference: pd.DataFrame, spread: pd.Series, agreeing: int
) -> pd.Series:
    """How far the sensors have moved from their recent reference, in interquartile ranges.

    One number per row: the ``agreeing``-th largest absolute change over all sensors. With
    ``agreeing=3``, the score is high only when at least three sensors move at once, as they
    do when the pump itself changes, and not when a single sensor glitches. Missing values
    count as no change.
    """
    if agreeing < 1 or agreeing > sensors.shape[1]:
        raise ValueError("agreeing must be between 1 and the number of sensors")
    change = ((sensors - reference) / spread).abs().fillna(0.0).to_numpy()
    ranked = np.sort(change, axis=1)[:, ::-1]
    return pd.Series(ranked[:, agreeing - 1], index=sensors.index, name="score")


def sequences(values: np.ndarray, ends: np.ndarray, length: int) -> np.ndarray:
    """Stack the ``length`` rows that end at each position in ``ends`` (inclusive).

    Positions with fewer than ``length`` rows before them are padded with the first row of
    ``values``. The result has the shape ``(len(ends), length, n_columns)``.
    """
    if values.ndim != 2:
        raise ValueError("values must be a 2-D array: rows by columns")
    if length < 1:
        raise ValueError("length must be at least 1")
    offsets = np.arange(-length + 1, 1)
    rows = np.clip(np.asarray(ends)[:, None] + offsets[None, :], 0, len(values) - 1)
    stacked: np.ndarray = values[rows]
    return stacked
