"""From one row per minute to a coarser time grid, warning labels and walk-forward folds.

A row of the grid stands for the interval ``[t, t + step)``. Its sensor values are the means
over that interval, so a prediction made from the row is available at ``t + step``, never
earlier. Every time compared with a failure time is that end of the interval.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pumpwatch.data import BROKEN, NORMAL, RECOVERING

_SEVERITY = {NORMAL: 0, RECOVERING: 1, BROKEN: 2}


def to_steps(frame: pd.DataFrame, step: str) -> pd.DataFrame:
    """Average the sensors over intervals of ``step`` (e.g. ``"5min"``).

    The status of an interval is the worst status of its minutes: an interval is ``NORMAL``
    only if every minute in it is.
    """
    sensors = frame.drop(columns="machine_status").resample(step).mean()
    codes = frame["machine_status"].map(_SEVERITY)
    if codes.isna().any():
        raise ValueError(f"unknown status values: {set(frame['machine_status'][codes.isna()])}")
    worst = codes.resample(step).max()
    names = {code: name for name, code in _SEVERITY.items()}
    sensors["machine_status"] = worst.map(names)
    return sensors


def time_to_failure(
    index: pd.DatetimeIndex, step: str, failures: Sequence[pd.Timestamp]
) -> pd.Series:
    """For each interval: the time from its end to the next failure (NaT after the last one)."""
    ends = index + pd.Timedelta(step)
    times = np.sort(pd.DatetimeIndex(list(failures)).to_numpy())
    position = np.searchsorted(times, ends.to_numpy(), side="left")
    nxt = np.full(len(ends), np.datetime64("NaT", "ns"))
    found = position < len(times)
    nxt[found] = times[position[found]]
    return pd.Series(pd.DatetimeIndex(nxt) - ends, index=index, name="time_to_failure")


def warning_labels(
    index: pd.DatetimeIndex, step: str, failures: Sequence[pd.Timestamp], horizon: str
) -> pd.Series:
    """1 where a failure follows within ``horizon`` of the interval's end, else 0."""
    remaining = time_to_failure(index, step, failures)
    within = remaining.gt(pd.Timedelta(0)) & remaining.le(pd.Timedelta(horizon))
    return within.astype(int).rename("label")


@dataclass(frozen=True)
class Fold:
    """Train on everything before ``test_start``; test on ``[test_start, test_end)``."""

    name: str
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    failure: pd.Timestamp | None


def walk_forward(events: pd.DataFrame, end: pd.Timestamp, first: int = 1) -> list[Fold]:
    """One fold per failure from the ``first``-th on (0-based), plus one for the quiet tail.

    Each fold starts when the pump is back to normal after the previous failure and ends when
    it is back to normal after its own failure, so every failure is predicted by a model that
    has seen only the failures before it. The last fold covers the time after the last
    failure, which has no failure and measures false alarms alone.
    """
    if not 1 <= first < len(events):
        raise ValueError("need at least one failure for training and one for testing")
    folds = []
    for position in range(first, len(events)):
        folds.append(
            Fold(
                name=f"failure {position + 1}",
                test_start=events["back_to_normal"].iloc[position - 1],
                test_end=events["back_to_normal"].iloc[position],
                failure=events["failure"].iloc[position],
            )
        )
    last = events["back_to_normal"].iloc[-1]
    if last < end:
        folds.append(
            Fold(name="after the last failure", test_start=last, test_end=end, failure=None)
        )
    return folds
