"""Judging a warning system the way an operator would: per failure, and per false alarm.

A score is turned into alarms with a threshold. A failure counts as warned of if an alarm was
raised in the ``window`` before it; its lead time is how long before the failure the first of
those alarms came. Alarms outside every window are false. Alarms closer together than
``merge`` form one episode, because an operator who has been paged once is not paged again
every five minutes for the same problem.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

WEEK = pd.Timedelta(days=7)


def episodes(times: pd.DatetimeIndex, merge: pd.Timedelta) -> pd.DataFrame:
    """Group alarm times into episodes; a new one starts after a silence longer than ``merge``."""
    if len(times) == 0:
        return pd.DataFrame({"start": pd.DatetimeIndex([]), "end": pd.DatetimeIndex([])})
    ordered = times.sort_values()
    new = np.r_[True, np.diff(ordered.to_numpy()) > merge.to_timedelta64()]
    group = np.cumsum(new)
    frame = pd.DataFrame({"time": ordered, "group": group})
    grouped = frame.groupby("group")["time"]
    return pd.DataFrame({"start": grouped.min(), "end": grouped.max()}).reset_index(drop=True)


@dataclass(frozen=True)
class Outcome:
    """What a threshold does on one stretch of time."""

    events: pd.DataFrame  # one row per failure: warned (bool), lead (Timedelta or NaT)
    false_alarms: int
    watched: pd.Timedelta  # normal operation outside every warning window

    @property
    def false_alarms_per_week(self) -> float:
        return self.false_alarms / (self.watched / WEEK) if self.watched > pd.Timedelta(0) else 0.0


def evaluate(
    alarm_times: pd.DatetimeIndex,
    watched_times: pd.DatetimeIndex,
    failures: Sequence[pd.Timestamp],
    window: pd.Timedelta,
    step: pd.Timedelta,
    merge: pd.Timedelta,
) -> Outcome:
    """Score a set of alarms.

    ``watched_times`` are the times at which a prediction was made (the ends of the normal
    intervals); ``alarm_times`` is the subset at which the score crossed the threshold.
    """
    failure_times = pd.DatetimeIndex(list(failures))
    alarm_index = pd.DatetimeIndex(alarm_times)
    watched_index = pd.DatetimeIndex(watched_times)
    if not alarm_index.isin(watched_index).all():
        raise ValueError("every alarm must be raised at a watched time")

    def in_a_window(times: pd.DatetimeIndex) -> np.ndarray:
        inside = np.zeros(len(times), dtype=bool)
        for failure in failure_times:
            inside |= (times >= failure - window) & (times < failure)
        return inside

    warned, leads = [], []
    for failure in failure_times:
        mask = (alarm_index >= failure - window) & (alarm_index < failure)
        warned.append(bool(mask.any()))
        leads.append(failure - alarm_index[mask].min() if mask.any() else pd.NaT)
    events = pd.DataFrame(
        {"failure": failure_times, "warned": warned, "lead": pd.TimedeltaIndex(leads)}
    )

    outside = alarm_index[~in_a_window(alarm_index)]
    false_alarms = len(episodes(outside, merge))
    watched = int((~in_a_window(watched_index)).sum()) * step
    return Outcome(events=events, false_alarms=false_alarms, watched=watched)


def chance_of_warning(false_alarms_per_week: float, window: pd.Timedelta) -> float:
    """How often alarms raised at random, at the same rate, would land in the warning window.

    Random alarms at ``r`` per week form a Poisson process; at least one falls in a window of
    length ``w`` with probability ``1 - exp(-r * w / week)``. A model that warns of failures
    no more often than this has learnt nothing about them.
    """
    if false_alarms_per_week < 0:
        raise ValueError("a rate cannot be negative")
    return float(1.0 - np.exp(-false_alarms_per_week * (window / WEEK)))


def operating_curve(
    scores: pd.Series,
    failures: Sequence[pd.Timestamp],
    window: pd.Timedelta,
    step: pd.Timedelta,
    merge: pd.Timedelta,
    thresholds: Sequence[float],
) -> pd.DataFrame:
    """What every threshold costs and buys: false alarms per week against failures warned of.

    ``scores`` holds one score per watched time (the end of a normal interval), indexed by
    that time. Returns one row per threshold, with the median lead time of the warnings.
    """
    times = pd.DatetimeIndex(scores.index)
    values = scores.to_numpy(dtype=float)
    rows = []
    for threshold in thresholds:
        outcome = evaluate(times[values > threshold], times, failures, window, step, merge)
        rows.append(
            {
                "threshold": float(threshold),
                "false_alarms_per_week": outcome.false_alarms_per_week,
                "warned": int(outcome.events["warned"].sum()),
                "median_lead": outcome.events["lead"].median(),
            }
        )
    return pd.DataFrame(rows)


def at_budget(curve: pd.DataFrame, false_alarms_per_week: float) -> pd.Series:
    """The best row of an operating curve that stays within a false-alarm budget.

    Best means the most failures warned of; among equals, the highest threshold, which raises
    the fewest alarms.
    """
    affordable = curve[curve["false_alarms_per_week"] <= false_alarms_per_week]
    if affordable.empty:
        raise ValueError("no threshold stays within the budget")
    ranked = affordable.sort_values(["warned", "threshold"], ascending=False)
    return ranked.iloc[0]
