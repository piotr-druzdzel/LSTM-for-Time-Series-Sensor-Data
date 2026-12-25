from __future__ import annotations

import math

import pandas as pd
import pytest

from pumpwatch import at_budget, chance_of_warning, episodes, evaluate, operating_curve

STEP = pd.Timedelta("5min")
MERGE = pd.Timedelta("1h")


def times(*stamps: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([pd.Timestamp(f"2018-04-01 {stamp}") for stamp in stamps])


def test_episodes_merge_alarms_closer_than_the_gap() -> None:
    alarms = times("01:00", "01:05", "01:50", "03:00", "05:00")

    table = episodes(alarms, MERGE)

    assert table["start"].tolist() == list(times("01:00", "03:00", "05:00"))
    assert table["end"].tolist() == list(times("01:50", "03:00", "05:00"))
    assert episodes(pd.DatetimeIndex([]), MERGE).empty


def test_evaluate_counts_warnings_lead_times_and_false_alarm_episodes() -> None:
    watched = pd.date_range("2018-04-01 00:05", "2018-04-01 23:55", freq="5min")
    failure = pd.Timestamp("2018-04-01 12:00")
    # Two alarms in the hour before the failure, one false alarm made of two close alarms,
    # and one more false alarm later on.
    alarms = times("10:30", "10:40", "11:20", "11:55", "18:00")

    outcome = evaluate(alarms, watched, [failure], pd.Timedelta("1h"), STEP, MERGE)

    assert outcome.events["warned"].tolist() == [True]
    assert outcome.events["lead"].tolist() == [pd.Timedelta("40min")]
    assert outcome.false_alarms == 2
    assert outcome.watched == (len(watched) - 12) * STEP  # the hour before the failure is not
    weeks = outcome.watched / pd.Timedelta(days=7)
    assert outcome.false_alarms_per_week == pytest.approx(2 / weeks)


def test_evaluate_reports_a_missed_failure_without_a_lead_time() -> None:
    watched = pd.date_range("2018-04-01 00:05", "2018-04-01 06:00", freq="5min")

    outcome = evaluate(
        times("01:00"), watched, [pd.Timestamp("2018-04-01 05:00")], pd.Timedelta("1h"), STEP, MERGE
    )

    assert outcome.events["warned"].tolist() == [False]
    assert outcome.events["lead"].isna().all()
    assert outcome.false_alarms == 1


def test_evaluate_refuses_an_alarm_at_a_time_nobody_watched() -> None:
    watched = pd.date_range("2018-04-01 00:05", periods=3, freq="5min")

    with pytest.raises(ValueError, match="watched"):
        evaluate(times("09:00"), watched, [], pd.Timedelta("1h"), STEP, MERGE)


def test_chance_of_warning_is_the_poisson_probability_of_at_least_one_alarm() -> None:
    assert chance_of_warning(1.0, pd.Timedelta(days=7)) == pytest.approx(1 - math.exp(-1))
    assert chance_of_warning(0.0, pd.Timedelta("1D")) == 0.0
    assert chance_of_warning(2.0, pd.Timedelta("1h")) < chance_of_warning(2.0, pd.Timedelta("1D"))
    with pytest.raises(ValueError):
        chance_of_warning(-1.0, pd.Timedelta("1h"))


def test_operating_curve_trades_false_alarms_for_warnings() -> None:
    watched = pd.date_range("2018-04-01 00:05", "2018-04-02 00:00", freq="5min")
    scores = pd.Series(0.0, index=watched)
    scores[times("11:30")] = 0.9  # a warning half an hour before the failure
    scores[times("03:00", "20:00")] = 0.5  # two moments that only look alarming
    failure = pd.Timestamp("2018-04-01 12:00")

    curve = operating_curve(scores, [failure], pd.Timedelta("1h"), STEP, MERGE, [0.95, 0.7, 0.3])

    assert curve["warned"].tolist() == [0, 1, 1]
    assert curve["false_alarms_per_week"].tolist()[:2] == [0.0, 0.0]
    assert curve["false_alarms_per_week"].iloc[2] > 0
    assert curve["median_lead"].iloc[1] == pd.Timedelta("30min")

    # Of the thresholds that warn without a false alarm, the highest raises the fewest alarms.
    best = at_budget(curve, false_alarms_per_week=0.0)
    assert best["threshold"] == 0.7
    with pytest.raises(ValueError, match="budget"):
        at_budget(curve[curve["false_alarms_per_week"] > 0], false_alarms_per_week=0.0)
