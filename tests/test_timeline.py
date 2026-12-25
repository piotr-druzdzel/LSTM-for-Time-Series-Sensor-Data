from __future__ import annotations

import itertools

import pandas as pd
import pytest

from pumpwatch import failures, time_to_failure, to_steps, walk_forward, warning_labels


def minutes(statuses: list[str], values: list[float]) -> pd.DataFrame:
    index = pd.date_range("2018-04-01", periods=len(statuses), freq="min")
    return pd.DataFrame({"sensor_00": values, "machine_status": statuses}, index=index)


def test_to_steps_averages_the_sensors_and_keeps_the_worst_status() -> None:
    frame = minutes(
        ["NORMAL", "NORMAL", "NORMAL", "RECOVERING", "BROKEN", "NORMAL"],
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    )

    steps = to_steps(frame, "2min")

    assert steps["sensor_00"].tolist() == [1.5, 3.5, 5.5]
    assert steps["machine_status"].tolist() == ["NORMAL", "RECOVERING", "BROKEN"]


def test_to_steps_rejects_an_unknown_status() -> None:
    with pytest.raises(ValueError, match="unknown status"):
        to_steps(minutes(["NORMAL", "MAINTENANCE"], [1.0, 2.0]), "2min")


def test_time_to_failure_counts_from_the_end_of_each_interval() -> None:
    index = pd.date_range("2018-04-01", periods=4, freq="5min")
    failure = pd.Timestamp("2018-04-01 00:12")

    remaining = time_to_failure(index, "5min", [failure])

    # Intervals end at 00:05, 00:10, 00:15 and 00:20.
    assert remaining.iloc[:2].tolist() == [pd.Timedelta("7min"), pd.Timedelta("2min")]
    assert remaining.iloc[2:].isna().all()


def test_warning_labels_mark_the_intervals_that_end_within_the_horizon() -> None:
    index = pd.date_range("2018-04-01", periods=6, freq="5min")
    failure = pd.Timestamp("2018-04-01 00:25")

    labels = warning_labels(index, "5min", [failure], "10min")

    # Ends at 00:05 ... 00:30: only 00:15 (10 min left) and 00:20 (5 min left) are labelled.
    assert labels.tolist() == [0, 0, 1, 1, 0, 0]


def test_walk_forward_trains_each_fold_only_on_earlier_failures() -> None:
    statuses = ["NORMAL"] * 3 + ["BROKEN", "RECOVERING"] + ["NORMAL"] * 3
    statuses += ["BROKEN", "NORMAL", "NORMAL", "BROKEN", "RECOVERING", "NORMAL", "NORMAL"]
    index = pd.date_range("2018-04-01", periods=len(statuses), freq="h")
    events = failures(pd.Series(statuses, index=index))

    folds = walk_forward(events, end=index[-1] + pd.Timedelta("1h"))

    assert [fold.name for fold in folds] == ["failure 2", "failure 3", "after the last failure"]
    for fold in folds:
        assert fold.test_start < fold.test_end
        if fold.failure is not None:
            assert fold.test_start <= fold.failure < fold.test_end
            assert (events["failure"] < fold.test_start).sum() >= 1
    assert folds[0].test_start == events["back_to_normal"].iloc[0]
    assert folds[-1].failure is None
    assert folds[-1].test_end == index[-1] + pd.Timedelta("1h")
    # Consecutive folds touch without a gap or an overlap.
    for earlier, later in itertools.pairwise(folds):
        assert earlier.test_end == later.test_start


def test_walk_forward_needs_a_failure_to_train_on_and_one_to_test_on() -> None:
    index = pd.date_range("2018-04-01", periods=3, freq="h")
    events = failures(pd.Series(["NORMAL", "BROKEN", "NORMAL"], index=index))

    with pytest.raises(ValueError, match="at least one failure"):
        walk_forward(events, end=index[-1])
