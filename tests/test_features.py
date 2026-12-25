from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pumpwatch import change_score, lagged_features, recent_median, robust_scale, sequences


def grid(values: dict[str, list[float]], freq: str = "5min") -> pd.DataFrame:
    length = len(next(iter(values.values())))
    return pd.DataFrame(values, index=pd.date_range("2018-04-01", periods=length, freq=freq))


def test_lagged_features_are_the_value_the_trailing_mean_and_the_change_from_it() -> None:
    sensors = grid({"a": [1.0, 2.0, 3.0, 6.0]})

    features = lagged_features(sensors, ["10min"])

    assert list(features.columns) == ["a__now", "a__mean_10min", "a__delta_10min"]
    assert features["a__mean_10min"].tolist() == [1.0, 1.5, 2.5, 4.5]
    assert features["a__delta_10min"].tolist() == [0.0, 0.5, 0.5, 1.5]


def test_lagged_features_never_look_into_the_future() -> None:
    rng = np.random.default_rng(0)
    sensors = grid({"a": rng.normal(size=50).tolist(), "b": rng.normal(size=50).tolist()})
    changed = sensors.copy()
    changed.iloc[30:] += 100.0

    before = lagged_features(sensors, ["15min", "1h"]).iloc[:30]
    after = lagged_features(changed, ["15min", "1h"]).iloc[:30]

    pd.testing.assert_frame_equal(before, after)


def test_lagged_features_need_a_time_index() -> None:
    with pytest.raises(TypeError, match="DatetimeIndex"):
        lagged_features(pd.DataFrame({"a": [1.0]}), ["1h"])


def test_robust_scale_falls_back_when_a_sensor_hardly_moves() -> None:
    train = pd.DataFrame(
        {
            "moving": [0.0, 1.0, 2.0, 3.0, 4.0],
            "rare_blip": [0.0, 0.0, 0.0, 0.0, 5.0],  # IQR 0, standard deviation not
            "flat": [7.0] * 5,  # IQR 0 and standard deviation 0
        }
    )

    centre, spread = robust_scale(train)

    assert centre.tolist() == [2.0, 0.0, 7.0]
    assert spread["moving"] == 2.0
    assert spread["rare_blip"] == pytest.approx(train["rare_blip"].std())
    assert spread["flat"] == 1.0


def test_recent_median_skips_the_gap_and_the_times_the_pump_was_down() -> None:
    sensors = grid({"a": [1.0, 2.0, 100.0, 4.0, 5.0, 6.0]})
    normal = pd.Series([True, True, False, True, True, True], index=sensors.index)

    reference = recent_median(sensors, normal, span="15min", gap="5min")

    # Each row sees the three rows that ended one step earlier, without the reading of 100.
    assert reference["a"].tolist()[1:] == [1.0, 1.5, 1.5, 3.0, 4.5]


def test_recent_median_needs_a_regular_grid() -> None:
    sensors = pd.DataFrame({"a": [1.0, 2.0]}, index=pd.to_datetime(["2018-04-01", "2018-04-03"]))

    with pytest.raises(TypeError, match="fixed frequency"):
        recent_median(sensors, pd.Series([True, True], index=sensors.index), "1D", "1h")


def test_change_score_is_high_only_when_several_sensors_move_at_once() -> None:
    sensors = grid({"a": [0.0, 9.0, 9.0], "b": [0.0, 0.0, 6.0], "c": [0.0, 0.0, 3.0]})
    reference = sensors * 0.0
    spread = pd.Series({"a": 1.0, "b": 2.0, "c": 1.0})

    assert change_score(sensors, reference, spread, agreeing=1).tolist() == [0.0, 9.0, 9.0]
    assert change_score(sensors, reference, spread, agreeing=2).tolist() == [0.0, 0.0, 3.0]
    with pytest.raises(ValueError, match="agreeing"):
        change_score(sensors, reference, spread, agreeing=4)


def test_change_score_treats_a_missing_reading_as_no_change() -> None:
    sensors = grid({"a": [np.nan, 4.0]})

    score = change_score(sensors, sensors * 0.0, pd.Series({"a": 1.0}), agreeing=1)

    assert score.tolist() == [0.0, 4.0]


def test_sequences_stack_the_rows_that_end_at_each_position() -> None:
    values = np.arange(12, dtype=float).reshape(6, 2)

    stacked = sequences(values, np.array([1, 5]), length=3)

    assert stacked.shape == (2, 3, 2)
    np.testing.assert_array_equal(stacked[1], values[3:6])
    # Too early for a full window: padded with the first row.
    np.testing.assert_array_equal(stacked[0], values[[0, 0, 1]])


@pytest.mark.parametrize(("values", "length"), [(np.zeros(3), 2), (np.zeros((3, 2)), 0)])
def test_sequences_reject_bad_input(values: np.ndarray, length: int) -> None:
    with pytest.raises(ValueError):
        sequences(values, np.array([0]), length)
