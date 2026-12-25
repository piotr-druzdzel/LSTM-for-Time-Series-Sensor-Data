from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from pumpwatch import failures, fetch, load, low_since
from pumpwatch.data import sha256

CSV = """,timestamp,sensor_00,sensor_15,sensor_01,machine_status
0,2018-04-01 00:00:00,1.0,,5.0,NORMAL
1,2018-04-01 00:01:00,1.5,,,BROKEN
2,2018-04-01 00:02:00,,,4.0,RECOVERING
3,2018-04-01 00:03:00,2.0,,6.0,NORMAL
"""


def test_sha256_matches_hashlib(tmp_path: Path) -> None:
    path = tmp_path / "file.bin"
    path.write_bytes(b"pump" * 1000)

    assert sha256(path) == hashlib.sha256(b"pump" * 1000).hexdigest()


def test_fetch_downloads_unpacks_and_checks_the_file(tmp_path: Path) -> None:
    archive = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("sensor.csv", CSV)
    expected = hashlib.sha256(CSV.encode()).hexdigest()
    directory = tmp_path / "data"

    path = fetch(directory, url=archive.as_uri(), expected=expected)

    assert path == directory / "sensor.csv"
    assert path.read_text() == CSV
    assert not list(directory.glob("*.part"))


def test_fetch_uses_a_file_that_is_already_there_but_still_checks_it(tmp_path: Path) -> None:
    (tmp_path / "sensor.csv").write_text(CSV)

    assert fetch(tmp_path, url="unused://", expected=hashlib.sha256(CSV.encode()).hexdigest())
    with pytest.raises(ValueError, match="SHA-256"):
        fetch(tmp_path, url="unused://", expected="0" * 64)


def test_load_indexes_by_time_and_drops_the_row_numbers_and_empty_sensors(tmp_path: Path) -> None:
    path = tmp_path / "sensor.csv"
    path.write_text(CSV)

    frame = load(path)

    assert list(frame.columns) == ["sensor_00", "sensor_01", "machine_status"]
    assert isinstance(frame.index, pd.DatetimeIndex)
    assert frame.index[1] == pd.Timestamp("2018-04-01 00:01")


def status(values: list[str]) -> pd.Series:
    return pd.Series(values, index=pd.date_range("2018-04-01", periods=len(values), freq="min"))


def test_failures_finds_each_failure_and_the_end_of_its_repair() -> None:
    table = failures(
        status(["NORMAL", "BROKEN", "RECOVERING", "NORMAL", "BROKEN", "BROKEN", "RECOVERING"])
    )

    assert table["failure"].tolist() == [
        pd.Timestamp("2018-04-01 00:01"),
        pd.Timestamp("2018-04-01 00:04"),
    ]
    # The second failure never recovers: its repair lasts until the end of the data.
    assert table["back_to_normal"].tolist() == [
        pd.Timestamp("2018-04-01 00:03"),
        pd.Timestamp("2018-04-01 00:06"),
    ]
    assert table["downtime"].tolist() == [pd.Timedelta("2min"), pd.Timedelta("2min")]


def test_failures_needs_the_status_in_time_order() -> None:
    with pytest.raises(ValueError, match="sorted"):
        failures(status(["NORMAL", "BROKEN"]).iloc[::-1])


def test_low_since_measures_the_last_unbroken_run_below_the_limit() -> None:
    readings = pd.Series(
        [5.0, 5.0, 1.0, 5.0, 1.0, 1.0, 1.0],
        index=pd.date_range("2018-04-01", periods=7, freq="min"),
    )
    failure = pd.Timestamp("2018-04-01 00:07")

    assert low_since(readings, failure, 2.0, pd.Timedelta("1h")) == pd.Timedelta("3min")
    assert low_since(readings, failure, 2.0, pd.Timedelta("2min")) == pd.Timedelta("2min")
    assert low_since(readings, pd.Timestamp("2018-04-01 00:04"), 2.0, pd.Timedelta("1h")) is None
