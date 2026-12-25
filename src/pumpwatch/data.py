"""Getting the pump sensor data and finding the failures in it.

The data set is published on Kaggle (nphantawee/pump-sensor-data). Kaggle serves the files of
a public data set without a login, so the first run downloads them, checks the file against
the SHA-256 below, and keeps a copy in ``data/``. The data are not part of this repository.
"""

from __future__ import annotations

import hashlib
import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://www.kaggle.com/api/v1/datasets/download/nphantawee/pump-sensor-data"
FILE = "sensor.csv"
SHA256 = "436681c673264b6eff959a41e7cd7fcb313e5c747523d951361063482ac62331"

NORMAL, BROKEN, RECOVERING = "NORMAL", "BROKEN", "RECOVERING"


def sha256(path: Path) -> str:
    """The SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(directory: Path = Path("data"), url: str = URL, expected: str = SHA256) -> Path:
    """Path to the checked CSV; downloads and unpacks it on the first call.

    A file that is already there is used as it is, so a copy downloaded by hand from the
    Kaggle page works too. Either way its SHA-256 must match: a different file would give
    different numbers from the ones in the README.
    """
    path = directory / FILE
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(url, headers={"User-Agent": "pumpwatch"})
        with urllib.request.urlopen(request, timeout=300) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        partial = path.with_suffix(".part")
        with archive.open(FILE) as source, partial.open("wb") as target:
            shutil.copyfileobj(source, target)
        partial.replace(path)
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{path} has SHA-256 {actual}, expected {expected}")
    return path


def load(path: Path) -> pd.DataFrame:
    """The sensor readings, one row per minute, indexed by time, with the pump's status.

    Drops the unnamed row-number column and the sensors that never report a value.
    """
    frame = pd.read_csv(path, index_col="timestamp", parse_dates=["timestamp"])
    frame = frame.drop(columns=[column for column in frame.columns if column.startswith("Unnamed")])
    empty = [column for column in frame.columns if frame[column].isna().all()]
    return frame.drop(columns=empty)


def failures(status: pd.Series) -> pd.DataFrame:
    """One row per failure: when it happened and when the pump was back to normal.

    A failure is a run of ``BROKEN`` minutes, usually a single one; the recovery lasts until
    the next ``NORMAL`` minute (or the end of the data).
    """
    if not status.index.is_monotonic_increasing:
        raise ValueError("the status must be sorted by time")
    broken = status.eq(BROKEN)
    starts = status.index[broken & ~broken.shift(1, fill_value=False)]
    normal_times = status.index[status.eq(NORMAL)]
    rows = []
    for start in starts:
        after = normal_times[normal_times > start]
        back = after[0] if len(after) else status.index[-1]
        rows.append({"failure": start, "back_to_normal": back})
    table = pd.DataFrame(rows, columns=["failure", "back_to_normal"])
    table["downtime"] = table["back_to_normal"] - table["failure"]
    return table


def low_since(
    series: pd.Series, failure: pd.Timestamp, limit: float, lookback: pd.Timedelta
) -> pd.Timedelta | None:
    """How long before ``failure`` the readings had been below ``limit`` without a break.

    Looks at the readings in ``[failure - lookback, failure)``. Returns ``None`` if the last
    of them is not below the limit, and ``lookback`` if all of them are.
    """
    window = series[(series.index >= failure - lookback) & (series.index < failure)]
    below = window < limit
    if window.empty or not below.iloc[-1]:
        return None
    above = below.index[~below.to_numpy()]
    if len(above) == 0:
        return lookback
    first_low: pd.Timestamp = below.index[below.index > above[-1]][0]
    return pd.Timedelta(failure - first_low)
