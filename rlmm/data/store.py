"""Parquet store for normalized events, one file per UTC hour.

Layout: ``{root}/{source}/{ticker}/{YYYY-MM-DD}/{HH}.parquet``, where ``root`` is the
``normalized/`` directory and ``HH`` is the zero-padded UTC hour. Each file holds one column per
EVENT_DTYPE field with the same integer type, rows in event order.
"""

# pyarrow ships without type information
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from rlmm.data.schema import EVENT_DTYPE, empty_events
from rlmm.errors import DataFormatError

_Events = np.ndarray[tuple[int], np.dtype[np.void]]

_NS_PER_HOUR = 3_600 * 10**9
_EPOCH = date(1970, 1, 1)
_FIELDS: tuple[str, ...] = EVENT_DTYPE.names or ()
_SCHEMA = pa.schema([(name, pa.from_numpy_dtype(EVENT_DTYPE[name])) for name in _FIELDS])


def _day_dir(root: Path, source: str, ticker: str, day: date) -> Path:
    return Path(root) / source / ticker / day.isoformat()


def write_events(
    events: np.ndarray[Any, Any], root: Path, *, source: str, ticker: str, day: date
) -> list[Path]:
    """Write one day of events, replacing any hour files already stored for that day.

    Returns the written paths in time order (empty for empty input).

    Raises:
        DataFormatError: ``events`` is not a 1-D EVENT_DTYPE array, timestamps decrease, or an
            event falls outside the UTC date ``day``. Nothing is written or removed.
    """
    directory = _day_dir(root, source, ticker, day)
    if events.dtype != EVENT_DTYPE or events.ndim != 1:
        raise DataFormatError(
            str(directory), -1, f"expected a 1-D EVENT_DTYPE array, got {events.dtype}"
        )
    ts = events["ts_ns"]
    decreasing = np.flatnonzero(ts[1:] < ts[:-1])
    if decreasing.size:
        raise DataFormatError(str(directory), int(decreasing[0]) + 1, "non-monotonic timestamp")
    hours = ts // _NS_PER_HOUR  # hours since the epoch
    outside = np.flatnonzero(hours // 24 != (day - _EPOCH).days)
    if outside.size:
        raise DataFormatError(
            str(directory), int(outside[0]), f"event outside the UTC date {day.isoformat()}"
        )

    directory.mkdir(parents=True, exist_ok=True)
    for stale in directory.glob("*.parquet"):
        stale.unlink()

    paths: list[Path] = []
    if not len(events):
        return paths
    values, starts = np.unique(hours, return_index=True)
    ends = [*starts[1:].tolist(), len(events)]
    for hour, start, end in zip(values.tolist(), starts.tolist(), ends, strict=True):
        chunk = events[start:end]
        columns = [pa.array(np.ascontiguousarray(chunk[name])) for name in _FIELDS]
        path = directory / f"{hour % 24:02d}.parquet"
        pq.write_table(pa.Table.from_arrays(columns, schema=_SCHEMA), path)
        paths.append(path)
    return paths


def _read_chunk(path: Path) -> _Events:
    try:
        table = pq.ParquetFile(path).read()
    except (OSError, pa.ArrowException) as exc:
        raise DataFormatError(str(path), -1, f"cannot read Parquet file: {exc}") from exc
    if not table.schema.equals(_SCHEMA):
        raise DataFormatError(str(path), -1, f"unexpected schema: {table.schema}")
    if any(column.null_count for column in table.columns):
        raise DataFormatError(str(path), -1, "null values in event columns")
    events = empty_events(table.num_rows)
    for name in _FIELDS:
        events[name] = table.column(name).to_numpy()
    return events


def iter_events(root: Path, *, source: str, ticker: str, day: date) -> Iterator[_Events]:
    """Yield one EVENT_DTYPE array per stored UTC hour, in time order.

    Raises:
        DataFormatError: the day has no files, or a file is unreadable or has the wrong schema.
    """
    directory = _day_dir(root, source, ticker, day)
    paths = sorted(directory.glob("*.parquet"))
    if not paths:
        raise DataFormatError(str(directory), -1, "no event files for this day")
    for path in paths:
        yield _read_chunk(path)


def file_sha256(path: Path) -> str:
    """Hex SHA-256 digest of the file's bytes."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
