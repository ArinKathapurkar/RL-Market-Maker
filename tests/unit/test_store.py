"""Tests for the Parquet event store (T8b).

Layout: one file per UTC hour at ``{root}/{source}/{ticker}/{YYYY-MM-DD}/{HH}.parquet``, with a
zero-padded two-digit UTC hour. ``root`` is the ``normalized/`` directory itself.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rlmm.data import store
from rlmm.data.schema import ASK, BID, EVENT_DTYPE, Action, empty_events
from rlmm.errors import DataFormatError

DAY = date(2012, 6, 21)
NS_PER_HOUR = 3_600 * 10**9


def _hour_ns(hour: int, day: date = DAY) -> int:
    return int(datetime(day.year, day.month, day.day, hour, tzinfo=UTC).timestamp()) * 10**9


def _events(ts: list[int], seed: int = 7) -> np.ndarray:
    """Events at the given timestamps with seeded values in every other field."""
    rng = np.random.default_rng(seed)
    n = len(ts)
    ev = empty_events(n)
    ev["ts_ns"] = ts
    ev["side"] = rng.choice([BID, ASK], size=n)
    ev["price_ticks"] = rng.integers(1, 100_000, size=n)
    ev["size"] = rng.integers(1, 5_000, size=n)
    ev["order_id"] = rng.integers(-1_000, 10**12, size=n)
    ev["action"] = rng.integers(0, len(Action), size=n)
    ev["agg_group"] = rng.integers(-1, 50, size=n)
    return ev


def _three_hours() -> np.ndarray:
    """Events in UTC hours 13, 14 and 16 (15 is empty), including both hour boundaries."""
    return _events(
        [
            _hour_ns(13) + 1_800 * 10**9,
            _hour_ns(14) - 1,  # last ns of hour 13
            _hour_ns(14),  # first ns of hour 14
            _hour_ns(14) + 5,
            _hour_ns(14) + 5,
            _hour_ns(16) + 1,
        ]
    )


def _write(events: np.ndarray, root: Path, ticker: str = "SYNTH", day: date = DAY) -> list[Path]:
    return store.write_events(events, root, source="lobster", ticker=ticker, day=day)


def _read(root: Path, ticker: str = "SYNTH", day: date = DAY) -> list[np.ndarray]:
    return list(store.iter_events(root, source="lobster", ticker=ticker, day=day))


def _assert_identical(got: np.ndarray, want: np.ndarray) -> None:
    assert got.dtype == EVENT_DTYPE
    assert got.shape == want.shape
    np.testing.assert_array_equal(got, want)


# ---------------------------------------------------------------- layout
def test_one_file_per_utc_hour_at_the_partitioned_path(tmp_path: Path) -> None:
    paths = _write(_three_hours(), tmp_path)
    day_dir = tmp_path / "lobster" / "SYNTH" / "2012-06-21"
    assert paths == [day_dir / f"{h}.parquet" for h in ("13", "14", "16")]
    assert sorted(tmp_path.rglob("*.parquet")) == paths


def test_source_and_ticker_partition_the_path(tmp_path: Path) -> None:
    paths = store.write_events(
        _events([_hour_ns(14)]), tmp_path, source="databento", ticker="MSFT", day=DAY
    )
    assert paths == [tmp_path / "databento" / "MSFT" / "2012-06-21" / "14.parquet"]


# ---------------------------------------------------------------- round trip
def test_round_trip_is_identical_including_dtype(tmp_path: Path) -> None:
    events = _three_hours()
    _write(events, tmp_path)
    _assert_identical(np.concatenate(_read(tmp_path)), events)


def test_round_trip_preserves_extreme_values(tmp_path: Path) -> None:
    events = empty_events(2)
    events["ts_ns"] = _hour_ns(14)
    i64 = np.iinfo(np.int64)
    for name in ("price_ticks", "size", "order_id", "agg_group"):
        events[name] = [i64.min, i64.max]
    events["side"] = [ASK, BID]
    events["action"] = [Action.ADD, Action.HALT]
    _write(events, tmp_path)
    (chunk,) = _read(tmp_path)
    _assert_identical(chunk, events)


def test_round_trip_single_event(tmp_path: Path) -> None:
    events = _events([_hour_ns(14) + 123_456_789])
    assert len(_write(events, tmp_path)) == 1
    (chunk,) = _read(tmp_path)
    _assert_identical(chunk, events)


def test_same_timestamp_events_keep_their_order(tmp_path: Path) -> None:
    events = _events([_hour_ns(14)] * 200)
    events["order_id"] = np.arange(200)[::-1]  # any re-sort by value would show
    _write(events, tmp_path)
    (chunk,) = _read(tmp_path)
    _assert_identical(chunk, events)


def test_empty_input_writes_nothing(tmp_path: Path) -> None:
    assert _write(empty_events(0), tmp_path) == []
    assert list(tmp_path.rglob("*.parquet")) == []


# ---------------------------------------------------------------- streaming
def test_iter_events_yields_one_chunk_per_hour_in_time_order(tmp_path: Path) -> None:
    events = _three_hours()
    _write(events, tmp_path)
    chunks = store.iter_events(tmp_path, source="lobster", ticker="SYNTH", day=DAY)
    assert isinstance(chunks, Iterator)
    got = list(chunks)
    assert [len(c) for c in got] == [2, 3, 1]
    for chunk, want in zip(got, (events[:2], events[2:5], events[5:]), strict=True):
        _assert_identical(chunk, want)


def test_chunk_order_is_by_hour_from_single_digit_to_double_digit(tmp_path: Path) -> None:
    events = _events([_hour_ns(8), _hour_ns(9), _hour_ns(10), _hour_ns(20)])
    paths = _write(events, tmp_path)
    assert [p.name for p in paths] == ["08.parquet", "09.parquet", "10.parquet", "20.parquet"]
    chunks = _read(tmp_path)
    assert [int(c["ts_ns"][0]) // NS_PER_HOUR % 24 for c in chunks] == [8, 9, 10, 20]


def test_days_and_tickers_do_not_mix(tmp_path: Path) -> None:
    next_day = date(2012, 6, 22)
    a = _events([_hour_ns(14)], seed=1)
    b = _events([_hour_ns(14, next_day)], seed=2)
    c = _events([_hour_ns(15)], seed=3)
    _write(a, tmp_path)
    _write(b, tmp_path, day=next_day)
    _write(c, tmp_path, ticker="MSFT")
    _assert_identical(np.concatenate(_read(tmp_path)), a)
    _assert_identical(np.concatenate(_read(tmp_path, day=next_day)), b)
    _assert_identical(np.concatenate(_read(tmp_path, ticker="MSFT")), c)


# ---------------------------------------------------------------- errors
@pytest.mark.parametrize(
    ("source", "ticker", "day"),
    [
        ("lobster", "SYNTH", date(2012, 6, 22)),
        ("lobster", "MSFT", DAY),
        ("databento", "SYNTH", DAY),
    ],
)
def test_missing_day_raises_data_format_error(
    tmp_path: Path, source: str, ticker: str, day: date
) -> None:
    _write(_events([_hour_ns(14)]), tmp_path)
    with pytest.raises(DataFormatError):
        list(store.iter_events(tmp_path, source=source, ticker=ticker, day=day))


def test_empty_day_directory_raises_data_format_error(tmp_path: Path) -> None:
    (tmp_path / "lobster" / "SYNTH" / "2012-06-21").mkdir(parents=True)
    with pytest.raises(DataFormatError):
        _read(tmp_path)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros(3, dtype=np.int64),
        np.zeros(3, dtype=[("ts_ns", np.int64), ("price_ticks", np.int64)]),
        np.zeros(
            3,
            dtype=[
                (name, np.float64 if name == "price_ticks" else EVENT_DTYPE[name])
                for name in EVENT_DTYPE.names or ()
            ],
        ),
    ],
    ids=["plain-array", "missing-fields", "float-price"],
)
def test_write_rejects_a_wrong_schema(tmp_path: Path, bad: np.ndarray) -> None:
    with pytest.raises(DataFormatError):
        _write(bad, tmp_path)
    assert list(tmp_path.rglob("*.parquet")) == []


def test_read_rejects_a_file_with_the_wrong_schema(tmp_path: Path) -> None:
    (path,) = _write(_events([_hour_ns(14)]), tmp_path)
    pq.write_table(pa.table({"ts_ns": [_hour_ns(14)], "price": [1.5]}), path)
    with pytest.raises(DataFormatError):
        _read(tmp_path)


# ---------------------------------------------------------------- hashing
def test_file_sha256_is_the_hex_digest_of_the_file_bytes(tmp_path: Path) -> None:
    path = tmp_path / "blob.bin"
    data = np.random.default_rng(3).bytes(3 * 1024 * 1024 + 17)  # larger than one read block
    path.write_bytes(data)
    assert store.file_sha256(path) == hashlib.sha256(data).hexdigest()


def test_file_sha256_of_an_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty"
    path.write_bytes(b"")
    assert store.file_sha256(path) == hashlib.sha256(b"").hexdigest()


def test_file_sha256_is_stable_and_content_sensitive(tmp_path: Path) -> None:
    (path,) = _write(_events([_hour_ns(14)], seed=1), tmp_path)
    first = store.file_sha256(path)
    assert store.file_sha256(path) == first
    copy = tmp_path / "renamed.copy"
    copy.write_bytes(path.read_bytes())
    assert store.file_sha256(copy) == first  # depends on content, not name or mtime
    copy.write_bytes(path.read_bytes() + b"\0")
    assert store.file_sha256(copy) != first
