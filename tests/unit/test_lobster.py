"""Tests for the LOBSTER loader (T7): seeding, level resync, unknown IDs, error paths.

Orderbook row k is the book *after* message k. Most hand-crafted days therefore open with a
hidden execution (type 5), which changes nothing, so the first row is exactly the seed book.

The event stream is checked the way a downstream book consumes it (``_apply``): every
reduction names a live order and removes the record's size, and no ADD reuses a live order ID.
``CANCEL_FULL`` removes all of a known order; against an aggregate (negative ID) it may leave
size behind, because one unknown order's full cancel is only part of the aggregate.
"""

from __future__ import annotations

import inspect
import logging
import re
import shutil
from collections.abc import Callable, Sequence
from dataclasses import FrozenInstanceError
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
import yaml

from rlmm.data import lobster, store
from rlmm.data.schema import ASK, BID, EVENT_DTYPE, Action, lobster_ts_to_ns
from rlmm.errors import DataFormatError

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "synthetic"
FIXTURE_MSG = FIXTURE_DIR / "SYNTH_2012-06-21_34200_57600_message_10.csv"
FIXTURE_OB = FIXTURE_DIR / "SYNTH_2012-06-21_34200_57600_orderbook_10.csv"

DAY = date(2012, 6, 21)
TICK = Decimal("0.01")
UNIT = 100  # LOBSTER price units ($ x 1e4) per tick
ASK_DUMMY = 9_999_999_999
BID_DUMMY = -9_999_999_999
SEED_EVENT_ROWS = (-1, 0)

Levels = Sequence[tuple[int, int]]  # [(price_ticks, size), ...], best first
Msg = tuple[str, int, int, int, int, int]  # time, type, order_id, size, price_ticks, direction
Book = dict[tuple[int, int], dict[int, int]]  # (side, price_ticks) -> {order_id: size}


# ---------------------------------------------------------------- file helpers
def _msg(t: str, mtype: int, oid: int, size: int, ticks: int, direction: int) -> Msg:
    return (t, mtype, oid, size, ticks, direction)


def _noop(t: str = "34200.000000001") -> Msg:
    """Hidden execution: a message that leaves the visible book unchanged."""
    return _msg(t, 5, 0, 1, 10_000, BID)


def _row(bids: Levels, asks: Levels, levels: int) -> str:
    cells: list[int] = []
    for i in range(levels):
        cells += [asks[i][0] * UNIT, asks[i][1]] if i < len(asks) else [ASK_DUMMY, 0]
        cells += [bids[i][0] * UNIT, bids[i][1]] if i < len(bids) else [BID_DUMMY, 0]
    return ",".join(str(c) for c in cells)


def _msg_line(m: Msg) -> str:
    t, mtype, oid, size, ticks, direction = m
    # type 7 carries a status code (-1, 0, 1) in the price column, not a price
    price = ticks if mtype == 7 else ticks * UNIT
    return f"{t},{mtype},{oid},{size},{price},{direction}"


def _write_lines(
    tmp_path: Path, msg_lines: Sequence[str], ob_lines: Sequence[str]
) -> tuple[Path, Path]:
    msg_path = tmp_path / "T_2012-06-21_34200_57600_message_2.csv"
    ob_path = tmp_path / "T_2012-06-21_34200_57600_orderbook_2.csv"
    msg_path.write_text("".join(line + "\n" for line in msg_lines))
    ob_path.write_text("".join(line + "\n" for line in ob_lines))
    return msg_path, ob_path


def _write(tmp_path: Path, steps: Sequence[tuple[Msg, Levels, Levels]]) -> tuple[Path, Path]:
    """Write a 2-level day from (message, bids after it, asks after it) steps."""
    return _write_lines(
        tmp_path,
        [_msg_line(m) for m, _, _ in steps],
        [_row(bids, asks, 2) for _, bids, asks in steps],
    )


def _load(paths: tuple[Path, Path], levels: int = 2) -> lobster.LobsterDay:
    return lobster.load_lobster_day(*paths, trading_date=DAY, tick_size=TICK, levels=levels)


def _ns(t: str) -> int:
    return lobster_ts_to_ns(Decimal(t), DAY)


# ---------------------------------------------------------------- event helpers
def _apply(book: Book, ev: np.void) -> None:
    """Apply one normalized event, rejecting anything a downstream book could not apply."""
    action = Action(int(ev["action"]))
    if action in (Action.EXEC_HIDDEN, Action.HALT):
        return
    assert action in (Action.ADD, Action.CANCEL_PARTIAL, Action.CANCEL_FULL, Action.EXEC_VISIBLE)
    key = (int(ev["side"]), int(ev["price_ticks"]))
    oid, size = int(ev["order_id"]), int(ev["size"])
    assert size > 0, f"non-positive size in {ev}"
    if action == Action.ADD:
        assert all(oid not in level for level in book.values()), f"ADD reuses live id: {ev}"
        book.setdefault(key, {})[oid] = size
        return
    level = book.get(key, {})
    assert oid in level, f"reduction of an order that is not resting there: {ev}"
    assert size <= level[oid], f"reduction exceeds resting size {level[oid]}: {ev}"
    if action == Action.CANCEL_FULL and oid > 0:
        assert size == level[oid], f"CANCEL_FULL leaves size behind (resting {level[oid]}): {ev}"
    level[oid] -= size
    if level[oid] == 0:
        del level[oid]
    if not level:
        del book[key]


def _top(book: Book, side: int, n: int) -> list[tuple[int, int]]:
    prices = sorted((p for s, p in book if s == side), reverse=side == BID)[:n]
    return [(p, sum(book[side, p].values())) for p in prices]


def _file_levels(row: np.ndarray, side: int) -> list[tuple[int, int]]:
    base = 0 if side == ASK else 2
    dummy = ASK_DUMMY if side == ASK else BID_DUMMY
    out: list[tuple[int, int]] = []
    for i in range(base, len(row), 4):
        price = int(row[i])
        if price != dummy:
            assert price % UNIT == 0
            out.append((price // UNIT, int(row[i + 1])))
    return out


def _replay_and_check(day: lobster.LobsterDay, ob_path: Path, levels: int) -> None:
    """After all events of message row i, the book's top N equals orderbook row i."""
    ob = np.atleast_2d(np.loadtxt(ob_path, delimiter=",", dtype=np.int64))
    events, event_row = day.events, day.event_row
    assert np.all(np.diff(event_row) >= 0), "events are not in message order"
    book: Book = {}
    k = 0
    for i in range(len(ob)):
        while k < len(events) and event_row[k] <= i:
            _apply(book, events[k])
            k += 1
        for side in (BID, ASK):
            assert _top(book, side, levels) == _file_levels(ob[i], side), f"row {i} side {side}"
    assert k == len(events)


def _tuples(events: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """(action, side, price_ticks, size, order_id) per event."""
    return [
        (
            int(e["action"]),
            int(e["side"]),
            int(e["price_ticks"]),
            int(e["size"]),
            int(e["order_id"]),
        )
        for e in events
    ]


def _split_at_noop(day: lobster.LobsterDay) -> tuple[np.ndarray, np.ndarray]:
    """(seed events, events after the opening hidden execution)."""
    hidden = np.flatnonzero(day.events["action"] == Action.EXEC_HIDDEN)
    assert len(hidden) >= 1
    i = int(hidden[0])
    return day.events[:i], day.events[i + 1 :]


def _agg_ids(seeds: np.ndarray) -> dict[tuple[int, int], int]:
    return {(int(e["side"]), int(e["price_ticks"])): int(e["order_id"]) for e in seeds}


BIDS: Levels = [(10_000, 500), (9_999, 300)]
ASKS: Levels = [(10_002, 400), (10_003, 200)]


# ---------------------------------------------------------------- result shape
def test_result_is_frozen_dataclass_with_event_dtype(tmp_path: Path) -> None:
    paths = _write(tmp_path, [(_noop(), BIDS, ASKS)])
    day = _load(paths)
    assert isinstance(day, lobster.LobsterDay)
    assert day.events.dtype == EVENT_DTYPE
    assert np.issubdtype(day.event_row.dtype, np.integer)
    assert day.event_row.shape == day.events.shape
    assert len(day.snapshots) == 1  # one per message row
    assert np.all(day.events["agg_group"] == -1)  # grouping belongs to T9
    with pytest.raises(FrozenInstanceError):
        day.events = day.events  # type: ignore[misc]


# ---------------------------------------------------------------- seeding
def test_seed_events_precede_first_message_with_aggregate_ids(tmp_path: Path) -> None:
    day = _load(_write(tmp_path, [(_noop("34200.5"), BIDS, ASKS)]))
    seeds, rest = _split_at_noop(day)
    assert len(rest) == 0
    assert sorted((s, p, q) for _, s, p, q, _ in _tuples(seeds)) == sorted(
        [(BID, 10_000, 500), (BID, 9_999, 300), (ASK, 10_002, 400), (ASK, 10_003, 200)]
    )
    assert np.all(seeds["action"] == Action.ADD)
    assert np.all(seeds["order_id"] < 0)
    assert len(set(seeds["order_id"].tolist())) == 4
    assert np.all(seeds["ts_ns"] <= _ns("34200.5"))
    assert all(int(r) in SEED_EVENT_ROWS for r in day.event_row[: len(seeds)])


def test_dummy_levels_are_not_seeded(tmp_path: Path) -> None:
    day = _load(_write(tmp_path, [(_noop(), [(10_000, 500)], [])]))
    seeds, _ = _split_at_noop(day)
    assert [(s, p, q) for _, s, p, q, _ in _tuples(seeds)] == [(BID, 10_000, 500)]


def test_visible_first_message_is_not_double_counted(tmp_path: Path) -> None:
    """Row 0 already includes message 0, so seeding must not count that order twice."""
    add = _msg("34200.1", 1, 11, 50, 10_000, BID)
    paths = _write(tmp_path, [(add, [(10_000, 550), (9_999, 300)], ASKS)])
    day = _load(paths)
    _replay_and_check(day, paths[1], 2)


# ---------------------------------------------------------------- timestamps and type map
def test_timestamps_are_exact_utc_ns(tmp_path: Path) -> None:
    t0, t1 = "34200.000000001", "34200.000000003"
    add = _msg(t1, 1, 11, 50, 10_000, BID)
    day = _load(
        _write(tmp_path, [(_noop(t0), BIDS, ASKS), (add, [(10_000, 550), (9_999, 300)], ASKS)])
    )
    _, rest = _split_at_noop(day)
    hidden = day.events[day.events["action"] == Action.EXEC_HIDDEN]
    # 2012-06-21 09:30:00 EDT is 13:30:00 UTC
    assert int(hidden["ts_ns"][0]) == 1_340_285_400_000_000_001
    assert rest["ts_ns"].tolist() == [_ns(t1)]


def test_equal_timestamps_are_allowed_and_keep_file_order(tmp_path: Path) -> None:
    t = "34201.25"
    a = _msg(t, 1, 11, 50, 10_000, BID)
    b = _msg(t, 1, 12, 60, 10_002, ASK)
    day = _load(
        _write(
            tmp_path,
            [
                (_noop(), BIDS, ASKS),
                (a, [(10_000, 550), (9_999, 300)], ASKS),
                (b, [(10_000, 550), (9_999, 300)], [(10_002, 460), (10_003, 200)]),
            ],
        )
    )
    _, rest = _split_at_noop(day)
    assert rest["order_id"].tolist() == [11, 12]
    assert rest["ts_ns"].tolist() == [_ns(t), _ns(t)]
    assert day.event_row[-2:].tolist() == [1, 2]


def test_known_order_lifecycle_maps_types_and_keeps_ids(tmp_path: Path) -> None:
    other = [(9_999, 300)]
    paths = _write(
        tmp_path,
        [
            (_noop(), BIDS, ASKS),
            (_msg("34201", 1, 11, 100, 10_000, BID), [(10_000, 600), *other], ASKS),
            (_msg("34202", 2, 11, 30, 10_000, BID), [(10_000, 570), *other], ASKS),
            (_msg("34203", 4, 11, 20, 10_000, BID), [(10_000, 550), *other], ASKS),
            (_msg("34204", 3, 11, 50, 10_000, BID), [(10_000, 500), *other], ASKS),
        ],
    )
    day = _load(paths)
    _, rest = _split_at_noop(day)
    assert _tuples(rest) == [
        (Action.ADD, BID, 10_000, 100, 11),
        (Action.CANCEL_PARTIAL, BID, 10_000, 30, 11),
        (Action.EXEC_VISIBLE, BID, 10_000, 20, 11),
        (Action.CANCEL_FULL, BID, 10_000, 50, 11),
    ]
    assert day.event_row[-4:].tolist() == [1, 2, 3, 4]
    _replay_and_check(day, paths[1], 2)


def test_hidden_execution_keeps_side_price_size_and_leaves_depth(tmp_path: Path) -> None:
    hidden = _msg("34201", 5, 0, 77, 10_001, ASK)
    paths = _write(tmp_path, [(_noop(), BIDS, ASKS), (hidden, BIDS, ASKS)])
    day = _load(paths)
    _, rest = _split_at_noop(day)
    assert [t[:4] for t in _tuples(rest)] == [(Action.EXEC_HIDDEN, ASK, 10_001, 77)]
    _replay_and_check(day, paths[1], 2)


def test_type_6_is_dropped_with_a_log_record(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cross = _msg("34201", 6, 0, 500, 10_000, BID)
    add = _msg("34202", 1, 11, 50, 10_000, BID)
    paths = _write(
        tmp_path,
        [
            (_noop(), BIDS, ASKS),
            (cross, BIDS, ASKS),
            (add, [(10_000, 550), (9_999, 300)], ASKS),
        ],
    )
    with caplog.at_level(logging.DEBUG):
        day = _load(paths)
    _, rest = _split_at_noop(day)
    assert _tuples(rest) == [(Action.ADD, BID, 10_000, 50, 11)]
    assert day.event_row[-1] == 2  # event_row indexes message rows, dropped ones included
    assert 1 not in day.event_row.tolist()
    messages = [r.getMessage() for r in caplog.records if r.name.startswith("rlmm")]
    assert any(re.search(r"cross|type\W*6", m, re.IGNORECASE) for m in messages), messages


@pytest.mark.parametrize("status", [-1, 0, 1])
def test_type_7_maps_to_halt(tmp_path: Path, status: int) -> None:
    halt = _msg("34201", 7, 0, 0, status, ASK)  # status code, not a tick price
    paths = _write(tmp_path, [(_noop(), BIDS, ASKS), (halt, BIDS, ASKS)])
    day = _load(paths)
    _, rest = _split_at_noop(day)
    assert rest["action"].tolist() == [Action.HALT]
    assert rest["ts_ns"].tolist() == [_ns("34201")]
    assert day.event_row[-1] == 1


# ---------------------------------------------------------------- unknown order IDs
@pytest.mark.parametrize(
    ("mtype", "actions"),
    [
        (2, (Action.CANCEL_PARTIAL,)),
        # part of the aggregate remains, so either cancel action is applicable
        (3, (Action.CANCEL_PARTIAL, Action.CANCEL_FULL)),
        (4, (Action.EXEC_VISIBLE,)),
    ],
)
def test_unknown_id_debits_that_prices_aggregate(
    tmp_path: Path, mtype: int, actions: tuple[Action, ...]
) -> None:
    msg = _msg("34201", mtype, 999, 120, 10_002, ASK)
    after = [(10_002, 280), (10_003, 200)]
    paths = _write(tmp_path, [(_noop(), BIDS, ASKS), (msg, BIDS, after)])
    day = _load(paths)
    seeds, rest = _split_at_noop(day)
    agg = _agg_ids(seeds)[ASK, 10_002]
    assert [t[1:] for t in _tuples(rest)] == [(ASK, 10_002, 120, agg)]
    assert int(rest["action"][0]) in actions
    _replay_and_check(day, paths[1], 2)


def test_unknown_id_full_delete_of_whole_aggregate(tmp_path: Path) -> None:
    msg = _msg("34201", 3, 999, 500, 10_000, BID)
    paths = _write(tmp_path, [(_noop(), BIDS, ASKS), (msg, [(9_999, 300)], ASKS)])
    day = _load(paths)
    seeds, rest = _split_at_noop(day)
    agg = _agg_ids(seeds)[BID, 10_000]
    assert _tuples(rest) == [(Action.CANCEL_FULL, BID, 10_000, 500, agg)]
    _replay_and_check(day, paths[1], 2)


def test_unknown_id_debit_leaves_known_orders_alone(tmp_path: Path) -> None:
    other = [(9_999, 300)]
    paths = _write(
        tmp_path,
        [
            (_noop(), BIDS, ASKS),
            (_msg("34201", 1, 11, 100, 10_000, BID), [(10_000, 600), *other], ASKS),
            (_msg("34202", 4, 999, 500, 10_000, BID), [(10_000, 100), *other], ASKS),
            (_msg("34203", 3, 11, 100, 10_000, BID), other, ASKS),
        ],
    )
    day = _load(paths)
    seeds, rest = _split_at_noop(day)
    agg = _agg_ids(seeds)[BID, 10_000]
    assert [(t[0], t[4]) for t in _tuples(rest)][:2] == [
        (Action.ADD, 11),
        (Action.EXEC_VISIBLE, agg),
    ]
    assert _tuples(rest)[-1] == (Action.CANCEL_FULL, BID, 10_000, 100, 11)
    _replay_and_check(day, paths[1], 2)


def test_unknown_id_beyond_visible_levels_yields_an_applicable_stream(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """No aggregate exists for a never-seen price, so nothing may reference one."""
    msg = _msg("34201", 3, 999, 40, 9_990, BID)
    paths = _write(tmp_path, [(_noop(), BIDS, ASKS), (msg, BIDS, ASKS)])
    with caplog.at_level(logging.DEBUG):
        day = _load(paths)
    _replay_and_check(day, paths[1], 2)
    messages = [r.getMessage() for r in caplog.records if r.name.startswith("rlmm")]
    assert any("unknown" in m.lower() for m in messages), messages


# ---------------------------------------------------------------- departed, then returned
Step = tuple[Msg, Levels, Levels]


def _departed_and_returned() -> list[Step]:
    """Bid 9999 drops out of the top 2 (row 1), then returns and matches again (row 2)."""
    return [
        (_noop(), BIDS, ASKS),
        (_msg("34201", 1, 12, 10, 10_001, BID), [(10_001, 10), (10_000, 500)], ASKS),
        (_msg("34202", 3, 12, 10, 10_001, BID), BIDS, ASKS),
    ]


def _added_after_return() -> list[Step]:
    """Order 20 (100 shares) joins 9999 at row 3, while the price is visible."""
    add = _msg("34203", 1, 20, 100, 9_999, BID)
    return [*_departed_and_returned(), (add, [(10_000, 500), (9_999, 400)], ASKS)]


def test_returned_price_accepts_consistent_messages_without_warnings(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    execute = _msg("34204", 4, 20, 100, 9_999, BID)
    paths = _write(tmp_path, [*_added_after_return(), (execute, BIDS, ASKS)])
    with caplog.at_level(logging.DEBUG):
        day = _load(paths)
    _replay_and_check(day, paths[1], 2)
    assert _warnings(caplog) == []


def test_returned_level_vanishing_without_a_message_raises(tmp_path: Path) -> None:
    gone = (_noop("34203"), [(10_000, 500)], ASKS)
    paths = _write(tmp_path, [*_departed_and_returned(), gone])
    _expect_error(paths, paths, 3)


@pytest.mark.parametrize("mtype", [2, 3, 4])
def test_order_added_after_return_cannot_be_oversized(tmp_path: Path, mtype: int) -> None:
    msg = _msg("34204", mtype, 20, 150, 9_999, BID)  # order 20 holds only 100
    after = [(10_000, 500), (9_999, 250)]
    paths = _write(tmp_path, [*_added_after_return(), (msg, after, ASKS)])
    _expect_error(paths, paths, 4)


def test_order_added_after_return_full_cancel_must_match_its_size(tmp_path: Path) -> None:
    msg = _msg("34204", 3, 20, 60, 9_999, BID)  # order 20 holds 100
    after = [(10_000, 500), (9_999, 340)]
    paths = _write(tmp_path, [*_added_after_return(), (msg, after, ASKS)])
    _expect_error(paths, paths, 4)


def test_crossing_add_never_purges_volume_verified_since_return(tmp_path: Path) -> None:
    clear_best = _msg("34203", 3, 999, 500, 10_000, BID)  # 9999 becomes the best bid
    crossing = _msg("34204", 1, 13, 10, 9_999, ASK)
    paths = _write(
        tmp_path,
        [
            *_departed_and_returned(),
            (clear_best, [(9_999, 300), (9_998, 250)], ASKS),
            (crossing, [(9_998, 250)], [(9_999, 10), (10_002, 400)]),  # no message for 300
        ],
    )
    _expect_error(paths, paths, 4)


# ---------------------------------------------------------------- resync only beyond range
def test_new_best_price_with_unexplained_size_raises(tmp_path: Path) -> None:
    add = _msg("34201", 1, 11, 50, 10_001, BID)
    after = [(10_001, 80), (10_000, 500)]
    paths = _write(tmp_path, [(_noop(), BIDS, ASKS), (add, after, ASKS)])
    _expect_error(paths, paths, 1)


def test_new_price_between_visible_levels_with_unexplained_size_raises(tmp_path: Path) -> None:
    gappy: Levels = [(10_002, 400), (10_004, 200)]
    add = _msg("34201", 1, 11, 50, 10_003, ASK)
    after = [(10_002, 400), (10_003, 80)]
    paths = _write(tmp_path, [(_noop(), BIDS, gappy), (add, BIDS, after)])
    _expect_error(paths, paths, 1)


# ---------------------------------------------------------------- reconciliation logs, counts
COUNT_KEYS = {"type6_dropped", "unknown_dropped", "purged", "corrected", "resynced"}


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name.startswith("rlmm") and r.levelno == logging.WARNING
    ]


def _counts(**nonzero: int) -> dict[str, int]:
    return {key: nonzero.get(key, 0) for key in COUNT_KEYS}


def _purge_day() -> list[Step]:
    """9999 departs holding 300, and is gone when the price range shows again."""
    return [
        (_noop(), BIDS, ASKS),
        (_msg("34201", 1, 12, 10, 10_001, BID), [(10_001, 10), (10_000, 500)], ASKS),
        (_msg("34202", 3, 12, 10, 10_001, BID), [(10_000, 500), (9_998, 40)], ASKS),
    ]


def _still_departed() -> list[Step]:
    """9999 holds 300 aggregate plus order 11 (100), then drops out of the top 2."""
    deep = [(10_001, 10), (10_000, 500)]
    return [
        (_noop(), BIDS, ASKS),
        (_msg("34201", 1, 11, 100, 9_999, BID), [(10_000, 500), (9_999, 400)], ASKS),
        (_msg("34202", 1, 12, 10, 10_001, BID), deep, ASKS),
    ]


def _correction_day() -> list[Step]:
    """Order 11 is fully cancelled for 60, not the 100 held, while its price is out of view."""
    short = _msg("34203", 3, 11, 60, 9_999, BID)
    back = _msg("34204", 3, 12, 10, 10_001, BID)
    return [
        *_still_departed(),
        (short, [(10_001, 10), (10_000, 500)], ASKS),
        (back, [(10_000, 500), (9_999, 340)], ASKS),
    ]


def _drops_day() -> list[Step]:
    """One cross, one unknown ID beyond the window, one resync."""
    empty_best = _msg("34203", 3, 999, 500, 10_000, BID)
    return [
        (_noop(), BIDS, ASKS),
        (_msg("34201", 6, 0, 500, 10_000, BID), BIDS, ASKS),
        (_msg("34202", 3, 999, 40, 9_990, BID), BIDS, ASKS),
        (empty_best, [(9_999, 300), (9_998, 250)], ASKS),
    ]


def test_departed_level_purge_logs_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    paths = _write(tmp_path, _purge_day())
    with caplog.at_level(logging.DEBUG):
        day = _load(paths)
    _replay_and_check(day, paths[1], 2)
    assert _warnings(caplog)


def test_known_order_correction_logs_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    paths = _write(tmp_path, _correction_day())
    with caplog.at_level(logging.DEBUG):
        day = _load(paths)
    _replay_and_check(day, paths[1], 2)
    assert _warnings(caplog)


def test_unknown_id_debit_consuming_known_orders_logs_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    unknown = _msg("34203", 3, 999, 350, 9_999, BID)  # 300 aggregate + 50 of order 11
    back = _msg("34204", 3, 12, 10, 10_001, BID)
    paths = _write(
        tmp_path,
        [
            *_still_departed(),
            (unknown, [(10_001, 10), (10_000, 500)], ASKS),
            (back, [(10_000, 500), (9_999, 50)], ASKS),
        ],
    )
    with caplog.at_level(logging.DEBUG):
        day = _load(paths)
    _replay_and_check(day, paths[1], 2)
    assert _warnings(caplog)


def test_counts_defaults_to_empty() -> None:
    empty = np.zeros(0, dtype=np.int64)
    day = lobster.LobsterDay(np.zeros(0, dtype=EVENT_DTYPE), empty, empty)
    assert day.counts == {}


@pytest.mark.parametrize(
    ("build", "expected"),
    [
        (_drops_day, _counts(type6_dropped=1, unknown_dropped=1, resynced=1)),
        (_purge_day, _counts(purged=1, resynced=1)),
        (_correction_day, _counts(corrected=1)),
    ],
    ids=["drops_and_resync", "purge", "correction"],
)
def test_counts_on_hand_built_days(
    tmp_path: Path, build: Callable[[], list[Step]], expected: dict[str, int]
) -> None:
    assert dict(_load(_write(tmp_path, build())).counts) == expected


def test_fixture_counts_match_its_messages(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        day = _load_fixture()
    types = np.loadtxt(FIXTURE_MSG, delimiter=",", usecols=(1,), dtype=np.int64)
    reductions = (Action.CANCEL_PARTIAL, Action.CANCEL_FULL, Action.EXEC_VISIBLE)
    n_dropped = int(
        np.isin(types, (2, 3, 4)).sum() - np.isin(day.events["action"], reductions).sum()
    )
    added = day.events["action"] == Action.ADD
    n_resync = int(np.sum(added & (day.events["order_id"] < 0) & (day.event_row > 0)))
    assert dict(day.counts) == _counts(
        type6_dropped=int(np.sum(types == 6)), unknown_dropped=n_dropped, resynced=n_resync
    )
    assert _warnings(caplog) == []  # every change in the fixture is reported


# ---------------------------------------------------------------- level resync
def test_level_entering_top_n_is_resynced_from_that_rows_snapshot(tmp_path: Path) -> None:
    empty_best = _msg("34201", 3, 999, 500, 10_000, BID)
    after = [(9_999, 300), (9_998, 250)]
    paths = _write(tmp_path, [(_noop(), BIDS, ASKS), (empty_best, after, ASKS)])
    day = _load(paths)
    seeds, rest = _split_at_noop(day)
    assert rest["action"].tolist() == [Action.CANCEL_FULL, Action.ADD]  # message, then resync
    resync = rest[1]
    assert (int(resync["side"]), int(resync["price_ticks"]), int(resync["size"])) == (
        BID,
        9_998,
        250,
    )
    assert int(resync["order_id"]) < 0
    assert int(resync["order_id"]) not in set(seeds["order_id"].tolist())
    assert int(resync["ts_ns"]) == _ns("34201")
    assert day.event_row[-2:].tolist() == [1, 1]
    _replay_and_check(day, paths[1], 2)


def test_resync_size_is_snapshot_minus_known_size(tmp_path: Path) -> None:
    add_deep = _msg("34201", 1, 11, 70, 10_004, ASK)  # third ask level: not visible
    empty_best = _msg("34202", 4, 999, 400, 10_002, ASK)
    paths = _write(
        tmp_path,
        [
            (_noop(), BIDS, ASKS),
            (add_deep, BIDS, ASKS),
            (empty_best, BIDS, [(10_003, 200), (10_004, 190)]),
        ],
    )
    day = _load(paths)
    _, rest = _split_at_noop(day)
    resync = rest[-1]
    assert int(resync["action"]) == Action.ADD
    assert (int(resync["price_ticks"]), int(resync["size"])) == (10_004, 120)
    assert int(resync["order_id"]) < 0
    assert day.event_row[-1] == 2
    _replay_and_check(day, paths[1], 2)


def test_no_resync_event_when_known_size_already_matches(tmp_path: Path) -> None:
    add_deep = _msg("34201", 1, 11, 70, 10_004, ASK)
    empty_best = _msg("34202", 4, 999, 400, 10_002, ASK)
    paths = _write(
        tmp_path,
        [
            (_noop(), BIDS, ASKS),
            (add_deep, BIDS, ASKS),
            (empty_best, BIDS, [(10_003, 200), (10_004, 70)]),
        ],
    )
    day = _load(paths)
    _, rest = _split_at_noop(day)
    assert rest["action"].tolist() == [Action.ADD, Action.EXEC_VISIBLE]
    _replay_and_check(day, paths[1], 2)


def test_level_leaving_and_reentering_is_not_added_twice(tmp_path: Path) -> None:
    better = _msg("34201", 1, 11, 10, 10_001, BID)  # pushes 9999 out of the top 2
    gone = _msg("34202", 3, 11, 10, 10_001, BID)  # 9999 comes back
    paths = _write(
        tmp_path,
        [
            (_noop(), BIDS, ASKS),
            (better, [(10_001, 10), (10_000, 500)], ASKS),
            (gone, BIDS, ASKS),
        ],
    )
    day = _load(paths)
    _, rest = _split_at_noop(day)
    assert rest["action"].tolist() == [Action.ADD, Action.CANCEL_FULL]
    _replay_and_check(day, paths[1], 2)


# ---------------------------------------------------------------- error paths
def _expect_error(paths: tuple[Path, Path], bad: Sequence[Path], row: int) -> None:
    """DataFormatError must name a real input file and the offending row (0- or 1-based)."""
    with pytest.raises(DataFormatError) as exc:
        _load(paths)
    assert any(p.name in exc.value.file for p in bad), exc.value.file
    assert exc.value.row in (row, row + 1), exc.value.row


@pytest.mark.parametrize("mtype", [0, 8])
def test_unknown_message_type_raises(tmp_path: Path, mtype: int) -> None:
    bad = _msg("34201", mtype, 11, 10, 10_000, BID)
    paths = _write(tmp_path, [(_noop(), BIDS, ASKS), (_noop(), BIDS, ASKS), (bad, BIDS, ASKS)])
    _expect_error(paths, [paths[0]], 2)


def test_non_monotonic_timestamp_raises(tmp_path: Path) -> None:
    paths = _write(
        tmp_path,
        [
            (_noop("34200.5"), BIDS, ASKS),
            (_noop("34201.000000002"), BIDS, ASKS),
            (_noop("34201.000000001"), BIDS, ASKS),
        ],
    )
    _expect_error(paths, [paths[0]], 2)


def test_duplicate_add_order_id_raises(tmp_path: Path) -> None:
    first = _msg("34201", 1, 11, 50, 10_000, BID)
    dup = _msg("34202", 1, 11, 60, 10_000, BID)
    paths = _write(
        tmp_path,
        [
            (_noop(), BIDS, ASKS),
            (first, [(10_000, 550), (9_999, 300)], ASKS),
            (dup, [(10_000, 610), (9_999, 300)], ASKS),
        ],
    )
    _expect_error(paths, [paths[0]], 2)


def test_negative_resync_size_raises(tmp_path: Path) -> None:
    add_deep = _msg("34201", 1, 11, 100, 10_004, ASK)
    empty_best = _msg("34202", 4, 999, 400, 10_002, ASK)
    paths = _write(
        tmp_path,
        [
            (_noop(), BIDS, ASKS),
            (add_deep, BIDS, ASKS),
            (empty_best, BIDS, [(10_003, 200), (10_004, 60)]),  # 60 < known 100
        ],
    )
    _expect_error(paths, paths, 2)


@pytest.mark.parametrize("which", [0, 1], ids=["message", "orderbook"])
def test_missing_file_raises(tmp_path: Path, which: int) -> None:
    paths = _write(tmp_path, [(_noop(), BIDS, ASKS)])
    paths[which].unlink()
    with pytest.raises(DataFormatError) as exc:
        _load(paths)
    assert paths[which].name in exc.value.file


def test_off_tick_message_price_reports_real_file_and_row(tmp_path: Path) -> None:
    paths = _write_lines(
        tmp_path,
        [_msg_line(_noop()), "34201,1,11,10,999950,1"],
        [_row(BIDS, ASKS, 2), _row(BIDS, ASKS, 2)],
    )
    _expect_error(paths, [paths[0]], 1)


def test_off_tick_orderbook_price_reports_real_file_and_row(tmp_path: Path) -> None:
    paths = _write_lines(
        tmp_path,
        [_msg_line(_noop())],
        ["1000250,400,1000000,500,1000300,200,999900,300"],
    )
    _expect_error(paths, [paths[1]], 0)


@pytest.mark.parametrize("n_rows", [1, 3], ids=["short_orderbook", "long_orderbook"])
def test_row_count_mismatch_raises(tmp_path: Path, n_rows: int) -> None:
    paths = _write_lines(
        tmp_path,
        [_msg_line(_noop()), _msg_line(_noop("34201"))],
        [_row(BIDS, ASKS, 2)] * n_rows,
    )
    with pytest.raises(DataFormatError):
        _load(paths)


# ---------------------------------------------------------------- synthetic fixture
def _load_fixture() -> lobster.LobsterDay:
    return _load((FIXTURE_MSG, FIXTURE_OB), levels=10)


def test_fixture_runs_and_covers_every_message_row() -> None:
    day = _load_fixture()
    msgs = np.loadtxt(FIXTURE_MSG, delimiter=",", usecols=(1,), dtype=np.int64)
    n = len(msgs)
    assert day.events.dtype == EVENT_DTYPE
    assert len(day.snapshots) == n
    assert day.event_row.shape == day.events.shape
    assert day.event_row.min() >= -1
    assert day.event_row.max() < n
    assert np.all(np.diff(day.event_row) >= 0)
    assert np.all(np.diff(day.events["ts_ns"]) >= 0)
    # a cross changes nothing, so it yields no event at all
    assert not np.isin(day.event_row, np.flatnonzero(msgs == 6)).any()
    n_hidden = int(np.sum(day.events["action"] == Action.EXEC_HIDDEN))
    assert n_hidden == int(np.sum(msgs == 5))


def test_fixture_rebuilds_top_10_after_every_message() -> None:
    day = _load_fixture()
    _replay_and_check(day, FIXTURE_OB, 10)


def test_fixture_aggregate_ids_are_one_per_side_and_price() -> None:
    events = _load_fixture().events
    agg = events[events["order_id"] < 0]
    pairs = {(int(e["order_id"]), int(e["side"]), int(e["price_ticks"])) for e in agg}
    assert len(pairs) == len({p[0] for p in pairs}) == len({p[1:] for p in pairs})
    adds = agg[agg["action"] == Action.ADD]
    assert len(adds) > 20  # 20 seeded levels plus resyncs


def test_output_is_deterministic() -> None:
    a, b = _load_fixture(), _load_fixture()
    np.testing.assert_array_equal(a.events, b.events)
    np.testing.assert_array_equal(a.event_row, b.event_row)
    np.testing.assert_array_equal(a.snapshots, b.snapshots)


# ---------------------------------------------------------------- CLI entry point
def test_cli_ingest_signature() -> None:
    sig = inspect.signature(lobster.cli_ingest, eval_str=True)
    params = list(sig.parameters.values())
    assert [p.name for p in params] == ["config", "dry_run"]
    assert params[0].annotation is Path
    assert params[1].annotation is bool
    assert params[1].kind is inspect.Parameter.KEYWORD_ONLY
    assert params[1].default is False
    assert sig.return_annotation is None


def _ingest_config(tmp_path: Path) -> Path:
    """default.yaml pointed at a tmp copy of the synthetic fixture."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    for source in (FIXTURE_MSG, FIXTURE_OB):
        shutil.copy(source, raw_dir / source.name)
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    cfg["data"].update(
        lobster_dir=str(raw_dir),
        lobster_date="2012-06-21",
        lobster_tickers=["SYNTH"],
        lobster_levels=10,
    )
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.mark.parametrize("dry_run", [False, True])
def test_cli_ingest_writes_under_data_normalized_and_prints_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    dry_run: bool,
) -> None:
    config = _ingest_config(tmp_path)
    calls: list[tuple[Path, dict[str, object]]] = []

    def fake_write(events: np.ndarray, root: Path, **kwargs: object) -> list[Path]:
        calls.append((root, kwargs))
        return []

    monkeypatch.setattr(store, "write_events", fake_write)
    if hasattr(lobster, "write_events"):
        monkeypatch.setattr(lobster, "write_events", fake_write)
    monkeypatch.chdir(tmp_path)  # the store root is relative: never touch the repo's data/
    lobster.cli_ingest(config, dry_run=dry_run)

    expected = [] if dry_run else [(Path("data") / "normalized", "lobster", "SYNTH", DAY)]
    assert [(r, k["source"], k["ticker"], k["day"]) for r, k in calls] == expected
    out = capsys.readouterr().out
    assert all(key in out for key in COUNT_KEYS), out
