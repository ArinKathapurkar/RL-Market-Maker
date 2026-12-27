"""M1.1 headline test (T8b): LOBSTER events rebuild the orderbook file on ``ReferenceBook``.

Events are applied in order. After the last event of message row k, ``book.top_n(levels)`` must
equal orderbook row k, for every row whose message is *in window*.

In window: the message has side ``direction`` and price p, and p is within the visible price range
of snapshot k or snapshot k-1 on that side: at or above the lowest visible bid, or at or below the
highest visible ask. Prices better than the best (inside the spread) count. A side showing fewer
than ``levels`` levels is fully visible, so every price on it counts. Type 7 (halt) rows carry a
status code, not a price, so they are never in window.

The expected snapshots are read from the orderbook CSV here, not taken from the loader, and
``LobsterDay.snapshots`` is checked against them.

An ADD of an aggregate order (negative ID) after the seed row is one of two things:

* a *re-split*, when a cancel of a known order (positive ID) of exactly the same size, at the same
  row, side and price, offsets it: the price's total depth does not change;
* otherwise a *resync*, which is only allowed at a price beyond the visible levels of snapshot k-1.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from engine.reference import ReferenceBook
from rlmm.data import lobster
from rlmm.data.schema import ASK, BID, EVENT_DTYPE, Action, empty_events
from rlmm.errors import InvariantError

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "synthetic"
FIXTURE_MSG = FIXTURE_DIR / "SYNTH_2012-06-21_34200_57600_message_10.csv"
FIXTURE_OB = FIXTURE_DIR / "SYNTH_2012-06-21_34200_57600_orderbook_10.csv"
RAW_DIR = ROOT / "data" / "raw" / "lobster"

DAY = date(2012, 6, 21)
TICK = Decimal("0.01")
UNIT = 100  # LOBSTER price units ($ x 1e4) per tick
LEVELS = 10
ASK_DUMMY = 9_999_999_999
BID_DUMMY = -9_999_999_999


@dataclass(frozen=True)
class Case:
    day: lobster.LobsterDay
    snapshots: np.ndarray  # (rows, levels, 4) from the CSV: bid_px, bid_sz, ask_px, ask_sz
    in_window: np.ndarray  # (rows,) bool


def _snapshots_from_csv(path: Path, levels: int) -> np.ndarray:
    raw = np.loadtxt(path, delimiter=",", dtype=np.int64, ndmin=2)
    ob = raw.reshape(len(raw), levels, 4)  # ask_px, ask_sz, bid_px, bid_sz
    out = np.zeros_like(ob)
    for dst, src, dummy in ((0, 2, BID_DUMMY), (2, 0, ASK_DUMMY)):
        price = ob[:, :, src]
        visible = price != dummy
        assert np.all(price[visible] % UNIT == 0)
        out[:, :, dst] = np.where(visible, price // UNIT, 0)
        out[:, :, dst + 1] = np.where(visible, ob[:, :, src + 1], 0)
    return out


def _in_window(msg_path: Path, snapshots: np.ndarray) -> np.ndarray:
    msgs = np.loadtxt(msg_path, delimiter=",", usecols=(1, 4, 5), dtype=np.int64, ndmin=2)
    assert len(msgs) == len(snapshots)
    out = np.zeros(len(msgs), dtype=bool)
    for k, (mtype, price, side) in enumerate(msgs.tolist()):
        if mtype == 7:
            continue
        col = 0 if side == BID else 2
        for row in (k, max(k - 1, 0)):
            prices = snapshots[row, :, col]
            worst = int(prices[-1])  # 0 when the side is not full
            if worst == 0 or (price >= worst * UNIT if side == BID else price <= worst * UNIT):
                out[k] = True
                break
    return out


def _load_case(msg_path: Path, ob_path: Path, levels: int = LEVELS) -> Case:
    day = lobster.load_lobster_day(
        msg_path, ob_path, trading_date=DAY, tick_size=TICK, levels=levels
    )
    snapshots = _snapshots_from_csv(ob_path, levels)
    return Case(day, snapshots, _in_window(msg_path, snapshots))


def _split_aggregate_adds(day: lobster.LobsterDay) -> tuple[list[int], set[int]]:
    """Classify the post-seed aggregate ADDs.

    Returns the event indices of the resyncs, and of every event (ADD and offsetting cancel) that
    belongs to a size-neutral re-split.
    """
    ev, rows = day.events, day.event_row.tolist()
    action, oid = ev["action"].tolist(), ev["order_id"].tolist()
    side, price, size = ev["side"].tolist(), ev["price_ticks"].tolist(), ev["size"].tolist()

    # (row, side, price, size) -> unused known-order cancels
    cancels: dict[tuple[int, int, int, int], list[int]] = {}
    for i in range(len(ev)):
        if oid[i] > 0 and action[i] in (Action.CANCEL_PARTIAL, Action.CANCEL_FULL):
            cancels.setdefault((rows[i], side[i], price[i], size[i]), []).append(i)

    resyncs: list[int] = []
    resplit: set[int] = set()
    for i in range(len(ev)):
        if not (action[i] == Action.ADD and oid[i] < 0 and rows[i] > 0):
            continue
        offsets = cancels.get((rows[i], side[i], price[i], size[i]))
        if offsets:
            # a partial cancel first: a CANCEL_FULL is more likely the message's own event
            j = min(offsets, key=lambda n: action[n] != Action.CANCEL_PARTIAL)
            offsets.remove(j)
            resplit.update((i, j))
        else:
            resyncs.append(i)
    return resyncs, resplit


def _rebuild(events: np.ndarray, event_row: np.ndarray, case: Case) -> int:
    """Apply all events, comparing after each in-window row. Returns the number of rows compared."""
    assert np.all(np.diff(event_row) >= 0), "events are not in message order"
    rows = event_row.tolist()
    book = ReferenceBook()
    i = compared = 0
    for k in range(len(case.snapshots)):
        while i < len(rows) and rows[i] <= k:
            book.apply(events[i], i)
            i += 1
        if case.in_window[k]:
            np.testing.assert_array_equal(
                book.top_n(case.snapshots.shape[1]),
                case.snapshots[k],
                err_msg=f"message row {k}",
            )
            compared += 1
    assert i == len(events), "events point past the last message row"
    return compared


def _check_case(case: Case) -> None:
    day = case.day
    assert day.events.dtype == EVENT_DTYPE
    assert day.event_row.shape == day.events.shape
    assert day.snapshots.dtype == np.int64
    np.testing.assert_array_equal(day.snapshots, case.snapshots)
    # the book must be rebuilt from the messages, not wiped and re-seeded from the snapshots
    assert not np.any(day.events["action"] == Action.CLEAR)
    compared = _rebuild(day.events, day.event_row, case)
    assert compared == int(case.in_window.sum()) > 0


def _check_resyncs_are_new_levels(case: Case) -> None:
    """A resync seeds only a price that has just entered the top N, within that row's size."""
    resyncs, _ = _split_aggregate_adds(case.day)
    for i in resyncs:
        ev, k = case.day.events[i], int(case.day.event_row[i])
        side, price, size = int(ev["side"]), int(ev["price_ticks"]), int(ev["size"])
        col = 0 if side == BID else 2
        worst = int(case.snapshots[k - 1, -1, col])
        beyond = worst > 0 and (price < worst if side == BID else price > worst)
        assert beyond, (
            f"row {k}: aggregate ADD of {size} at {price} (side {side}) is not offset by a known "
            f"order's cancel and is not beyond the previously visible levels"
        )
        levels = np.flatnonzero(case.snapshots[k, :, col] == price)
        assert len(levels) == 1, f"row {k}: resynced price {price} is not visible after the row"
        visible = int(case.snapshots[k, levels[0], col + 1])
        assert 0 < size <= visible, f"row {k}: resync size {size}, visible size {visible}"


def _check_events_follow_messages(case: Case, msg_path: Path) -> None:
    """For a fully consistent file: each row's own events restate that row's message.

    Seeds, resyncs and re-splits are left aside. A cancel or execution of an order that no
    message added must target the aggregate at the message's price, unless that price is beyond
    the visible levels, where it may be dropped.
    """
    msgs = np.loadtxt(msg_path, delimiter=",", usecols=(1, 2, 3, 4, 5), dtype=np.int64, ndmin=2)
    day = case.day
    resyncs, resplit = _split_aggregate_adds(day)
    skip = resplit | set(resyncs)
    own: list[list[tuple[int, int, int, int, int]]] = [[] for _ in range(len(msgs))]
    columns = ("action", "side", "price_ticks", "order_id", "size")
    records = zip(*(day.events[c].tolist() for c in columns), strict=True)
    for i, (row, record) in enumerate(zip(day.event_row.tolist(), records, strict=True)):
        is_seed = row < 0 or (row == 0 and record[0] == Action.ADD and record[3] < 0)
        if not is_seed and i not in skip:
            own[row].append(record)

    reductions = {2: Action.CANCEL_PARTIAL, 3: Action.CANCEL_FULL, 4: Action.EXEC_VISIBLE}
    added: set[int] = set()
    for k, (mtype, oid, size, raw, side) in enumerate(msgs.tolist()):
        got = own[k]
        where = f"row {k}, message type {mtype}: events {got}"
        if mtype == 6:
            assert not got, where
            continue
        if mtype == 7:
            assert [e[0] for e in got] == [Action.HALT], where
            continue
        price = raw // UNIT
        if mtype == 1:
            added.add(oid)
            assert got == [(Action.ADD, side, price, oid, size)], where
        elif mtype == 5:
            assert got == [(Action.EXEC_HIDDEN, side, price, oid, size)], where
        else:
            if not got and oid not in added:
                col = 0 if side == BID else 2
                worst = int(case.snapshots[max(k - 1, 0), -1, col])
                assert worst > 0 and (price < worst if side == BID else price > worst), where
                continue
            for action, ev_side, ev_price, ev_oid, _ in got:
                assert (action, ev_side, ev_price) == (reductions[mtype], side, price), where
                assert ev_oid == oid if oid in added else ev_oid < 0, where
            assert sum(e[4] for e in got) == size, where


# ---------------------------------------------------------------- synthetic fixture (CI)
@pytest.fixture(scope="module")
def synth() -> Case:
    return _load_case(FIXTURE_MSG, FIXTURE_OB)


def test_synthetic_top_n_matches_after_every_in_window_message(synth: Case) -> None:
    assert len(synth.snapshots) == 4_000
    # the check must not be vacuous: most of the fixture's messages are in window
    assert synth.in_window.sum() > len(synth.snapshots) // 2
    _check_case(synth)


def test_synthetic_events_follow_their_messages(synth: Case) -> None:
    _check_events_follow_messages(synth, FIXTURE_MSG)


def test_synthetic_fixture_exercises_the_resync(synth: Case) -> None:
    resyncs, _ = _split_aggregate_adds(synth.day)
    assert len(resyncs) > 0, "no level was resynced: the resync case is not exercised"
    assert set(synth.day.events["side"][resyncs].tolist()) == {BID, ASK}
    assert synth.in_window[synth.day.event_row[resyncs]].any()
    _check_resyncs_are_new_levels(synth)


def test_synthetic_rebuild_fails_without_the_resync(synth: Case) -> None:
    """The resync events are load-bearing: dropping them must break the rebuild."""
    keep = np.ones(len(synth.day.events), dtype=bool)
    resyncs, _ = _split_aggregate_adds(synth.day)
    assert len(resyncs) > 0
    keep[resyncs[:1]] = False
    with pytest.raises((AssertionError, InvariantError)):
        _rebuild(synth.day.events[keep], synth.day.event_row[keep], synth)


def test_synthetic_rebuild_from_the_parquet_store(synth: Case, tmp_path: Path) -> None:
    from rlmm.data.store import iter_events, write_events

    paths = write_events(synth.day.events, tmp_path, source="lobster", ticker="SYNTH", day=DAY)
    # 09:30-16:00 EDT is 13:30-20:00 UTC
    assert [p.stem for p in paths] == ["13", "14", "15", "16", "17", "18", "19"]
    chunks = list(iter_events(tmp_path, source="lobster", ticker="SYNTH", day=DAY))
    events = np.concatenate(chunks)
    assert events.dtype == EVENT_DTYPE
    np.testing.assert_array_equal(events, synth.day.events)
    assert _rebuild(events, synth.day.event_row, synth) == int(synth.in_window.sum())


# ---------------------------------------------------------------- re-splits (hand-built)
def test_size_neutral_resplit_at_a_visible_price_passes(tmp_path: Path) -> None:
    """Order 1 goes stale out of view, so its full cancel removes less than the file showed."""
    msg_path = tmp_path / "message_1.csv"
    ob_path = tmp_path / "orderbook_1.csv"
    msg_path.write_text(
        "34200.1,1,1,100,1000000,1\n"
        "34200.2,1,2,50,1000100,1\n"
        "34200.3,3,2,50,1000100,1\n"
        "34200.4,3,1,30,1000000,1\n"
    )
    ob_path.write_text(
        "".join(
            f"1000200,500,{price},{size}\n"
            for price, size in ((1000000, 100), (1000100, 50), (1000000, 60), (1000000, 30))
        )
    )
    case = _load_case(msg_path, ob_path, levels=1)
    _check_case(case)
    _check_resyncs_are_new_levels(case)


@dataclass(frozen=True)
class _Events:
    """The two ``LobsterDay`` fields the classification reads."""

    events: np.ndarray
    event_row: np.ndarray


def _hand_case(*records: tuple[int, int, int, Action]) -> Case:
    """One bid level of 100 at 10_000 across two rows; records are (row, size, order_id, action)."""
    events = empty_events(len(records))
    events["side"] = BID
    events["price_ticks"] = 10_000
    for i, (_, size, oid, action) in enumerate(records):
        events[i]["size"], events[i]["order_id"], events[i]["action"] = size, oid, action
    snapshots = np.zeros((2, 1, 4), dtype=np.int64)
    snapshots[:, 0, :2] = (10_000, 100)
    day = _Events(events, np.array([r[0] for r in records], dtype=np.int64))
    return Case(day, snapshots, np.ones(2, dtype=bool))  # type: ignore[arg-type]


def test_offset_aggregate_add_is_a_resplit_not_a_resync() -> None:
    case = _hand_case((1, 30, 1, Action.CANCEL_PARTIAL), (1, 30, -5, Action.ADD))
    assert _split_aggregate_adds(case.day) == ([], {0, 1})
    _check_resyncs_are_new_levels(case)


@pytest.mark.parametrize(
    "records",
    [
        [(1, 30, -5, Action.ADD)],
        [(1, 20, 1, Action.CANCEL_PARTIAL), (1, 30, -5, Action.ADD)],
        [(0, 30, 1, Action.CANCEL_PARTIAL), (1, 30, -5, Action.ADD)],
        [(1, 30, -4, Action.CANCEL_PARTIAL), (1, 30, -5, Action.ADD)],
        [(1, 30, 1, Action.CANCEL_PARTIAL), (1, 30, -5, Action.ADD), (1, 30, -6, Action.ADD)],
    ],
    ids=["no-cancel", "smaller-cancel", "other-row", "aggregate-cancel", "cancel-used-twice"],
)
def test_reseeding_a_visible_level_is_rejected(records: list[tuple[int, int, int, Action]]) -> None:
    with pytest.raises(AssertionError, match="not offset"):
        _check_resyncs_are_new_levels(_hand_case(*records))


# ---------------------------------------------------------------- real sample day (local only)
@pytest.mark.real_data
@pytest.mark.parametrize("ticker", ["MSFT", "AAPL"])
def test_real_day_top_n_matches_after_every_in_window_message(ticker: str) -> None:
    found = sorted(RAW_DIR.rglob(f"{ticker}_{DAY.isoformat()}_*_message_{LEVELS}.csv"))
    if not found:
        pytest.skip(f"no LOBSTER {ticker} {DAY} level-{LEVELS} sample under {RAW_DIR}")
    msg_path = found[0]
    ob_path = msg_path.with_name(msg_path.name.replace("_message_", "_orderbook_"))
    assert ob_path.is_file(), f"message file without its orderbook file: {ob_path}"
    case = _load_case(msg_path, ob_path)
    _check_case(case)
    _check_resyncs_are_new_levels(case)
