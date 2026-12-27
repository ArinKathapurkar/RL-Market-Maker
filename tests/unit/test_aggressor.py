"""T9: aggressor grouping (docs/design.md "Aggressor reconstruction"; decisions.md section f).

On exec rows `side` is the RESTING side; the aggressor side is its negation.
A non-exec row with order_id < 0 (the loader's synthetic aggregate maintenance) is transparent:
it neither joins nor breaks a group, and each exec row is compared with the previous EXEC row.
Name pinned here for the numba core: `engine._aggressor._assign_groups_core`.
"""

from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numba.core.caching import NullCache
from numba.core.registry import CPUDispatcher

from engine import _aggressor
from rlmm.data.lobster import load_lobster_day
from rlmm.data.schema import ASK, BID, EVENT_DTYPE, Action, dollars_to_ticks, empty_events

VIS = Action.EXEC_VISIBLE
HID = Action.EXEC_HIDDEN
T0 = 1_700_000_000_000_000_000
EXEC_ACTIONS = (int(VIS), int(HID))
NON_EXEC_ACTIONS = [a for a in Action if a not in (VIS, HID)]
TABLE_FIELDS = ("agg_group", "ts_ns", "aggressor_side", "size", "limit_price", "hidden")

# (ts offset from T0, action, resting side, price_ticks, size)
Row = tuple[int, Action, int, int, int]
# (agg_group, ts_ns, aggressor_side, size, limit_price, hidden)
Group = tuple[int, int, int, int, int, bool]


def make(rows: Sequence[Row]) -> np.ndarray:
    ev = empty_events(len(rows))
    for i, (dt, action, side, price, size) in enumerate(rows):
        ev[i]["ts_ns"] = T0 + dt
        ev[i]["action"] = action
        ev[i]["side"] = side
        ev[i]["price_ticks"] = price
        ev[i]["size"] = size
        ev[i]["order_id"] = i + 1
    return ev


def run(rows: Sequence[Row]) -> tuple[list[int], list[Group]]:
    out = _aggressor.assign_aggressor_groups(make(rows))
    return out["agg_group"].tolist(), as_groups(_aggressor.aggressor_table(out))


def as_groups(table: np.ndarray) -> list[Group]:
    return [
        (
            int(r["agg_group"]),
            int(r["ts_ns"]),
            int(r["aggressor_side"]),
            int(r["size"]),
            int(r["limit_price"]),
            bool(r["hidden"]),
        )
        for r in table
    ]


def assert_table_dtype(table: np.ndarray) -> None:
    assert table.ndim == 1
    assert table.dtype.names == TABLE_FIELDS
    for name in ("agg_group", "ts_ns", "size", "limit_price"):
        assert table.dtype[name] == np.dtype(np.int64), name
    assert table.dtype["aggressor_side"].kind == "i"
    assert table.dtype["hidden"] == np.dtype(np.bool_)


# --- sweeps, side and worst price ---------------------------------------------------------


def test_three_level_buy_sweep_is_one_group() -> None:
    groups, table = run(
        [
            (0, VIS, ASK, 100, 10),
            (0, VIS, ASK, 101, 20),
            (0, VIS, ASK, 102, 30),
        ]
    )
    assert groups == [0, 0, 0]
    # resting ASK -> buy aggressor; worst price is the highest ask
    assert table == [(0, T0, BID, 60, 102, False)]


def test_three_level_sell_sweep_is_one_group() -> None:
    groups, table = run(
        [
            (0, VIS, BID, 100, 10),
            (0, VIS, BID, 99, 20),
            (0, VIS, BID, 98, 30),
        ]
    )
    assert groups == [0, 0, 0]
    # resting BID -> sell aggressor; worst price is the lowest bid
    assert table == [(0, T0, ASK, 60, 98, False)]


@pytest.mark.parametrize(("resting", "worst"), [(ASK, 105), (BID, 95)])
def test_worst_price_is_extreme_not_last(resting: int, worst: int) -> None:
    prices = [100, worst, 101 if resting == ASK else 99]
    _, table = run([(0, VIS, resting, p, 1) for p in prices])
    assert table == [(0, T0, -resting, 3, worst, False)]


def test_several_fills_at_one_level_sum() -> None:
    groups, table = run([(0, VIS, ASK, 100, s) for s in (1, 2, 3, 4)])
    assert groups == [0, 0, 0, 0]
    assert table == [(0, T0, BID, 10, 100, False)]


def test_size_sum_does_not_overflow_int32() -> None:
    _, table = run([(0, VIS, ASK, 100, 2_000_000_000)] * 3)
    assert table == [(0, T0, BID, 6_000_000_000, 100, False)]


@pytest.mark.parametrize("action", [VIS, HID])
@pytest.mark.parametrize("resting", [BID, ASK])
def test_single_exec_event(action: Action, resting: int) -> None:
    groups, table = run([(0, action, resting, 100, 7)])
    assert groups == [0]
    assert table == [(0, T0, -resting, 7, 100, action == HID)]


# --- group breaks -------------------------------------------------------------------------


def test_break_on_ts_change() -> None:
    groups, table = run([(0, VIS, ASK, 100, 1), (1, VIS, ASK, 101, 2)])
    assert groups == [0, 1]
    assert table == [(0, T0, BID, 1, 100, False), (1, T0 + 1, BID, 2, 101, False)]


def test_break_on_side_change_and_no_rejoin() -> None:
    groups, table = run(
        [
            (0, VIS, ASK, 101, 1),
            (0, VIS, BID, 100, 2),
            (0, VIS, ASK, 102, 4),
        ]
    )
    assert groups == [0, 1, 2]
    assert table == [
        (0, T0, BID, 1, 101, False),
        (1, T0, ASK, 2, 100, False),
        (2, T0, BID, 4, 102, False),
    ]


@pytest.mark.parametrize("between", NON_EXEC_ACTIONS, ids=lambda a: a.name)
@pytest.mark.parametrize("action", [VIS, HID])
def test_break_on_interleaved_non_exec_event(between: Action, action: Action) -> None:
    groups, table = run(
        [
            (0, action, ASK, 100, 1),
            (0, between, ASK, 100, 50),
            (0, action, ASK, 101, 2),
        ]
    )
    hidden = action == HID
    assert groups == [0, -1, 1]
    assert table == [(0, T0, BID, 1, 100, hidden), (1, T0, BID, 2, 101, hidden)]


# --- transparent rows: non-exec with order_id < 0 ----------------------------------------


def run_with_ids(rows: Sequence[Row], order_ids: dict[int, int]) -> tuple[list[int], list[Group]]:
    """Like run(), but overriding order_id at the given row indices."""
    ev = make(rows)
    for i, oid in order_ids.items():
        ev[i]["order_id"] = oid
    out = _aggressor.assign_aggressor_groups(ev)
    return out["agg_group"].tolist(), as_groups(_aggressor.aggressor_table(out))


@pytest.mark.parametrize(
    "between", [Action.ADD, Action.CANCEL_PARTIAL, Action.CANCEL_FULL], ids=lambda a: a.name
)
@pytest.mark.parametrize("action", [VIS, HID])
def test_negative_id_non_exec_row_is_transparent(between: Action, action: Action) -> None:
    groups, table = run_with_ids(
        [
            (0, action, ASK, 101, 10),
            (0, between, ASK, 103, 30),
            (0, action, ASK, 102, 20),
        ],
        {1: -5},
    )
    assert groups == [0, -1, 0]
    assert table == [(0, T0, BID, 30, 102, action == HID)]


def test_several_transparent_rows_of_any_side_and_price() -> None:
    groups, table = run_with_ids(
        [
            (0, VIS, BID, 100, 1),
            (0, Action.CANCEL_FULL, ASK, 105, 50),
            (0, Action.ADD, BID, 97, 50),
            (0, VIS, BID, 99, 2),
            (0, Action.ADD, ASK, 106, 50),
            (0, VIS, BID, 98, 4),
        ],
        {1: -1, 2: -2, 4: -3},
    )
    assert groups == [0, -1, -1, 0, -1, 0]
    assert table == [(0, T0, ASK, 7, 98, False)]


def test_leading_and_trailing_transparent_rows() -> None:
    groups, table = run_with_ids(
        [(0, Action.ADD, ASK, 103, 5), (0, VIS, ASK, 101, 1), (0, Action.ADD, ASK, 104, 5)],
        {0: -1, 2: -2},
    )
    assert groups == [-1, 0, -1]
    assert table == [(0, T0, BID, 1, 101, False)]


@pytest.mark.parametrize("order_id", [0, 7])
def test_non_negative_id_non_exec_row_still_breaks(order_id: int) -> None:
    groups, table = run_with_ids(
        [(0, VIS, ASK, 101, 10), (0, Action.ADD, ASK, 103, 30), (0, VIS, ASK, 102, 20)],
        {1: order_id},
    )
    assert groups == [0, -1, 1]
    assert [(g[3], g[4]) for g in table] == [(10, 101), (20, 102)]


def test_breaking_row_next_to_transparent_row_still_breaks() -> None:
    groups, _ = run_with_ids(
        [
            (0, VIS, ASK, 101, 1),
            (0, Action.ADD, ASK, 103, 1),
            (0, Action.ADD, ASK, 104, 1),
            (0, VIS, ASK, 102, 1),
        ],
        {1: 9, 2: -1},
    )
    assert groups == [0, -1, -1, 1]


@pytest.mark.parametrize(("first", "second"), [(VIS, HID), (HID, VIS)])
def test_transparent_row_does_not_merge_visible_and_hidden(first: Action, second: Action) -> None:
    groups, table = run_with_ids(
        [(0, first, ASK, 101, 1), (0, Action.ADD, ASK, 103, 9), (0, second, ASK, 102, 2)],
        {1: -1},
    )
    assert groups == [0, -1, 1]
    assert [(g[3], g[5]) for g in table] == [(1, first == HID), (2, second == HID)]


@pytest.mark.parametrize(("ts_offset", "side"), [(1, ASK), (0, BID)], ids=["ts", "side"])
def test_transparent_row_does_not_hide_ts_or_side_change(ts_offset: int, side: int) -> None:
    groups, _ = run_with_ids(
        [(0, VIS, ASK, 101, 1), (0, Action.ADD, ASK, 103, 9), (ts_offset, VIS, side, 102, 2)],
        {1: -1},
    )
    assert groups == [0, -1, 1]


def test_exec_rows_with_negative_order_id_group_normally() -> None:
    # executions against pre-window volume carry the aggregate's negative ID
    groups, table = run_with_ids([(0, VIS, ASK, 101, 10), (0, VIS, ASK, 102, 20)], {0: -1, 1: -2})
    assert groups == [0, 0]
    assert table == [(0, T0, BID, 30, 102, False)]


@pytest.mark.parametrize("seed", [3, 4])
def test_random_stream_with_transparent_rows_matches_reference(seed: int) -> None:
    ev = random_stream(seed, 20_000)
    rng = np.random.default_rng(seed + 100)
    negative = rng.random(len(ev)) < 0.5  # execs too: their sign must not matter
    ev["order_id"][negative] *= -1
    assert_matches_reference(ev)


def test_lobster_two_level_sweep_is_one_group(tmp_path: Path) -> None:
    # (message line, orderbook row "ask1,size,bid1,size,ask2,size,bid2,size"), prices x1e4
    day = [
        ("34200.1,1,5,7,1000000,1", "1010000,10,1000000,17,1020000,20,990000,10"),
        # two executions at one ts take out ask levels 1 and 2; deeper prices enter the window
        ("34200.5,4,11,10,1010000,-1", "1020000,20,1000000,17,1030000,30,990000,10"),
        ("34200.5,4,12,20,1020000,-1", "1030000,30,1000000,17,1040000,40,990000,10"),
    ]
    messages = tmp_path / "message.csv"
    orderbook = tmp_path / "orderbook.csv"
    messages.write_text("".join(m + "\n" for m, _ in day))
    orderbook.write_text("".join(o + "\n" for _, o in day))
    tick = Decimal("0.01")
    ev = load_lobster_day(
        messages, orderbook, trading_date=date(2012, 6, 21), tick_size=tick, levels=2
    ).events

    execs = np.flatnonzero(ev["action"] == VIS)
    assert len(execs) == 2
    between = ev[execs[0] + 1 : execs[1]]
    # precondition: the loader interleaves its synthetic aggregate ADD
    assert len(between) > 0
    assert (between["action"] == Action.ADD).all()
    assert (between["order_id"] < 0).all()

    out = _aggressor.assign_aggressor_groups(ev)
    assert out["agg_group"][execs].tolist() == [0, 0]
    assert (np.delete(out["agg_group"], execs) == -1).all()
    ts = int(ev["ts_ns"][execs[0]])
    worst = dollars_to_ticks(1_020_000, source="lobster", tick_size=tick)  # $102.00 ask
    assert as_groups(_aggressor.aggressor_table(out)) == [(0, ts, BID, 30, worst, False)]


# --- hidden executions --------------------------------------------------------------------


@pytest.mark.parametrize("resting", [BID, ASK])
def test_hidden_run_forms_one_hidden_group(resting: int) -> None:
    worst = 102 if resting == ASK else 98
    groups, table = run([(0, HID, resting, 100, 5), (0, HID, resting, worst, 6)])
    assert groups == [0, 0]
    assert table == [(0, T0, -resting, 11, worst, True)]


@pytest.mark.parametrize(("first", "second"), [(VIS, HID), (HID, VIS)])
def test_visible_and_hidden_at_same_ts_and_side_are_separate(first: Action, second: Action) -> None:
    groups, table = run(
        [
            (0, first, ASK, 100, 1),
            (0, first, ASK, 101, 2),
            (0, second, ASK, 102, 4),
            (0, second, ASK, 103, 8),
        ]
    )
    assert groups == [0, 0, 1, 1]
    assert table == [
        (0, T0, BID, 3, 101, first == HID),
        (1, T0, BID, 12, 103, second == HID),
    ]


def test_alternating_visible_hidden_is_not_merged_across() -> None:
    # "consecutive" messages only: the hidden exec ends the first visible group
    groups, table = run(
        [
            (0, VIS, ASK, 100, 1),
            (0, HID, ASK, 100, 2),
            (0, VIS, ASK, 101, 4),
        ]
    )
    assert groups == [0, 1, 2]
    assert [(g[3], g[5]) for g in table] == [(1, False), (2, True), (4, False)]


# --- non-exec rows, ids, empty input ------------------------------------------------------


def test_group_ids_are_sequential_in_stream_order() -> None:
    groups, table = run(
        [
            (0, Action.ADD, BID, 99, 100),
            (1, VIS, BID, 99, 10),
            (1, VIS, BID, 98, 10),
            (2, Action.CANCEL_FULL, ASK, 101, 5),
            (3, HID, ASK, 101, 3),
            (4, Action.ADD, ASK, 102, 5),
            (5, VIS, ASK, 102, 5),
            (6, Action.HALT, BID, 0, 0),
        ]
    )
    assert groups == [-1, 0, 0, -1, 1, -1, 2, -1]
    assert [g[0] for g in table] == [0, 1, 2]
    assert [g[1] for g in table] == [T0 + 1, T0 + 3, T0 + 5]


def test_stale_agg_group_values_are_overwritten() -> None:
    ev = make([(0, Action.ADD, BID, 99, 1), (0, VIS, BID, 99, 1), (1, Action.CLEAR, BID, 0, 0)])
    ev["agg_group"] = 41
    out = _aggressor.assign_aggressor_groups(ev)
    assert out["agg_group"].tolist() == [-1, 0, -1]


def test_no_exec_events() -> None:
    ev = make([(i, a, BID, 100, 1) for i, a in enumerate(NON_EXEC_ACTIONS)])
    out = _aggressor.assign_aggressor_groups(ev)
    assert out["agg_group"].tolist() == [-1] * len(NON_EXEC_ACTIONS)
    table = _aggressor.aggressor_table(out)
    assert len(table) == 0
    assert_table_dtype(table)


def test_empty_input() -> None:
    out = _aggressor.assign_aggressor_groups(empty_events(0))
    assert out.shape == (0,)
    assert out.dtype == EVENT_DTYPE
    table = _aggressor.aggressor_table(out)
    assert table.shape == (0,)
    assert_table_dtype(table)


# --- copy semantics and dtypes ------------------------------------------------------------


def test_returns_copy_and_does_not_mutate_input() -> None:
    ev = make(
        [
            (0, Action.ADD, ASK, 100, 9),
            (1, VIS, ASK, 100, 4),
            (1, VIS, ASK, 101, 4),
            (1, HID, ASK, 101, 4),
        ]
    )
    before = ev.copy()
    out = _aggressor.assign_aggressor_groups(ev)
    assert np.array_equal(ev, before)
    assert not np.shares_memory(out, ev)
    assert out.dtype == EVENT_DTYPE
    assert out.shape == ev.shape
    for name in ("ts_ns", "side", "price_ticks", "size", "order_id", "action"):
        assert np.array_equal(out[name], ev[name]), name
    assert out["agg_group"].tolist() == [-1, 0, 0, 1]


def test_accepts_read_only_input() -> None:
    ev = make([(0, VIS, ASK, 100, 4), (0, VIS, ASK, 101, 4)])
    ev.setflags(write=False)
    out = _aggressor.assign_aggressor_groups(ev)
    assert out["agg_group"].tolist() == [0, 0]
    assert ev["agg_group"].tolist() == [-1, -1]


def test_table_fields_and_does_not_mutate_events() -> None:
    out = _aggressor.assign_aggressor_groups(make([(0, VIS, ASK, 100, 4)]))
    before = out.copy()
    table = _aggressor.aggressor_table(out)
    assert_table_dtype(table)
    assert np.array_equal(out, before)


# --- numba core ---------------------------------------------------------------------------


def test_core_is_njit_compiled_with_cache() -> None:
    core: Any = _aggressor._assign_groups_core
    assert isinstance(_aggressor._assign_groups_core, CPUDispatcher)
    assert core.targetoptions.get("nopython") is True
    assert not isinstance(core._cache, NullCache), "core must use cache=True"


def test_public_function_uses_the_core(monkeypatch: pytest.MonkeyPatch) -> None:
    core: Any = _aggressor._assign_groups_core
    calls: list[int] = []

    def spy(*args: Any) -> Any:
        calls.append(1)
        return core(*args)

    monkeypatch.setattr(_aggressor, "_assign_groups_core", spy)
    out = _aggressor.assign_aggressor_groups(make([(0, VIS, ASK, 100, 4)]))
    assert calls
    assert out["agg_group"].tolist() == [0]


# --- consistency with a pure-Python reimplementation --------------------------------------


def py_reference(ev: np.ndarray) -> tuple[list[int], list[Group]]:
    ids: list[int] = []
    table: list[list[Any]] = []
    prev: tuple[int, int, int] | None = None
    for row in ev:
        action, side, ts = int(row["action"]), int(row["side"]), int(row["ts_ns"])
        if action not in EXEC_ACTIONS:
            ids.append(-1)
            if int(row["order_id"]) >= 0:
                prev = None
            continue
        price, size = int(row["price_ticks"]), int(row["size"])
        key = (action, side, ts)
        if key != prev:
            table.append([len(table), ts, -side, 0, price, action == int(HID)])
            prev = key
        group = table[-1]
        group[3] += size
        group[4] = max(group[4], price) if side == ASK else min(group[4], price)
        ids.append(group[0])
    return ids, [tuple(g) for g in table]  # type: ignore[misc]


def assert_matches_reference(ev: np.ndarray) -> list[Group]:
    ids, table = py_reference(ev)
    out = _aggressor.assign_aggressor_groups(ev)
    assert out["agg_group"].tolist() == ids
    got = _aggressor.aggressor_table(out)
    assert_table_dtype(got)
    assert as_groups(got) == table
    return table


def random_stream(seed: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ev = empty_events(n)
    ev["ts_ns"] = T0 + np.cumsum(rng.random(n) < 0.15)
    # exec-heavy, with runs of the same action and side so that long groups occur
    others = [int(a) for a in NON_EXEC_ACTIONS]
    action = rng.choice([int(VIS), int(HID), *others], size=n, p=[0.6, 0.22] + [0.03] * 6)
    # sticky: each row repeats the previous draw's action with probability 0.7
    draw = np.maximum.accumulate(np.where(rng.random(n) < 0.3, np.arange(n), 0))
    ev["action"] = action[draw]
    ev["side"] = np.where(np.cumsum(rng.random(n) < 0.1) % 2 == 0, BID, ASK)
    ev["price_ticks"] = rng.integers(9_990, 10_011, size=n)
    ev["size"] = rng.integers(1, 500, size=n)
    ev["order_id"] = np.arange(1, n + 1)
    return ev


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_large_random_stream_matches_reference(seed: int) -> None:
    ev = random_stream(seed, 20_000)
    table = assert_matches_reference(ev)
    # guard against a vacuous stream: both kinds, both sides, real multi-row groups
    assert {(g[2], g[5]) for g in table} == {(BID, False), (BID, True), (ASK, False), (ASK, True)}
    assert int(np.isin(ev["action"], EXEC_ACTIONS).sum()) > 2 * len(table)


row_strategy = st.tuples(
    st.integers(0, 2),
    st.sampled_from([VIS, VIS, VIS, HID, HID, Action.ADD, Action.CANCEL_FULL]),
    st.sampled_from([BID, ASK]),
    st.integers(98, 102),
    st.integers(1, 100),
)


@settings(max_examples=200, deadline=None, derandomize=True)
@given(st.lists(row_strategy, max_size=30))
def test_property_matches_reference(rows: list[Row]) -> None:
    assert_matches_reference(make(sorted(rows, key=lambda r: r[0])))
