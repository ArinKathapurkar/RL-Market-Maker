"""Unit tests for rlmm.data.schema (T2): dtype, conversions and action maps."""

import ast
import inspect
import textwrap
from collections.abc import Callable
from datetime import date
from decimal import Decimal

import numpy as np
import pytest
from rlmm.data.schema import (
    ASK,
    BID,
    EVENT_DTYPE,
    LOBSTER_TYPE_MAP,
    Action,
    dollars_to_ticks,
    empty_events,
    fee_units,
    lobster_ts_to_ns,
    map_databento_action,
    ticks_to_dollars,
)
from rlmm.errors import DataFormatError

from rlmm.data import schema

TICK = Decimal("0.01")

# Independently derived: 2012-06-21 09:30 EDT (UTC-4) = 13:30 UTC.
NS_2012_06_21_0930_ET = 1340285400 * 10**9
# 2012-01-17 09:30 EST (UTC-5) = 14:30 UTC.
NS_2012_01_17_0930_ET = 1326810600 * 10**9


# ---- Action / constants / dtype -------------------------------------------------


def test_action_values() -> None:
    assert [a.name for a in Action] == [
        "ADD",
        "CANCEL_PARTIAL",
        "CANCEL_FULL",
        "MODIFY",
        "EXEC_VISIBLE",
        "EXEC_HIDDEN",
        "CLEAR",
        "HALT",
    ]
    assert [int(a) for a in Action] == list(range(8))


def test_side_constants() -> None:
    assert BID == 1
    assert ASK == -1


def test_event_dtype_fields() -> None:
    assert EVENT_DTYPE.names == (
        "ts_ns",
        "side",
        "price_ticks",
        "size",
        "order_id",
        "action",
        "agg_group",
    )
    expected = {
        "ts_ns": np.int64,
        "side": np.int8,
        "price_ticks": np.int64,
        "size": np.int64,
        "order_id": np.int64,
        "action": np.int8,
        "agg_group": np.int64,
    }
    for name, dt in expected.items():
        assert EVENT_DTYPE[name] == np.dtype(dt), name


@pytest.mark.parametrize("n", [0, 1, 17])
def test_empty_events_shape_and_dtype(n: int) -> None:
    ev = empty_events(n)
    assert isinstance(ev, np.ndarray)
    assert ev.shape == (n,)
    assert ev.dtype == EVENT_DTYPE


def test_empty_events_agg_group_is_none_marker() -> None:
    ev = empty_events(5)
    assert (ev["agg_group"] == -1).all()


def test_empty_events_is_writable_and_independent() -> None:
    a = empty_events(2)
    a["price_ticks"][0] = 58534
    b = empty_events(2)
    assert a["price_ticks"][0] == 58534
    assert b["price_ticks"][0] != 58534


# ---- LOBSTER type map -----------------------------------------------------------


def test_lobster_type_map_exact() -> None:
    assert dict(LOBSTER_TYPE_MAP) == {
        1: Action.ADD,
        2: Action.CANCEL_PARTIAL,
        3: Action.CANCEL_FULL,
        4: Action.EXEC_VISIBLE,
        5: Action.EXEC_HIDDEN,
        6: None,
        7: Action.HALT,
    }


def test_lobster_type_map_unknown_keys_absent() -> None:
    for k in (0, 8, -1):
        assert k not in LOBSTER_TYPE_MAP


# ---- Databento action map -------------------------------------------------------


def test_databento_add() -> None:
    assert map_databento_action("A", has_resting=False, remaining_after=0) is Action.ADD


def test_databento_cancel_partial_vs_full() -> None:
    assert map_databento_action("C", has_resting=True, remaining_after=1) is Action.CANCEL_PARTIAL
    assert map_databento_action("C", has_resting=True, remaining_after=100) is Action.CANCEL_PARTIAL
    assert map_databento_action("C", has_resting=True, remaining_after=0) is Action.CANCEL_FULL


def test_databento_modify() -> None:
    assert map_databento_action("M", has_resting=True, remaining_after=50) is Action.MODIFY


@pytest.mark.parametrize("code", ["T", "F"])
def test_databento_trade_fill_with_resting_is_visible(code: str) -> None:
    assert map_databento_action(code, has_resting=True, remaining_after=0) is Action.EXEC_VISIBLE
    assert map_databento_action(code, has_resting=True, remaining_after=10) is Action.EXEC_VISIBLE


@pytest.mark.parametrize("code", ["T", "F"])
def test_databento_trade_without_resting_is_hidden(code: str) -> None:
    assert map_databento_action(code, has_resting=False, remaining_after=0) is Action.EXEC_HIDDEN


def test_databento_clear() -> None:
    assert map_databento_action("R", has_resting=False, remaining_after=0) is Action.CLEAR


def test_databento_n_is_skipped() -> None:
    assert map_databento_action("N", has_resting=False, remaining_after=0) is None


@pytest.mark.parametrize("code", ["X", "", "a", "AA", "Z"])
def test_databento_unknown_code_raises(code: str) -> None:
    with pytest.raises(DataFormatError):
        map_databento_action(code, has_resting=False, remaining_after=0)


# ---- Price conversion -----------------------------------------------------------


def test_lobster_price_to_ticks() -> None:
    # 5853400 = $585.34 * 1e4; $0.01 tick => 58534 ticks.
    assert dollars_to_ticks(5853400, source="lobster", tick_size=TICK) == 58534


def test_databento_price_to_ticks_matches_lobster() -> None:
    # $585.34 in 1e-9 fixed point.
    raw = 585_340_000_000
    assert dollars_to_ticks(raw, source="databento", tick_size=TICK) == 58534
    assert dollars_to_ticks(raw, source="databento", tick_size=TICK) == dollars_to_ticks(
        5853400, source="lobster", tick_size=TICK
    )


def test_ticks_conversion_returns_python_int() -> None:
    t = dollars_to_ticks(5853400, source="lobster", tick_size=TICK)
    assert isinstance(t, int)
    assert not isinstance(t, bool)


def test_lobster_one_tick_and_zero() -> None:
    assert dollars_to_ticks(100, source="lobster", tick_size=TICK) == 1
    assert dollars_to_ticks(0, source="lobster", tick_size=TICK) == 0


def test_lobster_other_tick_size() -> None:
    # $0.0001 tick: LOBSTER units are already ticks.
    assert dollars_to_ticks(5853401, source="lobster", tick_size=Decimal("0.0001")) == 5853401


@pytest.mark.parametrize(
    ("source", "raw"),
    [
        ("lobster", 5853450),  # $585.345, half a tick
        ("lobster", 5853401),
        ("databento", 585_345_000_000),
        ("databento", 585_340_000_001),
    ],
)
def test_off_tick_price_raises(source: str, raw: int) -> None:
    with pytest.raises(DataFormatError):
        dollars_to_ticks(raw, source=source, tick_size=TICK)  # type: ignore[arg-type]


def test_ticks_to_dollars() -> None:
    d = ticks_to_dollars(58534, TICK)
    assert isinstance(d, Decimal)
    assert d == Decimal("585.34")


def test_ticks_dollars_roundtrip_exact() -> None:
    for ticks in (0, 1, 58534, 1_000_000):
        raw = int(ticks_to_dollars(ticks, TICK) * 10_000)
        assert dollars_to_ticks(raw, source="lobster", tick_size=TICK) == ticks


# ---- Timestamps -----------------------------------------------------------------


def test_lobster_ts_open_edt() -> None:
    got = lobster_ts_to_ns(Decimal(34200), date(2012, 6, 21))
    assert got == NS_2012_06_21_0930_ET


def test_lobster_ts_open_est_dst_differs() -> None:
    got = lobster_ts_to_ns(Decimal(34200), date(2012, 1, 17))
    assert got == NS_2012_01_17_0930_ET


def test_lobster_ts_fractional_nanoseconds_exact() -> None:
    got = lobster_ts_to_ns(Decimal("34200.123456789"), date(2012, 6, 21))
    assert got == NS_2012_06_21_0930_ET + 123_456_789


def test_lobster_ts_midnight_edt() -> None:
    # 00:00 EDT = 04:00 UTC.
    got = lobster_ts_to_ns(Decimal(0), date(2012, 6, 21))
    assert got == NS_2012_06_21_0930_ET - 34200 * 10**9 + 0


def test_lobster_ts_returns_int_and_is_monotonic() -> None:
    a = lobster_ts_to_ns(Decimal("34200.000000001"), date(2012, 6, 21))
    b = lobster_ts_to_ns(Decimal("34200.000000002"), date(2012, 6, 21))
    assert isinstance(a, int)
    assert b == a + 1


# ---- Fees -----------------------------------------------------------------------


def test_fee_units_integer_1e4() -> None:
    assert fee_units(Decimal("0.0020")) == 20
    assert fee_units(Decimal("0.0030")) == 30
    assert fee_units(Decimal("-0.0030")) == -30
    assert fee_units(Decimal("0")) == 0
    assert isinstance(fee_units(Decimal("0.0020")), int)


# ---- No floats in conversion paths ----------------------------------------------


@pytest.mark.parametrize(
    "fn",
    [
        dollars_to_ticks,
        ticks_to_dollars,
        lobster_ts_to_ns,
        map_databento_action,
        fee_units,
    ],
)
def test_no_float_in_conversion_source(fn: Callable[..., object]) -> None:
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id != "float"
        if isinstance(node, ast.Constant):
            assert not isinstance(node.value, float)


def test_module_exposes_no_float_constants() -> None:
    for name in dir(schema):
        if name.startswith("_"):
            continue
        assert not isinstance(getattr(schema, name), float), name
