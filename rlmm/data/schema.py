"""Normalized event schema, unit conversions and source action maps.

Price/tick and timestamp conversion lives only here. Decimal and int only; no floats.
"""

from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from enum import IntEnum
from types import MappingProxyType
from typing import Literal
from zoneinfo import ZoneInfo

import numpy as np

from rlmm.errors import DataFormatError


class Action(IntEnum):
    ADD = 0
    CANCEL_PARTIAL = 1
    CANCEL_FULL = 2
    MODIFY = 3
    EXEC_VISIBLE = 4
    EXEC_HIDDEN = 5
    CLEAR = 6
    HALT = 7


BID: int = 1
ASK: int = -1

EVENT_DTYPE: np.dtype[np.void] = np.dtype(
    [
        ("ts_ns", np.int64),
        ("side", np.int8),
        ("price_ticks", np.int64),
        ("size", np.int64),
        ("order_id", np.int64),
        ("action", np.int8),
        ("agg_group", np.int64),
    ]
)

_ET = ZoneInfo("America/New_York")
_NS_PER_SEC = 10**9
_SOURCE_SCALE: Mapping[str, int] = MappingProxyType({"lobster": 10**4, "databento": 10**9})

LOBSTER_TYPE_MAP: Mapping[int, Action | None] = MappingProxyType(
    {
        1: Action.ADD,
        2: Action.CANCEL_PARTIAL,
        3: Action.CANCEL_FULL,
        4: Action.EXEC_VISIBLE,
        5: Action.EXEC_HIDDEN,
        6: None,
        7: Action.HALT,
    }
)


def empty_events(n: int) -> np.ndarray[tuple[int], np.dtype[np.void]]:
    """Zeroed event array of length n; agg_group is -1 (no aggressor group)."""
    ev = np.zeros(n, dtype=EVENT_DTYPE)
    ev["agg_group"] = -1
    return ev


def dollars_to_ticks(
    price: Decimal | int, *, source: Literal["lobster", "databento"], tick_size: Decimal
) -> int:
    """Convert a raw source price (LOBSTER $x1e4 int, Databento 1e-9 int) to integer ticks."""
    scale = _SOURCE_SCALE.get(source)
    if scale is None:
        raise DataFormatError("<conversion>", -1, f"unknown price source {source!r}")
    raw = Decimal(price)
    if raw != raw.to_integral_value():
        raise DataFormatError("<conversion>", -1, f"raw price {price} is not integral")
    ticks = raw / (Decimal(scale) * tick_size)
    if ticks != ticks.to_integral_value():
        raise DataFormatError(
            "<conversion>", -1, f"price {price} ({source}) is off-tick for tick_size {tick_size}"
        )
    return int(ticks)


def ticks_to_dollars(ticks: int, tick_size: Decimal) -> Decimal:
    return Decimal(ticks) * tick_size


def lobster_ts_to_ns(seconds_after_midnight: Decimal, trading_date: date) -> int:
    """Seconds after ET midnight on trading_date -> UTC epoch nanoseconds (exact int)."""
    midnight = datetime(trading_date.year, trading_date.month, trading_date.day, tzinfo=_ET)
    delta = midnight.astimezone(UTC) - datetime(1970, 1, 1, tzinfo=UTC)
    midnight_ns = (delta // timedelta(microseconds=1)) * 1000
    offset = Decimal(seconds_after_midnight) * _NS_PER_SEC
    if offset != offset.to_integral_value():
        raise DataFormatError("<conversion>", -1, "timestamp has sub-nanosecond precision")
    return midnight_ns + int(offset)


def map_databento_action(action: str, *, has_resting: bool, remaining_after: int) -> Action | None:
    if action == "A":
        return Action.ADD
    if action == "C":
        return Action.CANCEL_PARTIAL if remaining_after > 0 else Action.CANCEL_FULL
    if action == "M":
        return Action.MODIFY
    if action in ("T", "F"):
        return Action.EXEC_VISIBLE if has_resting else Action.EXEC_HIDDEN
    if action == "R":
        return Action.CLEAR
    if action == "N":
        return None
    raise DataFormatError("<conversion>", -1, f"unknown Databento action {action!r}")


def fee_units(dollars_per_share: Decimal) -> int:
    """Dollars/share -> integer 1e-4 $/share units (sign preserved)."""
    units = dollars_per_share * 10**4
    if units != units.to_integral_value():
        raise DataFormatError("<conversion>", -1, f"fee {dollars_per_share} finer than 1e-4")
    return int(units)
