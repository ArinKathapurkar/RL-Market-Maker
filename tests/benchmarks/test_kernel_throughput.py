"""Isolated throughput of `engine.match.NumbaKernel` (T12): at least 1,000,000 events/s.

The stream is the synthetic LOBSTER fixture, tiled to at least 5M events with a CLEAR before each
copy. The fixture has several seconds between messages, so keeping its clock would mean dozens of
bot decisions per event, which measures no real feed. Timestamps are therefore re-stamped: each
distinct timestamp follows the previous one by 10 ms (10 events per 100 ms decision), which keeps
the order of events and every same-time group.

One bot cancels and re-quotes both sides at the best every 100 ms. All ops are built beforehand
and the whole stream goes through one `run` call, so only the kernel is timed. Compilation is
warmed up first.
"""

import time
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from engine._aggressor import assign_aggressor_groups
from engine._types import OP_CANCEL, OP_DTYPE, OP_NEW, Q_BACK, SRC_MBO, KernelParams
from engine.match import NumbaKernel
from engine.reference import ReferenceBook
from rlmm.data.lobster import load_lobster_day
from rlmm.data.schema import ASK, BID, Action, empty_events

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic"
MIN_EVENTS = 5_000_000
TARGET_EVENTS_PER_S = 1_000_000
STEP_NS = 10_000_000  # between distinct event timestamps
DECISION_NS = 100_000_000
T0 = 1_000_000_000_000
PARAMS = KernelParams(SRC_MBO, Q_BACK, True, 2, 1)


def _day() -> np.ndarray:
    """One copy: CLEAR then the fixture day, on the compressed clock starting at T0."""
    day = load_lobster_day(
        FIXTURE_DIR / "SYNTH_2012-06-21_34200_57600_message_10.csv",
        FIXTURE_DIR / "SYNTH_2012-06-21_34200_57600_orderbook_10.csv",
        trading_date=date(2012, 6, 21),
        tick_size=Decimal("0.01"),
        levels=10,
    )
    events = assign_aggressor_groups(day.events)
    out = empty_events(len(events) + 1)
    out[1:] = events
    out["action"][0] = Action.CLEAR
    out["side"][0] = BID
    rank = np.unique(events["ts_ns"], return_inverse=True)[1]
    out["ts_ns"][0] = T0
    out["ts_ns"][1:] = T0 + (rank + 1) * STEP_NS
    return out


def _quotes(day: np.ndarray) -> list[tuple[int, int, int]]:
    """(time offset from T0, best bid, best ask) every DECISION_NS over one copy."""
    book = ReferenceBook()
    out: list[tuple[int, int, int]] = []
    due = T0 + DECISION_NS
    for i in range(len(day)):
        while int(day["ts_ns"][i]) > due:
            bid, ask, _, _ = book.l1()
            out.append((due - T0, bid, ask))
            due += DECISION_NS
        book.apply(day[i], i)
    return out


def _stream() -> tuple[np.ndarray, np.ndarray]:
    day = _day()
    copies = -(-MIN_EVENTS // len(day))
    period = int(day["ts_ns"][-1]) - T0 + STEP_NS
    events = np.tile(day, copies)
    events["ts_ns"] += np.repeat(np.arange(copies) * period, len(day))
    groups = int(day["agg_group"].max()) + 1
    shift = np.repeat(np.arange(copies) * groups, len(day))
    events["agg_group"] = np.where(events["agg_group"] >= 0, events["agg_group"] + shift, -1)

    rows: list[tuple[int, int, int, int, int, int, int]] = []
    ref = 0
    live = {BID: 0, ASK: 0}
    for offset, bid, ask in _quotes(day):
        for side, price in ((BID, bid), (ASK, ask)):
            ts = T0 + offset
            if live[side]:
                rows.append((ts, 0, side, OP_CANCEL, 0, 0, live[side]))
                live[side] = 0
            if price:
                ref += 1
                live[side] = ref
                rows.append((ts, 0, side, OP_NEW, price, 100, ref))
    # every copy starts by cancelling whatever the previous one left resting
    head = [(T0, 0, side, OP_CANCEL, 0, 0, live[side]) for side in (BID, ASK) if live[side]]
    one = np.array(head + rows, dtype=OP_DTYPE)
    ops = np.tile(one, copies)
    ops["ts_ns"] += np.repeat(np.arange(copies) * period, len(one))
    ops["order_ref"] += np.repeat(np.arange(copies) * (ref + 1), len(one))
    # the carried-over cancels name the previous copy's refs
    for i in range(len(head)):
        ops["order_ref"][i :: len(one)] -= ref + 1
    return events, ops


@pytest.mark.slow
def test_isolated_throughput_is_at_least_one_million_events_per_second() -> None:
    events, ops = _stream()
    assert len(events) >= MIN_EVENTS
    priced = events["price_ticks"][~np.isin(events["action"], [Action.HALT, Action.CLEAR])]
    lo, hi = int(priced.min()), int(priced.max())
    max_orders = int(np.sum(_day()["action"] == Action.ADD))  # each copy starts with a CLEAR
    until = int(events["ts_ns"][-1])

    warm = NumbaKernel(PARAMS, lo, hi, max_orders)
    warm.run(events[:20_000], 0, int(events["ts_ns"][19_999]), ops[:2_000])

    best = float("inf")
    for _ in range(3):
        kernel = NumbaKernel(PARAMS, lo, hi, max_orders)
        start = time.perf_counter()
        idx, fills = kernel.run(events, 0, until, ops)
        best = min(best, time.perf_counter() - start)
        assert idx == len(events)
        assert len(fills) > 1_000, "the bot is not trading, so the overlay was not exercised"

    rate = len(events) / best
    print(f"\nisolated: {rate:,.0f} events/s ({len(events):,} events, {len(ops):,} ops)")
    assert rate >= TARGET_EVENTS_PER_S, f"{rate:,.0f} events/s"
