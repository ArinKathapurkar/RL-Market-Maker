"""Simulator pricing: offsets to prices, the shadow mid (Q2), the post-only clamp, Obs (T13).

This module also holds the scenario builder shared with test_sim_lifecycle.py and
test_sim_accounting.py.

Conventions of the scenarios:

* times are milliseconds after the session start T0; the book is seeded before T0;
* an event's `side` is the resting side. A hidden execution fills bots at or better than its
  price and never changes the shadow book, so it is the simplest way to fill a bot;
* a quote is submitted right after `advance_to(t)`, so t is its decision time.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from engine._aggressor import assign_aggressor_groups
from rlmm.config import RunConfig, SessionWindow, load_config
from rlmm.data.schema import ASK, BID, Action, empty_events
from rlmm.strategies.base import Obs, Quote

if TYPE_CHECKING:
    from engine.sim import Simulator

ROOT = Path(__file__).resolve().parents[2]
NS = 1_000_000_000
MS = 1_000_000
T0 = 1_340_287_200 * NS  # 2012-06-21 10:00:00 ET
NOQ = Quote(None, None)


def at(ms: float) -> int:
    return T0 + round(ms * MS)


def make_cfg(
    *,
    engine: dict[str, Any] | None = None,
    rules: dict[str, Any] | None = None,
    session: dict[str, Any] | None = None,
) -> RunConfig:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    return cfg.model_copy(
        update={
            "engine": cfg.engine.model_copy(update=engine or {}),
            "rules": cfg.rules.model_copy(update=rules or {}),
            "session": cfg.session.model_copy(update=session or {}),
        }
    )


def window(stop_s: float = 10, flat_s: float = 36, end_s: float = 40) -> SessionWindow:
    return SessionWindow(T0, at(stop_s * 1000), at(flat_s * 1000), at(end_s * 1000))


class Day:
    """A hand-written event stream."""

    def __init__(self) -> None:
        self.rows: list[tuple[int, int, int, int, int, int]] = []

    def _row(self, ms: float, action: Action, side: int, price: int, size: int, oid: int) -> None:
        self.rows.append((at(ms), side, price, size, oid, int(action)))

    def add(self, ms: float, side: int, price: int, size: int, oid: int) -> None:
        self._row(ms, Action.ADD, side, price, size, oid)

    def cancel(self, ms: float, side: int, price: int, size: int, oid: int) -> None:
        self._row(ms, Action.CANCEL_PARTIAL, side, price, size, oid)

    def hidden(self, ms: float, side: int, price: int, size: int) -> None:
        self._row(ms, Action.EXEC_HIDDEN, side, price, size, 0)

    def execute(self, ms: float, side: int, *legs: tuple[int, int, int]) -> None:
        """One visible aggressor: legs are (price, size, resting order_id)."""
        for price, size, oid in legs:
            self._row(ms, Action.EXEC_VISIBLE, side, price, size, oid)

    def halt(self, ms: float) -> None:
        self._row(ms, Action.HALT, 0, 0, 0, 0)

    def events(self) -> np.ndarray:
        rows = sorted(self.rows, key=lambda r: r[0])  # stable
        out = empty_events(len(rows))
        names = ("ts_ns", "side", "price_ticks", "size", "order_id", "action")
        for i, row in enumerate(rows):
            for name, value in zip(names, row, strict=True):
                out[i][name] = value
        return assign_aggressor_groups(out)


def book(bid: int = 100, ask: int = 110, bid_size: int = 10_000, ask_size: int = 10_000) -> Day:
    """A two-sided book resting before the session start: order 1 is the bid, order 2 the ask."""
    day = Day()
    day.add(-1000, BID, bid, bid_size, 1)
    day.add(-1000, ASK, ask, ask_size, 2)
    return day


def make_sim(
    day: Day | np.ndarray,
    *,
    n_bots: int = 1,
    seed: int = 0,
    cfg: RunConfig | None = None,
    session: SessionWindow | None = None,
    tick_size_x: int = 1,
) -> Simulator:
    from engine.sim import Simulator

    return Simulator(
        day.events() if isinstance(day, Day) else day,
        cfg or make_cfg(),
        session or window(),
        n_bots,
        seed,
        backend="reference",
        tick_size_x=tick_size_x,
    )


def step(sim: Simulator, ms: float, *quotes: Quote) -> list[Obs]:
    """Advance to `ms`, then submit one quote per bot. Returns the pre-submit observations."""
    obs = sim.advance_to(at(ms))
    sim.submit(list(quotes))
    return obs


def fill_rows(fills: np.ndarray) -> list[tuple[int, int, int, int, int, bool]]:
    """(ts_ns, bot, side, price, size, maker) per fill."""
    return [
        (
            int(f["ts_ns"]),
            int(f["bot"]),
            int(f["side"]),
            int(f["price_ticks"]),
            int(f["size"]),
            bool(f["maker"]),
        )
        for f in fills
    ]


class Scripted:
    """A strategy driven by a function; it records what it is shown."""

    name = "scripted"

    def __init__(self, fn: Callable[[Obs], Quote]) -> None:
        self.fn = fn
        self.seen: list[Obs] = []
        self.calls: list[str] = []

    def reset(self, seed: int) -> None:
        self.calls.append("reset")

    def on_step(self, obs: Obs) -> Quote:
        self.calls.append("on_step")
        self.seen.append(obs)
        return self.fn(obs)


def constant(bid: int | None, ask: int | None) -> Scripted:
    """Keeps asking for the same quote, even when quoting is closed."""
    return Scripted(lambda _obs: Quote(bid, ask))


def quoted(day: Day, quote: Quote) -> Obs:
    """The observation one decision step after submitting `quote` at T0."""
    sim = make_sim(day)
    step(sim, 0, quote)
    return sim.advance_to(at(100))[0]


# ------------------------------------------------------------- exports


def test_engine_exports_only_the_simulator() -> None:
    import engine
    from engine.sim import Simulator

    assert engine.__all__ == ["Simulator"]
    assert engine.Simulator is Simulator


# ------------------------------------------------------------- offset -> price


@pytest.mark.parametrize("offset", range(6))
def test_half_tick_mid_maps_offsets_away_from_the_mid(offset: int) -> None:
    # bid 100, ask 101: mid 100.5. bid = floor(100.5 - o), ask = ceil(100.5 + o).
    obs = quoted(book(100, 101), Quote(offset, offset))
    assert obs.own_bid == 100 - offset
    assert obs.own_ask == 101 + offset


@pytest.mark.parametrize("offset", range(6))
def test_integer_mid_bid(offset: int) -> None:
    obs = quoted(book(100, 102), Quote(offset, None))
    assert obs.own_bid == 101 - offset
    assert obs.own_ask is None


@pytest.mark.parametrize("offset", range(6))
def test_integer_mid_ask(offset: int) -> None:
    obs = quoted(book(100, 102), Quote(None, offset))
    assert obs.own_ask == 101 + offset
    assert obs.own_bid is None


@pytest.mark.parametrize(("offset", "bid", "ask"), [(0, 101, 102), (1, 100, 103), (2, 99, 104)])
def test_wider_half_tick_mid(offset: int, bid: int, ask: int) -> None:
    obs = quoted(book(100, 103), Quote(offset, offset))
    assert (obs.own_bid, obs.own_ask) == (bid, ask)


def test_no_quote_places_nothing() -> None:
    obs = quoted(book(100, 101), NOQ)
    assert obs.own_bid is None
    assert obs.own_ask is None
    assert (obs.book_bid, obs.book_ask) == (100, 101)


def test_price_follows_the_shadow_mid() -> None:
    day = book(100, 110)
    day.add(50, BID, 104, 200, 3)  # mid moves from 105 to 107
    sim = make_sim(day)
    step(sim, 0, Quote(2, None))
    obs = step(sim, 100, Quote(2, None))
    assert obs[0].own_bid == 103
    assert sim.advance_to(at(200))[0].own_bid == 105


def test_event_at_the_decision_time_is_seen_by_that_decision() -> None:
    day = book(100, 110)
    day.add(100, BID, 104, 200, 3)
    sim = make_sim(day)
    obs = step(sim, 100, Quote(0, None))[0]
    assert obs.shadow_bid == 104
    assert sim.advance_to(at(200))[0].own_bid == 107


# ------------------------------------------------------------- observations


def test_first_observation() -> None:
    sim = make_sim(book(100, 101, bid_size=500, ask_size=700), n_bots=3)
    obs = sim.advance_to(at(0))
    assert len(obs) == 3
    for o in obs:
        assert o.ts_ns == at(0)
        assert o.can_quote is True
        assert (o.shadow_bid, o.shadow_ask) == (100, 101)
        assert (o.shadow_bid_size, o.shadow_ask_size) == (500, 700)
        assert (o.book_bid, o.book_ask) == (100, 101)
        assert (o.book_bid_size, o.book_ask_size) == (500, 700)
        assert o.mid_x2 == 201
        assert o.inventory == 0
        assert o.own_bid is None
        assert o.own_ask is None


def test_time_left_decreases() -> None:
    sim = make_sim(book())
    first = sim.advance_to(at(0))[0].time_left_ns
    second = sim.advance_to(at(100))[0].time_left_ns
    assert first - second == 100 * MS
    assert second > 0


def test_combined_book_includes_bot_quotes_and_shadow_does_not() -> None:
    obs = quoted(book(100, 110, bid_size=500, ask_size=700), Quote(0, None))
    assert (obs.book_bid, obs.book_bid_size) == (105, 100)
    assert (obs.book_ask, obs.book_ask_size) == (110, 700)
    assert (obs.shadow_bid, obs.shadow_bid_size) == (100, 500)


def test_quote_joining_the_best_adds_to_the_combined_size() -> None:
    obs = quoted(book(100, 110, bid_size=500, ask_size=700), Quote(5, 5))
    assert (obs.own_bid, obs.own_ask) == (100, 110)
    assert (obs.book_bid_size, obs.book_ask_size) == (600, 800)
    assert (obs.shadow_bid_size, obs.shadow_ask_size) == (500, 700)


# ------------------------------------------------------------- Q2: mid and post-only


def test_bid_crossing_another_bots_ask_is_clamped_one_tick_behind_it() -> None:
    sim = make_sim(book(100, 110), n_bots=2)
    step(sim, 0, Quote(None, 0), NOQ)  # bot 0 offers at 105
    step(sim, 100, Quote(None, 0), Quote(0, None))  # bot 1 would bid 105
    obs = sim.advance_to(at(200))
    assert obs[0].own_ask == 105
    assert obs[1].own_bid == 104
    assert len(sim.fills) == 0  # post-only: nothing trades


def test_ask_crossing_another_bots_bid_is_clamped_one_tick_behind_it() -> None:
    sim = make_sim(book(100, 110), n_bots=2)
    step(sim, 0, Quote(0, None), NOQ)  # bot 0 bids 105
    step(sim, 100, Quote(0, None), Quote(None, 0))  # bot 1 would offer 105
    obs = sim.advance_to(at(200))
    assert obs[0].own_bid == 105
    assert obs[1].own_ask == 106
    assert len(sim.fills) == 0


def test_mid_comes_from_the_shadow_book_not_the_combined_book() -> None:
    # Bot 0's ask at 105 makes the combined mid 102.5; the shadow mid stays 105.
    sim = make_sim(book(100, 110), n_bots=2)
    step(sim, 0, Quote(None, 0), NOQ)
    step(sim, 100, Quote(None, 0), Quote(3, None))
    obs = sim.advance_to(at(200))
    assert obs[1].own_bid == 102
    assert obs[1].mid_x2 == 210


def test_clamped_price_that_does_not_change_keeps_the_order() -> None:
    day = book(100, 110)
    day.hidden(150, BID, 100, 30)  # both fills must come from the same resting order
    day.hidden(250, BID, 100, 30)
    sim = make_sim(day, n_bots=2)
    step(sim, 0, Quote(None, 0), NOQ)
    step(sim, 100, Quote(None, 0), Quote(0, None))
    step(sim, 200, Quote(None, 0), Quote(0, None))
    sim.advance_to(at(300))
    assert [(int(f["bot"]), int(f["price_ticks"])) for f in sim.fills] == [(1, 104), (1, 104)]
    assert len(set(sim.fills["order_ref"].tolist())) == 1


@pytest.mark.parametrize("seed", range(6))
def test_bot_quotes_submitted_in_the_same_step_never_cross(seed: int) -> None:
    # Both want 105. Whichever the permutation places second is clamped behind the first.
    sim = make_sim(book(100, 110), n_bots=2, seed=seed)
    step(sim, 0, Quote(0, None), Quote(None, 0))
    obs = sim.advance_to(at(100))
    assert (obs[0].own_bid, obs[1].own_ask) in {(105, 106), (104, 105)}
    assert len(sim.fills) == 0


@pytest.mark.parametrize("side", [BID, ASK])
def test_quote_never_crosses_the_shadow_opposite_best(side: int) -> None:
    obs = quoted(book(100, 101), Quote(0, None) if side == BID else Quote(None, 0))
    price = obs.own_bid if side == BID else obs.own_ask
    assert price == (100 if side == BID else 101)


# ------------------------------------------------------------- tick_size_x


def quoted_in_ticks(day: Day, k: int, quote: Quote) -> Obs:
    sim = make_sim(day, tick_size_x=k)
    step(sim, 0, quote)
    return sim.advance_to(at(100))[0]


@pytest.mark.parametrize(
    ("k", "bid", "ask", "offset", "own_bid", "own_ask"),
    [
        # mid 203 is between the grid points 202 and 204
        (2, 200, 206, 0, 202, 204),
        (2, 200, 206, 1, 200, 206),
        (2, 200, 206, 5, 192, 214),
        # mid 10_150 is between 10_100 and 10_200
        (100, 10_000, 10_300, 0, 10_100, 10_200),
        (100, 10_000, 10_300, 1, 10_000, 10_300),
        (100, 10_000, 10_300, 5, 9_600, 10_700),
        # one-tick spread: mid on a half tick
        (100, 10_000, 10_100, 0, 10_000, 10_100),
        (100, 10_000, 10_100, 2, 9_800, 10_300),
    ],
)
def test_prices_are_floored_and_ceiled_to_the_tick_grid(
    k: int, bid: int, ask: int, offset: int, own_bid: int, own_ask: int
) -> None:
    obs = quoted_in_ticks(book(bid, ask), k, Quote(offset, offset))
    assert (obs.own_bid, obs.own_ask) == (own_bid, own_ask)


@pytest.mark.parametrize(
    ("k", "bid", "ask", "mid"), [(2, 200, 220, 210), (100, 10_000, 11_000, 10_500)]
)
@pytest.mark.parametrize("first", [BID, ASK])
def test_post_only_clamp_steps_one_tick_of_the_grid(
    k: int, bid: int, ask: int, mid: int, first: int
) -> None:
    resting = Quote(0, None) if first == BID else Quote(None, 0)
    crossing = Quote(None, 0) if first == BID else Quote(0, None)
    sim = make_sim(book(bid, ask), n_bots=2, tick_size_x=k)
    step(sim, 0, resting, NOQ)
    step(sim, 100, resting, crossing)
    obs = sim.advance_to(at(200))[1]
    if first == BID:
        assert obs.own_ask == mid + k
    else:
        assert obs.own_bid == mid - k
