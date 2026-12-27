"""Simulator accounting, flatten, marking, run() and determinism (T13).

Scenario builder and conventions: test_sim_pricing.py. The default book is 100 x 110.

Accounting is integer only (decisions.md section f): `cash_ticks` is the sum of signed
price x shares and excludes fees; fees follow from `maker_shares` and `taker_shares`.
`mark_ticks_x2` is read here as the mark PRICE, twice, in ticks.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from functools import cache

import numpy as np
import pytest

from engine._aggressor import assign_aggressor_groups
from engine._types import FILL_DTYPE, BotAccount
from rlmm.config import RunConfig, SessionWindow, episode_session
from rlmm.data.lobster import load_lobster_day
from rlmm.data.schema import ASK, BID, fee_units
from rlmm.strategies.base import Quote
from tests.unit.test_sim_pricing import (
    MS,
    NOQ,
    NS,
    ROOT,
    T0,
    Day,
    Scripted,
    at,
    book,
    constant,
    fill_rows,
    make_cfg,
    make_sim,
    step,
    window,
)

FIXTURE_DIR = ROOT / "tests" / "fixtures" / "synthetic"


def pnl_units(account: BotAccount, cfg: RunConfig) -> int:
    """PnL in 1e-4 $ units for a 1-cent tick (100 units)."""
    mark = account.inventory * account.mark_ticks_x2 if account.inventory else 0
    return (
        (2 * account.cash_ticks + mark) * 50
        + account.maker_shares * fee_units(cfg.fees.maker_rebate)
        - account.taker_shares * fee_units(cfg.fees.taker_fee)
    )


def position(account: BotAccount) -> tuple[int, int, int, int]:
    return (account.inventory, account.cash_ticks, account.maker_shares, account.taker_shares)


def filled_day(side: int, *sizes: int, bid_size: int = 10_000, ask_size: int = 10_000) -> Day:
    """A day that fills a bot quoting `side` at 105 with `sizes`, one per decision step."""
    day = book(bid_size=bid_size, ask_size=ask_size)
    for i, size in enumerate(sizes):
        day.hidden(100 * i + 50, side, 100 if side == BID else 110, size)
    return day


def one_sided(side: int) -> Scripted:
    return constant(0, None) if side == BID else constant(None, 0)


def takes(fills: np.ndarray) -> np.ndarray:
    return fills[~fills["maker"]]


def assert_take_times(fills: np.ndarray, stop_ms: float, ticks: list[int]) -> None:
    """Take i happens at quote_stop + ticks[i] x 10 s (plus at most the 1 ms latency)."""
    times = [int(t) for t in takes(fills)["ts_ns"]]
    assert len(times) == len(ticks)
    for ts, k in zip(times, ticks, strict=True):
        due = at(stop_ms) + k * 10 * NS
        assert due <= ts <= due + MS


# ------------------------------------------------------------- start of day


def test_every_bot_starts_flat() -> None:
    sim = make_sim(book(), n_bots=3)
    accounts = sim.accounts()
    assert len(accounts) == 3
    assert [position(a) for a in accounts] == [(0, 0, 0, 0)] * 3
    assert sim.fills.dtype == FILL_DTYPE
    assert len(sim.fills) == 0


def test_empty_day() -> None:
    sim = make_sim(Day(), seed=5, session=window(stop_s=1))
    outcome = sim.run([constant(None, None)])
    assert outcome.events_processed == 0
    assert outcome.seed == 5
    assert len(outcome.fills) == 0
    assert position(outcome.accounts[0]) == (0, 0, 0, 0)


def test_single_event_day() -> None:
    day = Day()
    day.add(-1000, BID, 100, 10, 1)
    outcome = make_sim(day, session=window(stop_s=1)).run([constant(None, None)])
    assert outcome.events_processed == 1
    assert len(outcome.fills) == 0


# ------------------------------------------------------------- maker accounting


def test_maker_round_trip_in_integer_units() -> None:
    day = book()
    day.hidden(50, BID, 100, 100)  # buy 100 at 105
    day.hidden(150, ASK, 110, 100)  # sell 100 at 108
    cfg = make_cfg()
    sim = make_sim(day, cfg=cfg)
    step(sim, 0, Quote(0, None))
    step(sim, 100, Quote(None, 3))
    obs = sim.advance_to(at(200))
    (account,) = sim.accounts()
    assert position(account) == (0, 300, 200, 0)
    assert all(type(v) is int for v in position(account))
    # +$3.00 of spread and +0.0020 x 200 = +$0.40 of rebate
    assert pnl_units(account, cfg) == 34_000
    assert obs[0].inventory == 0


@pytest.mark.parametrize(("side", "cash"), [(BID, -10_500), (ASK, 10_500)])
def test_one_maker_fill(side: int, cash: int) -> None:
    sim = make_sim(filled_day(side, 100))
    step(sim, 0, Quote(0, None) if side == BID else Quote(None, 0))
    obs = sim.advance_to(at(100))
    assert obs[0].inventory == side * 100
    assert position(sim.accounts()[0]) == (side * 100, cash, 100, 0)
    assert fill_rows(sim.fills) == [(at(50), 0, side, 105, 100, True)]


# ------------------------------------------------------------- quote stop


def test_quoting_stops_and_resting_orders_are_cancelled() -> None:
    day = book()
    for ms in (1005, 1500, 12_000):
        day.hidden(ms, BID, 100, 100)
        day.hidden(ms, ASK, 110, 100)
    sim = make_sim(day, session=window(stop_s=1))
    for i in range(10):
        step(sim, 100 * i, Quote(0, 1))
    obs = sim.advance_to(at(1000))[0]
    assert obs.can_quote is False
    sim.submit([Quote(0, 1)])  # ignored once quoting has stopped
    obs = sim.advance_to(at(1100))[0]
    assert (obs.own_bid, obs.own_ask) == (None, None)
    assert obs.can_quote is False
    sim.advance_to(at(13_000))
    assert len(sim.fills) == 0


def test_run_decides_on_the_clock_until_the_quote_stop() -> None:
    strategy = constant(0, 1)
    make_sim(book(), session=window(stop_s=1)).run([strategy])
    open_steps = [o.ts_ns for o in strategy.seen if o.can_quote]
    assert open_steps == [at(100 * i) for i in range(10)]
    assert all(o.ts_ns >= at(1000) for o in strategy.seen if not o.can_quote)
    assert strategy.calls[0] == "reset"
    assert strategy.calls.count("reset") == 1


def test_clock_comes_from_the_config() -> None:
    strategy = constant(None, None)
    cfg = make_cfg(rules={"clock_ms": 250})
    make_sim(book(), cfg=cfg, session=window(stop_s=1)).run([strategy])
    assert [o.ts_ns for o in strategy.seen if o.can_quote] == [at(250 * i) for i in range(4)]


def test_run_places_no_orders_after_the_quote_stop() -> None:
    day = book()
    for ms in (1005, 5000, 15_000):
        day.hidden(ms, BID, 100, 100)
    outcome = make_sim(day, session=window(stop_s=1)).run([constant(0, 1)])
    assert len(outcome.fills) == 0
    assert position(outcome.accounts[0]) == (0, 0, 0, 0)


# ------------------------------------------------------------- flatten


@pytest.mark.parametrize(("side", "best"), [(BID, 100), (ASK, 110)])
def test_flatten_takes_100_every_10_seconds_and_pays_the_taker_fee(side: int, best: int) -> None:
    cfg = make_cfg()
    day = filled_day(side, 100, 100, 100)
    outcome = make_sim(day, cfg=cfg, session=window(stop_s=1)).run([one_sided(side)])
    taken = takes(outcome.fills)
    assert [(int(f["side"]), int(f["price_ticks"]), int(f["size"])) for f in taken] == [
        (-side, best, 100)
    ] * 3
    assert_take_times(outcome.fills, 1000, [0, 1, 2])
    (account,) = outcome.accounts
    # bought 300 at 105 and sold at 100, or sold at 105 and bought at 110: -5 ticks x 300
    assert position(account) == (0, -1500, 300, 300)
    # -$15.00, +$0.60 rebate, -$0.90 taker fee
    assert pnl_units(account, cfg) == -153_000


def test_flatten_takes_only_what_is_left() -> None:
    outcome = make_sim(filled_day(BID, 100, 50), session=window(stop_s=1)).run([one_sided(BID)])
    assert [int(s) for s in takes(outcome.fills)["size"]] == [100, 50]
    assert_take_times(outcome.fills, 1000, [0, 1])
    assert position(outcome.accounts[0]) == (0, -750, 150, 150)


@pytest.mark.parametrize("side", [BID, ASK])
def test_flatten_does_not_walk_the_book_and_retries(side: int) -> None:
    day = filled_day(side, 100, bid_size=30, ask_size=30)
    day.add(-1000, BID, 99, 10_000, 3)
    day.add(-1000, ASK, 111, 10_000, 4)
    session = window(stop_s=1, flat_s=36)
    outcome = make_sim(day, session=session).run([one_sided(side)])
    taken = takes(outcome.fills)
    assert [int(s) for s in taken["size"]] == [30, 30, 30, 10]
    assert set(taken["price_ticks"].tolist()) == {100 if side == BID else 110}
    assert_take_times(outcome.fills, 1000, [0, 1, 2, 3])
    assert position(outcome.accounts[0]) == (0, -500, 100, 100)


@pytest.mark.parametrize(("side", "cash", "mark_x2"), [(BID, -1500, 206), (ASK, 600, 214)])
def test_leftover_is_marked_two_ticks_against_the_position(
    side: int, cash: int, mark_x2: int
) -> None:
    # Three takes of 30 fit before flatten_end; 10 shares are left.
    cfg = make_cfg()
    day = filled_day(side, 100, bid_size=30, ask_size=30)
    session = window(stop_s=1, flat_s=26, end_s=30)
    outcome = make_sim(day, cfg=cfg, session=session).run([one_sided(side)])
    (account,) = outcome.accounts
    # long: -10_500 + 90 x 100 = -1500; short: +10_500 - 90 x 110 = +600
    assert position(account) == (side * 10, cash, 100, 90)
    assert account.mark_ticks_x2 == mark_x2
    # long: -15.00 + 10 x 1.03 = -4.70 $; short: +6.00 - 10 x 1.07 = -4.70 $; fees -0.07 $
    assert pnl_units(account, cfg) == -47_000 + 100 * 20 - 90 * 30


@pytest.mark.parametrize(("change_ms", "mark_x2"), [(22_000, 208), (27_000, 206)])
def test_mark_uses_the_shadow_mid_at_flatten_end(change_ms: int, mark_x2: int) -> None:
    day = filled_day(BID, 100, bid_size=30)
    day.add(change_ms, BID, 102, 500, 3)
    session = window(stop_s=1, flat_s=26, end_s=30)
    outcome = make_sim(day, session=session).run([one_sided(BID)])
    assert outcome.accounts[0].inventory == 10
    assert outcome.accounts[0].mark_ticks_x2 == mark_x2


def test_leftover_penalty_comes_from_the_config() -> None:
    cfg = make_cfg(session={"leftover_penalty_ticks": 5})
    session = window(stop_s=1, flat_s=26, end_s=30)
    day = filled_day(BID, 100, bid_size=30)
    outcome = make_sim(day, cfg=cfg, session=session).run([one_sided(BID)])
    assert outcome.accounts[0].mark_ticks_x2 == 200


def test_advance_to_also_flattens_and_marks() -> None:
    # The Gym env steps with advance_to / submit and never calls run().
    day = filled_day(BID, 100, bid_size=30)
    sim = make_sim(day, session=window(stop_s=1, flat_s=26, end_s=30))
    for i in range(10):
        step(sim, 100 * i, Quote(0, None))
    for ms in range(1000, 30_001, 100):
        step(sim, ms, NOQ)
    (account,) = sim.accounts()
    assert position(account) == (10, -1500, 100, 90)
    assert account.mark_ticks_x2 == 206
    assert_take_times(sim.fills, 1000, [0, 1, 2])


@pytest.mark.parametrize("seed", range(8))
def test_arena_flatten_splits_the_best_level(seed: int) -> None:
    day = book(bid_size=150)
    day.hidden(50, BID, 100, 200)
    sim = make_sim(day, n_bots=2, seed=seed, session=window(stop_s=1))
    outcome = sim.run([constant(0, None), constant(0, None)])
    taken = takes(outcome.fills)
    assert [int(s) for s in taken["size"]] == [100, 50, 50]
    assert_take_times(outcome.fills, 1000, [0, 0, 1])
    assert int(taken["bot"][0]) != int(taken["bot"][1])
    assert int(taken["bot"][2]) == int(taken["bot"][1])
    assert [position(a) for a in outcome.accounts] == [(0, -500, 100, 100)] * 2


def test_arena_flatten_order_depends_on_the_seed() -> None:
    first = set()
    for seed in range(16):
        day = book(bid_size=150)
        day.hidden(50, BID, 100, 200)
        sim = make_sim(day, n_bots=2, seed=seed, session=window(stop_s=1))
        outcome = sim.run([constant(0, None), constant(0, None)])
        first.add(int(takes(outcome.fills)["bot"][0]))
    assert first == {0, 1}


def test_rl_episode_window_uses_the_same_procedure() -> None:
    cfg = make_cfg(rules={"clock_ms": 1000})
    session = episode_session(T0, cfg.session)
    day = filled_day(BID, 100)
    for i in (1, 2):
        day.hidden(1000 * i + 50, BID, 100, 100)
    day.hidden(25 * 60_000 + 500, BID, 100, 100)  # after quoting stopped
    outcome = make_sim(day, cfg=cfg, session=session).run([constant(0, None)])
    assert_take_times(outcome.fills, 25 * 60_000, [0, 1, 2])
    assert position(outcome.accounts[0]) == (0, -1500, 300, 300)


# ------------------------------------------------------------- one-sided book at the mark (S5)


def mark_of(day: Day, driver: str) -> int:
    """Leftover mark after playing `day` (stop 1 s, flatten_end 26 s, end 30 s) one of four ways."""
    sim = make_sim(day, session=window(stop_s=1, flat_s=26, end_s=30))
    if driver == "run":
        sim.run([constant(0, None)])
    else:
        for i in range(10):
            step(sim, 100 * i, Quote(0, None))
        if driver == "single":
            sim.advance_to(at(30_000))
        else:
            every = 100 if driver == "steps-100ms" else 10
            for ms in range(1000, 30_001, every):
                sim.advance_to(at(ms))
    (account,) = sim.accounts()
    assert account.inventory == 10
    return account.mark_ticks_x2


DRIVERS = ["run", "single", "steps-100ms", "steps-10ms"]


@pytest.mark.parametrize("driver", DRIVERS)
def test_one_sided_book_at_flatten_end_marks_at_the_last_grid_mid(driver: str) -> None:
    day = filled_day(BID, 100, bid_size=30)  # takes at 1, 11 and 21 s leave 10 shares
    day.add(22_000, BID, 102, 500, 3)  # mid_x2 212 for a whole second
    day.cancel(23_000, ASK, 110, 10_000, 2)  # then no ask through flatten_end
    assert mark_of(day, driver) == 212 - 4


@pytest.mark.parametrize("driver", DRIVERS)
def test_a_mid_that_only_exists_between_grid_points_is_not_used(driver: str) -> None:
    day = filled_day(BID, 100, bid_size=30)
    day.add(22_010, BID, 102, 500, 3)
    day.cancel(22_050, ASK, 110, 10_000, 2)
    assert mark_of(day, driver) == 210 - 4


@pytest.mark.parametrize(
    ("k", "bid", "ask", "side", "cash", "mark_x2"),
    [
        (2, 200, 220, BID, -3_000, 420 - 8),
        (2, 200, 220, ASK, 1_200, 420 + 8),
        (100, 10_000, 11_000, BID, -150_000, 21_000 - 400),
        (100, 10_000, 11_000, ASK, 60_000, 21_000 + 400),
    ],
)
def test_leftover_penalty_is_in_ticks_of_tick_size_x(
    k: int, bid: int, ask: int, side: int, cash: int, mark_x2: int
) -> None:
    day = book(bid, ask, bid_size=30, ask_size=30)
    day.hidden(50, side, bid if side == BID else ask, 100)  # the bot quotes the mid
    session = window(stop_s=1, flat_s=26, end_s=30)
    outcome = make_sim(day, session=session, tick_size_x=k).run([one_sided(side)])
    (account,) = outcome.accounts
    assert position(account) == (side * 10, cash, 100, 90)
    assert account.mark_ticks_x2 == mark_x2


# ------------------------------------------------------------- permutation log


@pytest.mark.parametrize("seed", [0, 7, 123])
def test_permutation_log_matches_a_default_rng_consumer(seed: int) -> None:
    # A half-tick mid: no bot's bid and ask can tie, so no tie coin is ever drawn (S4).
    n = 5
    day = book(100, 111)
    day.hidden(50, BID, 100, 500)
    sim = make_sim(day, n_bots=n, seed=seed, session=window(stop_s=1))
    outcome = sim.run([constant(offset, offset) for offset in range(n)])

    log = outcome.permutation_log
    decisions = [at(100 * i) for i in range(10)]
    flatten_ticks = [at(1000 + 10_000 * i) for i in range(4)]  # flatten_end is 36 s
    assert log["ts_ns"].tolist() == decisions + flatten_ticks
    rng = np.random.default_rng(seed)
    assert log["order"].tolist() == [rng.permutation(n).tolist() for _ in range(len(log))]


# ------------------------------------------------------------- DayOutcome


def test_day_outcome() -> None:
    from engine.sim import DayOutcome

    day = filled_day(BID, 100, 100, 100)
    n_events = len(day.events())
    sim = make_sim(day, seed=9, session=window(stop_s=1))
    outcome = sim.run([constant(0, 1)])
    assert isinstance(outcome, DayOutcome)
    assert outcome.seed == 9
    assert outcome.events_processed == n_events
    assert outcome.fills.dtype == FILL_DTYPE
    np.testing.assert_array_equal(outcome.fills, sim.fills)
    assert outcome.accounts == sim.accounts()
    for series in (outcome.quotes_log, outcome.inventory_series, outcome.mid_series):
        assert isinstance(series, np.ndarray)
        assert len(series) > 0
    # one row per decision step: at least the ten quoting steps, the same for all three
    assert len(outcome.quotes_log) == len(outcome.inventory_series) == len(outcome.mid_series)
    assert len(outcome.mid_series) >= 10


# ------------------------------------------------------------- full fixture


@cache
def fixture_events() -> np.ndarray:
    """The whole synthetic day with time compressed 100x, so it runs in about 234 s."""
    day = load_lobster_day(
        FIXTURE_DIR / "SYNTH_2012-06-21_34200_57600_message_10.csv",
        FIXTURE_DIR / "SYNTH_2012-06-21_34200_57600_orderbook_10.csv",
        trading_date=date(2012, 6, 21),
        tick_size=Decimal("0.01"),
        levels=10,
    )
    events = assign_aggressor_groups(day.events)
    events["ts_ns"] = T0 + (events["ts_ns"] - events["ts_ns"][0]) // 100
    return events


def fixture_session() -> SessionWindow:
    return window(stop_s=240, flat_s=440, end_s=450)


def identities(fills: np.ndarray, accounts: list[BotAccount]) -> None:
    for bot, account in enumerate(accounts):
        mine = fills[fills["bot"] == bot]
        signed = mine["side"].astype(np.int64) * mine["size"]
        assert position(account) == (
            int(signed.sum()),
            -int((signed * mine["price_ticks"]).sum()),
            int(mine["size"][mine["maker"]].sum()),
            int(mine["size"][~mine["maker"]].sum()),
        )


@pytest.mark.parametrize("latency_ms", [0, 1])
@pytest.mark.parametrize("side", [BID, ASK])
def test_cap_is_never_exceeded_over_a_full_fixture_run(side: int, latency_ms: int) -> None:
    cfg = make_cfg(engine={"latency_entry_ms": latency_ms})
    sim = make_sim(fixture_events(), cfg=cfg, session=fixture_session())
    outcome = sim.run([one_sided(side)])
    signed = outcome.fills["side"].astype(np.int64) * outcome.fills["size"]
    peak = int(np.abs(np.cumsum(signed)).max())
    assert 900 < peak <= 1000  # the run does reach the pull zone
    assert int(np.abs(outcome.inventory_series).max()) <= 1000
    identities(outcome.fills, outcome.accounts)


def four_bots() -> list[Scripted]:
    return [constant(0, 1), constant(1, 1), constant(2, 3), constant(0, 2)]


def test_same_seed_gives_identical_results_on_the_fixture() -> None:
    runs = [
        make_sim(fixture_events(), n_bots=4, seed=42, session=fixture_session()).run(four_bots())
        for _ in range(2)
    ]
    first, second = runs
    assert len(first.fills) > 0
    np.testing.assert_array_equal(first.fills, second.fills)
    np.testing.assert_array_equal(first.quotes_log, second.quotes_log)
    np.testing.assert_array_equal(first.inventory_series, second.inventory_series)
    np.testing.assert_array_equal(first.mid_series, second.mid_series)
    assert first.accounts == second.accounts
    identities(first.fills, first.accounts)
