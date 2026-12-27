"""Simulator lifecycle: latency, keep/replace, partial fills, pull rule, permutation (T13).

Scenario builder and conventions: test_sim_pricing.py. The default book is 100 x 110, so
offset 0 quotes 105 on either side, inside the spread.
"""

from __future__ import annotations

import numpy as np
import pytest

from engine._types import OP_CANCEL, OP_NEW
from engine.reference import ReferenceKernel
from rlmm.data.schema import ASK, BID
from rlmm.errors import DataFormatError, InvariantError
from rlmm.strategies.base import Quote
from tests.unit.test_sim_pricing import (
    NOQ,
    Day,
    at,
    book,
    constant,
    fill_rows,
    make_cfg,
    make_sim,
    step,
    window,
)

BUY0 = Quote(0, None)


def prices_sizes(sim: object) -> list[tuple[int, int]]:
    return [(price, size) for _, _, _, price, size, _ in fill_rows(sim.fills)]  # type: ignore[attr-defined]


def refs(sim: object) -> list[int]:
    return [int(r) for r in sim.fills["order_ref"]]  # type: ignore[attr-defined]


# ------------------------------------------------------------- latency


@pytest.mark.parametrize(
    ("latency_ms", "exec_ms", "fills"),
    [
        (1, 0.5, False),
        (1, 1.0, False),  # events go before ops at the same instant
        (1, 1.000001, True),
        (10, 5.0, False),
        (10, 10.5, True),
        (0, 0.000001, True),
    ],
)
def test_new_order_is_active_only_after_the_entry_latency(
    latency_ms: int, exec_ms: float, fills: bool
) -> None:
    day = book()
    day.hidden(exec_ms, BID, 100, 40)
    sim = make_sim(day, cfg=make_cfg(engine={"latency_entry_ms": latency_ms}))
    step(sim, 0, BUY0)
    sim.advance_to(at(100))
    expected = [(at(exec_ms), 0, BID, 105, 40, True)] if fills else []
    assert fill_rows(sim.fills) == expected


@pytest.mark.parametrize(("exec_ms", "filled"), [(100.5, True), (101.0, True), (102.0, False)])
def test_cancel_takes_effect_after_the_latency(exec_ms: float, filled: bool) -> None:
    day = book()
    day.hidden(exec_ms, BID, 100, 40)
    sim = make_sim(day)
    step(sim, 0, BUY0)
    step(sim, 100, NOQ)
    obs = sim.advance_to(at(200))
    assert prices_sizes(sim) == ([(105, 40)] if filled else [])
    assert obs[0].own_bid is None


def test_new_price_is_cancel_plus_new_both_one_latency_later() -> None:
    day = book()
    day.hidden(100.5, BID, 100, 30)  # the old order (105) is still resting
    day.hidden(101.5, BID, 100, 500)  # only the new order (104) is
    sim = make_sim(day)
    step(sim, 0, BUY0)
    step(sim, 100, Quote(1, None))
    obs = sim.advance_to(at(200))
    assert prices_sizes(sim) == [(105, 30), (104, 100)]
    assert refs(sim)[0] != refs(sim)[1]
    assert obs[0].inventory == 130


def test_replacement_is_not_active_before_the_latency() -> None:
    day = book()
    day.hidden(100.5, BID, 104, 500)  # would fill both 105 and a 104 order if it were live
    sim = make_sim(day)
    step(sim, 0, BUY0)
    step(sim, 100, Quote(1, None))
    sim.advance_to(at(200))
    assert prices_sizes(sim) == [(105, 100)]


def test_cancel_of_an_order_that_already_filled_is_harmless() -> None:
    day = book()
    day.hidden(100.5, BID, 100, 100)  # fills the old order before its cancel arrives
    day.hidden(150, BID, 100, 100)
    sim = make_sim(day)
    step(sim, 0, BUY0)
    step(sim, 100, Quote(1, None))
    sim.advance_to(at(200))
    assert prices_sizes(sim) == [(105, 100), (104, 100)]


# ------------------------------------------------------------- same price keeps the order


def test_same_price_keeps_queue_position() -> None:
    day = book(bid_size=500)
    day.add(50, BID, 100, 700, 3)  # joins behind the bot
    day.execute(350, BID, (100, 500, 1), (100, 50, 3))
    sim = make_sim(day)
    for ms in (0, 100, 200, 300):
        step(sim, ms, Quote(5, None))
    sim.advance_to(at(400))
    # 500 shares were ahead; a re-queued order would be behind 1,200 and not fill.
    assert fill_rows(sim.fills) == [(at(350), 0, BID, 100, 50, True)]


def test_same_price_from_a_different_offset_keeps_the_order() -> None:
    day = book()
    day.add(50, BID, 101, 300, 5)  # joins behind the bot and becomes the shadow best
    day.add(50, ASK, 108, 300, 6)  # mid is now 104.5
    day.execute(150, BID, (101, 60, 5))
    sim = make_sim(day)
    step(sim, 0, Quote(4, None))  # mid 105: bid 101
    step(sim, 100, Quote(3, None))  # mid 104.5: bid 101 again
    sim.advance_to(at(200))
    assert prices_sizes(sim) == [(101, 60)]


def test_same_price_keeps_order_ref_across_many_steps() -> None:
    day = book()
    day.hidden(50, BID, 100, 30)
    day.hidden(950, BID, 100, 30)
    sim = make_sim(day)
    for i in range(10):
        step(sim, 100 * i, BUY0)
    sim.advance_to(at(1000))
    assert prices_sizes(sim) == [(105, 30), (105, 30)]
    assert refs(sim)[0] == refs(sim)[1]


def test_sides_are_replaced_independently() -> None:
    day = book(ask_size=500)
    day.add(50, ASK, 110, 700, 3)  # behind the bot's ask
    day.execute(250, ASK, (110, 500, 2), (110, 50, 3))
    sim = make_sim(day)
    step(sim, 0, Quote(0, 5))
    step(sim, 100, Quote(1, 5))  # only the bid moves
    step(sim, 200, Quote(2, 5))
    obs = sim.advance_to(at(300))
    assert fill_rows(sim.fills) == [(at(250), 0, ASK, 110, 50, True)]
    assert obs[0].own_bid == 103


def test_at_most_one_order_per_side() -> None:
    sim = make_sim(book(100, 111))  # half-tick mid: a bot never crosses itself
    for i, offset in enumerate([0, 1, 0, 2, 2, 5, 0]):
        step(sim, 100 * i, Quote(offset, offset))
        obs = sim.advance_to(at(100 * i + 50))[0]
        assert obs.own_bid == 105 - offset
        assert obs.own_ask == 106 + offset
        if offset < 5:  # alone inside the spread
            assert (obs.book_bid_size, obs.book_ask_size) == (100, 100)


# ------------------------------------------------------------- partial fills


def test_partial_fill_remainder_rests_and_is_not_topped_up() -> None:
    day = book()
    day.hidden(50, BID, 100, 40)
    day.hidden(250, BID, 100, 500)
    day.hidden(350, BID, 100, 500)
    sim = make_sim(day)
    step(sim, 0, BUY0)
    assert step(sim, 100, BUY0)[0].book_bid_size == 60
    step(sim, 200, BUY0)
    assert step(sim, 300, BUY0)[0].own_bid is None  # fully filled
    sim.advance_to(at(400))
    assert prices_sizes(sim) == [(105, 40), (105, 60), (105, 100)]
    first, second, third = refs(sim)
    assert first == second
    assert third != first


def test_partial_fill_is_topped_up_on_the_next_price_change() -> None:
    day = book()
    day.hidden(50, BID, 100, 40)
    day.hidden(150, BID, 100, 500)
    sim = make_sim(day)
    step(sim, 0, BUY0)
    step(sim, 100, Quote(1, None))
    sim.advance_to(at(200))
    assert prices_sizes(sim) == [(105, 40), (104, 100)]


def test_partial_fill_remainder_keeps_queue_position() -> None:
    day = book(bid_size=500)
    day.add(50, BID, 100, 200, 3)
    day.execute(150, BID, (100, 500, 1), (100, 40, 3))  # bot fills 40
    day.add(160, BID, 100, 800, 4)
    day.execute(250, BID, (100, 60, 3))  # bot is at the front: fills the other 60
    sim = make_sim(day)
    for ms in (0, 100, 200):
        step(sim, ms, Quote(5, None))
    sim.advance_to(at(300))
    assert prices_sizes(sim) == [(100, 40), (100, 60)]
    assert refs(sim)[0] == refs(sim)[1]


# ------------------------------------------------------------- inventory pull rule (N15)


def quote_side(side: int, offset: int = 0) -> Quote:
    return Quote(offset, None) if side == BID else Quote(None, offset)


def hit(day: Day, ms: float, side: int, size: int) -> None:
    day.hidden(ms, side, 100 if side == BID else 110, size)


@pytest.mark.parametrize("side", [BID, ASK])
def test_growing_side_is_pulled_at_the_cap(side: int) -> None:
    day = book()
    for i in range(15):
        hit(day, 100 * i + 50, side, 200)
    sim = make_sim(day)
    for i in range(15):
        obs = step(sim, 100 * i, quote_side(side))[0]
        assert abs(obs.inventory) <= 1000
    obs = sim.advance_to(at(1500))[0]
    assert obs.inventory == side * 1000
    assert (obs.own_bid if side == BID else obs.own_ask) is None
    assert [size for _, size in prices_sizes(sim)] == [100] * 10


@pytest.mark.parametrize("side", [BID, ASK])
def test_resting_remainder_is_pulled_when_another_100_would_pass_the_cap(side: int) -> None:
    day = book()
    for i in range(9):
        hit(day, 100 * i + 50, side, 100)
    hit(day, 950, side, 50)  # inventory 950 with 50 shares still resting
    hit(day, 1150, side, 100)
    sim = make_sim(day)
    for i in range(12):
        step(sim, 100 * i, quote_side(side))
    obs = sim.advance_to(at(1200))[0]
    assert obs.inventory == side * 950
    assert (obs.own_bid if side == BID else obs.own_ask) is None


def test_reducing_side_is_quoted_at_the_cap_and_growing_side_returns() -> None:
    day = book()
    for i in range(10):
        hit(day, 100 * i + 50, BID, 100)
    day.hidden(1150, ASK, 110, 100)
    sim = make_sim(day)
    both = Quote(0, 1)
    for i in range(11):
        step(sim, 100 * i, both)
    obs = step(sim, 1100, both)[0]
    assert (obs.inventory, obs.own_bid, obs.own_ask) == (1000, None, 106)
    step(sim, 1200, both)
    obs = sim.advance_to(at(1300))[0]
    assert (obs.inventory, obs.own_bid) == (900, 105)


def test_cap_comes_from_the_config() -> None:
    day = book()
    for i in range(5):
        hit(day, 100 * i + 50, BID, 100)
    sim = make_sim(day, cfg=make_cfg(rules={"inventory_cap": 200}))
    for i in range(5):
        step(sim, 100 * i, BUY0)
    assert sim.advance_to(at(500))[0].inventory == 200


# ------------------------------------------------------------- cap under latency (ruling S1)
#
# A replacement is sent only if inventory + the remaining size of every live or in-flight order on
# that side (a pending cancel included) + the new size stays within the cap.


def filled_to(side: int, full_fills: int) -> Day:
    """Fills of 100 at 50, 150, ... ms, one per decision step."""
    day = book()
    for i in range(full_fills):
        hit(day, 100 * i + 50, side, 100)
    return day


def own(obs: object, side: int) -> int | None:
    return obs.own_bid if side == BID else obs.own_ask  # type: ignore[attr-defined]


@pytest.mark.parametrize("side", [BID, ASK])
def test_replacement_is_pulled_when_the_old_order_could_still_fill(side: int) -> None:
    day = filled_to(side, 9)
    hit(day, 1000.5, side, 100)  # the old order fills before its cancel lands
    hit(day, 1050, side, 100)  # would fill a replacement, had one been sent
    sim = make_sim(day)  # default 1 ms latency
    for i in range(10):
        step(sim, 100 * i, quote_side(side))
    obs = step(sim, 1000, quote_side(side, 1))[0]
    assert (obs.inventory, own(obs, side)) == (side * 900, 105)
    obs = sim.advance_to(at(1100))[0]
    assert (obs.inventory, own(obs, side)) == (side * 1000, None)
    assert [size for _, size in prices_sizes(sim)] == [100] * 10


@pytest.mark.parametrize("side", [BID, ASK])
def test_pulled_replacement_cancels_only_and_is_sent_on_the_next_step(side: int) -> None:
    day = filled_to(side, 9)
    hit(day, 1050, side, 100)  # nothing is resting: no fill
    sim = make_sim(day)
    for i in range(10):
        step(sim, 100 * i, quote_side(side))
    step(sim, 1000, quote_side(side, 1))
    obs = step(sim, 1100, quote_side(side, 1))[0]
    assert (obs.inventory, own(obs, side)) == (side * 900, None)
    obs = sim.advance_to(at(1200))[0]
    assert own(obs, side) == 105 - side  # the old order is gone: 900 + 100 fits


@pytest.mark.parametrize("side", [BID, ASK])
def test_replacement_is_sent_when_both_orders_fit_under_the_cap(side: int) -> None:
    day = filled_to(side, 8)
    hit(day, 900.5, side, 100)  # old order, before its cancel lands
    hit(day, 950, side, 100)  # replacement
    sim = make_sim(day)
    for i in range(9):
        step(sim, 100 * i, quote_side(side))
    obs = step(sim, 900, quote_side(side, 1))[0]
    assert (obs.inventory, own(obs, side)) == (side * 800, 105)
    obs = sim.advance_to(at(1000))[0]
    assert obs.inventory == side * 1000
    assert [price for price, _ in prices_sizes(sim)][-2:] == [105, 105 - side]


def test_replacement_counts_the_remaining_size_of_a_partly_filled_order() -> None:
    day = filled_to(BID, 8)
    hit(day, 850, BID, 40)  # inventory 840 with 60 resting: 840 + 60 + 100 fits exactly
    hit(day, 950, BID, 100)
    sim = make_sim(day)
    for i in range(9):
        step(sim, 100 * i, BUY0)
    step(sim, 900, Quote(1, None))
    obs = sim.advance_to(at(1000))[0]
    assert obs.inventory == 940
    assert prices_sizes(sim)[-1] == (104, 100)


def test_in_flight_and_pending_cancel_orders_count_toward_the_cap() -> None:
    # Latency longer than the clock: orders overlap. Cap 200.
    day = book()
    for ms in (300, 400, 500):
        day.hidden(ms, BID, 100, 100)
    cfg = make_cfg(engine={"latency_entry_ms": 250}, rules={"inventory_cap": 200})
    sim = make_sim(day, cfg=cfg)
    step(sim, 0, BUY0)  # live 250..350
    step(sim, 100, Quote(1, None))  # 0 + 100 + 100 fits; live 350..450
    step(sim, 200, Quote(2, None))  # two orders still exposed: cancel only
    obs = sim.advance_to(at(600))[0]
    assert obs.inventory == 200
    assert prices_sizes(sim) == [(105, 100), (104, 100)]


# ------------------------------------------------------------- missing book side (ruling S3)


@pytest.mark.parametrize("side", [None, BID, ASK], ids=["empty", "bids-only", "asks-only"])
def test_no_quotes_without_a_two_sided_book(side: int | None) -> None:
    day = Day()
    if side is not None:
        day.add(-1000, side, 100, 500, 1)
    sim = make_sim(day, session=window(stop_s=1))
    step(sim, 0, Quote(0, 0))
    obs = sim.advance_to(at(100))[0]
    assert (obs.own_bid, obs.own_ask) == (None, None)
    outcome = make_sim(day, session=window(stop_s=1)).run([constant(0, 0)])
    assert len(outcome.fills) == 0


def test_resting_quotes_are_pulled_when_a_side_empties() -> None:
    day = book(ask_size=500)
    day.cancel(150, ASK, 110, 500, 2)
    day.hidden(350, BID, 100, 100)
    sim = make_sim(day)
    step(sim, 0, Quote(0, 1))
    step(sim, 100, Quote(0, 1))
    step(sim, 200, Quote(0, 1))
    obs = sim.advance_to(at(300))[0]
    assert (obs.own_bid, obs.own_ask) == (None, None)
    sim.advance_to(at(400))
    assert len(sim.fills) == 0


@pytest.mark.parametrize("seed", range(4))
def test_own_bid_and_ask_never_cross(seed: int) -> None:
    # Offsets 0/0 on an integer mid both target 105; one side is clamped behind the other.
    sim = make_sim(book(), seed=seed)
    step(sim, 0, Quote(0, 0))
    obs = sim.advance_to(at(100))[0]
    assert (obs.own_bid, obs.own_ask) in {(105, 106), (104, 105)}


def own_quotes_on_a_tie(seed: int) -> tuple[int | None, int | None]:
    sim = make_sim(book(), seed=seed)
    step(sim, 0, Quote(0, 0))
    obs = sim.advance_to(at(100))[0]
    return obs.own_bid, obs.own_ask


def test_either_side_can_yield_the_tick_on_a_tie() -> None:
    # Ruling S4: a fair coin, so there is no lean towards one side.
    assert {own_quotes_on_a_tie(seed) for seed in range(32)} == {(105, 106), (104, 105)}


def test_tie_break_is_deterministic_for_a_seed() -> None:
    first = [own_quotes_on_a_tie(seed) for seed in range(32)]
    assert first == [own_quotes_on_a_tie(seed) for seed in range(32)]


@pytest.mark.parametrize("seed", range(8))
def test_a_repeated_tie_is_sticky(seed: int, monkeypatch: pytest.MonkeyPatch) -> None:
    # Ruling S4b: resting quotes that already resolve the tie are kept: no coin, no re-queue.
    kinds: list[int] = []
    real_run = ReferenceKernel.run

    def spy(
        self: ReferenceKernel, events: np.ndarray, start: int, until_ts: int, ops: np.ndarray
    ) -> tuple[int, np.ndarray]:
        kinds.extend(int(kind) for kind in ops["kind"])
        return real_run(self, events, start, until_ts, ops)

    monkeypatch.setattr(ReferenceKernel, "run", spy)
    day = book()
    for ms, size in ((150, 30), (1950, 500)):
        day.hidden(ms, BID, 100, size)
        day.hidden(ms, ASK, 110, size)
    sim = make_sim(day, seed=seed)

    prices = []
    for i in range(20):
        step(sim, 100 * i, Quote(0, 0))
        obs = sim.advance_to(at(100 * i + 50))[0]
        prices.append((obs.own_bid, obs.own_ask))

    assert prices[0] in {(105, 106), (104, 105)}
    assert prices[:19] == [prices[0]] * 19  # both orders are filled out at 1,950 ms
    assert kinds.count(OP_CANCEL) == 0
    assert kinds.count(OP_NEW) == 2
    sim.advance_to(at(2000))
    for side in (BID, ASK):
        mine = sim.fills[sim.fills["side"] == side]
        # the same order both times, with its 70-share remainder: never replaced
        assert mine["size"].tolist() == [30, 70]
        assert len(set(mine["order_ref"].tolist())) == 1


# ------------------------------------------------------------- seeded permutation

N = 4


def arrival_order(seed: int, *, steps: int = 1) -> list[tuple[int, ...]]:
    """The order in which four equal bids, placed in the same step, get filled."""
    day = book()
    for i in range(steps):
        day.hidden(100 * i + 50, BID, 100, 100 * N)
    cfg = make_cfg(rules={"inventory_cap": 100_000})
    sim = make_sim(day, n_bots=N, seed=seed, cfg=cfg)
    for i in range(steps):
        step(sim, 100 * i, *[BUY0] * N)
    sim.advance_to(at(100 * steps))
    bots = [int(b) for b in sim.fills["bot"]]
    assert len(bots) == N * steps
    assert len(set(refs(sim))) == N * steps  # every order has its own ref
    orders = [tuple(bots[N * i : N * (i + 1)]) for i in range(steps)]
    assert all(sorted(o) == list(range(N)) for o in orders)
    return orders


def test_only_the_first_bot_in_the_permutation_is_filled() -> None:
    day = book()
    day.hidden(50, BID, 100, 100)
    sim = make_sim(day, n_bots=N, seed=3)
    step(sim, 0, *[BUY0] * N)
    obs = sim.advance_to(at(100))
    assert [size for _, size in prices_sizes(sim)] == [100]
    assert sorted(o.inventory for o in obs) == [0, 0, 0, 100]


def test_permutation_depends_on_the_seed() -> None:
    orders = {arrival_order(seed)[0] for seed in range(16)}
    assert len(orders) > 1


def test_permutation_changes_from_step_to_step() -> None:
    assert len(set(arrival_order(7, steps=20))) > 1


def test_same_seed_gives_the_same_permutations() -> None:
    assert arrival_order(11, steps=20) == arrival_order(11, steps=20)


@pytest.mark.parametrize("seed", range(6))
def test_permutation_never_overtakes_an_earlier_step(seed: int) -> None:
    day = book()
    day.hidden(150, BID, 100, 100)
    sim = make_sim(day, n_bots=N, seed=seed)
    step(sim, 0, NOQ, NOQ, BUY0, NOQ)
    step(sim, 100, *[BUY0] * N)
    sim.advance_to(at(200))
    assert [int(b) for b in sim.fills["bot"]] == [2]


# ------------------------------------------------------------- errors


def test_halt_raises_data_format_error_from_advance_to() -> None:
    day = book()
    day.halt(150)
    sim = make_sim(day)
    sim.advance_to(at(100))
    with pytest.raises(DataFormatError):
        sim.advance_to(at(200))


@pytest.mark.parametrize("halt_ms", [500, 5_000], ids=["quoting", "flatten"])
def test_halt_raises_data_format_error_from_run(halt_ms: int) -> None:
    day = book()
    day.halt(halt_ms)
    sim = make_sim(day, session=window(stop_s=1))
    with pytest.raises(DataFormatError):
        sim.run([constant(None, None)])


def test_crossed_shadow_book_raises_invariant_error() -> None:
    day = book(100, 110)
    day.add(50, BID, 111, 10, 3)
    sim = make_sim(day)
    with pytest.raises(InvariantError):
        sim.advance_to(at(100))


def test_negative_depth_raises_invariant_error() -> None:
    day = book(bid_size=100)
    day.cancel(50, BID, 100, 101, 1)
    sim = make_sim(day)
    with pytest.raises(InvariantError):
        sim.run([constant(None, None)])
