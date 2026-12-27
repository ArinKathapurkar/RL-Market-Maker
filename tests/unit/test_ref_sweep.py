"""Reference kernel: the residual sweep, aggressor fills and hidden executions (T11).

This module also holds the scenario builder shared with test_ref_queue.py and test_ref_ops.py.

Conventions fixed here (T12 must match):

* Events reach `run` pre-grouped: `agg_group` is already filled (T9), exec rows carry the group
  of their aggressor and every other row carries -1.
* An event's `side` is the resting side, so an aggressor fills bot orders on that side.
* An op's `ts_ns` is the time it takes effect. The caller has already added the latency.
* A fill's `side` is the bot's own side (BID = the bot bought).
"""

from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from engine._types import (
    FILL_DTYPE,
    OP_CANCEL,
    OP_DTYPE,
    OP_NEW,
    OP_TAKE,
    Q_BACK,
    Q_FRONT,
    Q_PROB,
    SRC_LOBSTER,
    SRC_MBO,
    KernelParams,
)
from engine.reference import ReferenceKernel
from rlmm.data.schema import ASK, BID, Action, empty_events

T0 = 1_000_000_000_000
STEP = 10_000_000  # 10 ms between consecutive scenario steps
SIDES = [BID, ASK]


def px(side: int, k: int) -> int:
    """Price k ticks inside (k > 0) or behind (k < 0) the initial best: bid 100, ask 105."""
    return (100 if side == BID else 105) + side * k


def params(
    queue_model: int = Q_BACK,
    *,
    source: int = SRC_MBO,
    id_aware: bool = True,
    prob_power: int = 2,
) -> KernelParams:
    return KernelParams(
        source=source,
        queue_model=queue_model,
        id_aware=id_aware,
        prob_power=prob_power,
        n_bots=4,
    )


class Tape:
    """A scenario: each call happens 10 ms after the previous one unless `at` is given."""

    def __init__(self) -> None:
        self.now = T0
        self.events: list[tuple[int, int, int, int, int, int, int]] = []
        self.ops: list[tuple[int, int, int, int, int, int, int]] = []
        self.groups = 0

    def _tick(self, at: int | None) -> int:
        self.now = self.now + STEP if at is None else at
        return self.now

    def _event(
        self,
        ts: int,
        action: Action,
        side: int,
        price: int,
        size: int,
        oid: int,
        group: int = -1,
    ) -> None:
        self.events.append((ts, side, price, size, oid, int(action), group))

    def add(self, side: int, price: int, size: int, oid: int, at: int | None = None) -> None:
        self._event(self._tick(at), Action.ADD, side, price, size, oid)

    def cancel(self, side: int, price: int, size: int, oid: int, *, full: bool = False) -> None:
        action = Action.CANCEL_FULL if full else Action.CANCEL_PARTIAL
        self._event(self._tick(None), action, side, price, size, oid)

    def modify(self, side: int, price: int, size: int, oid: int) -> None:
        self._event(self._tick(None), Action.MODIFY, side, price, size, oid)

    def clear(self) -> None:
        self._event(self._tick(None), Action.CLEAR, BID, 0, 0, 0)

    def sweep(self, side: int, *legs: tuple[int, int, int], at: int | None = None) -> int:
        """One aggressor: legs are (price, size, resting order_id). Returns its agg_group."""
        ts = self._tick(at)
        group = self.groups
        self.groups += 1
        for price, size, oid in legs:
            self._event(ts, Action.EXEC_VISIBLE, side, price, size, oid, group)
        return group

    def hidden(self, side: int, price: int, size: int) -> int:
        group = self.groups
        self.groups += 1
        self._event(self._tick(None), Action.EXEC_HIDDEN, side, price, size, 0, group)
        return group

    def new(
        self,
        bot: int,
        side: int,
        price: int,
        size: int = 100,
        *,
        ref: int,
        at: int | None = None,
    ) -> None:
        self.ops.append((self._tick(at), bot, side, OP_NEW, price, size, ref))

    def cancel_bot(
        self, bot: int, side: int, price: int, *, ref: int, at: int | None = None
    ) -> None:
        self.ops.append((self._tick(at), bot, side, OP_CANCEL, price, 0, ref))

    def take(self, bot: int, side: int, size: int, *, ref: int, at: int | None = None) -> None:
        self.ops.append((self._tick(at), bot, side, OP_TAKE, 0, size, ref))

    def event_array(self) -> np.ndarray:
        out = empty_events(len(self.events))
        names = ("ts_ns", "side", "price_ticks", "size", "order_id", "action", "agg_group")
        for i, row in enumerate(self.events):
            for name, value in zip(names, row, strict=True):
                out[name][i] = value
        return out

    def op_array(self) -> np.ndarray:
        return np.array(self.ops, dtype=OP_DTYPE)

    def run(self, p: KernelParams | None = None) -> tuple[ReferenceKernel, np.ndarray]:
        kernel = ReferenceKernel(p or params())
        events = self.event_array()
        next_idx, fills = kernel.run(events, 0, self.now + STEP, self.op_array())
        assert next_idx == len(events)
        assert fills.dtype == FILL_DTYPE
        return kernel, fills


def orders(kernel: ReferenceKernel) -> dict[int, Any]:
    """Active bot orders keyed by order_ref."""
    out = kernel.bot_orders()
    refs = [int(r) for r in out["order_ref"]]
    assert len(refs) == len(set(refs)), "an order is listed twice"
    return {int(o["order_ref"]): o for o in out}


def ahead(kernel: ReferenceKernel, ref: int = 1) -> int:
    return int(orders(kernel)[ref]["volume_ahead"])


def filled(fills: np.ndarray) -> dict[int, int]:
    """Total filled size per order_ref."""
    out: dict[int, int] = {}
    for f in fills:
        ref = int(f["order_ref"])
        out[ref] = out.get(ref, 0) + int(f["size"])
    return out


def book_with_best(side: int, size: int = 50, oid: int = 1) -> Tape:
    """A two-sided book: bid 100 x size / ask 105 x size, with `oid` resting on `side`."""
    t = Tape()
    t.add(side, px(side, 0), size, oid)
    t.add(-side, px(-side, 0), size, oid + 1000)
    return t


# ------------------------------------------------------------- basic residual sweep


@pytest.mark.parametrize("side", SIDES)
def test_bot_behind_queue_is_not_filled_until_residual_passes_volume_ahead(side: int) -> None:
    t = book_with_best(side, 50)
    t.new(0, side, px(side, 0), ref=1)
    t.sweep(side, (px(side, 0), 20, 1))
    kernel, fills = t.run()
    assert len(fills) == 0
    assert ahead(kernel) == 30
    assert int(orders(kernel)[1]["remaining"]) == 100


@pytest.mark.parametrize("side", SIDES)
def test_residual_after_volume_ahead_fills_the_bot_then_fill_fields(side: int) -> None:
    t = book_with_best(side, 50)
    t.new(0, side, px(side, 0), ref=1)
    t.add(side, px(side, 0), 200, 2)  # behind the bot
    group = t.sweep(side, (px(side, 0), 50, 1), (px(side, 0), 30, 2))
    group_ts = t.now
    kernel, fills = t.run()
    assert filled(fills) == {1: 30}
    for f in fills:
        assert int(f["bot"]) == 0
        assert int(f["side"]) == side
        assert int(f["price_ticks"]) == px(side, 0)
        assert bool(f["maker"]) is True
        assert int(f["ts_ns"]) == group_ts
        assert int(f["agg_group"]) == group
        assert int(f["event_idx"]) == 3  # the first exec row that reaches the level
    assert int(orders(kernel)[1]["remaining"]) == 70
    assert ahead(kernel) == 0


@pytest.mark.parametrize("side", SIDES)
def test_shadow_book_applies_the_full_historical_execution(side: int) -> None:
    t = book_with_best(side, 50)
    t.new(0, side, px(side, 1), ref=1)
    t.sweep(side, (px(side, 0), 40, 1))
    kernel, fills = t.run()
    assert filled(fills) == {1: 40}
    col = 1 if side == BID else 3
    assert int(kernel.top_n(1)[0][col]) == 10


@pytest.mark.parametrize("side", SIDES)
def test_aggressor_does_not_fill_the_opposite_side(side: int) -> None:
    t = book_with_best(side, 50)
    t.new(0, -side, px(-side, 1), ref=1)
    t.sweep(side, (px(side, 0), 50, 1))
    kernel, fills = t.run()
    assert len(fills) == 0
    assert int(orders(kernel)[1]["remaining"]) == 100


# ------------------------------------------------------------- inside-spread absorb (Q1)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    "p", [params(Q_BACK), params(Q_PROB, id_aware=False)], ids=["back", "probabilistic"]
)
def test_inside_spread_bot_absorbs_and_best_level_bot_does_not_advance(
    side: int, p: KernelParams
) -> None:
    t = book_with_best(side, 50)
    t.new(1, side, px(side, 0), ref=2)  # B at the best level, 50 ahead
    t.new(0, side, px(side, 1), ref=1)  # A inside the spread
    t.sweep(side, (px(side, 0), 40, 1))
    kernel, fills = t.run(p)
    assert filled(fills) == {1: 40}
    assert int(orders(kernel)[1]["remaining"]) == 60
    # Only 10 shares remain ahead in the shadow book, but executions never clamp.
    assert ahead(kernel, 2) == 50
    assert int(orders(kernel)[2]["remaining"]) == 100


@pytest.mark.parametrize("side", SIDES)
def test_partial_absorb_advances_best_level_bot_by_residual_only(side: int) -> None:
    t = book_with_best(side, 50)
    t.new(1, side, px(side, 0), ref=2)
    t.new(0, side, px(side, 1), 10, ref=1)
    t.sweep(side, (px(side, 0), 40, 1))
    kernel, fills = t.run()
    assert filled(fills) == {1: 10}
    assert ahead(kernel, 2) == 20  # 50 - (40 - 10), not 50 - 40
    assert 1 not in orders(kernel)


# ------------------------------------------------------------- price order


@pytest.mark.parametrize("side", SIDES)
def test_bots_at_better_prices_fill_in_price_order_not_arrival_order(side: int) -> None:
    t = book_with_best(side, 50)
    t.new(0, side, px(side, 1), 30, ref=1)  # arrives first, worse price
    t.new(1, side, px(side, 2), 30, ref=2)  # better price
    t.sweep(side, (px(side, 0), 40, 1))
    kernel, fills = t.run()
    assert filled(fills) == {2: 30, 1: 10}
    assert {int(f["order_ref"]): int(f["price_ticks"]) for f in fills} == {
        1: px(side, 1),
        2: px(side, 2),
    }
    assert int(orders(kernel)[1]["remaining"]) == 20


@pytest.mark.parametrize("side", SIDES)
def test_residual_walks_levels_in_price_order(side: int) -> None:
    t = Tape()
    t.add(side, px(side, 0), 30, 1)
    t.add(side, px(side, -1), 100, 2)
    t.add(-side, px(-side, 0), 50, 1000)
    t.new(2, side, px(side, -1), ref=3)  # level 2, 100 ahead
    t.new(1, side, px(side, 0), ref=2)  # level 1, 30 ahead
    t.new(0, side, px(side, 1), 10, ref=1)  # inside the spread
    t.sweep(side, (px(side, 0), 30, 1), (px(side, -1), 50, 2))
    kernel, fills = t.run()
    # 80 in total: 10 inside, 30 ahead at level 1, 40 to the level-1 bot, nothing below.
    assert filled(fills) == {1: 10, 2: 40}
    assert ahead(kernel, 2) == 0
    assert int(orders(kernel)[2]["remaining"]) == 60
    assert ahead(kernel, 3) == 100


@pytest.mark.parametrize("side", SIDES)
def test_bot_between_two_swept_levels_gets_residual_after_the_better_level(side: int) -> None:
    t = Tape()
    t.add(side, px(side, 0), 30, 1)
    t.add(side, px(side, -3), 100, 2)
    t.add(-side, px(-side, 0), 50, 1000)
    t.new(0, side, px(side, -1), ref=1)
    t.sweep(side, (px(side, 0), 30, 1), (px(side, -3), 50, 2))
    _, fills = t.run()
    assert filled(fills) == {1: 50}
    assert all(int(f["price_ticks"]) == px(side, -1) for f in fills)


@pytest.mark.parametrize("side", SIDES)
def test_bot_beyond_the_aggressor_limit_price_is_not_filled(side: int) -> None:
    t = book_with_best(side, 50)
    t.new(0, side, px(side, -1), ref=1)
    t.sweep(side, (px(side, 0), 50, 1))
    kernel, fills = t.run()
    assert len(fills) == 0
    assert ahead(kernel) == 0


# ------------------------------------------------------------- no duplicated liquidity


@pytest.mark.parametrize("side", SIDES)
def test_bots_at_one_level_split_the_aggressor_in_arrival_order(side: int) -> None:
    t = book_with_best(side, 50)
    for bot, ref in ((2, 1), (0, 2), (1, 3)):
        t.new(bot, side, px(side, 1), ref=ref)
    t.sweep(side, (px(side, 0), 50, 1))
    kernel, fills = t.run(params(Q_FRONT))
    assert filled(fills) == {1: 50}
    assert int(orders(kernel)[2]["remaining"]) == 100
    assert int(orders(kernel)[3]["remaining"]) == 100


@pytest.mark.parametrize("side", SIDES)
def test_front_model_second_bot_still_queues_behind_first_bot(side: int) -> None:
    t = book_with_best(side, 200)
    t.new(0, side, px(side, 0), ref=1)
    t.new(1, side, px(side, 0), ref=2)
    t.sweep(side, (px(side, 0), 150, 1))
    kernel, fills = t.run(params(Q_FRONT))
    assert filled(fills) == {1: 100, 2: 50}
    assert 1 not in orders(kernel)


@pytest.mark.parametrize("side", SIDES)
def test_back_model_residual_passes_through_the_earlier_bot(side: int) -> None:
    t = book_with_best(side, 50)
    t.new(0, side, px(side, 0), ref=1)
    t.new(1, side, px(side, 0), ref=2)
    t.add(side, px(side, 0), 200, 2)
    t.sweep(side, (px(side, 0), 50, 1), (px(side, 0), 130, 2))
    kernel, fills = t.run()
    assert filled(fills) == {1: 100, 2: 30}
    assert ahead(kernel, 2) == 0
    assert int(orders(kernel)[2]["remaining"]) == 70


@pytest.mark.parametrize("side", SIDES)
def test_filled_order_is_not_filled_again(side: int) -> None:
    t = book_with_best(side, 500)
    t.new(0, side, px(side, 1), ref=1)
    t.sweep(side, (px(side, 0), 60, 1))
    t.sweep(side, (px(side, 0), 60, 1))
    t.sweep(side, (px(side, 0), 60, 1))
    kernel, fills = t.run()
    assert filled(fills) == {1: 100}
    assert [int(f["size"]) for f in fills] == [60, 40]
    assert orders(kernel) == {}


@settings(max_examples=150, derandomize=True, deadline=None)
@given(
    side=st.sampled_from(SIDES),
    queue_model=st.sampled_from([Q_FRONT, Q_BACK]),
    bots=st.lists(st.tuples(st.integers(-1, 2), st.integers(1, 200)), min_size=1, max_size=4),
    aggressor=st.integers(1, 250),
)
def test_fills_never_exceed_the_aggressor_or_the_order(
    side: int, queue_model: int, bots: list[tuple[int, int]], aggressor: int
) -> None:
    t = Tape()
    t.add(side, px(side, 0), 100, 1)
    t.add(side, px(side, -1), 300, 2)
    for bot, (k, size) in enumerate(bots):
        t.new(bot, side, px(side, k), size, ref=bot + 1)
    legs = [(px(side, 0), min(aggressor, 100), 1)]
    if aggressor > 100:
        legs.append((px(side, -1), aggressor - 100, 2))
    t.sweep(side, *legs)
    _, fills = t.run(params(queue_model))
    totals = filled(fills)
    assert sum(totals.values()) <= aggressor
    for ref, total in totals.items():
        assert 0 < total <= bots[ref - 1][1]
    assert all(int(f["size"]) > 0 for f in fills)
    # Everything inside the spread is reached before any historical volume.
    inside = sum(size for k, size in bots if k > 0)
    got_inside = sum(total for ref, total in totals.items() if bots[ref - 1][0] > 0)
    assert got_inside == min(inside, aggressor)


# ------------------------------------------------------------- hidden executions


@pytest.mark.parametrize("side", SIDES)
def test_hidden_execution_fills_a_bot_at_a_better_price(side: int) -> None:
    t = book_with_best(side, 50)
    t.new(0, side, px(side, 2), ref=1)
    group = t.hidden(side, px(side, 1), 70)
    kernel, fills = t.run()
    assert filled(fills) == {1: 70}
    assert int(fills[0]["price_ticks"]) == px(side, 2)
    assert int(fills[0]["agg_group"]) == group
    assert bool(fills[0]["maker"]) is True
    assert int(orders(kernel)[1]["remaining"]) == 30


@pytest.mark.parametrize("side", SIDES)
def test_hidden_execution_fills_a_bot_at_its_price_with_nothing_ahead(side: int) -> None:
    t = book_with_best(side, 50)
    t.new(0, side, px(side, 2), ref=1)
    t.hidden(side, px(side, 2), 40)
    _, fills = t.run()
    assert filled(fills) == {1: 40}


@pytest.mark.parametrize("side", SIDES)
def test_hidden_execution_does_not_fill_a_worse_bot_or_touch_the_book(side: int) -> None:
    t = book_with_best(side, 50)
    t.new(0, side, px(side, 0), ref=1)
    t.hidden(side, px(side, 1), 500)
    kernel, fills = t.run()
    assert len(fills) == 0
    assert ahead(kernel) == 50
    assert kernel.l1() == (100, 105, 50, 50)


@pytest.mark.parametrize("side", SIDES)
def test_hidden_execution_size_is_shared_across_bots(side: int) -> None:
    t = book_with_best(side, 50)
    t.new(0, side, px(side, 1), 30, ref=1)
    t.new(1, side, px(side, 2), 30, ref=2)
    t.hidden(side, px(side, 1), 40)
    _, fills = t.run()
    assert filled(fills) == {2: 30, 1: 10}
    assert int(fills["size"].sum()) == 40


@pytest.mark.parametrize("source", [SRC_MBO, SRC_LOBSTER])
def test_hidden_execution_is_not_merged_with_a_visible_group(source: int) -> None:
    t = book_with_best(BID, 500)
    t.new(0, BID, 101, 100, ref=1)
    first = t.hidden(BID, 101, 30)
    second = t.sweep(BID, (100, 20, 1), at=t.now)
    _, fills = t.run(params(source=source))
    by_group = {int(f["agg_group"]): int(f["size"]) for f in fills}
    assert by_group == {first: 30, second: 20}
    assert len(fills) == 2


# ------------------------------------------------------------- hidden at the bot's price (R8)


@pytest.mark.parametrize("side", SIDES)
def test_hidden_execution_at_bot_price_ignores_volume_ahead(side: int) -> None:
    t = book_with_best(side, 50)
    t.new(0, side, px(side, 0), ref=1)
    t.hidden(side, px(side, 0), 40)
    kernel, fills = t.run()
    assert filled(fills) == {1: 40}
    assert int(fills[0]["price_ticks"]) == px(side, 0)
    assert ahead(kernel) == 50
    assert int(orders(kernel)[1]["remaining"]) == 60
    assert kernel.l1() == (100, 105, 50, 50)


@pytest.mark.parametrize("side", SIDES)
def test_hidden_execution_uses_price_priority_down_to_its_own_price(side: int) -> None:
    t = book_with_best(side, 50)
    t.new(0, side, px(side, 0), ref=1)  # arrives first, at the hidden price
    t.new(1, side, px(side, 1), ref=2)  # better price
    t.hidden(side, px(side, 0), 150)
    kernel, fills = t.run()
    assert filled(fills) == {2: 100, 1: 50}
    assert ahead(kernel, 1) == 50


@pytest.mark.parametrize("side", SIDES)
def test_hidden_execution_at_one_price_fills_bots_in_arrival_order(side: int) -> None:
    t = book_with_best(side, 50)
    t.new(1, side, px(side, 0), ref=1)
    t.new(0, side, px(side, 0), ref=2)
    t.hidden(side, px(side, 0), 120)
    kernel, fills = t.run()
    assert filled(fills) == {1: 100, 2: 20}
    assert ahead(kernel, 2) == 50  # 150 less the bot fill ahead; the 50 shadow shares remain


# ------------------------------------------------------------- passive crossing ADD (R10)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("add_k", [3, 4], ids=["touches-the-quote", "crosses-the-quote"])
def test_passive_add_crossing_a_bot_quote_does_not_fill_it(side: int, add_k: int) -> None:
    t = book_with_best(side, 50)
    t.new(0, side, px(side, 2), ref=1)
    t.add(-side, px(-side, add_k), 500, 7)  # 102/103 against the quote; shadow stays uncrossed
    kernel, fills = t.run()
    assert len(fills) == 0
    assert int(orders(kernel)[1]["remaining"]) == 100
    assert ahead(kernel) == 0
    best_opposite = kernel.l1()[1 if side == BID else 0]
    assert best_opposite == px(-side, add_k)
