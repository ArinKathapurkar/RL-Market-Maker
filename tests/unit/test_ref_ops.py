"""Reference kernel: bot ops (activation, ordering, takes), protocol surface, invariants (T11)."""

import numpy as np
import pytest

from engine._types import (
    FILL_DTYPE,
    OP_DTYPE,
    ORDER_DTYPE,
    Q_BACK,
    Q_FRONT,
    Q_PROB,
    KernelParams,
)
from engine.reference import ReferenceBook, ReferenceKernel
from rlmm.data.schema import ASK, BID, empty_events
from rlmm.errors import InvariantError
from tests.unit.test_ref_sweep import (
    SIDES,
    STEP,
    T0,
    Tape,
    ahead,
    book_with_best,
    filled,
    orders,
    params,
    px,
)

MS = 1_000_000
NO_OPS = np.zeros(0, dtype=OP_DTYPE)


# ------------------------------------------------------------- protocol surface


def test_empty_run() -> None:
    kernel = ReferenceKernel(params())
    next_idx, fills = kernel.run(empty_events(0), 0, T0, NO_OPS)
    assert next_idx == 0
    assert fills.dtype == FILL_DTYPE
    assert len(fills) == 0
    assert kernel.bot_orders().dtype == ORDER_DTYPE
    assert len(kernel.bot_orders()) == 0
    assert kernel.l1() == (0, 0, 0, 0)


def test_supplied_book_is_used() -> None:
    t = Tape()
    t.add(BID, 100, 50, 1)
    events = t.event_array()
    book = ReferenceBook()
    book.apply(events[0], 0)
    kernel = ReferenceKernel(params(), book)
    assert kernel.l1() == (100, 0, 50, 0)
    op = Tape()
    op.new(0, BID, 100, ref=1)
    kernel.run(empty_events(0), 0, op.now + STEP, op.op_array())
    assert ahead(kernel) == 50


def test_l1_and_top_n_show_the_shadow_book_only() -> None:
    t = book_with_best(BID, 50)
    t.new(0, BID, 101, ref=1)
    t.new(1, ASK, 105, ref=2)
    kernel, _ = t.run()
    assert kernel.l1() == (100, 105, 50, 50)
    assert kernel.top_n(2).tolist() == [[100, 50, 105, 50], [0, 0, 0, 0]]


def test_bot_order_record_fields() -> None:
    t = book_with_best(ASK, 50)
    t.new(3, ASK, 105, 80, ref=42)
    active_from = t.now
    kernel, _ = t.run()
    (order,) = kernel.bot_orders()
    assert int(order["bot"]) == 3
    assert int(order["side"]) == ASK
    assert int(order["price_ticks"]) == 105
    assert int(order["remaining"]) == 80
    assert int(order["volume_ahead"]) == 50
    assert int(order["active_from_ns"]) == active_from
    assert int(order["order_ref"]) == 42


def test_run_resumes_from_next_idx_and_returns_only_new_fills() -> None:
    t = book_with_best(BID, 500)
    t.new(0, BID, 101, ref=1)
    ops = t.op_array()
    t.sweep(BID, (100, 30, 1))
    first_end = t.now + 1
    t.sweep(BID, (100, 20, 1))
    events = t.event_array()

    kernel = ReferenceKernel(params())
    idx, fills = kernel.run(events, 0, first_end, ops)
    assert idx == 3
    assert filled(fills) == {1: 30}
    assert int(orders(kernel)[1]["remaining"]) == 70

    idx, fills = kernel.run(events, idx, t.now + STEP, NO_OPS)
    assert idx == 4
    assert filled(fills) == {1: 20}
    assert int(orders(kernel)[1]["remaining"]) == 50


def test_identical_inputs_give_identical_fills() -> None:
    t = book_with_best(BID, 500)
    t.new(0, BID, 101, ref=1)
    t.new(1, BID, 101, ref=2)
    t.sweep(BID, (100, 150, 1))
    _, first = t.run()
    _, second = t.run()
    assert len(first) > 0
    assert first.tobytes() == second.tobytes()


# ------------------------------------------------------------- latency (op ts = activation)


def test_order_is_not_fillable_before_its_activation_time() -> None:
    decision = T0 + 10 * STEP
    t = book_with_best(BID, 500)
    t.new(0, BID, 101, ref=1, at=decision + MS)
    t.sweep(BID, (100, 30, 1), at=decision + MS - 1)
    t.sweep(BID, (100, 20, 1), at=decision + MS + 1)
    kernel, fills = t.run()
    assert filled(fills) == {1: 20}
    assert [int(f["ts_ns"]) for f in fills] == [decision + MS + 1]
    assert int(orders(kernel)[1]["active_from_ns"]) == decision + MS


def test_volume_ahead_is_measured_at_activation_not_at_decision() -> None:
    decision = T0 + 10 * STEP
    t = Tape()
    t.add(BID, 100, 50, 1)
    t.new(0, BID, 100, ref=1, at=decision + MS)
    t.add(BID, 100, 25, 2, at=decision + MS // 2)  # arrives while the order is in flight
    t.add(BID, 100, 70, 3, at=decision + 2 * MS)  # arrives after activation
    kernel, _ = t.run()
    assert ahead(kernel) == 75


def test_cancel_takes_effect_only_at_its_time() -> None:
    decision = T0 + 10 * STEP
    t = book_with_best(BID, 500)
    t.new(0, BID, 101, ref=1)
    t.cancel_bot(0, BID, 101, ref=1, at=decision + MS)
    t.sweep(BID, (100, 30, 1), at=decision + MS - 1)
    t.sweep(BID, (100, 20, 1), at=decision + MS + 1)
    kernel, fills = t.run()
    assert filled(fills) == {1: 30}
    assert orders(kernel) == {}


def test_cancel_arriving_after_a_full_fill_is_a_no_op() -> None:
    t = book_with_best(BID, 500)
    t.new(0, BID, 101, ref=1)
    t.sweep(BID, (100, 100, 1))
    t.cancel_bot(0, BID, 101, ref=1)
    kernel, fills = t.run()
    assert filled(fills) == {1: 100}
    assert orders(kernel) == {}


# ------------------------------------------------------------- same-bot same-side ordering


@pytest.mark.parametrize("side", SIDES)
def test_cancel_then_new_at_one_time_replaces_and_loses_priority(side: int) -> None:
    t = book_with_best(side, 50)
    t.new(0, side, px(side, 0), ref=1)
    t.add(side, px(side, 0), 30, 2)
    t.cancel_bot(0, side, px(side, 0), ref=1)
    t.new(0, side, px(side, 0), ref=2, at=t.now)
    kernel, _ = t.run()
    assert set(orders(kernel)) == {2}
    assert ahead(kernel, 2) == 80


def test_ops_at_one_time_apply_in_array_order() -> None:
    t = book_with_best(BID, 50)
    t.new(0, BID, 101, ref=1)
    t.cancel_bot(0, BID, 101, ref=1, at=t.now)
    t.new(0, BID, 102, ref=2, at=t.now)
    t.sweep(BID, (100, 50, 1))
    kernel, fills = t.run()
    assert filled(fills) == {2: 50}
    assert set(orders(kernel)) == {2}


def test_cancel_only_removes_the_referenced_order() -> None:
    t = book_with_best(BID, 50)
    t.new(0, BID, 100, ref=1)
    t.new(0, ASK, 105, ref=2)
    t.new(1, BID, 100, ref=3)
    t.cancel_bot(0, BID, 100, ref=1)
    kernel, _ = t.run()
    assert set(orders(kernel)) == {2, 3}


# ------------------------------------------------------------- OP_TAKE (flatten)


def _take_book() -> Tape:
    """Best bid 100 x 150 and best ask 105 x 150 (two orders each), 500 one tick behind."""
    t = Tape()
    for side, base in ((BID, 1), (ASK, 11)):
        t.add(side, px(side, 0), 100, base)
        t.add(side, px(side, 0), 50, base + 1)
        t.add(side, px(side, -1), 500, base + 2)
    return t


@pytest.mark.parametrize("side", SIDES)
def test_take_fills_at_the_opposite_best_as_taker(side: int) -> None:
    t = _take_book()
    t.take(2, side, 100, ref=7)
    ts = t.now
    kernel, fills = t.run()
    (f,) = fills
    assert int(f["bot"]) == 2
    assert int(f["side"]) == side
    assert int(f["price_ticks"]) == px(-side, 0)
    assert int(f["size"]) == 100
    assert bool(f["maker"]) is False
    assert int(f["order_ref"]) == 7
    assert int(f["ts_ns"]) == ts
    assert orders(kernel) == {}  # the remainder never rests
    assert kernel.l1() == (100, 105, 150, 150)  # takes never consume shadow depth


@pytest.mark.parametrize("side", SIDES)
def test_take_is_capped_at_best_level_depth_and_does_not_walk(side: int) -> None:
    t = _take_book()
    t.take(0, side, 400, ref=1)
    t.sweep(side, (px(side, 0), 1, 1 if side == BID else 11))  # a later event
    kernel, fills = t.run()
    assert filled(fills) == {1: 150}
    assert all(int(f["price_ticks"]) == px(-side, 0) for f in fills)
    assert orders(kernel) == {}


@pytest.mark.parametrize("side", SIDES)
def test_takes_in_one_tick_share_depth_in_op_order(side: int) -> None:
    t = _take_book()
    t.take(2, side, 100, ref=1)
    t.take(0, side, 100, ref=2, at=t.now)
    t.take(1, side, 100, ref=3, at=t.now)
    _, fills = t.run()
    assert filled(fills) == {1: 100, 2: 50}
    assert [int(f["bot"]) for f in fills] == [2, 0]


def test_buys_and_sells_in_one_tick_draw_from_separate_depth() -> None:
    t = _take_book()
    t.take(0, BID, 150, ref=1)
    t.take(1, ASK, 150, ref=2, at=t.now)
    _, fills = t.run()
    assert filled(fills) == {1: 150, 2: 150}


def test_nothing_carries_over_between_ticks() -> None:
    t = _take_book()
    t.take(0, BID, 150, ref=1)
    t.take(1, BID, 150, ref=2)
    _, fills = t.run()
    assert filled(fills) == {1: 150, 2: 150}


def test_take_sees_the_book_as_of_its_time() -> None:
    t = _take_book()
    t.cancel(ASK, 105, 60, 11)
    t.take(0, BID, 400, ref=1)
    t.add(ASK, 105, 300, 99)
    _, fills = t.run()
    assert filled(fills) == {1: 90}


def test_take_with_an_empty_opposite_side_fills_nothing() -> None:
    t = Tape()
    t.add(BID, 100, 50, 1)
    t.take(0, BID, 100, ref=1)
    kernel, fills = t.run()
    assert len(fills) == 0
    assert orders(kernel) == {}


def test_take_uses_the_shadow_best_not_bot_quotes() -> None:
    t = _take_book()
    t.new(0, ASK, 104, ref=1)
    t.take(1, BID, 50, ref=2)
    kernel, fills = t.run()
    assert filled(fills) == {2: 50}
    assert int(fills[0]["price_ticks"]) == 105
    assert int(orders(kernel)[1]["remaining"]) == 100


# ------------------------------------------------------------- invariants


@pytest.mark.parametrize(
    "p",
    [params(Q_BACK), params(Q_BACK, id_aware=False), params(Q_PROB, id_aware=False)],
    ids=["back", "back-l2", "prob-l2"],
)
def test_negative_volume_ahead_raises(p: KernelParams) -> None:
    book = ReferenceBook()
    book._insert(BID, 100, 1, -50)  # corrupt the book: apply() would reject this
    kernel = ReferenceKernel(p, book)
    t = Tape()
    t.new(0, BID, 100, ref=1)
    with pytest.raises(InvariantError) as err:
        kernel.run(empty_events(0), 0, t.now + STEP, t.op_array())
    assert err.value.state


def test_front_join_on_a_healthy_book_does_not_raise() -> None:
    t = book_with_best(BID, 50)
    t.new(0, BID, 100, ref=1)
    kernel, _ = t.run(params(Q_FRONT))
    assert ahead(kernel) == 0


def test_book_invariants_propagate_with_the_event_index() -> None:
    t = book_with_best(BID, 50)
    t.cancel(BID, 100, 80, 1)  # removes more than the order holds
    kernel = ReferenceKernel(params())
    with pytest.raises(InvariantError) as err:
        kernel.run(t.event_array(), 0, t.now + STEP, NO_OPS)
    assert err.value.event_idx == 2


# ------------------------------------------------------------- same-time order and until_ts (R3)


@pytest.mark.parametrize("side", SIDES)
def test_event_at_the_activation_time_cannot_hit_the_order(side: int) -> None:
    t = book_with_best(side, 500)
    t.sweep(side, (px(side, 0), 30, 1))
    t.new(0, side, px(side, 1), ref=1, at=t.now)
    kernel, fills = t.run()
    assert len(fills) == 0
    assert int(orders(kernel)[1]["remaining"]) == 100


def test_add_at_the_activation_time_is_ahead_of_the_order() -> None:
    t = book_with_best(BID, 50)
    t.add(BID, 100, 25, 2)
    t.new(0, BID, 100, ref=1, at=t.now)
    kernel, _ = t.run()
    assert ahead(kernel) == 75


def test_event_at_the_cancel_time_still_fills() -> None:
    t = book_with_best(BID, 500)
    t.new(0, BID, 101, ref=1)
    t.sweep(BID, (100, 30, 1))
    t.cancel_bot(0, BID, 101, ref=1, at=t.now)
    kernel, fills = t.run()
    assert filled(fills) == {1: 30}
    assert orders(kernel) == {}


def test_take_sees_an_event_at_the_same_time() -> None:
    t = _take_book()
    t.cancel(ASK, 105, 60, 11)
    t.take(0, BID, 400, ref=1, at=t.now)
    _, fills = t.run()
    assert filled(fills) == {1: 90}


def test_until_ts_is_inclusive_for_events_and_ops() -> None:
    t = book_with_best(BID, 500)
    t.new(0, BID, 101, ref=1)
    t.sweep(BID, (100, 30, 1))
    until = t.now
    t.new(1, BID, 99, ref=2, at=until)
    t.sweep(BID, (100, 20, 1), at=until + 1)
    kernel = ReferenceKernel(params())
    idx, fills = kernel.run(t.event_array(), 0, until, t.op_array())
    assert idx == 3
    assert filled(fills) == {1: 30}
    assert set(orders(kernel)) == {1, 2}


def test_later_ops_are_retained_for_the_next_run() -> None:
    t = book_with_best(BID, 500)
    until = t.now + STEP
    t.new(0, BID, 101, ref=1, at=until + 1)
    ops = t.op_array()
    t.sweep(BID, (100, 30, 1), at=until + 2)
    events = t.event_array()

    kernel = ReferenceKernel(params())
    idx, fills = kernel.run(events, 0, until, ops)
    assert idx == 2
    assert len(fills) == 0
    assert orders(kernel) == {}

    idx, fills = kernel.run(events, idx, until + 2, NO_OPS)
    assert idx == 3
    assert filled(fills) == {1: 30}
    assert int(orders(kernel)[1]["active_from_ns"]) == until + 1


# ------------------------------------------------------------- one order per bot and side (R9)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("k", [0, 1], ids=["same-price", "new-price"])
def test_second_new_on_a_live_side_raises(side: int, k: int) -> None:
    t = book_with_best(side, 50)
    t.new(0, side, px(side, 0), ref=1)
    t.new(0, side, px(side, k), ref=2)
    with pytest.raises(InvariantError):
        t.run()


def test_new_is_allowed_after_a_full_fill() -> None:
    t = book_with_best(BID, 500)
    t.new(0, BID, 101, ref=1)
    t.sweep(BID, (100, 100, 1))
    t.new(0, BID, 101, ref=2)
    kernel, _ = t.run()
    assert set(orders(kernel)) == {2}
