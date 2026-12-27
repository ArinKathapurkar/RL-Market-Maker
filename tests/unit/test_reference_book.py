"""Tests for the pure-Python reference shadow book (T8).

Conventions fixed here:

* MODIFY: the record's price_ticks and size are the NEW values of the order `order_id`.
* Aggregate (negative-ID) orders are debited by the record's size for every cancel/execution
  action, including CANCEL_FULL (an unknown order's full cancel is only part of the aggregate).
* An empty side has price 0 and size 0, in both `l1` and `top_n`.
"""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from engine.reference import ReferenceBook
from rlmm.data.schema import ASK, BID, Action, empty_events
from rlmm.errors import InvariantError


def _event(action: Action, side: int, price: int, size: int, oid: int) -> np.void:
    ev = empty_events(1)
    ev["ts_ns"] = 1
    ev["side"] = side
    ev["price_ticks"] = price
    ev["size"] = size
    ev["order_id"] = oid
    ev["action"] = action
    return ev[0]


class _Feed:
    """A ReferenceBook plus a running event index."""

    def __init__(self) -> None:
        self.book = ReferenceBook()
        self.idx = 0

    def __call__(self, action: Action, side: int, price: int, size: int, oid: int) -> None:
        self.book.apply(_event(action, side, price, size, oid), self.idx)
        self.idx += 1

    def add(self, side: int, price: int, size: int, oid: int) -> None:
        self(Action.ADD, side, price, size, oid)


@pytest.fixture
def feed() -> _Feed:
    return _Feed()


def _levels(book: ReferenceBook, n: int) -> list[list[int]]:
    return book.top_n(n).tolist()


def _three_at_100(feed: _Feed) -> None:
    feed.add(BID, 100, 10, 1)
    feed.add(BID, 100, 20, 2)
    feed.add(BID, 100, 30, 3)


# ------------------------------------------------------------------ empty book


def test_empty_book_l1_is_zero() -> None:
    assert ReferenceBook().l1() == (0, 0, 0, 0)


def test_empty_book_top_n_is_zero_padded() -> None:
    top = ReferenceBook().top_n(3)
    assert top.shape == (3, 4)
    assert np.issubdtype(top.dtype, np.integer)
    assert not top.any()


@pytest.mark.parametrize("side", [BID, ASK])
def test_level_orders_of_missing_level_is_empty(side: int) -> None:
    assert ReferenceBook().level_orders(side, 100) == []


# ------------------------------------------------------------------ ADD and FIFO order


@pytest.mark.parametrize("side", [BID, ASK])
def test_add_appends_to_back_of_fifo(feed: _Feed, side: int) -> None:
    feed.add(side, 100, 10, 7)
    feed.add(side, 100, 20, 3)
    feed.add(side, 100, 30, 5)
    assert feed.book.level_orders(side, 100) == [(7, 10), (3, 20), (5, 30)]


@pytest.mark.parametrize("side", [BID, ASK])
def test_negative_id_goes_to_front_of_fifo(feed: _Feed, side: int) -> None:
    feed.add(side, 100, 10, 1)
    feed.add(side, 100, 20, 2)
    feed.add(side, 100, 500, -1)
    assert feed.book.level_orders(side, 100) == [(-1, 500), (1, 10), (2, 20)]
    feed.add(side, 100, 5, 3)
    assert feed.book.level_orders(side, 100) == [(-1, 500), (1, 10), (2, 20), (3, 5)]


def test_newer_aggregate_goes_ahead_of_older_aggregate(feed: _Feed) -> None:
    feed.add(BID, 100, 10, -1)
    feed.add(BID, 100, 20, -2)
    assert feed.book.level_orders(BID, 100) == [(-2, 20), (-1, 10)]


# ------------------------------------------------------------------ top_n and l1


def test_top_n_orders_levels_best_first_and_sums_sizes(feed: _Feed) -> None:
    for oid, (price, size) in enumerate([(98, 5), (100, 10), (99, 7), (100, 1)], start=1):
        feed.add(BID, price, size, oid)
    for oid, (price, size) in enumerate([(104, 4), (102, 2), (103, 3), (102, 8)], start=11):
        feed.add(ASK, price, size, oid)
    assert _levels(feed.book, 3) == [
        [100, 11, 102, 10],
        [99, 7, 103, 3],
        [98, 5, 104, 4],
    ]
    assert feed.book.l1() == (100, 102, 11, 10)


def test_top_n_truncates_to_n(feed: _Feed) -> None:
    for i in range(5):
        feed.add(BID, 100 - i, 10 + i, 1 + i)
        feed.add(ASK, 101 + i, 20 + i, 11 + i)
    assert _levels(feed.book, 2) == [[100, 10, 101, 20], [99, 11, 102, 21]]


def test_top_n_pads_each_side_independently(feed: _Feed) -> None:
    feed.add(BID, 100, 10, 1)
    feed.add(ASK, 101, 20, 2)
    feed.add(ASK, 102, 30, 3)
    assert _levels(feed.book, 3) == [[100, 10, 101, 20], [0, 0, 102, 30], [0, 0, 0, 0]]


def test_l1_with_empty_ask_side(feed: _Feed) -> None:
    feed.add(BID, 100, 10, 1)
    assert feed.book.l1() == (100, 0, 10, 0)


def test_l1_with_empty_bid_side(feed: _Feed) -> None:
    feed.add(ASK, 101, 20, 1)
    assert feed.book.l1() == (0, 101, 0, 20)


# ------------------------------------------------------------------ MODIFY


def test_modify_size_decrease_keeps_place(feed: _Feed) -> None:
    _three_at_100(feed)
    feed(Action.MODIFY, BID, 100, 4, 1)
    assert feed.book.level_orders(BID, 100) == [(1, 4), (2, 20), (3, 30)]


def test_modify_unchanged_price_and_size_keeps_place(feed: _Feed) -> None:
    _three_at_100(feed)
    feed(Action.MODIFY, BID, 100, 20, 2)
    assert feed.book.level_orders(BID, 100) == [(1, 10), (2, 20), (3, 30)]


def test_modify_size_increase_moves_to_back(feed: _Feed) -> None:
    _three_at_100(feed)
    feed(Action.MODIFY, BID, 100, 11, 1)
    assert feed.book.level_orders(BID, 100) == [(2, 20), (3, 30), (1, 11)]


@pytest.mark.parametrize("new_size", [5, 10, 15])
def test_modify_price_change_moves_to_back_of_new_level(feed: _Feed, new_size: int) -> None:
    feed.add(BID, 100, 10, 1)
    feed.add(BID, 100, 20, 2)
    feed.add(BID, 99, 30, 3)
    feed.add(BID, 99, 40, 4)
    feed(Action.MODIFY, BID, 99, new_size, 1)
    assert feed.book.level_orders(BID, 100) == [(2, 20)]
    assert feed.book.level_orders(BID, 99) == [(3, 30), (4, 40), (1, new_size)]


def test_modify_price_change_removes_emptied_level(feed: _Feed) -> None:
    feed.add(ASK, 101, 10, 1)
    feed(Action.MODIFY, ASK, 103, 10, 1)
    assert feed.book.level_orders(ASK, 101) == []
    assert _levels(feed.book, 2) == [[0, 0, 103, 10], [0, 0, 0, 0]]


def test_modified_order_is_found_at_its_new_price(feed: _Feed) -> None:
    feed.add(BID, 100, 10, 1)
    feed(Action.MODIFY, BID, 98, 25, 1)
    feed(Action.CANCEL_PARTIAL, BID, 98, 5, 1)
    assert feed.book.level_orders(BID, 98) == [(1, 20)]
    feed(Action.CANCEL_FULL, BID, 98, 20, 1)
    assert feed.book.l1() == (0, 0, 0, 0)


# ------------------------------------------------------------------ cancels and executions


@pytest.mark.parametrize("action", [Action.CANCEL_PARTIAL, Action.EXEC_VISIBLE])
def test_partial_reduction_keeps_place(feed: _Feed, action: Action) -> None:
    _three_at_100(feed)
    feed(action, BID, 100, 15, 2)
    assert feed.book.level_orders(BID, 100) == [(1, 10), (2, 5), (3, 30)]
    assert feed.book.l1() == (100, 0, 45, 0)


@pytest.mark.parametrize("action", [Action.CANCEL_PARTIAL, Action.CANCEL_FULL, Action.EXEC_VISIBLE])
def test_reduction_by_full_size_removes_order(feed: _Feed, action: Action) -> None:
    _three_at_100(feed)
    feed(action, BID, 100, 20, 2)
    assert feed.book.level_orders(BID, 100) == [(1, 10), (3, 30)]
    assert feed.book.l1() == (100, 0, 40, 0)


@pytest.mark.parametrize("action", [Action.CANCEL_FULL, Action.EXEC_VISIBLE])
def test_removing_last_order_exposes_next_level(feed: _Feed, action: Action) -> None:
    feed.add(ASK, 101, 10, 1)
    feed.add(ASK, 102, 20, 2)
    feed(action, ASK, 101, 10, 1)
    assert feed.book.level_orders(ASK, 101) == []
    assert _levels(feed.book, 2) == [[0, 0, 102, 20], [0, 0, 0, 0]]


@pytest.mark.parametrize("action", [Action.CANCEL_PARTIAL, Action.CANCEL_FULL, Action.EXEC_VISIBLE])
def test_aggregate_is_debited_by_event_size(feed: _Feed, action: Action) -> None:
    feed.add(BID, 100, 500, -1)
    feed.add(BID, 100, 10, 1)
    feed(action, BID, 100, 100, -1)
    assert feed.book.level_orders(BID, 100) == [(-1, 400), (1, 10)]


def test_exhausted_aggregate_is_removed(feed: _Feed) -> None:
    feed.add(BID, 100, 500, -1)
    feed.add(BID, 100, 10, 1)
    feed(Action.EXEC_VISIBLE, BID, 100, 500, -1)
    assert feed.book.level_orders(BID, 100) == [(1, 10)]


# ------------------------------------------------------------------ EXEC_HIDDEN and CLEAR


@pytest.mark.parametrize(
    ("side", "price", "size", "oid"),
    [(BID, 100, 5, 0), (BID, 100, 10_000, 1), (ASK, 101, 10_000, 2), (ASK, 99, 50, 0)],
)
def test_exec_hidden_leaves_book_unchanged(
    feed: _Feed, side: int, price: int, size: int, oid: int
) -> None:
    feed.add(BID, 100, 10, 1)
    feed.add(ASK, 101, 20, 2)
    feed(Action.EXEC_HIDDEN, side, price, size, oid)
    assert _levels(feed.book, 2) == [[100, 10, 101, 20], [0, 0, 0, 0]]
    assert feed.book.level_orders(BID, 100) == [(1, 10)]
    assert feed.book.level_orders(ASK, 101) == [(2, 20)]


def test_exec_hidden_on_empty_book_is_a_noop(feed: _Feed) -> None:
    feed(Action.EXEC_HIDDEN, BID, 100, 10, 0)
    assert feed.book.l1() == (0, 0, 0, 0)


def test_clear_empties_book_and_ids_can_be_reused(feed: _Feed) -> None:
    feed.add(BID, 100, 10, 1)
    feed.add(BID, 99, 10, -1)
    feed.add(ASK, 101, 20, 2)
    feed(Action.CLEAR, 0, 0, 0, 0)
    assert not feed.book.top_n(5).any()
    assert feed.book.level_orders(BID, 100) == []
    assert feed.book.level_orders(BID, 99) == []
    assert feed.book.level_orders(ASK, 101) == []
    feed.add(BID, 105, 7, 1)
    assert feed.book.l1() == (105, 0, 7, 0)


@pytest.mark.parametrize("action", [Action.CANCEL_FULL, Action.EXEC_VISIBLE])
def test_ids_are_forgotten_after_clear(feed: _Feed, action: Action) -> None:
    feed.add(BID, 100, 10, 1)
    feed(Action.CLEAR, 0, 0, 0, 0)
    with pytest.raises(InvariantError):
        feed(action, BID, 100, 10, 1)


# ------------------------------------------------------------------ invariants


def _assert_invariant(
    book: ReferenceBook, action: Action, side: int, price: int, size: int, oid: int
) -> None:
    with pytest.raises(InvariantError) as info:
        book.apply(_event(action, side, price, size, oid), 4242)
    assert info.value.event_idx == 4242
    assert info.value.state


@pytest.mark.parametrize("action", [Action.CANCEL_PARTIAL, Action.CANCEL_FULL, Action.EXEC_VISIBLE])
@pytest.mark.parametrize("oid", [1, -1])
def test_negative_depth_raises(feed: _Feed, action: Action, oid: int) -> None:
    feed.add(BID, 100, 10, oid)
    # Another order at the level, so total level depth alone would not go negative.
    feed.add(BID, 100, 50, 2)
    _assert_invariant(feed.book, action, BID, 100, 11, oid)


@pytest.mark.parametrize("action", [Action.CANCEL_PARTIAL, Action.CANCEL_FULL, Action.EXEC_VISIBLE])
def test_missing_id_raises(feed: _Feed, action: Action) -> None:
    feed.add(BID, 100, 10, 1)
    _assert_invariant(feed.book, action, BID, 100, 5, 99)


def test_missing_aggregate_id_raises(feed: _Feed) -> None:
    feed.add(BID, 100, 10, 1)
    _assert_invariant(feed.book, Action.EXEC_VISIBLE, BID, 100, 5, -7)


@pytest.mark.parametrize("action", [Action.CANCEL_FULL, Action.EXEC_VISIBLE])
def test_already_removed_id_raises(feed: _Feed, action: Action) -> None:
    feed.add(BID, 100, 10, 1)
    feed.add(BID, 100, 10, 2)
    feed(action, BID, 100, 10, 1)
    _assert_invariant(feed.book, action, BID, 100, 10, 1)


@pytest.mark.parametrize(("side", "price"), [(BID, 102), (ASK, 99)])
def test_add_that_crosses_the_book_raises(feed: _Feed, side: int, price: int) -> None:
    feed.add(BID, 100, 10, 1)
    feed.add(ASK, 101, 10, 2)
    _assert_invariant(feed.book, Action.ADD, side, price, 10, 3)


@pytest.mark.parametrize(("side", "price", "oid"), [(BID, 102, 1), (ASK, 99, 2)])
def test_modify_that_crosses_the_book_raises(feed: _Feed, side: int, price: int, oid: int) -> None:
    feed.add(BID, 100, 10, 1)
    feed.add(ASK, 101, 10, 2)
    _assert_invariant(feed.book, Action.MODIFY, side, price, 10, oid)


def test_one_sided_book_at_any_price_is_not_crossed(feed: _Feed) -> None:
    feed.add(BID, 1_000_000, 10, 1)
    feed(Action.CANCEL_FULL, BID, 1_000_000, 10, 1)
    feed.add(ASK, 5, 10, 2)
    assert feed.book.l1() == (0, 5, 0, 10)


# ------------------------------------------------------------------ conventions T10 must copy


@pytest.mark.parametrize(("size", "cancel"), [(10, 9), (10, 1)])
@pytest.mark.parametrize("side", [BID, ASK])
def test_cancel_full_below_remaining_size_raises(
    feed: _Feed, side: int, size: int, cancel: int
) -> None:
    feed.add(side, 100, size, 1)
    _assert_invariant(feed.book, Action.CANCEL_FULL, side, 100, cancel, 1)


def test_cancel_full_must_match_size_left_after_partial_cancel(feed: _Feed) -> None:
    feed.add(BID, 100, 10, 1)
    feed(Action.CANCEL_PARTIAL, BID, 100, 4, 1)
    _assert_invariant(feed.book, Action.CANCEL_FULL, BID, 100, 5, 1)


@pytest.mark.parametrize(("side", "price"), [(BID, 101), (ASK, 100)])
def test_add_that_locks_the_book_raises(feed: _Feed, side: int, price: int) -> None:
    feed.add(BID, 100, 10, 1)
    feed.add(ASK, 101, 10, 2)
    _assert_invariant(feed.book, Action.ADD, side, price, 10, 3)


@pytest.mark.parametrize(("side", "price", "oid"), [(BID, 101, 1), (ASK, 100, 2)])
def test_modify_that_locks_the_book_raises(feed: _Feed, side: int, price: int, oid: int) -> None:
    feed.add(BID, 100, 10, 1)
    feed.add(ASK, 101, 10, 2)
    _assert_invariant(feed.book, Action.MODIFY, side, price, 10, oid)


@pytest.mark.parametrize(("side", "price"), [(BID, 100), (BID, 99), (ASK, 101)])
@pytest.mark.parametrize("oid", [1, -1])
def test_duplicate_add_id_raises(feed: _Feed, oid: int, side: int, price: int) -> None:
    feed.add(BID, 100, 10, oid)
    _assert_invariant(feed.book, Action.ADD, side, price, 10, oid)


@pytest.mark.parametrize("size", [0, -5])
@pytest.mark.parametrize("oid", [1, -1])
def test_add_with_non_positive_size_raises(feed: _Feed, oid: int, size: int) -> None:
    _assert_invariant(feed.book, Action.ADD, BID, 100, size, oid)


@pytest.mark.parametrize("side", [0, 2, -2])
def test_add_with_unknown_side_raises(feed: _Feed, side: int) -> None:
    _assert_invariant(feed.book, Action.ADD, side, 100, 10, 1)


@pytest.mark.parametrize("code", [-1, len(Action), 99])
def test_unknown_action_code_raises(feed: _Feed, code: int) -> None:
    feed.add(BID, 100, 10, 1)
    ev = _event(Action.ADD, BID, 100, 5, 1)
    ev["action"] = code
    with pytest.raises(InvariantError) as info:
        feed.book.apply(ev, 4242)
    assert info.value.event_idx == 4242
    assert info.value.state


@pytest.mark.parametrize("oid", [99, -7])
def test_modify_of_missing_id_raises(feed: _Feed, oid: int) -> None:
    feed.add(BID, 100, 10, 1)
    _assert_invariant(feed.book, Action.MODIFY, BID, 100, 5, oid)


@pytest.mark.parametrize(
    ("side", "price", "size", "oid"),
    [(0, 0, 0, 0), (BID, 100, 10, 1), (ASK, 99, 10_000, 2), (BID, 101, 5, 99)],
)
def test_halt_leaves_book_unchanged(
    feed: _Feed, side: int, price: int, size: int, oid: int
) -> None:
    feed.add(BID, 100, 10, 1)
    feed.add(ASK, 101, 20, 2)
    feed(Action.HALT, side, price, size, oid)
    assert _levels(feed.book, 2) == [[100, 10, 101, 20], [0, 0, 0, 0]]
    assert feed.book.level_orders(BID, 100) == [(1, 10)]
    assert feed.book.level_orders(ASK, 101) == [(2, 20)]


# ------------------------------------------------------------------ property test

_Op = tuple[str, int, int, int, int]  # kind, side, price offset, size, order pick

_OPS = st.lists(
    st.tuples(
        st.sampled_from(["add", "add_agg", "partial", "full", "exec", "modify"]),
        st.sampled_from([BID, ASK]),
        st.integers(0, 3),
        st.integers(1, 100),
        st.integers(0, 10_000),
    ),
    max_size=80,
)


def _price(side: int, offset: int) -> int:
    """Bids live below 100 and asks above it, so a stream can never cross."""
    return 99 - offset if side == BID else 101 + offset


def _model_top(model: dict[tuple[int, int], list[tuple[int, int]]], n: int) -> list[list[int]]:
    out = [[0, 0, 0, 0] for _ in range(n)]
    for side, col in ((BID, 0), (ASK, 2)):
        prices = sorted((p for s, p in model if s == side and model[s, p]), reverse=side == BID)
        for i, price in enumerate(prices[:n]):
            out[i][col] = price
            out[i][col + 1] = sum(size for _, size in model[side, price])
    return out


@settings(max_examples=200, deadline=None, derandomize=True)
@given(ops=_OPS)
def test_random_streams_match_naive_model(ops: list[_Op]) -> None:
    feed = _Feed()
    model: dict[tuple[int, int], list[tuple[int, int]]] = {}
    where: dict[int, tuple[int, int]] = {}
    next_id = 1
    for kind, side, offset, size, pick in ops:
        price = _price(side, offset)
        if kind in ("add", "add_agg"):
            oid = next_id if kind == "add" else -next_id
            next_id += 1
            feed.add(side, price, size, oid)
            queue = model.setdefault((side, price), [])
            queue.insert(len(queue) if oid > 0 else 0, (oid, size))
            where[oid] = (side, price)
        else:
            if not where:
                continue
            oid = sorted(where)[pick % len(where)]
            side, old_price = where[oid]
            queue = model[side, old_price]
            pos = next(i for i, (o, _) in enumerate(queue) if o == oid)
            old = queue[pos][1]
            if kind == "modify":
                if oid < 0:
                    continue
                price = _price(side, offset)
                feed(Action.MODIFY, side, price, size, oid)
                if price == old_price and size <= old:
                    queue[pos] = (oid, size)
                else:
                    queue.pop(pos)
                    model.setdefault((side, price), []).append((oid, size))
                    where[oid] = (side, price)
            else:
                if kind == "full":
                    action, amount = Action.CANCEL_FULL, old
                else:
                    action = Action.CANCEL_PARTIAL if kind == "partial" else Action.EXEC_VISIBLE
                    amount = 1 + size % old
                feed(action, side, old_price, amount, oid)
                if amount == old:
                    queue.pop(pos)
                    del where[oid]
                else:
                    queue[pos] = (oid, old - amount)

        assert _levels(feed.book, 5) == _model_top(model, 5)
        for (s, p), queue in model.items():
            assert feed.book.level_orders(s, p) == queue
