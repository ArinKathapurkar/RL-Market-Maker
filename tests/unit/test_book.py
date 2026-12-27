"""Tests for the numba array shadow book (T10).

API fixed here, on top of PLAN.md's interfaces (`BookState`, `new_book`, `book_apply`,
`book_top_n`, `depth_ahead`). `engine/book.py` also provides a thin Python wrapper:

    class NumbaBook:
        state: BookState
        def __init__(self, price_lo: int, price_hi: int, max_orders: int) -> None
        def apply(self, ev: np.void, event_idx: int) -> None   # InvariantError on nonzero code
        def l1(self) -> tuple[int, int, int, int]              # bid, ask, bid_size, ask_size
        def top_n(self, n: int) -> np.ndarray                  # (n, 4) int64
        def level_orders(self, side: int, price: int) -> list[tuple[int, int]]  # front first
        def seq_of(self, order_id: int) -> int                 # KeyError if not resting

* `price_lo` and `price_hi` are both valid prices (inclusive). A resting price outside the range
  is an invariant violation. Reading a level outside the range finds nothing.
* `max_orders` caps the orders resting at once. Slots of removed orders are reused.
* seq: at one level, FIFO order is ascending seq. An order joining the back gets a seq above
  every seq handed out at that level before it; an order that keeps its place keeps its seq.
  `depth_ahead(state, side, price, seq)` is the total size of the level's orders with a smaller
  seq.

Every case in `test_reference_book.py` (T8) is re-run here with `NumbaBook` in place of
`ReferenceBook`.
"""

import inspect
from collections.abc import Iterator

import numpy as np
import pytest
from numba.typed import Dict

from engine import book as engine_book
from rlmm.data.schema import ASK, BID, Action
from rlmm.errors import InvariantError
from tests.unit import test_reference_book as t8

# wide enough for every price the T8 cases use (5 .. 1_000_000)
PRICE_LO, PRICE_HI, MAX_ORDERS = 0, 1_000_001, 1_024
BACK = 2**62  # a seq behind every order


def _t8_book() -> engine_book.NumbaBook:
    return engine_book.NumbaBook(PRICE_LO, PRICE_HI, MAX_ORDERS)


@pytest.fixture(scope="module", autouse=True)
def _t8_cases_use_numba_book() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(t8, "ReferenceBook", _t8_book)
        yield


# re-export T8's fixture and test cases so pytest collects them in this module too
for _name, _obj in list(vars(t8).items()):
    if _name == "feed" or _name.startswith("test_"):
        globals()[_name] = _obj


def test_t8_cases_run_against_the_numba_book() -> None:
    assert isinstance(t8._Feed().book, engine_book.NumbaBook)
    assert "test_add_appends_to_back_of_fifo" in globals()


# ------------------------------------------------------------------ helpers


class _Book:
    """A NumbaBook plus a running event index."""

    def __init__(self, lo: int = 50, hi: int = 150, max_orders: int = 64) -> None:
        self.book = engine_book.NumbaBook(lo, hi, max_orders)
        self.idx = 0

    def __call__(self, action: Action, side: int, price: int, size: int, oid: int) -> None:
        self.book.apply(t8._event(action, side, price, size, oid), self.idx)
        self.idx += 1

    def add(self, side: int, price: int, size: int, oid: int) -> None:
        self(Action.ADD, side, price, size, oid)

    def raises(self, action: Action, side: int, price: int, size: int, oid: int) -> None:
        with pytest.raises(InvariantError) as info:
            self(action, side, price, size, oid)
        assert info.value.event_idx == self.idx
        assert info.value.state

    def orders(self, side: int, price: int) -> list[tuple[int, int]]:
        return self.book.level_orders(side, price)

    def ahead(self, side: int, price: int, oid: int) -> int:
        return int(engine_book.depth_ahead(self.book.state, side, price, self.book.seq_of(oid)))

    def depth(self, side: int, price: int) -> int:
        return int(engine_book.depth_ahead(self.book.state, side, price, BACK))


# ------------------------------------------------------------------ interfaces


def _apply_raw(
    state: engine_book.BookState, action: Action, side: int, price: int, size: int, oid: int
) -> int:
    return int(engine_book.book_apply(state, 1, side, price, size, oid, int(action), 0))


def test_book_apply_is_compiled_with_cache() -> None:
    assert hasattr(engine_book.book_apply, "py_func"), "book_apply is not an njit function"
    cache = engine_book.book_apply._cache  # pyright: ignore[reportAttributeAccessIssue]
    assert type(cache).__name__ != "NullCache", "book_apply needs cache=True"
    params = list(inspect.signature(engine_book.book_apply.py_func).parameters)
    assert params == ["state", "ev_ts", "side", "price", "size", "oid", "action", "event_idx"]


def test_book_state_is_a_namedtuple_of_numba_containers() -> None:
    state = engine_book.new_book(90, 110, 8)
    assert isinstance(state, engine_book.BookState)
    assert isinstance(state, tuple) and state._fields
    for name, value in zip(state._fields, state, strict=True):
        assert isinstance(value, np.ndarray | Dict), f"{name} is {type(value)}"


def test_new_book_is_empty() -> None:
    top = engine_book.book_top_n(engine_book.new_book(90, 110, 8), 3)
    assert top.shape == (3, 4)
    assert top.dtype == np.int64
    assert not top.any()


def test_book_apply_returns_zero_on_success() -> None:
    state = engine_book.new_book(90, 110, 8)
    assert _apply_raw(state, Action.ADD, BID, 100, 10, 1) == 0
    assert _apply_raw(state, Action.ADD, ASK, 101, 20, 2) == 0
    assert _apply_raw(state, Action.EXEC_VISIBLE, BID, 100, 4, 1) == 0
    assert engine_book.book_top_n(state, 1).tolist() == [[100, 6, 101, 20]]
    assert int(engine_book.depth_ahead(state, BID, 100, BACK)) == 6


@pytest.mark.parametrize(
    ("action", "side", "price", "size", "oid"),
    [
        (Action.ADD, BID, 100, 5, 1),  # duplicate ID
        (Action.ADD, BID, 101, 5, 9),  # locks
        (Action.ADD, BID, 100, 0, 9),  # non-positive size
        (Action.ADD, 0, 100, 5, 9),  # unknown side
        (Action.EXEC_VISIBLE, BID, 100, 11, 1),  # negative depth
        (Action.CANCEL_FULL, BID, 100, 9, 1),  # full cancel size mismatch
        (Action.MODIFY, BID, 100, 5, 9),  # missing ID
    ],
)
def test_book_apply_returns_nonzero_code_instead_of_raising(
    action: Action, side: int, price: int, size: int, oid: int
) -> None:
    state = engine_book.new_book(90, 110, 8)
    assert _apply_raw(state, Action.ADD, BID, 100, 10, 1) == 0
    assert _apply_raw(state, Action.ADD, ASK, 101, 10, 2) == 0
    assert _apply_raw(state, action, side, price, size, oid) != 0


def test_books_do_not_share_state() -> None:
    a, b = _Book(), _Book()
    a.add(BID, 100, 10, 1)
    assert b.book.l1() == (0, 0, 0, 0)
    b.add(BID, 100, 20, 1)
    assert a.book.l1() == (100, 0, 10, 0)


def test_top_n_zero_and_more_levels_than_exist() -> None:
    b = _Book(99, 101)
    b.add(BID, 99, 10, 1)
    assert b.book.top_n(0).shape == (0, 4)
    top = b.book.top_n(10)
    assert top[0].tolist() == [99, 10, 0, 0]
    assert not top[1:].any()


# ------------------------------------------------------------------ price range and capacity


@pytest.mark.parametrize("side", [BID, ASK])
@pytest.mark.parametrize("price", [90, 110])
def test_range_bounds_are_inclusive(side: int, price: int) -> None:
    b = _Book(90, 110)
    b.add(side, price, 10, 1)
    assert b.orders(side, price) == [(1, 10)]
    b(Action.CANCEL_FULL, side, price, 10, 1)
    assert b.book.l1() == (0, 0, 0, 0)


@pytest.mark.parametrize("side", [BID, ASK])
@pytest.mark.parametrize("price", [89, 111, -1, 10**9])
def test_add_outside_price_range_raises(side: int, price: int) -> None:
    _Book(90, 110).raises(Action.ADD, side, price, 10, 1)


@pytest.mark.parametrize(("side", "price"), [(BID, 89), (ASK, 111)])
def test_modify_outside_price_range_raises(side: int, price: int) -> None:
    b = _Book(90, 110)
    b.add(side, 100, 10, 1)
    b.raises(Action.MODIFY, side, price, 10, 1)


@pytest.mark.parametrize("price", [89, 111])
def test_reading_outside_price_range_finds_nothing(price: int) -> None:
    b = _Book(90, 110)
    b.add(BID, 110, 10, 1)
    b.add(BID, 90, 10, 2)
    assert b.orders(BID, price) == []
    assert b.depth(BID, price) == 0


def test_exceeding_max_orders_raises() -> None:
    b = _Book(max_orders=2)
    b.add(BID, 100, 10, 1)
    b.add(ASK, 101, 10, -1)
    b.raises(Action.ADD, BID, 99, 10, 3)


@pytest.mark.parametrize("action", [Action.CANCEL_FULL, Action.EXEC_VISIBLE])
def test_slots_of_removed_orders_are_reused(action: Action) -> None:
    b = _Book(max_orders=2)
    b.add(BID, 100, 5, -1)
    for oid in range(1, 51):
        b.add(BID, 100, 10, oid)
        assert b.orders(BID, 100) == [(-1, 5), (oid, 10)]
        b(action, BID, 100, 10, oid)
    assert b.orders(BID, 100) == [(-1, 5)]


def test_clear_frees_all_capacity() -> None:
    b = _Book(max_orders=3)
    for round_ in range(5):
        for k in range(3):
            b.add(BID, 100 - k, 10, 10 * round_ + k + 1)
        b(Action.CLEAR, 0, 0, 0, 0)
    assert b.book.l1() == (0, 0, 0, 0)


def test_modify_at_full_capacity_needs_no_free_slot() -> None:
    b = _Book(max_orders=2)
    b.add(BID, 100, 10, 1)
    b.add(BID, 100, 10, 2)
    b(Action.MODIFY, BID, 100, 20, 1)  # loses priority
    b(Action.MODIFY, BID, 99, 20, 2)  # new price
    assert b.orders(BID, 100) == [(1, 20)]
    assert b.orders(BID, 99) == [(2, 20)]


# ------------------------------------------------------------------ best-price tracking


@pytest.mark.parametrize(("side", "best", "far"), [(BID, 149, 51), (ASK, 51, 149)])
def test_best_moves_across_a_wide_gap(side: int, best: int, far: int) -> None:
    b = _Book()
    b.add(side, far, 10, 1)
    b.add(side, best, 20, 2)
    expected = (best, 0, 20, 0) if side == BID else (0, best, 0, 20)
    assert b.book.l1() == expected
    b(Action.CANCEL_FULL, side, best, 20, 2)
    assert b.book.l1() == ((far, 0, 10, 0) if side == BID else (0, far, 0, 10))


def test_sides_can_trade_places_across_the_range() -> None:
    b = _Book()
    b.add(BID, 140, 10, 1)
    b(Action.CANCEL_FULL, BID, 140, 10, 1)
    b.add(ASK, 60, 10, 2)
    b.add(BID, 59, 10, 3)
    assert b.book.l1() == (59, 60, 10, 10)


# ------------------------------------------------------------------ order IDs


@pytest.mark.parametrize("oid", [2**62, 2**31 + 7, -(2**40)])
def test_large_order_ids(oid: int) -> None:
    b = _Book()
    b.add(BID, 100, 10, oid)
    b(Action.CANCEL_PARTIAL, BID, 100, 4, oid)
    assert b.orders(BID, 100) == [(oid, 6)]


@pytest.mark.parametrize("action", [Action.CANCEL_PARTIAL, Action.EXEC_VISIBLE])
def test_order_is_located_by_id_not_by_record_side_or_price(action: Action) -> None:
    b = _Book()
    b.add(BID, 100, 10, 1)
    b.add(ASK, 101, 10, 2)
    b(action, ASK, 101, 4, 1)
    assert b.orders(BID, 100) == [(1, 6)]
    assert b.orders(ASK, 101) == [(2, 10)]


def test_modify_keeps_the_resting_side_whatever_the_record_says() -> None:
    b = _Book()
    b.add(BID, 100, 10, 1)
    b(Action.MODIFY, ASK, 99, 10, 1)
    assert b.orders(BID, 99) == [(1, 10)]
    assert b.orders(ASK, 99) == []


@pytest.mark.parametrize(("new_size", "front"), [(4, False), (10, False), (11, True)])
def test_modify_of_an_aggregate(new_size: int, front: bool) -> None:
    """Keeps its place unless the size grows; a re-queued aggregate goes to the front."""
    b = _Book()
    b.add(BID, 100, 10, -1)
    b.add(BID, 100, 20, -2)  # ahead of -1
    b(Action.MODIFY, BID, 100, new_size, -1)
    expected = [(-1, new_size), (-2, 20)] if front else [(-2, 20), (-1, new_size)]
    assert b.orders(BID, 100) == expected


# ------------------------------------------------------------------ several aggregates at a price


def test_several_live_aggregates_at_one_price() -> None:
    b = _Book()
    b.add(BID, 100, 10, 1)
    b.add(BID, 100, 100, -1)
    b.add(BID, 100, 200, -2)
    b.add(BID, 100, 20, 2)
    b.add(BID, 100, 300, -3)
    assert b.orders(BID, 100) == [(-3, 300), (-2, 200), (-1, 100), (1, 10), (2, 20)]
    assert b.book.l1() == (100, 0, 630, 0)

    b(Action.EXEC_VISIBLE, BID, 100, 50, -2)  # the middle one, in place
    assert b.orders(BID, 100) == [(-3, 300), (-2, 150), (-1, 100), (1, 10), (2, 20)]
    b(Action.CANCEL_FULL, BID, 100, 150, -2)  # exhausts it
    assert b.orders(BID, 100) == [(-3, 300), (-1, 100), (1, 10), (2, 20)]
    b(Action.CANCEL_FULL, BID, 100, 30, -1)  # partial "full" cancel of an aggregate
    assert b.orders(BID, 100) == [(-3, 300), (-1, 70), (1, 10), (2, 20)]

    b.raises(Action.CANCEL_PARTIAL, BID, 100, 71, -1)  # debited per ID, not per level


def test_exhausted_aggregate_id_can_be_added_again_at_the_front() -> None:
    b = _Book()
    b.add(ASK, 101, 100, -1)
    b.add(ASK, 101, 200, -2)
    b(Action.EXEC_VISIBLE, ASK, 101, 100, -1)
    b.add(ASK, 101, 30, -1)
    assert b.orders(ASK, 101) == [(-1, 30), (-2, 200)]


# ------------------------------------------------------------------ seq and depth_ahead


@pytest.mark.parametrize("side", [BID, ASK])
def test_depth_ahead_of_each_order(side: int) -> None:
    b = _Book()
    b.add(side, 100, 10, 7)
    b.add(side, 100, 20, 3)
    b.add(side, 100, 30, 5)
    b.add(side, 100, 500, -1)
    b.add(side, 100, 600, -2)
    queue = [-2, -1, 7, 3, 5]
    seqs = [b.book.seq_of(oid) for oid in queue]
    assert all(a < c for a, c in zip(seqs, seqs[1:], strict=False))
    assert [b.ahead(side, 100, oid) for oid in queue] == [0, 600, 1100, 1110, 1130]
    assert b.depth(side, 100) == 1160


def test_depth_ahead_of_empty_level_or_other_side_is_zero() -> None:
    b = _Book()
    assert b.depth(BID, 100) == 0
    b.add(BID, 100, 10, 1)
    assert b.depth(BID, 99) == 0
    assert b.depth(ASK, 100) == 0


def test_size_decrease_keeps_seq_and_reduces_depth_behind() -> None:
    b = _Book()
    for oid, size in ((1, 10), (2, 20), (3, 30)):
        b.add(BID, 100, size, oid)
    before = [b.book.seq_of(oid) for oid in (1, 2, 3)]
    b(Action.MODIFY, BID, 100, 4, 1)
    b(Action.CANCEL_PARTIAL, BID, 100, 5, 2)
    assert [b.book.seq_of(oid) for oid in (1, 2, 3)] == before
    assert b.ahead(BID, 100, 3) == 4 + 15


def test_seq_mark_stays_valid_after_its_order_is_removed() -> None:
    """A bot remembers a seq: later joiners are behind it, cancels ahead of it still count."""
    b = _Book()
    b.add(BID, 100, 10, 1)
    b.add(BID, 100, 20, 2)
    mark = b.book.seq_of(2)
    b(Action.CANCEL_FULL, BID, 100, 20, 2)
    b.add(BID, 100, 40, 3)
    assert b.book.seq_of(3) > mark
    assert int(engine_book.depth_ahead(b.book.state, BID, 100, mark)) == 10
    b(Action.CANCEL_FULL, BID, 100, 10, 1)
    assert int(engine_book.depth_ahead(b.book.state, BID, 100, mark)) == 0


@pytest.mark.parametrize(("price", "size"), [(100, 11), (99, 10)])
def test_priority_losing_modify_gets_a_new_back_seq(price: int, size: int) -> None:
    b = _Book()
    b.add(BID, price, 7, 9)
    b.add(BID, 100, 10, 1)
    b.add(BID, 100, 20, 2)
    old, last = b.book.seq_of(1), b.book.seq_of(2 if price == 100 else 9)
    b(Action.MODIFY, BID, price, size, 1)
    assert b.book.seq_of(1) > max(old, last)
    assert b.ahead(BID, price, 1) == (27 if price == 100 else 7)


def test_seq_of_unknown_or_removed_order_raises_key_error() -> None:
    b = _Book()
    with pytest.raises(KeyError):
        b.book.seq_of(1)
    b.add(BID, 100, 10, 1)
    b(Action.CANCEL_FULL, BID, 100, 10, 1)
    with pytest.raises(KeyError):
        b.book.seq_of(1)
    b.add(BID, 100, 10, 2)
    b(Action.CLEAR, 0, 0, 0, 0)
    with pytest.raises(KeyError):
        b.book.seq_of(2)
