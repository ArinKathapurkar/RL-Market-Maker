"""Differential tests: the numba book against `ReferenceBook`, event by event (T10).

The `NumbaBook` wrapper API is described in `tests/unit/test_book.py`.
"""

from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from engine import book as engine_book
from engine.reference import ReferenceBook
from rlmm.data.lobster import load_lobster_day
from rlmm.data.schema import ASK, BID, Action, empty_events
from rlmm.errors import InvariantError

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic"
LO, HI = 80, 120
MAX_ORDERS = 256
BACK = 2**62
N_LEVELS = HI - LO + 1

settings.register_profile(
    "book_differential", max_examples=1000, deadline=None, derandomize=True, database=None
)
SEEDED = settings.get_profile("book_differential")

_KINDS = (
    ["add"] * 6
    + ["add_agg"] * 3
    + ["partial", "full", "exec"] * 2
    + ["shrink", "grow", "reprice"] * 2
    + ["hidden", "halt", "clear"]
)

# kind, side, price, size, order pick
_Op = tuple[str, int, int, int, int]


def _ops(lo: int, hi: int, min_size: int, max_size: int) -> st.SearchStrategy[list[_Op]]:
    return st.lists(
        st.tuples(
            st.sampled_from(_KINDS),
            st.sampled_from([BID, ASK]),
            st.integers(lo, hi),
            st.integers(1, 100),
            st.integers(0, 10_000),
        ),
        min_size=min_size,
        max_size=max_size,
    )


def _event(action: Action, side: int, price: int, size: int, oid: int) -> np.void:
    ev = empty_events(1)
    ev["ts_ns"] = 1
    ev["side"] = side
    ev["price_ticks"] = price
    ev["size"] = size
    ev["order_id"] = oid
    ev["action"] = action
    return ev[0]


def _uncrossed(ref: ReferenceBook, side: int, price: int) -> int:
    """`price`, pulled back so that it neither locks nor crosses the other side."""
    bid, ask, bid_size, ask_size = ref.l1()
    if side == BID and ask_size:
        return min(price, ask - 1)
    if side == ASK and bid_size:
        return max(price, bid + 1)
    return price


def _assert_level_equal(
    ref: ReferenceBook, book: engine_book.NumbaBook, side: int, price: int
) -> None:
    """Same FIFO, ascending seqs, and `depth_ahead` equal to the sizes in front."""
    queue = ref.level_orders(side, price)
    assert book.level_orders(side, price) == queue
    ahead, last_seq = 0, None
    for oid, size in queue:
        seq = book.seq_of(oid)
        assert last_seq is None or seq > last_seq
        assert int(engine_book.depth_ahead(book.state, side, price, seq)) == ahead
        ahead, last_seq = ahead + size, seq
    assert int(engine_book.depth_ahead(book.state, side, price, BACK)) == ahead


class _ValidStream:
    """Turns ops into events that are valid against the reference book's current state.

    An op that needs a resting order becomes an ADD when there is none, so every op yields
    exactly one event.
    """

    def __init__(self, ref: ReferenceBook) -> None:
        self.ref = ref
        self.live: dict[int, tuple[int, int]] = {}  # order ID -> (side, price)
        self.next_id = 1

    def event(self, op: _Op) -> tuple[np.void, set[tuple[int, int]]]:
        """The next event and the (side, price) levels it touches."""
        kind, side, price, size, pick = op
        ref, live = self.ref, self.live
        touched: set[tuple[int, int]] = set()
        if kind == "hidden":
            return _event(Action.EXEC_HIDDEN, side, price, size, 0), touched
        if kind == "halt":
            return _event(Action.HALT, 0, 0, 0, 0), touched
        if kind == "clear":
            touched.update(live.values())
            live.clear()
            return _event(Action.CLEAR, 0, 0, 0, 0), touched
        if kind in ("add", "add_agg") or not live:
            oid = -self.next_id if kind == "add_agg" else self.next_id
            self.next_id += 1
            price = _uncrossed(ref, side, price)
            assert LO <= price <= HI
            live[oid] = (side, price)
            touched.add((side, price))
            return _event(Action.ADD, side, price, size, oid), touched

        oid = sorted(live)[pick % len(live)]
        side, old_price = live[oid]
        old = dict(ref.level_orders(side, old_price))[oid]
        touched.add((side, old_price))
        if kind in ("shrink", "grow", "reprice"):
            new_price, new_size = old_price, size
            if kind == "shrink":
                new_size = 1 + size % old  # includes an unchanged size
            elif kind == "grow":
                new_size = old + size
            else:
                new_price = _uncrossed(ref, side, price)
                assert LO <= new_price <= HI
            live[oid] = (side, new_price)
            touched.add((side, new_price))
            return _event(Action.MODIFY, side, new_price, new_size, oid), touched
        if kind == "full":
            # a known order's full cancel takes all it has; an aggregate's only a part
            action = Action.CANCEL_FULL
            amount = old if oid > 0 else 1 + size % old
        else:
            action = Action.CANCEL_PARTIAL if kind == "partial" else Action.EXEC_VISIBLE
            amount = 1 + size % old
        if amount == old:
            del live[oid]
        return _event(action, side, old_price, amount, oid), touched


def _apply_both(ref: ReferenceBook, book: engine_book.NumbaBook, ev: np.void, idx: int) -> None:
    ref.apply(ev, idx)
    book.apply(ev, idx)
    np.testing.assert_array_equal(book.top_n(N_LEVELS), ref.top_n(N_LEVELS), f"event {idx}")
    assert book.l1() == ref.l1()


@settings(SEEDED)
@given(ops=_ops(LO + 2, HI - 2, 40, 80))
def test_random_valid_streams_match_reference(ops: list[_Op]) -> None:
    ref, book = ReferenceBook(), engine_book.NumbaBook(LO, HI, MAX_ORDERS)
    stream = _ValidStream(ref)
    for idx, op in enumerate(ops):
        ev, touched = stream.event(op)
        _apply_both(ref, book, ev, idx)
        for side, price in touched:
            _assert_level_equal(ref, book, side, price)


# action, side, price, size (None: exactly what the picked order has left), ID choice
_RawEvent = tuple[int, int, int, int | None, int]

_RAW = st.lists(
    st.tuples(
        st.sampled_from([*(int(a) for a in Action if a != Action.CLEAR), len(Action)]),
        st.sampled_from([BID, BID, ASK, ASK, 0]),
        st.integers(LO, HI),
        st.one_of(st.none(), st.integers(-1, 150)),
        st.integers(0, 10_000),
    ),
    max_size=8,
)

_FAULTS = (
    "duplicate_add",
    "zero_size",
    "bad_side",
    "crossing_add",
    "missing_id",
    "negative_depth",
    "full_mismatch",
    "unknown_action",
)


def _raw_event(record: _RawEvent, stream: _ValidStream, ids: list[int]) -> np.void:
    """An event that may or may not be valid, mostly aimed at orders the stream has added."""
    action, side, price, size, pick = record
    oid = ids[pick % len(ids)] if pick % 4 else pick % 13 - 6
    where = stream.live.get(oid)
    if size is None:
        size = dict(stream.ref.level_orders(*where)).get(oid, 1) if where else 1
    ev = _event(Action.ADD, side, price, size, oid)
    ev["action"] = action
    return ev


def _fault_event(fault: str, stream: _ValidStream, pick: int) -> np.void:
    """An event that the populated book must reject."""
    ref = stream.ref
    bid, ask, bid_size, ask_size = ref.l1()
    if not stream.live:
        return _event(Action.CANCEL_PARTIAL, BID, LO, 1, 10**6)
    oid = sorted(stream.live)[pick % len(stream.live)]
    side, price = stream.live.get(oid, (BID, LO))
    left = dict(ref.level_orders(side, price)).get(oid, 1)
    if fault == "duplicate_add":
        return _event(Action.ADD, side, price, 1, oid)
    if fault == "zero_size":
        return _event(Action.CANCEL_PARTIAL, side, price, 0, oid)
    if fault == "bad_side":
        return _event(Action.ADD, 0, price, 1, 10**6)
    if fault == "crossing_add" and bid_size:
        return _event(Action.ADD, ASK, bid, 1, 10**6)
    if fault == "crossing_add" and ask_size:
        return _event(Action.ADD, BID, ask, 1, 10**6)
    if fault == "negative_depth":
        return _event(Action.EXEC_VISIBLE, side, price, left + 1, oid)
    if fault == "full_mismatch" and oid > 0 and left > 1:
        return _event(Action.CANCEL_FULL, side, price, left - 1, oid)
    if fault == "unknown_action":
        ev = _event(Action.ADD, side, price, 1, oid)
        ev["action"] = len(Action)
        return ev
    return _event(Action.CANCEL_PARTIAL, side, price, 1, 10**6)  # missing ID


@settings(SEEDED)
@given(
    prefix=_ops(LO + 2, HI - 2, 30, 60),
    tail=_RAW,
    fault=st.sampled_from(_FAULTS),
    pick=st.integers(0, 10_000),
)
def test_arbitrary_streams_fail_at_the_same_event(
    prefix: list[_Op], tail: list[_RawEvent], fault: str, pick: int
) -> None:
    """From a populated book, both accept or reject each event alike, up to the first rejection."""
    ref, book = ReferenceBook(), engine_book.NumbaBook(LO, HI, MAX_ORDERS)
    # a CLEAR would empty the book just before the faults
    stream = _ValidStream(ref)
    ops = [("add", *op[1:]) if op[0] == "clear" else op for op in prefix]
    for idx, op in enumerate(ops):
        _apply_both(ref, book, stream.event(op)[0], idx)
    idx = len(ops)
    assert idx >= 30
    ids = list(range(1, stream.next_id)) + list(range(-stream.next_id + 1, 0))

    for record in [*tail, None]:  # None: finish with an event that is certainly invalid
        if record is None:
            ev = _fault_event(fault, stream, pick)
        else:
            ev = _raw_event(record, stream, ids)
        errors: list[InvariantError | None] = []
        for target in (ref, book):
            try:
                target.apply(ev, idx)
                errors.append(None)
            except InvariantError as exc:
                errors.append(exc)
        ref_error, book_error = errors
        assert (ref_error is None) == (book_error is None), (idx, ev, ref_error, book_error)
        if book_error is not None:
            assert book_error.event_idx == idx
            return
        assert record is not None, ("the fault event was accepted", fault, ev)
        np.testing.assert_array_equal(book.top_n(N_LEVELS), ref.top_n(N_LEVELS), f"event {idx}")
        # keep the tracked orders in step with whatever the accepted event did
        oid = int(ev["order_id"])
        for where in [(s, p) for s in (BID, ASK) for p in range(LO, HI + 1)]:
            if any(o == oid for o, _ in ref.level_orders(*where)):
                stream.live[oid] = where
                break
        else:
            stream.live.pop(oid, None)
        idx += 1


# ------------------------------------------------------------------ churn at small capacities

_CHURN_LEVELS = [(BID, p) for p in range(96, 101)] + [(ASK, p) for p in range(101, 106)]


class _Churn:
    """Both books, kept near capacity so that slots and hash-table positions are reused."""

    def __init__(self, max_orders: int, seed: int) -> None:
        self.max_orders = max_orders
        self.rng = np.random.default_rng(seed)
        self.ref = ReferenceBook()
        self.book = engine_book.NumbaBook(96, 105, max_orders)
        self.live: dict[int, tuple[int, int, int]] = {}  # order ID -> (side, price, size)
        self.removed: list[int] = []
        self.idx = 0

    def _int(self, lo: int, hi: int) -> int:
        return int(self.rng.integers(lo, hi))

    def apply(self, action: Action, side: int, price: int, size: int, oid: int) -> None:
        ev = _event(action, side, price, size, oid)
        self.ref.apply(ev, self.idx)
        self.book.apply(ev, self.idx)  # a capacity error here means slots leaked
        where = f"event {self.idx}"
        self.idx += 1
        assert self.book.l1() == self.ref.l1(), where
        np.testing.assert_array_equal(self.book.top_n(5), self.ref.top_n(5), where)
        for level in _CHURN_LEVELS:
            assert self.book.level_orders(*level) == self.ref.level_orders(*level), where
        for live_oid in self.live:
            self.book.seq_of(live_oid)  # KeyError: the ID can no longer be found
        for gone in self.removed[-3:]:
            if gone not in self.live:
                with pytest.raises(KeyError):
                    self.book.seq_of(gone)

    def add(self) -> None:
        # sometimes re-use a removed ID; otherwise draw one from a wide or a narrow space
        if self.removed and self.rng.random() < 0.25:
            oid = self.removed[self._int(0, len(self.removed))]
        else:
            span = 40 * self.max_orders if self.rng.random() < 0.5 else 2**62
            oid = self._int(1, span) * (1 if self.rng.random() < 0.8 else -1)
        if oid in self.live:
            return
        side, price = _CHURN_LEVELS[self._int(0, len(_CHURN_LEVELS))]
        size = self._int(1, 100)
        self.live[oid] = (side, price, size)
        self.apply(Action.ADD, side, price, size, oid)

    def remove(self, oid: int) -> None:
        side, price, size = self.live.pop(oid)
        self.removed.append(oid)
        action = Action.CANCEL_FULL if self.rng.random() < 0.5 else Action.EXEC_VISIBLE
        self.apply(action, side, price, size, oid)

    def pick(self) -> int:
        ids = list(self.live)
        return ids[self._int(0, len(ids))]

    def step(self) -> None:
        r = self.rng.random()
        if len(self.live) < self.max_orders and (not self.live or r < 0.6):
            self.add()
            return
        oid = self.pick()
        side, price, size = self.live[oid]
        kind = self.rng.random()
        if kind < 0.6:
            self.remove(oid)
        elif kind < 0.75 and size > 1:
            take = self._int(1, size)
            self.live[oid] = (side, price, size - take)
            self.apply(Action.CANCEL_PARTIAL, side, price, take, oid)
        else:
            new_price = price
            if self.rng.random() < 0.5:
                new_price = self._int(96, 101) if side == BID else self._int(101, 106)
            new_size = self._int(1, 100)
            self.live[oid] = (side, new_price, new_size)
            self.apply(Action.MODIFY, side, new_price, new_size, oid)

    def drain_and_refill(self) -> None:
        """Fill to capacity, cancel everything in random order, then fill to capacity again."""
        while len(self.live) < self.max_orders:
            self.add()
        while self.live:
            self.remove(self.pick())
        while len(self.live) < self.max_orders:
            self.add()


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("max_orders", [1, 2, 3, 4, 7, 32, 200])
def test_churn_at_small_capacity_matches_reference(max_orders: int, seed: int) -> None:
    churn = _Churn(max_orders, seed)
    steps = 0
    while churn.idx < 2_000:
        churn.step()
        steps += 1
        if steps % 500 == 250:
            churn.drain_and_refill()
        if steps % 900 == 0:
            churn.live.clear()
            churn.apply(Action.CLEAR, 0, 0, 0, 0)
    churn.drain_and_refill()
    assert len(churn.live) == max_orders


def test_synthetic_fixture_matches_reference_after_every_event() -> None:
    day = load_lobster_day(
        FIXTURE_DIR / "SYNTH_2012-06-21_34200_57600_message_10.csv",
        FIXTURE_DIR / "SYNTH_2012-06-21_34200_57600_orderbook_10.csv",
        trading_date=date(2012, 6, 21),
        tick_size=Decimal("0.01"),
        levels=10,
    )
    events = day.events
    # HALT rows carry a status code in place of a price
    priced = events[~np.isin(events["action"], [Action.HALT, Action.CLEAR])]
    lo, hi = int(priced["price_ticks"].min()), int(priced["price_ticks"].max())
    max_orders = int(np.sum(events["action"] == Action.ADD))
    assert len(events) > 3_000 and np.any(events["order_id"] < 0)

    ref, book = ReferenceBook(), engine_book.NumbaBook(lo, hi, max_orders)
    for i in range(len(events)):
        ev = events[i]
        ref.apply(ev, i)
        book.apply(ev, i)
        np.testing.assert_array_equal(book.top_n(10), ref.top_n(10), f"event {i}")
        if ev["action"] not in (Action.HALT, Action.EXEC_HIDDEN):
            _assert_level_equal(ref, book, int(ev["side"]), int(ev["price_ticks"]))

    for side in (BID, ASK):
        for price in range(lo, hi + 1):
            assert book.level_orders(side, price) == ref.level_orders(side, price)
