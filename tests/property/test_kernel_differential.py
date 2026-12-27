"""Differential tests: `engine.match.NumbaKernel` against `ReferenceKernel` (T12).

API fixed here, on top of PLAN.md's interface:

    class NumbaKernel(Kernel):                       # engine/match.py
        def __init__(self, params: KernelParams, price_lo: int, price_hi: int, max_orders: int)

* The four `Kernel` methods behave exactly as `ReferenceKernel`'s: `run` returns
  (next event idx, fills of this call only, in FILL_DTYPE), `bot_orders` returns ORDER_DTYPE in
  arrival order, ops later than `until_ts` are retained, and state carries across calls.
* `price_lo`, `price_hi` and `max_orders` bound the SHADOW book (as `engine.book.NumbaBook`).
  Bot quotes may sit at any price and do not count toward `max_orders`.
* Bot IDs are in range(params.n_bots).
* "Same InvariantError" means: same exception type, `event_idx` and `state["reason"]`. The other
  keys of `state` are free.
* The fixed-width arithmetic of c*x**n must be exact up to a level depth of 3e9 shares (the
  overflow-safe form of the T11 ruling R4b). Nothing above that is tested.

The T11 scenario tests (tests/unit/test_ref_*.py) are also re-run here against `NumbaKernel`.
"""

import inspect
from collections import Counter
from collections.abc import Iterator
from datetime import date
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from numba.core.dispatcher import Dispatcher

from engine import match as engine_match
from engine._aggressor import assign_aggressor_groups
from engine._types import (
    FILL_DTYPE,
    OP_CANCEL,
    OP_DTYPE,
    OP_NEW,
    OP_TAKE,
    ORDER_DTYPE,
    Q_BACK,
    Q_FRONT,
    Q_PROB,
    SRC_LOBSTER,
    SRC_MBO,
    SRC_MBP10,
    Kernel,
    KernelParams,
)
from engine.match import NumbaKernel
from engine.reference import ReferenceBook, ReferenceKernel
from rlmm.data.lobster import load_lobster_day
from rlmm.data.schema import ASK, BID, Action, empty_events
from rlmm.errors import InvariantError
from tests.unit import test_ref_ops, test_ref_queue, test_ref_sweep
from tests.unit.test_ref_sweep import Tape, filled, px

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic"
LO, HI = 80, 125
MAX_ORDERS = 1024
NO_OPS = np.zeros(0, dtype=OP_DTYPE)

COMBOS = [
    (source, queue_model, id_aware)
    for source in (SRC_LOBSTER, SRC_MBO, SRC_MBP10)
    for queue_model in (Q_FRONT, Q_BACK, Q_PROB)
    for id_aware in (True, False)
]
COMBO_IDS = [
    f"{('lobster', 'mbo', 'mbp10')[s]}-{('front', 'back', 'prob')[q]}-{'id' if a else 'l2'}"
    for s, q, a in COMBOS
]


# ------------------------------------------------------------------ comparison


def _assert_same_state(ref: ReferenceKernel, fast: NumbaKernel, where: str) -> None:
    ref_orders, fast_orders = ref.bot_orders(), fast.bot_orders()
    assert fast_orders.dtype == ORDER_DTYPE, where
    assert fast_orders.tolist() == ref_orders.tolist(), f"bot_orders differ: {where}"
    assert tuple(fast.l1()) == ref.l1(), f"l1 differs: {where}"
    np.testing.assert_array_equal(fast.top_n(50), ref.top_n(50), f"top_n differs: {where}")


def _orders(kernel: Kernel) -> dict[int, Any]:
    """Active bot orders keyed by order_ref (test_ref_sweep.orders, for any Kernel)."""
    out = kernel.bot_orders()
    refs = [int(r) for r in out["order_ref"]]
    assert len(refs) == len(set(refs)), "an order is listed twice"
    return {int(o["order_ref"]): o for o in out}


def _ahead(kernel: Kernel, ref: int = 1) -> int:
    return int(_orders(kernel)[ref]["volume_ahead"])


def _run_both(
    ref: ReferenceKernel,
    fast: NumbaKernel,
    events: np.ndarray,
    start: int,
    until_ts: int,
    ops: np.ndarray,
) -> tuple[int, np.ndarray]:
    ref_idx, ref_fills = ref.run(events, start, until_ts, ops)
    fast_idx, fast_fills = fast.run(events, start, until_ts, ops)
    where = f"run(start={start}, until_ts={until_ts})"
    assert fast_idx == ref_idx, where
    assert fast_fills.dtype == FILL_DTYPE, where
    assert fast_fills.tolist() == ref_fills.tolist(), f"fills differ: {where}"
    _assert_same_state(ref, fast, where)
    return ref_idx, ref_fills


# ------------------------------------------------------------------ random streams

_KINDS = (
    ["add"] * 6
    + ["add_agg"] * 2
    + ["cancel"] * 3
    + ["cancel_at_bot"] * 5
    + ["modify"] * 3
    + ["sweep"] * 5
    + ["exec_one"]
    + ["hidden"] * 2
    + ["halt", "clear"]
    + ["bot_new"] * 9
    + ["bot_cancel"] * 2
    + ["bot_take"] * 2
)

# how far a new shadow order is from the initial best (negative: behind it)
_SHADOW_K = (0, 0, 0, 0, -1, -1, -2, -3, 1, 2, 4)
# how far a bot quote is from the current shadow best; +-100 is outside the book's price range
_BOT_K = (0, 0, 0, 0, 0, 1, 1, 2, 5, -1, -2, 100, -100)
_BOT_SIZE = (1, 40, 100, 100, 100, 300)
_DT = (0, 0, 1, 1, 1_000)


class _Bits:
    """Deals independent small choices out of one large integer."""

    def __init__(self, value: int) -> None:
        self.value = value

    def below(self, n: int) -> int:
        self.value, out = divmod(self.value, n)
        return out

    def pick(self, items: Any) -> Any:
        return items[self.below(len(items))]


class _Stream:
    """Builds events and ops step by step, and runs both kernels at random points.

    Every event is valid against a private shadow book, and no op opens a second order on a side,
    so neither kernel may raise.
    """

    def __init__(self, params: KernelParams, scale: int, stats: Counter[str] | None = None):
        self.ref = ReferenceKernel(params)
        self.fast = NumbaKernel(params, LO, HI, MAX_ORDERS)
        self.n_bots = params.n_bots
        self.scale = scale
        self.stats = stats
        self.book = ReferenceBook()
        self.events = empty_events(4096)
        self.n = 0
        self.idx = 0
        self.now = 1_000
        self.next_oid = 1
        self.groups = 0
        self.next_ref = 1
        self.ops: list[tuple[int, int, int, int, int, int, int]] = []  # not yet passed to run
        self.live: dict[tuple[int, int], int] = {}  # (bot, side) -> ref that may be resting
        self.delayed: dict[tuple[int, int], tuple[int, int]] = {}  # -> (activation ts, ref)

    # ------------------------------------------------------------- events

    def _emit(
        self, action: Action, side: int, price: int, size: int, oid: int, group: int = -1
    ) -> None:
        ev = self.events[self.n : self.n + 1]
        ev["ts_ns"] = self.now
        ev["side"] = side
        ev["price_ticks"] = price
        ev["size"] = size
        ev["order_id"] = oid
        ev["action"] = action
        ev["agg_group"] = group
        self.book.apply(self.events[self.n], self.n)
        self.n += 1

    def _uncrossed(self, side: int, price: int) -> int:
        bid, ask, bid_size, ask_size = self.book.l1()
        if side == BID and ask_size:
            return min(price, ask - 1)
        if side == ASK and bid_size:
            return max(price, bid + 1)
        return price

    def _best(self, side: int) -> int:
        prices = self.book.prices(side)
        return side * max(side * p for p in prices) if prices else px(side, 0)

    def _shadow_orders(self, side: int) -> list[tuple[int, int, int]]:
        """[(price, oid, size)], best price first, FIFO within a price."""
        out = []
        for price in sorted(self.book.prices(side), key=lambda p: side * p, reverse=True):
            out += [(price, oid, size) for oid, size in self.book.level_orders(side, price)]
        return out

    def _size(self, bits: _Bits) -> int:
        return (1 + bits.below(100)) * self.scale

    def _add(self, side: int, price: int, size: int, *, aggregate: bool = False) -> None:
        oid = -self.next_oid if aggregate else self.next_oid
        self.next_oid += 1
        self._emit(Action.ADD, side, self._uncrossed(side, price), size, oid)

    def _reduce(self, side: int, price: int, oid: int, size: int, bits: _Bits) -> None:
        amount = size if bits.below(3) == 0 else 1 + bits.below(size)
        if amount == size:
            action = Action.CANCEL_FULL
        elif oid < 0 and bits.below(2):
            action = Action.CANCEL_FULL  # part of an aggregate
        else:
            action = Action.CANCEL_PARTIAL
        self._emit(action, side, price, amount, oid)

    def _sweep(self, side: int, bits: _Bits) -> None:
        group = self.groups
        self.groups += 1
        left = (1 + bits.below(300)) * self.scale
        resync_after = bits.below(4)  # leg after which a synthetic resync row may appear
        for leg in range(6):
            resting = self._shadow_orders(side)
            if not resting or left <= 0:
                break
            price, oid, size = resting[0]
            take = min(left, size)
            left -= take
            self._emit(Action.EXEC_VISIBLE, side, price, take, oid, group)
            if leg == resync_after and left > 0:
                k = bits.pick(_SHADOW_K)
                self._add(side, px(side, k), self._size(bits), aggregate=True)

    def _cancel_at_bot(self, side: int, bits: _Bits) -> None:
        targets = [
            (int(o["side"]), int(o["price_ticks"]))
            for o in self.ref.bot_orders()
            if self.book.level_orders(int(o["side"]), int(o["price_ticks"]))
        ]
        if not targets:
            self._add(side, px(side, 0), self._size(bits))
            return
        s, price = bits.pick(targets)
        oid, size = bits.pick(self.book.level_orders(s, price))
        self._reduce(s, price, oid, size, bits)

    def _event(self, kind: str, bits: _Bits) -> None:
        side = bits.pick((BID, ASK))
        resting = self._shadow_orders(side)
        if kind == "halt":
            self._emit(Action.HALT, BID, 0, 0, 0)
        elif kind == "clear":
            self._emit(Action.CLEAR, BID, 0, 0, 0)
        elif kind == "hidden":
            group = self.groups
            self.groups += 1
            price = self._best(side) + side * (bits.below(4) - 1)
            for _ in range(1 + bits.below(2)):
                self._emit(Action.EXEC_HIDDEN, side, price, self._size(bits), 0, group)
        elif kind == "add" or kind == "add_agg" or not resting:
            price = px(side, bits.pick(_SHADOW_K))
            self._add(side, price, self._size(bits), aggregate=kind == "add_agg")
        elif kind == "cancel":
            price, oid, size = bits.pick(resting)
            self._reduce(side, price, oid, size, bits)
        elif kind == "cancel_at_bot":
            self._cancel_at_bot(side, bits)
        elif kind == "modify":
            price, oid, size = bits.pick(resting)
            how = bits.below(3)
            if how == 0:  # size down or unchanged: keeps priority
                self._emit(Action.MODIFY, side, price, 1 + bits.below(size), oid)
            elif how == 1:
                self._emit(Action.MODIFY, side, price, size + self._size(bits), oid)
            else:
                new_price = self._uncrossed(side, px(side, bits.pick(_SHADOW_K)))
                self._emit(Action.MODIFY, side, new_price, self._size(bits), oid)
        elif kind == "sweep":
            self._sweep(side, bits)
        else:  # exec_one: any resting order, not only the front one (LOBSTER allows it)
            price, oid, size = bits.pick(resting)
            group = self.groups
            self.groups += 1
            self._emit(Action.EXEC_VISIBLE, side, price, 1 + bits.below(size), oid, group)

    # ------------------------------------------------------------- ops

    def _op(self, kind: str, bits: _Bits) -> None:
        bot = bits.below(self.n_bots)
        side = bits.pick((BID, ASK))
        key = (bot, side)
        if kind == "bot_take":
            # several takes at one time share the best-level depth
            for _ in range(1 + bits.below(3)):
                size = bits.pick(_BOT_SIZE) * self.scale
                self.ops.append((self.now, bot, side, OP_TAKE, 0, size, self.next_ref))
                self.next_ref += 1
                bot = bits.below(self.n_bots)
            return
        if key in self.delayed and self.delayed[key][0] > self.now:
            return
        if kind == "bot_cancel":
            ref = self.live.get(key)
            if ref is None or bits.below(8) == 0:
                ref = 1 + bits.below(self.next_ref)  # stale or foreign ref
            else:
                del self.live[key]
            self.ops.append((self.now, bot, side, OP_CANCEL, 0, 0, ref))
            return

        if key in self.live and bits.below(3):
            return  # leave the resting order to age in the queue
        ts = self.now + (1 + bits.below(2_000) if bits.below(6) == 0 else 0)
        if key in self.live:
            self.ops.append((ts, bot, side, OP_CANCEL, 0, 0, self.live[key]))
        price = self._best(side) + side * bits.pick(_BOT_K)
        size = bits.pick(_BOT_SIZE) * self.scale
        self.ops.append((ts, bot, side, OP_NEW, price, size, self.next_ref))
        self.live[key] = self.next_ref
        if ts > self.now:
            self.delayed[key] = (ts, self.next_ref)
        self.next_ref += 1

    # ------------------------------------------------------------- driver

    def step(self, kind: str, value: int) -> None:
        bits = _Bits(value)
        self.now += bits.pick(_DT)
        flush = bits.below(3) == 0
        split = bits.below(3) == 0
        if kind.startswith("bot_"):
            self._op(kind, bits)
        else:
            self._event(kind, bits)
        if flush:
            self.flush(bits.below(64) if split else None)

    def flush(self, split: int | None = None) -> None:
        """Run both kernels up to now; with `split`, stop first at an earlier event's time."""
        events = self.events[: self.n]
        ops = np.array(self.ops, dtype=OP_DTYPE)
        self.ops = []
        if split is not None and self.idx < self.n:
            cut = int(events["ts_ns"][self.idx + split % (self.n - self.idx)])
            self._run(events, cut, ops)
            ops = NO_OPS
        self._run(events, self.now, ops)

    def finish(self) -> None:
        self.now = max([self.now, *(ts for ts, _ in self.delayed.values())])
        self.flush()
        assert self.idx == self.n

    def _run(self, events: np.ndarray, until_ts: int, ops: np.ndarray) -> None:
        self.idx, fills = _run_both(self.ref, self.fast, events, self.idx, until_ts, ops)
        if self.stats is not None:
            self._count(events, fills)
        # forget orders that are gone, keep the ones still waiting to activate
        resting = {(int(o["bot"]), int(o["side"])): int(o["order_ref"]) for o in self._rows()}
        self.delayed = {k: v for k, v in self.delayed.items() if v[0] > until_ts}
        self.live = resting | {k: ref for k, (_, ref) in self.delayed.items()}

    def _rows(self) -> np.ndarray:
        return self.ref.bot_orders()

    def _count(self, events: np.ndarray, fills: np.ndarray) -> None:
        """Tally what the streams reach, so the comparison is known not to be vacuous."""
        assert self.stats is not None
        for f in fills:
            if not f["maker"]:
                self.stats["taker"] += 1
                continue
            self.stats["maker"] += 1
            if events["action"][f["event_idx"]] == Action.EXEC_HIDDEN:
                self.stats["hidden_fill"] += 1
        levels = Counter((int(o["side"]), int(o["price_ticks"])) for o in self._rows())
        self.stats["shared_level"] += sum(1 for n in levels.values() if n >= 2)
        self.stats["three_at_level"] += sum(1 for n in levels.values() if n >= 3)
        self.stats["volume_ahead"] += sum(1 for o in self._rows() if o["volume_ahead"] > 0)
        self.stats["outside_range"] += sum(1 for _, p in levels if not LO <= p <= HI)
        for o in self.ref._orders:
            if o.hist_ahead > self.ref._depth(o.side, o.price):
                self.stats["ahead_exceeds_depth"] += 1


_STEPS = st.lists(
    st.tuples(st.sampled_from(_KINDS), st.integers(0, 2**64 - 1)), min_size=60, max_size=120
)


@pytest.mark.parametrize(("source", "queue_model", "id_aware"), COMBOS, ids=COMBO_IDS)
@settings(
    max_examples=56,  # 18 combinations x 56 = 1,008 streams
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
@given(
    steps=_STEPS,
    n_bots=st.integers(1, 5),
    # the large scale puts c * sa**2 far beyond int64 while level depth stays below 3e9
    scale=st.sampled_from([1, 1, 400_009]),
    power=st.sampled_from([2, 2, 1, 3]),
)
def test_random_streams_match_reference(
    source: int,
    queue_model: int,
    id_aware: bool,
    steps: list[tuple[str, int]],
    n_bots: int,
    scale: int,
    power: int,
) -> None:
    if scale > 1 and power > 2:
        power = 2  # only n <= 2 has an overflow-safe fixed-width form
    stream = _Stream(KernelParams(source, queue_model, id_aware, power, n_bots), scale)
    for kind, value in steps:
        stream.step(kind, value)
    stream.finish()


def test_long_seeded_streams_match_reference_and_reach_the_hard_cases() -> None:
    stats: Counter[str] = Counter()
    rng = np.random.default_rng(2024)
    for source, queue_model, id_aware in COMBOS:
        for scale in (1, 1, 400_009):
            stream = _Stream(KernelParams(source, queue_model, id_aware, 2, 5), scale, stats=stats)
            for _ in range(500):
                kind = _KINDS[int(rng.integers(len(_KINDS)))]
                value = int.from_bytes(rng.bytes(8), "little")
                stream.step(kind, value)
            stream.finish()
    minimum = {
        "maker": 1000,
        "taker": 500,
        "hidden_fill": 200,
        "shared_level": 500,
        "three_at_level": 100,
        "volume_ahead": 1000,
        "outside_range": 100,
        "ahead_exceeds_depth": 20,
    }
    assert {k: stats[k] for k, v in minimum.items() if stats[k] < v} == {}, stats


# ------------------------------------------------------------------ exact arithmetic at scale

_EXACT = [
    # (shadow ahead a, shadow depth S, cancel c, floor(c * a**2 / S**2))
    (1_999_999_999, 3_000_000_000, 999_999_999, 444_444_443),
    # float64 lands just below the exact integer quotient on these two
    (70_000_133, 100_000_190, 700, 343),
    (30_000_057, 110_000_209, 847, 63),
]


@pytest.mark.parametrize(("a", "depth", "c", "drop"), _EXACT)
@pytest.mark.parametrize(
    "p",
    [KernelParams(SRC_MBO, Q_PROB, False, 2, 4), KernelParams(SRC_LOBSTER, Q_PROB, True, 2, 4)],
    ids=["l2", "lobster-aggregate"],
)
def test_probabilistic_update_is_integer_exact(
    a: int, depth: int, c: int, drop: int, p: KernelParams
) -> None:
    assert c * a**2 // depth**2 == drop
    # LOBSTER cancels the aggregate ahead of the bot; L2 cancels the known order behind it.
    # Either way the position of the cancel is unknown, so c * x**2 applies.
    front, behind = (-1, 2) if p.source == SRC_LOBSTER else (1, 2)
    t = Tape()
    t.add(BID, 100, a, front)
    t.new(0, BID, 100, ref=1)
    t.add(BID, 100, depth - a, behind)
    t.cancel(BID, 100, c, front if p.source == SRC_LOBSTER else behind)
    fast = NumbaKernel(p, LO, HI, MAX_ORDERS)
    _run_both(ReferenceKernel(p), fast, t.event_array(), 0, t.now, t.op_array())
    assert _ahead(fast) == a - drop


@pytest.mark.parametrize("power", [1, 2])
def test_shadow_ahead_above_shadow_depth_at_scale(power: int) -> None:
    k = 50_000_000
    t = Tape()
    t.add(BID, 100, 50 * k, 1)
    t.new(1, BID, 100, 100 * k, ref=2)
    t.new(0, BID, 101, 40 * k, ref=1)
    t.sweep(BID, (100, 40 * k, 1))  # absorbed inside: ref 2 keeps 50k ahead, 10k remain
    t.cancel(BID, 100, 8 * k, 1)
    p = KernelParams(SRC_MBO, Q_PROB, False, power, 4)
    fast = NumbaKernel(p, LO, HI, MAX_ORDERS)
    _run_both(ReferenceKernel(p), fast, t.event_array(), 0, t.now, t.op_array())
    assert _ahead(fast, 2) == 2 * k


# ------------------------------------------------------------------ state across run calls

_BACK = KernelParams(SRC_MBO, Q_BACK, True, 2, 4)


def _kernel(p: KernelParams = _BACK, max_orders: int = MAX_ORDERS) -> NumbaKernel:
    return NumbaKernel(p, LO, HI, max_orders)


def test_empty_kernel() -> None:
    kernel = _kernel()
    idx, fills = kernel.run(empty_events(0), 0, 10**12, NO_OPS)
    assert idx == 0
    assert fills.dtype == FILL_DTYPE
    assert len(fills) == 0
    assert kernel.bot_orders().dtype == ORDER_DTYPE
    assert len(kernel.bot_orders()) == 0
    assert tuple(kernel.l1()) == (0, 0, 0, 0)
    np.testing.assert_array_equal(kernel.top_n(3), np.zeros((3, 4), dtype=np.int64))


def test_simulator_style_construction() -> None:
    """The Simulator (T13) passes keywords, a 1,000-tick price margin and a generous capacity."""
    t = test_ref_ops._take_book()
    t.new(0, BID, 101, ref=1)
    t.sweep(BID, (100, 30, 1))
    events = t.event_array()
    prices = events["price_ticks"]
    fast = NumbaKernel(
        _BACK,
        price_lo=int(prices.min()) - 1_000,
        price_hi=int(prices.max()) + 1_000,
        max_orders=len(events) + 2 * _BACK.n_bots,
    )
    _, fills = _run_both(ReferenceKernel(_BACK), fast, events, 0, t.now, t.op_array())
    assert filled(fills) == {1: 30}


def test_takes_at_one_time_share_depth_across_run_calls() -> None:
    t = test_ref_ops._take_book()
    t.take(0, BID, 100, ref=1)
    first_ops = t.op_array()
    ts = t.now
    second = Tape()
    second.take(1, BID, 100, ref=2, at=ts)
    events = t.event_array()
    fast, ref = _kernel(), ReferenceKernel(_BACK)
    idx, first = _run_both(ref, fast, events, 0, ts, first_ops)
    _, later = _run_both(ref, fast, events, idx, ts, second.op_array())
    assert filled(first) == {1: 100}
    assert filled(later) == {2: 50}


def test_returned_fills_are_not_overwritten_and_inputs_are_not_modified() -> None:
    t = Tape()
    t.add(BID, 100, 500, 1)
    t.new(0, BID, 101, ref=1)
    t.sweep(BID, (100, 30, 1))
    first_end = t.now
    t.sweep(BID, (100, 20, 1))
    events, ops = t.event_array(), t.op_array()
    before = events.tobytes(), ops.tobytes()
    kernel = _kernel()
    idx, first = kernel.run(events, 0, first_end, ops)
    snapshot = first.copy()
    _, second = kernel.run(events, idx, t.now, NO_OPS)
    assert filled(second) == {1: 20}
    np.testing.assert_array_equal(first, snapshot)
    assert filled(first) == {1: 30}
    assert (events.tobytes(), ops.tobytes()) == before


def test_many_fills_in_one_run_are_all_returned() -> None:
    n = 20_000
    events = empty_events(n)
    events["ts_ns"] = np.arange(2, n + 2)
    events["side"] = BID
    events["price_ticks"] = 100
    events["size"] = 1
    events["action"] = Action.EXEC_HIDDEN
    events["agg_group"] = np.arange(n)
    ops = np.array([(1, 0, BID, OP_NEW, 100, 10**9, 1)], dtype=OP_DTYPE)
    fast = _kernel()
    _, fills = _run_both(ReferenceKernel(_BACK), fast, events, 0, n + 2, ops)
    assert len(fills) == n


def test_many_ops_in_one_run_and_many_retained_ops() -> None:
    t = test_ref_ops._take_book()
    events = t.event_array()
    n = 20_000
    ops = np.zeros(n, dtype=OP_DTYPE)
    ops["ts_ns"] = t.now + 1 + np.arange(n)
    ops["side"] = BID
    ops["kind"] = OP_TAKE
    ops["size"] = 1
    ops["order_ref"] = np.arange(n)
    fast, ref = _kernel(), ReferenceKernel(_BACK)
    idx, fills = _run_both(ref, fast, events, 0, t.now, ops)  # all ops retained
    assert len(fills) == 0
    _, fills = _run_both(ref, fast, events, idx, t.now + n, NO_OPS)
    assert len(fills) == n


def test_bot_orders_do_not_count_toward_max_orders() -> None:
    t = Tape()
    t.add(BID, 100, 50, 1)
    t.add(ASK, 105, 50, 2)
    for bot in range(4):
        t.new(bot, BID, 100, ref=2 * bot + 1)
        t.new(bot, ASK, 105, ref=2 * bot + 2)
    fast = _kernel(max_orders=2)
    _run_both(ReferenceKernel(_BACK), fast, t.event_array(), 0, t.now, t.op_array())
    assert len(_orders(fast)) == 8


# ------------------------------------------------------------------ invariants


def _raw(t: Tape, action: int, side: int, price: int, size: int, oid: int, group: int = -1) -> None:
    t.now += 1
    t.events.append((t.now, side, price, size, oid, action, group))


def _raw_op(t: Tape, side: int, kind: int, size: int) -> None:
    t.now += 1
    t.ops.append((t.now, 0, side, kind, 100, size, 9))


_FAULTS: dict[str, Any] = {
    "missing-id-cancel": lambda t: _raw(t, Action.CANCEL_PARTIAL, BID, 100, 1, 999),
    "missing-id-modify": lambda t: _raw(t, Action.MODIFY, BID, 100, 1, 999),
    "missing-id-exec": lambda t: _raw(t, Action.EXEC_VISIBLE, BID, 100, 1, 999, 7),
    "duplicate-add": lambda t: _raw(t, Action.ADD, BID, 100, 1, 1),
    "crossed-book": lambda t: _raw(t, Action.ADD, BID, 105, 1, 999),
    "crossing-modify": lambda t: _raw(t, Action.MODIFY, BID, 106, 1, 1),
    "negative-depth": lambda t: _raw(t, Action.CANCEL_PARTIAL, BID, 100, 51, 1),
    "over-execution": lambda t: _raw(t, Action.EXEC_VISIBLE, BID, 100, 51, 1, 7),
    "full-mismatch": lambda t: _raw(t, Action.CANCEL_FULL, BID, 100, 49, 1),
    "zero-size-add": lambda t: _raw(t, Action.ADD, BID, 99, 0, 999),
    "zero-size-cancel": lambda t: _raw(t, Action.CANCEL_PARTIAL, BID, 100, 0, 1),
    "unknown-side-event": lambda t: _raw(t, Action.ADD, 0, 100, 1, 999),
    "unknown-action": lambda t: _raw(t, len(Action), BID, 100, 1, 1),
    "exec-without-group": lambda t: _raw(t, Action.EXEC_VISIBLE, BID, 100, 1, 1),
    "unknown-side-op": lambda t: _raw_op(t, 0, OP_NEW, 100),
    "unknown-op-kind": lambda t: _raw_op(t, BID, 3, 100),
    "zero-size-new": lambda t: _raw_op(t, ASK, OP_NEW, 0),
    "negative-size-take": lambda t: _raw_op(t, BID, OP_TAKE, -1),
    "second-new-on-a-side": lambda t: _raw_op(t, BID, OP_NEW, 100),
}


@pytest.mark.parametrize("fault", list(_FAULTS))
def test_invariant_violations_raise_the_same_error(fault: str) -> None:
    t = Tape()
    t.add(BID, 100, 50, 1)
    t.add(ASK, 105, 50, 2)
    t.new(0, BID, 100, ref=1)
    t.sweep(BID, (100, 10, 1))
    t.add(BID, 100, 10, 3)
    # 40 + 10 rest at the bid; order 1 has 40 left
    _FAULTS[fault](t)
    t.add(BID, 99, 10, 4)  # must not be reached
    events, ops = t.event_array(), t.op_array()
    errors = []
    for kernel in (ReferenceKernel(_BACK), _kernel()):
        with pytest.raises(InvariantError) as err:
            kernel.run(events, 0, t.now, ops)
        errors.append(err.value)
    ref_error, fast_error = errors
    assert fast_error.event_idx == ref_error.event_idx
    assert fast_error.state["reason"] == ref_error.state["reason"]


@pytest.mark.parametrize(
    ("prices", "max_orders", "bad_idx"),
    [((100, HI + 1), 8, 1), ((100, LO - 1), 8, 1), ((100, 99, 98), 2, 2)],
    ids=["above-range", "below-range", "over-capacity"],
)
def test_shadow_book_bounds_raise_invariant_error(
    prices: tuple[int, ...], max_orders: int, bad_idx: int
) -> None:
    t = Tape()
    for oid, price in enumerate(prices, start=1):
        t.add(BID, price, 10, oid)
    with pytest.raises(InvariantError) as err:
        _kernel(max_orders=max_orders).run(t.event_array(), 0, t.now, NO_OPS)
    assert err.value.event_idx == bad_idx


# ------------------------------------------------------------------ synthetic fixture


@lru_cache(maxsize=1)
def _fixture_events() -> np.ndarray:
    day = load_lobster_day(
        FIXTURE_DIR / "SYNTH_2012-06-21_34200_57600_message_10.csv",
        FIXTURE_DIR / "SYNTH_2012-06-21_34200_57600_orderbook_10.csv",
        trading_date=date(2012, 6, 21),
        tick_size=Decimal("0.01"),
        levels=10,
    )
    return assign_aggressor_groups(day.events)


@pytest.mark.parametrize(("source", "queue_model", "id_aware"), COMBOS, ids=COMBO_IDS)
def test_synthetic_fixture_matches_reference(source: int, queue_model: int, id_aware: bool) -> None:
    events = _fixture_events()
    priced = events[~np.isin(events["action"], [Action.HALT, Action.CLEAR])]
    lo, hi = int(priced["price_ticks"].min()), int(priced["price_ticks"].max())
    max_orders = int(np.sum(events["action"] == Action.ADD))
    p = KernelParams(source, queue_model, id_aware, 2, 3)
    ref, fast = ReferenceKernel(p), NumbaKernel(p, lo, hi, max_orders)
    rng = np.random.default_rng(7)
    idx, next_ref, until, n_fills = 0, 1, int(events["ts_ns"][0]), 0
    live: dict[tuple[int, int], tuple[int, int]] = {}  # (bot, side) -> (price, ref)
    while idx < len(events):
        bid, ask, _, _ = ref.l1()
        ops = []
        for bot in range(3):
            for side, best in ((BID, bid), (ASK, ask)):
                price = best - side * int(rng.integers(-1, 3))
                old = live.get((bot, side))
                if best == 0 or (old is not None and old[0] == price):
                    continue
                if old is not None:
                    ops.append((until + 1, bot, side, OP_CANCEL, old[0], 0, old[1]))
                ops.append((until + 1, bot, side, OP_NEW, price, 100, next_ref))
                live[(bot, side)] = (price, next_ref)
                next_ref += 1
        if rng.random() < 0.05:
            side = BID if rng.random() < 0.5 else ASK
            ops.append((until + 1, int(rng.integers(3)), side, OP_TAKE, 0, 100, next_ref))
            next_ref += 1
        until = int(events["ts_ns"][min(idx + 8, len(events) - 1)])
        idx, fills = _run_both(ref, fast, events, idx, until, np.array(ops, dtype=OP_DTYPE))
        n_fills += len(fills)
        resting = {int(o["order_ref"]) for o in ref.bot_orders()}
        live = {k: v for k, v in live.items() if v[1] in resting}
    assert n_fills > 100


# ------------------------------------------------------------------ numba


def test_kernel_is_compiled_in_nopython_mode() -> None:
    dispatchers = {
        name: obj for name, obj in vars(engine_match).items() if isinstance(obj, Dispatcher)
    }
    assert dispatchers, "engine.match has no @njit functions"
    for name, fn in dispatchers.items():
        assert fn.targetoptions.get("nopython"), name
    source = inspect.getsource(engine_match)
    assert "objmode" not in source
    assert "forceobj" not in source

    t = test_ref_ops._take_book()
    t.new(0, BID, 100, ref=1)
    t.sweep(BID, (100, 10, 1))
    _kernel().run(t.event_array(), 0, t.now, t.op_array())
    assert any(fn.signatures for fn in dispatchers.values()), "run() used no compiled function"


# ------------------------------------------------------------------ T11 scenarios, re-run


def _scenario_kernel(params: KernelParams) -> NumbaKernel:
    return NumbaKernel(params, 0, 1_000, MAX_ORDERS)


@pytest.fixture(scope="module", autouse=True)
def _t11_cases_use_numba_kernel() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(test_ref_sweep, "ReferenceKernel", _scenario_kernel)
        mp.setattr(test_ref_ops, "ReferenceKernel", _scenario_kernel)
        yield


# these two inject a ReferenceBook, which only the reference kernel accepts
_REFERENCE_ONLY = {"test_supplied_book_is_used", "test_negative_volume_ahead_raises"}

for _module in (test_ref_sweep, test_ref_queue, test_ref_ops):
    for _name, _obj in list(vars(_module).items()):
        if _name.startswith("test_") and _name not in _REFERENCE_ONLY:
            assert _name not in globals(), _name
            globals()[_name] = _obj
