"""The Simulator: decision loop, pricing, order lifecycle, accounting and flatten.

The Simulator drives a `Kernel` (the shadow book plus bot overlay) and owns everything else: it
turns each `Quote` into prices, stamps the order-entry latency on every op, keeps inventory and
cash from the kernel's fills, and flattens at the end of the window.

Spec references in comments: "N14"-"N16", "Q2" and "section f" are docs/decisions.md; "S1" to
"S7" are the T13 orchestrator rulings.

Time: `advance_to(t)` processes everything with ts_ns <= t. A decision made then takes effect at
t + latency_entry_ms. The first decision is at session.start_ns and quoting closes at
quote_stop_ns, where resting orders are cancelled. A marketable order of min(quote_size, |inv|)
is sent at quote_stop_ns and every flatten_interval_s after it, as long as it takes effect by
flatten_end_ns. At flatten_end_ns leftover inventory is marked against the position.

When a bot's bid and ask would land on the same tick, one of them yields one tick. A resolution
that keeps more of the bot's working orders wins; otherwise a coin from the seeded generator
decides, drawn after that step's permutation.

The mark uses the last two-sided shadow mid sampled on the decision grid (session start plus
multiples of clock_ms) or at flatten_end_ns, however the caller steps `advance_to`.

Known limitation: the first flatten take is sized from inventory when it is sent. A resting order
that fills before its cancel takes effect can make that take overshoot by up to quote_size
shares, which the next take trades back.

DayOutcome series. A row is added at each decision: every `submit` while quoting is open, every
flatten tick, and the mark at flatten_end_ns. Row i of `quotes_log`, `inventory_series` and
`mid_series` describes the same decision, sampled at its ts_ns (before its ops take effect).

* `quotes_log`: ts_ns, and per bot the requested bid_offset/ask_offset (-1: none) and the price
  the bot works after the decision, bid_price/ask_price (0: none).
* `inventory_series`: int64 array (rows, n_bots).
* `mid_series`: ts_ns and the shadow L1: mid_x2, bid, ask, bid_size, ask_size. An empty side is
  price 0, size 0, and mid_x2 is then 0.
* `permutation_log`: ts_ns and `order`, the bot permutation drawn at that decision (no row for
  the mark, which draws none).

`tick_size_x` is the number of event price units in one quoting tick: offsets, the post-only
step, the price grid and the leftover penalty are all multiples of it.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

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
    SRC_MBP10,
    BotAccount,
    Kernel,
    KernelParams,
    resolve_id_aware,
)
from engine.reference import ReferenceKernel
from rlmm.config import QueueModel, RunConfig, SessionWindow
from rlmm.data.schema import ASK, BID, Action
from rlmm.errors import DataFormatError, InvariantError
from rlmm.strategies.base import Obs, Quote, Strategy

_MS = 1_000_000
_NS = 1_000_000_000
_SIDES = (BID, ASK)
_SOURCES = {"lobster": SRC_LOBSTER, "mbo": SRC_MBO, "mbp10": SRC_MBP10}
_QUEUE_MODELS = {
    QueueModel.FRONT: Q_FRONT,
    QueueModel.BACK: Q_BACK,
    QueueModel.PROBABILISTIC: Q_PROB,
}
# Room around the historical price range for the numba kernel's price-indexed arrays, in ticks.
_PRICE_MARGIN_TICKS = 1_000

_CANCEL_ALL, _TAKE, _MARK = 0, 1, 2

_MID_DTYPE = np.dtype(
    [
        ("ts_ns", "<i8"),
        ("mid_x2", "<i8"),
        ("bid", "<i8"),
        ("ask", "<i8"),
        ("bid_size", "<i8"),
        ("ask_size", "<i8"),
    ]
)


def _quotes_dtype(n_bots: int) -> np.dtype[np.void]:
    return np.dtype(
        [
            ("ts_ns", "<i8"),
            ("bid_offset", "i1", (n_bots,)),
            ("ask_offset", "i1", (n_bots,)),
            ("bid_price", "<i8", (n_bots,)),
            ("ask_price", "<i8", (n_bots,)),
        ]
    )


def _permutation_dtype(n_bots: int) -> np.dtype[np.void]:
    return np.dtype([("ts_ns", "<i8"), ("order", "<i4", (n_bots,))])


@dataclass
class DayOutcome:
    """Everything a finished day produced. The series are described in the module docstring."""

    fills: np.ndarray[Any, Any]
    accounts: list[BotAccount]
    quotes_log: np.ndarray[Any, Any]
    inventory_series: np.ndarray[Any, Any]
    mid_series: np.ndarray[Any, Any]
    events_processed: int
    seed: int
    permutation_log: np.ndarray[Any, Any] = field(
        default_factory=lambda: np.empty(0, _permutation_dtype(0))
    )


@dataclass
class _Order:
    """An order the Simulator has sent and that may still fill."""

    ref: int
    price: int
    remaining: int
    active_ns: int
    cancel_ns: int | None = None  # when its cancel takes effect, if one was sent


class Simulator:
    """Replays one window of events for `n_bots` bots sharing one book."""

    def __init__(
        self,
        events: np.ndarray[Any, Any],
        cfg: RunConfig,
        session: SessionWindow,
        n_bots: int,
        seed: int,
        backend: Literal["numba", "reference"] = "numba",
        tick_size_x: int = 1,
    ) -> None:
        if n_bots < 1:
            raise ValueError(f"n_bots must be at least 1, got {n_bots}")
        if tick_size_x < 1:
            raise ValueError(f"tick_size_x must be at least 1, got {tick_size_x}")
        self._events: NDArray[Any] = events
        self._cfg = cfg
        self._session = session
        self._n = n_bots
        self._seed = seed
        self._tick = tick_size_x
        self._rng = np.random.default_rng(seed)
        self._latency = cfg.engine.latency_entry_ms * _MS
        self._kernel = self._make_kernel(backend)
        halts = np.flatnonzero(events["action"] == Action.HALT)
        self._halt_row = int(halts[0]) if len(halts) else None

        self._idx = 0  # next event
        self._kernel_ns: int | None = None  # the kernel has processed everything up to here
        self._now: int | None = None  # time of the last advance_to
        self._ops: list[tuple[int, int, int, int, int, int, int]] = []  # not yet handed over
        self._orders: list[dict[int, list[_Order]]] = [{BID: [], ASK: []} for _ in range(n_bots)]
        self._next_ref = 0
        self._accounts = [BotAccount(0, 0, 0, 0, 0) for _ in range(n_bots)]
        self._fill_chunks: list[NDArray[Any]] = []
        self._last_mid_x2: int | None = None  # last two-sided mid on the sampling grid
        self._grid_ns = session.start_ns  # next grid point to sample

        self._schedule = self._flatten_schedule()
        self._due = 0  # next schedule entry

        self._quote_rows: list[tuple[Any, ...]] = []
        self._inventory_rows: list[list[int]] = []
        self._mid_rows: list[tuple[int, int, int, int, int, int]] = []
        self._permutation_rows: list[tuple[int, NDArray[Any]]] = []

    # ----------------------------------------------------------------- public

    def advance_to(self, ts_ns: int) -> list[Obs]:
        """Process events, ops and any flatten steps up to ts_ns (inclusive); observe.

        Raises:
            DataFormatError: a HALT event was reached (N14).
            InvariantError: time went backwards, or the engine broke an invariant.
        """
        if self._now is not None and ts_ns < self._now:
            raise InvariantError(
                self._idx - 1, {"reason": "time went backwards", "now": self._now, "to": ts_ns}
            )
        while self._due < len(self._schedule) and self._schedule[self._due][0] <= ts_ns:
            when, kind = self._schedule[self._due]
            self._due += 1
            self._run_to(when)
            if kind == _CANCEL_ALL:
                self._cancel_all(when)
            elif kind == _TAKE:
                self._flatten_tick(when)
            else:
                self._mark(when)
        self._run_to(ts_ns)
        self._now = ts_ns
        return self._observe(ts_ns)

    def submit(self, quotes: Sequence[Quote]) -> None:
        """Act on one quote per bot, decided at the time of the last `advance_to`.

        Ignored once quoting is closed (or before the session starts).
        """
        if len(quotes) != self._n:
            raise ValueError(f"expected {self._n} quotes, got {len(quotes)}")
        if self._now is None:
            raise InvariantError(-1, {"reason": "submit before advance_to"})
        now = self._now
        if not self._can_quote(now):
            return
        max_offset = self._cfg.rules.max_offset
        for quote in quotes:
            for offset in (quote.bid_offset, quote.ask_offset):
                if offset is not None and offset > max_offset:
                    raise ValueError(f"offset {offset} exceeds rules.max_offset={max_offset}")

        for bot in self._permutation(now):
            self._quote_bot(bot, quotes[bot], now)
        self._record(now, quotes)
        self._flush(now)

    def run(self, strategies: Sequence[Strategy]) -> DayOutcome:
        """Play the whole window, including the flatten and the mark."""
        if len(strategies) != self._n:
            raise ValueError(f"expected {self._n} strategies, got {len(strategies)}")
        if self._now is not None:
            raise InvariantError(self._idx - 1, {"reason": "run needs a fresh Simulator"})
        for strategy in strategies:
            strategy.reset(self._seed)

        clock = self._cfg.rules.clock_ms * _MS
        for ts in range(self._session.start_ns, self._session.quote_stop_ns, clock):
            obs = self.advance_to(ts)
            self.submit([s.on_step(o) for s, o in zip(strategies, obs, strict=True)])
        self.advance_to(self._session.end_ns)

        n = self._n
        return DayOutcome(
            fills=self.fills,
            accounts=self.accounts(),
            quotes_log=np.array(self._quote_rows, dtype=_quotes_dtype(n)),
            inventory_series=np.array(self._inventory_rows, dtype=np.int64).reshape(-1, n),
            mid_series=np.array(self._mid_rows, dtype=_MID_DTYPE),
            events_processed=self._idx,
            seed=self._seed,
            permutation_log=np.array(self._permutation_rows, dtype=_permutation_dtype(n)),
        )

    @property
    def fills(self) -> np.ndarray[Any, Any]:
        """All fills so far (FILL_DTYPE), in time order."""
        if not self._fill_chunks:
            return np.empty(0, dtype=FILL_DTYPE)
        return np.concatenate(self._fill_chunks)

    def accounts(self) -> list[BotAccount]:
        """A copy of each bot's account."""
        return [replace(a) for a in self._accounts]

    # ----------------------------------------------------------------- setup

    def _make_kernel(self, backend: str) -> Kernel:
        engine = self._cfg.engine
        source = _SOURCES[engine.source]
        queue_model = _QUEUE_MODELS[engine.queue_model]
        params = KernelParams(
            source=source,
            queue_model=queue_model,
            id_aware=resolve_id_aware(source, queue_model, engine.id_aware),
            prob_power=engine.prob_power,
            n_bots=self._n,
        )
        if backend == "reference":
            return ReferenceKernel(params)
        if backend != "numba":
            raise ValueError(f"unknown backend {backend!r}")
        try:
            match = importlib.import_module("engine.match")
        except ModuleNotFoundError as err:
            if err.name != "engine.match":
                raise
            raise ImportError(
                "numba backend unavailable: engine.match does not exist; use backend='reference'"
            ) from err
        prices = self._events["price_ticks"]
        prices = prices[prices > 0]
        lo, hi = (int(prices.min()), int(prices.max())) if len(prices) else (0, 0)
        margin = _PRICE_MARGIN_TICKS * self._tick
        return match.NumbaKernel(
            params,
            price_lo=max(0, lo - margin),
            price_hi=hi + margin,
            # Bounds the shadow book's concurrent orders only; bot orders are not counted.
            max_orders=len(self._events) + 2 * self._n,
        )

    def _flatten_schedule(self) -> list[tuple[int, int]]:
        s = self._session
        interval = self._cfg.session.flatten_interval_s * _NS
        if interval <= 0:
            raise ValueError("session.flatten_interval_s must be positive")
        takes = [
            (t, _TAKE)
            for t in range(s.quote_stop_ns, s.flatten_end_ns, interval)
            if t + self._latency <= s.flatten_end_ns
        ]
        return [(s.quote_stop_ns, _CANCEL_ALL), *takes, (s.flatten_end_ns, _MARK)]

    # ----------------------------------------------------------------- kernel

    def _run_to(self, ts_ns: int) -> None:
        """Run the kernel up to ts_ns and book the fills."""
        if self._kernel_ns is not None and ts_ns < self._kernel_ns:
            return
        if self._halt_row is not None and int(self._events[self._halt_row]["ts_ns"]) <= ts_ns:
            raise DataFormatError("<events>", self._halt_row, "HALT event in the replayed window")
        clock = self._cfg.rules.clock_ms * _MS
        while self._grid_ns <= min(ts_ns, self._session.flatten_end_ns):
            self._flush(self._grid_ns)
            self._sample_mid()
            self._grid_ns += clock
        self._flush(ts_ns)
        if ts_ns == self._session.flatten_end_ns:
            self._sample_mid()
        self._kernel_ns = ts_ns

    def _sample_mid(self) -> None:
        bid, ask, bid_size, ask_size = self._kernel.l1()
        if bid_size > 0 and ask_size > 0:
            self._last_mid_x2 = bid + ask

    def _flush(self, ts_ns: int) -> None:
        """Hand the queued ops to the kernel, run it, and drop orders that are gone."""
        ops = np.array(self._ops, dtype=OP_DTYPE)
        self._ops = []
        self._idx, fills = self._kernel.run(self._events, self._idx, ts_ns, ops)
        if len(fills):
            self._fill_chunks.append(fills)
            self._book_fills(fills)

        live = {int(o["order_ref"]): int(o["remaining"]) for o in self._kernel.bot_orders()}
        for sides in self._orders:
            for side, orders in sides.items():
                kept: list[_Order] = []
                for order in orders:
                    if order.ref in live:
                        order.remaining = live[order.ref]
                        kept.append(order)
                    elif order.active_ns > ts_ns:
                        kept.append(order)  # still in flight
                sides[side] = kept

    def _book_fills(self, fills: NDArray[Any]) -> None:
        cap = self._cfg.rules.inventory_cap
        for f in fills:
            bot, side, size = int(f["bot"]), int(f["side"]), int(f["size"])
            account = self._accounts[bot]
            account.inventory += side * size
            account.cash_ticks -= side * size * int(f["price_ticks"])
            if f["maker"]:
                account.maker_shares += size
            else:
                account.taker_shares += size
            if abs(account.inventory) > cap:
                raise InvariantError(
                    int(f["event_idx"]),
                    {
                        "reason": "inventory beyond the cap",
                        "bot": bot,
                        "inventory": account.inventory,
                        "cap": cap,
                    },
                )

    def _send(
        self, ts_ns: int, bot: int, side: int, kind: int, price: int, size: int, ref: int
    ) -> None:
        self._ops.append((ts_ns, bot, side, kind, price, size, ref))

    def _new_ref(self) -> int:
        self._next_ref += 1
        return self._next_ref

    def _permutation(self, ts_ns: int) -> list[int]:
        order = self._rng.permutation(self._n)
        self._permutation_rows.append((ts_ns, order))
        return [int(bot) for bot in order]

    # ----------------------------------------------------------------- quoting

    def _can_quote(self, ts_ns: int) -> bool:
        return self._session.start_ns <= ts_ns < self._session.quote_stop_ns

    def _working(self, bot: int, side: int) -> _Order | None:
        """The bot's latest order on a side that has no cancel on the way."""
        return next((o for o in self._orders[bot][side] if o.cancel_ns is None), None)

    def _cancel(self, bot: int, side: int, now: int) -> None:
        order = self._working(bot, side)
        if order is None:
            return
        order.cancel_ns = now + self._latency
        self._send(order.cancel_ns, bot, side, OP_CANCEL, order.price, order.remaining, order.ref)

    def _quote_bot(self, bot: int, quote: Quote, now: int) -> None:
        bid, ask, bid_size, ask_size = self._kernel.l1()
        two_sided = bid_size > 0 and ask_size > 0  # S3: no mid, no quotes
        size = self._cfg.rules.quote_size
        cap = self._cfg.rules.inventory_cap
        inventory = self._accounts[bot].inventory

        offsets: dict[int, int] = {}
        for side, offset in ((BID, quote.bid_offset), (ASK, quote.ask_offset)):
            # N15: pull the side that would grow inventory past the cap, remainder included.
            if offset is None or not two_sided or side * inventory + size > cap:
                self._cancel(bot, side, now)
            else:
                offsets[side] = offset

        k = self._tick
        mid_x2 = bid + ask
        targets: dict[int, int] = {}
        if BID in offsets:
            price = (mid_x2 - 2 * offsets[BID] * k) // (2 * k) * k
            targets[BID] = self._post_only(bot, BID, price, bid, ask)
        if ASK in offsets:
            price = -(-(mid_x2 + 2 * offsets[ASK] * k) // (2 * k)) * k
            targets[ASK] = self._post_only(bot, ASK, price, bid, ask)
        if len(targets) == 2 and targets[BID] >= targets[ASK]:
            targets = self._break_tie(bot, targets[BID])

        for side, price in targets.items():
            current = self._working(bot, side)
            if current is not None and current.price == price:
                continue  # keeps its queue position and any partial remainder
            self._cancel(bot, side, now)
            # S1: everything still able to fill on this side counts, pending cancels included.
            exposed = sum(o.remaining for o in self._orders[bot][side])
            if side * inventory + exposed + size > cap:
                continue
            ref = self._new_ref()
            active = now + self._latency
            self._orders[bot][side].append(_Order(ref, price, size, active))
            self._send(active, bot, side, OP_NEW, price, size, ref)

    def _post_only(self, bot: int, side: int, price: int, shadow_bid: int, shadow_ask: int) -> int:
        """Q2: clamp one tick behind the best of the shadow book and the other bots' quotes.

        Orders with a cancel on the way are left out: they are gone before a new order arrives.
        The bot's own two sides are reconciled by `_break_tie`.
        """
        opposite = [
            o.price
            for other, sides in enumerate(self._orders)
            if other != bot
            for o in sides[-side]
            if o.cancel_ns is None
        ]
        if side == BID:
            return min(price, min([shadow_ask, *opposite]) - self._tick)
        return max(price, max([shadow_bid, *opposite]) + self._tick)

    def _break_tie(self, bot: int, price: int) -> dict[int, int]:
        """S4: both sides target `price`, so one of them yields one tick.

        S4b: the resolution that keeps more of the bot's working orders wins, with no draw.
        """
        bid_yields = {BID: price - self._tick, ASK: price}
        ask_yields = {BID: price, ASK: price + self._tick}

        def kept(quotes: dict[int, int]) -> int:
            working = ((self._working(bot, side), p) for side, p in quotes.items())
            return sum(order is not None and order.price == p for order, p in working)

        first, second = kept(bid_yields), kept(ask_yields)
        if first != second:
            return bid_yields if first > second else ask_yields
        return bid_yields if self._rng.integers(2) == 0 else ask_yields

    # ----------------------------------------------------------------- flatten

    def _cancel_all(self, now: int) -> None:
        for bot in range(self._n):
            for side in _SIDES:
                self._cancel(bot, side, now)
        self._flush(now)

    def _flatten_tick(self, now: int) -> None:
        """N16: each bot sends min(quote_size, |inv|), in this tick's random order."""
        for bot in self._permutation(now):
            inventory = self._accounts[bot].inventory
            if inventory == 0:
                continue
            side = ASK if inventory > 0 else BID
            size = min(self._cfg.rules.quote_size, abs(inventory))
            self._send(now + self._latency, bot, side, OP_TAKE, 0, size, self._new_ref())
        self._record(now, None)
        self._flush(now)

    def _mark(self, now: int) -> None:
        """Mark leftover inventory at the shadow mid, minus (long) or plus (short) the penalty.

        S5: with a one-sided book at flatten_end, the last two-sided mid on the grid is used.
        """
        penalty_x2 = 2 * self._cfg.session.leftover_penalty_ticks * self._tick
        for account in self._accounts:
            if account.inventory == 0:
                continue
            if self._last_mid_x2 is None:
                raise InvariantError(self._idx - 1, {"reason": "no mid to mark inventory"})
            against = -penalty_x2 if account.inventory > 0 else penalty_x2
            account.mark_ticks_x2 = self._last_mid_x2 + against
        self._record(now, None)

    # ----------------------------------------------------------------- output

    def _record(self, ts_ns: int, quotes: Sequence[Quote] | None) -> None:
        bid_offsets = [-1] * self._n
        ask_offsets = [-1] * self._n
        bid_prices = [0] * self._n
        ask_prices = [0] * self._n
        if quotes is not None:
            for bot, quote in enumerate(quotes):
                if quote.bid_offset is not None:
                    bid_offsets[bot] = quote.bid_offset
                if quote.ask_offset is not None:
                    ask_offsets[bot] = quote.ask_offset
                for side, prices in ((BID, bid_prices), (ASK, ask_prices)):
                    order = self._working(bot, side)
                    if order is not None:
                        prices[bot] = order.price
        self._quote_rows.append((ts_ns, bid_offsets, ask_offsets, bid_prices, ask_prices))
        self._inventory_rows.append([a.inventory for a in self._accounts])
        bid, ask, bid_size, ask_size = self._kernel.l1()
        mid_x2 = bid + ask if bid_size > 0 and ask_size > 0 else 0
        self._mid_rows.append((ts_ns, mid_x2, bid, ask, bid_size, ask_size))

    def _observe(self, ts_ns: int) -> list[Obs]:
        bid, ask, bid_size, ask_size = self._kernel.l1()
        active = self._kernel.bot_orders()

        # The best over the shadow book and all active bot quotes, and the shares there.
        best: dict[int, tuple[int, int]] = {}
        for side, price, size in ((BID, bid, bid_size), (ASK, ask, ask_size)):
            quoted = [int(p) for p in active["price_ticks"][active["side"] == side]]
            candidates = quoted + ([price] if size > 0 else [])
            if not candidates:
                best[side] = (0, 0)
                continue
            top = max(candidates) if side == BID else min(candidates)
            mine = (active["side"] == side) & (active["price_ticks"] == top)
            depth = int(active["remaining"][mine].sum())
            if size > 0 and price == top:
                depth += size
            best[side] = (top, depth)

        own: list[dict[int, int]] = [{} for _ in range(self._n)]
        for o in active:
            own[int(o["bot"])][int(o["side"])] = int(o["price_ticks"])

        return [
            Obs(
                ts_ns=ts_ns,
                time_left_ns=max(0, self._session.quote_stop_ns - ts_ns),
                can_quote=self._can_quote(ts_ns),
                shadow_bid=bid,
                shadow_ask=ask,
                shadow_bid_size=bid_size,
                shadow_ask_size=ask_size,
                book_bid=best[BID][0],
                book_ask=best[ASK][0],
                book_bid_size=best[BID][1],
                book_ask_size=best[ASK][1],
                inventory=self._accounts[bot].inventory,
                own_bid=own[bot].get(BID),
                own_ask=own[bot].get(ASK),
            )
            for bot in range(self._n)
        ]
