"""Pure-Python reference engine: the readable oracle for the numba engine.

`ReferenceBook` is the shadow book: the historical orders, price level by price level, with a FIFO
queue at each level. `ReferenceKernel` is the bot overlay on top of it. Bots never change the
shadow book and never change which historical orders fill (design.md "Divergence policy").
Prices and sizes are integers (ticks and shares), and nothing here is random.

Spec references in comments: "design" is docs/design.md; "Q1", "N8", "N16" and "section f" are
docs/decisions.md.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from engine._types import (
    FILL_DTYPE,
    OP_CANCEL,
    OP_NEW,
    OP_TAKE,
    ORDER_DTYPE,
    Q_FRONT,
    Q_PROB,
    Kernel,
    KernelParams,
)
from rlmm.data.schema import ASK, BID, Action
from rlmm.errors import InvariantError


class ReferenceBook:
    """Shadow book that applies normalized events exactly as history recorded them.

    An order with a negative ID is an aggregate (pre-window) order. It joins at the front of its
    level, ahead of every order already there.
    """

    def __init__(self) -> None:
        # side -> price -> FIFO of (order_id, remaining size). Empty levels are deleted.
        self._levels: dict[int, dict[int, list[tuple[int, int]]]] = {BID: {}, ASK: {}}
        # order_id -> (side, price)
        self._where: dict[int, tuple[int, int]] = {}

    def apply(self, ev: np.void, event_idx: int) -> None:
        """Apply one EVENT_DTYPE record.

        Cancels, executions and modifies locate the order by its ID. For MODIFY, the record's
        price and size are the order's new values. EXEC_HIDDEN and HALT do not touch the book
        (halts are the event loop's concern).

        Raises:
            InvariantError: unknown order ID, duplicate ADD, non-positive size, removing more
                than the order holds, a known order's full cancel that leaves size behind, or a
                locked or crossed book after the event.
        """
        action = int(ev["action"])
        side = int(ev["side"])
        price = int(ev["price_ticks"])
        size = int(ev["size"])
        oid = int(ev["order_id"])

        def fail(reason: str) -> InvariantError:
            state: dict[str, object] = {
                "reason": reason,
                "action": action,
                "side": side,
                "price_ticks": price,
                "size": size,
                "order_id": oid,
                "l1": self.l1(),
            }
            return InvariantError(event_idx, state)

        if action in (Action.EXEC_HIDDEN, Action.HALT):
            return
        if action == Action.CLEAR:
            self._levels = {BID: {}, ASK: {}}
            self._where = {}
            return
        if size <= 0:
            raise fail("non-positive size")

        if action == Action.ADD:
            if oid in self._where:
                raise fail("duplicate order ID")
            if side not in (BID, ASK):
                raise fail("unknown side")
            self._insert(side, price, oid, size)
        elif action in (
            Action.MODIFY,
            Action.CANCEL_PARTIAL,
            Action.CANCEL_FULL,
            Action.EXEC_VISIBLE,
        ):
            if oid not in self._where:
                raise fail("missing order ID")
            old_side, old_price = self._where[oid]
            queue = self._levels[old_side][old_price]
            pos = next(i for i, (queued_id, _) in enumerate(queue) if queued_id == oid)
            old_size = queue[pos][1]
            if action == Action.MODIFY:
                if price == old_price and size <= old_size:
                    queue[pos] = (oid, size)  # keeps its place
                else:
                    self._remove(oid, pos)
                    self._insert(old_side, price, oid, size)
            else:
                # An aggregate is debited by `size` for every cancel and execution: one unknown
                # order's full cancel is only a part of the total. A known order's full cancel
                # must match what it has left.
                if size > old_size:
                    raise fail("negative depth")
                if action == Action.CANCEL_FULL and oid > 0 and size != old_size:
                    raise fail("full cancel size mismatch")
                if size == old_size:
                    self._remove(oid, pos)
                else:
                    queue[pos] = (oid, old_size - size)
        else:
            raise fail("unknown action")

        bids, asks = self._levels[BID], self._levels[ASK]
        if bids and asks and max(bids) >= min(asks):
            raise fail("crossed book")

    def l1(self) -> tuple[int, int, int, int]:
        """Best bid, best ask, bid size, ask size. An empty side is price 0, size 0."""
        bid_px, bid_sz, ask_px, ask_sz = (int(x) for x in self.top_n(1)[0])
        return bid_px, ask_px, bid_sz, ask_sz

    def top_n(self, n: int) -> NDArray[np.int64]:
        """(n, 4) array of bid_px, bid_sz, ask_px, ask_sz, best first; empty levels are (0, 0)."""
        out = np.zeros((n, 4), dtype=np.int64)
        for side, col in ((BID, 0), (ASK, 2)):
            prices = sorted(self._levels[side], reverse=side == BID)[:n]
            for row, price in enumerate(prices):
                out[row, col] = price
                out[row, col + 1] = sum(size for _, size in self._levels[side][price])
        return out

    def level_orders(self, side: int, price: int) -> list[tuple[int, int]]:
        """Copy of the level's FIFO as [(order_id, size)], front first."""
        return list(self._levels[side].get(price, []))

    def prices(self, side: int) -> list[int]:
        """Prices of the non-empty levels on one side, in no particular order."""
        return list(self._levels[side])

    def find(self, oid: int) -> tuple[int, int, int] | None:
        """(side, price, remaining size) of a resting order, or None if it is not in the book."""
        if oid not in self._where:
            return None
        side, price = self._where[oid]
        size = next(size for queued_id, size in self._levels[side][price] if queued_id == oid)
        return side, price, size

    def _insert(self, side: int, price: int, oid: int, size: int) -> None:
        queue = self._levels[side].setdefault(price, [])
        queue.insert(0 if oid < 0 else len(queue), (oid, size))
        self._where[oid] = (side, price)

    def _remove(self, oid: int, pos: int) -> None:
        side, price = self._where.pop(oid)
        queue = self._levels[side][price]
        del queue[pos]
        if not queue:
            del self._levels[side][price]


@dataclass
class _BotOrder:
    """One live bot order.

    `hist_ahead` is only the HISTORICAL (shadow) volume ahead of the order. Bot volume ahead is
    never stored: bot positions are known exactly, so it is summed when needed. The reported
    volume_ahead is the two added together.
    """

    bot: int
    side: int
    price: int
    remaining: int
    hist_ahead: int
    active_from_ns: int
    order_ref: int
    join_seq: int  # position in time, compared with the sequence numbers of shadow orders


# (ts_ns, bot, side, kind, price_ticks, size, order_ref): OP_DTYPE field order
_Op = tuple[int, int, int, int, int, int, int]


class ReferenceKernel(Kernel):
    """Bot overlay over a `ReferenceBook`: ops, the residual sweep and the queue models.

    Time order (design "Latency"): an op takes effect at its own ts_ns (the Simulator has already
    added the latency). At equal ts_ns, historical events go before ops, so an order cannot be hit
    by an event at its exact activation instant.

    Events must arrive with agg_group filled (engine._aggressor); ops at equal ts_ns apply in
    array order.
    """

    def __init__(self, params: KernelParams, book: ReferenceBook | None = None) -> None:
        self._params = params
        self._book = book if book is not None else ReferenceBook()
        self._orders: list[_BotOrder] = []  # arrival order, which is also queue order
        self._ops: list[_Op] = []  # not yet due
        # One counter for arrivals of shadow orders and of bot orders. A shadow order without a
        # number was already in the book when the kernel got it, so it is ahead of every bot.
        self._seq = 0
        self._shadow_seq: dict[int, int] = {}
        # Visible aggressor in progress: its (ts_ns, agg_group), the size not yet used up, and
        # the worst price level it has walked.
        self._group: tuple[int, int] | None = None
        self._residual = 0
        self._walked: int | None = None
        # N16: best-level depth already taken, per side, at time _take_ts.
        self._take_ts: int | None = None
        self._taken: dict[int, int] = {BID: 0, ASK: 0}
        self._fills: list[tuple[int, int, int, int, int, int, bool, int, int]] = []

    # ----------------------------------------------------------------- protocol

    def run(
        self, events: NDArray[Any], start: int, until_ts: int, ops: NDArray[Any]
    ) -> tuple[int, NDArray[Any]]:
        """Process events and ops with ts_ns <= until_ts. Return (next event idx, fills).

        Ops later than until_ts are kept for a later call.
        """
        self._fills = []
        self._ops.extend(
            (
                int(op["ts_ns"]),
                int(op["bot"]),
                int(op["side"]),
                int(op["kind"]),
                int(op["price_ticks"]),
                int(op["size"]),
                int(op["order_ref"]),
            )
            for op in ops
        )
        self._ops.sort(key=lambda op: op[0])  # stable: array order is kept at equal ts

        idx = start
        done_ops = 0
        while True:
            event_ts = int(events[idx]["ts_ns"]) if idx < len(events) else None
            if event_ts is not None and event_ts > until_ts:
                event_ts = None
            op = self._ops[done_ops] if done_ops < len(self._ops) else None
            if op is not None and op[0] > until_ts:
                op = None

            if event_ts is not None and (op is None or event_ts <= op[0]):
                self._on_event(events, idx)
                idx += 1
            elif op is not None:
                self._on_op(op, idx)
                done_ops += 1
            else:
                break
        del self._ops[:done_ops]
        return idx, np.array(self._fills, dtype=FILL_DTYPE)

    def l1(self) -> tuple[int, int, int, int]:
        """Shadow bid, ask, bid_size, ask_size."""
        return self._book.l1()

    def top_n(self, n: int) -> NDArray[Any]:
        """(n, 4) shadow book: bid_px, bid_sz, ask_px, ask_sz."""
        return self._book.top_n(n)

    def bot_orders(self) -> NDArray[Any]:
        """ORDER_DTYPE array of live bot orders, in arrival order."""
        rows = [
            (
                o.bot,
                o.side,
                o.price,
                o.remaining,
                self._volume_ahead(o),
                o.active_from_ns,
                o.order_ref,
            )
            for o in self._orders
        ]
        return np.array(rows, dtype=ORDER_DTYPE)

    # ----------------------------------------------------------------- helpers

    def _level(self, side: int, price: int) -> list[_BotOrder]:
        """Bot orders at one price, in queue order."""
        return [o for o in self._orders if o.side == side and o.price == price]

    def _depth(self, side: int, price: int) -> int:
        return sum(size for _, size in self._book.level_orders(side, price))

    def _bots_ahead(self, order: _BotOrder) -> int:
        level = self._level(order.side, order.price)
        return sum(o.remaining for o in level if o.join_seq < order.join_seq)

    def _volume_ahead(self, order: _BotOrder) -> int:
        # done_when "front = 0": under the front model the reported value is always 0, even
        # though bots still fill in arrival order among themselves.
        if self._params.queue_model == Q_FRONT:
            return 0
        return order.hist_ahead + self._bots_ahead(order)

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _fill(
        self,
        order: _BotOrder,
        size: int,
        ts_ns: int,
        event_idx: int,
        agg_group: int,
    ) -> None:
        """Record a passive (maker) fill; a fully filled order leaves the book."""
        self._fills.append(
            (
                ts_ns,
                event_idx,
                order.bot,
                order.side,  # the bot's side
                order.price,
                size,
                True,
                agg_group,
                order.order_ref,
            )
        )
        order.remaining -= size
        if order.remaining == 0:
            self._orders.remove(order)

    def _check_hist_ahead(self, order: _BotOrder, event_idx: int) -> None:
        if order.hist_ahead < 0:
            raise InvariantError(
                event_idx,
                {
                    "reason": "negative volume_ahead",
                    "bot": order.bot,
                    "side": order.side,
                    "price_ticks": order.price,
                    "volume_ahead": order.hist_ahead,
                },
            )

    # ----------------------------------------------------------------- events

    def _on_event(self, events: NDArray[Any], idx: int) -> None:
        ev = events[idx]
        action = int(ev["action"])
        if action == Action.EXEC_VISIBLE:
            # The bots are swept first, against the depth as it was before the execution.
            # Q1: the shadow book then applies the full historical execution, and nothing clamps.
            self._sweep_visible(events, idx)
            self._book.apply(ev, idx)
        elif action == Action.EXEC_HIDDEN:
            self._sweep_hidden(ev, idx)
        elif action in (Action.CANCEL_PARTIAL, Action.CANCEL_FULL, Action.MODIFY):
            self._on_depth_change(ev, idx)
        elif action == Action.CLEAR:
            self._on_clear(ev, idx)
        else:
            # ADD and HALT. A passive ADD never fills a bot, even if it crosses a bot quote
            # (design "Divergence policy": only aggressor flow fills bots).
            self._book.apply(ev, idx)
            if action == Action.ADD:
                self._on_add(ev)

    def _on_add(self, ev: np.void) -> None:
        """Number the new shadow order, and move bots back behind a revealed aggregate."""
        oid = int(ev["order_id"])
        self._shadow_seq[oid] = self._next_seq()
        # Q6 and section f: aggregate (negative-ID) depth predates every known order, so depth
        # revealed by a LOBSTER resync goes ahead of a bot already at the level. The front model
        # keeps nothing ahead (done_when "front = 0").
        if oid < 0 and self._params.queue_model != Q_FRONT:
            for order in self._level(int(ev["side"]), int(ev["price_ticks"])):
                order.hist_ahead += int(ev["size"])

    def _sweep_visible(self, events: NDArray[Any], idx: int) -> None:
        """The one sweep rule (design "Queue position"), shared by every queue model.

        The aggressor is the whole agg_group. It walks price levels from the best down to the
        price of the current execution row, each level once. So bots at better prices fill first,
        and the group's limit price (its worst execution) bounds which bots can fill.
        """
        ev = events[idx]
        ts_ns, side, price = int(ev["ts_ns"]), int(ev["side"]), int(ev["price_ticks"])
        agg_group = int(ev["agg_group"])
        if agg_group < 0:
            raise InvariantError(idx, {"reason": "execution without an agg_group"})

        if self._group != (ts_ns, agg_group):
            # New aggressor. Its size is the sum of its executions, which all share ts_ns.
            self._group = (ts_ns, agg_group)
            self._walked = None
            self._residual = 0
            i = idx
            while i < len(events) and int(events[i]["ts_ns"]) == ts_ns:
                if int(events[i]["agg_group"]) == agg_group:
                    self._residual += int(events[i]["size"])
                i += 1

        # `side * price` is larger for a better price on either side (BID=+1, ASK=-1).
        walked = self._walked
        if walked is not None and side * price >= side * walked:
            return  # this level has been walked already
        prices = set(self._book.prices(side)) | {o.price for o in self._orders if o.side == side}
        for level_price in sorted(prices, key=lambda q: side * q, reverse=True):
            if side * level_price < side * price:
                break
            if walked is None or side * level_price < side * walked:
                self._sweep_level(side, level_price, ts_ns, idx, agg_group)
        self._walked = price

    def _sweep_level(self, side: int, price: int, ts_ns: int, idx: int, agg_group: int) -> None:
        """Apply the residual to one level in queue order.

        Order: historical volume ahead of the first bot, that bot, historical volume up to the
        next bot, that bot, ..., then the historical depth behind.
        """
        level = self._level(side, price)
        depth = self._depth(side, price)
        used = 0  # historical volume at this level that the residual has passed through
        for order in level:
            passed = min(self._residual, max(0, order.hist_ahead - used))
            used += passed
            self._residual -= passed
            size = min(self._residual, order.remaining)
            if size > 0:
                self._residual -= size
                self._fill(order, size, ts_ns, idx, agg_group)
        self._residual -= min(self._residual, max(0, depth - used))
        for order in level:
            order.hist_ahead = max(0, order.hist_ahead - used)

    def _sweep_hidden(self, ev: np.void, idx: int) -> None:
        """Section f: a hidden execution fills bots at or better than its price.

        Price priority, then arrival order. Historical volume ahead is ignored and left as it is,
        and the shadow book is not touched. A bot behind a filled bot still moves up by that fill,
        because bot volume ahead is summed from the live orders. Each row uses its own size.
        """
        side, price, residual = int(ev["side"]), int(ev["price_ticks"]), int(ev["size"])
        eligible = [o for o in self._orders if o.side == side and side * o.price >= side * price]
        eligible.sort(key=lambda o: (-side * o.price, o.join_seq))
        for order in eligible:
            size = min(residual, order.remaining)
            if size == 0:
                break
            residual -= size
            self._fill(order, size, int(ev["ts_ns"]), idx, int(ev["agg_group"]))

    def _on_depth_change(self, ev: np.void, idx: int) -> None:
        """Cancel or modify: apply it to the shadow book, then move bots at the old level.

        A modify that moves price or grows the size loses priority: the old order leaves its
        place and a new one joins the back.
        """
        oid = int(ev["order_id"])
        before = self._book.find(oid)
        if before is None:
            self._book.apply(ev, idx)  # raises: missing order ID
            return
        side, price, old_size = before
        old_depth = self._depth(side, price)
        old_seq = self._shadow_seq.get(oid, -1)

        self._book.apply(ev, idx)

        after = self._book.find(oid)
        new_depth = self._depth(side, price)
        lost_priority = int(ev["action"]) == Action.MODIFY and (
            int(ev["price_ticks"]) != price or int(ev["size"]) > old_size
        )
        if lost_priority:
            self._shadow_seq[oid] = self._next_seq()

        # Section f: the order's position is known only with IDs and for a real (positive) ID.
        known = self._params.id_aware and oid > 0
        if known:
            # what left its old place in the queue
            left = old_size if lost_priority or after is None else old_size - after[2]
        else:
            left = old_depth - new_depth  # only the net change of the level is visible
        if left <= 0 or self._params.queue_model == Q_FRONT:
            return

        for order in self._level(side, price):
            if known:
                # Exact FIFO (design, MBO `back`): advance only if the order was ahead.
                if old_seq < order.join_seq:
                    order.hist_ahead = max(0, order.hist_ahead - left)
            elif self._params.queue_model == Q_PROB:
                # N8, design "Probabilistic update" and Q6: sa -= floor(c * (sa / S)**n), with
                # sa the SHADOW volume ahead and S the shadow depth before the cancel. Bots are
                # excluded, so a bot updates the same way alone or in the Arena.
                # max() keeps x <= 1 when sa still counts volume that bots absorbed (Q1).
                # Python ints are exact; a fixed-width twin must avoid overflow here.
                sa, n = order.hist_ahead, self._params.prob_power
                order.hist_ahead = max(0, sa - left * sa**n // max(sa, old_depth) ** n)
            # Otherwise `back` on unknown volume: a cancel never advances the bot.

            # Q1 clamp and Q6: the shadow part of volume_ahead never exceeds the shadow depth
            # ahead, after cancels and modifies only. Bot volume ahead is exact and separate.
            if known:
                bound = sum(
                    size
                    for queued_id, size in self._book.level_orders(side, price)
                    if queued_id < 0 or self._shadow_seq.get(queued_id, -1) < order.join_seq
                )
            else:
                bound = new_depth  # position unknown: all the level's shadow depth
            order.hist_ahead = min(order.hist_ahead, bound)
            self._check_hist_ahead(order, idx)

    def _on_clear(self, ev: np.void, idx: int) -> None:
        """Clear the shadow book (bot orders stay, and bot volume ahead stays exact)."""
        self._book.apply(ev, idx)
        self._shadow_seq = {}
        for order in self._orders:
            # design "Clamp": a bot never waits behind volume that no longer exists
            order.hist_ahead = 0

    # ----------------------------------------------------------------- ops

    def _on_op(self, op: _Op, idx: int) -> None:
        ts_ns, bot, side, kind, price, size, order_ref = op

        def fail(reason: str) -> InvariantError:
            state: dict[str, object] = {"reason": reason, "op": op}
            return InvariantError(idx, state)

        if side not in (BID, ASK):
            raise fail("unknown side")
        if kind == OP_CANCEL:
            # A cancel that arrives after the order has filled finds nothing: no-op.
            self._orders = [
                o for o in self._orders if not (o.bot == bot and o.order_ref == order_ref)
            ]
            return
        if kind not in (OP_NEW, OP_TAKE):
            raise fail("unknown op kind")
        if size <= 0:
            raise fail("non-positive size")

        if kind == OP_NEW:
            if any(o.bot == bot and o.side == side for o in self._orders):
                raise fail("bot already has a live order on this side")
            # design "Queue position": front joins with nothing ahead; back and probabilistic
            # join behind all shadow depth (and behind the bots already there).
            hist = 0 if self._params.queue_model == Q_FRONT else self._depth(side, price)
            order = _BotOrder(bot, side, price, size, hist, ts_ns, order_ref, self._next_seq())
            self._check_hist_ahead(order, idx)
            self._orders.append(order)
        else:
            self._take(op, idx)

    def _take(self, op: _Op, idx: int) -> None:
        """N16: a marketable order fills only at the opposite shadow best, as taker.

        It does not walk the book and never rests. Takes at the same ts_ns share that best-level
        depth in op order. The shadow book is not consumed, so nothing carries to a later ts.
        The fill's event_idx is the last event applied before the op (-1 if none).
        """
        ts_ns, bot, side, _, _, size, order_ref = op
        bid, ask, bid_size, ask_size = self._book.l1()
        price, depth = (ask, ask_size) if side == BID else (bid, bid_size)
        if self._take_ts != ts_ns:
            self._take_ts = ts_ns
            self._taken = {BID: 0, ASK: 0}
        filled = min(size, depth - self._taken[side])
        if filled <= 0:
            return
        self._taken[side] += filled
        self._fills.append((ts_ns, idx - 1, bot, side, price, filled, False, -1, order_ref))
