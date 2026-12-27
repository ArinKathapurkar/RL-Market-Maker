"""Pure-Python reference engine: the readable oracle for the numba engine.

This file holds the shadow book: the historical orders, price level by price level, with a FIFO
queue at each level. Prices and sizes are integers (ticks and shares).
"""

import numpy as np
from numpy.typing import NDArray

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
