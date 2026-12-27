"""Numba array shadow book: the fast twin of `engine.reference.ReferenceBook`.

Layout (`BookState`, numpy arrays only):

* Price levels are dense arrays indexed by (side row, price - price_lo). `np.zeros` memory is
  only committed when touched, so a wide price range is cheap to create.
* Resting orders live in `max_orders` slots, linked into one FIFO per level. Links are stored as
  slot + 1, so 0 means "none" and a zeroed state is an empty book.
* order ID -> slot is an open-addressing hash table (linear probing, backward-shift deletion).
  It never grows, so `book_apply` does not allocate.
* seq numbers are book-wide: back-joiners count up, front-joiners (negative IDs) count down, so
  every level's FIFO is in ascending seq. They are not reset by CLEAR.

The semantics, including which event of an invalid stream is rejected, are `ReferenceBook`'s.
As there, the state after a rejected event is unspecified.
"""

from typing import NamedTuple

import numpy as np
from numba import njit
from numpy.typing import NDArray

from rlmm.data.schema import ASK, BID, Action
from rlmm.errors import InvariantError

_ADD = int(Action.ADD)
_CANCEL_PARTIAL = int(Action.CANCEL_PARTIAL)
_CANCEL_FULL = int(Action.CANCEL_FULL)
_MODIFY = int(Action.MODIFY)
_EXEC_VISIBLE = int(Action.EXEC_VISIBLE)
_EXEC_HIDDEN = int(Action.EXEC_HIDDEN)
_CLEAR = int(Action.CLEAR)
_HALT = int(Action.HALT)

# side rows of the level arrays
_BID_ROW = 0
_ASK_ROW = 1

# indices into BookState.meta
_PRICE_LO = 0
_FREE_HEAD = 1  # first freed slot + 1
_N_USED = 2  # slots handed out at least once
_NEXT_BACK_SEQ = 3
_NEXT_FRONT_SEQ = 4
_BEST = 5  # 5, 6: best price index per side row; meaningless while the side is empty
_N_LEVELS = 7  # 7, 8: non-empty levels per side row
_META_SIZE = 9

# book_apply return codes
_OK = 0
_ERR_SIZE = 1
_ERR_DUPLICATE = 2
_ERR_SIDE = 3
_ERR_MISSING = 4
_ERR_DEPTH = 5
_ERR_FULL_CANCEL = 6
_ERR_ACTION = 7
_ERR_CROSSED = 8
_ERR_PRICE_RANGE = 9
_ERR_CAPACITY = 10

_REASONS = {
    _ERR_SIZE: "non-positive size",
    _ERR_DUPLICATE: "duplicate order ID",
    _ERR_SIDE: "unknown side",
    _ERR_MISSING: "missing order ID",
    _ERR_DEPTH: "negative depth",
    _ERR_FULL_CANCEL: "full cancel size mismatch",
    _ERR_ACTION: "unknown action",
    _ERR_CROSSED: "crossed book",
    _ERR_PRICE_RANGE: "price outside the book's range",
    _ERR_CAPACITY: "too many resting orders",
}

_HASH_MULTIPLIER = -7046029254386353131  # 2**64 / golden ratio, as a signed int64


class BookState(NamedTuple):
    meta: NDArray[np.int64]
    level_head: NDArray[np.int32]  # (2, n_prices), slot + 1
    level_tail: NDArray[np.int32]  # (2, n_prices), slot + 1
    level_qty: NDArray[np.int64]  # (2, n_prices), total resting size
    table: NDArray[np.int32]  # hash table of slot + 1; length is a power of two
    order_id: NDArray[np.int64]  # the rest are per slot
    order_size: NDArray[np.int64]
    order_price: NDArray[np.int64]
    order_row: NDArray[np.int8]
    order_seq: NDArray[np.int64]
    order_prev: NDArray[np.int32]  # slot + 1
    order_next: NDArray[np.int32]  # slot + 1; also links the free slots


def new_book(price_lo: int, price_hi: int, max_orders: int) -> BookState:
    """Empty book for prices in [price_lo, price_hi] with at most `max_orders` resting at once."""
    if price_hi < price_lo or max_orders < 0:
        raise ValueError(
            f"bad book bounds: price_lo={price_lo}, price_hi={price_hi}, max_orders={max_orders}"
        )
    levels = (2, price_hi - price_lo + 1)
    table_size = 1 << max(3, (2 * max_orders).bit_length())  # load factor below 1/2
    meta = np.zeros(_META_SIZE, dtype=np.int64)
    meta[_PRICE_LO] = price_lo
    meta[_NEXT_FRONT_SEQ] = -1
    return BookState(
        meta=meta,
        level_head=np.zeros(levels, dtype=np.int32),
        level_tail=np.zeros(levels, dtype=np.int32),
        level_qty=np.zeros(levels, dtype=np.int64),
        table=np.zeros(table_size, dtype=np.int32),
        order_id=np.zeros(max_orders, dtype=np.int64),
        order_size=np.zeros(max_orders, dtype=np.int64),
        order_price=np.zeros(max_orders, dtype=np.int64),
        order_row=np.zeros(max_orders, dtype=np.int8),
        order_seq=np.zeros(max_orders, dtype=np.int64),
        order_prev=np.zeros(max_orders, dtype=np.int32),
        order_next=np.zeros(max_orders, dtype=np.int32),
    )


@njit(cache=True)
def _home(oid: int, mask: int) -> int:
    return ((oid * _HASH_MULTIPLIER) >> 32) & mask


@njit(cache=True)
def _probe(state: BookState, oid: int) -> int:
    """Table position holding `oid`, or the empty position where it would be inserted."""
    mask = state.table.shape[0] - 1
    pos = _home(oid, mask)
    while state.table[pos] != 0 and state.order_id[state.table[pos] - 1] != oid:
        pos = (pos + 1) & mask
    return pos


@njit(cache=True)
def _table_delete(state: BookState, pos: int) -> None:
    table = state.table
    mask = table.shape[0] - 1
    probe = pos
    while True:
        probe = (probe + 1) & mask
        entry = table[probe]
        if entry == 0:
            break
        home = _home(int(state.order_id[entry - 1]), mask)
        # move the entry into the hole unless that would put it before its home position
        if (probe - home) & mask >= (probe - pos) & mask:
            table[pos] = entry
            pos = probe
    table[pos] = 0


@njit(cache=True)
def _link(state: BookState, slot: int, row: int, price: int, size: int) -> None:
    """Join the level's FIFO: at the front for a negative ID, else at the back."""
    meta = state.meta
    i = price - meta[_PRICE_LO]
    state.order_price[slot] = price
    state.order_size[slot] = size
    state.order_row[slot] = row
    head = state.level_head[row, i]
    if head == 0:
        n_levels = meta[_N_LEVELS + row]
        best = meta[_BEST + row]
        if n_levels == 0 or (i > best if row == _BID_ROW else i < best):
            meta[_BEST + row] = i
        meta[_N_LEVELS + row] = n_levels + 1
    if state.order_id[slot] < 0:
        state.order_seq[slot] = meta[_NEXT_FRONT_SEQ]
        meta[_NEXT_FRONT_SEQ] -= 1
        state.order_prev[slot] = 0
        state.order_next[slot] = head
        if head == 0:
            state.level_tail[row, i] = slot + 1
        else:
            state.order_prev[head - 1] = slot + 1
        state.level_head[row, i] = slot + 1
    else:
        state.order_seq[slot] = meta[_NEXT_BACK_SEQ]
        meta[_NEXT_BACK_SEQ] += 1
        tail = state.level_tail[row, i]
        state.order_prev[slot] = tail
        state.order_next[slot] = 0
        if tail == 0:
            state.level_head[row, i] = slot + 1
        else:
            state.order_next[tail - 1] = slot + 1
        state.level_tail[row, i] = slot + 1
    state.level_qty[row, i] += size


@njit(cache=True)
def _unlink(state: BookState, slot: int) -> None:
    """Leave the level's FIFO, moving the side's best price if the level empties."""
    meta = state.meta
    row = state.order_row[slot]
    i = state.order_price[slot] - meta[_PRICE_LO]
    prev = state.order_prev[slot]
    nxt = state.order_next[slot]
    if prev == 0:
        state.level_head[row, i] = nxt
    else:
        state.order_next[prev - 1] = nxt
    if nxt == 0:
        state.level_tail[row, i] = prev
    else:
        state.order_prev[nxt - 1] = prev
    state.level_qty[row, i] -= state.order_size[slot]
    if state.level_head[row, i] == 0:
        meta[_N_LEVELS + row] -= 1
        if meta[_N_LEVELS + row] > 0 and i == meta[_BEST + row]:
            step = -1 if row == _BID_ROW else 1
            while state.level_head[row, i] == 0:
                i += step
            meta[_BEST + row] = i


@njit(cache=True)
def _clear(state: BookState) -> None:
    """Empty the book, touching only the levels that hold orders."""
    meta = state.meta
    for pos in range(state.table.shape[0]):
        entry = state.table[pos]
        if entry != 0:
            row = state.order_row[entry - 1]
            i = state.order_price[entry - 1] - meta[_PRICE_LO]
            state.level_head[row, i] = 0
            state.level_tail[row, i] = 0
            state.level_qty[row, i] = 0
            state.table[pos] = 0
    meta[_FREE_HEAD] = 0
    meta[_N_USED] = 0
    meta[_N_LEVELS + _BID_ROW] = 0
    meta[_N_LEVELS + _ASK_ROW] = 0


@njit(cache=True)
def book_apply(
    state: BookState,
    ev_ts: int,
    side: int,
    price: int,
    size: int,
    oid: int,
    action: int,
    event_idx: int,
) -> int:
    """Apply one event's fields; return 0, or a nonzero invariant code.

    Cancels, executions and modifies locate the order by `oid`; for MODIFY, `price` and `size`
    are the new values. `ev_ts` and `event_idx` do not affect the book.
    """
    if action in (_EXEC_HIDDEN, _HALT):
        return _OK
    if action == _CLEAR:
        _clear(state)
        return _OK
    if size <= 0:
        return _ERR_SIZE

    meta = state.meta
    price_index = price - meta[_PRICE_LO]
    in_range = 0 <= price_index < state.level_qty.shape[1]
    pos = _probe(state, oid)
    slot = state.table[pos] - 1

    if action == _ADD:
        if slot >= 0:
            return _ERR_DUPLICATE
        if side != BID and side != ASK:
            return _ERR_SIDE
        if not in_range:
            return _ERR_PRICE_RANGE
        if meta[_FREE_HEAD] != 0:
            slot = meta[_FREE_HEAD] - 1
            meta[_FREE_HEAD] = state.order_next[slot]
        elif meta[_N_USED] < state.order_id.shape[0]:
            slot = meta[_N_USED]
            meta[_N_USED] += 1
        else:
            return _ERR_CAPACITY
        state.order_id[slot] = oid
        state.table[pos] = slot + 1
        _link(state, slot, _BID_ROW if side == BID else _ASK_ROW, price, size)
    elif action in (_MODIFY, _CANCEL_PARTIAL, _CANCEL_FULL, _EXEC_VISIBLE):
        if slot < 0:
            return _ERR_MISSING
        row = state.order_row[slot]
        old_price = state.order_price[slot]
        old_size = state.order_size[slot]
        if action == _MODIFY:
            if price == old_price and size <= old_size:  # keeps its place
                state.order_size[slot] = size
                state.level_qty[row, price_index] -= old_size - size
            else:
                if not in_range:
                    return _ERR_PRICE_RANGE
                _unlink(state, slot)
                _link(state, slot, int(row), price, size)
        else:
            # aggregates (non-positive IDs) may be "fully" cancelled in parts
            if size > old_size:
                return _ERR_DEPTH
            if action == _CANCEL_FULL and oid > 0 and size != old_size:
                return _ERR_FULL_CANCEL
            if size == old_size:
                _unlink(state, slot)
                _table_delete(state, pos)
                state.order_next[slot] = meta[_FREE_HEAD]
                meta[_FREE_HEAD] = slot + 1
            else:
                state.order_size[slot] = old_size - size
                state.level_qty[row, old_price - meta[_PRICE_LO]] -= size
    else:
        return _ERR_ACTION

    if (
        meta[_N_LEVELS + _BID_ROW] > 0
        and meta[_N_LEVELS + _ASK_ROW] > 0
        and meta[_BEST + _BID_ROW] >= meta[_BEST + _ASK_ROW]
    ):
        return _ERR_CROSSED
    return _OK


@njit(cache=True)
def book_top_n(state: BookState, n: int) -> NDArray[np.int64]:
    """(n, 4) array of bid_px, bid_sz, ask_px, ask_sz, best first; empty levels are (0, 0)."""
    out = np.zeros((n, 4), dtype=np.int64)
    meta = state.meta
    for row in range(2):
        step = -1 if row == _BID_ROW else 1
        i = meta[_BEST + row]
        for k in range(min(n, meta[_N_LEVELS + row])):
            while state.level_qty[row, i] == 0:
                i += step
            out[k, 2 * row] = meta[_PRICE_LO] + i
            out[k, 2 * row + 1] = state.level_qty[row, i]
            i += step
    return out


@njit(cache=True)
def depth_ahead(state: BookState, side: int, price: int, seq: int) -> int:
    """Total size of the level's orders with a sequence number below `seq`.

    A price outside the book's range, or an empty level, holds nothing.
    """
    i = price - state.meta[_PRICE_LO]
    ahead = 0
    if (side != BID and side != ASK) or not 0 <= i < state.level_qty.shape[1]:
        return ahead
    link = state.level_head[_BID_ROW if side == BID else _ASK_ROW, i]
    while link != 0 and state.order_seq[link - 1] < seq:
        ahead += state.order_size[link - 1]
        link = state.order_next[link - 1]
    return int(ahead)


class NumbaBook:
    """Python wrapper over `BookState` with the same reading surface as `ReferenceBook`."""

    def __init__(self, price_lo: int, price_hi: int, max_orders: int) -> None:
        self.state = new_book(price_lo, price_hi, max_orders)

    def apply(self, ev: np.void, event_idx: int) -> None:
        """Apply one EVENT_DTYPE record.

        Raises:
            InvariantError: as `ReferenceBook.apply`, and also for a resting price outside the
                book's range or more than `max_orders` resting orders.
        """
        ts_ns = int(ev["ts_ns"])
        side = int(ev["side"])
        price = int(ev["price_ticks"])
        size = int(ev["size"])
        oid = int(ev["order_id"])
        action = int(ev["action"])
        code = int(book_apply(self.state, ts_ns, side, price, size, oid, action, event_idx))
        if code != _OK:
            state: dict[str, object] = {
                "reason": _REASONS[code],
                "code": code,
                "action": action,
                "side": side,
                "price_ticks": price,
                "size": size,
                "order_id": oid,
                "l1": self.l1(),
            }
            raise InvariantError(event_idx, state)

    def l1(self) -> tuple[int, int, int, int]:
        """Best bid, best ask, bid size, ask size. An empty side is price 0, size 0."""
        bid_px, bid_sz, ask_px, ask_sz = (int(x) for x in self.top_n(1)[0])
        return bid_px, ask_px, bid_sz, ask_sz

    def top_n(self, n: int) -> NDArray[np.int64]:
        return book_top_n(self.state, n)

    def level_orders(self, side: int, price: int) -> list[tuple[int, int]]:
        """The level's FIFO as [(order_id, size)], front first."""
        state = self.state
        i = price - int(state.meta[_PRICE_LO])
        if side not in (BID, ASK) or not 0 <= i < state.level_qty.shape[1]:
            return []
        orders: list[tuple[int, int]] = []
        link = int(state.level_head[_BID_ROW if side == BID else _ASK_ROW, i])
        while link != 0:
            orders.append((int(state.order_id[link - 1]), int(state.order_size[link - 1])))
            link = int(state.order_next[link - 1])
        return orders

    def seq_of(self, order_id: int) -> int:
        """FIFO sequence number of a resting order.

        Raises:
            KeyError: the order is not resting.
        """
        link = int(self.state.table[_probe(self.state, order_id)])
        if link == 0:
            raise KeyError(order_id)
        return int(self.state.order_seq[link - 1])
