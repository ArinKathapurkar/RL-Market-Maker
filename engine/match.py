"""Numba matching kernel: the fast twin of `engine.reference.ReferenceKernel`.

The rules, and their sources, are documented in `engine.reference`; this module produces the same
fills, bot order state and invariant errors over the `engine.book` array book. Only the layout and
the work needed to make it fast are commented here.

State between `run` calls:

* the shadow book (`BookState`);
* `meta`, the scalar state (see the indices below);
* `shadow_seq`, the arrival number of the order in each book slot (bots compare it with their own);
* `orders`, one row per live bot order, in arrival order;
* the ops that are not yet due, kept on the Python side.
"""

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from engine._types import (
    FILL_DTYPE,
    OP_CANCEL,
    OP_DTYPE,
    OP_NEW,
    OP_TAKE,
    ORDER_DTYPE,
    Q_FRONT,
    Q_PROB,
    Kernel,
    KernelParams,
)
from engine.book import (
    _ASK_ROW,  # pyright: ignore[reportPrivateUsage]
    _BEST,  # pyright: ignore[reportPrivateUsage]
    _BID_ROW,  # pyright: ignore[reportPrivateUsage]
    _N_LEVELS,  # pyright: ignore[reportPrivateUsage]
    _PRICE_LO,  # pyright: ignore[reportPrivateUsage]
    _REASONS,  # pyright: ignore[reportPrivateUsage]
    BookState,
    _probe,  # pyright: ignore[reportPrivateUsage]
    book_apply,
    book_top_n,
    new_book,
)
from rlmm.data.schema import ASK, BID, Action
from rlmm.errors import InvariantError

_ADD = int(Action.ADD)
_CANCEL_PARTIAL = int(Action.CANCEL_PARTIAL)
_CANCEL_FULL = int(Action.CANCEL_FULL)
_MODIFY = int(Action.MODIFY)
_EXEC_VISIBLE = int(Action.EXEC_VISIBLE)
_EXEC_HIDDEN = int(Action.EXEC_HIDDEN)
_CLEAR = int(Action.CLEAR)

# indices into meta
_FRONT = 0  # queue model is front
_PROB = 1  # queue model is probabilistic
_ID_AWARE = 2
_POWER = 3
_N_ORDERS = 4
_N_FILLS = 5  # of the current run call
_SEQ = 6  # arrival counter shared by shadow and bot orders
_HAS_GROUP = 7  # a visible aggressor is in progress: its ts, group, unused size and walked level
_GROUP_TS = 8
_GROUP = 9
_RESIDUAL = 10
_HAS_WALKED = 11
_WALKED = 12
_HAS_TAKE = 13  # best-level depth already taken at _TAKE_TS
_TAKE_TS = 14
_TAKEN_BID = 15
_TAKEN_ASK = 16
_META_SIZE = 17

# columns of orders
_BOT = 0
_SIDE = 1
_PRICE = 2
_REMAINING = 3
_HIST = 4  # SHADOW volume ahead; bot volume ahead is summed when needed
_ACTIVE_FROM = 5
_REF = 6
_JOIN = 7
_ORDER_COLS = 8

_FILL_COLS = 9  # FILL_DTYPE field order

# kernel error codes, above the book's
_ERR_SIZE = 1  # the book's code for "non-positive size"
_ERR_SIDE = 3  # the book's code for "unknown side"
_ERR_AHEAD = 101
_ERR_NO_GROUP = 102
_ERR_OP_KIND = 103
_ERR_SECOND_NEW = 104

_KERNEL_REASONS = {
    **_REASONS,
    _ERR_AHEAD: "negative volume_ahead",
    _ERR_NO_GROUP: "execution without an agg_group",
    _ERR_OP_KIND: "unknown op kind",
    _ERR_SECOND_NEW: "bot already has a live order on this side",
}

_NO_BOUND = 1 << 62  # above every price key (side * price)
# largest depth for which the int64 forms of c * a**n // d**n cannot overflow (n <= 2, c, a <= d)
_MAX_SMALL_DEPTH = 3_000_000_000
_LIMB_BITS = 31
_LIMB_MASK = (1 << _LIMB_BITS) - 1


# ----------------------------------------------------------------- exact c * (a / d)**n


@njit(cache=True)
def _big_mul(x: NDArray[np.int64], f: int) -> NDArray[np.int64]:
    """x * f for a little-endian base 2**31 number and 0 <= f < 2**63."""
    out = np.zeros(x.shape[0], dtype=np.int64)
    for k in range(3):
        part = (f >> (k * _LIMB_BITS)) & _LIMB_MASK
        if part == 0:
            continue
        carry = 0
        for i in range(x.shape[0] - k):
            total = out[i + k] + x[i] * part + carry
            out[i + k] = total & _LIMB_MASK
            carry = total >> _LIMB_BITS
    return out


@njit(cache=True)
def _big_scaled(first: int, base: int, n: int) -> NDArray[np.int64]:
    """first * base**n."""
    out = np.zeros(3 * (n + 1) + 1, dtype=np.int64)
    out[0] = 1
    out = _big_mul(out, first)
    for _ in range(n):
        out = _big_mul(out, base)
    return out


@njit(cache=True)
def _big_le(x: NDArray[np.int64], y: NDArray[np.int64]) -> bool:
    for i in range(x.shape[0] - 1, -1, -1):
        if x[i] != y[i]:
            return x[i] < y[i]
    return True


@njit(cache=True)
def _scaled_floor(c: int, a: int, d: int, n: int) -> int:
    """floor(c * a**n / d**n), exact, for 0 <= c, 0 <= a <= d and d > 0."""
    if n <= 0 or a == d:
        return c
    if d <= _MAX_SMALL_DEPTH and c <= d:
        if n == 1:
            return c * a // d
        if n == 2:
            q = c * a // d
            r = c * a % d
            return (q * a + r * a // d) // d
    # general case: binary search the quotient, which is at most c, in wide integers
    target = _big_scaled(c, a, n)
    lo = 0
    hi = c
    while lo < hi:
        mid = hi - (hi - lo) // 2
        if _big_le(_big_scaled(mid, d, n), target):
            lo = mid
        else:
            hi = mid - 1
    return lo


# ----------------------------------------------------------------- book and order helpers


@njit(cache=True)
def _row(side: int) -> int:
    return _BID_ROW if side == BID else _ASK_ROW


@njit(cache=True)
def _depth(book: BookState, side: int, price: int) -> int:
    i = price - book.meta[_PRICE_LO]
    if (side != BID and side != ASK) or not 0 <= i < book.level_qty.shape[1]:
        return 0
    return book.level_qty[_row(side), i]


@njit(cache=True)
def _book_sum(book: BookState, side: int, key_lo: int, key_hi: int, limit: int) -> int:
    """Shadow depth of the levels with key_lo <= side * price < key_hi, stopping once >= limit."""
    row = _row(side)
    total = 0
    if book.meta[_N_LEVELS + row] == 0:
        return total
    price_lo = book.meta[_PRICE_LO]
    best = book.meta[_BEST + row]
    if side == BID:
        i = min(best, key_hi - 1 - price_lo)
        end = max(0, key_lo - price_lo)
        while i >= end and total < limit:
            total += book.level_qty[row, i]
            i -= 1
    else:
        i = max(best, -key_hi + 1 - price_lo)
        end = min(book.level_qty.shape[1] - 1, -key_lo - price_lo)
        while i <= end and total < limit:
            total += book.level_qty[row, i]
            i += 1
    return total


@njit(cache=True)
def _compact(meta: NDArray[np.int64], orders: NDArray[np.int64]) -> None:
    """Drop the orders with nothing left, keeping arrival order."""
    kept = 0
    for k in range(meta[_N_ORDERS]):
        if orders[k, _REMAINING] != 0:
            if kept != k:
                orders[kept] = orders[k]
            kept += 1
    meta[_N_ORDERS] = kept


@njit(cache=True)
def _add_fill(
    meta: NDArray[np.int64],
    fills: NDArray[np.int64],
    ts_ns: int,
    event_idx: int,
    bot: int,
    side: int,
    price: int,
    size: int,
    maker: int,
    agg_group: int,
    order_ref: int,
) -> None:
    n = meta[_N_FILLS]
    fills[n, 0] = ts_ns
    fills[n, 1] = event_idx
    fills[n, 2] = bot
    fills[n, 3] = side
    fills[n, 4] = price
    fills[n, 5] = size
    fills[n, 6] = maker
    fills[n, 7] = agg_group
    fills[n, 8] = order_ref
    meta[_N_FILLS] = n + 1


@njit(cache=True)
def _fill(
    meta: NDArray[np.int64],
    orders: NDArray[np.int64],
    fills: NDArray[np.int64],
    k: int,
    size: int,
    ts_ns: int,
    event_idx: int,
    agg_group: int,
) -> None:
    """Passive fill of order k; the caller compacts afterwards."""
    _add_fill(
        meta,
        fills,
        ts_ns,
        event_idx,
        orders[k, _BOT],
        orders[k, _SIDE],
        orders[k, _PRICE],
        size,
        1,
        agg_group,
        orders[k, _REF],
    )
    orders[k, _REMAINING] -= size


# ----------------------------------------------------------------- events


@njit(cache=True)
def _sweep_level(
    book: BookState,
    meta: NDArray[np.int64],
    orders: NDArray[np.int64],
    fills: NDArray[np.int64],
    side: int,
    price: int,
    ts_ns: int,
    idx: int,
    agg_group: int,
) -> None:
    residual = meta[_RESIDUAL]
    depth = _depth(book, side, price)
    used = 0
    n = meta[_N_ORDERS]
    for k in range(n):
        if orders[k, _SIDE] != side or orders[k, _PRICE] != price:
            continue
        passed = min(residual, max(0, orders[k, _HIST] - used))
        used += passed
        residual -= passed
        size = min(residual, orders[k, _REMAINING])
        if size > 0:
            residual -= size
            _fill(meta, orders, fills, k, size, ts_ns, idx, agg_group)
    residual -= min(residual, max(0, depth - used))
    for k in range(n):
        if orders[k, _SIDE] == side and orders[k, _PRICE] == price:
            orders[k, _HIST] = max(0, orders[k, _HIST] - used)
    meta[_RESIDUAL] = residual


@njit(cache=True)
def _sweep_visible(
    book: BookState,
    meta: NDArray[np.int64],
    orders: NDArray[np.int64],
    fills: NDArray[np.int64],
    events: NDArray[Any],
    idx: int,
) -> int:
    ts_ns = events[idx]["ts_ns"]
    side = int(events[idx]["side"])
    price = events[idx]["price_ticks"]
    agg_group = events[idx]["agg_group"]
    if agg_group < 0:
        return _ERR_NO_GROUP

    if meta[_HAS_GROUP] == 0 or meta[_GROUP_TS] != ts_ns or meta[_GROUP] != agg_group:
        meta[_HAS_GROUP] = 1
        meta[_GROUP_TS] = ts_ns
        meta[_GROUP] = agg_group
        meta[_HAS_WALKED] = 0
        total = 0
        i = idx
        while i < events.shape[0] and events[i]["ts_ns"] == ts_ns:
            if events[i]["agg_group"] == agg_group:
                total += events[i]["size"]
            i += 1
        meta[_RESIDUAL] = total

    key_hi = _NO_BOUND
    if meta[_HAS_WALKED] != 0:
        key_hi = side * meta[_WALKED]
        if side * price >= key_hi:
            return 0  # this level has been walked already
    meta[_HAS_WALKED] = 1
    meta[_WALKED] = price
    if side != BID and side != ASK:
        return 0

    # Walk from the best price down to this one, jumping from one bot level to the next and
    # consuming the shadow depth in between.
    key_lo = side * price
    while meta[_RESIDUAL] > 0:
        found = False
        bot_key = 0
        for k in range(meta[_N_ORDERS]):
            if orders[k, _SIDE] != side:
                continue
            key = side * orders[k, _PRICE]
            if key_lo <= key < key_hi and (not found or key > bot_key):
                found = True
                bot_key = key
        lower = bot_key + 1 if found else key_lo
        residual = meta[_RESIDUAL]
        meta[_RESIDUAL] = residual - min(residual, _book_sum(book, side, lower, key_hi, residual))
        if not found:
            break
        _sweep_level(book, meta, orders, fills, side, side * bot_key, ts_ns, idx, agg_group)
        key_hi = bot_key
    _compact(meta, orders)
    return 0


@njit(cache=True)
def _sweep_hidden(
    meta: NDArray[np.int64],
    orders: NDArray[np.int64],
    fills: NDArray[np.int64],
    ts_ns: int,
    side: int,
    price: int,
    residual: int,
    idx: int,
    agg_group: int,
) -> None:
    while True:
        # best price first, then arrival order (the row order)
        pick = -1
        pick_key = 0
        for k in range(meta[_N_ORDERS]):
            if orders[k, _SIDE] != side or orders[k, _REMAINING] == 0:
                continue
            key = side * orders[k, _PRICE]
            if key >= side * price and (pick < 0 or key > pick_key):
                pick = k
                pick_key = key
        if pick < 0:
            break
        size = min(residual, orders[pick, _REMAINING])
        if size == 0:
            break
        residual -= size
        _fill(meta, orders, fills, pick, size, ts_ns, idx, agg_group)
    _compact(meta, orders)


@njit(cache=True)
def _apply(book: BookState, events: NDArray[Any], idx: int) -> int:
    return book_apply(
        book,
        events[idx]["ts_ns"],
        int(events[idx]["side"]),
        events[idx]["price_ticks"],
        events[idx]["size"],
        events[idx]["order_id"],
        int(events[idx]["action"]),
        idx,
    )


@njit(cache=True)
def _on_depth_change(
    book: BookState,
    meta: NDArray[np.int64],
    shadow_seq: NDArray[np.int64],
    orders: NDArray[np.int64],
    events: NDArray[Any],
    idx: int,
) -> int:
    oid = events[idx]["order_id"]
    slot = book.table[_probe(book, oid)] - 1
    if slot < 0:
        return _apply(book, events, idx)  # fails: missing order ID (or a bad size)
    side = BID if book.order_row[slot] == _BID_ROW else ASK
    price = int(book.order_price[slot])
    old_size = int(book.order_size[slot])
    old_depth = _depth(book, side, price)
    old_seq = shadow_seq[slot]

    code = _apply(book, events, idx)
    if code != 0:
        return code

    resting = book.table[_probe(book, oid)] != 0
    new_depth = _depth(book, side, price)
    lost_priority = int(events[idx]["action"]) == _MODIFY and (
        events[idx]["price_ticks"] != price or events[idx]["size"] > old_size
    )
    if lost_priority:
        meta[_SEQ] += 1
        shadow_seq[slot] = meta[_SEQ]

    known = meta[_ID_AWARE] != 0 and oid > 0
    if known:
        left = old_size
        if resting and not lost_priority:
            left = old_size - int(book.order_size[slot])
    else:
        left = old_depth - new_depth
    if left <= 0 or meta[_FRONT] != 0:
        return 0

    for k in range(meta[_N_ORDERS]):
        if orders[k, _SIDE] != side or orders[k, _PRICE] != price:
            continue
        join = orders[k, _JOIN]
        ahead = orders[k, _HIST]
        if known:
            if old_seq < join:
                ahead = max(0, ahead - left)
        elif meta[_PROB] != 0:
            dec = _scaled_floor(left, ahead, max(ahead, old_depth), meta[_POWER])
            ahead = max(0, ahead - dec)

        bound = new_depth
        if known and new_depth > 0:
            # Positive IDs queue in arrival order behind all aggregates, so the shadow orders
            # that arrived after the bot are exactly a suffix of the level's FIFO.
            link = book.level_tail[_row(side), price - book.meta[_PRICE_LO]]
            while link != 0 and book.order_id[link - 1] >= 0 and shadow_seq[link - 1] >= join:
                bound -= book.order_size[link - 1]
                link = book.order_prev[link - 1]
        ahead = min(ahead, bound)
        orders[k, _HIST] = ahead
        if ahead < 0:
            return _ERR_AHEAD
    return 0


@njit(cache=True)
def _on_event(
    book: BookState,
    meta: NDArray[np.int64],
    shadow_seq: NDArray[np.int64],
    orders: NDArray[np.int64],
    fills: NDArray[np.int64],
    events: NDArray[Any],
    idx: int,
) -> int:
    action = int(events[idx]["action"])
    if action == _EXEC_VISIBLE:
        code = _sweep_visible(book, meta, orders, fills, events, idx)
        if code != 0:
            return code
        return _apply(book, events, idx)
    if action == _EXEC_HIDDEN:
        _sweep_hidden(
            meta,
            orders,
            fills,
            events[idx]["ts_ns"],
            int(events[idx]["side"]),
            events[idx]["price_ticks"],
            events[idx]["size"],
            idx,
            events[idx]["agg_group"],
        )
        return 0
    if action in (_CANCEL_PARTIAL, _CANCEL_FULL, _MODIFY):
        return _on_depth_change(book, meta, shadow_seq, orders, events, idx)

    code = _apply(book, events, idx)
    if code != 0:
        return code
    if action == _CLEAR:
        for k in range(meta[_N_ORDERS]):
            orders[k, _HIST] = 0
    elif action == _ADD:
        oid = events[idx]["order_id"]
        meta[_SEQ] += 1
        shadow_seq[book.table[_probe(book, oid)] - 1] = meta[_SEQ]
        if oid < 0 and meta[_FRONT] == 0:  # revealed aggregate depth goes ahead of bots
            side = int(events[idx]["side"])
            price = events[idx]["price_ticks"]
            for k in range(meta[_N_ORDERS]):
                if orders[k, _SIDE] == side and orders[k, _PRICE] == price:
                    orders[k, _HIST] += events[idx]["size"]
    return 0


# ----------------------------------------------------------------- ops


@njit(cache=True)
def _on_op(
    book: BookState,
    meta: NDArray[np.int64],
    orders: NDArray[np.int64],
    fills: NDArray[np.int64],
    ops: NDArray[Any],
    j: int,
    idx: int,
) -> int:
    """Apply op j. The caller guarantees room for one more order and one more fill."""
    ts_ns = ops[j]["ts_ns"]
    bot = int(ops[j]["bot"])
    side = int(ops[j]["side"])
    kind = int(ops[j]["kind"])
    price = ops[j]["price_ticks"]
    size = ops[j]["size"]
    order_ref = ops[j]["order_ref"]
    n = meta[_N_ORDERS]

    if side != BID and side != ASK:
        return _ERR_SIDE
    if kind == OP_CANCEL:
        for k in range(n):
            if orders[k, _BOT] == bot and orders[k, _REF] == order_ref:
                orders[k, _REMAINING] = 0
        _compact(meta, orders)
        return 0
    if kind != OP_NEW and kind != OP_TAKE:
        return _ERR_OP_KIND
    if size <= 0:
        return _ERR_SIZE

    if kind == OP_NEW:
        for k in range(n):
            if orders[k, _BOT] == bot and orders[k, _SIDE] == side:
                return _ERR_SECOND_NEW
        meta[_SEQ] += 1
        orders[n, _BOT] = bot
        orders[n, _SIDE] = side
        orders[n, _PRICE] = price
        orders[n, _REMAINING] = size
        orders[n, _HIST] = 0 if meta[_FRONT] != 0 else _depth(book, side, price)
        orders[n, _ACTIVE_FROM] = ts_ns
        orders[n, _REF] = order_ref
        orders[n, _JOIN] = meta[_SEQ]
        if orders[n, _HIST] < 0:
            return _ERR_AHEAD
        meta[_N_ORDERS] = n + 1
        return 0

    # take: fills at the opposite shadow best only, sharing that depth with same-time takes
    row = _ASK_ROW if side == BID else _BID_ROW
    if meta[_HAS_TAKE] == 0 or meta[_TAKE_TS] != ts_ns:
        meta[_HAS_TAKE] = 1
        meta[_TAKE_TS] = ts_ns
        meta[_TAKEN_BID] = 0
        meta[_TAKEN_ASK] = 0
    if book.meta[_N_LEVELS + row] == 0:
        return 0
    best = book.meta[_BEST + row]
    taken = _TAKEN_BID if side == BID else _TAKEN_ASK
    filled = min(size, book.level_qty[row, best] - meta[taken])
    if filled <= 0:
        return 0
    meta[taken] += filled
    best_price = book.meta[_PRICE_LO] + best
    _add_fill(meta, fills, ts_ns, idx - 1, bot, side, best_price, filled, 0, -1, order_ref)
    return 0


# ----------------------------------------------------------------- loop


@njit(cache=True)
def _grow(rows: NDArray[np.int64], needed: int) -> NDArray[np.int64]:
    """A copy of `rows` with room for at least `needed` rows."""
    out = np.empty((max(needed, 2 * rows.shape[0]), rows.shape[1]), dtype=np.int64)
    out[: rows.shape[0]] = rows
    return out


@njit(cache=True)
def _run(
    book: BookState,
    meta: NDArray[np.int64],
    shadow_seq: NDArray[np.int64],
    orders: NDArray[np.int64],
    events: NDArray[Any],
    start: int,
    until_ts: int,
    ops: NDArray[Any],
) -> tuple[int, int, NDArray[np.int64], NDArray[np.int64], int, int]:
    """Merge events and ops in time order, events first at equal times.

    Returns (next event idx, ops done, orders, fills, error code, error event idx).
    """
    meta[_N_FILLS] = 0
    fills = np.empty((64, _FILL_COLS), dtype=np.int64)
    idx = start
    j = 0
    n_events = events.shape[0]
    n_ops = ops.shape[0]
    while True:
        has_event = idx < n_events and events[idx]["ts_ns"] <= until_ts
        has_op = j < n_ops and ops[j]["ts_ns"] <= until_ts
        if not has_event and not has_op:
            break
        # one event or op fills each live order at most once, or makes one take fill
        needed = meta[_N_FILLS] + meta[_N_ORDERS] + 1
        if needed > fills.shape[0]:
            fills = _grow(fills, needed)
        if has_event and (not has_op or events[idx]["ts_ns"] <= ops[j]["ts_ns"]):
            code = _on_event(book, meta, shadow_seq, orders, fills, events, idx)
            if code != 0:
                return idx, j, orders, fills, code, idx
            idx += 1
        else:
            if meta[_N_ORDERS] == orders.shape[0]:
                orders = _grow(orders, meta[_N_ORDERS] + 1)
            code = _on_op(book, meta, orders, fills, ops, j, idx)
            if code != 0:
                return idx, j, orders, fills, code, idx
            j += 1
    return idx, j, orders, fills, 0, -1


@njit(cache=True)
def _order_rows(meta: NDArray[np.int64], orders: NDArray[np.int64]) -> NDArray[np.int64]:
    """Live orders with the _HIST column replaced by the reported volume_ahead."""
    n = meta[_N_ORDERS]
    out = orders[:n].copy()
    for k in range(n):
        if meta[_FRONT] != 0:
            out[k, _HIST] = 0
            continue
        for m in range(k):  # earlier rows arrived earlier, so they are ahead
            if orders[m, _SIDE] == orders[k, _SIDE] and orders[m, _PRICE] == orders[k, _PRICE]:
                out[k, _HIST] += orders[m, _REMAINING]
    return out


class NumbaKernel(Kernel):
    """`ReferenceKernel` compiled with numba.

    `price_lo`, `price_hi` and `max_orders` bound the shadow book only; bot orders may sit at any
    price and are not counted.
    """

    def __init__(self, params: KernelParams, price_lo: int, price_hi: int, max_orders: int) -> None:
        self._book = new_book(price_lo, price_hi, max_orders)
        self._meta = np.zeros(_META_SIZE, dtype=np.int64)
        self._meta[_FRONT] = params.queue_model == Q_FRONT
        self._meta[_PROB] = params.queue_model == Q_PROB
        self._meta[_ID_AWARE] = params.id_aware
        self._meta[_POWER] = params.prob_power
        self._shadow_seq = np.zeros(max_orders, dtype=np.int64)
        self._orders = np.empty((max(1, 2 * params.n_bots), _ORDER_COLS), dtype=np.int64)
        self._ops: NDArray[Any] = np.zeros(0, dtype=OP_DTYPE)  # not yet due, sorted by ts_ns

    def run(
        self, events: NDArray[Any], start: int, until_ts: int, ops: NDArray[Any]
    ) -> tuple[int, NDArray[Any]]:
        """Process events and ops with ts_ns <= until_ts. Return (next event idx, fills).

        Ops later than until_ts are kept for a later call.

        Raises:
            InvariantError: as `ReferenceKernel.run`, and also for a shadow order priced outside
                [price_lo, price_hi] or more than `max_orders` resting shadow orders.
        """
        pending = self._ops
        if len(ops):
            pending = np.concatenate((pending, ops)) if len(pending) else ops
            ts = pending["ts_ns"]
            if np.any(ts[1:] < ts[:-1]):
                pending = pending[np.argsort(ts, kind="stable")]  # array order kept at equal ts
        idx, done, self._orders, rows, code, error_idx = _run(
            self._book,
            self._meta,
            self._shadow_seq,
            self._orders,
            events,
            start,
            until_ts,
            pending,
        )
        if code != 0:
            raise self._error(code, error_idx, events, pending, done)
        self._ops = pending[done:].copy()  # never aliases the caller's array

        rows = rows[: self._meta[_N_FILLS]]
        fills = np.empty(len(rows), dtype=FILL_DTYPE)
        for column, name in enumerate(FILL_DTYPE.names or ()):
            fills[name] = rows[:, column]
        return int(idx), fills

    def _error(
        self, code: int, event_idx: int, events: NDArray[Any], ops: NDArray[Any], done: int
    ) -> InvariantError:
        state: dict[str, object] = {"reason": _KERNEL_REASONS[code], "code": code, "l1": self.l1()}
        # The failing item is the event at event_idx or the next op; record both.
        if event_idx < len(events):
            state["event"] = events[event_idx].tolist()
        if done < len(ops):
            state["op"] = ops[done].tolist()
        return InvariantError(int(event_idx), state)

    def l1(self) -> tuple[int, int, int, int]:
        """Shadow bid, ask, bid_size, ask_size."""
        bid_px, bid_sz, ask_px, ask_sz = (int(x) for x in book_top_n(self._book, 1)[0])
        return bid_px, ask_px, bid_sz, ask_sz

    def top_n(self, n: int) -> NDArray[Any]:
        """(n, 4) shadow book: bid_px, bid_sz, ask_px, ask_sz."""
        return book_top_n(self._book, n)

    def bot_orders(self) -> NDArray[Any]:
        """ORDER_DTYPE array of live bot orders, in arrival order."""
        rows = _order_rows(self._meta, self._orders)
        out = np.empty(len(rows), dtype=ORDER_DTYPE)
        # the order columns up to _REF are in ORDER_DTYPE field order
        for column, name in enumerate(ORDER_DTYPE.names or ()):
            out[name] = rows[:, column]
        return out
