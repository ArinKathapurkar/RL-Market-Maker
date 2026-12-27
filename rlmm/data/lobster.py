"""LOBSTER message + orderbook CSVs -> normalized events.

Every LOBSTER quirk is handled here, so a downstream book only has to apply events:

* the book is seeded from the first orderbook row (with message 0 undone) as aggregate
  "pre-window" orders, which have negative IDs;
* a price that enters the visible top N from beyond it is resynced from that row's snapshot;
* cancels and executions of unknown order IDs are rewritten to their price's aggregate;
* LOBSTER reports nothing beyond the top N, so what was resting at a price when it dropped out
  may be stale. Until the price is visible and matches the snapshot again, volume the
  orderbook file shows as gone is cancelled. The orders that were resting at departure also
  stay uncertain: a later message may correct their size or consume them under an unknown ID.
  Every such change is logged at WARNING and counted;
* type 6 (cross) rows are dropped and logged; type 7 maps to HALT.

After the events of each message row the rebuilt top N must equal that orderbook row,
otherwise the load fails.
"""

from __future__ import annotations

import importlib
import logging
from bisect import bisect_left, insort
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from rlmm.config import load_config
from rlmm.data.schema import (
    ASK,
    BID,
    LOBSTER_TYPE_MAP,
    Action,
    dollars_to_ticks,
    empty_events,
    lobster_ts_to_ns,
)
from rlmm.errors import DataFormatError

logger = logging.getLogger(__name__)

_ASK_DUMMY = 9_999_999_999
_BID_DUMMY = -9_999_999_999
_TICK_SIZE = Decimal("0.01")  # US equities priced at $1 or more
_STORE_ROOT = Path("data") / "normalized"

# (price_ticks, size) per visible level, best first
_Levels = list[tuple[int, int]]
# (ts_ns, side, price_ticks, size, order_id, action, message row)
_Event = tuple[int, int, int, int, int, int, int]
_COUNT_KEYS = ("type6_dropped", "unknown_dropped", "purged", "corrected", "resynced")


@dataclass(frozen=True)
class LobsterDay:
    """One normalized LOBSTER day.

    Attributes:
        events: EVENT_DTYPE records in message order, seed events first.
        snapshots: int64 array of shape (n_rows, levels, 4), one entry per message row, with
            columns bid_px, bid_sz, ask_px, ask_sz in ticks and shares; empty levels are (0, 0).
        event_row: event_row[i] is the message row that produced event i (-1 for seed events).
        counts: number of each kind of adjustment made while loading: "type6_dropped",
            "unknown_dropped" (unknown ID beyond the visible levels), "purged" (stale volume
            cancelled), "corrected" (known orders resized or consumed by an unknown ID) and
            "resynced" (top-ups of prices entering the visible levels).
    """

    events: np.ndarray[tuple[int], np.dtype[np.void]]
    snapshots: NDArray[np.int64]
    event_row: NDArray[np.int64]
    counts: Mapping[str, int] = field(default_factory=dict[str, int])


@dataclass
class _Level:
    orders: dict[int, int] = field(
        default_factory=dict[int, int]
    )  # known ID -> remaining, oldest first
    aggregates: dict[int, int] = field(default_factory=dict[int, int])  # negative ID -> remaining

    def total(self) -> int:
        return sum(self.orders.values()) + sum(self.aggregates.values())


class _Rebuilder:
    """Tracks depth per price and records the normalized events."""

    def __init__(self, levels: int) -> None:
        self.levels = levels
        self.events: list[_Event] = []
        self._book: dict[int, dict[int, _Level]] = {BID: {}, ASK: {}}
        self._prices: dict[int, list[int]] = {BID: [], ASK: []}  # ascending, non-empty levels
        self._where: dict[int, tuple[int, int]] = {}  # known order ID -> (side, price)
        self._added: set[int] = set()
        self._primary: dict[tuple[int, int], int] = {}  # (side, price) -> aggregate ID
        self._next_agg = -1
        # prices that left the visible window holding volume and have not been verified since
        self._departed: set[tuple[int, int]] = set()
        # known orders that were resting at such a price when it left: their size is uncertain
        self._suspect: set[int] = set()
        self.counts: dict[str, int] = dict.fromkeys(_COUNT_KEYS, 0)

    def top(self, side: int) -> _Levels:
        prices = self._prices[side]
        best = prices[: -self.levels - 1 : -1] if side == BID else prices[: self.levels]
        return [(p, self._book[side][p].total()) for p in best]

    def _level(self, side: int, price: int) -> _Level:
        level = self._book[side].get(price)
        if level is None:
            level = self._book[side][price] = _Level()
            insort(self._prices[side], price)
        return level

    def _debit(
        self,
        ts: int,
        side: int,
        price: int,
        size: int,
        action: Action,
        row: int,
        *,
        suspect_only: bool,
        protect: int = 0,
    ) -> int:
        """Remove up to ``size`` from a level: aggregates first, then oldest known orders.

        With ``suspect_only``, the only known orders touched are uncertain ones. ``protect`` is
        an order ID that is never touched. Returns the size not removed.
        """
        level = self._book[side][price]
        for queue in (level.aggregates, level.orders):
            for oid in list(queue):
                if size == 0 or oid == protect:
                    continue
                if suspect_only and queue is level.orders and oid not in self._suspect:
                    continue
                take = min(size, queue[oid])
                kind = action
                if queue is level.orders and action == Action.CANCEL_FULL and take < queue[oid]:
                    kind = Action.CANCEL_PARTIAL  # only an aggregate can be partly "full"
                queue[oid] -= take
                if queue[oid] == 0:
                    del queue[oid]
                    self._where.pop(oid, None)
                self.events.append((ts, side, price, take, oid, kind, row))
                size -= take
        self._prune(side, price)
        return size

    def _prune(self, side: int, price: int) -> None:
        level = self._book[side].get(price)
        if level is not None and not level.orders and not level.aggregates:
            del self._book[side][price]
            self._departed.discard((side, price))
            del self._prices[side][bisect_left(self._prices[side], price)]

    def _purge(self, ts: int, side: int, price: int, excess: int, row: int, protect: int) -> int:
        """Cancel ``excess`` shares of stale volume. Returns the size left uncancelled."""
        self.counts["purged"] += 1
        logger.warning(
            "row %d: cancelling %d stale shares on side %d at price %d, which had left the top %d",
            row,
            excess,
            side,
            price,
            self.levels,
        )
        action = (
            Action.CANCEL_FULL
            if excess == self._book[side][price].total()
            else Action.CANCEL_PARTIAL
        )
        return self._debit(
            ts, side, price, excess, action, row, suspect_only=False, protect=protect
        )

    def add_aggregate(self, ts: int, side: int, price: int, size: int, row: int) -> None:
        """ADD pre-window volume. The price's aggregate ID is reused unless it is still resting.

        A resting aggregate stays where it is (cancelling it would pull queue position forward),
        and the extra volume gets a fresh ID.
        """
        level = self._level(side, price)
        agg = self._primary.get((side, price))
        if agg is None or agg in level.aggregates:
            agg = self._next_agg
            self._next_agg -= 1
            self._primary.setdefault((side, price), agg)
        level.aggregates[agg] = size
        self.events.append((ts, side, price, size, agg, Action.ADD, row))

    def add(self, ts: int, side: int, price: int, size: int, oid: int, row: int) -> str | None:
        if oid <= 0:
            return f"ADD with non-positive order ID {oid}"
        if oid in self._added:
            return f"duplicate order ID {oid}"
        self._added.add(oid)
        self._where[oid] = (side, price)
        self._level(side, price).orders[oid] = size
        self.events.append((ts, side, price, size, oid, Action.ADD, row))
        return None

    def _unreported(self, side: int, price: int) -> int:
        """Volume at a price that a message may refer to by an ID we cannot match."""
        level = self._book[side].get(price)
        if level is None:
            return 0
        suspect = sum(size for oid, size in level.orders.items() if oid in self._suspect)
        return sum(level.aggregates.values()) + suspect

    def _reduce_known(
        self, ts: int, side: int, price: int, size: int, oid: int, action: Action, row: int
    ) -> str | None:
        level = self._book[side][price]
        remaining = level.orders[oid]
        if size > remaining or (action == Action.CANCEL_FULL and size != remaining):
            mismatch = f"order {oid} has {remaining} shares, message removes {size}"
            # only an order whose price was out of view can legitimately disagree
            if oid not in self._suspect or size - remaining > self._unreported(side, price) - (
                remaining
            ):
                return mismatch
            self.counts["corrected"] += 1
            logger.warning("row %d: correcting a stale order: %s", row, mismatch)
            if size < remaining:
                # the order is smaller than we hold: the rest belongs to unreported orders
                excess = remaining - size
                level.orders[oid] = size
                self.events.append((ts, side, price, excess, oid, Action.CANCEL_PARTIAL, row))
                self.add_aggregate(ts, side, price, excess, row)
                remaining = size

        take = min(size, remaining)
        if take == remaining:
            del level.orders[oid], self._where[oid]
        else:
            level.orders[oid] = remaining - take
        self.events.append((ts, side, price, take, oid, action, row))
        if size > take:
            self._debit(ts, side, price, size - take, action, row, suspect_only=True)
        else:
            self._prune(side, price)
        return None

    def reduce(
        self,
        ts: int,
        side: int,
        price: int,
        size: int,
        oid: int,
        action: Action,
        row: int,
        visible: _Levels,
    ) -> str | None:
        """Cancel or execution. ``visible`` is this side of the previous snapshot.

        Returns an error reason, or None on success.
        """
        where = self._where.get(oid)
        if where is not None:
            if (side, price) != where:
                return f"order {oid} is not at side {side} price {price}"
            return self._reduce_known(ts, side, price, size, oid, action, row)

        available = self._unreported(side, price)
        if available == 0:
            if _beyond(side, price, visible, self.levels):
                self.counts["unknown_dropped"] += 1
                logger.info(
                    "row %d: dropped %s of unknown order %d at price %d beyond the top %d",
                    row,
                    action.name,
                    oid,
                    price,
                    self.levels,
                )
                return None
            return f"unknown order {oid} and no pre-window volume at price {price}"
        if size > available:
            return f"negative depth: removing {size} of {available} pre-window shares"
        if size > sum(self._book[side][price].aggregates.values()):
            self.counts["corrected"] += 1
            logger.warning(
                "row %d: unknown order %d consumes stale known orders at price %d", row, oid, price
            )
        self._debit(ts, side, price, size, action, row, suspect_only=True)
        return None

    def resync(
        self,
        ts: int,
        side: int,
        visible: _Levels,
        snap: _Levels,
        row: int,
        new_oid: int,
    ) -> str | None:
        """Reconcile one side with ``snap`` after a message.

        A price that enters from beyond ``visible`` is topped up. Stale volume at departed
        prices is cancelled. ``new_oid`` is the order this message added (0 if none).
        """
        sizes = dict(snap)
        while stale := [
            p
            for p, _ in self.top(side)
            if p not in sizes
            and (side, p) in self._departed
            and not _beyond(side, p, snap, self.levels)
        ]:
            for price in stale:
                self._purge(ts, side, price, self._book[side][price].total(), row, 0)

        seen = {p for p, _ in visible}
        for price, size in snap:
            if price in seen:
                continue
            level = self._book[side].get(price)
            missing = size - (level.total() if level else 0)
            if missing < 0:
                if (side, price) not in self._departed or self._purge(
                    ts, side, price, -missing, row, new_oid
                ):
                    return f"negative resync size {missing} at price {price}"
            elif missing > 0:
                if not _beyond(side, price, visible, self.levels):
                    return (
                        f"{missing} shares at price {price} appeared inside the visible levels "
                        "with no message"
                    )
                self.counts["resynced"] += 1
                self.add_aggregate(ts, side, price, missing, row)

        # every price in the snapshot is now verified (the caller checks the match)
        self._departed.difference_update((side, p) for p in sizes)
        for price in seen:
            if price not in sizes and price in self._book[side]:
                self._departed.add((side, price))
                self._suspect.update(self._book[side][price].orders)
        return None


def _beyond(side: int, price: int, visible: _Levels, levels: int) -> bool:
    """True if ``price`` is deeper than a full set of visible levels."""
    if len(visible) < levels:
        return False
    worst = visible[-1][0]
    return price < worst if side == BID else price > worst


def _read_lines(path: Path) -> list[str]:
    try:
        return path.read_text().splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise DataFormatError(str(path), -1, f"cannot read file: {exc}") from exc


def _to_ticks(price: int, tick_size: Decimal, file: Path, row: int) -> int:
    try:
        return dollars_to_ticks(price, source="lobster", tick_size=tick_size)
    except DataFormatError as exc:
        raise DataFormatError(str(file), row, exc.msg) from exc


def _parse_snapshot(
    line: str, levels: int, tick_size: Decimal, file: Path, row: int, cache: dict[int, int]
) -> dict[int, _Levels]:
    try:
        cells = [int(c) for c in line.split(",")]
    except ValueError as exc:
        raise DataFormatError(str(file), row, f"non-integer field: {exc}") from exc
    if len(cells) != 4 * levels:
        raise DataFormatError(str(file), row, f"expected {4 * levels} columns, got {len(cells)}")
    book: dict[int, _Levels] = {BID: [], ASK: []}
    for side, offset, dummy in ((ASK, 0, _ASK_DUMMY), (BID, 2, _BID_DUMMY)):
        for i in range(offset, len(cells), 4):
            price, size = cells[i], cells[i + 1]
            if price == dummy:
                continue
            if size <= 0:
                raise DataFormatError(str(file), row, f"non-positive level size {size}")
            ticks = cache.get(price)
            if ticks is None:
                ticks = cache[price] = _to_ticks(price, tick_size, file, row)
            book[side].append((ticks, size))
    return book


def _parse_message(
    line: str, trading_date: date, file: Path, row: int
) -> tuple[int, int, int, int, int, int]:
    """(ts_ns, type, order_id, size, raw price, direction)."""
    cells = line.split(",")
    if len(cells) != 6:
        raise DataFormatError(str(file), row, f"expected 6 columns, got {len(cells)}")
    try:
        seconds = Decimal(cells[0])
        mtype, oid, size, price, direction = (int(c) for c in cells[1:])
        ts = lobster_ts_to_ns(seconds, trading_date)
    except (ValueError, InvalidOperation, OverflowError) as exc:
        raise DataFormatError(str(file), row, f"bad field: {exc!r}") from exc
    except DataFormatError as exc:
        raise DataFormatError(str(file), row, exc.msg) from exc
    if mtype not in LOBSTER_TYPE_MAP:
        raise DataFormatError(str(file), row, f"unknown message type {mtype}")
    return ts, mtype, oid, size, price, direction


def _seed(
    book: _Rebuilder,
    ts: int,
    snap: dict[int, _Levels],
    action: Action | None,
    side: int,
    price: int,
    size: int,
    file: Path,
) -> None:
    """Seed the pre-message-0 book: orderbook row 0 with message 0 undone."""
    depth = {s: dict(snap[s]) for s in (BID, ASK)}
    if action == Action.ADD and price in depth[side]:
        depth[side][price] -= size
        if depth[side][price] < 0:
            raise DataFormatError(str(file), 0, f"first ADD exceeds the depth at price {price}")
    elif action in (Action.CANCEL_PARTIAL, Action.CANCEL_FULL, Action.EXEC_VISIBLE) and (
        price in depth[side] or not _beyond(side, price, snap[side], book.levels)
    ):
        depth[side][price] = depth[side].get(price, 0) + size
    for s in (BID, ASK):
        for p in sorted(depth[s], reverse=s == BID):
            if depth[s][p] > 0:
                book.add_aggregate(ts, s, p, depth[s][p], -1)


def load_lobster_day(
    message_csv: Path,
    orderbook_csv: Path,
    *,
    trading_date: date,
    tick_size: Decimal,
    levels: int,
) -> LobsterDay:
    """Load one day of LOBSTER data.

    Raises:
        DataFormatError: missing file, malformed row, unknown message type, decreasing
            timestamp, duplicate order ID, off-tick price, negative resync size, or messages
            that are inconsistent with the orderbook file. ``row`` is the 0-based line index.
    """
    message_csv, orderbook_csv = Path(message_csv), Path(orderbook_csv)
    messages = _read_lines(message_csv)
    rows = _read_lines(orderbook_csv)
    if len(messages) != len(rows):
        raise DataFormatError(
            str(orderbook_csv),
            min(len(messages), len(rows)),
            f"{len(rows)} orderbook rows for {len(messages)} messages",
        )

    book = _Rebuilder(levels)
    snapshots = np.zeros((len(rows), levels, 4), dtype=np.int64)
    ticks_cache: dict[int, int] = {}
    visible: dict[int, _Levels] = {BID: [], ASK: []}
    last_ts: int | None = None

    for row, (line, ob_line) in enumerate(zip(messages, rows, strict=True)):
        ts, mtype, oid, size, raw_price, side = _parse_message(line, trading_date, message_csv, row)
        if last_ts is not None and ts < last_ts:
            raise DataFormatError(str(message_csv), row, "non-monotonic timestamp")
        last_ts = ts
        action = LOBSTER_TYPE_MAP[mtype]

        price = 0  # type 7 carries a status code in the price column, so it has no price
        if action not in (None, Action.HALT):
            if side not in (BID, ASK):
                raise DataFormatError(str(message_csv), row, f"unknown direction {side}")
            if size <= 0:
                raise DataFormatError(str(message_csv), row, f"non-positive size {size}")
            price = _to_ticks(raw_price, tick_size, message_csv, row)

        snap = _parse_snapshot(ob_line, levels, tick_size, orderbook_csv, row, ticks_cache)
        for s, col in ((BID, 0), (ASK, 2)):
            if snap[s]:
                snapshots[row, : len(snap[s]), col : col + 2] = snap[s]

        if row == 0:
            _seed(book, ts, snap, action, side, price, size, orderbook_csv)
            visible = {s: book.top(s) for s in (BID, ASK)}

        error: str | None = None
        if action is None:
            book.counts["type6_dropped"] += 1
            logger.info("row %d: dropped type 6 (cross trade) message", row)
        elif action == Action.HALT:
            book.events.append((ts, side, price, 0, 0, action, row))
        elif action == Action.EXEC_HIDDEN:
            book.events.append((ts, side, price, size, oid, action, row))
        elif action == Action.ADD:
            error = book.add(ts, side, price, size, oid, row)
        else:
            error = book.reduce(ts, side, price, size, oid, action, row, visible[side])
        if error is not None:
            raise DataFormatError(str(message_csv), row, error)

        for s in (BID, ASK):
            new_oid = oid if action == Action.ADD else 0
            error = book.resync(ts, s, visible[s], snap[s], row, new_oid)
            if error is None and book.top(s) != snap[s]:
                error = f"rebuilt side {s} {book.top(s)} does not match the snapshot {snap[s]}"
            if error is not None:
                raise DataFormatError(str(orderbook_csv), row, error)
        visible = snap

    events = empty_events(len(book.events))
    event_row = np.zeros(len(book.events), dtype=np.int64)
    if book.events:
        columns = np.array(book.events, dtype=np.int64).T
        names = ("ts_ns", "side", "price_ticks", "size", "order_id", "action")
        for name, column in zip(names, columns[:-1], strict=True):
            events[name] = column
        event_row = columns[-1].copy()
    return LobsterDay(events=events, snapshots=snapshots, event_row=event_row, counts=book.counts)


def _find_one(directory: Path, pattern: str) -> Path:
    matches = sorted(directory.glob(pattern))
    if len(matches) != 1:
        raise DataFormatError(
            str(directory / pattern), -1, f"expected exactly one file, found {len(matches)}"
        )
    return matches[0]


def cli_ingest(config: Path, *, dry_run: bool = False) -> None:
    """Load the configured LOBSTER day for each ticker and write normalized Parquet."""
    data = load_config(config).data
    day = data.lobster_date
    for ticker in data.lobster_tickers:
        stem = f"{ticker}_{day.isoformat()}_*"
        levels = data.lobster_levels
        loaded = load_lobster_day(
            _find_one(data.lobster_dir, f"{stem}_message_{levels}.csv"),
            _find_one(data.lobster_dir, f"{stem}_orderbook_{levels}.csv"),
            trading_date=day,
            tick_size=_TICK_SIZE,
            levels=levels,
        )
        counts = ", ".join(f"{key}={value}" for key, value in loaded.counts.items())
        print(f"{ticker} {day}: {len(loaded.snapshots)} messages, {len(loaded.events)} events")
        print(f"adjustments: {counts}")
        if not dry_run:
            store = importlib.import_module("rlmm.data.store")
            paths = store.write_events(
                loaded.events, _STORE_ROOT, source="lobster", ticker=ticker, day=day
            )
            print(f"wrote {len(paths)} files")
