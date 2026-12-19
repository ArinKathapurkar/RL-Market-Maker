"""Seeded synthetic day in LOBSTER file format (message CSV plus N-level orderbook CSV).

The generator keeps its own full limit order book and emits the top-N snapshot after every
message, so the orderbook rows are consistent with the messages by construction. Special
events (multi-level same-timestamp sweeps, level-1 depletions that pull an unseen price into
the top N, references to orders older than the window, hidden and cross executions) are
injected from a fixed schedule, so every seed produces them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

ASK_DUMMY = 9_999_999_999
BID_DUMMY = -9_999_999_999
_BID, _ASK = 1, -1
_PRE_WINDOW_LEVELS = 30
_BASE_BID = 1_000_000
_FIRST_NEW_ID = 10_000_000
_FIRST_PRE_ID = 1_000
_SCENARIO_PERIOD = 300


@dataclass(frozen=True)
class SyntheticSpec:
    seed: int
    n_messages: int = 20_000
    levels: int = 10
    tick: int = 100
    start_s: int = 34_200
    end_s: int = 57_600


class _Gen:
    """Full book plus message and snapshot recorders."""

    def __init__(self, spec: SyntheticSpec) -> None:
        self.spec = spec
        self.rng = np.random.default_rng(spec.seed)
        self.bids: dict[int, list[list[int]]] = {}
        self.asks: dict[int, list[list[int]]] = {}
        self.next_id = _FIRST_NEW_ID
        self.pre_ids: set[int] = set()
        self.msgs: list[tuple[int, int, int, int, int, int]] = []  # event, type, oid, sz, px, dir
        self.rows: list[list[int]] = []
        self.event = 0
        self._seed_book()

    # ---------------------------------------------------------------- book helpers
    def book(self, side: int) -> dict[int, list[list[int]]]:
        return self.bids if side == _BID else self.asks

    def best(self, side: int) -> int:
        b = self.book(side)
        return max(b) if side == _BID else min(b)

    def sorted_prices(self, side: int) -> list[int]:
        return sorted(self.book(side), reverse=(side == _BID))

    def _rand_size(self) -> int:
        return int(self.rng.integers(10, 500))

    def _seed_book(self) -> None:
        oid = _FIRST_PRE_ID
        tick = self.spec.tick
        for side in (_BID, _ASK):
            for lvl in range(_PRE_WINDOW_LEVELS):
                price = _BASE_BID - lvl * tick if side == _BID else _BASE_BID + (lvl + 1) * tick
                orders: list[list[int]] = []
                for _ in range(int(self.rng.integers(1, 4))):
                    orders.append([oid, self._rand_size()])
                    self.pre_ids.add(oid)
                    oid += 1
                self.book(side)[price] = orders

    def _snapshot(self) -> list[int]:
        row: list[int] = []
        asks = self.sorted_prices(_ASK)[: self.spec.levels]
        bids = self.sorted_prices(_BID)[: self.spec.levels]
        for i in range(self.spec.levels):
            if i < len(asks):
                row += [asks[i], sum(o[1] for o in self.asks[asks[i]])]
            else:
                row += [ASK_DUMMY, 0]
            if i < len(bids):
                row += [bids[i], sum(o[1] for o in self.bids[bids[i]])]
            else:
                row += [BID_DUMMY, 0]
        return row

    def emit(self, mtype: int, oid: int, size: int, price: int, direction: int) -> None:
        self.msgs.append((self.event, mtype, oid, size, price, direction))
        self.rows.append(self._snapshot())

    # ---------------------------------------------------------------- primitives
    def add(self, side: int, price: int) -> None:
        oid = self.next_id
        self.next_id += 1
        size = self._rand_size()
        self.book(side).setdefault(price, []).append([oid, size])
        self.emit(1, oid, size, price, side)

    def reduce(self, side: int, price: int, idx: int, mtype: int, size: int) -> None:
        level = self.book(side)[price]
        order = level[idx]
        oid = order[0]
        order[1] -= size
        if order[1] == 0:
            level.pop(idx)
            self.pre_ids.discard(oid)
            if not level:
                del self.book(side)[price]
        self.emit(mtype, oid, size, price, side)

    def random_add(self, side: int) -> None:
        tick = self.spec.tick
        bb, ba = self.best(_BID), self.best(_ASK)
        k = int(self.rng.integers(0, 15))
        if side == _BID:
            self.add(side, min(bb + tick, ba - tick) - k * tick)
        else:
            self.add(side, max(ba - tick, bb + tick) + k * tick)

    def extend_depth(self, side: int) -> None:
        tick = self.spec.tick
        worst = self.sorted_prices(side)[-1]
        self.add(side, worst - tick if side == _BID else worst + tick)

    # ---------------------------------------------------------------- event kinds
    def cancel(self, side: int, full: bool) -> None:
        prices = self.sorted_prices(side)[:15]
        price = prices[int(self.rng.integers(0, len(prices)))]
        level = self.book(side)[price]
        idx = int(self.rng.integers(0, len(level)))
        osize = level[idx][1]
        if full or osize < 2:
            self.reduce(side, price, idx, 3, osize)
        else:
            self.reduce(side, price, idx, 2, int(self.rng.integers(1, osize)))

    def execute(self, resting: int) -> None:
        price = self.best(resting)
        osize = self.book(resting)[price][0][1]
        partial = osize > 1 and self.rng.random() < 0.5
        size = int(self.rng.integers(1, osize)) if partial else osize
        self.reduce(resting, price, 0, 4, size)

    def hidden(self, mtype: int) -> None:
        tick = self.spec.tick
        bb, ba = self.best(_BID), self.best(_ASK)
        if mtype == 5:
            price = bb + tick * int(self.rng.integers(0, (ba - bb) // tick + 1))
        else:
            price = bb if self.rng.random() < 0.5 else ba
        direction = _BID if self.rng.random() < 0.5 else _ASK
        self.emit(mtype, 0, self._rand_size(), price, direction)

    def sweep(self, resting: int) -> None:
        n_levels = int(self.rng.integers(2, 4))
        for price in self.sorted_prices(resting)[:n_levels]:
            while price in self.book(resting):
                level = self.book(resting)[price]
                self.reduce(resting, price, 0, 4, level[0][1])

    def deplete_best(self, side: int) -> None:
        price = self.best(side)
        while price in self.book(side):
            level = self.book(side)[price]
            self.reduce(side, price, 0, 3, level[0][1])
            self.event += 1

    def pre_window_ref(self, mtype: int) -> None:
        for oid in sorted(self.pre_ids):
            for side in (_BID, _ASK):
                for price in self.sorted_prices(side):
                    for idx, order in enumerate(self.book(side)[price]):
                        if order[0] == oid:
                            size = order[1] if mtype == 3 or order[1] < 2 else order[1] // 2
                            self.reduce(side, price, idx, mtype if size else 3, size)
                            return

    # ---------------------------------------------------------------- driver
    def _due(self, k: int) -> tuple[int, Callable[[], None]]:
        """Return (message-count threshold, action) for the k-th scheduled special event."""
        early: list[tuple[int, Callable[[], None]]] = [
            (2, lambda: self.pre_window_ref(2)),
            (4, lambda: self.pre_window_ref(3)),
            (6, lambda: self.hidden(5)),
            (8, lambda: self.hidden(6)),
            (20, lambda: self.sweep(_ASK)),
            (40, lambda: self.deplete_best(_BID)),
        ]
        if k < len(early):
            return early[k]
        j = k - len(early)
        side = _BID if j % 2 == 0 else _ASK
        actions: list[Callable[[], None]] = [
            lambda: self.sweep(side),
            lambda: self.deplete_best(side),
            lambda: self.hidden(5),
            lambda: self.hidden(6),
        ]
        return 60 + j * _SCENARIO_PERIOD, actions[j % 4]

    def run(self) -> None:
        n, min_depth = self.spec.n_messages, self.spec.levels + 8
        k = 0
        while len(self.msgs) < n:
            self.event += 1
            for side in (_BID, _ASK):
                if len(self.book(side)) < min_depth:
                    self.extend_depth(side)
                    break
            else:
                threshold, action = self._due(k)
                if len(self.msgs) >= threshold:
                    k += 1
                    action()
                else:
                    self._step()
        del self.msgs[n:], self.rows[n:]

    def _step(self) -> None:
        rng = self.rng
        side = _BID if rng.random() < 0.5 else _ASK
        r = float(rng.random())
        if r < 0.34:
            self.random_add(side)
        elif r < 0.42:
            self.cancel(side, full=False)
        elif r < 0.64:
            self.cancel(side, full=True)
        elif r < 0.88:
            self.execute(side)
        elif r < 0.94:
            self.hidden(5)
        else:
            self.hidden(6)


def generate_lobster_day(
    spec: SyntheticSpec,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """Return (messages (n, 6), orderbook (n, 4 * levels)) in LOBSTER units."""
    gen = _Gen(spec)
    gen.run()
    raw = np.array(gen.msgs, dtype=np.int64).reshape(-1, 6)
    n_events = int(raw[-1, 0]) + 1
    span_ns = (spec.end_s - spec.start_s) * 1_000_000_000
    ev_ns = np.sort(gen.rng.integers(0, span_ns + 1, size=n_events))
    times = (spec.start_s * 1_000_000_000 + ev_ns[raw[:, 0] - 1]) / 1e9
    msgs = np.empty((len(raw), 6), dtype=np.float64)
    msgs[:, 0] = times
    msgs[:, 1:] = raw[:, 1:]
    ob = np.array(gen.rows, dtype=np.int64).reshape(len(raw), 4 * spec.levels)
    return msgs, ob


def write_lobster_day(
    spec: SyntheticSpec,
    out_dir: Path,
    ticker: str = "SYNTH",
    date_str: str = "2012-06-21",
) -> tuple[Path, Path]:
    """Write LOBSTER-named message and orderbook CSVs (no header) and return their paths."""
    msgs, ob = generate_lobster_day(spec)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{ticker}_{date_str}_{spec.start_s}_{spec.end_s}"
    msg_path = out_dir / f"{stem}_message_{spec.levels}.csv"
    ob_path = out_dir / f"{stem}_orderbook_{spec.levels}.csv"
    with msg_path.open("w", newline="") as f:
        for m in msgs:
            f.write(f"{m[0]:.9f},{int(m[1])},{int(m[2])},{int(m[3])},{int(m[4])},{int(m[5])}\n")
    with ob_path.open("w", newline="") as f:
        for row in ob:
            f.write(",".join(str(int(v)) for v in row) + "\n")
    return msg_path, ob_path
