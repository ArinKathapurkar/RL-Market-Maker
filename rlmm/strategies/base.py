"""Strategy boundary: strategies see only `Obs` and return `Quote` (tick offsets)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

MAX_OFFSET = 5


@dataclass(frozen=True, slots=True)
class Quote:
    """Quote offsets in ticks from the shadow touch (0..5), or None for no quote."""

    bid_offset: int | None
    ask_offset: int | None

    def __post_init__(self) -> None:
        for name, v in (("bid_offset", self.bid_offset), ("ask_offset", self.ask_offset)):
            if v is not None and not 0 <= v <= MAX_OFFSET:
                raise ValueError(f"{name} must be in 0..{MAX_OFFSET} or None, got {v}")


@dataclass(frozen=True, slots=True)
class Obs:
    ts_ns: int
    time_left_ns: int
    can_quote: bool
    # historical (shadow) book L1: price_ticks, shares
    shadow_bid: int
    shadow_ask: int
    shadow_bid_size: int
    shadow_ask_size: int
    # shadow plus all bots' active quotes
    book_bid: int
    book_ask: int
    book_bid_size: int
    book_ask_size: int
    inventory: int
    own_bid: int | None
    own_ask: int | None

    @property
    def mid_x2(self) -> int:
        return self.shadow_bid + self.shadow_ask


@runtime_checkable
class Strategy(Protocol):
    name: str

    def reset(self, seed: int) -> None: ...

    def on_step(self, obs: Obs) -> Quote: ...


def to_offsets(
    bid_price: float | None,
    ask_price: float | None,
    mid: float,
    max_offset: int = MAX_OFFSET,
) -> Quote:
    """Convert tick-denominated prices to offsets, rounding away from mid and clipping."""

    def off(dist: float) -> int:
        return min(max(math.ceil(dist), 0), max_offset)

    bid = None if bid_price is None else off(mid - bid_price)
    ask = None if ask_price is None else off(ask_price - mid)
    return Quote(bid, ask)
