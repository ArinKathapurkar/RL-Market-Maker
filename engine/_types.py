"""Record dtypes and kernel protocol shared by the reference and numba backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

SRC_LOBSTER, SRC_MBO, SRC_MBP10 = 0, 1, 2
Q_FRONT, Q_BACK, Q_PROB = 0, 1, 2
OP_NEW, OP_CANCEL, OP_TAKE = 0, 1, 2

OP_DTYPE = np.dtype(
    [
        ("ts_ns", "<i8"),
        ("bot", "<i4"),
        ("side", "i1"),
        ("kind", "i1"),
        ("price_ticks", "<i8"),
        ("size", "<i8"),
        ("order_ref", "<i8"),
    ]
)

FILL_DTYPE = np.dtype(
    [
        ("ts_ns", "<i8"),
        ("event_idx", "<i8"),
        ("bot", "<i4"),
        ("side", "i1"),
        ("price_ticks", "<i8"),
        ("size", "<i8"),
        ("maker", "?"),
        ("agg_group", "<i8"),
        ("order_ref", "<i8"),
    ]
)

ORDER_DTYPE = np.dtype(
    [
        ("bot", "<i4"),
        ("side", "i1"),
        ("price_ticks", "<i8"),
        ("remaining", "<i8"),
        ("volume_ahead", "<i8"),
        ("active_from_ns", "<i8"),
        ("order_ref", "<i8"),
    ]
)


@dataclass(frozen=True)
class KernelParams:
    source: int
    queue_model: int
    id_aware: bool
    prob_power: int
    n_bots: int


class Kernel(Protocol):
    def run(
        self, events: NDArray[Any], start: int, until_ts: int, ops: NDArray[Any]
    ) -> tuple[int, NDArray[Any]]:
        """Return (next event idx, fills)."""
        ...

    def l1(self) -> tuple[int, int, int, int]:
        """Shadow bid, ask, bid_size, ask_size."""
        ...

    def top_n(self, n: int) -> NDArray[Any]:
        """(n, 4): bid_px, bid_sz, ask_px, ask_sz."""
        ...

    def bot_orders(self) -> NDArray[Any]:
        """ORDER_DTYPE array of active bot orders."""
        ...


@dataclass
class BotAccount:
    inventory: int
    cash_ticks: int
    maker_shares: int
    taker_shares: int
    mark_ticks_x2: int


def resolve_id_aware(source: int, queue_model: int, id_aware: bool | None) -> bool:
    """Resolve the id_aware flag per decisions.md section f."""
    if id_aware is False:
        return False
    if source == SRC_MBP10:
        return False
    return not (source == SRC_MBO and queue_model == Q_PROB)
