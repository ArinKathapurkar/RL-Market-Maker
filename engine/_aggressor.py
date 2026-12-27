"""Aggressor reconstruction: group consecutive executions into one incoming order.

Neither source has market orders. Consecutive exec rows with the same ts_ns, resting side and
action (visible or hidden) form one aggressor. A non-exec row ends the group, except that a
non-exec row with order_id < 0 (a loader's synthetic row, such as an aggregate ADD between the
levels of a sweep) is transparent: it neither joins nor ends a group. Exec rows group the same way
whatever the sign of their order_id.

Residual limitation: loader corrections that carry a positive order_id and fall between executions
still end the group.
"""

from typing import Any

import numpy as np
from numba import njit  # pyright: ignore[reportUnknownVariableType]
from numpy.typing import NDArray

from rlmm.data.schema import ASK, EVENT_DTYPE, Action

_EXEC_VISIBLE = int(Action.EXEC_VISIBLE)
_EXEC_HIDDEN = int(Action.EXEC_HIDDEN)

_TABLE_DTYPE = np.dtype(
    [
        ("agg_group", np.int64),
        ("ts_ns", np.int64),
        ("aggressor_side", np.int8),
        ("size", np.int64),
        ("limit_price", np.int64),
        ("hidden", np.bool_),
    ]
)


# numba's njit is untyped, so pyright cannot see the signature through the decorator.
@njit(cache=True)  # pyright: ignore[reportUntypedFunctionDecorator]
def _assign_groups_core(
    ts_ns: NDArray[np.int64],
    action: NDArray[np.int8],
    side: NDArray[np.int8],
    order_id: NDArray[np.int64],
) -> NDArray[np.int64]:
    """Group id per row, sequential from 0 in stream order; -1 on non-exec rows."""
    groups = np.full(ts_ns.shape[0], -1, dtype=np.int64)
    group = -1
    prev = -1  # index of the previous exec row in the current group; -1 if none is open
    for i in range(ts_ns.shape[0]):
        if action[i] != _EXEC_VISIBLE and action[i] != _EXEC_HIDDEN:
            if order_id[i] >= 0:
                prev = -1
            continue
        if (
            prev < 0
            or ts_ns[i] != ts_ns[prev]
            or side[i] != side[prev]
            or action[i] != action[prev]
        ):
            group += 1
        prev = i
        groups[i] = group
    return groups


def assign_aggressor_groups(events: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Return a copy of events with agg_group filled (-1 on non-exec rows).

    exec_visible and exec_hidden rows are never grouped together.
    """
    out = np.array(events, dtype=EVENT_DTYPE, copy=True)
    # EVENT_DTYPE is packed, so hand numba aligned contiguous columns.
    out["agg_group"] = _assign_groups_core(
        np.ascontiguousarray(out["ts_ns"], dtype=np.int64),
        np.ascontiguousarray(out["action"], dtype=np.int8),
        np.ascontiguousarray(out["side"], dtype=np.int8),
        np.ascontiguousarray(out["order_id"], dtype=np.int64),
    )
    return out


def aggressor_table(events: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """One row per group of events returned by assign_aggressor_groups.

    aggressor_side is the negated resting side, size is the sum and limit_price is the worst
    execution price (highest for a buy aggressor, lowest for a sell aggressor).
    """
    execs = events[events["agg_group"] >= 0]
    if execs.shape[0] == 0:
        return np.empty(0, dtype=_TABLE_DTYPE)
    # non-exec rows are filtered out, so ids form contiguous runs; -1 makes the first row start one
    starts = np.flatnonzero(np.diff(execs["agg_group"], prepend=-1))
    first = execs[starts]
    price = execs["price_ticks"]
    table = np.empty(starts.shape[0], dtype=_TABLE_DTYPE)
    table["agg_group"] = first["agg_group"]
    table["ts_ns"] = first["ts_ns"]
    table["aggressor_side"] = -first["side"]
    table["size"] = np.add.reduceat(execs["size"], starts, dtype=np.int64)
    table["limit_price"] = np.where(
        first["side"] == ASK,
        np.maximum.reduceat(price, starts),
        np.minimum.reduceat(price, starts),
    )
    table["hidden"] = first["action"] == _EXEC_HIDDEN
    return table
