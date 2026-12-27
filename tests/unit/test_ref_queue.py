"""Reference kernel: volume_ahead on join, cancel rules, probabilistic update and clamp (T11).

Probabilistic update, on a cancel of size c at the bot's level (design.md "Queue position",
decisions.md section e Q6):

    shadow_ahead -= floor(c * x**n),  x = shadow_ahead / shadow_depth

both taken before the cancel. Bot volume is excluded on both sides, so a bot's update is the same
whether or not other bots are there. Integer floor applies to the reduction. The reported
volume_ahead is shadow_ahead plus the bots ahead.

The clamp bounds the shadow part. A known order under id_aware uses the exact FIFO shadow depth
ahead. An aggregate (negative ID) cancel, or any cancel with id_aware=False, uses the level's total
shadow depth. Bots behind never loosen either bound.
"""

import pytest

from engine._types import (
    Q_BACK,
    Q_FRONT,
    Q_PROB,
    SRC_LOBSTER,
    SRC_MBO,
    SRC_MBP10,
    KernelParams,
)
from rlmm.data.schema import ASK, BID
from tests.unit.test_ref_sweep import SIDES, Tape, ahead, filled, orders, params, px

ID_AWARE_BACK = params(Q_BACK)
L2_SOURCES = [SRC_MBO, SRC_MBP10, SRC_LOBSTER]


def _queue(side: int, before: list[tuple[int, int]], after: list[tuple[int, int]]) -> Tape:
    """(size, oid) orders, then bot 0 (ref 1), then more orders, all at the best of `side`."""
    t = Tape()
    for size, oid in before:
        t.add(side, px(side, 0), size, oid)
    t.new(0, side, px(side, 0), ref=1)
    for size, oid in after:
        t.add(side, px(side, 0), size, oid)
    return t


# ------------------------------------------------------------- join


@pytest.mark.parametrize("side", SIDES)
def test_front_join_has_no_volume_ahead(side: int) -> None:
    t = _queue(side, [(50, 1), (70, 2)], [])
    t.new(1, side, px(side, 0), ref=2)
    kernel, _ = t.run(params(Q_FRONT))
    assert ahead(kernel, 1) == 0
    assert ahead(kernel, 2) == 0


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    "p",
    [
        params(Q_BACK),
        params(Q_BACK, id_aware=False),
        params(Q_PROB, id_aware=False),
        params(Q_BACK, source=SRC_LOBSTER),
    ],
    ids=["back", "back-l2", "prob-l2", "back-lobster"],
)
def test_back_join_is_shadow_depth_plus_bots_already_there(side: int, p: KernelParams) -> None:
    t = _queue(side, [(50, 1)], [(30, 2)])
    t.new(1, side, px(side, 0), ref=2)
    kernel, _ = t.run(p)
    assert ahead(kernel, 1) == 50
    assert ahead(kernel, 2) == 50 + 100 + 30


def test_lobster_back_join_is_behind_the_aggregate() -> None:
    t = _queue(BID, [(400, -1), (20, 7)], [])
    kernel, _ = t.run(params(Q_BACK, source=SRC_LOBSTER))
    assert ahead(kernel) == 420


def test_join_an_empty_level() -> None:
    t = Tape()
    t.new(0, BID, 100, ref=1)
    kernel, fills = t.run()
    assert ahead(kernel) == 0
    assert len(fills) == 0


def test_joins_at_the_same_time_queue_in_op_order() -> None:
    t = Tape()
    t.add(BID, 100, 50, 1)
    t.new(1, BID, 100, ref=2)
    t.new(0, BID, 100, ref=1, at=t.now)
    kernel, _ = t.run()
    assert ahead(kernel, 2) == 50
    assert ahead(kernel, 1) == 150


# ------------------------------------------------------------- id_aware back (exact FIFO)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("source", [SRC_MBO, SRC_LOBSTER])
def test_cancel_ahead_advances_exactly(side: int, source: int) -> None:
    # The order behind has the lower ID: position is FIFO sequence, not ID.
    t = _queue(side, [(100, 9)], [(200, 2)])
    t.cancel(side, px(side, 0), 60, 9)
    kernel, _ = t.run(params(Q_BACK, source=source))
    assert ahead(kernel) == 40


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("source", [SRC_MBO, SRC_LOBSTER])
def test_cancel_behind_does_not_advance(side: int, source: int) -> None:
    t = _queue(side, [(100, 9)], [(200, 2)])
    t.cancel(side, px(side, 0), 60, 2)
    t.cancel(side, px(side, 0), 140, 2, full=True)
    kernel, _ = t.run(params(Q_BACK, source=source))
    assert ahead(kernel) == 100


def test_full_cancel_of_one_of_two_orders_ahead() -> None:
    t = _queue(BID, [(30, 1), (70, 2)], [(500, 3)])
    t.cancel(BID, 100, 30, 1, full=True)
    kernel, _ = t.run(ID_AWARE_BACK)
    assert ahead(kernel) == 70


def test_cancels_elsewhere_do_not_move_the_bot() -> None:
    t = _queue(BID, [(100, 1)], [])
    t.add(BID, 99, 300, 2)
    t.add(ASK, 105, 300, 3)
    t.cancel(BID, 99, 300, 2, full=True)
    t.cancel(ASK, 105, 300, 3, full=True)
    kernel, _ = t.run(ID_AWARE_BACK)
    assert ahead(kernel) == 100


# ------------------------------------------------------------- LOBSTER aggregate


@pytest.mark.parametrize("side", SIDES)
def test_lobster_aggregate_cancel_never_advances_under_back(side: int) -> None:
    t = _queue(side, [(100, -1)], [(100, 5)])
    t.cancel(side, px(side, 0), 40, -1)
    kernel, _ = t.run(params(Q_BACK, source=SRC_LOBSTER))
    assert ahead(kernel) == 100


@pytest.mark.parametrize("side", SIDES)
def test_lobster_aggregate_cancel_advances_by_c_x_squared(side: int) -> None:
    t = _queue(side, [(100, -1)], [(100, 5)])
    t.cancel(side, px(side, 0), 40, -1)  # x = 100/200, 40 * 0.25 = 10
    kernel, _ = t.run(params(Q_PROB, source=SRC_LOBSTER))
    assert ahead(kernel) == 90


def test_lobster_probabilistic_known_cancel_ahead_is_exact() -> None:
    t = _queue(BID, [(100, -1), (100, 5)], [(200, 6)])
    t.cancel(BID, 100, 100, 5, full=True)
    kernel, _ = t.run(params(Q_PROB, source=SRC_LOBSTER))
    assert ahead(kernel) == 100


def test_lobster_probabilistic_known_cancel_behind_does_not_advance() -> None:
    t = _queue(BID, [(100, -1)], [(200, 6)])
    t.cancel(BID, 100, 150, 6)
    kernel, _ = t.run(params(Q_PROB, source=SRC_LOBSTER))
    assert ahead(kernel) == 100


# ------------------------------------------------------------- id_aware=False


@pytest.mark.parametrize("source", L2_SOURCES)
@pytest.mark.parametrize("cancelled_oid", [1, 2], ids=["ahead", "behind"])
def test_l2_back_never_advances_on_a_cancel(source: int, cancelled_oid: int) -> None:
    t = _queue(BID, [(100, 1)], [(200, 2)])
    t.cancel(BID, 100, 60, cancelled_oid)
    kernel, _ = t.run(params(Q_BACK, source=source, id_aware=False))
    assert ahead(kernel) == 100


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("source", L2_SOURCES)
@pytest.mark.parametrize("cancelled_oid", [1, 2], ids=["ahead", "behind"])
def test_l2_probabilistic_every_cancel_advances_by_c_x_squared(
    side: int, source: int, cancelled_oid: int
) -> None:
    t = _queue(side, [(100, 1)], [(100, 2)])
    t.cancel(side, px(side, 0), 40, cancelled_oid)
    kernel, _ = t.run(params(Q_PROB, source=source, id_aware=False))
    assert ahead(kernel) == 90


def test_probabilistic_reduction_is_floored() -> None:
    t = _queue(BID, [(100, 1)], [(200, 2)])
    t.cancel(BID, 100, 10, 2)  # 10 * (1/3)**2 = 1.11, floor 1
    kernel, _ = t.run(params(Q_PROB, id_aware=False))
    assert ahead(kernel) == 99


def test_probabilistic_reduction_below_one_share_does_nothing() -> None:
    t = _queue(BID, [(100, 1)], [(200, 2)])
    for _ in range(3):
        t.cancel(BID, 100, 5, 2)  # each is below 1 share; no fraction is carried over
    kernel, _ = t.run(params(Q_PROB, id_aware=False))
    assert ahead(kernel) == 100


def test_probabilistic_updates_compound_on_the_current_state() -> None:
    t = _queue(BID, [(100, 1)], [(100, 2)])
    t.cancel(BID, 100, 40, 2)  # -10 -> 90, level 160
    t.cancel(BID, 100, 60, 2)  # 60 * (90/160)**2 = 18.98 -> -18
    kernel, _ = t.run(params(Q_PROB, id_aware=False))
    assert ahead(kernel) == 72


def test_probabilistic_with_nothing_behind_advances_by_the_full_cancel() -> None:
    t = _queue(BID, [(100, 1)], [])
    t.cancel(BID, 100, 60, 1)
    kernel, _ = t.run(params(Q_PROB, id_aware=False))
    assert ahead(kernel) == 40


def test_probabilistic_uses_prob_power() -> None:
    t = _queue(BID, [(100, 1)], [(100, 2)])
    t.cancel(BID, 100, 40, 2)
    kernel, _ = t.run(params(Q_PROB, id_aware=False, prob_power=1))
    assert ahead(kernel) == 80


def test_front_stays_at_zero_after_cancels() -> None:
    t = _queue(BID, [(100, 1)], [(100, 2)])
    t.cancel(BID, 100, 40, 1)
    kernel, _ = t.run(params(Q_FRONT))
    assert ahead(kernel) == 0


def test_execution_is_not_treated_as_a_cancel_under_probabilistic() -> None:
    t = _queue(BID, [(100, 1)], [(100, 2)])
    t.sweep(BID, (100, 40, 1))
    kernel, fills = t.run(params(Q_PROB, id_aware=False))
    assert len(fills) == 0
    assert ahead(kernel) == 60


# ------------------------------------------------------------- Q1 clamp


def _absorbed() -> Tape:
    """Bot ref 2 has 50 ahead, but the shadow book holds only 10 after ref 1 absorbs 40."""
    t = Tape()
    t.add(BID, 100, 50, 1)
    t.new(1, BID, 100, ref=2)
    t.new(0, BID, 101, ref=1)
    t.sweep(BID, (100, 40, 1))
    return t


def test_execution_does_not_clamp() -> None:
    kernel, fills = _absorbed().run()
    assert filled(fills) == {1: 40}
    assert ahead(kernel, 2) == 50


@pytest.mark.parametrize(
    "p", [params(Q_BACK), params(Q_BACK, id_aware=False)], ids=["id-aware", "l2"]
)
def test_clamp_after_a_cancel(p: KernelParams) -> None:
    t = _absorbed()
    t.cancel(BID, 100, 4, 1)  # 6 remain at the level
    kernel, _ = t.run(p)
    assert ahead(kernel, 2) == 6


def test_probabilistic_cancel_when_shadow_ahead_exceeds_shadow_depth() -> None:
    t = _absorbed()  # ref 2 has 50 shadow ahead, but the shadow depth is only 10
    t.cancel(BID, 100, 8, 1)
    kernel, _ = t.run(params(Q_PROB, id_aware=False))
    # x = 50 / max(50, 10) = 1: 50 - 8 = 42, clamped to the 2 left. A plain /10 would give 0.
    assert ahead(kernel, 2) == 2


def test_clamp_after_a_modify() -> None:
    t = _absorbed()
    t.modify(BID, 100, 3, 1)
    kernel, _ = t.run()
    assert ahead(kernel, 2) == 3


def test_clamp_after_a_clear() -> None:
    t = _absorbed()
    t.clear()
    kernel, _ = t.run()
    assert ahead(kernel, 2) == 0
    assert int(orders(kernel)[2]["remaining"]) == 100
    assert kernel.l1() == (0, 0, 0, 0)


@pytest.mark.parametrize(
    "p", [params(Q_BACK), params(Q_BACK, id_aware=False)], ids=["id-aware", "l2"]
)
def test_clear_zeroes_shadow_volume_ahead_but_keeps_bot_volume(p: KernelParams) -> None:
    t = _queue(BID, [(50, 1)], [])
    t.new(1, BID, 100, ref=2)
    t.clear()
    kernel, _ = t.run(p)
    assert ahead(kernel, 1) == 0
    assert ahead(kernel, 2) == int(orders(kernel)[1]["remaining"]) == 100


def test_lobster_back_aggregate_cancel_clamps_when_the_level_shrinks_below_the_bot() -> None:
    t = _queue(BID, [(100, -1)], [])
    t.cancel(BID, 100, 60, -1)
    kernel, _ = t.run(params(Q_BACK, source=SRC_LOBSTER))
    assert ahead(kernel) == 40


def test_l2_back_clamps_to_the_level_depth() -> None:
    t = _queue(BID, [(100, 1)], [(20, 2)])
    t.cancel(BID, 100, 90, 1)
    kernel, _ = t.run(params(Q_BACK, id_aware=False))
    assert ahead(kernel) == 30


@pytest.mark.parametrize(
    ("price", "size", "expected"),
    [(100, 30, 80), (100, 150, 50), (99, 100, 50)],
    ids=["size-down", "size-up-loses-priority", "price-move"],
)
def test_modify_of_an_order_ahead(price: int, size: int, expected: int) -> None:
    t = _queue(BID, [(100, 1), (50, 2)], [(500, 3)])
    t.modify(BID, price, size, 1)
    kernel, _ = t.run()
    assert ahead(kernel) == expected


def test_modify_of_an_order_behind_does_not_advance() -> None:
    t = _queue(BID, [(100, 1)], [(500, 2)])
    t.modify(BID, 100, 5, 2)
    kernel, _ = t.run()
    assert ahead(kernel) == 100


def test_bot_cancel_ahead_advances_the_bot_behind() -> None:
    t = _queue(BID, [(50, 1)], [])
    t.new(1, BID, 100, ref=2)
    t.cancel_bot(0, BID, 100, ref=1)
    kernel, _ = t.run()
    assert set(orders(kernel)) == {2}
    assert ahead(kernel, 2) == 50


# ------------------------------------------------------------- other bots at the level (R5, R7)


def _two_bots(oid_ahead: int) -> Tape:
    """100 shadow, bot ref 1, bot ref 2, then 100 more shadow (oid 2)."""
    t = _queue(BID, [(100, oid_ahead)], [])
    t.new(1, BID, 100, ref=2)
    t.add(BID, 100, 100, 2)
    return t


@pytest.mark.parametrize(
    ("p", "oid_ahead"),
    [(params(Q_PROB, id_aware=False), 1), (params(Q_PROB, source=SRC_LOBSTER), -1)],
    ids=["l2", "lobster-aggregate"],
)
def test_bots_sharing_a_level_each_advance_as_they_would_alone(
    p: KernelParams, oid_ahead: int
) -> None:
    t = _two_bots(oid_ahead)
    t.cancel(BID, 100, 40, oid_ahead)
    kernel, _ = t.run(p)
    alone = _queue(BID, [(100, oid_ahead)], [(100, 2)])
    alone.cancel(BID, 100, 40, oid_ahead)
    alone_kernel, _ = alone.run(p)
    # Both bots have 100 shadow ahead of 200: x = 1/2, 40 * 1/4 = 10.
    assert ahead(alone_kernel) == 90
    assert ahead(kernel, 1) == 90
    assert ahead(kernel, 2) == 90 + 100  # plus ref 1's remaining


ALL_MODELS = [
    params(Q_BACK),
    params(Q_BACK, id_aware=False),
    params(Q_PROB, id_aware=False),
    params(Q_PROB, source=SRC_LOBSTER),
]
ALL_MODEL_IDS = ["back", "back-l2", "prob-l2", "prob-lobster"]


@pytest.mark.parametrize("p", ALL_MODELS, ids=ALL_MODEL_IDS)
def test_another_bots_cancel_ahead_advances_exactly(p: KernelParams) -> None:
    t = _two_bots(1)
    t.cancel_bot(0, BID, 100, ref=1)
    kernel, _ = t.run(p)
    assert set(orders(kernel)) == {2}
    assert ahead(kernel, 2) == 100


@pytest.mark.parametrize("p", ALL_MODELS, ids=ALL_MODEL_IDS)
def test_another_bots_cancel_behind_does_not_advance(p: KernelParams) -> None:
    t = _two_bots(1)
    t.cancel_bot(1, BID, 100, ref=2)
    kernel, _ = t.run(p)
    assert set(orders(kernel)) == {1}
    assert ahead(kernel, 1) == 100


# ------------------------------------------------------------- later cancel behind (R6)


@pytest.mark.parametrize(
    ("p", "expected"),
    [(params(Q_BACK), 10), (params(Q_BACK, id_aware=False), 50)],
    ids=["id-aware-clamps-to-fifo-depth", "l2-clamps-to-level-depth"],
)
def test_later_cancel_behind_the_bot_applies_the_clamp(p: KernelParams, expected: int) -> None:
    t = _absorbed()  # ref 2 has va 50 with only 10 really ahead
    t.add(BID, 100, 200, 3)
    t.cancel(BID, 100, 5, 3)
    kernel, _ = t.run(p)
    assert ahead(kernel, 2) == expected


# ------------------------------------------------------------- bots behind (R6)


@pytest.mark.parametrize(
    "p",
    [params(Q_BACK, id_aware=False), params(Q_PROB, id_aware=False)],
    ids=["back-l2", "prob-l2"],
)
def test_bot_behind_does_not_loosen_the_clamp(p: KernelParams) -> None:
    alone = _queue(BID, [(100, 1)], [])
    alone.cancel(BID, 100, 90, 1)
    alone_kernel, _ = alone.run(p)

    t = _queue(BID, [(100, 1)], [])
    t.new(1, BID, 100, ref=2)
    t.cancel(BID, 100, 90, 1)
    kernel, _ = t.run(p)

    assert ahead(alone_kernel) == 10
    assert ahead(kernel, 1) == 10
    assert ahead(kernel, 2) == 10 + 100


# ------------------------------------------------------------- LOBSTER resync (R13)


@pytest.mark.parametrize(
    "p",
    [params(Q_BACK, source=SRC_LOBSTER), params(Q_PROB, source=SRC_LOBSTER)],
    ids=["back", "prob"],
)
def test_resync_aggregate_goes_ahead_of_a_resting_bot(p: KernelParams) -> None:
    t = Tape()
    t.add(ASK, 105, 50, 1000)
    t.new(0, BID, 98, ref=1)  # outside the visible levels: no shadow depth at 98
    t.add(BID, 98, 500, -1)  # resync reveals the level
    t.sweep(BID, (98, 100, -1))
    kernel, fills = t.run(p)
    assert len(fills) == 0
    assert int(orders(kernel)[1]["remaining"]) == 100
    assert ahead(kernel) == 400
    assert kernel.l1() == (98, 105, 400, 50)


@pytest.mark.parametrize(
    "p",
    [params(Q_BACK, source=SRC_LOBSTER), params(Q_PROB, source=SRC_LOBSTER)],
    ids=["back", "prob"],
)
def test_resync_aggregate_is_ahead_in_the_id_aware_clamp(p: KernelParams) -> None:
    t = Tape()
    t.add(ASK, 105, 50, 1000)
    t.new(0, BID, 98, ref=1)
    t.add(BID, 98, 500, -1)
    t.add(BID, 98, 80, 5)  # a known order, behind the bot
    t.cancel(BID, 98, 30, 5)  # exact-FIFO clamp: the 500 must count as ahead
    t.sweep(BID, (98, 100, -1))
    kernel, fills = t.run(p)
    assert len(fills) == 0
    assert ahead(kernel) == 400


def test_front_model_ignores_a_resync_aggregate() -> None:
    t = Tape()
    t.add(ASK, 105, 50, 1000)
    t.new(0, BID, 98, ref=1)
    t.add(BID, 98, 500, -1)
    p = params(Q_FRONT, source=SRC_LOBSTER)
    kernel, _ = t.run(p)
    assert ahead(kernel) == 0
    t.sweep(BID, (98, 100, -1))
    _, fills = t.run(p)
    assert filled(fills) == {1: 100}
