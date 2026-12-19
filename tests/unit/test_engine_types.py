import dataclasses

import numpy as np
import pytest

from engine import _types as t


def fields_of(dtype: np.dtype) -> list[tuple[str, str]]:
    names = dtype.names
    assert names is not None
    return [(n, dtype[n].str) for n in names]


def test_constants() -> None:
    assert (t.SRC_LOBSTER, t.SRC_MBO, t.SRC_MBP10) == (0, 1, 2)
    assert (t.Q_FRONT, t.Q_BACK, t.Q_PROB) == (0, 1, 2)
    assert (t.OP_NEW, t.OP_CANCEL, t.OP_TAKE) == (0, 1, 2)


def test_op_dtype() -> None:
    assert fields_of(t.OP_DTYPE) == [
        ("ts_ns", "<i8"),
        ("bot", "<i4"),
        ("side", "|i1"),
        ("kind", "|i1"),
        ("price_ticks", "<i8"),
        ("size", "<i8"),
        ("order_ref", "<i8"),
    ]


def test_fill_dtype() -> None:
    assert fields_of(t.FILL_DTYPE) == [
        ("ts_ns", "<i8"),
        ("event_idx", "<i8"),
        ("bot", "<i4"),
        ("side", "|i1"),
        ("price_ticks", "<i8"),
        ("size", "<i8"),
        ("maker", "|b1"),
        ("agg_group", "<i8"),
        ("order_ref", "<i8"),
    ]


def test_order_dtype() -> None:
    assert fields_of(t.ORDER_DTYPE) == [
        ("bot", "<i4"),
        ("side", "|i1"),
        ("price_ticks", "<i8"),
        ("remaining", "<i8"),
        ("volume_ahead", "<i8"),
        ("active_from_ns", "<i8"),
        ("order_ref", "<i8"),
    ]


@pytest.mark.parametrize("dtype", ["OP_DTYPE", "FILL_DTYPE", "ORDER_DTYPE"])
def test_dtypes_are_usable_numpy_dtypes(dtype: str) -> None:
    dt = getattr(t, dtype)
    assert isinstance(dt, np.dtype)
    arr = np.zeros(3, dtype=dt)
    assert arr.shape == (3,)


@pytest.mark.parametrize("dtype", ["OP_DTYPE", "FILL_DTYPE", "ORDER_DTYPE"])
def test_dtypes_are_deterministic_layout(dtype: str) -> None:
    # Same layout in both backends: no alignment padding surprises between builds.
    dt = getattr(t, dtype)
    assert dt == np.dtype(dt.descr)


def test_kernel_params_frozen_and_fields() -> None:
    p = t.KernelParams(
        source=t.SRC_MBO, queue_model=t.Q_BACK, id_aware=True, prob_power=2, n_bots=3
    )
    assert [f.name for f in dataclasses.fields(p)] == [
        "source",
        "queue_model",
        "id_aware",
        "prob_power",
        "n_bots",
    ]
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.n_bots = 4  # type: ignore[misc]
    assert p == t.KernelParams(t.SRC_MBO, t.Q_BACK, True, 2, 3)


def test_bot_account_fields_and_mutable() -> None:
    a = t.BotAccount(inventory=0, cash_ticks=0, maker_shares=0, taker_shares=0, mark_ticks_x2=0)
    assert [f.name for f in dataclasses.fields(a)] == [
        "inventory",
        "cash_ticks",
        "maker_shares",
        "taker_shares",
        "mark_ticks_x2",
    ]
    a.inventory = 100
    a.cash_ticks -= 10_000
    assert a.inventory == 100
    assert a.cash_ticks == -10_000


def test_kernel_protocol_exists_with_methods() -> None:
    for name in ("run", "l1", "top_n", "bot_orders"):
        assert hasattr(t.Kernel, name)


class TestResolveIdAware:
    @pytest.mark.parametrize("q", [t.Q_FRONT, t.Q_BACK, t.Q_PROB])
    def test_mbp10_always_false(self, q: int) -> None:
        assert t.resolve_id_aware(t.SRC_MBP10, q, None) is False

    def test_mbo_prob_default_false(self) -> None:
        assert t.resolve_id_aware(t.SRC_MBO, t.Q_PROB, None) is False

    @pytest.mark.parametrize("q", [t.Q_FRONT, t.Q_BACK])
    def test_mbo_front_back_default_true(self, q: int) -> None:
        assert t.resolve_id_aware(t.SRC_MBO, q, None) is True

    @pytest.mark.parametrize("q", [t.Q_FRONT, t.Q_BACK, t.Q_PROB])
    def test_lobster_default_true(self, q: int) -> None:
        assert t.resolve_id_aware(t.SRC_LOBSTER, q, None) is True

    @pytest.mark.parametrize("src", [t.SRC_LOBSTER, t.SRC_MBO])
    def test_explicit_false_wins(self, src: int) -> None:
        assert t.resolve_id_aware(src, t.Q_BACK, False) is False
        assert t.resolve_id_aware(src, t.Q_FRONT, False) is False

    def test_explicit_false_wins_on_mbp10(self) -> None:
        assert t.resolve_id_aware(t.SRC_MBP10, t.Q_BACK, False) is False
