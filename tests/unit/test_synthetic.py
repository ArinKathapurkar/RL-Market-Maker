"""Tests for the synthetic LOBSTER-format fixture generator (T5)."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

from rlmm.data.synthetic import SyntheticSpec, generate_lobster_day, write_lobster_day

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "synthetic"
MSG_NAME = "SYNTH_2012-06-21_34200_57600_message_10.csv"
OB_NAME = "SYNTH_2012-06-21_34200_57600_orderbook_10.csv"
ASK_DUMMY = 9_999_999_999
BID_DUMMY = -9_999_999_999

# message columns
T, TYPE, OID, SIZE, PRICE, DIR = range(6)


# ---------------------------------------------------------------- helpers
def _side_levels(row: np.ndarray, levels: int, side: str) -> list[tuple[int, int]]:
    """Visible (price, size) levels for one side, best first, dummies dropped."""
    out: list[tuple[int, int]] = []
    for i in range(levels):
        base = 4 * i
        if side == "ask":
            px, sz = int(row[base]), int(row[base + 1])
            if px == ASK_DUMMY:
                assert sz == 0
                continue
        else:
            px, sz = int(row[base + 2]), int(row[base + 3])
            if px == BID_DUMMY:
                assert sz == 0
                continue
        out.append((px, sz))
    return out


def _check_structure(ob: np.ndarray, levels: int, tick: int) -> None:
    for row in ob:
        asks = _side_levels(row, levels, "ask")
        bids = _side_levels(row, levels, "bid")
        assert all(sz > 0 for _, sz in asks + bids)
        assert all(px % tick == 0 for px, _ in asks + bids)
        ask_px = [p for p, _ in asks]
        bid_px = [p for p, _ in bids]
        assert ask_px == sorted(set(ask_px))
        assert bid_px == sorted(set(bid_px), reverse=True)
        if asks and bids:
            assert bids[0][0] < asks[0][0], "crossed book"
        # dummies must be trailing only (no gap in the ladder)
        for side_idx, side_levels, dummy in ((0, asks, ASK_DUMMY), (2, bids, BID_DUMMY)):
            n_real = len(side_levels)
            for i in range(n_real, levels):
                assert int(row[4 * i + side_idx]) == dummy
                assert int(row[4 * i + side_idx + 1]) == 0


def _check_consistency(msgs: np.ndarray, ob: np.ndarray, levels: int) -> int:
    """Check each orderbook row is explained by the previous row plus the message.

    Returns the number of rows for which a visible price was changed (sanity).
    """
    changed = 0
    for i in range(1, len(msgs)):
        m, prev, cur = msgs[i], ob[i - 1], ob[i]
        mtype, size, price, direction = int(m[TYPE]), int(m[SIZE]), int(m[PRICE]), int(m[DIR])
        # LOBSTER: direction = side of the resting/new order. 1 buy (bid), -1 sell (ask)
        side_changed = "bid" if direction == 1 else "ask"
        other = "ask" if direction == 1 else "bid"
        # the untouched side must be identical
        for i_lvl in range(levels):
            off = 4 * i_lvl + (0 if other == "ask" else 2)
            assert (cur[off], cur[off + 1]) == (prev[off], prev[off + 1]), (
                f"msg {i} type {mtype} changed the {other} side"
            )
        before = _side_levels(prev, levels, side_changed)
        after = _side_levels(cur, levels, side_changed)
        if mtype in (5, 6, 7):
            assert before == after, f"msg {i} type {mtype} must not change the book"
            continue
        book = dict(before)
        if mtype == 1:
            book[price] = book.get(price, 0) + size
        elif mtype in (2, 3, 4):
            if price in book:
                book[price] -= size
                assert book[price] >= 0, f"msg {i} removes more than visible depth"
                if book[price] == 0:
                    del book[price]
            # else: order from beyond the visible window (or pre-window); no visible change
        else:
            pytest.fail(f"unexpected message type {mtype} at {i}")
        expected = sorted(book.items(), reverse=(side_changed == "bid"))
        k = min(len(expected), levels)
        assert after[:k] == expected[:k], f"msg {i} type {mtype}: row not explained by message"
        # any level beyond the explained prefix is a resync level: strictly worse, positive
        if len(after) > k:
            for (p_a, s_a), (p_b, _) in zip(after[k:], after[k - 1 :], strict=False):
                assert s_a > 0
                assert (p_a < p_b) if side_changed == "bid" else (p_a > p_b)
        if before != after:
            changed += 1
    return changed


def _load(msg_path: Path, ob_path: Path) -> tuple[np.ndarray, np.ndarray]:
    msgs = np.loadtxt(msg_path, delimiter=",", ndmin=2)
    ob = np.loadtxt(ob_path, delimiter=",", ndmin=2, dtype=np.int64)
    return msgs, ob


@pytest.fixture(scope="module")
def day() -> tuple[np.ndarray, np.ndarray]:
    return generate_lobster_day(SyntheticSpec(seed=7, n_messages=20_000))


@pytest.fixture(scope="module", params=["seed7", "committed_fixture"])
def any_day(
    request: pytest.FixtureRequest, day: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    if request.param == "seed7":
        return day
    return _load(FIXTURE_DIR / MSG_NAME, FIXTURE_DIR / OB_NAME)


# ------------------------------------------------------------------ spec
def test_spec_defaults_and_frozen() -> None:
    s = SyntheticSpec(seed=1)
    assert (s.n_messages, s.levels, s.tick, s.start_s, s.end_s) == (
        20_000,
        10,
        100,
        34_200,
        57_600,
    )
    with pytest.raises(FrozenInstanceError):
        s.seed = 2  # type: ignore[misc]


# ----------------------------------------------------------- shape / format
def test_shapes_default(day: tuple[np.ndarray, np.ndarray]) -> None:
    msgs, ob = day
    assert msgs.shape == (20_000, 6)
    assert ob.shape == (20_000, 40)


@pytest.mark.parametrize(("n", "levels"), [(1, 10), (50, 5), (300, 3)])
def test_shapes_parametrized(n: int, levels: int) -> None:
    msgs, ob = generate_lobster_day(SyntheticSpec(seed=3, n_messages=n, levels=levels))
    assert msgs.shape == (n, 6)
    assert ob.shape == (n, 4 * levels)


def test_message_columns_valid(day: tuple[np.ndarray, np.ndarray]) -> None:
    msgs, _ = day
    assert set(np.unique(msgs[:, TYPE]).astype(int)) <= {1, 2, 3, 4, 5, 6, 7}
    assert set(np.unique(msgs[:, DIR]).astype(int)) <= {1, -1}
    assert (msgs[:, SIZE] > 0).all()
    assert (msgs[:, PRICE] % 100 == 0).all()
    assert (msgs[:, PRICE] > 0).all()


def test_timestamps_nondecreasing_and_in_window(day: tuple[np.ndarray, np.ndarray]) -> None:
    msgs, _ = day
    t = msgs[:, T]
    assert (np.diff(t) >= 0).all()
    assert t[0] >= 34_200
    assert t[-1] <= 57_600


def test_custom_window_respected() -> None:
    spec = SyntheticSpec(seed=2, n_messages=500, start_s=36_000, end_s=40_000)
    msgs, _ = generate_lobster_day(spec)
    assert msgs[0, T] >= 36_000 and msgs[-1, T] <= 40_000


# ----------------------------------------------------------- determinism
def test_generate_deterministic() -> None:
    spec = SyntheticSpec(seed=11, n_messages=2_000)
    a, b = generate_lobster_day(spec), generate_lobster_day(spec)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_different_seed_differs() -> None:
    a = generate_lobster_day(SyntheticSpec(seed=1, n_messages=500))
    b = generate_lobster_day(SyntheticSpec(seed=2, n_messages=500))
    assert not np.array_equal(a[0], b[0])


def test_write_byte_identical(tmp_path: Path) -> None:
    spec = SyntheticSpec(seed=5, n_messages=1_500)
    m1, o1 = write_lobster_day(spec, tmp_path / "a")
    m2, o2 = write_lobster_day(spec, tmp_path / "b")
    assert m1.read_bytes() == m2.read_bytes()
    assert o1.read_bytes() == o2.read_bytes()


def test_write_names_and_roundtrip(tmp_path: Path) -> None:
    spec = SyntheticSpec(seed=5, n_messages=800)
    mp, op = write_lobster_day(spec, tmp_path)
    assert mp == tmp_path / MSG_NAME
    assert op == tmp_path / OB_NAME
    assert mp.is_file() and op.is_file()
    msgs, ob = generate_lobster_day(spec)
    lm, lo = _load(mp, op)
    assert lm.shape == msgs.shape and lo.shape == ob.shape
    np.testing.assert_allclose(lm[:, T], msgs[:, T], atol=1e-8)
    np.testing.assert_array_equal(lm[:, 1:].astype(np.int64), msgs[:, 1:].astype(np.int64))
    np.testing.assert_array_equal(lo, ob)
    # LOBSTER files have no header: first field of first line parses as a number
    float(mp.read_text().splitlines()[0].split(",")[0])


def test_write_custom_ticker_date_creates_dir(tmp_path: Path) -> None:
    spec = SyntheticSpec(seed=5, n_messages=100, levels=5)
    mp, op = write_lobster_day(spec, tmp_path / "x" / "y", ticker="ABC", date_str="2020-01-02")
    assert mp.name == "ABC_2020-01-02_34200_57600_message_5.csv"
    assert op.name == "ABC_2020-01-02_34200_57600_orderbook_5.csv"
    assert mp.exists() and op.exists()


# ------------------------------------------------------- book consistency
def test_orderbook_structure(day: tuple[np.ndarray, np.ndarray]) -> None:
    _, ob = day
    _check_structure(ob, 10, 100)


def test_orderbook_explained_by_messages(day: tuple[np.ndarray, np.ndarray]) -> None:
    msgs, ob = day
    changed = _check_consistency(msgs, ob, 10)
    assert changed > 1_000


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_consistency_other_seeds_and_levels(seed: int) -> None:
    spec = SyntheticSpec(seed=seed, n_messages=3_000, levels=5)
    msgs, ob = generate_lobster_day(spec)
    _check_structure(ob, 5, 100)
    _check_consistency(msgs, ob, 5)


def test_hidden_and_cross_do_not_change_book(day: tuple[np.ndarray, np.ndarray]) -> None:
    msgs, ob = day
    idx = np.where(np.isin(msgs[:, TYPE], (5, 6)))[0]
    idx = idx[idx > 0]
    assert len(idx) > 0
    for i in idx:
        np.testing.assert_array_equal(ob[i], ob[i - 1])


# --------------------------------------------------------------- coverage
@pytest.mark.parametrize("mtype", [1, 2, 3, 4, 5, 6])
def test_contains_each_message_type(day: tuple[np.ndarray, np.ndarray], mtype: int) -> None:
    msgs, _ = day
    assert (msgs[:, TYPE] == mtype).any()


def test_multi_level_same_timestamp_sweep(any_day: tuple[np.ndarray, np.ndarray]) -> None:
    msgs, _ = any_day
    found = False
    i, n = 0, len(msgs)
    while i < n:
        if int(msgs[i, TYPE]) != 4:
            i += 1
            continue
        j = i
        while (
            j + 1 < n
            and int(msgs[j + 1, TYPE]) == 4
            and msgs[j + 1, T] == msgs[i, T]
            and msgs[j + 1, DIR] == msgs[i, DIR]
        ):
            j += 1
        if len(set(msgs[i : j + 1, PRICE].tolist())) >= 2:
            found = True
            break
        i = j + 1
    assert found, "no run of same-timestamp, same-side executions across >=2 prices"


def test_level1_depletion_pulls_unseen_price_into_top_n(
    any_day: tuple[np.ndarray, np.ndarray],
) -> None:
    msgs, ob = any_day
    levels = 10
    found = False
    for i in range(1, len(msgs)):
        if int(msgs[i, TYPE]) not in (2, 3, 4):
            continue
        side = "bid" if int(msgs[i, DIR]) == 1 else "ask"
        before = _side_levels(ob[i - 1], levels, side)
        after = _side_levels(ob[i], levels, side)
        if len(before) < levels or len(after) < levels:
            continue
        if before[0][0] == after[0][0]:
            continue  # level 1 survived
        new_prices = {p for p, _ in after} - {p for p, _ in before}
        if new_prices:
            found = True
            break
    assert found, "no level-1 depletion that brings a previously unseen price into the top 10"


def test_pre_window_order_reference(any_day: tuple[np.ndarray, np.ndarray]) -> None:
    msgs, _ = any_day
    added: set[int] = set()
    found = False
    for m in msgs:
        mtype, oid = int(m[TYPE]), int(m[OID])
        if mtype == 1:
            added.add(oid)
        elif mtype in (2, 3, 4) and oid not in added:
            found = True
            break
    assert found, "no message references an order ID never added inside the window"


def test_added_order_ids_unique(day: tuple[np.ndarray, np.ndarray]) -> None:
    msgs, _ = day
    ids = msgs[msgs[:, TYPE] == 1, OID].astype(np.int64)
    assert len(ids) == len(set(ids.tolist()))


# ---------------------------------------------------------- committed fixture
def test_fixture_files_exist_and_small() -> None:
    files = sorted(p.name for p in FIXTURE_DIR.glob("*.csv"))
    assert files == sorted([MSG_NAME, OB_NAME])
    total = sum(p.stat().st_size for p in FIXTURE_DIR.iterdir() if p.is_file())
    assert 0 < total <= 2 * 1024 * 1024


def test_fixture_is_valid_lobster_day() -> None:
    msgs, ob = _load(FIXTURE_DIR / MSG_NAME, FIXTURE_DIR / OB_NAME)
    assert msgs.shape[1] == 6 and ob.shape[1] == 40
    assert len(msgs) == len(ob) > 1_000
    assert (np.diff(msgs[:, T]) >= 0).all()
    assert {1, 2, 3, 4, 5, 6} <= set(np.unique(msgs[:, TYPE]).astype(int))
    _check_structure(ob, 10, 100)
    _check_consistency(msgs, ob, 10)


def test_fixture_matches_script_output() -> None:
    script = ROOT / "scripts" / "make_fixture.py"
    assert script.is_file()
    res = subprocess.run(
        [sys.executable, str(script), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stdout + res.stderr


# ------------------------------------------- pre-window orders and order IDs
def _is_visible(book: list[tuple[int, int]], price: int, side: str, levels: int) -> bool:
    if len(book) < levels:
        return True
    worst = book[-1][0]
    return price >= worst if side == "bid" else price <= worst


def _check_pre_window(msgs: np.ndarray, ob: np.ndarray, levels: int) -> int:
    added: set[int] = set()
    n_checked = 0
    for i, m in enumerate(msgs):
        mtype, oid, size = int(m[TYPE]), int(m[OID]), int(m[SIZE])
        price, side = int(m[PRICE]), ("bid" if int(m[DIR]) == 1 else "ask")
        if mtype == 1:
            added.add(oid)
            if i == 0:
                # row 0 is the book AFTER message 0: the added order must be in it
                lv = dict(_side_levels(ob[0], levels, side))
                assert lv.get(price, 0) >= size, "message 0 add absent from row 0"
            continue
        if mtype not in (2, 3, 4) or oid in added:
            continue
        if i == 0:
            continue  # prior book is unobserved; any prior level = after + size is valid
        prev = _side_levels(ob[i - 1], levels, side)
        if _is_visible(prev, price, side, levels):
            assert dict(prev).get(price, 0) >= size, (
                f"msg {i}: pre-window order at visible price {price} not backed by the "
                "previous orderbook row"
            )
            n_checked += 1
    return n_checked


def test_pre_window_orders_backed_by_prior_row(any_day: tuple[np.ndarray, np.ndarray]) -> None:
    msgs, ob = any_day
    assert _check_pre_window(msgs, ob, 10) > 0


def test_message_zero_explained_by_row_zero(any_day: tuple[np.ndarray, np.ndarray]) -> None:
    msgs, ob = any_day
    m = msgs[0]
    side = "bid" if int(m[DIR]) == 1 else "ask"
    lv = dict(_side_levels(ob[0], 10, side))
    if int(m[TYPE]) == 1:
        assert lv.get(int(m[PRICE]), 0) >= int(m[SIZE])
    # the book after message 0 must be a valid (uncrossed, positive) book
    _check_structure(ob[:1], 10, 100)


def test_hidden_executions_have_order_id_zero(any_day: tuple[np.ndarray, np.ndarray]) -> None:
    msgs, _ = any_day
    hidden = msgs[msgs[:, TYPE] == 5]
    assert len(hidden) > 0
    assert (hidden[:, OID] == 0).all()


def test_known_order_sizes_respected(any_day: tuple[np.ndarray, np.ndarray]) -> None:
    """Added IDs are never reused, and no cancel/exec exceeds a known order's remaining size.

    Pre-window IDs (never added in the window) are not tracked.
    """
    msgs, _ = any_day
    remaining: dict[int, int] = {}
    seen: set[int] = set()
    for i, m in enumerate(msgs):
        mtype, oid, size = int(m[TYPE]), int(m[OID]), int(m[SIZE])
        if mtype == 1:
            assert oid not in seen, f"msg {i}: order ID {oid} reused"
            seen.add(oid)
            remaining[oid] = size
        elif mtype in (2, 3, 4) and oid in seen:
            assert remaining[oid] >= size, f"msg {i}: removes {size} > remaining {remaining[oid]}"
            remaining[oid] -= size
            if mtype == 3:
                assert remaining[oid] == 0, f"msg {i}: full cancel leaves residue"
