import dataclasses

import pytest

from rlmm.strategies.base import Obs, Quote, Strategy, to_offsets


def make_obs(**overrides: object) -> Obs:
    base: dict[str, object] = {
        "ts_ns": 1_000,
        "time_left_ns": 5_000,
        "can_quote": True,
        "shadow_bid": 100,
        "shadow_ask": 101,
        "shadow_bid_size": 300,
        "shadow_ask_size": 200,
        "book_bid": 100,
        "book_ask": 101,
        "book_bid_size": 400,
        "book_ask_size": 250,
        "inventory": 0,
        "own_bid": None,
        "own_ask": None,
    }
    base.update(overrides)
    return Obs(**base)  # type: ignore[arg-type]


class TestQuote:
    def test_valid_offsets(self) -> None:
        q = Quote(0, 5)
        assert (q.bid_offset, q.ask_offset) == (0, 5)

    def test_none_sides_allowed(self) -> None:
        q = Quote(None, None)
        assert q.bid_offset is None and q.ask_offset is None

    @pytest.mark.parametrize(
        ("bid", "ask"),
        [(6, 0), (0, 6), (-1, 0), (0, -1), (None, 6), (-1, None), (100, 100)],
    )
    def test_out_of_range_raises(self, bid: int | None, ask: int | None) -> None:
        with pytest.raises(ValueError):
            Quote(bid, ask)

    def test_frozen(self) -> None:
        q = Quote(1, 2)
        with pytest.raises(dataclasses.FrozenInstanceError):
            q.bid_offset = 3  # type: ignore[misc]

    def test_slots_and_equality(self) -> None:
        q = Quote(1, 2)
        assert not hasattr(q, "__dict__")
        assert q == Quote(1, 2)
        assert hash(q) == hash(Quote(1, 2))


class TestObs:
    def test_mid_x2_is_int_sum(self) -> None:
        obs = make_obs(shadow_bid=100, shadow_ask=101)
        assert obs.mid_x2 == 201
        assert isinstance(obs.mid_x2, int)

    def test_mid_x2_whole_tick_mid(self) -> None:
        assert make_obs(shadow_bid=100, shadow_ask=102).mid_x2 == 202

    def test_mid_x2_uses_shadow_not_combined_book(self) -> None:
        obs = make_obs(shadow_bid=100, shadow_ask=101, book_bid=100, book_ask=103)
        assert obs.mid_x2 == 201

    def test_exposes_shadow_and_combined_l1(self) -> None:
        obs = make_obs(book_bid=101, book_bid_size=7, shadow_bid_size=3)
        assert obs.book_bid == 101
        assert obs.book_bid_size == 7
        assert obs.shadow_bid_size == 3
        assert obs.shadow_bid == 100

    def test_frozen(self) -> None:
        obs = make_obs()
        with pytest.raises(dataclasses.FrozenInstanceError):
            obs.inventory = 5  # type: ignore[misc]

    def test_field_order(self) -> None:
        names = [f.name for f in dataclasses.fields(Obs)]
        assert names == [
            "ts_ns",
            "time_left_ns",
            "can_quote",
            "shadow_bid",
            "shadow_ask",
            "shadow_bid_size",
            "shadow_ask_size",
            "book_bid",
            "book_ask",
            "book_bid_size",
            "book_ask_size",
            "inventory",
            "own_bid",
            "own_ask",
        ]

    def test_own_quotes_optional(self) -> None:
        obs = make_obs(own_bid=99, own_ask=102)
        assert (obs.own_bid, obs.own_ask) == (99, 102)


class TestStrategyProtocol:
    def test_conforming_class_is_instance(self) -> None:
        class Good:
            name = "good"

            def reset(self, seed: int) -> None:
                pass

            def on_step(self, obs: Obs) -> Quote:
                return Quote(1, 1)

        assert isinstance(Good(), Strategy)

    def test_missing_on_step_is_not_instance(self) -> None:
        class Bad:
            name = "bad"

            def reset(self, seed: int) -> None:
                pass

        assert not isinstance(Bad(), Strategy)

    def test_missing_reset_is_not_instance(self) -> None:
        class Bad:
            name = "bad"

            def on_step(self, obs: Obs) -> Quote:
                return Quote(1, 1)

        assert not isinstance(Bad(), Strategy)


class TestToOffsets:
    def test_bid_rounds_away_from_mid(self) -> None:
        # prices in ticks: mid - bid = 0.3 -> ceil -> 1
        q = to_offsets(100.2, None, 100.5)
        assert q.bid_offset == 1
        assert q.ask_offset is None

    def test_ask_rounds_away_from_mid(self) -> None:
        # ask - mid = 0.3 -> ceil -> 1
        q = to_offsets(None, 100.8, 100.5)
        assert q.ask_offset == 1
        assert q.bid_offset is None

    def test_exact_integer_distance_not_rounded_up(self) -> None:
        q = to_offsets(99.5, 102.5, 100.5)
        assert q.bid_offset == 1
        assert q.ask_offset == 2

    def test_fractional_distance_rounds_up(self) -> None:
        q = to_offsets(98.75, 103.25, 100.5)  # 1.75 and 2.75
        assert q.bid_offset == 2
        assert q.ask_offset == 3

    def test_clips_to_five_by_default(self) -> None:
        q = to_offsets(90.0, 120.0, 100.5)
        assert (q.bid_offset, q.ask_offset) == (5, 5)

    def test_exactly_five_ticks_is_five(self) -> None:
        q = to_offsets(95.5, 105.5, 100.5)
        assert (q.bid_offset, q.ask_offset) == (5, 5)

    def test_custom_max_offset(self) -> None:
        q = to_offsets(90.0, 120.0, 100.5, max_offset=3)
        assert (q.bid_offset, q.ask_offset) == (3, 3)

    def test_bid_above_mid_is_zero(self) -> None:
        q = to_offsets(101.5, None, 100.5)
        assert q.bid_offset == 0

    def test_ask_below_mid_is_zero(self) -> None:
        q = to_offsets(None, 99.0, 100.5)
        assert q.ask_offset == 0

    def test_quote_at_mid_is_zero(self) -> None:
        q = to_offsets(100.5, 100.5, 100.5)
        assert (q.bid_offset, q.ask_offset) == (0, 0)

    def test_none_passes_through(self) -> None:
        q = to_offsets(None, None, 100.5)
        assert q == Quote(None, None)

    def test_returns_quote_with_int_offsets(self) -> None:
        q = to_offsets(100.2, 100.9, 100.5)
        assert isinstance(q, Quote)
        assert isinstance(q.bid_offset, int)
        assert isinstance(q.ask_offset, int)
