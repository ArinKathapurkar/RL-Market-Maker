"""Unit tests for the named exceptions in rlmm.errors (T2)."""

import pytest

from rlmm.errors import (
    BentoAuthError,
    BudgetExceeded,
    DataFormatError,
    InvariantError,
    TrainingDivergedError,
)


def test_data_format_error_carries_fields_in_str() -> None:
    err = DataFormatError("msft_2012-06-21.csv", 42, "unknown message type 9")
    text = str(err)
    assert "msft_2012-06-21.csv" in text
    assert "42" in text
    assert "unknown message type 9" in text


def test_data_format_error_row_zero_is_rendered() -> None:
    assert "0" in str(DataFormatError("a.csv", 0, "boom"))


def test_data_format_error_can_be_raised_and_caught() -> None:
    with pytest.raises(DataFormatError) as exc:
        raise DataFormatError("x.parquet", 3, "non-monotonic ts")
    assert "x.parquet" in str(exc.value)
    assert "3" in str(exc.value)


def test_invariant_error_carries_idx_and_state_in_str() -> None:
    err = InvariantError(1234, {"best_bid": 100, "best_ask": 99, "reason": "crossed"})
    text = str(err)
    assert "1234" in text
    assert "best_bid" in text
    assert "best_ask" in text
    assert "crossed" in text
    assert "99" in text


def test_invariant_error_empty_state() -> None:
    assert "7" in str(InvariantError(7, {}))


def test_budget_exceeded_carries_estimate_and_limit() -> None:
    err = BudgetExceeded(173.25, 125.0)
    text = str(err)
    assert "173.25" in text
    assert "125" in text


def test_bento_auth_error_and_training_diverged_are_exceptions() -> None:
    with pytest.raises(BentoAuthError):
        raise BentoAuthError("set DATABENTO_API_KEY")
    with pytest.raises(TrainingDivergedError):
        raise TrainingDivergedError("NaN loss")
    assert "DATABENTO_API_KEY" in str(BentoAuthError("set DATABENTO_API_KEY"))
    assert "NaN loss" in str(TrainingDivergedError("NaN loss"))


@pytest.mark.parametrize(
    "exc",
    [
        DataFormatError("f", 1, "m"),
        InvariantError(1, {}),
        BentoAuthError("k"),
        BudgetExceeded(1.0, 2.0),
        TrainingDivergedError("d"),
    ],
)
def test_all_errors_derive_from_exception(exc: Exception) -> None:
    assert isinstance(exc, Exception)


def test_error_names_end_in_error_except_budget_exceeded() -> None:
    for cls in (DataFormatError, InvariantError, BentoAuthError, TrainingDivergedError):
        assert cls.__name__.endswith("Error")
    assert BudgetExceeded.__name__ == "BudgetExceeded"
