"""Named exceptions for RL-Market-Maker. Fail fast; never skip bad data silently."""

from collections.abc import Mapping


class DataFormatError(Exception):
    """Malformed or inconsistent input data."""

    def __init__(self, file: str, row: int, msg: str) -> None:
        self.file = file
        self.row = row
        self.msg = msg
        super().__init__(f"{file}:{row}: {msg}")


class InvariantError(Exception):
    """An engine invariant was violated (crossed book, negative depth, ...)."""

    def __init__(self, event_idx: int, state: Mapping[str, object]) -> None:
        self.event_idx = event_idx
        self.state = dict(state)
        super().__init__(f"invariant violated at event_idx={event_idx}: state={self.state!r}")


class BentoAuthError(Exception):
    """Databento authentication is missing or invalid."""


class BudgetExceeded(Exception):  # noqa: N818  (name fixed by project convention)
    """A Databento cost estimate exceeds the spending limit."""

    def __init__(self, estimate_usd: float, limit_usd: float) -> None:
        self.estimate_usd = estimate_usd
        self.limit_usd = limit_usd
        super().__init__(f"estimated cost ${estimate_usd} exceeds limit ${limit_usd}")


class TrainingDivergedError(Exception):
    """PPO training produced NaN or a KL blow-up."""
