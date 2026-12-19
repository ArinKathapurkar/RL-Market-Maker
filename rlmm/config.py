"""Validated run configuration (pydantic v2), loaded from YAML in ``configs/``."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

_NS = 1_000_000_000


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SessionConfig(_Model):
    tz: str = "America/New_York"
    start: str = "10:00"
    quote_stop: str = "15:25"
    flatten_end: str = "15:29:30"
    end: str = "15:30"
    flatten_interval_s: int = 10
    leftover_penalty_ticks: int = 2
    episode_minutes: int = 30
    episode_flatten_minutes: int = 5


class AgentRules(_Model):
    clock_ms: int = 100
    quote_size: int = 100
    inventory_cap: int = 1000
    max_offset: int = 5


class QueueModel(StrEnum):
    FRONT = "front"
    BACK = "back"
    PROBABILISTIC = "probabilistic"


class EngineConfig(_Model):
    queue_model: QueueModel = QueueModel.BACK
    prob_power: int = 2
    id_aware: bool | None = None
    latency_entry_ms: int = 1
    latency_md_ms: int = 0
    source: Literal["lobster", "mbo", "mbp10"] = "mbo"


class FeeConfig(_Model):
    maker_rebate: Decimal = Decimal("0.0020")
    taker_fee: Decimal = Decimal("0.0030")


class DataConfig(_Model):
    lobster_dir: Path = Path("data/raw/lobster")
    lobster_date: date = date(2012, 6, 21)
    lobster_tickers: list[str] = ["MSFT", "AAPL"]
    lobster_levels: int = 10
    databento_dataset: str = "XNAS.ITCH"
    databento_schema: str = "mbo"
    tickers: list[str] = []
    n_days: int = 20
    credits_limit_usd: float = 125.0
    split: tuple[int, int, int] = (12, 3, 5)
    fallbacks: list[str] = ["1_ticker", "10_days", "mbp10"]


class TuningConfig(_Model):
    grids: dict[str, dict[str, list[float]]]
    penalty_lambda: float = 1.0e-4
    mode: str = "isolated"
    max_configs: int = 64

    @model_validator(mode="after")
    def _check_grid_sizes(self) -> TuningConfig:
        for name, grid in self.grids.items():
            n = math.prod(len(v) for v in grid.values())
            if n > self.max_configs:
                raise ValueError(f"grid {name!r} has {n} configs > max_configs={self.max_configs}")
        return self


class PPOConfig(_Model):
    generations: int = 5
    steps_per_generation: int = 2_000_000
    n_envs: int = 4
    eps_scripted: float = 0.2
    opponent_count: tuple[int, int] = (1, 4)
    reward_eta: float = 0.5
    max_sanity_configs: int = 4
    n_actions: int = 49


class EvalConfig(_Model):
    arena_seats: list[str] = ["fixed", "skew", "avellaneda", "microprice", "ppo"]
    arena_seeds: int = 3
    sensitivity_queue_models: list[QueueModel] = [
        QueueModel.FRONT,
        QueueModel.BACK,
        QueueModel.PROBABILISTIC,
    ]
    sensitivity_fees: list[str] = ["default", "zero"]
    sensitivity_seeds: int = 1
    bootstrap_resamples: int = 10_000
    ci_level: float = 0.95
    block_minutes: int = 30
    regime_window_minutes: int = 5
    trend_efficiency_threshold: float = 0.5
    adverse_horizons_ms: list[int] = [1000, 10_000]


class RunConfig(_Model):
    seed: int
    results_version: str = "v1"
    session: SessionConfig
    rules: AgentRules
    engine: EngineConfig
    fees: FeeConfig
    data: DataConfig
    tuning: TuningConfig
    ppo: PPOConfig
    eval: EvalConfig


def load_config(path: Path) -> RunConfig:
    """Load and validate a YAML config. Raises pydantic ``ValidationError`` on bad input."""
    with Path(path).open() as fh:
        raw = yaml.safe_load(fh)
    return RunConfig.model_validate(raw)


def config_hash(cfg: RunConfig) -> str:
    """sha256 of the canonical (sorted-key, compact) JSON dump of the config."""
    canon = json.dumps(
        cfg.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SessionWindow:
    start_ns: int
    quote_stop_ns: int
    flatten_end_ns: int
    end_ns: int


def _parse_hms(text: str) -> time:
    parts = [int(p) for p in text.split(":")]
    if not 2 <= len(parts) <= 3:
        raise ValueError(f"bad time {text!r}; expected HH:MM or HH:MM:SS")
    while len(parts) < 3:
        parts.append(0)
    return time(parts[0], parts[1], parts[2])


def _secs(t: time) -> int:
    return t.hour * 3600 + t.minute * 60 + t.second


def day_session(d: date, s: SessionConfig) -> SessionWindow:
    """Integer UTC ns boundaries of the session on calendar day ``d`` (local tz ``s.tz``)."""
    tz = ZoneInfo(s.tz)

    def ns(text: str) -> int:
        local = datetime.combine(d, _parse_hms(text), tzinfo=tz)
        return int(local.timestamp()) * _NS

    return SessionWindow(ns(s.start), ns(s.quote_stop), ns(s.flatten_end), ns(s.end))


def episode_session(start_ns: int, s: SessionConfig) -> SessionWindow:
    """Window for an RL episode starting at ``start_ns``.

    The flatten phase is the last ``episode_flatten_minutes``; the final quiet gap before the
    end is the same as the day session's (``end - flatten_end``).
    """
    gap_s = _secs(_parse_hms(s.end)) - _secs(_parse_hms(s.flatten_end))
    end = start_ns + s.episode_minutes * 60 * _NS
    return SessionWindow(
        start_ns=start_ns,
        quote_stop_ns=end - s.episode_flatten_minutes * 60 * _NS,
        flatten_end_ns=end - gap_s * _NS,
        end_ns=end,
    )
