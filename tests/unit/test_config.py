"""Tests for rlmm.config: pydantic models, default.yaml, session windows, config hash."""

from __future__ import annotations

import calendar
import copy
import math
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import BaseModel, ValidationError

from rlmm.config import (
    EngineConfig,
    QueueModel,
    RunConfig,
    SessionConfig,
    TuningConfig,
    config_hash,
    day_session,
    episode_session,
    load_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_YAML = REPO_ROOT / "configs" / "default.yaml"
NS = 1_000_000_000


@pytest.fixture(scope="module")
def cfg() -> RunConfig:
    return load_config(DEFAULT_YAML)


@pytest.fixture
def raw() -> dict[str, Any]:
    with DEFAULT_YAML.open() as fh:
        return yaml.safe_load(fh)


def _utc_ns(y: int, m: int, d: int, hh: int, mm: int, ss: int = 0) -> int:
    """Independent UTC epoch ns (no zoneinfo)."""
    return calendar.timegm((y, m, d, hh, mm, ss)) * NS


def _get(obj: Any, path: str) -> Any:
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


# --------------------------------------------------------------------------- defaults
DEFAULTS: list[tuple[str, Any]] = [
    # session
    ("session.tz", "America/New_York"),
    ("session.start", "10:00"),
    ("session.quote_stop", "15:25"),
    ("session.flatten_end", "15:29:30"),
    ("session.end", "15:30"),
    ("session.flatten_interval_s", 10),
    ("session.leftover_penalty_ticks", 2),
    ("session.episode_minutes", 30),
    ("session.episode_flatten_minutes", 5),
    # rules
    ("rules.clock_ms", 100),
    ("rules.quote_size", 100),
    ("rules.inventory_cap", 1000),
    ("rules.max_offset", 5),
    # engine
    ("engine.queue_model", QueueModel.BACK),
    ("engine.prob_power", 2),
    ("engine.id_aware", None),
    ("engine.latency_entry_ms", 1),
    ("engine.latency_md_ms", 0),
    ("engine.source", "mbo"),
    # fees
    ("fees.maker_rebate", Decimal("0.0020")),
    ("fees.taker_fee", Decimal("0.0030")),
    # data
    ("data.lobster_date", date(2012, 6, 21)),
    ("data.lobster_tickers", ["MSFT", "AAPL"]),
    ("data.lobster_levels", 10),
    ("data.databento_dataset", "XNAS.ITCH"),
    ("data.databento_schema", "mbo"),
    ("data.tickers", []),
    ("data.n_days", 20),
    ("data.credits_limit_usd", 125.0),
    ("data.split", (12, 3, 5)),
    ("data.fallbacks", ["1_ticker", "10_days", "mbp10"]),
    # tuning
    ("tuning.penalty_lambda", 1e-4),
    ("tuning.mode", "isolated"),
    ("tuning.max_configs", 64),
    # ppo
    ("ppo.generations", 5),
    ("ppo.steps_per_generation", 2_000_000),
    ("ppo.n_envs", 4),
    ("ppo.eps_scripted", 0.2),
    ("ppo.opponent_count", (1, 4)),
    ("ppo.reward_eta", 0.5),
    ("ppo.max_sanity_configs", 4),
    ("ppo.n_actions", 49),
    # eval
    ("eval.arena_seats", ["fixed", "skew", "avellaneda", "microprice", "ppo"]),
    ("eval.arena_seeds", 3),
    (
        "eval.sensitivity_queue_models",
        [QueueModel.FRONT, QueueModel.BACK, QueueModel.PROBABILISTIC],
    ),
    ("eval.sensitivity_fees", ["default", "zero"]),
    ("eval.sensitivity_seeds", 1),
    ("eval.bootstrap_resamples", 10_000),
    ("eval.ci_level", 0.95),
    ("eval.block_minutes", 30),
    ("eval.regime_window_minutes", 5),
    ("eval.trend_efficiency_threshold", 0.5),
    ("eval.adverse_horizons_ms", [1000, 10_000]),
    # run
    ("results_version", "v1"),
]


@pytest.mark.parametrize(("path", "expected"), DEFAULTS, ids=[p for p, _ in DEFAULTS])
def test_default_yaml_value(cfg: RunConfig, path: str, expected: Any) -> None:
    actual = _get(cfg, path)
    assert actual == expected
    if isinstance(expected, Decimal):
        assert isinstance(actual, Decimal)


def test_default_yaml_loads_to_runconfig(cfg: RunConfig) -> None:
    assert isinstance(cfg, RunConfig)
    assert isinstance(cfg.seed, int)
    assert isinstance(cfg.session, SessionConfig)


def test_model_defaults_without_yaml() -> None:
    e = EngineConfig()
    assert e.queue_model is QueueModel.BACK
    assert e.prob_power == 2
    assert e.source == "mbo"
    s = SessionConfig()
    assert (s.start, s.end, s.episode_minutes) == ("10:00", "15:30", 30)


def test_queue_model_enum_values() -> None:
    assert QueueModel.FRONT.value == "front"
    assert QueueModel.BACK.value == "back"
    assert QueueModel.PROBABILISTIC.value == "probabilistic"
    assert len(QueueModel) == 3


# --------------------------------------------------------------------------- tuning grids
def _grid_sizes(t: TuningConfig) -> dict[str, int]:
    return {k: math.prod(len(v) for v in g.values()) for k, g in t.grids.items()}


def test_grids_cover_four_baselines(cfg: RunConfig) -> None:
    assert set(cfg.tuning.grids) == {"fixed", "skew", "avellaneda", "microprice"}


def test_grid_config_counts(cfg: RunConfig) -> None:
    assert _grid_sizes(cfg.tuning) == {
        "fixed": 5,
        "skew": 25,
        "avellaneda": 8,
        "microprice": 4,
    }


def test_grid_fixed_offsets_1_to_5(cfg: RunConfig) -> None:
    g = cfg.tuning.grids["fixed"]
    assert len(g) == 1
    assert list(next(iter(g.values()))) == [1, 2, 3, 4, 5]


def test_grid_skew_offsets_and_coefficients(cfg: RunConfig) -> None:
    g = cfg.tuning.grids["skew"]
    assert len(g) == 2
    value_lists = sorted((list(v) for v in g.values()), key=len)
    assert value_lists[0] == pytest.approx([0, 0.25, 0.5, 1, 2])
    assert value_lists[1] == pytest.approx([1, 2, 3, 4, 5])


def test_grid_avellaneda_gamma_logspaced(cfg: RunConfig) -> None:
    g = cfg.tuning.grids["avellaneda"]
    assert len(g) == 1
    gammas = list(next(iter(g.values())))
    assert len(gammas) == 8
    expected = [10 ** (-3 + 3 * i / 7) for i in range(8)]
    assert gammas == pytest.approx(expected, rel=1e-6)
    assert gammas[0] == pytest.approx(1e-3)
    assert gammas[-1] == pytest.approx(1.0)


def test_grid_microprice_offsets_0_to_3(cfg: RunConfig) -> None:
    g = cfg.tuning.grids["microprice"]
    assert len(g) == 1
    assert list(next(iter(g.values()))) == [0, 1, 2, 3]


def test_grid_over_64_rejected() -> None:
    with pytest.raises(ValidationError):
        TuningConfig(grids={"x": {"a": [float(i) for i in range(13)], "b": [1.0] * 5}})  # 65


def test_grid_exactly_64_accepted() -> None:
    t = TuningConfig(
        grids={"x": {"a": [float(i) for i in range(8)], "b": [float(i) for i in range(8)]}}
    )
    assert _grid_sizes(t) == {"x": 64}


def test_grid_each_strategy_checked_separately() -> None:
    ok = {"a": [float(i) for i in range(8)], "b": [float(i) for i in range(8)]}
    t = TuningConfig(grids={"x": ok, "y": copy.deepcopy(ok)})
    assert len(t.grids) == 2


def test_grid_over_64_rejected_via_yaml(raw: dict[str, Any], tmp_path: Path) -> None:
    raw["tuning"]["grids"]["fixed"] = {"a": list(range(9)), "b": list(range(8))}  # 72
    p = tmp_path / "big.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError):
        load_config(p)


# --------------------------------------------------------------------------- strictness
def test_unknown_top_level_key_rejected(raw: dict[str, Any], tmp_path: Path) -> None:
    raw["bogus"] = 1
    p = tmp_path / "x.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError):
        load_config(p)


@pytest.mark.parametrize(
    "section",
    ["session", "rules", "engine", "fees", "data", "tuning", "ppo", "eval"],
)
def test_unknown_nested_key_rejected(raw: dict[str, Any], tmp_path: Path, section: str) -> None:
    raw[section]["bogus"] = 1
    p = tmp_path / "x.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError):
        load_config(p)


def test_extra_forbidden_on_direct_construction() -> None:
    with pytest.raises(ValidationError):
        SessionConfig(nope=1)  # type: ignore[call-arg]


def test_invalid_enum_value_rejected(raw: dict[str, Any], tmp_path: Path) -> None:
    raw["engine"]["queue_model"] = "sideways"
    p = tmp_path / "x.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError):
        load_config(p)


def test_invalid_source_rejected(raw: dict[str, Any], tmp_path: Path) -> None:
    raw["engine"]["source"] = "csv"
    p = tmp_path / "x.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError):
        load_config(p)


def test_missing_seed_rejected(raw: dict[str, Any], tmp_path: Path) -> None:
    del raw["seed"]
    p = tmp_path / "x.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError):
        load_config(p)


def test_wrong_type_rejected(raw: dict[str, Any], tmp_path: Path) -> None:
    raw["rules"]["clock_ms"] = "fast"
    p = tmp_path / "x.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError):
        load_config(p)


# --------------------------------------------------------------------------- sessions
def test_day_session_edt(cfg: RunConfig) -> None:
    # 2012-06-21 is EDT (UTC-4): 10:00 ET = 14:00 UTC.
    w = day_session(date(2012, 6, 21), cfg.session)
    assert w.start_ns == _utc_ns(2012, 6, 21, 14, 0)
    assert w.quote_stop_ns == _utc_ns(2012, 6, 21, 19, 25)
    assert w.flatten_end_ns == _utc_ns(2012, 6, 21, 19, 29, 30)
    assert w.end_ns == _utc_ns(2012, 6, 21, 19, 30)


def test_day_session_known_epoch(cfg: RunConfig) -> None:
    # Literal: 2012-06-21T14:00:00Z = 1340287200
    assert day_session(date(2012, 6, 21), cfg.session).start_ns == 1_340_287_200 * NS


def test_day_session_est_uses_dst_offset(cfg: RunConfig) -> None:
    # 2012-12-19 is EST (UTC-5): 10:00 ET = 15:00 UTC.
    w = day_session(date(2012, 12, 19), cfg.session)
    assert w.start_ns == _utc_ns(2012, 12, 19, 15, 0)
    assert w.quote_stop_ns == _utc_ns(2012, 12, 19, 20, 25)
    assert w.flatten_end_ns == _utc_ns(2012, 12, 19, 20, 29, 30)
    assert w.end_ns == _utc_ns(2012, 12, 19, 20, 30)


def test_day_session_ordering_and_int_types(cfg: RunConfig) -> None:
    w = day_session(date(2012, 6, 21), cfg.session)
    assert w.start_ns < w.quote_stop_ns < w.flatten_end_ns < w.end_ns
    for v in (w.start_ns, w.quote_stop_ns, w.flatten_end_ns, w.end_ns):
        assert type(v) is int


def test_session_window_is_frozen(cfg: RunConfig) -> None:
    w = day_session(date(2012, 6, 21), cfg.session)
    with pytest.raises(AttributeError):
        w.start_ns = 0  # type: ignore[misc]


def test_episode_session_offsets(cfg: RunConfig) -> None:
    start = _utc_ns(2012, 6, 21, 15, 7, 13) + 123_456_789
    w = episode_session(start, cfg.session)
    assert w.start_ns == start
    assert w.quote_stop_ns == start + 25 * 60 * NS
    assert w.flatten_end_ns == start + (29 * 60 + 30) * NS
    assert w.end_ns == start + 30 * 60 * NS


def test_episode_session_follows_config() -> None:
    s = SessionConfig(episode_minutes=60, episode_flatten_minutes=10)
    w = episode_session(0, s)
    assert w.end_ns == 60 * 60 * NS
    assert w.quote_stop_ns == 50 * 60 * NS


# --------------------------------------------------------------------------- hash
def _shuffle_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _shuffle_keys(obj[k]) for k in reversed(list(obj))}
    if isinstance(obj, list):
        return [_shuffle_keys(x) for x in obj]
    return obj


def test_config_hash_is_sha256_hex(cfg: RunConfig) -> None:
    h = config_hash(cfg)
    assert isinstance(h, str)
    assert len(h) == 64
    int(h, 16)


def test_config_hash_deterministic(cfg: RunConfig) -> None:
    assert config_hash(cfg) == config_hash(load_config(DEFAULT_YAML))


def test_config_hash_stable_across_key_order(
    raw: dict[str, Any], cfg: RunConfig, tmp_path: Path
) -> None:
    p = tmp_path / "shuffled.yaml"
    p.write_text(yaml.safe_dump(_shuffle_keys(raw), sort_keys=False))
    assert config_hash(load_config(p)) == config_hash(cfg)


def test_config_hash_changes_with_seed(raw: dict[str, Any], cfg: RunConfig, tmp_path: Path) -> None:
    raw["seed"] = cfg.seed + 1
    p = tmp_path / "seed.yaml"
    p.write_text(yaml.safe_dump(raw))
    assert config_hash(load_config(p)) != config_hash(cfg)


def test_config_hash_changes_with_nested_value(
    raw: dict[str, Any], cfg: RunConfig, tmp_path: Path
) -> None:
    raw["rules"]["max_offset"] = 4
    p = tmp_path / "nested.yaml"
    p.write_text(yaml.safe_dump(raw))
    assert config_hash(load_config(p)) != config_hash(cfg)


def test_all_sections_are_models(cfg: RunConfig) -> None:
    for name in ("session", "rules", "engine", "fees", "data", "tuning", "ppo", "eval"):
        assert isinstance(getattr(cfg, name), BaseModel)
