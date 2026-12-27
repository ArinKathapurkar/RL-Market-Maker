"""T14: result models v1, run manifest, result writer, results hash and JSON Schema."""

from __future__ import annotations

import inspect
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from jsonschema import Draft202012Validator
from pydantic import BaseModel, ValidationError

from rlmm.config import config_hash, load_config
from rlmm.data.store import file_sha256
from rlmm.eval import results
from rlmm.eval.results import (
    BotDayResult,
    RunManifest,
    RunResult,
    json_schema,
    results_hash,
    write_result,
)

REPO = Path(__file__).resolve().parents[2]

MANIFEST_FIELDS = {
    "git_sha",
    "config_hash",
    "data_hashes",
    "seed",
    "engine_version",
    "backend",
    "created_at",
}
DAY_FIELDS = {
    "strategy",
    "seat",
    "ticker",
    "day",
    "pnl_usd",
    "maker_shares",
    "taker_shares",
    "fills",
    "max_abs_inventory",
    "leftover_inventory",
}
RUN_FIELDS = {"manifest", "mode", "days"}
FIELDS = {"RunManifest": MANIFEST_FIELDS, "BotDayResult": DAY_FIELDS, "RunResult": RUN_FIELDS}


def manifest_data(**over: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "git_sha": "7a49baa0" * 5,
        "config_hash": "c" * 64,
        "data_hashes": {"AAPL/2012-06-21/13.parquet": "a" * 64, "MSFT/13.parquet": "b" * 64},
        "seed": 42,
        "engine_version": "0.1.0",
        "backend": "reference",
        "created_at": datetime(2026, 12, 26, 12, 0, 0, tzinfo=UTC),
    }
    data.update(over)
    return data


def day_data(**over: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "strategy": "fixed",
        "seat": 0,
        "ticker": "AAPL",
        "day": date(2012, 6, 21),
        "pnl_usd": -12.3456,
        "maker_shares": 1200,
        "taker_shares": 300,
        "fills": 15,
        "max_abs_inventory": 1000,
        "leftover_inventory": -100,
    }
    data.update(over)
    return data


def make_run() -> RunResult:
    return RunResult(
        manifest=RunManifest(**manifest_data()),
        mode="arena",
        days=[
            BotDayResult(**day_data()),
            BotDayResult(**day_data(strategy="skew", seat=1, pnl_usd=7.5, fills=3)),
        ],
    )


def with_day(run: RunResult, index: int, **update: Any) -> RunResult:
    """Copy of ``run`` with one day row changed. ``model_copy`` never validates."""
    days = list(run.days)
    days[index] = days[index].model_copy(update=update)
    return run.model_copy(update={"days": days})


def with_manifest(run: RunResult, **update: Any) -> RunResult:
    return run.model_copy(update={"manifest": run.manifest.model_copy(update=update)})


def reject_constant(token: str) -> None:
    raise AssertionError(f"non-standard JSON token {token!r}")


def assert_keys_sorted(text: str) -> None:
    def check(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        keys = [k for k, _ in pairs]
        assert keys == sorted(keys), f"keys not sorted: {keys}"
        return dict(pairs)

    json.loads(text, object_pairs_hook=check, parse_constant=reject_constant)


# --- models -----------------------------------------------------------------


@pytest.mark.parametrize("model", [RunManifest, BotDayResult, RunResult])
def test_models_have_exactly_the_specified_fields_all_required(model: type[BaseModel]) -> None:
    assert set(model.model_fields) == FIELDS[model.__name__]
    assert all(f.is_required() for f in model.model_fields.values())


@pytest.mark.parametrize("field", sorted(MANIFEST_FIELDS))
def test_manifest_missing_field_is_rejected(field: str) -> None:
    data = manifest_data()
    del data[field]
    with pytest.raises(ValidationError, match=field):
        RunManifest(**data)


@pytest.mark.parametrize("field", sorted(DAY_FIELDS))
def test_bot_day_missing_field_is_rejected(field: str) -> None:
    data = day_data()
    del data[field]
    with pytest.raises(ValidationError, match=field):
        BotDayResult(**data)


@pytest.mark.parametrize("mode", ["isolated", "arena"])
def test_both_modes_are_accepted(mode: str) -> None:
    run = RunResult.model_validate({"manifest": manifest_data(), "mode": mode, "days": []})
    assert run.mode == mode


def test_unknown_mode_is_rejected() -> None:
    with pytest.raises(ValidationError, match="mode"):
        RunResult.model_validate({"manifest": manifest_data(), "mode": "solo", "days": []})


def test_boundary_inventory_and_zero_activity_row_are_valid(tmp_path: Path) -> None:
    row = BotDayResult(
        **day_data(
            pnl_usd=0.0,
            maker_shares=0,
            taker_shares=0,
            fills=0,
            max_abs_inventory=0,
            leftover_inventory=-1000,
        )
    )
    path = tmp_path / "row.json"
    write_result(row, path)
    assert BotDayResult.model_validate_json(path.read_bytes()) == row


# --- round trip -------------------------------------------------------------


def test_run_result_round_trip(tmp_path: Path) -> None:
    run = make_run()
    path = tmp_path / "run.json"
    write_result(run, path)
    loaded = RunResult.model_validate_json(path.read_bytes())
    assert loaded == run
    assert loaded.manifest.created_at == run.manifest.created_at
    assert loaded.days[0].day == date(2012, 6, 21)
    assert results_hash(loaded) == results_hash(run)


def test_empty_days_round_trip(tmp_path: Path) -> None:
    run = make_run().model_copy(update={"days": []})
    path = tmp_path / "run.json"
    write_result(run, path)
    assert RunResult.model_validate_json(path.read_bytes()) == run


def test_manifest_can_be_written_alone_with_provenance_values(tmp_path: Path) -> None:
    data_file = tmp_path / "events.bin"
    data_file.write_bytes(b"synthetic events")
    cfg = load_config(REPO / "configs" / "default.yaml")
    manifest = RunManifest(
        **manifest_data(
            config_hash=config_hash(cfg),
            data_hashes={"events.bin": file_sha256(data_file)},
            seed=cfg.seed,
            backend="numba",
        )
    )
    path = tmp_path / "manifest.json"
    write_result(manifest, path)
    raw = json.loads(path.read_text())
    assert set(raw) == MANIFEST_FIELDS
    assert raw["config_hash"] == config_hash(cfg)
    assert raw["data_hashes"] == {"events.bin": file_sha256(data_file)}
    assert raw["seed"] == cfg.seed
    assert raw["git_sha"] == manifest.git_sha
    assert raw["engine_version"] == "0.1.0"
    assert raw["backend"] == "numba"
    assert RunManifest.model_validate_json(path.read_bytes()) == manifest


@settings(max_examples=50, deadline=None, derandomize=True)
@given(
    pnl=st.floats(allow_nan=False, allow_infinity=False),
    fills=st.integers(min_value=0, max_value=10**9),
    leftover=st.integers(min_value=-1000, max_value=1000),
    seed=st.integers(min_value=0, max_value=2**63 - 1),
)
def test_round_trip_property(pnl: float, fills: int, leftover: int, seed: int) -> None:
    run = with_day(make_run(), 0, pnl_usd=pnl, fills=fills, leftover_inventory=leftover)
    run = with_manifest(run, seed=seed)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "run.json"
        write_result(run, path)
        loaded = RunResult.model_validate_json(path.read_bytes())
    assert loaded == run
    assert results_hash(loaded) == results_hash(run)


# --- the writer refuses invalid output --------------------------------------


def _missing_day_field() -> BaseModel:
    data = day_data()
    del data["fills"]
    return BotDayResult.model_construct(**data)


def _missing_manifest_field_nested() -> BaseModel:
    data = manifest_data()
    del data["git_sha"]
    manifest = RunManifest.model_construct(**data)
    return make_run().model_copy(update={"manifest": manifest})


INVALID: list[tuple[str, Any, str]] = [
    ("nan_pnl", lambda: with_day(make_run(), 1, pnl_usd=math.nan), "pnl_usd"),
    ("inf_pnl", lambda: with_day(make_run(), 0, pnl_usd=math.inf), "pnl_usd"),
    ("neg_inf_pnl", lambda: with_day(make_run(), 0, pnl_usd=-math.inf), "pnl_usd"),
    (
        "nan_pnl_single_row",
        lambda: BotDayResult.model_construct(**day_data(pnl_usd=math.nan)),
        "pnl_usd",
    ),
    ("missing_field", _missing_day_field, "fills"),
    ("missing_nested_field", _missing_manifest_field_nested, "git_sha"),
    ("wrong_type", lambda: with_day(make_run(), 0, fills="many"), "fills"),
    ("fractional_shares", lambda: with_day(make_run(), 0, maker_shares=1.5), "maker_shares"),
    ("bad_mode", lambda: make_run().model_copy(update={"mode": "solo"}), "mode"),
    ("bad_seed", lambda: with_manifest(make_run(), seed="abc"), "seed"),
]


@pytest.mark.parametrize(
    ("build", "field"), [(b, f) for _, b, f in INVALID], ids=[n for n, _, _ in INVALID]
)
def test_writer_refuses_invalid_and_writes_nothing(tmp_path: Path, build: Any, field: str) -> None:
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(ValidationError, match=field):
        write_result(build(), out / "run.json")
    assert list(out.iterdir()) == []


def test_refused_write_leaves_existing_file_untouched(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    write_result(make_run(), path)
    before = path.read_bytes()
    with pytest.raises(ValidationError):
        write_result(with_day(make_run(), 0, pnl_usd=math.nan), path)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


# --- canonical, deterministic serialization ----------------------------------


def test_output_is_strict_json_with_sorted_keys(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    write_result(make_run(), path)
    assert_keys_sorted(path.read_text(encoding="utf-8"))


def test_output_bytes_are_deterministic(tmp_path: Path) -> None:
    a, b, c = (tmp_path / n for n in ("a.json", "b.json", "c.json"))
    write_result(make_run(), a)
    write_result(make_run(), b)
    assert a.read_bytes() == b.read_bytes()
    write_result(RunResult.model_validate_json(a.read_bytes()), c)
    assert c.read_bytes() == a.read_bytes()


def test_data_hash_insertion_order_does_not_matter(tmp_path: Path) -> None:
    run = make_run()
    reordered = with_manifest(
        run, data_hashes=dict(reversed(list(run.manifest.data_hashes.items())))
    )
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    write_result(run, a)
    write_result(reordered, b)
    assert a.read_bytes() == b.read_bytes()
    assert results_hash(run) == results_hash(reordered)


def test_writes_only_the_one_small_json_file(tmp_path: Path) -> None:
    days = [BotDayResult(**day_data(seat=i % 5, fills=i)) for i in range(200)]
    run = make_run().model_copy(update={"days": days})
    path = tmp_path / "run.json"
    write_result(run, path)
    assert list(tmp_path.iterdir()) == [path]
    assert path.stat().st_size < 1024 * len(days)
    assert len(json.loads(path.read_text())["days"]) == len(days)


# --- results_hash -------------------------------------------------------------


def test_hash_is_sha256_hex_and_stable() -> None:
    first = results_hash(make_run())
    assert re.fullmatch(r"[0-9a-f]{64}", first)
    assert results_hash(make_run()) == first


def test_hash_ignores_created_at_without_mutating_the_input() -> None:
    run = make_run()
    later = with_manifest(run, created_at=run.manifest.created_at + timedelta(days=3, seconds=1))
    assert results_hash(later) == results_hash(run)
    assert run == make_run()


@pytest.mark.parametrize("index", [0, 1])
def test_hash_changes_when_any_fill_count_changes(index: int) -> None:
    run = make_run()
    changed = with_day(run, index, fills=run.days[index].fills + 1)
    assert results_hash(changed) != results_hash(run)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("strategy", "microprice"),
        ("seat", 3),
        ("ticker", "MSFT"),
        ("day", date(2012, 6, 22)),
        ("pnl_usd", -12.3455),
        ("maker_shares", 1201),
        ("taker_shares", 301),
        ("max_abs_inventory", 999),
        ("leftover_inventory", 100),
    ],
)
def test_hash_covers_every_day_field(field: str, value: Any) -> None:
    run = make_run()
    assert results_hash(with_day(run, 0, **{field: value})) != results_hash(run)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("git_sha", "0" * 40),
        ("config_hash", "d" * 64),
        ("data_hashes", {"AAPL/2012-06-21/13.parquet": "e" * 64}),
        ("seed", 43),
        ("engine_version", "0.2.0"),
        ("backend", "numba"),
    ],
)
def test_hash_covers_every_other_manifest_field(field: str, value: Any) -> None:
    run = make_run()
    assert results_hash(with_manifest(run, **{field: value})) != results_hash(run)


def test_hash_covers_mode_and_row_count() -> None:
    run = make_run()
    assert results_hash(run.model_copy(update={"mode": "isolated"})) != results_hash(run)
    assert results_hash(run.model_copy(update={"days": run.days[:1]})) != results_hash(run)


@pytest.mark.parametrize("hash_seed", ["1", "2"])
def test_hash_is_identical_in_another_process(tmp_path: Path, hash_seed: str) -> None:
    path = tmp_path / "run.json"
    write_result(make_run(), path)
    code = (
        "import sys, pathlib\n"
        "from rlmm.eval.results import RunResult, results_hash\n"
        "data = pathlib.Path(sys.argv[1]).read_bytes()\n"
        "print(results_hash(RunResult.model_validate_json(data)))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        cwd=REPO,
        env={**os.environ, "PYTHONHASHSEED": hash_seed},
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == results_hash(make_run())


# --- JSON Schema --------------------------------------------------------------


def _walk(node: Any) -> Iterator[dict[str, Any]]:
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk(value)


def _object_schema(schema: dict[str, Any], name: str) -> dict[str, Any]:
    for node in _walk(schema):
        if node.get("title") == name and "properties" in node:
            return node
    raise AssertionError(f"json_schema() has no object schema for {name}")


def _defined_models() -> list[type[BaseModel]]:
    return [
        obj
        for _, obj in inspect.getmembers(results, inspect.isclass)
        if issubclass(obj, BaseModel)
        and obj.__module__ == results.__name__
        and not obj.__name__.startswith("_")
    ]


def _run_validator() -> Draft202012Validator:
    """Validator for a RunResult document, whether it is the schema root or a ``$defs`` entry."""
    schema = json_schema()
    if "RunResult" in schema.get("$defs", {}):
        schema = {"$defs": schema["$defs"], "$ref": "#/$defs/RunResult"}
    return Draft202012Validator(schema)


def test_schema_is_a_valid_json_serializable_schema() -> None:
    schema = json_schema()
    json.dumps(schema, allow_nan=False)
    Draft202012Validator.check_schema(schema)
    assert json_schema() == schema


def test_schema_contains_every_model_with_all_fields_required() -> None:
    schema = json_schema()
    models = _defined_models()
    assert {"RunManifest", "BotDayResult", "RunResult"} <= {m.__name__ for m in models}
    for model in models:
        node = _object_schema(schema, model.__name__)
        assert set(node["properties"]) == set(model.model_fields), model.__name__
    for name, fields in FIELDS.items():
        assert set(_object_schema(schema, name)["required"]) == fields, name


def test_written_file_validates_against_schema(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    write_result(make_run(), path)
    _run_validator().validate(json.loads(path.read_text()))


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda doc: doc["days"][0].pop("fills"),
        lambda doc: doc["days"][0].update(pnl_usd=None),
        lambda doc: doc["manifest"].pop("git_sha"),
        lambda doc: doc.update(mode="solo"),
    ],
    ids=["missing_fills", "null_pnl", "missing_git_sha", "bad_mode"],
)
def test_schema_rejects_corrupted_documents(tmp_path: Path, corrupt: Any) -> None:
    path = tmp_path / "run.json"
    write_result(make_run(), path)
    doc = json.loads(path.read_text())
    corrupt(doc)
    assert not _run_validator().is_valid(doc)
