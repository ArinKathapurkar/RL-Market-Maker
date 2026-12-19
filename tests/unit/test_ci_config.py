"""Tests for .github/workflows/ci.yml and TODOS.md (T6)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / ".github" / "workflows" / "ci.yml"
TODOS = ROOT / "TODOS.md"


@pytest.fixture(scope="module")
def ci() -> dict[Any, Any]:
    assert CI.is_file(), f"missing {CI}"
    data = yaml.safe_load(CI.read_text())
    assert isinstance(data, dict)
    return data


def _triggers(ci: dict[Any, Any]) -> Any:
    # PyYAML parses the bare key `on` as boolean True.
    if "on" in ci:
        return ci["on"]
    assert True in ci, "no 'on' trigger block"
    return ci[True]


def _steps(ci: dict[Any, Any]) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for job in ci["jobs"].values():
        steps.extend(job.get("steps", []))
    assert steps
    return steps


def _run_lines(ci: dict[Any, Any]) -> list[str]:
    return [s["run"] for s in _steps(ci) if isinstance(s.get("run"), str)]


def _all_text(ci: dict[Any, Any]) -> str:
    return "\n".join(_run_lines(ci))


def test_triggers_push_and_pull_request(ci: dict[Any, Any]) -> None:
    trig = _triggers(ci)
    names = set(trig) if isinstance(trig, dict | list) else {trig}
    assert {"push", "pull_request"} <= names


def test_uses_uv(ci: dict[Any, Any]) -> None:
    uses = [str(s.get("uses", "")) for s in _steps(ci)]
    text = _all_text(ci)
    assert any("setup-uv" in u for u in uses) or "uv " in text
    assert "uv sync" in text


@pytest.mark.parametrize(
    "needle",
    [
        "ruff check",
        "ruff format --check",
        "pyright",
        'pytest -m "not slow"',
    ],
)
def test_runs_required_commands(ci: dict[Any, Any], needle: str) -> None:
    runs = _run_lines(ci)
    normalized = [r.replace("'not slow'", '"not slow"') for r in runs]
    assert any(needle in r for r in normalized), f"no step runs {needle!r}"


def test_check_commands_run_through_uv(ci: dict[Any, Any]) -> None:
    text = _all_text(ci)
    for tool in ("ruff check", "pyright", "pytest"):
        assert f"uv run {tool}" in text


def _guard_step(ci: dict[Any, Any]) -> str:
    for run in _run_lines(ci):
        low = run.lower()
        if "git ls-files" in low and "parquet" in low and "dbn" in low:
            return run
    pytest.fail("no guard step inspecting git ls-files for *.dbn* / *.parquet")


def test_guard_step_blocks_raw_data_patterns(ci: dict[Any, Any]) -> None:
    run = _guard_step(ci)
    assert ".dbn" in run
    assert ".parquet" in run
    assert "exit 1" in run or "false" in run


def test_guard_step_checks_size_outside_fixtures(ci: dict[Any, Any]) -> None:
    run = _guard_step(ci)
    assert "tests/fixtures" in run
    # 5 MB threshold expressed in some common form.
    assert any(tok in run for tok in ("5242880", "5M", "5m", "5 * 1024", "5*1024", "-size"))


def test_guard_step_runs_before_or_independent_of_tests(ci: dict[Any, Any]) -> None:
    # The guard must be a real step (not continue-on-error).
    for step in _steps(ci):
        run = step.get("run")
        if isinstance(run, str) and "git ls-files" in run.lower() and "parquet" in run.lower():
            assert not step.get("continue-on-error", False)


@pytest.fixture(scope="module")
def todos() -> str:
    assert TODOS.is_file(), f"missing {TODOS}"
    return TODOS.read_text().lower()


def test_todos_m2_game_theory(todos: str) -> None:
    assert "m2" in todos
    assert "game" in todos and "theory" in todos


def test_todos_impact_switch_with_clamp_at_zero(todos: str) -> None:
    assert "impact" in todos
    assert "clamp" in todos
    assert "visible" in todos and "depth" in todos
    assert "0" in todos


@pytest.mark.parametrize("keyword", ["latency", "clock", "hidden", "half-life"])
def test_todos_sensitivity_rows(todos: str, keyword: str) -> None:
    assert keyword in todos
    assert "sensitivity" in todos


def test_todos_leftover_mark_flip_marked_done(todos: str) -> None:
    lines = [ln for ln in todos.splitlines() if "leftover" in ln and "mark" in ln]
    assert lines, "no line about the leftover-mark flip"
    assert any(("done" in ln) or ("[x]" in ln) or ("✅" in ln) for ln in lines)
