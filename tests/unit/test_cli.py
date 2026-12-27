"""Tests for the Typer CLI skeleton (T6): six commands, lazy dispatch, missing-target exit 2."""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import re
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import typer
import typer.rich_utils
from typer.testing import CliRunner

runner = CliRunner()
ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")

# command -> (module path, function name)
SIMPLE_TARGETS: dict[str, tuple[str, str]] = {
    "backtest": ("rlmm.eval.runner", "cli_backtest"),
    "tune": ("rlmm.eval.tuning", "cli_tune"),
    "train": ("rlmm.rl.train", "cli_train"),
    "evaluate": ("rlmm.eval.runner", "cli_evaluate"),
    "export": ("rlmm.eval.export", "cli_export"),
}
INGEST_TARGETS = {
    "lobster": ("rlmm.data.lobster", "cli_ingest"),
    "databento": ("rlmm.data.databento", "cli_ingest"),
}
EXPECTED_COMMANDS = {"ingest", "backtest", "tune", "train", "evaluate", "export"}


def _app() -> typer.Typer:
    cli = importlib.import_module("rlmm.cli")
    app = cli.app
    assert isinstance(app, typer.Typer)
    return app


def _plain_help(monkeypatch: pytest.MonkeyPatch) -> str:
    """Return `--help` output with no color and a fixed width, whatever the environment (CI)."""
    for var in ("FORCE_COLOR", "PY_COLORS", "GITHUB_ACTIONS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("TERM", "dumb")
    monkeypatch.setenv("COLUMNS", "200")
    # Typer reads these from the environment once, at import, so patch the cached values too.
    monkeypatch.setattr(typer.rich_utils, "FORCE_TERMINAL", False)
    monkeypatch.setattr(typer.rich_utils, "COLOR_SYSTEM", None)
    monkeypatch.setattr(typer.rich_utils, "MAX_WIDTH", 200)
    result = runner.invoke(_app(), ["--help"], color=False)
    assert result.exit_code == 0
    return ANSI_ESCAPE.sub("", result.output)


def _install_fake(
    monkeypatch: pytest.MonkeyPatch, module: str, func: str, calls: list[tuple[Any, ...]]
) -> None:
    """Install a fake module (sys.modules and parent attribute) recording calls."""
    fake = types.ModuleType(module)

    def target(config: Path, **opts: Any) -> None:
        calls.append((config, opts))

    setattr(fake, func, target)
    monkeypatch.setitem(sys.modules, module, fake)
    parent, _, child = module.rpartition(".")
    parent_mod = importlib.import_module(parent)
    monkeypatch.setattr(parent_mod, child, fake, raising=False)


def _block_module(monkeypatch: pytest.MonkeyPatch, module: str) -> None:
    """Make `import module` fail regardless of whether the real module exists."""
    monkeypatch.setitem(sys.modules, module, None)
    parent, _, child = module.rpartition(".")
    parent_mod = importlib.import_module(parent)
    if hasattr(parent_mod, child):
        monkeypatch.delattr(parent_mod, child)


@pytest.fixture
def cfg(tmp_path: Path) -> Path:
    p = tmp_path / "cfg.yaml"
    p.write_text("seed: 1\n")
    return p


def test_app_is_typer() -> None:
    assert isinstance(_app(), typer.Typer)


def test_registered_commands_are_exactly_six() -> None:
    click_cmd = typer.main.get_command(_app())
    assert set(click_cmd.commands) == EXPECTED_COMMANDS  # type: ignore[attr-defined]
    assert len(click_cmd.commands) == 6  # type: ignore[attr-defined]


def test_help_lists_exactly_the_six_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    output = _plain_help(monkeypatch)
    for name in EXPECTED_COMMANDS:
        assert name in output
    # No extra commands: parse the Commands panel lines (rich box or plain).
    after = output.split("Commands", 1)[1]
    found = set()
    for line in after.splitlines():
        stripped = line.strip().strip("│|").strip()
        if stripped and not stripped.startswith(("╰", "╭", "─", "-")):
            found.add(stripped.split()[0])
    assert found == EXPECTED_COMMANDS


@pytest.mark.parametrize("cmd", sorted(SIMPLE_TARGETS))
def test_stubbed_target_called_with_parsed_path(
    cmd: str, cfg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module, func = SIMPLE_TARGETS[cmd]
    calls: list[tuple[Any, ...]] = []
    _install_fake(monkeypatch, module, func, calls)
    result = runner.invoke(_app(), [cmd, "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    config, _opts = calls[0]
    assert isinstance(config, Path)
    assert config == cfg


@pytest.mark.parametrize("source", sorted(INGEST_TARGETS))
def test_ingest_dispatches_by_source(
    source: str, cfg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, list[tuple[Any, ...]]] = {s: [] for s in INGEST_TARGETS}
    for s, (module, func) in INGEST_TARGETS.items():
        _install_fake(monkeypatch, module, func, calls[s])
    result = runner.invoke(_app(), ["ingest", source, "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    assert len(calls[source]) == 1
    for other, recorded in calls.items():
        if other != source:
            assert recorded == []
    config, opts = calls[source][0]
    assert isinstance(config, Path)
    assert config == cfg
    assert not opts.get("dry_run", False)


def test_ingest_dry_run_flag_is_forwarded(cfg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Any, ...]] = []
    _install_fake(monkeypatch, "rlmm.data.databento", "cli_ingest", calls)
    result = runner.invoke(_app(), ["ingest", "databento", "--config", str(cfg), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    assert calls[0][1].get("dry_run") is True


def test_ingest_rejects_unknown_source(cfg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Any, ...]] = []
    for module, func in INGEST_TARGETS.values():
        _install_fake(monkeypatch, module, func, calls)
    result = runner.invoke(_app(), ["ingest", "csv", "--config", str(cfg)])
    assert result.exit_code != 0
    assert calls == []


@pytest.mark.parametrize("cmd", sorted(SIMPLE_TARGETS))
def test_missing_module_exits_2_with_message(
    cmd: str, cfg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _block_module(monkeypatch, SIMPLE_TARGETS[cmd][0])
    result = runner.invoke(_app(), [cmd, "--config", str(cfg)])
    assert result.exit_code == 2
    assert f"not implemented yet: {cmd}" in result.output


@pytest.mark.parametrize("cmd", sorted(SIMPLE_TARGETS))
def test_module_without_target_function_exits_2(
    cmd: str, cfg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module, _func = SIMPLE_TARGETS[cmd]
    empty = types.ModuleType(module)
    monkeypatch.setitem(sys.modules, module, empty)
    parent, _, child = module.rpartition(".")
    monkeypatch.setattr(importlib.import_module(parent), child, empty, raising=False)
    result = runner.invoke(_app(), [cmd, "--config", str(cfg)])
    assert result.exit_code == 2
    assert f"not implemented yet: {cmd}" in result.output


@pytest.mark.parametrize("source", sorted(INGEST_TARGETS))
def test_ingest_missing_target_exits_2(
    source: str, cfg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _block_module(monkeypatch, INGEST_TARGETS[source][0])
    result = runner.invoke(_app(), ["ingest", source, "--config", str(cfg)])
    assert result.exit_code == 2
    assert "not implemented yet: ingest" in result.output


def test_missing_target_does_not_leak_between_tests(
    cfg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fake installed for one command must not satisfy a different, missing one."""
    calls: list[tuple[Any, ...]] = []
    _install_fake(monkeypatch, "rlmm.eval.runner", "cli_backtest", calls)
    _block_module(monkeypatch, "rlmm.rl.train")
    result = runner.invoke(_app(), ["train", "--config", str(cfg)])
    assert result.exit_code == 2
    assert calls == []


def test_dispatch_is_lazy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Importing rlmm.cli must not import any target module."""
    targets = [m for m, _ in SIMPLE_TARGETS.values()] + [m for m, _ in INGEST_TARGETS.values()]
    for m in targets:
        monkeypatch.delitem(sys.modules, m, raising=False)
    monkeypatch.delitem(sys.modules, "rlmm.cli", raising=False)
    importlib.import_module("rlmm.cli")
    for m in targets:
        assert m not in sys.modules or sys.modules[m] is None


def test_config_option_is_required() -> None:
    result = runner.invoke(_app(), ["backtest"])
    assert result.exit_code != 0


class _SourceFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Meta-path finder serving one module whose body is the given source."""

    def __init__(self, name: str, source: str) -> None:
        self.name = name
        self.source = source

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname == self.name:
            return importlib.util.spec_from_loader(fullname, self)
        return None

    def create_module(self, spec: Any) -> None:
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        exec(compile(self.source, f"<{self.name}>", "exec"), module.__dict__)


def _install_source(monkeypatch: pytest.MonkeyPatch, module: str, source: str) -> None:
    monkeypatch.delitem(sys.modules, module, raising=False)
    parent, _, child = module.rpartition(".")
    parent_mod = importlib.import_module(parent)
    if hasattr(parent_mod, child):
        monkeypatch.delattr(parent_mod, child)
    finder = _SourceFinder(module, source)
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    # Ensure a failed import leaves no residue.
    monkeypatch.setitem(sys.modules, module, sys.modules.get(module))
    monkeypatch.delitem(sys.modules, module)


def test_import_error_inside_target_propagates(cfg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_source(
        monkeypatch,
        "rlmm.eval.runner",
        "import definitely_not_a_real_dep_xyz\ndef cli_backtest(config, **opts): pass\n",
    )
    result = runner.invoke(_app(), ["backtest", "--config", str(cfg)])
    assert result.exit_code != 2
    assert isinstance(result.exception, ModuleNotFoundError)
    assert "definitely_not_a_real_dep_xyz" in str(result.exception)
    assert "not implemented yet" not in result.output


def test_import_error_inside_target_raises_with_catch_exceptions_false(
    cfg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_source(
        monkeypatch,
        "rlmm.eval.runner",
        "import definitely_not_a_real_dep_xyz\ndef cli_evaluate(config, **opts): pass\n",
    )
    with pytest.raises(ModuleNotFoundError, match="definitely_not_a_real_dep_xyz"):
        runner.invoke(_app(), ["evaluate", "--config", str(cfg)], catch_exceptions=False)


def test_attribute_error_during_target_import_propagates(
    cfg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_source(
        monkeypatch,
        "rlmm.eval.runner",
        "import os\nos.this_attribute_does_not_exist_xyz\ndef cli_backtest(config, **opts): pass\n",
    )
    result = runner.invoke(_app(), ["backtest", "--config", str(cfg)])
    assert result.exit_code != 2
    assert isinstance(result.exception, AttributeError)
    assert "not implemented yet" not in result.output


def test_ingest_target_import_failure_propagates(
    cfg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_source(
        monkeypatch,
        "rlmm.data.lobster",
        "import definitely_not_a_real_dep_xyz\ndef cli_ingest(config, **opts): pass\n",
    )
    result = runner.invoke(_app(), ["ingest", "lobster", "--config", str(cfg)])
    assert result.exit_code != 2
    assert isinstance(result.exception, ModuleNotFoundError)
    assert "not implemented yet" not in result.output


def test_cleanly_imported_module_missing_attribute_still_exits_2(
    cfg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_source(monkeypatch, "rlmm.eval.runner", "X = 1\n")
    result = runner.invoke(_app(), ["backtest", "--config", str(cfg)])
    assert result.exit_code == 2
    assert "not implemented yet: backtest" in result.output
