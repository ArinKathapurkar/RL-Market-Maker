"""Typer CLI: six commands, each lazily dispatching to a `cli_*` function in its owning module."""

from __future__ import annotations

import importlib
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer

app = typer.Typer(help="RL Market Maker Arena.", no_args_is_help=True, add_completion=False)

ConfigOpt = Annotated[Path, typer.Option("--config", help="Path to the YAML config.")]


class IngestSource(StrEnum):
    lobster = "lobster"
    databento = "databento"


def _not_implemented(cmd: str) -> NoReturn:
    typer.echo(f"not implemented yet: {cmd}", err=True)
    raise typer.Exit(code=2)


def _dispatch(cmd: str, module: str, func: str, config: Path, **opts: Any) -> None:
    """Import `module` lazily and call `func(config, **opts)`; exit 2 if the target is missing."""
    try:
        mod = importlib.import_module(module)
    except ModuleNotFoundError as exc:
        parts = module.split(".")
        missing = {".".join(parts[: i + 1]) for i in range(len(parts))}
        if exc.name not in missing:
            raise  # the target imported something that is itself missing: fail fast
        _not_implemented(cmd)
    target = getattr(mod, func, None)
    if target is None:
        _not_implemented(cmd)
    target(config, **opts)


@app.command()
def ingest(
    source: IngestSource,
    config: ConfigOpt,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Plan only; fetch nothing.")] = False,
) -> None:
    """Ingest raw data (lobster | databento) into normalized Parquet."""
    module = f"rlmm.data.{source.value}"
    _dispatch("ingest", module, "cli_ingest", config, dry_run=dry_run)


@app.command()
def backtest(config: ConfigOpt) -> None:
    """Run classical-strategy backtests."""
    _dispatch("backtest", "rlmm.eval.runner", "cli_backtest", config)


@app.command()
def tune(config: ConfigOpt) -> None:
    """Tune strategy parameters."""
    _dispatch("tune", "rlmm.eval.tuning", "cli_tune", config)


@app.command()
def train(config: ConfigOpt) -> None:
    """Train the PPO market maker."""
    _dispatch("train", "rlmm.rl.train", "cli_train", config)


@app.command()
def evaluate(config: ConfigOpt) -> None:
    """Evaluate bots in Isolated and Arena modes."""
    _dispatch("evaluate", "rlmm.eval.runner", "cli_evaluate", config)


@app.command()
def export(config: ConfigOpt) -> None:
    """Export schema-checked results for the dashboard."""
    _dispatch("export", "rlmm.eval.export", "cli_export", config)


if __name__ == "__main__":
    app()
