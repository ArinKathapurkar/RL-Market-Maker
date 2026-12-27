"""Result models, the schema-checked result writer, results hash and JSON Schema (D6).

Every result model lives in this module. A new model subclasses ``_ResultModel`` and is added to
``_MODELS`` so that ``json_schema()`` includes it.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict
from pydantic.json_schema import models_json_schema


class _ResultModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class RunManifest(_ResultModel):
    """Provenance of one run. The caller supplies every value, including ``git_sha``."""

    git_sha: str
    config_hash: str
    data_hashes: dict[str, str]
    seed: int
    engine_version: str
    backend: str
    created_at: datetime


class BotDayResult(_ResultModel):
    """Outcome of one bot on one ticker-day."""

    strategy: str
    seat: int
    ticker: str
    day: date
    pnl_usd: float
    maker_shares: int
    taker_shares: int
    fills: int
    max_abs_inventory: int
    leftover_inventory: int


class RunResult(_ResultModel):
    """All per-day, per-bot rows of one run."""

    manifest: RunManifest
    mode: Literal["isolated", "arena"]
    days: list[BotDayResult]


_MODELS: tuple[type[_ResultModel], ...] = (RunManifest, BotDayResult, RunResult)


def _revalidate[M: BaseModel](model: M) -> M:
    """Validate an instance from scratch.

    ``model_validate(instance)`` trusts the instance, so ``model_copy`` and ``model_construct``
    could smuggle in invalid values. Validating the dumped fields checks all of them again.
    """
    return type(model).model_validate(model.model_dump(warnings=False))


def write_result(model: BaseModel, path: Path) -> None:
    """Validate ``model`` and write it to ``path`` as canonical JSON.

    Keys are sorted and the bytes depend only on the content. The file is replaced atomically.

    Raises:
        pydantic.ValidationError: the model is invalid; nothing is written.
    """
    checked = _revalidate(model)
    text = json.dumps(
        checked.model_dump(mode="json"),
        sort_keys=True,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        tmp.write_bytes(f"{text}\n".encode())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def results_hash(result: RunResult) -> str:
    """SHA-256 hex digest of ``result``, excluding ``manifest.created_at``.

    Raises:
        pydantic.ValidationError: the result is invalid.
    """
    payload = _revalidate(result).model_dump(mode="json", exclude={"manifest": {"created_at"}})
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def json_schema() -> dict[str, Any]:
    """One Draft 2020-12 schema with every result model under ``$defs``."""
    _, combined = models_json_schema(
        [(model, "validation") for model in _MODELS], title="RLMM results"
    )
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", **combined}
