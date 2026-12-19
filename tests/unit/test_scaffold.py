import importlib
import re
import tomllib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]

PACKAGES = [
    "engine",
    "rlmm",
    "rlmm.data",
    "rlmm.strategies",
    "rlmm.rl",
    "rlmm.eval",
]


@pytest.mark.parametrize("name", PACKAGES)
def test_package_imports(name: str) -> None:
    importlib.import_module(name)


def test_src_removed() -> None:
    assert not (ROOT / "src").exists()


def test_markers_registered(pytestconfig: pytest.Config) -> None:
    markers = "\n".join(pytestconfig.getini("markers"))
    assert re.search(r"^slow:", markers, re.M)
    assert re.search(r"^real_data:", markers, re.M)


def test_hftbacktest_pinned_exactly() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    dev = data["dependency-groups"]["dev"]
    pins = [d for d in dev if d.startswith("hftbacktest")]
    assert len(pins) == 1
    assert re.fullmatch(r"hftbacktest==\d+(\.\d+)*", pins[0])


def test_rng_fixture_seeded(rng: np.random.Generator) -> None:
    expected = np.random.default_rng(12345)
    assert rng.integers(0, 1_000_000) == expected.integers(0, 1_000_000)
