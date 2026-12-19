"""Regenerate (or --check) the committed synthetic LOBSTER fixture."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlmm.data.synthetic import SyntheticSpec, write_lobster_day  # noqa: E402

FIXTURE_DIR = ROOT / "tests" / "fixtures" / "synthetic"
SPEC = SyntheticSpec(seed=20120621, n_messages=4_000)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="exit 0 iff fixture is up to date")
    args = parser.parse_args()
    if not args.check:
        write_lobster_day(SPEC, FIXTURE_DIR)
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        fresh = [p for p in write_lobster_day(SPEC, Path(tmp))]
        committed = sorted(p.name for p in FIXTURE_DIR.glob("*") if p.is_file())
        ok = committed == sorted(p.name for p in fresh)
        for p in fresh:
            target = FIXTURE_DIR / p.name
            if not target.is_file() or target.read_bytes() != p.read_bytes():
                ok = False
                print(f"stale or missing: {target}", file=sys.stderr)
    if not ok:
        print("fixture out of date; run: uv run python scripts/make_fixture.py", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
