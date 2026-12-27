# T8b: Parquet store and LOBSTER rebuild check

## test-writer report
STATUS: done. FILES: tests/unit/test_store.py, tests/integration/test_lobster_rebuild.py, tests/integration/__init__.py
RESULT: collection ImportErrors (no store/lobster yet), as expected. Satisfiable (25 passed, 2 real-data skipped) against throwaway stubs outside the repo.
Assumptions: root = normalized/; path {root}/{source}/{ticker}/{YYYY-MM-DD}/{HH}.parquet with a zero-padded UTC hour; write returns paths in time order and [] for empty input; a wrong dtype on write or wrong columns on read → DataFormatError; file_sha256 → hex. Resync = a negative-ID ADD with event_row>0 at a price newly in the snapshot; resyncs must occur on both sides; the loader emits no CLEAR.
In-window = the message price is within the visible range of snapshot k or k-1 on its side (a side with <10 levels is fully visible; type 7 never). snapshots are checked against the CSV (not circular). Non-vacuity guard: 3222/4000 rows in window.
Orchestrator ruling: write_events replaces the whole day (it deletes existing hour files in that day dir first), so stale hours can't leak into iter_events.

## implementer report
STATUS: done. FILES: rlmm/data/store.py
- Found a T7 bug: lobster.cli_ingest writes under data/ rather than data/normalized/. Routed to T7.
- write_events replaces the whole day (validates first; not atomic). Extra fail-fast checks: decreasing ts, or an event outside UTC date `day`, raises DataFormatError. Databento's start-of-day snapshot ts may conflict; for T20.
- pyarrow-untyped diagnostics are suppressed at file level.
- real_data tests deselected (no LOBSTER sample). HUMAN gate N5.
## orchestrator verify: PASS (25 passed, 2 deselected; ruff and pyright clean)

## reviewer verdict (attempt 1): changes-needed
- [blocker] The rebuild test treats every negative-ID ADD as a resync and requires a new level, so it fails on the loader's size-neutral re-splits at visible prices (repro given), and can raise a bare ValueError.
- [blocker, scope] tests/integration/__init__.py is not in owns. Orchestrator ruling: ACCEPTED (an empty package marker required by the tests/ package layout T1 set up, the same as tests/unit/__init__.py).
- [minor] The anti-forcing guard only rejects CLEAR; on the fixture, require events per row to match the row's message.
- Outside T8b: `ruff check --no-cache` finds I001 in committed wave-1 tests (test_config, test_errors, test_schema), hidden by a stale ruff cache. Routed to a test-writer for an import-order fix. GLOBAL VERIFY now uses --no-cache.
→ retry 1/2: test-writer fixes the rebuild test; store.py unchanged.

## test-writer (retry 1): re-split = a negative ADD exactly offset by a same-row, same-side, same-price known-order cancel (each cancel used once); otherwise a resync, beyond k-1 visible (full) and in k. Bare ValueError removed. +1-level repro case, +5 rejection cases for re-seeding a visible level, +per-row events-follow-message guard on the fixture. 33 pass vs the current loader.
## orchestrator verify (retry 1, after T7 retry): PASS (33 passed, 2 deselected; pyright 0)

## reviewer verdict (retry 1): clean. The real-day test has never run (HUMAN gate N5).
