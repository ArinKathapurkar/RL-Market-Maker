# Cross-task follow-ups (orchestrator notes)
- T20 (Databento): MBO normally follows a fill (T/F) with its own C record. Mapping F→exec_visible AND applying the C would double-debit (from the T8 review).
- T1 pyproject (no owner now): torch has no CPU index pin, so Linux CI would pull CUDA; add --strict-markers to addopts.
- T4: the Quote docstring says "from the shadow touch" but N1 says from the mid.
- Env: NODE_OPTIONS points at a missing cmux preload; run pyright with `env -u NODE_OPTIONS` until cmux is restarted.
- T20: store.write_events rejects events outside the UTC date; settle which Databento timestamp (ts_event vs ts_recv; start-of-day snapshot) is stored.
- CI: real_data tests are collected under -m 'not slow' and skip only when files are absent. Fine in CI; they run locally once the sample is downloaded.
- pyproject (no owner): add [tool.ruff.lint.isort] known-first-party = ["rlmm","engine"] so import classification doesn't depend on whether a module exists yet.
