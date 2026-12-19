# RL-Market-Maker

## 1. Project overview
RL Market Maker Arena asks one question honestly: how does a PPO market maker perform against classical market makers (fixed spread, inventory skew, Avellaneda-Stoikov, microprice), alone and when they all compete in one shared order book replayed from real NASDAQ data? A numba matching engine replays historical events into a "shadow book" with a bot overlay, three queue-position models, latency and fees. It runs in **Isolated** mode (one bot per run, the control) and **Arena** mode (N bots share the book; fills are split, never duplicated). The deliverable is a defensible experiment, not a profitable bot. Headline results are isolated-vs-Arena PnL with block-bootstrap CIs, a fill-model sensitivity table and regime attribution, published as a README report and a static React dashboard. Milestone M1 is the current scope; the game-theory layer is M2.

## Source of truth
- `docs/eng-review.md`: CEO review, eng review and **locked M1 architecture**. It is newer and reviewed.
- `docs/design.md`: the approved design doc. It holds the detailed engine and experiment spec (normalization, queue models, sweep rule, flatten, fees).
- **Where they disagree, `docs/eng-review.md` wins.** Known overrides:
  - The game-theory layer (payoff matrix, replicator dynamics, exploitability, spread compression) is **M2**, not v1.
  - The impact/replenishment switch and the latency, clock, hidden-execution and half-life sensitivity rows are deferred to TODOS. M1 sensitivity covers queue model × fees only.
  - Layout: the code lives in top-level `engine/` and `rlmm/`, not in `src/`.
  - Early-close half-days and halted days are excluded before the date split (D8).
- For tasks, `PLAN.md` is the source of truth (written by another session).
- Do not edit `docs/design.md` or `docs/eng-review.md` unless the user asks.

## 2. Tech stack & conventions
- **Python 3.12**, managed with **uv** (`pyproject.toml` + `uv.lock`).
- **Engine:** numba (`cache=True`) plus a pure-Python reference twin.
- **Data:** databento, pyarrow and Polars write Parquet; DuckDB for analysis.
- **RL:** Gymnasium, PyTorch (CPU) and Stable-Baselines3 PPO, using `DummyVecEnv` (4 envs, no subprocesses).
- **Config and contracts:**
  - pydantic v2 models loaded from YAML in `configs/`;
  - JSON Schema is generated from the pydantic models;
  - TypeScript types are generated from that schema with `json-schema-to-typescript`.
- **CLI:** Typer (`rlmm ingest | backtest | tune | train | evaluate | export`).
- **Dashboard:** React 19, Vite, TypeScript, ECharts, a Canvas ladder and Tailwind; tested with Vitest and Playwright.
- **Tests:** pytest, hypothesis and pytest-benchmark.
- **Lint and format:** ruff.
- **Typecheck:** pyright, strict on public APIs.
- **Layout (locked):**
  ```
  engine/      book.py, match.py, sim.py (exports Simulator only), reference.py; internals private as engine/_*.py
  rlmm/        data/, strategies/, rl/, eval/, cli.py
  dashboard/   standalone React app
  configs/     *.yaml
  tests/       unit/, property/, integration/, contract/, benchmarks/   (subfolders: proposed)
  results/vN/  schema-checked outputs + run manifests; only small json/csv/md/png files are committed (npz/npy/parquet/pt/pkl/zip are gitignored)
  data/        raw + normalized data, gitignored
  ```
- **Ownership rules:**
  - The engine alone owns book, orders, fills, inventory and PnL.
  - Strategies see only `Obs` and return `Quote`.
  - Price/tick conversion lives only in `rlmm/data/schema.py`.
  - Result models live only in `rlmm/eval/results.py`.
- **No over-engineering:** no plugin registry, no Ray/Airflow, no config framework beyond pydantic + YAML.
- **Naming:**
  - snake_case modules and functions, PascalCase classes;
  - errors end in `Error` (`DataFormatError`, `InvariantError`, `BentoAuthError`; `BudgetExceeded` is a named exception);
  - test files are `test_<module>.py` (proposed).
- **Units:** prices are integer `price_ticks` and timestamps are `ts_ns` (UTC epoch nanoseconds). Never use float prices inside the engine.
- **Determinism:** randomness comes only from a seeded `numpy.random.Generator`, and the seed goes into the run manifest.
- **Errors:** fail fast with named exceptions. Never skip bad data silently.
- **Style (proposed):** ruff line length 100; ruff rule sets `E,F,I,B,UP,SIM`; full type hints on all public functions.
- **Dashboard package manager (proposed):** npm.
- **Commit style (proposed):** Conventional Commits (`feat:`, `fix:`, `test:`, `chore:`).
- `src/` is an empty leftover from the repo template and is unused (proposed: delete it in the scaffold task).

## 3. Commands
```bash
uv sync                                          # install (Python)
uv run pytest -m "not slow"                      # fast tests (CI gate)
uv run pytest -m slow                            # benchmarks (local/nightly, not a gate)
uv run ruff check . && uv run ruff format --check .   # lint
uv run pyright                                   # typecheck
npm --prefix dashboard ci && npm --prefix dashboard run lint && npm --prefix dashboard run build && npm --prefix dashboard test   # dashboard (once it exists)
```

**GLOBAL VERIFY** (chains everything; the dashboard part is skipped until `dashboard/package.json` exists):
```bash
uv sync && uv run ruff check . && uv run ruff format --check . && uv run pyright && uv run pytest -m "not slow" && { [ ! -f dashboard/package.json ] || { npm --prefix dashboard ci && npm --prefix dashboard run lint && npm --prefix dashboard run build && npm --prefix dashboard test; }; }
```
GLOBAL VERIFY can't pass until the scaffold task creates `pyproject.toml`.

## Testing requirements (from docs/eng-review.md §6 and Section findings)
- **Unit tests:**
  - schema mapping (LOBSTER types 1–7 and Databento actions to the normalized `action` set);
  - LOBSTER top-N book rebuild **with level resync**, matched exactly after every message whose price is in the visible levels;
  - aggressor grouping (same `ts_ns` and resting side) and side inference;
  - a hidden execution filling a bot;
  - the sweep rule and residual: a bot inside the spread fully absorbs an aggressor, and a bot at the best level does **not** advance;
  - the clamp (`volume_ahead ≤ depth ahead`);
  - the probabilistic update (`c × x²`, deterministic);
  - the post-only clamp;
  - order lifecycle (the same price keeps its queue position; a new price loses it; partial-fill remainders keep their position);
  - the end-of-day flatten;
  - fees (maker rebate and taker fee);
  - the half-day/halt calendar filter.
- **Property and differential tests:**
  - numba engine vs `engine/reference.py` on about 1,000 hypothesis-generated synthetic streams;
  - the fills must be identical.
- **Integration tests:**
  - isolated fixed-spread vs hftbacktest: fills within ±5% and PnL within ±10% (`back` maps to risk-averse, `probabilistic` to power n=2);
  - Arena split fills: the sum of bot fills is ≤ the aggressor size, with no duplicates;
  - determinism: the same seed gives an identical results hash;
  - the D7 quarantine path: a batch run excludes the failing day and writes a report.
- **Contract test:** the dashboard loads fixture results generated from the pydantic JSON Schema (D6). The result writer refuses invalid output.
- **Dashboard tests:** Vitest units plus a Playwright smoke test of the load, empty ("no data") and error states.
- **Error paths that need tests:**
  - `DataFormatError(file,row)`: unknown message type, non-monotonic timestamp, missing file or duplicate order ID;
  - `InvariantError(event_idx,state)`: negative depth, crossed shadow book, `volume_ahead < 0` or inventory beyond the cap;
  - `BentoAuthError`;
  - `BudgetExceeded`;
  - PPO NaN or KL blow-up, which must save the last good checkpoint.
- **Performance:**
  - targets are ≥1M events/s isolated and ≥300k events/s Arena;
  - these tests are marked `@pytest.mark.slow` and excluded from CI pass/fail.
- **CI data:** use only the synthetic fixture produced by the generator script. Never commit or require raw Databento data.
- **Seeding:** seeded RNG only. No wall-clock or unseeded randomness in tests.

## 4. Orchestrator rules: applies ONLY to the main/orchestrator session. Subagents ignore this section.
> If you are a subagent (explorer, test-writer, implementer, reviewer), skip this section. Your own system prompt plus section 5 govern you. For example, "never write feature code" below binds the orchestrator, **not** the implementer.

- `PLAN.md` is the source of truth for tasks. Keep each task's `status` current: `todo | in-progress | review | done | blocked`.
- **Delegate** every task to the subagent named in its `agent` field:
  - pass the task block verbatim plus the PLAN.md header;
  - run independent tasks in parallel (tasks whose `owns` don't overlap and that don't depend on each other).
- **Never** write feature code yourself, and never edit files a task owns.
- When a worker reports done:
  1. Run the task's `verify` command yourself.
  2. Pass → send the task to `reviewer`. VERDICT clean → mark the task done.
  3. Verify fails, or the reviewer says changes-needed → send the task back to the same agent type with the failure output or review.
  4. After **2 failed retries**, mark the task `blocked` and tell the user.
- Write each worker's report (and the review verdict) to `status/T<n>.md`.
- After each wave:
  1. Run GLOBAL VERIFY.
  2. **Stop for the user's review** before starting the next wave.

### Reporting (orchestrator only)
The user wants to see what the orchestrator is doing at every step.
1. Before each wave, print a dispatch table:
   `| Task | Title | Agent(s) | Runs in parallel with | Verify command |`
   and one sentence on what this wave delivers toward its milestone.
2. As each task moves, print ONE line, e.g.:
   - `[T5] test-writer → 6 tests written, failing as expected`
   - `[T5] implementer → done, verify ✅ (6/6)`
   - `[T5] reviewer → clean ✓` or `[T5] reviewer → changes-needed: <1-line summary> → retry 1/2`
3. Mirror progress in the cmux sidebar via Bash (skip silently if cmux isn't available):
   - `cmux set-status wave "Wave N: k/m done" --icon hammer`
   - `cmux set-progress <done/total> --label "Wave N"`
   - `cmux log --level success|error --source T<n> "<same 1-line update>"`
4. After each wave, print a wave report:
   - what was built (plain English, 3–5 bullets);
   - table: task | status | tests | review verdict | retries;
   - GLOBAL VERIFY result;
   - deviations from PLAN.md and why;
   - what's next and any upcoming HUMAN gates.
   Then commit `wave N: <summary>` and run `cmux notify`.
5. Never summarize a subagent's work as "done" without its verify result.

## 5. Rules for all agents (orchestrator and every subagent)
- Never edit files outside your task's `owns`.
- Never weaken, skip, xfail or delete tests to make them pass. Never loosen tolerances or verify commands either.
- If you are blocked (you need a file outside `owns`, the spec is ambiguous, or a dependency is missing), stop and report. Don't work around it.
- Follow `docs/eng-review.md` over `docs/design.md` when they conflict.
- Never commit secrets (`.env`, `DATABENTO_API_KEY`) or raw data (`data/`).
