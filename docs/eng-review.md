# RL Market Maker Arena: plan (v3, CEO review in SCOPE REDUCTION)

Approved design doc (source of truth): ~/.gstack/projects/ArinKathapurkar-RL-Market-Maker/akathapurkar-main-design-20261217-164903.md
We build it together: I write the code and explain it, and you review and steer.

## Thesis
- How does a PPO market maker do against classical market makers, alone and when they all compete in one shared order book on real NASDAQ data?

## Approved so far
- D1: both modes, **Isolated** (control) and **Arena** (shared book on the same real flow).
- Approach B: the game-theory Arena. Premise 2 revised: fill-model sensitivity is a headline result, and Databento MBO is loaded before RL.
- Review mode: SCOPE REDUCTION. Deferrals only change *when* things ship; nothing is rejected.

## M1: minimum publishable core (agreed)
1. LOBSTER parser, normalized schema and book rebuilder, with the exact top-N test
2. numba matching engine: shadow book plus bot overlay, three queue models, latency and fees, ≥1M events/s benchmark
3. Isolated runs of the 4 baselines, with the hftbacktest oracle check
4. Arena mode with the split-fills test
5. Databento MBO cost check and ingestion; 12/3/5 date split; tuned baselines
6. Gym env and population-trained PPO
7. Headline results:
   - isolated vs Arena PnL per strategy, with block-bootstrap CIs;
   - a fill-model sensitivity table (queue model × fees);
   - regime attribution;
   - a README report.
8. React dashboard (D3: kept in M1): leaderboard, equity race, shared-ladder replay, regime heatmap. It reads precomputed results.
9. Docker, CI with a synthetic fixture, Vercel deploy

## Decision ledger
- D2 / GAME-THEORY: **Deferred to M2** (your answer to D2). Covers the payoff matrix, replicator dynamics, exploitability and spread compression. Starts right after M1.
- D3 / DASHBOARD: **Kept in M1** (your answer to D3). The React dashboard ships with the M1 results; the static README report stays too.
- D4 / IMPACT-SWITCH: **Deferred to TODOS** (your answer to D4).
- D5 / EXTRA-SENSITIVITY: **Deferred to TODOS** (your answer to D5). M1 keeps queue model × fees.

## NOT in M1
- M2: game-theory layer (D2)
- TODOS: impact/replenishment switch (D4); latency, clock, hidden-execution and half-life sensitivity rows (D5)
- Out of scope: reactive agent-based market, interactive "beat the RL" mode

## Why reduce
- About 40 new files [estimated] and about 35 h of CPU [estimated] stand between today and the first result you can show.
- M1 alone answers your Arena question honestly, and you chose to ship the dashboard with it (D3). M2 then adds the game theory on validated numbers.

---
# CEO review sections 1–11 (M1 scope)

## 1. Architecture
```
 data/raw (gitignored) ─► rlmm.data (LOBSTER, Databento loaders) ─► normalized Parquet (hour chunks)
                                                                      │
 rlmm.strategies (Fixed, Skew, A-S, Microprice, PPOPolicy) ──┐        ▼
   one Strategy interface: on_step(obs) -> (bid_off, ask_off)├─► rlmm.engine (numba)
                                                             │      shadow book + bot overlay,
 rlmm.rl (Gym env, population PPO) ── wraps engine ──────────┘      queue models, fees, latency
                                                                      │
 rlmm.eval (runner, metrics, bootstrap, regimes) ◄────────────────────┘
        │ writes results/vN/*.json + run manifests
        ▼
 dashboard/ (React + Vite, static) ──► Vercel     README report (matplotlib)
```
- Single points of failure: the engine's correctness (everything depends on it) and the Databento download (one-time).
- Rollback: the dashboard is static, so a rollback is redeploying the previous Vercel build (about 1 min). Results are versioned folders.
- **D6 (approved A):** results are written to `results/vN/` and checked against a JSON Schema. The runner refuses to write invalid files, and a CI contract test loads a fixture in the dashboard.

## 2. Error & rescue map
- **LOBSTER loader:**
  - unknown message type, non-monotonic timestamp or missing orderbook file → `DataFormatError(file, row)`. Fail fast; never skip silently.
- **Databento:**
  - auth failure → `BentoAuthError`. Message: set `DATABENTO_API_KEY`.
  - cost estimate above the credits limit → `BudgetExceeded`. Stop before downloading.
  - network failure → retry 3 times with backoff, then raise.
- **Engine invariants:**
  - negative depth, crossed shadow book, `volume_ahead` < 0, or inventory beyond the cap → `InvariantError(event_idx, state)`.
  - **D7 (approved A):** tests and CI fail fast. Batch runs quarantine the failing day: they write a report (event index plus state), exclude the day, and list it in the README.
- **PPO:**
  - NaN loss or exploding KL → stop the run and save the last good checkpoint plus a diagnostic file.
- **Result writer:**
  - schema validation failure → refuse to write; CI fails.

## 3. Security & threats
- The API key lives only in `.env`/env vars, and `.env` is gitignored. Likelihood: low. Mitigated.
- Raw-data leak through the repo or dashboard (licence): `data/` is gitignored, and a CI guard fails if `.dbn`/Parquet files go over a size limit. Mitigated by the approved licensing rules.
- No user input or backend (static site), so no injection or authorization surface.

## 4. Data-flow edge cases
- Flow: raw file → validate (schema, monotonic ts) → normalize (ticks, ns) → Parquet → engine → results JSON.
- Shadow paths:
  - empty or halted day;
  - **early-close half-days and halted days** are excluded before the date split, with replacement dates picked (**D8, approved A**);
  - duplicate order IDs → `DataFormatError`;
  - a corrupted partial download → checksum, then re-download.
- Dashboard edge cases:
  - scrubbing a long replay: load 5-minute chunks lazily;
  - a missing result file: show an explicit "no data" state;
  - slow mobile links: precomputed summaries are kept small.

## 5. Code quality
- Package `rlmm/` with modules `data`, `engine`, `strategies`, `rl`, `eval`, `report`. One `Strategy` interface for baselines and PPO, so the Arena takes a list of strategies.
- The engine core is small numba functions, with a matching pure-Python reference implementation of the same functions (see D9).
- Over-engineering watch: no plugin registry and no config framework beyond dataclasses plus YAML.

## 6. Tests
- Unit tests:
  - book rebuild vs LOBSTER top-N;
  - aggressor grouping and side;
  - sweep rule (an inside-spread bot absorbs flow, so a best-level bot doesn't advance);
  - clamp;
  - probabilistic update;
  - post-only clamp;
  - lifecycle (same price keeps the queue position);
  - flatten;
  - fees.
- Integration tests:
  - isolated fixed-spread vs hftbacktest (±5% fills, ±10% PnL);
  - Arena split fills (sum of bot fills ≤ aggressor size; no duplicates);
  - determinism (same seed → identical results hash).
- Performance: benchmark ≥1M events/s isolated and ≥300k Arena (marked slow, runs nightly or locally).
- **D9 (approved A):** a pure-Python reference engine, plus a property test on about 1,000 random synthetic streams in CI requiring identical fills between numba and the reference.
- Flakiness risk: seeded RNG only, and the benchmark is excluded from CI pass/fail.

## 7. Performance
- Memory: one MBO day is about 5–20M events × ~40 B ≈ 0.2–0.8 GB [estimated]. Days are streamed in hour chunks to stay well under 18 GB, and runs are serial.
- Slow paths: PPO training (about 19 h total [estimated]); the Arena with policy inference; the bootstrap (cheap).

## 8. Observability
- Every run writes a manifest: git SHA, config hash, data file hash, seed and engine version. This lets any number be traced back to a run.
- Structured logs record per-day fills, inventory min/max, invariant counters and wall-clock events/s.
- PPO: TensorBoard curves plus checkpoint metadata.

## 9. Deployment
- Static dashboard on Vercel, built from `results/vN`. CI runs tests on a synthetic fixture and a smoke backtest.
- Rollback: redeploy the previous build. No migrations or flags needed.

## 10. Trajectory
- M2 (game theory) needs N-seat Arena runs and frozen policies. The `Strategy` list API already supports both.
- Reversibility: 4/5. The main path dependency is the normalized schema, which is versioned.

## 11. Design & UX (dashboard in M1)
- What the user sees, in order:
  1. a one-sentence thesis plus the headline chart (isolated vs Arena PnL per strategy);
  2. the shared-ladder replay;
  3. the regime heatmap;
  4. method and limitations.
- Every view has loading, empty ("no results for this day") and error states.
- Mobile: the ladder collapses to the top 5 levels; tables scroll.
- Accessibility: color plus shape per bot (not color alone); keyboard play/pause/scrub.
- Matches the personal site's dark black/white/blue style.
- **D10 (approved A):** the public replay uses real Databento test days. The book is shown as coarse aggregated depth bands, and bot quotes and fills are shown exactly. A licence check is required before launch; if it fails, fall back to a synthetic day.
- Recommend running `/plan-design-review` before building the dashboard.

---
# Closing

## Decisions this review (all approved by you)
- D1: Isolated plus Arena
- D2: game theory moved to M2
- D3: dashboard kept in M1
- D4: impact switch deferred to TODOS
- D5: extra sensitivity rows deferred to TODOS
- D6: versioned result schema
- D7: fail-fast plus quarantine
- D8: exclude half-days
- D9: reference engine plus differential test
- D10: derived-band public replay

## TODOS.md (to create in the repo once you say start)
- **M2: game-theory layer.** 70-profile payoff matrix, replicator dynamics, best-response exploitability, spread-compression curve.
- **Impact/replenishment switch.** Also charge displaced volume to `consumed`, so absorbing flow has an effect.
- **Sensitivity rows:** latency (0/10 ms), clock (1 s), hidden executions excluded, impact half-life.
- **Open minor spec concerns:**
  - write the exact reward formula (Spooner's dampened PnL, cited correctly);
  - adverse-selection horizons (1 s, 10 s);
  - regime thresholds;
  - flip the leftover-inventory mark to 2 ticks against the position;
  - halt handling.

## Failure modes registry
- Engine bug skews every result → D9 differential test, hftbacktest oracle, D7 quarantine.
- PPO exploits fill-model artifacts → fill-model sensitivity table (queue model × fees) as a headline result.
- Databento cost above the free credits → `get_cost` first, then fall back to 1 ticker, 10 days, MBP-10.
- CPU budget overrun (about 35 h [estimated]) → fallbacks: 1-hour windows, 1 seed. Re-measure once real event counts are known.
- Licence blocks the public replay → D10 falls back to a synthetic day.
- Out of memory on the 18 GB Mac → hour-chunk streaming; serial runs only.

## Review status
- Outside voice: Codex isn't installed, so outside coverage is **unavailable**. Independent coverage came from one cold-read subagent and two spec-review rounds.
- Approval readiness: PASS. Every decision row is answered and nothing is pending.
- Next: `/plan-design-review` before the dashboard, and `/plan-eng-review` before coding if you want it. Otherwise say **start** and I'll begin M1 step 1 (LOBSTER parser and book rebuilder).

---
# ENG REVIEW: tech stack & locked architecture (target: approved design doc + this plan)

## Proposed stack (pending R1–R4 below; everything else is boring, proven defaults)
- **Python 3.12 + uv** (lockfile and reproducible envs), with ruff for lint/format and pyright (strict on public APIs)
- **Data:** the `databento` client; pyarrow and Polars write Parquet partitioned as `normalized/{source}/{ticker}/{date}/{hour}.parquet`; DuckDB for analysis queries
- **Engine core:** Python + numba (R2), using an array-based book with `cache=True` compilation. The pure-Python reference engine is the differential oracle (D9).
- **Strategies:** one Python `Strategy` protocol (`on_step(obs) -> Quote`). The baselines and the PPO policy all implement it, so the Arena takes `list[Strategy]`
- **RL:** Gymnasium env, PyTorch (CPU), Stable-Baselines3 PPO (R3). An `OpponentPool` samples frozen checkpoints and baselines, with 20% scripted-opponent mixing, plus a periodic external benchmark eval
- **Config and contracts:** pydantic v2 models loaded from YAML. Pydantic generates JSON Schema, which `json-schema-to-typescript` turns into dashboard types. This fulfils D6 without a hand-synced list.
- **Orchestration:** one Typer CLI (`rlmm ingest | backtest | tune | train | evaluate | export`) with a serial file-based job queue. No Ray or Airflow; the Mac runs one job at a time.
- **Run manifests:** git SHA, config hash, data hash, seed and engine version in JSON next to every result. TensorBoard for PPO training curves.
- **Results:** Parquet for fills, quotes and inventory series; JSON summaries. `export` writes web bundles (5-minute replay chunks with depth bands, per D10).
- **Dashboard:** a standalone React 19 + Vite + TypeScript app (R4). It uses ECharts for the charts, a custom Canvas order-book ladder and Tailwind, with Vitest and Playwright smoke tests.
- **Tests:** pytest, hypothesis (property and differential tests), pytest-benchmark (marked slow; not a CI gate)
- **Ship:** GitHub Actions running lint, types, fast tests, the dashboard build and a schema contract test. A multi-stage Docker image for the runner. The dashboard deploys statically to Vercel.

## How it accommodates later features
- M2 game theory reuses the same Arena with `list[Strategy]` and frozen PPO checkpoints loaded as strategies. The payoff matrix is a batch of `evaluate` jobs, and replicator dynamics is numpy over the result table.
- Impact switch and extra sensitivity rows (TODOS): engine config flags plus new manifest fields. No architecture change.
- A future interactive "beat the RL" mode: the same engine behind FastAPI. A browser-only version would need the engine ported to Rust/WASM; the reference engine and differential tests make that port safe.

## Scope challenge
- About 45 new files [estimated] (Python package ~28, engine ~8, dashboard ~12) and 6 subsystems, so the complexity gate trips. R1 (structure) is required.
- Already solved elsewhere, reused not rebuilt: hftbacktest as the oracle; SB3/CleanRL PPO; Polars/DuckDB I/O; ECharts.
- Research: [Layer 2] hftbacktest is moving its core to Rust "due to the limitations of Numba" for HF data sizes. SB3 has limited multi-agent support, so opponent-pool design matters more than the library choice. Self-play metrics can hide overfitting, which is why the external benchmark eval exists.

## Pending decisions
- **R1 STRUCTURE: approved Smaller arrangement** (your answer). `engine/`, `rlmm/{data,strategies,rl,eval}` and `dashboard/`, about 35 files.
- **R3 RL-LIB: approved Stable-Baselines3 PPO** (your answer), with the OpponentPool env wrapper.
- **R4 DASHBOARD-HOST: approved standalone React+Vite app** (your answer), in `dashboard/` and deployed to Vercel.
- **R2 ENGINE-CORE: approved Python + numba** (your answer, after the Rust vs Python explanation). Rust is recorded as a future option for a WASM/browser demo.

## LOCKED ARCHITECTURE (M1)
```
RL-Market-Maker/
├─ engine/                 (numba core + pure-Python reference)
│   book.py      array book: price levels, index-linked FIFO, typed dict order_id→slot
│   match.py     aggressor sweep, queue models (front/back/prob), clamp, post-only, latency, fees
│   sim.py       Simulator: advance_to(t) → Obs ; submit(quotes) ; flatten() ; invariants → InvariantError
│   reference.py slow, readable twin of book+match (oracle for differential tests)
├─ rlmm/
│   data/        lobster.py, databento.py, schema.py (ticks, ns, action map), calendar.py (half-day filter)
│   strategies/  base.py (Strategy protocol, Quote), fixed.py, skew.py, avellaneda.py, microprice.py, ppo.py
│   rl/          env.py (Gymnasium), opponents.py (OpponentPool, ε-mix), train.py (SB3 + callbacks)
│   eval/        runner.py (isolated/arena jobs), metrics.py, bootstrap.py, regimes.py,
│                tuning.py, results.py (pydantic models → JSON Schema), export.py, report.py
│   cli.py       Typer: ingest | backtest | tune | train | evaluate | export
├─ dashboard/              React 19 + Vite + TS, ECharts, Canvas ladder, Tailwind; types generated from schema
├─ configs/*.yaml          pydantic-validated
├─ tests/                  unit, property/differential (hypothesis), integration, contract, slow benchmarks
└─ .github/workflows/ci.yml, Dockerfile, pyproject.toml (uv), TODOS.md
```
```
 Databento/LOBSTER ─► data (validate, normalize) ─► Parquet (hour chunks)
                                                     │ stream
 Strategy[] ─ quotes ─► engine.Simulator ◄───────────┘
      ▲            obs │ fills/PnL/inventory (engine owns accounting)
      │                ▼
 rl.env (PPO + OpponentPool)        eval.runner ─► results/vN (Parquet + JSON, schema-checked) + manifest
                                                     │ export (depth bands, 5-minute chunks)
                                                     ▼
                                     dashboard (static) ─► Vercel
```
- **One owner per piece of state:** the engine owns the book, orders, fills, inventory and PnL. Strategies only see `Obs` and return `Quote`. Results are defined only in `eval/results.py`.
- **Second shape considered (design-twice):** every strategy as an event-callback object inside the numba loop. Rejected: numba can't call arbitrary Python per event, and the boundary would leak. The chosen shape has a 100 ms step boundary, so Python is called about 2×10⁵ times per day, which is cheap.
- **Red flags checked:**
  - price/tick conversion lives only in `data/schema.py`, so there's no leakage;
  - TS types and JSON Schema are generated, not hand-synced;
  - the strategy list is derived from config, so there's no hand-synced registry;
  - engine internals are private (`engine/_*`), with only `Simulator` exported.

## Section findings
- **Architecture:**
  - OK: engine/accounting ownership, the step boundary, the static deploy, and rollback by redeploying the previous build.
  - OK: databento auth/cost failures are named (`BentoAuthError`, `BudgetExceeded`).
- **Code quality:**
  - OK: no premature abstractions (no plugin registry, no Ray/Airflow).
  - WARNING (non-blocking): numba array bookkeeping is hard to read. `reference.py` serves as the readable spec.
- **Tests (test plan):**
  - unit tests: schema mapping, LOBSTER top-N rebuild with resync, aggressor grouping, sweep residual, clamp, probabilistic update, post-only, lifecycle, flatten, fees, half-day filter;
  - property/differential: numba vs reference on about 1,000 hypothesis streams;
  - integration: hftbacktest oracle (±5% fills, ±10% PnL), Arena split fills, seed determinism hash, quarantine path (D7);
  - contract: the dashboard loads fixture results generated from the schema (D6);
  - dashboard: Vitest units plus a Playwright smoke test (load, empty, error states).
  - Flakiness: seeded only; benchmarks excluded from CI.
- **Performance:**
  - numba `cache=True` avoids recompiles;
  - stream hour chunks (≤1 GB of RAM per day) [estimated];
  - SB3 uses `DummyVecEnv` (4 envs), not subprocesses, to respect 18 GB;
  - targets: ≥1M events/s isolated, ≥300k Arena;
  - M1 total compute about 3–10 h at target speed [estimated]. Re-measure after step 2.
- **Outside voice:** unavailable (Codex not installed). Coverage came from the earlier cold-read subagent and two spec-review rounds.

## Implementation order (M1)
1. Scaffold: uv, ruff, pyright, pytest, CI, `data/schema.py`
2. LOBSTER loader and rebuild test
3. `engine/reference.py`, then the numba engine, the differential test and the benchmark
4. Isolated baselines and the hftbacktest oracle
5. Arena and split-fills test
6. Databento cost check, ingestion and calendar
7. Tuning, then the env, OpponentPool and SB3 training
8. Evaluation, bootstrap, regimes, results schema and export
9. Dashboard
10. Docker, Vercel and README

## Status
- All decisions are answered: R1–R4 here, D1–D10 from the CEO review.
- Architecture is locked for M1. Say **start** to begin step 1.
