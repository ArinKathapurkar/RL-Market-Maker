# PLAN: RL Market Maker Arena, M1

## HEADER
- **Goal:** a portfolio piece for quant and MLE interviews. The deliverable is an **honest comparison**, not a profitable bot: how a population-trained PPO market maker does against four classical market makers (fixed spread, inventory skew, Avellaneda-Stoikov, microprice), alone (**Isolated**) and in one shared book (**Arena**), on replayed NASDAQ data. Results are reported with block-bootstrap CIs, a queue-model × fees sensitivity table and regime attribution.
- **Architecture:**
  - `rlmm/data` normalizes LOBSTER and Databento MBO into one integer event table (Parquet, hour chunks);
  - `engine/` is a numba kernel with a pure-Python reference twin: shadow book plus bot overlay, residual sweep, three queue models, 1 ms latency, fees, flatten;
  - `engine.Simulator` exposes `advance_to → Obs` and `submit(Quote)`, and owns all accounting;
  - strategies (`rlmm/strategies`) see only `Obs` and return `Quote`;
  - `rlmm/rl` wraps the Simulator in a Gymnasium env with an OpponentPool for SB3 PPO;
  - `rlmm/eval` runs jobs, computes metrics, bootstrap and regimes, and writes schema-checked `results/vN/`;
  - `dashboard/` is a static React app; one Typer CLI ties it together.
- **Single source of truth for spec values and decisions:** `docs/decisions.md`. Cite its §d (spec snapshot), §b (decided N1–N17), §e (decided Q1–Q5) and §f (definitions). Precedence: user answers > `docs/eng-review.md` > `docs/eng-review-addendum.md` > `docs/design.md`.
- **Process:** CLAUDE.md §4–5. When a task has `agent: test-writer → implementer`, test-writer writes the failing tests (the `tests/` files in `owns`) first, then implementer writes the rest.
- **User-owned tasks (`agent: user`):** T24–T26 (the RL work in `rlmm/rl/` and `rlmm/strategies/ppo.py`) are written by the user. The orchestrator never dispatches subagents for them and never edits their `owns`. When wave 7 is reached, it stops and hands over to the user. Once the user says a task is done, the orchestrator runs that task's `verify` and sends it to `reviewer` (if the user wants a review), then marks it done. Tasks that depend on T26 (T30) wait for it. The interfaces and done_when in those blocks stay the contract that the rest of the pipeline relies on.
- **GLOBAL VERIFY:**
```bash
uv sync && uv run ruff check . && uv run ruff format --check . && uv run pyright && uv run pytest -m "not slow" && { [ ! -f dashboard/package.json ] || { npm --prefix dashboard ci && npm --prefix dashboard run lint && npm --prefix dashboard run build && npm --prefix dashboard test; }; }
```

## Open questions
None. Q1–Q5 were resolved on 2026-12-19; see `docs/decisions.md` §e. Each resolved rule is quoted in the done_when of the tasks it affects.
- **Q1:** the clamp runs only after depth decreases driven by cancels, modifies or clears. Depth decreases driven by executions move bots only through the residual sweep.
- **Q2:** the mid and the marks use the shadow book. The post-only clamp uses the combined opposite best (shadow plus other bots' active quotes).
- **Q3:** depth bands are one frame per second; per side, levels 1, 2–5 and 6–10, rounded down to the nearest 100 shares.
- **Q4:** run `/plan-design-review` after wave 9 and before wave 10. The orchestrator stops for it.
- **Q5:** fill rate = filled ÷ submitted shares; markout = sign·(mid(t+h) − price) in ticks per share, size-weighted, at 1 s and 10 s; max drawdown on cumulative equity; Sharpe = mean ÷ std of daily PnL × √252.

## Waves → milestones
| Wave | Milestone | Tasks |
|---|---|---|
| 1 | M1.1 Foundations & data | T1–T6 |
| 2 | M1.1 Foundations & data | T7–T8b (T7, T8, T8b) |
| 3 | M1.2 Engine | T9–T11 |
| 4 | M1.2 Engine | T12–T14 |
| 5 | M1.3 Baselines, Isolated & Arena | T15–T19 |
| 6 | M1.4 Real data & PPO | T20–T23 |
| 7 | M1.4 Real data & PPO | T24–T26 (**user-owned**) |
| 8 | M1.5 Results & ship | T27–T30 |
| 9 | M1.5 Results & ship | T31–T34 |
| 10 | M1.5 Results & ship | T35–T38 |

---

# Wave 1: M1.1 Foundations (scaffold, configs, shared types, fixtures)

## T1: Scaffold the Python project and package layout
- wave: 1 / milestone: M1.1 / depends_on: none / agent: implementer
- context: Create the uv project and the empty package skeleton for the locked R1 layout, so every later task has a place to put code. Pin every Python dependency M1 will need, so later tasks never touch `pyproject.toml`. Delete the unused template folder `src/`.
- owns:
  - `pyproject.toml`, `uv.lock`;
  - empty `__init__.py` for `engine/`, `rlmm/`, `rlmm/data/`, `rlmm/strategies/`, `rlmm/rl/`, `rlmm/eval/`;
  - `tests/conftest.py`, `tests/unit/test_scaffold.py`;
  - delete `src/`.
- reads: CLAUDE.md §2–3, docs/eng-review.md (Proposed stack, LOCKED ARCHITECTURE)
- interfaces:
  - Python `>=3.12,<3.13`;
  - runtime deps: numpy, numba, polars, pyarrow, duckdb, databento, gymnasium, torch (CPU), stable-baselines3, tensorboard, typer, pydantic>=2, pyyaml, exchange_calendars, matplotlib, jsonschema;
  - dev deps: pytest, hypothesis, pytest-benchmark, ruff, pyright, hftbacktest (pinned `==` to one exact version);
  - console script `rlmm = "rlmm.cli:app"`;
  - pytest marker `slow` registered, plus `real_data` (tests that need gitignored files under `data/raw`);
  - ruff: line length 100, rules `E,F,I,B,UP,SIM`;
  - pyright: strict on `engine/` and `rlmm/`, excluding `tests/`;
  - `tests/conftest.py` provides a fixture `rng` = `numpy.random.default_rng(12345)`.
- done_when:
  - `uv sync` succeeds from a clean checkout;
  - every package imports;
  - `src/` is gone;
  - the `slow` and `real_data` markers are registered (unknown markers raise an error under `--strict-markers`);
  - the hftbacktest version is pinned exactly;
  - ruff and pyright pass on the empty packages.
- verify: `uv sync && uv run pytest tests/unit/test_scaffold.py -q --strict-markers && uv run ruff check . && uv run ruff format --check . && uv run pyright && test ! -d src`
- gate: none
- status: done

## T2: Normalized event schema, unit conversions and named errors
- wave: 1 / milestone: M1.1 / depends_on: T1 / agent: test-writer → implementer
- context: Every source becomes one integer event table. Price/tick and timestamp conversion lives **only** here (CLAUDE.md ownership rule). The source-specific action maps live here too, so the loaders stay thin. All named exceptions live in one module.
- owns: `rlmm/data/schema.py`, `rlmm/errors.py`, `tests/unit/test_schema.py`, `tests/unit/test_errors.py`
- reads: docs/decisions.md §d "Data and normalization", §f; docs/design.md "Normalized data and book seeding"
- interfaces:
  ```python
  class Action(IntEnum): ADD=0; CANCEL_PARTIAL=1; CANCEL_FULL=2; MODIFY=3; EXEC_VISIBLE=4; EXEC_HIDDEN=5; CLEAR=6; HALT=7
  BID: int = 1; ASK: int = -1
  EVENT_DTYPE: np.dtype  # ts_ns i8, side i1, price_ticks i8, size i8, order_id i8, action i1, agg_group i8 (-1 = none)
  def empty_events(n: int) -> np.ndarray
  def dollars_to_ticks(price: Decimal | int, *, source: Literal["lobster","databento"], tick_size: Decimal) -> int  # LOBSTER $×1e4, Databento 1e-9; DataFormatError if not on-tick
  def ticks_to_dollars(ticks: int, tick_size: Decimal) -> Decimal
  def lobster_ts_to_ns(seconds_after_midnight: Decimal, trading_date: date) -> int  # ET → UTC epoch ns (zoneinfo America/New_York)
  LOBSTER_TYPE_MAP: Mapping[int, Action | None]  # 6 → None (dropped+logged)
  def map_databento_action(action: str, *, has_resting: bool, remaining_after: int) -> Action | None
  def fee_units(dollars_per_share: Decimal) -> int  # integer 1e-4 $/share
  # rlmm/errors.py
  class DataFormatError(Exception): def __init__(self, file: str, row: int, msg: str)
  class InvariantError(Exception): def __init__(self, event_idx: int, state: Mapping[str, object])
  class BentoAuthError(Exception); class BudgetExceeded(Exception): def __init__(self, estimate_usd: float, limit_usd: float)
  class TrainingDivergedError(Exception)
  ```
- done_when:
  - LOBSTER types 1–7 map exactly per spec (6 → None, 7 → HALT);
  - Databento mapping:
    - A → ADD;
    - C → CANCEL_PARTIAL if `remaining_after > 0`, else CANCEL_FULL;
    - M → MODIFY;
    - T or F with resting → EXEC_VISIBLE;
    - T without resting → EXEC_HIDDEN;
    - R → CLEAR;
    - N → None;
    - an unknown code raises `DataFormatError`;
  - LOBSTER 5853400 at a $0.01 tick → 58534 ticks, and a 1e-9 Databento price converts the same way;
  - an off-tick price raises;
  - `lobster_ts_to_ns(34200, 2012-06-21)` equals 09:30 ET as UTC ns, and a DST date is checked too;
  - every error carries its fields in `str()`;
  - no float appears in the conversion paths (Decimal or int only).
- verify: `uv run pytest tests/unit/test_schema.py tests/unit/test_errors.py -q && uv run ruff check rlmm tests && uv run ruff format --check rlmm tests && uv run pyright rlmm/data/schema.py rlmm/errors.py`
- gate: none
- status: done

## T3: Pydantic config models and default.yaml
- wave: 1 / milestone: M1.1 / depends_on: T1 / agent: test-writer → implementer
- context: Every parameter in the spec snapshot becomes a validated pydantic v2 field with its default, loaded from YAML. Later tasks read config and never hardcode spec values. It also defines how a session window (10:00–15:30 day, or a 30-minute RL episode) becomes integer ns boundaries.
- owns: `rlmm/config.py`, `configs/default.yaml`, `tests/unit/test_config.py`
- reads: docs/decisions.md §b (N2, N6, N7, N10–N13, N17) and §d (all)
- interfaces:
  ```python
  class SessionConfig(BaseModel): tz="America/New_York"; start="10:00"; quote_stop="15:25"; flatten_end="15:29:30"; end="15:30"; flatten_interval_s=10; leftover_penalty_ticks=2; episode_minutes=30; episode_flatten_minutes=5
  class AgentRules(BaseModel): clock_ms=100; quote_size=100; inventory_cap=1000; max_offset=5
  class QueueModel(StrEnum): FRONT="front"; BACK="back"; PROBABILISTIC="probabilistic"
  class EngineConfig(BaseModel): queue_model=QueueModel.BACK; prob_power=2; id_aware: bool | None = None; latency_entry_ms=1; latency_md_ms=0; source: Literal["lobster","mbo","mbp10"]="mbo"
  class FeeConfig(BaseModel): maker_rebate=Decimal("0.0020"); taker_fee=Decimal("0.0030")
  class DataConfig(BaseModel): lobster_dir; lobster_date=date(2012,6,21); lobster_tickers=["MSFT","AAPL"]; lobster_levels=10; databento_dataset="XNAS.ITCH"; databento_schema="mbo"; tickers: list[str]=[]; n_days=20; credits_limit_usd=125.0; split=(12,3,5); fallbacks=["1_ticker","10_days","mbp10"]
  class TuningConfig(BaseModel): grids: dict[str, dict[str, list[float]]]; penalty_lambda=1e-4; mode="isolated"; max_configs=64  # validator: product of each grid ≤ max_configs
  class PPOConfig(BaseModel): generations=5; steps_per_generation=2_000_000; n_envs=4; eps_scripted=0.2; opponent_count=(1,4); reward_eta=0.5; max_sanity_configs=4; n_actions=49
  class EvalConfig(BaseModel): arena_seats=["fixed","skew","avellaneda","microprice","ppo"]; arena_seeds=3; sensitivity_queue_models=[front,back,probabilistic]; sensitivity_fees=["default","zero"]; sensitivity_seeds=1; bootstrap_resamples=10_000; ci_level=0.95; block_minutes=30; regime_window_minutes=5; trend_efficiency_threshold=0.5; adverse_horizons_ms=[1000,10_000]
  class RunConfig(BaseModel): seed: int; results_version: str="v1"; session; rules; engine; fees; data; tuning; ppo; eval
  def load_config(path: Path) -> RunConfig     # pydantic ValidationError on bad input
  def config_hash(cfg: RunConfig) -> str       # sha256 of canonical JSON
  @dataclass(frozen=True) class SessionWindow: start_ns: int; quote_stop_ns: int; flatten_end_ns: int; end_ns: int
  def day_session(d: date, s: SessionConfig) -> SessionWindow
  def episode_session(start_ns: int, s: SessionConfig) -> SessionWindow  # quote_stop = start+25m, flatten_end = start+29m30s, end = start+30m
  ```
- done_when:
  - `configs/default.yaml` loads and every default equals the decisions.md value (one assertion per field);
  - the N10 tuning grids are present:
    - fixed offsets 1–5;
    - skew 5 offsets × {0, .25, .5, 1, 2};
    - A-S 8 log-spaced γ from 1e-3 to 1;
    - microprice offsets 0–3;
  - a grid with more than 64 configs is rejected;
  - unknown keys are rejected (`extra="forbid"`);
  - `day_session(2012-06-21)` gives the correct UTC ns for 10:00, 15:25, 15:29:30 and 15:30 ET;
  - `config_hash` is stable across key order.
- verify: `uv run pytest tests/unit/test_config.py -q && uv run ruff check rlmm tests && uv run ruff format --check rlmm tests && uv run pyright rlmm/config.py`
- gate: none
- status: done

## T4: Shared interfaces: Strategy, Quote, Obs and engine record types
- wave: 1 / milestone: M1.1 / depends_on: T1 / agent: test-writer → implementer
- context: This freezes the N1 boundary. Strategies see only `Obs` and return `Quote` (tick offsets). The engine's numpy record dtypes and the kernel protocol are shared by the reference and numba backends, so the differential test compares like with like. `Obs` carries both shadow and combined L1 so Q2 can be answered without changing the type.
- owns: `rlmm/strategies/base.py`, `engine/_types.py`, `tests/unit/test_strategy_base.py`, `tests/unit/test_engine_types.py`
- reads: docs/decisions.md §b N1, N15; §d "Agent rules", "Engine"; §e Q2; §f
- interfaces:
  ```python
  # rlmm/strategies/base.py
  @dataclass(frozen=True, slots=True) class Quote: bid_offset: int | None; ask_offset: int | None   # 0..5 or None; __post_init__ raises ValueError outside 0..5
  @dataclass(frozen=True, slots=True) class Obs:
      ts_ns: int; time_left_ns: int; can_quote: bool
      shadow_bid: int; shadow_ask: int; shadow_bid_size: int; shadow_ask_size: int   # historical book L1 (price_ticks, shares)
      book_bid: int; book_ask: int; book_bid_size: int; book_ask_size: int           # shadow + all bots' active quotes
      inventory: int; own_bid: int | None; own_ask: int | None
      @property def mid_x2(self) -> int   # shadow_bid + shadow_ask
  class Strategy(Protocol): name: str; def reset(self, seed: int) -> None; def on_step(self, obs: Obs) -> Quote
  def to_offsets(bid_price: float | None, ask_price: float | None, mid: float, max_offset: int = 5) -> Quote  # rounds away from mid (bid: ceil(mid-bid), ask: ceil(ask-mid)), clips 0..max_offset; None passes through
  # engine/_types.py
  SRC_LOBSTER, SRC_MBO, SRC_MBP10 = 0, 1, 2;  Q_FRONT, Q_BACK, Q_PROB = 0, 1, 2
  OP_NEW, OP_CANCEL, OP_TAKE = 0, 1, 2
  OP_DTYPE: np.dtype     # ts_ns i8, bot i4, side i1, kind i1, price_ticks i8, size i8, order_ref i8
  FILL_DTYPE: np.dtype   # ts_ns i8, event_idx i8, bot i4, side i1, price_ticks i8, size i8, maker b1, agg_group i8, order_ref i8
  ORDER_DTYPE: np.dtype  # bot i4, side i1, price_ticks i8, remaining i8, volume_ahead i8, active_from_ns i8, order_ref i8
  @dataclass(frozen=True) class KernelParams: source: int; queue_model: int; id_aware: bool; prob_power: int; n_bots: int
  class Kernel(Protocol):
      def run(self, events: np.ndarray, start: int, until_ts: int, ops: np.ndarray) -> tuple[int, np.ndarray]  # → next event idx, fills
      def l1(self) -> tuple[int, int, int, int]            # shadow bid, ask, bid_size, ask_size
      def top_n(self, n: int) -> np.ndarray                # (n,4) bid_px, bid_sz, ask_px, ask_sz
      def bot_orders(self) -> np.ndarray                   # ORDER_DTYPE
  @dataclass class BotAccount: inventory: int; cash_ticks: int; maker_shares: int; taker_shares: int; mark_ticks_x2: int
  def resolve_id_aware(source: int, queue_model: int, id_aware: bool | None) -> bool  # per §f
  ```
- done_when:
  - `Quote(6, 0)` raises `ValueError`;
  - `to_offsets`:
    - mid 100.5, bid 100.2 → bid offset 1 (rounded away from mid);
    - prices more than 5 ticks away clip to 5;
    - a bid above the mid → offset 0;
  - `mid_x2` is an integer, including on a half-tick mid;
  - a class with `name`, `reset` and `on_step` satisfies `Strategy` (`isinstance` with `runtime_checkable`);
  - the dtypes have the exact field order above;
  - `resolve_id_aware`:
    - (MBO, PROB, None) → False;
    - (MBP10, any) → False;
    - (LOBSTER, BACK, None) → True;
    - an explicit False wins.
- verify: `uv run pytest tests/unit/test_strategy_base.py tests/unit/test_engine_types.py -q && uv run ruff check engine rlmm tests && uv run ruff format --check engine rlmm tests && uv run pyright rlmm/strategies/base.py engine/_types.py`
- gate: none
- status: done

## T5: Synthetic LOBSTER-format fixture generator
- wave: 1 / milestone: M1.1 / depends_on: T2 / agent: test-writer → implementer
- context: CI never uses real data. A seeded generator emits a small but realistic day in LOBSTER file format: a message CSV plus a consistent N-level orderbook CSV. It covers adds, partial and full cancels, visible and hidden executions, multi-level sweeps sharing one timestamp, a level-1 depletion that pulls a deep price into the top N, and orders older than the window. The committed fixture comes from this script.
- owns: `rlmm/data/synthetic.py`, `scripts/make_fixture.py`, `tests/fixtures/synthetic/` (generated `*_message_10.csv` and `*_orderbook_10.csv`, ≤2 MB total), `tests/unit/test_synthetic.py`
- reads: docs/design.md "Normalized data and book seeding", "Aggressor reconstruction"; LOBSTER file-format description (message columns: time, type, order_id, size, price, direction)
- interfaces:
  ```python
  @dataclass(frozen=True) class SyntheticSpec: seed: int; n_messages: int = 20_000; levels: int = 10; tick: int = 100; start_s: int = 34_200; end_s: int = 57_600
  def generate_lobster_day(spec: SyntheticSpec) -> tuple[np.ndarray, np.ndarray]  # message rows (n,6), orderbook rows (n, 4*levels) in LOBSTER units
  def write_lobster_day(spec: SyntheticSpec, out_dir: Path, ticker: str = "SYNTH", date_str: str = "2012-06-21") -> tuple[Path, Path]
  ```
- done_when:
  - output is deterministic for a seed (byte-identical files);
  - the orderbook rows are consistent with the generator's own book after every message;
  - the stream contains at least one of each:
    - type 1, 2, 3, 4, 5 and 6 messages;
    - a multi-level same-timestamp sweep;
    - a level-1 depletion that brings an unseen price into the top 10;
    - a message referencing an order ID from before the window;
  - timestamps are non-decreasing;
  - the committed fixture equals the output of `uv run python scripts/make_fixture.py`.
- verify: `uv run pytest tests/unit/test_synthetic.py -q && uv run python scripts/make_fixture.py --check && uv run ruff check rlmm scripts tests && uv run pyright rlmm/data/synthetic.py`
- gate: none
- status: done

## T6: CLI skeleton, CI workflow and TODOS.md
- wave: 1 / milestone: M1.1 / depends_on: T1, T3 / agent: test-writer → implementer
- context: The locked Typer CLI has six commands. Each dispatches lazily to a `cli_*` function in its owning module, so later tasks never edit `cli.py`. CI runs GLOBAL VERIFY minus the dashboard, plus a guard against committing raw data. TODOS.md records the deferred items from eng-review.
- owns: `rlmm/cli.py`, `.github/workflows/ci.yml`, `TODOS.md`, `tests/unit/test_cli.py`, `tests/unit/test_ci_config.py`
- reads: docs/eng-review.md (Closing → TODOS.md, §3 Security, §9 Deployment); docs/decisions.md §a R2, R13, R17
- interfaces:
  - `app = typer.Typer()`;
  - commands and their dispatch targets:
    - `ingest SOURCE {lobster|databento} --config PATH [--dry-run]` → `rlmm.data.lobster.cli_ingest` / `rlmm.data.databento.cli_ingest`;
    - `backtest --config` → `rlmm.eval.runner.cli_backtest`;
    - `tune --config` → `rlmm.eval.tuning.cli_tune`;
    - `train --config` → `rlmm.rl.train.cli_train`;
    - `evaluate --config` → `rlmm.eval.runner.cli_evaluate`;
    - `export --config` → `rlmm.eval.export.cli_export`;
  - every target has the signature `(config: Path, **opts) -> None`;
  - a missing target prints `not implemented yet: <cmd>` and exits 2.
- done_when:
  - `rlmm --help` lists exactly the 6 commands;
  - a stubbed target is called with a parsed `Path`;
  - a missing target exits 2;
  - ci.yml (parsed as YAML) runs on push and PR, uses uv, and runs ruff check, ruff format --check, pyright and `pytest -m "not slow"`;
  - ci.yml has a step that fails if any tracked file matches `*.dbn*` or `*.parquet`, or is over 5 MB outside `tests/fixtures`;
  - TODOS.md lists:
    - M2 game theory;
    - the impact switch (including the visible-depth clamp at 0);
    - the latency, clock, hidden-execution and half-life sensitivity rows;
    - the leftover-mark flip, marked done by spec.
- verify: `uv run pytest tests/unit/test_cli.py tests/unit/test_ci_config.py -q && uv run rlmm --help && uv run ruff check rlmm tests && uv run pyright rlmm/cli.py`
- gate: none
- status: done

---

# Wave 2: M1.1 LOBSTER ingestion and book rebuild

## T7: LOBSTER loader → normalized events (seeding, resync, unknown IDs)
- wave: 2 / milestone: M1.1 / depends_on: T2, T3, T5 / agent: test-writer → implementer
- context: This converts a LOBSTER message + orderbook pair into the normalized event table. Every LOBSTER quirk is handled here, so any downstream book just applies events:
  - seeding from the first orderbook row as aggregate (negative-ID) adds;
  - level resync when a price enters the top N, as an aggregate add for (snapshot size − known size at that price);
  - unknown IDs rewritten to their level's aggregate ID;
  - type 6 dropped and logged.
- owns: `rlmm/data/lobster.py`, `tests/unit/test_lobster.py`
- reads: docs/decisions.md §d "Data and normalization", §f; docs/design.md "Normalized data and book seeding"
- interfaces:
  ```python
  @dataclass(frozen=True) class LobsterDay: events: np.ndarray; snapshots: np.ndarray; event_row: np.ndarray  # event_row[i] = message row index that produced event i
  def load_lobster_day(message_csv: Path, orderbook_csv: Path, *, trading_date: date, tick_size: Decimal, levels: int) -> LobsterDay
  def cli_ingest(config: Path, *, dry_run: bool = False) -> None   # writes normalized Parquet via rlmm.data.store
  ```
- done_when:
  - seed events precede the first message, and each has negative `order_id`, unique per (side, price);
  - a cancel or execution of an unknown ID debits that price's aggregate;
  - when a level enters the visible top N, a resync ADD of exactly (snapshot size − known size) is emitted;
  - DataFormatError(file, row) is raised for:
    - an unknown type;
    - a non-monotonic timestamp;
    - a missing file;
    - a duplicate add order ID;
    - a negative resync size;
  - type 6 is dropped with a log record;
  - type 7 maps to HALT;
  - output is deterministic;
  - it runs on `tests/fixtures/synthetic`.
- verify: `uv run pytest tests/unit/test_lobster.py -q && uv run ruff check rlmm tests && uv run pyright rlmm/data/lobster.py`
- gate: none
- status: done

## T8: Reference shadow book (pure Python)
- wave: 2 / milestone: M1.1 / depends_on: T2, T4 / agent: test-writer → implementer
- context: This is the readable book half of `engine/reference.py`: price levels with per-level FIFO of historical orders, applying normalized events. It is the oracle for the numba book (T10), and T11 builds on it.
- owns: `engine/reference.py`, `tests/unit/test_reference_book.py`
- reads: docs/decisions.md §d "Engine", §f; docs/design.md "Divergence policy", "Normalized data"
- interfaces:
  ```python
  class ReferenceBook:
      def apply(self, ev: np.void, event_idx: int) -> None   # one EVENT_DTYPE record
      def l1(self) -> tuple[int, int, int, int]
      def top_n(self, n: int) -> np.ndarray                   # (n,4) like Kernel.top_n; empty levels = (0,0)
      def level_orders(self, side: int, price: int) -> list[tuple[int, int]]  # FIFO [(order_id, size)]
  ```
- done_when:
  - ADD appends to the back of the FIFO, while a negative ID (aggregate) goes to the **front**;
  - MODIFY: a price change or size increase moves the order to the back of the new level, and a size decrease keeps its place;
  - partial and full cancels and visible executions reduce or remove the order;
  - EXEC_HIDDEN leaves the book unchanged;
  - CLEAR empties the book;
  - InvariantError(event_idx, state) is raised for:
    - negative depth;
    - a crossed book after an event;
    - a cancel or execute of a missing ID;
  - `top_n` ordering is correct on both sides.
- verify: `uv run pytest tests/unit/test_reference_book.py -q && uv run ruff check engine tests && uv run pyright engine/reference.py`
- gate: none
- status: done

## T8b: Parquet store and LOBSTER rebuild check
- wave: 2 / milestone: M1.1 / depends_on: T7, T8 / agent: test-writer → implementer
- context: Normalized events are written to and read from `normalized/{source}/{ticker}/{date}/{hour}.parquet` and streamed in hour chunks. The M1.1 headline test applies the LOBSTER-derived events to `ReferenceBook` and requires an exact top-N match after every message priced inside the visible levels. It runs on the synthetic fixture in CI and on the real sample day locally.
- owns: `rlmm/data/store.py`, `tests/unit/test_store.py`, `tests/integration/test_lobster_rebuild.py`
- reads: docs/decisions.md §b N5, §d; docs/eng-review.md §7 Performance
- interfaces:
  ```python
  def write_events(events: np.ndarray, root: Path, *, source: str, ticker: str, day: date) -> list[Path]   # one file per UTC hour, schema-checked
  def iter_events(root: Path, *, source: str, ticker: str, day: date) -> Iterator[np.ndarray]             # hour chunks in order
  def file_sha256(path: Path) -> str
  ```
- done_when:
  - a round-trip write/read is identical (dtype included);
  - chunks come back in time order;
  - a missing day raises DataFormatError;
  - rebuild test on the synthetic fixture: top-N matches exactly after every in-window message, including the resync case;
  - the real-day test (`@pytest.mark.real_data`, MSFT and AAPL 2012-06-21 under `data/raw/lobster/`) passes the same check when the files are present.
- verify: `uv run pytest tests/unit/test_store.py tests/integration/test_lobster_rebuild.py -q -m "not real_data" && uv run ruff check rlmm tests && uv run pyright rlmm/data/store.py`
- gate: HUMAN. Only for the `real_data` run: the user downloads the LOBSTER sample (N5). Code and CI run on the synthetic fixture with no gate.
- status: done

---

# Wave 3: M1.2 Engine core

## T9: Aggressor grouping
- wave: 3 / milestone: M1.2 / depends_on: T2 / agent: test-writer → implementer
- context: Neither source has market orders. A preprocessing pass groups consecutive executions with the same `ts_ns` and resting side into one aggressor, and writes `agg_group` into the events. Both backends read the same groups.
- owns: `engine/_aggressor.py`, `tests/unit/test_aggressor.py`
- reads: docs/design.md "Aggressor reconstruction"; docs/decisions.md §f
- interfaces:
  ```python
  def assign_aggressor_groups(events: np.ndarray) -> np.ndarray   # returns a copy with agg_group filled; exec_visible and exec_hidden grouped separately
  def aggressor_table(events: np.ndarray) -> np.ndarray            # per group: agg_group, ts_ns, aggressor_side (= -resting side), size (sum), limit_price (worst), hidden (bool)
  ```
- done_when:
  - a 3-level sweep at one `ts_ns` forms 1 group with the summed size and the worst price;
  - the aggressor side is opposite the resting side;
  - groups break on a ts change, a side change, or an interleaved non-exec event;
  - hidden executions form their own groups with `hidden=True`;
  - non-exec rows get agg_group −1;
  - an empty input returns empty;
  - it is numba-compatible (`@njit(cache=True)` core).
- verify: `uv run pytest tests/unit/test_aggressor.py -q && uv run ruff check engine tests && uv run pyright engine/_aggressor.py`
- gate: none
- status: done

## T10: numba array shadow book
- wave: 3 / milestone: M1.2 / depends_on: T4, T8 / agent: test-writer → implementer
- context: This is the fast twin of `ReferenceBook`: array-based price levels, index-linked FIFO, and a typed dict from order_id to slot, all compiled with numba `cache=True`. It must agree with the reference event by event.
- owns: `engine/book.py`, `tests/unit/test_book.py`, `tests/property/test_book_differential.py`
- reads: engine/reference.py (ReferenceBook), engine/_types.py; docs/eng-review.md LOCKED ARCHITECTURE
- interfaces:
  ```python
  class BookState(NamedTuple): ...  # numpy arrays only (implementer's layout)
  def new_book(price_lo: int, price_hi: int, max_orders: int) -> BookState
  @njit(cache=True) def book_apply(state: BookState, ev_ts: int, side: int, price: int, size: int, oid: int, action: int, event_idx: int) -> int  # 0 ok, else invariant code
  def book_top_n(state: BookState, n: int) -> np.ndarray
  def depth_ahead(state: BookState, side: int, price: int, seq: int) -> int   # shadow depth ahead of a FIFO sequence number
  ```
- done_when:
  - the same unit cases as T8 pass;
  - a nonzero invariant code is surfaced as `InvariantError` by a Python wrapper;
  - a hypothesis property test runs 1,000 random valid event streams (seeded profile) with `top_n` equal to `ReferenceBook` after every event;
  - it runs on the synthetic fixture.
- verify: `uv run pytest tests/unit/test_book.py tests/property/test_book_differential.py -q && uv run ruff check engine tests && uv run pyright engine/book.py`
- gate: none
- status: done

## T11: Reference matching kernel (readable spec)
- wave: 3 / milestone: M1.2 / depends_on: T8, T9 / agent: test-writer → implementer
- context: This is the readable matching layer in `engine/reference.py`: the bot overlay over `ReferenceBook`. It covers:
  - bot ops (new, cancel, take), activated at their `ts_ns`;
  - the residual sweep across bots at better prices, then queue order per level;
  - the three queue models per source and `id_aware`;
  - the clamp;
  - the c·x² probabilistic update;
  - flatten takes against the best-level depth, shared across bots.
  
  Implementing `Kernel` makes it the oracle for T12.
- owns: `engine/reference.py`, `tests/unit/test_ref_sweep.py`, `tests/unit/test_ref_queue.py`, `tests/unit/test_ref_ops.py`
- reads: docs/decisions.md §b N8, N9, N16; §d "Engine"; §e Q1; §f; docs/design.md "Queue position", "Aggressor reconstruction"
- interfaces: `class ReferenceKernel(Kernel): def __init__(self, params: KernelParams, book: ReferenceBook | None = None)`, implementing the `Kernel` protocol from T4.
- done_when:
  - sweep:
    - a bot inside the spread fully absorbs the aggressor, and a second bot at the best level does **not** advance;
    - the residual walks levels in price order;
    - Σ bot fills ≤ aggressor size, with no duplicates;
    - a hidden execution fills a bot at or better than its price;
  - `volume_ahead` on join:
    - front = 0;
    - back = shadow depth + bots already at the level;
  - cancels:
    - id_aware back: a cancel ahead (by FIFO sequence) advances the bot exactly, and a cancel behind does not;
    - LOBSTER: an aggregate cancel never advances under `back`, and advances by c·x² under `probabilistic`;
    - `id_aware=False` with probabilistic: every cancel advances by c·x²; with back: never advances;
  - Q1 clamp: after a cancel, modify or clear, `volume_ahead = min(volume_ahead, depth ahead)`; an execution-driven depth decrease does **not** clamp, so in the inside-spread absorb case the best-level bot keeps its `volume_ahead`;
  - ops:
    - a new order becomes active at `ts + latency`;
    - same-bot same-side ordering is respected;
    - OP_TAKE fills min(size, best-level depth) at the opposite best, and two bots in one tick share that depth in op order;
  - `volume_ahead < 0` raises `InvariantError`.
- verify: `uv run pytest tests/unit/test_ref_sweep.py tests/unit/test_ref_queue.py tests/unit/test_ref_ops.py -q && uv run ruff check engine tests && uv run pyright engine/reference.py`
- gate: none
- status: done

---

# Wave 4: M1.2 Engine: numba kernel, Simulator, results core

## T12: numba matching kernel, differential test and throughput benchmark
- wave: 4 / milestone: M1.2 / depends_on: T10, T11 / agent: test-writer → implementer
- context: This is the fast `Kernel`: overlay, sweep, queue models, clamp, probabilistic update and ops, compiled with numba over the T10 book. D9 requires identical fills to `ReferenceKernel` on about 1,000 hypothesis-generated streams of events plus ops. The isolated throughput target is ≥1M events/s.
- owns: `engine/match.py`, `tests/property/test_kernel_differential.py`, `tests/benchmarks/test_kernel_throughput.py`
- reads: engine/reference.py, engine/book.py, engine/_types.py; docs/decisions.md §d "Engine"
- interfaces: `class NumbaKernel(Kernel): def __init__(self, params: KernelParams, price_lo: int, price_hi: int, max_orders: int)`
- done_when:
  - the differential test (hypothesis, 1,000 examples, derandomized) gives `fills` arrays **identical** to ReferenceKernel across every (source, queue_model, id_aware) combination, with 1–5 bots;
  - invariant codes map to the same `InvariantError`;
  - `@pytest.mark.slow` benchmark: ≥1,000,000 events/s on the synthetic fixture repeated to at least 5M events, with 1 bot quoting every 100 ms;
  - no Python objects inside the `@njit` functions.
- verify: `uv run pytest tests/property/test_kernel_differential.py -q && uv run pytest tests/benchmarks/test_kernel_throughput.py -m slow -q && uv run ruff check engine tests && uv run pyright engine/match.py`
- gate: none
- status: done

## T13: Simulator: decision loop, pricing, lifecycle, accounting and flatten
- wave: 4 / milestone: M1.2 / depends_on: T3, T4, T11 / agent: test-writer → implementer
- context: `engine.sim.Simulator` is the engine's only export. It drives a `Kernel` backend (`reference` now; `numba` once T12 lands). Its responsibilities:
  - turn each 100 ms `Quote` into prices: `floor((mid_x2 − 2·off)/2)` for the bid and `ceil` for the ask;
  - apply the post-only clamp and the N15 inventory-pull rule;
  - order lifecycle: keep the order if the price is unchanged, otherwise cancel and place new; partial fills keep their remainder;
  - a seeded per-step permutation of bots;
  - integer accounting with maker rebate and taker fee;
  - the 15:25 stop, then the flatten every 10 s until 15:29:30, then marking 2 ticks against the position;
  - a halt raises DataFormatError.
- owns: `engine/sim.py`, `engine/__init__.py`, `tests/unit/test_sim_pricing.py`, `tests/unit/test_sim_lifecycle.py`, `tests/unit/test_sim_accounting.py`
- reads: docs/decisions.md §b N14–N16, §d "Agent rules", "Session and accounting", §e Q2, §f; rlmm/config.py; engine/_types.py
- interfaces:
  ```python
  class Simulator:
      def __init__(self, events: np.ndarray, cfg: RunConfig, session: SessionWindow, n_bots: int, seed: int, backend: Literal["numba","reference"] = "numba", tick_size_x: int = 1) -> None
      def advance_to(self, ts_ns: int) -> list[Obs]
      def submit(self, quotes: Sequence[Quote]) -> None
      def run(self, strategies: Sequence[Strategy]) -> DayOutcome   # full window incl. flatten and mark
      @property def fills(self) -> np.ndarray
      def accounts(self) -> list[BotAccount]
  @dataclass class DayOutcome: fills: np.ndarray; accounts: list[BotAccount]; quotes_log: np.ndarray; inventory_series: np.ndarray; mid_series: np.ndarray; events_processed: int; seed: int
  ```
  `engine/__init__.py` exports only `Simulator`.
- done_when:
  - pricing:
    - a half-tick mid with offset 0 gives the best bid/ask;
    - offset 5 maps correctly;
    - the mid comes from the shadow book (Q2); a quote crossing the combined opposite best (shadow plus other bots' active quotes) is clamped one tick behind it;
  - lifecycle:
    - same price → the order keeps its `order_ref` and `volume_ahead`;
    - new price → cancel + new, both at +1 ms;
    - a partial-fill remainder keeps its position and is topped up to 100 only on the next price change;
  - inventory: no quote on the growing side when |inv| + 100 > 1,000, and the cap is never exceeded over a full fixture run;
  - accounting:
    - maker fills credit +0.0020/share and flatten takes debit 0.0030/share (integer units);
    - each bot starts the day flat;
  - flatten:
    - quoting stops at 15:25 and resting orders are cancelled;
    - takes of min(100, |inv|) every 10 s;
    - leftover inventory is marked at mid−2 ticks (long) or mid+2 ticks (short);
  - RL-episode windows use the same procedure;
  - a HALT event raises DataFormatError;
  - the bot permutation is drawn from `default_rng(seed)` and recorded;
  - the same seed gives identical fills.
- verify: `uv run pytest tests/unit/test_sim_pricing.py tests/unit/test_sim_lifecycle.py tests/unit/test_sim_accounting.py -q && uv run ruff check engine tests && uv run pyright engine/sim.py engine/__init__.py`
- gate: none
- status: done

## T14: Results models v1 and run manifest
- wave: 4 / milestone: M1.2 / depends_on: T3 / agent: test-writer → implementer
- context: Result models live only in `rlmm/eval/results.py` (D6). This first version defines the run manifest and per-day, per-bot results, plus a writer that refuses invalid output. Later waves add evaluation and tuning models in the same file.
- owns: `rlmm/eval/results.py`, `tests/unit/test_results.py`
- reads: docs/eng-review.md §1 D6, §8 Observability; docs/decisions.md §d "Outputs and ops"
- interfaces:
  ```python
  class RunManifest(BaseModel): git_sha: str; config_hash: str; data_hashes: dict[str, str]; seed: int; engine_version: str; backend: str; created_at: datetime
  class BotDayResult(BaseModel): strategy: str; seat: int; ticker: str; day: date; pnl_usd: float; maker_shares: int; taker_shares: int; fills: int; max_abs_inventory: int; leftover_inventory: int
  class RunResult(BaseModel): manifest: RunManifest; mode: Literal["isolated","arena"]; days: list[BotDayResult]
  def write_result(model: BaseModel, path: Path) -> None     # validates, refuses invalid (ValidationError), writes canonical JSON
  def results_hash(result: RunResult) -> str                  # sha256 excluding manifest.created_at
  def json_schema() -> dict                                   # combined JSON Schema of all result models
  ```
- done_when:
  - a round trip is valid;
  - an invalid object (e.g. a NaN PnL or a missing field) is refused and no file is written;
  - `results_hash` ignores `created_at` but changes when any fill count changes;
  - `json_schema()` contains every model.
- verify: `uv run pytest tests/unit/test_results.py -q && uv run ruff check rlmm tests && uv run pyright rlmm/eval/results.py`
- gate: none
- status: done

---

# Wave 5: M1.3 Baselines, Isolated & Arena

## T15: Fixed-spread and inventory-skew strategies
- wave: 5 / milestone: M1.3 / depends_on: T4 / agent: test-writer → implementer
- context: These are the two simplest baselines. Fixed spread quotes a fixed per-side offset around the mid. Skew shifts both quotes by `coef × inventory/100` ticks to offload inventory, then converts through `to_offsets`.
- owns: `rlmm/strategies/fixed.py`, `rlmm/strategies/skew.py`, `tests/unit/test_fixed_skew.py`
- reads: rlmm/strategies/base.py; docs/design.md "Strategies"; docs/decisions.md §b N10
- interfaces: `class FixedSpread(Strategy): def __init__(self, offset: int)`; `class InventorySkew(Strategy): def __init__(self, offset: int, coef: float)`
- done_when:
  - FixedSpread always returns `Quote(o, o)`;
  - with skew coefficient 0, InventorySkew equals FixedSpread;
  - a long inventory widens the bid and tightens the ask, rounding away from the mid and clipping to 0–5;
  - `can_quote=False` gives `Quote(None, None)`;
  - the strategy is deterministic.
- verify: `uv run pytest tests/unit/test_fixed_skew.py -q && uv run ruff check rlmm tests && uv run pyright rlmm/strategies/fixed.py rlmm/strategies/skew.py`
- gate: none
- status: todo

## T16: Avellaneda-Stoikov strategy with intensity fit and realized volatility
- wave: 5 / milestone: M1.3 / depends_on: T4 / agent: test-writer → implementer
- context: The strategy quotes around the reservation price `r = mid − q·γ·σ²·τ`, with half-spread `γσ²τ/2 + (1/γ)ln(1+γ/k)`. σ is a rolling 5-minute realized-volatility estimate from mids seen in `Obs`. k is fitted by maximum likelihood from probe fills (fill/no-fill at a distance δ, exposure time) under λ(δ) = A·e^{−kδ}.
- owns: `rlmm/strategies/avellaneda.py`, `tests/unit/test_avellaneda.py`
- reads: rlmm/strategies/base.py; docs/design.md "Strategies", "Baseline tuning"; docs/decisions.md §b N10
- interfaces:
  ```python
  class AvellanedaStoikov(Strategy): def __init__(self, gamma: float, k: float, vol_window_s: int = 300, horizon_ns: int | None = None)
  def realized_vol(mids_x2: np.ndarray, ts_ns: np.ndarray, window_s: int) -> float   # per-√s, ticks
  def fit_intensity(distance_ticks: np.ndarray, filled: np.ndarray, exposure_s: np.ndarray) -> tuple[float, float]  # (A, k) MLE
  ```
- done_when:
  - `fit_intensity` recovers A and k within 5% on 50k seeded synthetic Poisson samples;
  - `realized_vol` matches a hand-computed value;
  - zero inventory gives a symmetric quote;
  - positive inventory shifts the reservation price down;
  - as τ→0 the half-spread tends to `(1/γ)ln(1+γ/k)`;
  - output always goes through `to_offsets` (0–5);
  - while vol is still warming up (<5 minutes of data) it uses the available data, and it never returns NaN.
- verify: `uv run pytest tests/unit/test_avellaneda.py -q && uv run ruff check rlmm tests && uv run pyright rlmm/strategies/avellaneda.py`
- gate: none
- status: todo

## T17: Microprice strategy
- wave: 5 / milestone: M1.3 / depends_on: T4 / agent: test-writer → implementer
- context: The strategy centers quotes on the size-weighted microprice `(bid·ask_sz + ask·bid_sz)/(bid_sz+ask_sz)` from shadow L1, with a fixed offset of 0–3 ticks, converted with `to_offsets`.
- owns: `rlmm/strategies/microprice.py`, `tests/unit/test_microprice.py`
- reads: rlmm/strategies/base.py; docs/design.md "Strategies"
- interfaces: `class Microprice(Strategy): def __init__(self, offset: int)`
- done_when:
  - with balanced sizes it equals the mid-centered fixed spread;
  - a heavy bid moves the center toward the ask;
  - zero total size falls back to the mid;
  - offsets are clipped to 0–5.
- verify: `uv run pytest tests/unit/test_microprice.py -q && uv run ruff check rlmm tests && uv run pyright rlmm/strategies/microprice.py`
- gate: none
- status: todo

## T18: Runner: isolated and Arena jobs, determinism, quarantine, backtest CLI
- wave: 5 / milestone: M1.3 / depends_on: T7, T8b, T13, T14, T15 / agent: test-writer → implementer
- context: The runner builds strategies from config (a plain `match`, no registry). It runs Isolated jobs (one bot per run) and Arena jobs (N bots in one Simulator), streaming the day's hour chunks. It writes a manifest and schema-checked results, logs structured per-day stats, and implements D7: a batch run quarantines a day that raises `InvariantError` and writes a report.
- owns: `rlmm/eval/runner.py`, `tests/integration/test_arena_split.py`, `tests/integration/test_determinism.py`, `tests/integration/test_quarantine.py`, `tests/benchmarks/test_arena_throughput.py`
- reads: engine/sim.py, rlmm/eval/results.py, rlmm/config.py, rlmm/data/store.py; docs/eng-review.md §2 D7, §8
- interfaces:
  ```python
  @dataclass(frozen=True) class StrategySpec: kind: Literal["fixed","skew","avellaneda","microprice","ppo"]; params: Mapping[str, float | int | str]
  def make_strategy(spec: StrategySpec) -> Strategy
  @dataclass(frozen=True) class Job: mode: Literal["isolated","arena"]; specs: tuple[StrategySpec, ...]; ticker: str; days: tuple[date, ...]; seed: int; cfg: RunConfig
  def run_job(job: Job, data_root: Path) -> RunResult
  @dataclass class BatchReport: results: list[RunResult]; quarantined: list[dict]   # {ticker, day, event_idx, state}
  def run_batch(jobs: Sequence[Job], data_root: Path, out_dir: Path) -> BatchReport
  def cli_backtest(config: Path, **opts) -> None
  ```
- done_when:
  - Arena on the synthetic fixture with 4 baselines: for every aggressor group, Σ bot fills ≤ aggressor size, and no (agg_group, order_ref) pair is filled twice;
  - the same seed gives an identical `results_hash` twice, and a different seed changes the permutation log;
  - an injected invariant on one day: the batch excludes that day, writes `quarantine.json` with event_idx and state, and finishes the other days (tests fail fast outside batch);
  - the manifest has git SHA, config hash, data hashes, seed and engine version;
  - structured logs record per-day fills, inventory min/max, invariant counters and events/s;
  - `rlmm backtest --config` runs on the fixture;
  - `@pytest.mark.slow` Arena benchmark: 5 seats at ≥300k events/s (numba backend).
- verify: `uv run pytest tests/integration/test_arena_split.py tests/integration/test_determinism.py tests/integration/test_quarantine.py -q && uv run pytest tests/benchmarks/test_arena_throughput.py -m slow -q && uv run ruff check rlmm tests && uv run pyright rlmm/eval/runner.py`
- gate: none
- status: todo

## T19: hftbacktest oracle comparison
- wave: 5 / milestone: M1.3 / depends_on: T18 / agent: test-writer → implementer
- context: This validates Isolated mode against hftbacktest (N9). A small custom converter turns LOBSTER-derived events into hftbacktest's L2 feed format. Both engines run fixed spread with matched settings: 1 ms entry latency, 0 ms feed, the same fees, the 100 ms clock, offset ≥1, hidden executions excluded. Our `back` runs with `id_aware=False` against RiskAverse, and our `probabilistic` (n = 2) against hftbacktest's power probabilistic queue model.
- owns: `tests/integration/hftbt_convert.py`, `tests/integration/test_oracle.py`
- reads: docs/decisions.md §b N9; docs/design.md Success Criteria; the installed hftbacktest version's docs/API (check the exact class names)
- interfaces: `def to_hftbacktest_feed(events: np.ndarray, tick_size: float, lot_size: float) -> np.ndarray`; `def run_hftbacktest_fixed(feed, offset: int, queue: Literal["riskaverse","power2"], latency_ns: int, maker_fee: float, taker_fee: float) -> tuple[int, float]` (fills, PnL)
- done_when:
  - on the synthetic fixture: fill count within ±5% and day PnL within ±10% for both queue mappings;
  - the hftbacktest class names asserted in the test match the pinned version;
  - the same check passes on real MSFT 2012-06-21 (`real_data`);
  - the report is written to `results/v1/oracle.json`.
- verify: `uv run pytest tests/integration/test_oracle.py -q -m "not real_data" && uv run ruff check tests`
- gate: HUMAN. Only for the `real_data` run (LOBSTER sample; licence question N5).
- status: todo

---

# Wave 6: M1.4 Real data and tuning

## T20: Databento cost check, download and MBO normalization
- wave: 6 / milestone: M1.4 / depends_on: T2, T3, T8b / agent: test-writer → implementer
- context: This is the only task that spends money:
  - `get_cost` always runs first and raises `BudgetExceeded` above the credits limit;
  - `--dry-run` prints the estimate per candidate ticker and stops;
  - downloads retry 3 times with backoff and are checksummed;
  - MBO records are mapped to normalized events per §d (C partial/full by remaining size; T without a resting order → hidden; R → clear; N skipped).
  
  Unit tests use a fake client, never the network.
- owns: `rlmm/data/databento.py`, `tests/unit/test_databento.py`
- reads: docs/decisions.md §b N4, §d "Data and normalization"; docs/eng-review.md §2; rlmm/data/schema.py, rlmm/data/store.py
- interfaces:
  ```python
  class BentoClient(Protocol): def get_cost(self, **kw) -> float; def get_range(self, **kw) -> Path
  def make_client() -> BentoClient                     # reads DATABENTO_API_KEY; BentoAuthError if missing/401
  def estimate_cost(client: BentoClient, tickers: Sequence[str], start: date, end: date, schema: str, limit_usd: float) -> float   # BudgetExceeded
  def download_day(client: BentoClient, ticker: str, day: date, out: Path, retries: int = 3) -> Path  # checksum; re-download on mismatch
  def normalize_mbo(dbn_path: Path, tick_size: Decimal) -> np.ndarray
  def cli_ingest(config: Path, *, dry_run: bool = False) -> None
  ```
- done_when:
  - a missing key or 401 raises `BentoAuthError` with a message naming `DATABENTO_API_KEY`;
  - an estimate above the limit raises `BudgetExceeded` and nothing is downloaded;
  - network failures are retried exactly 3 times, then raise;
  - a checksum mismatch triggers a re-download;
  - every MBO action maps correctly, including both C cases and T with and without a resting order;
  - non-monotonic or duplicate IDs raise `DataFormatError`;
  - dry-run makes no `get_range` calls.
- verify: `uv run pytest tests/unit/test_databento.py -q && uv run ruff check rlmm tests && uv run pyright rlmm/data/databento.py`
- gate: HUMAN. The real `get_cost` result is shown to the user (with N4 ticker candidates) before any download, and the download runs only after approval.
- status: todo

## T21: Trading calendar filter and date split
- wave: 6 / milestone: M1.4 / depends_on: T3 / agent: test-writer → implementer
- context: D8 excludes early-close half-days and halted days before the split and picks replacements. The split is chronological: 12 train, 3 validation, 5 test.
- owns: `rlmm/data/calendar.py`, `tests/unit/test_calendar.py`
- reads: docs/eng-review.md §4 D8; docs/decisions.md §f
- interfaces: `def eligible_days(start: date, n: int, *, halted: Collection[date] = ()) -> list[date]` (XNAS calendar; full sessions only); `def split_days(days: Sequence[date], split: tuple[int,int,int]) -> tuple[list[date], list[date], list[date]]`
- done_when:
  - the day after Thanksgiving and Christmas Eve half-days are excluded;
  - a listed halted day is replaced by the next eligible day;
  - the result has exactly n days;
  - the split is chronological and disjoint;
  - a wrong-length split raises `ValueError`.
- verify: `uv run pytest tests/unit/test_calendar.py -q && uv run ruff check rlmm tests && uv run pyright rlmm/data/calendar.py`
- gate: none
- status: todo

## T22: MBP-10 fallback loader (conditional)
- wave: 6 / milestone: M1.4 / depends_on: T20 / agent: test-writer → implementer
- context: Only needed if T20's cost check forces the MBP-10 fallback. It turns consecutive 10-level snapshots plus trades into normalized events (level-size deltas become aggregate adds and cancels; trades become executions), so the engine runs with `source=mbp10` (`id_aware` False). Skip it if MBO fits the budget.
- owns: `rlmm/data/mbp10.py`, `tests/unit/test_mbp10.py`
- reads: docs/decisions.md §d; docs/design.md "Data source & cost"
- interfaces: `def normalize_mbp10(dbn_path: Path, tick_size: Decimal) -> np.ndarray`
- done_when:
  - rebuilding the normalized stream reproduces every snapshot's 10 levels exactly;
  - trades become aggressor groups;
  - the output is deterministic.
- verify: `uv run pytest tests/unit/test_mbp10.py -q && uv run ruff check rlmm tests && uv run pyright rlmm/data/mbp10.py`
- gate: HUMAN. Start only if the user picks the MBP-10 fallback after T20's `get_cost`.
- status: todo (conditional)

## T23: Baseline tuning
- wave: 6 / milestone: M1.4 / depends_on: T16, T18, T21 / agent: test-writer → implementer
- context: This grid-searches each baseline (≤64 configs) in Isolated mode under the default config on validation days. The objective is mean daily PnL − λ·time-averaged inventory², with λ = 1e-4. For A-S, k comes first: a fixed-spread probe at offsets 0–5 collects fills for `fit_intensity`. Chosen parameters are written as a result model.
- owns: `rlmm/eval/tuning.py`, `rlmm/eval/results.py` (adds `TuningResult`), `tests/unit/test_tuning.py`
- reads: docs/decisions.md §b N10; rlmm/eval/runner.py, rlmm/strategies/*
- interfaces: `def tune_baseline(kind: str, grid: Mapping[str, Sequence[float]], days: Sequence[date], ticker: str, cfg: RunConfig, data_root: Path) -> TuningResult`; `def objective(daily_pnl: Sequence[float], inv_sq_timeavg: Sequence[float], lam: float) -> float`; `def cli_tune(config: Path, **opts) -> None`
- done_when:
  - the grid size is checked (≤64) before running;
  - ties break deterministically;
  - the objective matches a hand computation;
  - the A-S k probe and fit run before the γ grid;
  - the result lists every config's score and the winner;
  - `rlmm tune` runs end to end on the synthetic fixture with a 2-config grid.
- verify: `uv run pytest tests/unit/test_tuning.py -q && uv run ruff check rlmm tests && uv run pyright rlmm/eval/tuning.py rlmm/eval/results.py`
- gate: HUMAN. The real tuning run takes about 4 h; code and tests run on the fixture.
- status: todo

---

# Wave 7: M1.4 PPO

## T24: OpponentPool
- wave: 7 / milestone: M1.4 / depends_on: T15, T16, T17 / agent: user (hand-written by the user; not delegated)
- context: This implements N6 sampling:
  - with ε = 0.2, an episode's opponents are all baselines;
  - otherwise each seat is drawn uniformly from baselines plus frozen checkpoints;
  - the number of opponents is uniform on 1–4.
  
  Checkpoints are added through a loader callable, so this module never imports SB3.
- owns: `rlmm/rl/opponents.py`, `tests/unit/test_opponents.py`
- reads: docs/decisions.md §b N6; rlmm/strategies/base.py
- interfaces: `class OpponentPool: def __init__(self, baselines: Sequence[Callable[[], Strategy]], eps_scripted: float = 0.2, count_range: tuple[int,int] = (1,4))`; `def add_checkpoint(self, factory: Callable[[], Strategy]) -> None`; `def sample(self, rng: np.random.Generator) -> list[Strategy]`
- done_when:
  - over 20k seeded samples: the all-baseline rate is within 0.2 ± 0.01 (after accounting for the uniform case), counts are uniform on 1–4 (χ² p > 0.01), and checkpoints appear only after being added;
  - the pool is deterministic for a seed;
  - an empty baselines list raises `ValueError`.
- verify: `uv run pytest tests/unit/test_opponents.py -q && uv run ruff check rlmm tests && uv run pyright rlmm/rl/opponents.py`
- gate: none
- status: todo

## T25: Gymnasium market-making env
- wave: 7 / milestone: M1.4 / depends_on: T13, T21, T24 / agent: user (hand-written by the user; not delegated)
- context: Each episode is a 30-minute window from a training day, starting between 10:00 and 15:00, with the last 5 minutes being the flatten. PPO sits in seat 0 against sampled opponents in one Simulator.
  - **Observation** features: inventory/cap, time left, spread, L1 imbalance, 5-minute realized vol, the last 10 mid returns, and own quote distances.
  - **Action:** `Discrete(49)`, a 7×7 grid of (offsets 0–5 or pull) per side.
  - **Reward:** Spooner's dampened PnL `ΔPnL − η·max(0, inv·Δmid)` with η = 0.5. The terminal step includes the flatten cost and the leftover mark.
- owns: `rlmm/rl/env.py`, `tests/unit/test_env.py`
- reads: docs/decisions.md §b N6, N12, §d; engine/sim.py, rlmm/rl/opponents.py, rlmm/config.py
- interfaces: `class MarketMakingEnv(gymnasium.Env): def __init__(self, cfg: RunConfig, days: Sequence[date], ticker: str, data_root: Path, pool: OpponentPool, seed: int)`; `def features(history: Sequence[Obs], cfg: RunConfig) -> np.ndarray` (float32, fixed length); `def action_to_quote(a: int) -> Quote`
- done_when:
  - passes `gymnasium.utils.env_checker.check_env`;
  - `action_to_quote` is a bijection over the 49 actions, with index 48 = pull both sides;
  - the reward equals a hand computation on a scripted 3-step trace, including the dampening term;
  - the episode terminates at the window end with inventory flattened or marked;
  - the same seed gives identical episodes;
  - features are finite.
- verify: `uv run pytest tests/unit/test_env.py -q && uv run ruff check rlmm tests && uv run pyright rlmm/rl/env.py`
- gate: none
- status: todo

## T26: Population PPO training and the PPOPolicy strategy
- wave: 7 / milestone: M1.4 / depends_on: T23, T25 / agent: user (hand-written by the user; not delegated)
- context: SB3 PPO on `DummyVecEnv` × 4, CPU.
  - **Generations:** 5 × 2M steps; each finished generation's checkpoint joins the OpponentPool.
  - **Sanity configs:** at most 4, run short.
  - **Divergence guard:** a NaN loss or KL blow-up saves the last good checkpoint plus `diagnostic.json`, then raises `TrainingDivergedError`.
  - **Final pick:** the generation-final checkpoint with the best validation-day score (test days are never touched).
  - `PPOPolicy` wraps a checkpoint as a `Strategy`.
- owns: `rlmm/rl/train.py`, `rlmm/strategies/ppo.py`, `tests/unit/test_train.py`, `tests/unit/test_ppo_policy.py`
- reads: docs/decisions.md §b N2, N6, N11; docs/eng-review.md §2 PPO; rlmm/rl/env.py, rlmm/rl/opponents.py
- interfaces: `def train_population(cfg: RunConfig, data_root: Path, out_dir: Path) -> TrainReport`; `class PPOPolicy(Strategy): def __init__(self, checkpoint: Path, cfg: RunConfig)`; `def cli_train(config: Path, **opts) -> None`
- done_when:
  - a tiny run on the fixture (2 generations × 2,048 steps) produces checkpoints and TensorBoard logs;
  - the pool grows per generation;
  - an injected NaN produces the last-good checkpoint, `diagnostic.json` and `TrainingDivergedError`;
  - the selection uses only validation days (asserted);
  - `PPOPolicy` is deterministic and returns valid Quotes;
  - more than 4 sanity configs are rejected;
  - `@slow` Arena benchmark with PPO in one seat: ≥300k events/s.
- verify: `uv run pytest tests/unit/test_train.py tests/unit/test_ppo_policy.py -q && uv run ruff check rlmm tests && uv run pyright rlmm/rl/train.py rlmm/strategies/ppo.py`
- gate: HUMAN. The real training run is about 9 h (re-measure after the first 100k steps per N2).
- status: todo

---

# Wave 8: M1.5 Evaluation

## T27: Metrics
- wave: 8 / milestone: M1.5 / depends_on: T13 / agent: test-writer → implementer
- context: These are pure functions over a `DayOutcome`: PnL per 30-minute block, fill rate, adverse-selection markouts at 1 s and 10 s, max drawdown, inventory distribution and daily Sharpe. They are reported, but Sharpe is not a headline metric.
- owns: `rlmm/eval/metrics.py`, `tests/unit/test_metrics.py`
- reads: docs/decisions.md §d "Statistics and metrics", §e Q5
- interfaces: `def block_pnl(outcome: DayOutcome, block_minutes: int, session: SessionWindow) -> np.ndarray` (11 blocks per day); `def fill_rate(outcome) -> dict[str,float]`; `def markouts(outcome, horizons_ms: Sequence[int]) -> dict[int,float]`; `def max_drawdown(equity: np.ndarray) -> float`; `def inventory_quantiles(outcome) -> dict[str,float]`; `def daily_sharpe(daily_pnl: Sequence[float]) -> float`
- done_when:
  - every function matches a hand computation on a tiny scripted outcome;
  - a 10:00–15:30 day gives 11 blocks whose sum equals day PnL including the flatten;
  - markout signs are correct for buys and sells;
  - a fill near the end uses the last available mid.
- verify: `uv run pytest tests/unit/test_metrics.py -q && uv run ruff check rlmm tests && uv run pyright rlmm/eval/metrics.py`
- gate: none
- status: todo

## T28: Block bootstrap
- wave: 8 / milestone: M1.5 / depends_on: T1 / agent: test-writer → implementer
- context: This implements N17 CIs:
  - 30-minute blocks across the test days (55 per ticker; also pooled);
  - seeds averaged within each block;
  - 10,000 resamples and 95% percentile intervals;
  - paired differences for isolated vs Arena.
- owns: `rlmm/eval/bootstrap.py`, `tests/unit/test_bootstrap.py`
- reads: docs/decisions.md §b N17
- interfaces: `@dataclass(frozen=True) class CI: mean: float; lo: float; hi: float; n_blocks: int`; `def block_bootstrap(values: np.ndarray, rng: np.random.Generator, n_resamples: int = 10_000, level: float = 0.95) -> CI` (values shape (blocks, seeds)); `def paired_diff_ci(a: np.ndarray, b: np.ndarray, rng, ...) -> CI`
- done_when:
  - deterministic for a seed;
  - 95% coverage within ±2% on 2,000 simulated normal datasets (slow-free size);
  - the seed axis is averaged before resampling;
  - mismatched shapes in the paired diff raise `ValueError`;
  - `n_blocks` is reported.
- verify: `uv run pytest tests/unit/test_bootstrap.py -q && uv run ruff check rlmm tests && uv run pyright rlmm/eval/bootstrap.py`
- gate: none
- status: todo

## T29: Regime labels and attribution
- wave: 8 / milestone: M1.5 / depends_on: T13 / agent: test-writer → implementer
- context: This labels 5-minute windows by:
  - volatility terciles fitted on train days;
  - trend vs chop (efficiency ratio ≥ 0.5);
  - spread (1 tick vs >1);
  - imbalance terciles.
  
  Each strategy's PnL is attributed to the labels, which feeds the regime heatmap.
- owns: `rlmm/eval/regimes.py`, `tests/unit/test_regimes.py`
- reads: docs/decisions.md §b N13
- interfaces: `@dataclass(frozen=True) class RegimeThresholds: vol_terciles: tuple[float,float]; imb_terciles: tuple[float,float]`; `def fit_thresholds(train_mid_series: Sequence[np.ndarray], train_imbalance: Sequence[np.ndarray]) -> RegimeThresholds`; `def label_windows(outcome: DayOutcome, th: RegimeThresholds, window_minutes: int = 5, efficiency_threshold: float = 0.5) -> np.ndarray` (structured labels); `def attribute(pnl_by_window: np.ndarray, labels: np.ndarray) -> dict[str, dict[str, float]]`
- done_when:
  - terciles split the training data 1/3 each;
  - a monotone ramp is labelled "trend" and an alternating series "chop";
  - spread labels are correct;
  - attribution sums back to total PnL;
  - thresholds are never fitted on test days (signature-enforced).
- verify: `uv run pytest tests/unit/test_regimes.py -q && uv run ruff check rlmm tests && uv run pyright rlmm/eval/regimes.py`
- gate: none
- status: todo

## T30: Evaluate pipeline (headline and sensitivity)
- wave: 8 / milestone: M1.5 / depends_on: T18, T26, T27, T28, T29 / agent: test-writer → implementer
- context: `rlmm evaluate` runs the M1 experiment on the test days per ticker. The headline is Isolated (each of the 5 strategies) vs the 5-seat Arena with 3 seeds. The sensitivity grid is queue model (front/back/prob) × fees (default/zero) on the reduced set: 5 isolated + 4 four-seat Arena profiles, 1 seed. Summaries carry bootstrap CIs and regime attribution, and are written schema-checked to `results/vN/`.
- owns: `rlmm/eval/runner.py` (adds `cli_evaluate`, `evaluate`), `rlmm/eval/results.py` (adds `HeadlineTable`, `SensitivityTable`, `RegimeTable`, `EvalSummary`), `tests/integration/test_evaluate.py`
- reads: docs/decisions.md §b N7, N17, §d "Statistics and metrics"; rlmm/eval/{metrics,bootstrap,regimes}.py
- interfaces: `def evaluate(cfg: RunConfig, data_root: Path, out_dir: Path) -> EvalSummary`; `def cli_evaluate(config: Path, **opts) -> None`
- done_when:
  - on the fixture (test days stubbed to fixture days, with a stub PPO checkpoint from T26's tiny run), the job list is exactly:
    - 5 isolated + one 5-seat Arena × 3 seeds;
    - 6 sensitivity cells × (5 isolated + 4 Arena) × 1 seed;
  - every summary validates;
  - the CIs come from `block_bootstrap`;
  - the headline uses the default config only;
  - test days are never used for fitting (thresholds and checkpoint selection come from train/validation days).
- verify: `uv run pytest tests/integration/test_evaluate.py -q && uv run ruff check rlmm tests && uv run pyright rlmm/eval/runner.py rlmm/eval/results.py`
- gate: HUMAN. The real evaluation run is about 2 h.
- status: todo

---

# Wave 9: M1.5 Export, contracts, dashboard shell, packaging

## T31: Export web bundles and README report
- wave: 9 / milestone: M1.5 / depends_on: T30 / agent: test-writer → implementer
- context: `rlmm export` turns `results/vN` into small web bundles for the dashboard: summary, leaderboard, equity series, regime heatmap, and replay chunks of 5 minutes with depth bands per Q3 plus exact bot quotes and fills. `report.py` writes the README figures (matplotlib PNG) and markdown tables.
- owns: `rlmm/eval/export.py`, `rlmm/eval/report.py`, `tests/unit/test_export.py`, `tests/unit/test_report.py`
- reads: docs/eng-review.md §11, D10; docs/decisions.md §e Q3
- interfaces: `def export_bundle(results_dir: Path, out_dir: Path, *, replay_days: Sequence[tuple[str, date]]) -> list[Path]`; `def write_report(summary: EvalSummary, out_dir: Path) -> list[Path]`; `def cli_export(config: Path, **opts) -> None`
- done_when:
  - replay chunks cover exactly 5 minutes each;
  - depth bands follow Q3: one frame per second; per side, levels 1, 2–5 and 6–10, rounded down to the nearest 100 shares; and no raw order-level data appears in the output (asserted);
  - bundle JSON validates against `json_schema()`;
  - the summary bundle is ≤200 KB on the fixture;
  - the report writes the headline chart, the sensitivity table and the regime heatmap PNG, plus `report.md`.
- verify: `uv run pytest tests/unit/test_export.py tests/unit/test_report.py -q && uv run ruff check rlmm tests && uv run pyright rlmm/eval/export.py rlmm/eval/report.py`
- gate: none
- status: todo

## T32: JSON Schema generation and contract fixtures
- wave: 9 / milestone: M1.5 / depends_on: T30 / agent: test-writer → implementer
- context: D6: pydantic generates the JSON Schema, a script writes it plus schema-valid fixture results into `dashboard/`, and a contract test proves the writer refuses invalid output and the fixtures validate.
- owns: `scripts/gen_schema.py`, `dashboard/schema/results.schema.json`, `dashboard/fixtures/` (generated JSON), `tests/contract/test_schema_contract.py`
- reads: rlmm/eval/results.py, rlmm/eval/export.py
- interfaces: `uv run python scripts/gen_schema.py [--check]` writes or verifies the schema and fixtures (deterministic)
- done_when:
  - `--check` exits nonzero when the committed schema is stale;
  - fixtures validate with `jsonschema`;
  - an invalid fixture is refused by `write_result`;
  - fixtures include an "empty day" case for the dashboard's empty state.
- verify: `uv run python scripts/gen_schema.py --check && uv run pytest tests/contract/test_schema_contract.py -q && uv run ruff check scripts tests`
- gate: none
- status: todo

## T33: Dashboard scaffold, data layer and state shell
- wave: 9 / milestone: M1.5 / depends_on: T32 / agent: implementer
- context: A standalone React 19 + Vite + TS app with ECharts and Tailwind (dark black/white/blue). TS types are generated from the schema by `json-schema-to-typescript`. It has a typed loader for the bundles with explicit loading, empty ("no results for this day") and error states, a Vitest contract test that loads the fixtures, and a Playwright smoke test.
- owns: `dashboard/package.json`, `dashboard/package-lock.json`, `dashboard/vite.config.ts`, `dashboard/src/{main.tsx,App.tsx,data/load.ts,types/results.d.ts}`, `dashboard/tests/{load.test.ts,smoke.spec.ts}` (plus config boilerplate: tsconfig, eslint, tailwind, playwright config)
- reads: docs/eng-review.md §11, R4; dashboard/schema, dashboard/fixtures
- interfaces:
  - npm scripts `lint`, `build`, `test` (Vitest, then Playwright smoke), `gen:types`;
  - `loadBundle(url: string): Promise<LoadState<Summary>>`, where `LoadState = {kind:"loading"}|{kind:"empty"}|{kind:"error",message}|{kind:"ok",data}`.
- done_when:
  - `gen:types` output matches the committed types;
  - Vitest loads every fixture through the generated types;
  - Playwright smoke renders the loading, empty (from the empty fixture) and error (from a 404) states;
  - the dashboard part of GLOBAL VERIFY passes.
- verify: `npm --prefix dashboard ci && npm --prefix dashboard run gen:types -- --check && npm --prefix dashboard run lint && npm --prefix dashboard run build && npm --prefix dashboard test`
- gate: none
- status: todo

## T34: Docker, final CI and README
- wave: 9 / milestone: M1.5 / depends_on: T6, T30 / agent: implementer
- context: This adds a multi-stage Docker image for the runner and extends CI with the dashboard build, the contract test and a smoke backtest on the synthetic fixture. The README covers the thesis, method, limitations (the shadow book doesn't consume liquidity, no market impact, the fill-model caveat), related work (ABIDES-Gym, JAX-LOB, mbt-gym, hftbacktest), the results placeholder from `report.md`, and how to reproduce.
- owns: `Dockerfile`, `.dockerignore`, `.github/workflows/ci.yml`, `README.md`, `tests/unit/test_readme.py`
- reads: docs/design.md "What Makes This Cool", "Divergence policy"; docs/eng-review.md §9
- interfaces: `docker build -t rlmm .`, then `docker run rlmm rlmm backtest --config configs/default.yaml` runs a fixture smoke test
- done_when:
  - the image builds and the smoke backtest exits 0;
  - CI has dashboard and contract jobs;
  - the README has the sections Thesis, Method, Results, Limitations, Related work and Reproduce (checked by a test);
  - no secrets or data are in the image context (`.dockerignore` covers `data/` and `.env`).
- verify: `docker build -t rlmm . && docker run --rm rlmm rlmm backtest --config configs/default.yaml && uv run pytest tests/unit/test_readme.py tests/unit/test_ci_config.py -q`
- gate: none
- status: todo

---

# Wave 10: M1.5 Dashboard views and deploy

## T35: Leaderboard and equity race views
- wave: 10 / milestone: M1.5 / depends_on: T33 / agent: implementer
- context: The first screen: a one-sentence thesis, the headline isolated vs Arena PnL per strategy with CI whiskers, and a leaderboard. Then the equity race, the cumulative equity per bot over test days. Each bot is marked by color plus shape.
- owns: `dashboard/src/views/{Leaderboard.tsx,EquityRace.tsx}`, `dashboard/tests/{leaderboard.test.tsx,equity.test.tsx}`
- reads: docs/eng-review.md §11; generated types
- interfaces: `<Leaderboard summary={Summary} />`, `<EquityRace series={EquitySeries[]} />`
- done_when:
  - both views render from the fixtures;
  - the CI whiskers come from the data;
  - bots are distinguishable by shape without color (checked in a test);
  - there is an empty state.
- verify: `npm --prefix dashboard run lint && npm --prefix dashboard test`
- gate: none
- status: todo (before dispatch: /plan-design-review per Q4)

## T36: Shared-ladder replay (Canvas)
- wave: 10 / milestone: M1.5 / depends_on: T33 / agent: implementer
- context: An animated Canvas order-book ladder that replays 5-minute chunks, loaded lazily. It shows depth bands plus exact bot quotes and fills, with keyboard play/pause/scrub. On mobile it collapses to the top 5 levels.
- owns: `dashboard/src/views/Ladder.tsx`, `dashboard/src/ladder/{render.ts,chunks.ts}`, `dashboard/tests/ladder.test.ts`
- reads: docs/eng-review.md §4 (dashboard edge cases), §11, D10
- interfaces: `<Ladder day={ReplayIndex} />`; `loadChunk(i: number): Promise<ReplayChunk>`
- done_when:
  - only the current chunk and the next one are fetched;
  - space toggles play and the arrow keys scrub;
  - below the `sm` breakpoint only 5 levels render;
  - a missing chunk shows the error state.
- verify: `npm --prefix dashboard run lint && npm --prefix dashboard test`
- gate: none
- status: todo (before dispatch: /plan-design-review per Q4)

## T37: Regime heatmap and method/limitations page
- wave: 10 / milestone: M1.5 / depends_on: T33 / agent: implementer
- context: An ECharts heatmap of PnL attribution per strategy × regime, and a static method and limitations section that mirrors the README.
- owns: `dashboard/src/views/{RegimeHeatmap.tsx,Method.tsx}`, `dashboard/tests/regime.test.tsx`
- reads: docs/eng-review.md §11
- interfaces: `<RegimeHeatmap table={RegimeTable} />`, `<Method />`
- done_when:
  - the heatmap renders from the fixture;
  - empty regimes are shown as empty, not zero;
  - the method section states the default config and the limitations.
- verify: `npm --prefix dashboard run lint && npm --prefix dashboard test`
- gate: none
- status: todo (before dispatch: /plan-design-review per Q4)

## T38: Licence checks and Vercel deploy
- wave: 10 / milestone: M1.5 / depends_on: T31, T35, T36, T37 / agent: implementer
- context: D10 requires a licence check before launch:
  - Databento derived bands;
  - LOBSTER replay (N5);
  - if either check fails, the replay uses the synthetic day.
  
  The task adds the Vercel config and deploys the static build of the exported `results/v1` bundle. Linking from the personal site is a manual step for the user.
- owns: `dashboard/vercel.json`, `docs/launch-checklist.md`
- reads: docs/eng-review.md D10, §9; docs/decisions.md §b N5
- interfaces: `vercel.json` builds `dashboard/` with `dist/` output; the checklist records the licence verdicts
- done_when:
  - the checklist records both licence verdicts, signed off by the user;
  - the replay source matches the verdicts;
  - the preview deploy loads with all three states;
  - rollback means redeploying the previous build (documented).
- verify: `test -f docs/launch-checklist.md && grep -q "Databento licence: " docs/launch-checklist.md && grep -q "LOBSTER licence: " docs/launch-checklist.md && npm --prefix dashboard run build`
- gate: HUMAN. Licence decisions plus publishing to Vercel.
- status: todo

---

## Coverage: spec item → task
| Spec item (decisions.md §d / §b) | Task(s) |
|---|---|
| Normalized event schema and action set | T2 |
| Modify priority rule | T8, T10 |
| Price ticks (LOBSTER ×1e4, Databento 1e-9) and timestamp conversion | T2 |
| LOBSTER type map 1–7 | T2, T7 |
| Databento MBO action map | T2, T20 |
| LOBSTER seeding, unknown-ID debit, level resync, top-N exact match | T7, T8b |
| Aggregate order at front of FIFO | T8, T10 |
| Hour-chunk Parquet streaming | T8b |
| DataFormatError cases | T2, T7, T8b, T20 |
| InvariantError cases | T8, T10, T11, T12, T13 |
| BentoAuthError, BudgetExceeded, retry ×3, checksum | T20 |
| Half-day/halt filter (D8), 12/3/5 chronological split | T21 |
| Aggressor grouping, side, worst price, hidden groups | T9 |
| Shadow book + overlay, displaced volume, residual sweep | T11, T12 |
| Queue models front/back/prob per source and `id_aware` (N8) | T4, T11, T12 |
| Clamp: cancel, modify or clear only (Q1) | T11, T12 |
| Probabilistic c·x², n = 2, deterministic | T3, T11, T12 |
| Bot permutation from seeded Generator | T13 |
| Latency 1 ms entry / 0 ms data | T3, T11, T13 |
| Fees +0.0020 / −0.0030, taker fee in flatten only, zero-fee row | T3, T13, T30 |
| 100 ms clock, 100-share quotes, one order per side | T3, T13 |
| Inventory cap ±1,000 + pull rule (N15) | T3, T13 |
| Offsets 0–5, floor/ceil mapping, half-tick mid | T4, T13 |
| Post-only clamp against the combined book; mid from the shadow book (Q2) | T13 |
| Baselines' continuous → offsets (round away, clip) | T4, T15–T17 |
| Lifecycle (same price keeps queue; partial remainder; top-up on reprice) | T13 |
| Session 10:00–15:30, stop 15:25, flatten every 10 s until 15:29:30 | T3, T13 |
| Flatten fill rule and Arena sharing (N16) | T11, T13 |
| Leftover mark 2 ticks against the position | T13 |
| Start flat daily, chained equity | T13, T27 |
| 30-minute RL episodes with 5-minute flatten | T3, T13, T25 |
| ≥1M ev/s isolated, ≥300k ev/s Arena | T12, T18, T26 |
| Differential test (D9) | T10, T12 |
| hftbacktest oracle ±5% / ±10% (N9) | T19 |
| Arena split fills, determinism hash, D7 quarantine | T18 |
| Run manifest, structured logs | T14, T18 |
| LOBSTER sample 2012-06-21 (MSFT, AAPL) | T3, T8b, T19 |
| Databento XNAS.ITCH MBO, 2 tickers × 20 days, $125 limit, fallbacks | T3, T20, T22 |
| Ticker selection (N4) | T20 (gate) |
| Tuning grid ≤64, N10 ranges, λ = 1e-4, isolated on validation | T3, T23 |
| A-S k MLE, 5-minute RV | T16, T23 |
| Strategy formulas (fixed, skew, A-S, microprice) | T15, T16, T17 |
| PPO state, 49 actions, reward η = 0.5 (N12) | T25 |
| Population: 5 × 2M, ε = 0.2, 1–4 opponents, validation selection (N6) | T3, T24, T26 |
| PPO sanity configs ≤4 (N11) | T3, T26 |
| NaN/KL guard + last good checkpoint | T26 |
| Headline Arena 5 seats × 3 seeds; reduced sensitivity set (N7) | T3, T30 |
| Sensitivity queue model × fees (D5) | T30 |
| Block bootstrap: 30-minute blocks, 55 per ticker, 10k resamples, 95%, seeds inner (N17) | T3, T28, T30 |
| Metrics: block PnL, fill rate, markout 1 s/10 s, drawdown, inventory, Sharpe (Q5) | T27 |
| Regimes: 5-minute windows, vol/imbalance terciles, ER ≥ 0.5, spread (N13) | T3, T29 |
| Results schema (D6), writer refuses invalid, JSON Schema → TS | T14, T32, T33 |
| Export: 5-minute replay chunks, depth bands (D10, Q3) | T31 |
| README report + related work | T31, T34 |
| Dashboard views and states, mobile, accessibility, keyboard | T33, T35–T37 |
| CI synthetic fixture, data-size guard | T5, T6, T34 |
| Docker, Vercel, licence checks | T34, T38 |
| TODOS.md (deferred items) | T6 |
