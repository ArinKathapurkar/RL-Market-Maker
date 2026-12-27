# Decisions: reconciled spec for RL Market Maker Arena

Single source of truth for PLAN.md tasks. Built from four sources, highest precedence first:

1. **[USER]**: the user's answers in the planning session (recorded in §b as they arrive)
2. **[ER]**: `docs/eng-review.md` (locked decisions D1–D10, R1–R4, locked M1 architecture)
3. **[ADD]**: `docs/eng-review-addendum.md`
4. **[DD]**: `docs/design.md`, authoritative for detail only where [ER] and [ADD] say nothing

Other tags: **[CL]** = `CLAUDE.md`. **[REC]** = my recommendation, pending the user's answer.
Within one source, a later locked decision beats earlier text.

Status: **Phase 1.** On 2026-12-19 the user accepted every §b recommendation (N1–N17) as written. Each **[REC]** in §b and §c now has [USER] force. The Phase 1 questions in §e (Q1–Q5) were also accepted as recommended, on 2026-12-19.

---

## a) RESOLVED

### Inconsistencies listed in the addendum
| # | Conflict | Final answer | Decided by |
|---|---|---|---|
| R1 | [DD] Success Criteria include replicator dynamics on the 70-profile table | Moved to **M2**. M1 success criteria drop it, along with the payoff matrix, exploitability and spread compression. | [ER] D2 beats [DD] |
| R2 | [DD] says every headline table reports impact on and off | The impact switch is **not built in M1**. Every M1 run has impact off. The flatten never consumes shadow depth. The visible-depth clamp at 0 is noted in the TODO. | [ER] D4, [ADD] open q |
| R3 | [DD] lists hosting as an open question | **Static** precomputed dashboard on Vercel. No live API. | [ER] R4, §9 |
| R4 | [DD] Success Criteria say "confidence intervals over seeds" | **Block bootstrap** over 30-minute intraday blocks across the test days, with seeds as an inner layer. | [DD] Statistics (later, specific) + [ER] M1 item 7 |
| R5 | [ER] §5 and the §1 diagram put `engine` and `report` inside `rlmm/` | `engine/` is **top level**. `report.py` lives in `rlmm/eval/`. | [ER] R1 locked tree (later) |
| R6 | [ER] §5 says "dataclasses plus YAML" | **pydantic v2** models loaded from YAML | [ER] locked stack (later), [CL] |
| R7 | The Strategy signature appears as both `(bid_off, ask_off)` and `Quote` | **NEEDS ME** (§b N1) | — |
| R8 | Compute estimates conflict (~35 h, ~19 h PPO, 3–10 h) | They measure different scopes; see the explanation under N2. The M1 budget is **NEEDS ME** (§b N2). | — |
| R9 | "Next: /plan-eng-review" is stale | The eng review is done (R1–R4 answered). Ignore the line. | [ER] Status |
| R10 | The design-doc path points to `~/.gstack/...` | Use `docs/design.md`. | [CL] |
| R11 | Premise 1 framing isn't in the plan | The PLAN.md header states the goal: a portfolio piece; the deliverable is an honest comparison, not a profitable bot. | [ADD], [DD] Premise 1 |
| R12 | The link from the personal site isn't in the plan | The repo stays standalone, and the README and dashboard get linked from the personal site's /work page. This is a manual step for the user, not a task. | [ADD] |

### Other inconsistencies I found
| # | Conflict | Final answer | Decided by |
|---|---|---|---|
| R13 | [DD] sensitivity rows for latency (0/10 ms), clock (1 s), hidden executions and impact half-life | Deferred to TODOS. M1 sensitivity is **queue model × fees** (3 × 2 = 6 cells, default included). | [ER] D5 |
| R14 | [DD] dashboard includes a payoff-matrix view | Not in M1. M1 views: leaderboard, equity race, shared-ladder replay, regime heatmap. | [ER] M1 item 8, D2 |
| R15 | [DD] Next Steps 4 builds the impact switch with the Arena | Deferred | [ER] D4 |
| R16 | [DD] "replicator/Nash analysis is in v1" | M2 | [ER] D2 |
| R17 | [DD] defines exploitability as the BR's advantage over co-players | M2 uses the standard u(BR,σ,σ,σ) − u(σ,σ,σ,σ). Nothing in M1 needs it. | [ADD] open q, [DD] R2-13 |
| R18 | [DD] marks leftover inventory at "mid − 2 ticks" (a gain for shorts) | Mark **2 ticks against the position**: long at mid − 2, short at mid + 2. | [ER] TODOS ("flip the mark"), [DD] R2-12 |
| R19 | Public replay: [DD] says full ladder for the LOBSTER day only; [ER] D10 says real Databento test days with coarse depth bands | **D10**: Databento days show coarse aggregated depth bands with exact bot quotes and fills; licence check before launch, else a synthetic day. The full LOBSTER ladder depends on the LOBSTER licence (§b N5). | [ER] D10 beats [DD] |
| R20 | [DD] Distribution Plan says "tiny fixture day" | CI uses only the **synthetic** fixture from the generator script. | [DD] Data licensing, [CL] |
| R21 | [ER] lists `eval/report.py`, but the CLI has no `report` command | The CLI set is locked: `rlmm export` also writes the README report figures and tables. | [ER] locked CLI |
| R22 | [DD] reward: "PnL minus an asymmetric inventory penalty (Spooner)" | Use Spooner et al. 2018's **asymmetrically dampened PnL**, cited correctly. η is **NEEDS ME** (§b N12). | [ER] TODOS |
| R23 | [DD] Statistics' "seeds as an inner layer" vs [ER] fallback "1 seed" | Default is 3 tie-break seeds for Arena runs and 1 for sensitivity rows. Falling back to 1 seed is a budget lever only. | [DD] Compute + [ER] fallbacks |
| R24 | [DD] Compute says payoff-matrix runs use only the default config | M1 has no payoff matrix. Every M1 headline run uses the **default config**: MBO `back`, impact off, 1 ms latency, default fees, 100 ms clock. | [DD] + [ER] D2 |
| R25 | Arena throughput target exists only in [DD] text and [ER] Performance | Both agree: **≥300k events/s Arena** and ≥1M isolated, marked slow, not a CI gate. | [ER] |
| R26 | Error list: duplicate order IDs | `DataFormatError(file,row)`, as for unknown type, non-monotonic ts and missing file. | [ER] §4, [CL] |
| R27 | Databento cost fallback | `get_cost` first. If the estimate exceeds the credits: 1 ticker, then 10 days, then MBP-10 with `probabilistic`. | [DD] Data + [ER] failure registry |
| R28 | Exact [DD] text that the R2 review flagged (R2-1…R2-10) | Already fixed in `docs/design.md`'s body: resync, action map, clamp, n = 2, residual sweep, price mapping, lifecycle, flatten at 15:25, one-at-a-time sensitivity. The "Unresolved at the cap" list is stale. | [DD] body text (verified) |

---

## b) NEEDS ME → DECIDED

> **[USER] 2026-12-19:** "accept all recommendations". Every [REC] below is decided, and milestones use the M1.1–M1.5 naming (N3-A).

Each item gives the options, my recommendation and the tasks it blocks (task ids get assigned in Phase 1).

**N1. Strategy signature.**
- A. `on_step(obs: Obs) -> Quote`, where `Quote(bid_offset: int | None, ask_offset: int | None)` is a frozen dataclass of tick offsets 0–5 from the mid (`None` = no quote). The engine does the floor/ceil price mapping and the post-only clamp. Baselines convert continuous prices with a shared `to_offsets()` helper that rounds away from the mid and clips to 0–5. **[REC]**: it reconciles both texts, because `Quote` *is* `(bid_off, ask_off)` with a type.
- B. `Quote` carries absolute `price_ticks`. More flexible, but it breaks "the same action space for every strategy" and puts price logic in strategies.
- C. A bare tuple. Untyped.

Blocks: wave-1 types, every strategy, Simulator, env.

**N2. M1 compute budget.**
- *Why the three estimates conflict:* 35 h is M1 + M2. The 19 h PPO figure includes M2's 5 best-response runs. The 3–10 h figure is simulation only, without PPO.
- *My M1-only estimate [estimated]:*
  - PPO, 5 generations × 2M steps at ~300 steps/s: ≈ 9 h;
  - baseline tuning, ≤64 configs × 4 baselines × 3 val days × 2 tickers × ~10M events at 1M ev/s: ≈ 4 h;
  - headline isolated + Arena eval and the queue × fees sensitivity grid: ≈ 2 h;
  - **total ≈ 15 h**, run serially over 2 nights.
- *Options:*
  - A. Accept ~15 h, with re-measure gates after the engine benchmark and after the first 100k PPO steps. **[REC]**
  - B. Cap at ~8 h: 3 generations, 1-hour windows.
  - C. Something else.

Blocks: tune and train runs (HUMAN-gated anyway) and the generation count in N6.

**N3. Milestone naming.** The docs already use "M1" for the whole minimum publishable core and "M2" for game theory.
- A. Sub-milestones **M1.1–M1.5** inside M1, with M2 unchanged. **[REC]**: CLAUDE.md and eng-review stay true.
- B. Renumber M1–M5, making game theory M6. Needs CLAUDE.md edits.

Blocks: PLAN.md wave labels.

**N4. Tickers and dates (Databento).** [DD] wants one large-tick and one small-tick name, 2 tickers × 20 days.
- **[REC]:**
  - one low-priced name where the spread is ~always 1 tick with deep queues (e.g. INTC or CSCO);
  - one high-priced name with a multi-tick spread (e.g. META or AVGO);
  - confirm both with a free Databento metadata/stats check before `get_cost`;
  - dates: 20 consecutive full trading days in one recent window, with no half-days or halts (D8 replaces any excluded days).

Blocks: the Databento ingest run, tuning, training and evaluation.

**N5. LOBSTER sample: acquisition, licence and ticker.**
- (a) Do you download the free sample yourself into `data/raw/lobster/`? **[REC]: yes**, a manual step with a HUMAN gate.
- (b) Do its terms allow publishing a replay? Unknown. **[REC]:** until checked, the LOBSTER replay stays local and the dashboard uses the synthetic day.
- (c) Which file is the oracle day? **[REC]: MSFT, 10 levels** (2012 MSFT was large-tick, which stresses queue logic), plus AAPL as a second rebuild check.

Blocks: the LOBSTER rebuild test on real data (unit tests use the synthetic fixture), the oracle run, and the dashboard's real-day replay.

**N6. Population training.**
- (a) Generations: **[REC] 5 × 2M steps**.
- (b) Opponent sampling. [DD] says uniform over {4 baselines ∪ earlier checkpoints}; [ER] says "20% scripted-opponent mixing". **[REC]:** with ε = 0.2, an episode's opponents are all baselines. Otherwise each seat is drawn uniformly from {baselines ∪ frozen checkpoints}.
- (c) Opponent count varies (the open question). **[REC]:** draw the count uniformly from 1–4 per episode, so PPO is in-distribution for the 5-seat headline Arena (N7).
- (d) Which checkpoint is "PPO": **[REC]:** the final checkpoint of each generation, picked by validation-day score. Never test days.

Blocks: env, OpponentPool and training tasks.

**N7. Headline Arena composition and seeds.** M1 never says who sits in "the Arena".
- **[REC]:**
  - one **5-seat Arena**: 4 tuned baselines + PPO, 3 tie-break seeds;
  - the reduced sensitivity set from [DD]: 5 isolated runs + 4 four-seat Arena profiles (PPO + 3 of the 4 baselines, rotating), 1 seed.

Blocks: runner, results schema, eval.

**N8. Queue models on MBO data.** [DD] says `probabilistic` "is not used" on MBO (no unknown volume), but the headline sensitivity table is front / back / probabilistic.
- A. On MBO the table shows front and back only; probabilistic appears only on the LOBSTER day.
- B. On MBO, `probabilistic` means *ignore order IDs and apply the x² rule to every cancel at the level*. That is an "L2 estimate" column, and it shows how much order-ID information matters. **[REC]**: it gives a full 3-column headline table.

Blocks: the engine queue-model task and the sensitivity table.

**N9. hftbacktest oracle setup.**
- **[REC]:**
  - pin the hftbacktest version;
  - write our own small LOBSTER → hftbacktest converter (theirs is unverified);
  - match the settings: 1 ms entry latency, 0 ms feed, the same fees, the 100 ms clock;
  - fixed-spread offset ≥ 1, so no inside-spread quotes;
  - hidden executions excluded;
  - our `back` runs in an "L2 mode" (aggregate queue, no ID FIFO) to match RiskAverse; `probabilistic` uses power n = 2.
- Otherwise ±5% / ±10% can fail for modelling reasons, not bugs.

Blocks: the oracle task.

**N10. Baseline tuning grid, penalty and environment.**
- **[REC] grid:**
  - fixed spread: per-side offset 1–5 (5 configs);
  - skew: offset 1–5 × coefficient {0, 0.25, 0.5, 1, 2} ticks per 100 shares (25);
  - A-S: γ at 8 log-spaced values from 1e-3 to 1, with k by MLE and σ from 5-minute realized volatility (8);
  - microprice: offset 0–3 (4).
- **[REC] objective:** validation mean daily PnL − λ·(time-averaged inventory²), with λ = 1e-4 $/share².
- **[REC] environment:** isolated mode, default config, validation days.

Blocks: only the real tuning run. The code takes the grid from YAML.

**N11. PPO hyperparameter-search budget.** [DD] says baselines get ≤64 configs "the same as PPO's search", and 64 PPO trainings don't fit any budget.
- **[REC]:** SB3 defaults plus at most 4 short sanity configs, while baselines keep ≤64. Report the asymmetry; it is conservative against "RL wins" claims.
- Alternative: cap both at 8.

Blocks: the training task.

**N12. Reward.**
- **[REC]:** `r_t = ΔPnL_t − η·max(0, inv_{t−1}·Δmid_t)`, Spooner et al. 2018's asymmetrically dampened PnL, with **η = 0.5**.
- The terminal step includes the flatten cost.

Blocks: env.

**N13. Regimes and adverse selection.**
- **[REC]** labels per 5-minute window:
  - volatility: terciles of realized volatility, fit on train days;
  - trend vs chop: efficiency ratio |Σr|/Σ|r| ≥ 0.5 means trend;
  - spread: 1 tick vs >1 tick;
  - imbalance: terciles of |mean L1 imbalance|.
- Adverse-selection horizons **1 s and 10 s** (from [ER] TODOS). Confirm.

Blocks: the regimes and metrics tasks.

**N14. Halt inside an included day.** D8 excludes halted days, so a halt should never appear.
- **[REC]:** a `halt` event in a run raises `DataFormatError`. That fails fast in tests, and in batch D7 quarantines the day.
- Alternative: cancel bot quotes, pause, and resume.

Blocks: the engine event loop.

**N15. Inventory cap vs `InvariantError`.** A resting 100-share bid at inventory +950 can fill to +1,050, which trips the invariant.
- **[REC]:** pull the side that would grow inventory whenever |inv| + 100 > 1,000, so the cap can't be crossed and the invariant only ever catches real bugs.

Blocks: Simulator.

**N16. Flatten fill rule (and Arena sharing).**
- **[REC]:**
  - every 10 s, a marketable order for min(100, |inv|) shares fills only at the opposite best price, up to its visible depth, without walking the book; the remainder retries next tick;
  - in the Arena, bots draw from that tick's best-level depth in the step's random order, so there are no duplicate fills;
  - nothing carries over between ticks (impact off).

Blocks: engine flatten.

**N17. Bootstrap details.**
- **[REC]:**
  - blocks per ticker: 55 each (11 per day × 5 days), reported per ticker plus pooled (110);
  - 10,000 resamples;
  - 95% percentile CIs;
  - the seed layer averages seeds within each block before resampling.

Blocks: the bootstrap task.

---

## c) MILESTONES (proposed, named per N3 option A)

| Milestone | Deliverable | Demoable check |
|---|---|---|
| **M1.1 Foundations & data** | Scaffold, configs, shared types, schema/normalization, LOBSTER loader and book rebuilder, synthetic fixture generator, CI | `rlmm ingest lobster` on the sample day. The rebuilt book matches LOBSTER's top-N after every in-window message (with level resync), and GLOBAL VERIFY passes in CI on the synthetic fixture. |
| **M1.2 Engine** | `engine/reference.py` and the numba engine: shadow book + overlay, three queue models, sweep/clamp/post-only, lifecycle, latency, fees, flatten, invariants | The differential test gives identical fills on 1,000 hypothesis streams, and the benchmark prints ≥1M events/s isolated. |
| **M1.3 Baselines, Isolated & Arena** | The 4 baselines, runner (isolated/Arena), hftbacktest oracle, determinism, D7 quarantine | `rlmm backtest` on the LOBSTER day: fixed spread within ±5% fills and ±10% PnL of hftbacktest. A 4-baseline Arena shows Σ bot fills ≤ aggressor size, and the same seed gives the same hash. |
| **M1.4 Real data & PPO** | Databento cost check and ingestion, calendar filter, 12/3/5 split, tuning, Gym env, OpponentPool, population PPO | `get_cost` report approved, 20 days ingested, tuned parameters table written, and a PPO checkpoint picked on validation days with TensorBoard curves. |
| **M1.5 Results & ship** | Evaluation, bootstrap, regimes, queue × fees table, results schema and export, dashboard, Docker, Vercel, README | The README shows isolated vs Arena PnL with CIs, the sensitivity table and the regime heatmap. The dashboard deploys on Vercel with load, empty and error states, and the contract test passes. |

M2 (game theory) is unchanged and comes after M1.5.

---

## d) SPEC SNAPSHOT

### Data and normalization
- Normalized event: `ts_ns, side, price_ticks, size, order_id, action ∈ {add, cancel_partial, cancel_full, modify, exec_visible, exec_hidden, clear, halt}`. [DD]
- Modify: a price change or size increase loses priority; a size decrease keeps it. [DD]
- Prices: LOBSTER $×10,000 and Databento 1e-9 fixed point, both converted to `price_ticks` only in `rlmm/data/schema.py`. [DD][CL]
- Timestamps: LOBSTER seconds after midnight + trading date + ET offset → UTC `ts_ns`. Databento `ts_event` is used as-is. [DD]
- LOBSTER type map: 1 add, 2 cancel_partial, 3 cancel_full, 4 exec_visible, 5 exec_hidden, 6 dropped and logged, 7 halt. [DD]
- Databento map:
  - A add;
  - C cancel_partial or cancel_full, by remaining size;
  - M modify;
  - T or F against a resting ID: exec_visible;
  - T with no resting order: exec_hidden;
  - R clear;
  - N skipped. [DD]
- LOBSTER seeding:
  - seed from the first orderbook row, with one aggregate pre-window order per level;
  - unknown IDs debit the aggregate;
  - when a price newly enters the top N, resync it from that row's snapshot. [DD]
- Rebuild check: exact top-N match after every message priced inside the visible levels. [DD][ER]
- Storage: Parquet at `normalized/{source}/{ticker}/{date}/{hour}.parquet`, streamed in hour chunks. [ER]
- Sources:
  - LOBSTER sample 2012-06-21 (AAPL, AMZN, GOOG, INTC, MSFT; ≤10 levels) [DD];
  - Databento `XNAS.ITCH` MBO, `get_cost` for 2 tickers × 20 days first, ~$125 of credits [DD];
  - fallbacks in order: 1 ticker → 10 days → MBP-10 [DD].
- Calendar: half-days and halted days are excluded before the split, with replacements (D8). Split: 12 train / 3 validation / 5 test. [ER][DD]
- Errors:
  - `DataFormatError(file,row)`: unknown type, non-monotonic ts, missing file, duplicate ID [ER];
  - `BentoAuthError` (set `DATABENTO_API_KEY`) and `BudgetExceeded` [ER];
  - network failure: retry 3 times with backoff, then raise; checksum then re-download [ER].

### Engine
- A shadow book that follows history exactly, plus a bot overlay. Displaced volume is recorded, and bots never change which historical orders fill. [DD]
- Aggressor: consecutive `exec_visible` messages with the same `ts_ns` and resting side form one aggressor. Its side is opposite the resting side, its size is the sum, and its limit is the worst price. `exec_hidden` counts as flow that can fill bots at or better than its price. [DD]
- Sweep: bot quotes at better prices fill first. Then, at each historical level, the residual goes to `volume_ahead`, then the bot, then the depth behind. The shadow book applies the full historical execution. [DD]
- Queue models: front = 0; back = shadow depth + bots already at the level; probabilistic = back with cancels reducing `volume_ahead` by `c·x²` (deterministic), where x = ahead ÷ (ahead + behind). [DD]
- Per source:
  - MBO `back` = exact FIFO by ID (headline default);
  - LOBSTER: known IDs use exact FIFO, `back` never advances on the aggregate, and probabilistic applies to the aggregate only;
  - MBP-10: `back` never advances on cancels;
  - MBO probabilistic: §b N8. [DD]
- Clamp after any depth decrease: `volume_ahead = min(volume_ahead, depth ahead)`. [DD]
- Bots among themselves: arrival order, with a per-step permutation from `numpy.random.Generator(seed)`. [DD]
- Latency: 1 ms order entry (submit and cancel), 0 ms market data. [DD]
- Fees: maker +$0.0020/share; taker −$0.0030/share, charged only in the flatten. A zero-fee row exists. [DD]
- Invariants: negative depth, crossed shadow book, `volume_ahead < 0`, |inv| > cap → `InvariantError(event_idx,state)`. Tests fail fast; batch runs quarantine the day and write a report (D7). [ER]
- Performance: ≥1M events/s isolated and ≥300k Arena, marked slow. numba `cache=True`; a pure-Python reference twin with identical fills on ~1,000 hypothesis streams (D9). [ER]
- Impact switch: **not in M1** (D4).

### Agent rules
- 100 ms decision clock; 100-share quotes; at most one order per side; inventory cap ±1,000 (pull rule: §b N15). [DD]
- Action per side: offset 0–5 ticks or no quote. Bid = floor(mid − off), ask = ceil(mid + off), in ticks. [DD]
- Post-only: a crossing quote is clamped to one tick behind the opposite best. [DD]
- Baselines' continuous prices round away from the mid, then clip to 0–5. [DD]
- Lifecycle:
  - same price: the order keeps its queue position;
  - new price: cancel + new order, which loses priority (each after 1 ms);
  - partial fill: the remainder keeps its position, and is topped up to 100 only on the next price change. [DD]
- Strategies see only `Obs` and return `Quote` (signature: §b N1). [ER][CL]
- PPO: state = inventory, time left, spread, imbalance, volatility, recent returns, own quote distances; action = discrete (bid, ask) grid with pull, 7 × 7 = 49; reward: §b N12. [DD]

### Session and accounting
- Evaluation window 10:00–15:30 ET. At 15:25 quoting stops and bot orders are cancelled. [DD]
- Flatten: 15:25–15:29:30, a marketable 100-share order every 10 s at the shadow best, paying the taker fee (fill rule: §b N16). [DD]
- Leftover inventory at 15:29:30 is marked 2 ticks against the position. [ER][DD]
- RL episodes: 30-minute windows from train days; the last 5 minutes are the same flatten. [DD]
- Each bot starts each day flat. Daily PnL covers 10:00–15:30 including the flatten, chained into a cumulative equity curve. [DD]
- The engine owns all accounting. [ER]

### Statistics and metrics
- Block bootstrap over 30-minute blocks across the 5 test days (55 blocks per strategy), with seeds as an inner layer (details: §b N17). [DD]
- Headline: mean PnL per 30-minute block, fill rate, adverse selection (CIs). Daily Sharpe is reported, not headlined. [DD]
- Also reported: max drawdown, inventory distribution. [DD]
- Adverse selection at 1 s and 10 s (§b N13). Regimes per 5-minute window by volatility, trend/chop, spread, imbalance (thresholds: §b N13). [DD][ER]
- M1 sensitivity: queue model (front/back/prob) × fees (default/zero); 5 isolated + 4 Arena profiles; 5 test days; 1 seed. [ER D5][DD]

### Tuning and RL
- Tuning grid ≤64 configs per baseline on validation days. A-S: k by MLE from validation fills, σ from 5-minute realized volatility. Fixed width 1–5 ticks; microprice offset 0–3 (other ranges: §b N10). [DD]
- PPO: SB3, `DummyVecEnv` × 4, CPU. OpponentPool with frozen checkpoints and baselines and ε = 0.2 scripted mixing, plus a periodic external benchmark eval (details: §b N6). [ER]
- PPO failure: on a NaN loss or KL blow-up, stop and save the last good checkpoint plus a diagnostic file. [ER]
- Compute: §b N2. Fallbacks: 1-hour windows, then 1 seed. [ER]

### Outputs and ops
- Every run writes a manifest: git SHA, config hash, data hash, seed, engine version. [ER]
- Results go to `results/vN/`, schema-checked (pydantic → JSON Schema → TS types). The writer refuses invalid output. Only small json/csv/md/png files are committed. [ER D6][CL]
- Export: 5-minute replay chunks with depth bands (D10). [ER]
- Dashboard:
  - views: thesis + headline chart, ladder replay, regime heatmap, method/limitations;
  - loading, empty and error states;
  - mobile: top 5 levels;
  - color + shape per bot; keyboard controls;
  - dark black/white/blue style. [ER §11]
- CI: lint, types, fast tests, dashboard build, contract test, synthetic fixture only, smoke backtest; a size guard on `.dbn`/Parquet files. [ER]
- Ship: multi-stage Docker image, Vercel. [ER]

---

## e) Questions from Phase 1 → DECIDED

> **[USER] 2026-12-19:** "I accept all your recommendations for Q1–Q5". Every [REC] in this section is decided.

**Q1. Clamp vs. residual-only advance.** [DD] says a bot's `volume_ahead` drops "only by residual size reaching its level, never by the full historical execution". It also says "after **any** depth decrease, `volume_ahead = min(volume_ahead, depth ahead)`". These conflict.
- Example: bot A sits inside the spread and absorbs an aggressor. The shadow book still executes the orders ahead of bot B at the best level, so the clamp moves bot B forward. That breaks the required unit test, which says B must not advance.
- [REC] A: the clamp runs only after depth decreases driven by cancels, modifies or clears. Depth decreases driven by executions move bots only through the residual sweep. Volume that history executed but the bots absorbed stays "ahead", which is the documented limitation that liquidity isn't consumed.
- B: the clamp also runs after executions, and the unit test is rewritten. Rejected under the "never weaken tests" rule.
- Blocks: T11, T12.

**Q2. Which book defines the mid and the post-only clamp in the Arena?**
- [REC]:
  - the mid comes from the historical **shadow** book (fair value, also used for marking);
  - the post-only clamp runs against the **combined** opposite best (shadow plus other bots' active quotes), so bot quotes never cross each other;
  - `Obs` exposes both.
- Alternative: use the combined book for both, so bots react to each other's mid.
- Blocks: T13.

**Q3. Public replay depth bands (D10).**
- [REC]: one frame per second; per side, shadow depth summed into bands over levels 1, 2–5 and 6–10, rounded down to the nearest 100 shares; bot quotes and fills exact.
- Blocks: T31.

**Q4. Dashboard design review.** [ER] §11 recommends `/plan-design-review` before building the dashboard views.
- [REC]: run it after wave 9 and before wave 10.
- Blocks: T35–T37.

**Q5. Metric definitions.**
- [REC]:
  - fill rate = filled shares ÷ submitted quote shares, per side and in total;
  - adverse selection = per-fill markout `sign × (mid(t+h) − fill_price)` in ticks per share at h = 1 s and 10 s (sign = +1 for a bot buy), averaged weighted by size;
  - max drawdown on the cumulative equity curve over test days;
  - daily Sharpe = mean ÷ std of daily PnL × √252.
- Blocks: T27.

**Q6. Probabilistic queue update and clamp when bots share a level (raised in T11 review).**
> **[USER] 2026-12-26:** chose "Shadow-only x".
- Decided: in the c·x² update, x = the bot's **shadow** (historical) volume ahead ÷ the **shadow** depth at the level, measured before the cancel. Bot volume is excluded on both sides. A bot's update is then identical whether or not other bots are present (Arena = isolated). Bot volume ahead stays exact (it changes only when those bots fill, cancel or resize).
- Clamp (orchestrator, follows from [DD] "depth still ahead of the bot"): the shadow part of `volume_ahead` is bounded by the shadow depth at the level, so bots behind never loosen it. Reported `volume_ahead` = shadow part + bots ahead.
- LOBSTER resync (orchestrator, follows from §f "aggregates predate every known order"): aggregate pre-window depth revealed at a level where a bot already rests goes **ahead** of that bot.
- Affects: T11 (oracle), T12 (numba twin).

## f) Definitions added while writing PLAN.md

These follow directly from §a–§d and introduce no new policy.
- **Aggregate (pre-window) orders** have negative `order_id`. When added by seeding or resync, they go at the **front** of their level's FIFO, because they predate every known order.
- **Hidden executions:** consecutive `exec_hidden` messages with the same `ts_ns` and side form their own aggressor groups. They fill bots at or better than their price and never touch shadow depth.
- **Queue semantics** depend on `(queue_model, id_aware)`:
  - `id_aware` defaults to True for LOBSTER and to True for MBO front/back;
  - MBO `probabilistic` (N8) and MBP-10 always run with False;
  - the oracle (N9) forces False with `back`.
- **Engine accounting** is integer only:
  - `cash_ticks` (Σ ±price_ticks·shares);
  - `maker_shares`, `taker_shares`;
  - marks use `mid_x2` (twice the mid, in ticks).
  - Dollars appear only in the results layer, through `rlmm/data/schema.py`.
- **Date split** is chronological: the first 12 eligible days train, the next 3 validate, the last 5 test.
- **Helper modules beyond the locked tree** (they don't change it): `rlmm/config.py`, `rlmm/errors.py`, `rlmm/data/store.py`, `rlmm/data/synthetic.py`, `engine/_types.py`, `engine/_aggressor.py`.
