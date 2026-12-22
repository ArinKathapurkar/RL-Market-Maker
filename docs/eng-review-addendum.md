**Project framing**
- The goal is a portfolio piece for quant/MLE interviews. Premise 1 says the deliverable is an honest comparison, not a profitable bot; the plan never says this.
- The repo stays standalone, linked from the /work page of your personal site. The design doc has the link; the plan doesn't.

**Spec details that live only in the design doc (docs/design.md)**
- **Engine mechanics:**
  - historical orders sit in a shadow book that always follows history, with bot orders in an overlay on top;
  - market orders are rebuilt from executions that share a timestamp, and hidden executions count as flow;
  - each queue model is defined separately for MBO, LOBSTER and MBP-10, and the probabilistic update uses n = 2;
  - LOBSTER levels resync when a new price enters the visible top N.
- **Shared agent rules:**
  - 100 ms clock, 100-share quotes, ±1,000 inventory cap;
  - 0–5 tick offsets with the floor/ceil price mapping;
  - quotes are post-only, and an unchanged price keeps its queue position;
  - 1 ms latency, +$0.0020 maker rebate, −$0.0030 taker fee;
  - trading 10:00–15:30 with the flatten starting at 15:25, and leftover inventory marked at mid − 2 ticks.
- **Accounting:** each bot starts every day flat, and daily PnL is chained into a cumulative equity curve. This answered your original "portfolio over time vs fixed days" question.
- **Data:**
  - Databento `XNAS.ITCH` MBO;
  - `get_cost` for 2 tickers × 20 days before downloading;
  - about $125 in free credits;
  - LOBSTER sample day 2012-06-21.
- **Statistics:**
  - the bootstrap uses 55 thirty-minute blocks across the test days;
  - daily Sharpe is reported but not a headline metric.
- **Tuning:** a grid of at most 64 configurations per baseline. A-S fits k by maximum likelihood and uses 5-minute realized volatility.
- **The four baseline strategies:** their plain-English explanations aren't in the plan.

**Rejected alternatives, and why**
- **Arena only:** rejected because there would be no clean baseline per strategy.
- **Full agent-based simulator:** rejected because it gives up the claim of using real data.
- **Approach A (minimal leaderboard):** rejected as less distinctive.
- **Second opinion's 15% cap on frontend effort:** rejected because you want a strong UI.
- **Pure Python engine:** rejected at about 28 h of CPU for M1 [estimated], about 10¹⁰ events.
- **CleanRL:** rejected in favor of SB3.
- **Astro island in your personal site:** rejected in favor of a standalone dashboard.
- Your stated preference for staying in Python was the deciding factor for numba over Rust.

**Open questions**
- **Ticker pair:** one large-tick name plus one small-tick name.
- **LOBSTER sample licence:** whether its terms allow publishing, separate from the Databento licence check in D10.
- **Population training:** generation count, which checkpoint represents PPO, and how it handles varying opponent counts.
- **Exploitability:** it should use the standard definition, u(BR,σ,σ,σ) − u(σ,σ,σ,σ).
- **Tuning details:** grid ranges, the penalty weight, and whether baselines are tuned isolated or in the Arena.
- **hftbacktest oracle run:** it must use the same latency and fees, plus a named data converter.
- **Impact switch:** visible depth needs a clamp at 0. This is deferred, but should go in its TODO.
- **Milestone definitions:** the design doc mentions "Milestone 1" but never defines the milestones.

**Inconsistencies to fix in the copied docs**
- **docs/design.md predates the later decisions:**
  - its Success Criteria still include replicator dynamics, which D2 moved to M2;
  - it still says every table reports impact on and off, though D4 deferred the impact switch;
  - it still lists hosting as an open question, though that's decided;
  - it says "confidence intervals over seeds" instead of the block bootstrap.
- **Within plan-for-review.md:**
  - Section 5 and the Section 1 diagram still put `engine` and `report` inside `rlmm/`, contradicting the R1 layout;
  - Section 5 says "dataclasses plus YAML", but the locked choice is pydantic v2;
  - the Strategy signature appears as both `(bid_off, ask_off)` and `Quote`;
  - compute estimates conflict: about 35 h, about 19 h for PPO, and 3–10 h;
  - the "Next: /plan-eng-review" line is stale;
  - the design-doc path points to `~/.gstack` instead of `docs/design.md`.
