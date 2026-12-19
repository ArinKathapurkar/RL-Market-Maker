# TODOS

Deferred from M1 (see docs/eng-review.md, Closing; docs/decisions.md §a R2, R13, R17).

## M2
- [ ] M2 game theory layer: 70-profile payoff matrix, replicator dynamics, best-response exploitability, spread-compression curve. Exploitability is the R17 definition u(BR,σ,σ,σ) − u(σ,σ,σ,σ).
- [ ] Impact/replenishment switch, including the visible-depth clamp at 0 (visible depth never goes below 0). Also charge displaced volume to `consumed`, so absorbing flow has an effect.

## Sensitivity rows (deferred; M1 sensitivity covers queue model x fees only)
- [ ] Latency sensitivity row (0/10 ms).
- [ ] Clock sensitivity row (1 s).
- [ ] Hidden-execution sensitivity row (hidden executions excluded).
- [ ] Half-life sensitivity row (impact half-life).

## Done
- [x] Leftover-mark flip (2 ticks against the position): done by spec (decisions R18).
