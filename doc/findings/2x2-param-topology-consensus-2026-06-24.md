# 2×2: does parameter and/or topology sampling improve consensus alignment accuracy?

> **⚠ Superseded on the BAli-Phy comparison (2026-09-24).** Any reading here that EvolMoves' topology moves accept less often, or mix worse per attempt, than BAli-Phy's is a known false alarm: see `doc/findings/baliphy-mixing-gap-false-alarm-2026-09-24.md`. In short, BAli-Phy's SPR `X0` statistic is not a topology-change rate, per-sample lag-RF compares one full BAli-Phy sweep with single EvolMoves moves, and the only measured gap is runtime per attempt. The measurements below stand as recorded; the cross-tool interpretation does not.

**Date:** 2026-06-24. **Harness:** `scripts/balibase-2x2-consensus.sh` (#177).
**Design:** 4 BAliBASE families × {`none`, `tree`, `param`, `both`}, replica exchange
(7 rungs, hot 5.66), **target cold-chain align-ESS 30**, MEA consensus, scored
whole-alignment **and** core-block TCS/SPS. `param` = frequencies (uniformization
Dirichlet) + indel (λ,μ,r); **exchangeabilities OFF**. `tree` = topology moves.

## Result (raw)

| family | cell | ESS (target 30) | reached | TCS_full | SPS_full | TCS_core | SPS_core |
|---|---|---|---|---|---|---|---|
| BB11002 | none | 40 | ✓ | 0.1838 | 0.2856 | 0.0000 | 0.4664 |
| BB11002 | tree | 36 | ✓ | 0.1496 | **0.3192** | 0.0000 | **0.5189** |
| BB11002 | param | 40 | ✓ | **0.2009** | 0.2337 | 0.0000 | 0.3340 |
| BB11002 | both | 24 | ✗ | — (0 samples) | | | |
| BB12002 | none | 36 | ✓ | 0.7325 | 0.8970 | 0.7299 | 0.8891 |
| BB12002 | tree | 34 | ✓ | **0.7531** | **0.9122** | **0.7883** | **0.9178** |
| BB12002 | param | 19 | ✗ | 0.7407 | 0.8737 | 0.7810 | 0.8774 |
| BB12002 | both | 16 | ✗ | 0.6872 | 0.8703 | 0.7956 | 0.8827 |
| BB11020 | none | 32 | ✓ | 0.1306 | 0.5210 | 0.3067 | 0.7656 |
| BB11020 | tree | 16 | ✗ | **0.2234** | **0.6219** | 0.3867 | **0.8137** |
| BB11020 | param | 30 | ✓ | 0.1375 | 0.4557 | 0.2267 | 0.6667 |
| BB11020 | both | 17 | ✗ | 0.2165 | 0.5831 | **0.4800** | 0.7944 |
| BB12029 | none | 7 | ✗ | 0.4947 | 0.7563 | 0.9385 | 0.9732 |
| BB12029 | tree | 6 | ✗ | 0.4876 | 0.7462 | 0.9179 | 0.9723 |
| BB12029 | param | 8 | ✗ | 0.4717 | 0.7381 | 0.9128 | 0.9605 |
| BB12029 | both | 6 | ✗ | 0.4611 | 0.7416 | 0.9231 | 0.9631 |

## ⚠ Headline caveat: matched-ESS largely FAILED

Most non-`none` cells did not reach align-ESS 30 within the cap; **BB12029 reached it in
no cell**; **BB11002/`both` produced zero samples**. So this is **suggestive, not
definitive** — the clean matched-ESS comparison only really holds for **BB12002 (none vs
tree)** and partially BB11002. The `param`/`both`/`tree` cells are mixing-limited (they run
comparable wall time but reach lower ESS → lower per-sample mixing efficiency).

## Conclusion

- **Topology sampling (`tree`) modestly IMPROVES consensus accuracy** — clearly on BB12002
  (matched ESS, all four metrics up) and BB11020 (up on all, even at *lower* ESS), plus
  BB11002 SPS/core. Strongest on **SPS and core**. Cost: mixing-expensive, often fails to
  reach ESS (the known topology-acceptance bottleneck, [[baliphy-topology-mixing]]).
- **Parameter sampling (freq+indel, no exch) does NOT help** — neutral on TCS, **negative
  on SPS** (BB11002, BB11020), and it lowers per-wall ESS. Resampling weakly-identified
  freq/indel params adds variance to the alignment estimate without improving it.
- **`both` is worst for mixing** (lowest ESS, one outright 0-sample failure) with no
  accuracy payoff.

## For a definitive re-run

Give the mixing-limited cells (`tree`/`param`/`both`) much longer caps (or accept that
`tree`/`both` cannot reach ESS 30 on divergent families and compare at a lower matched
ESS); BB12029 needs a different approach entirely (no cell mixed). Raw TSV was at
`/tmp/balibase-2x2-rerun/results.tsv` (embedded above; `/tmp` not durable).
