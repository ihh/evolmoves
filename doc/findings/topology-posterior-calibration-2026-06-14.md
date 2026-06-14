# Exact-posterior topology calibration — a topology-sampling bias (2026-06-14)

Experiment #1 from the topology-mixing investigation: for small leaf counts the
topology space is enumerable, so we can compute the EXACT topology posterior and
check whether the MCMC samples it — the gold-standard "does it converge to the
RIGHT answer", not just "ASDSF → 0".  Harness: `ts/experiments/topo-calibration.ts`.

**Headline: it does NOT.** The topology (NNI/PG) move samples the topology
marginal with a reproducible **~0.10-TV bias that flattens the posterior toward
uniform** — and this is robust to every control we could think of.  This is a
detailed-balance defect in the topology-change acceptance, previously undetected
because topology calibration had never been checked against an exact posterior
(SBC never enabled topology moves).

A second, independent bug was found and fixed along the way (see "Bonus bug").

## Method (matched exact-vs-MCMC comparison)

The sampler co-samples (topology, branch lengths, alignment).  A move-behaviour
probe showed that on GAP-FREE, low-indel data the topology moves keep the leaf
alignment FIXED (0/N samples leave it) but DO vary branch lengths.  So:

- **Fixture:** gap-free data simulated down a known 4-leaf tree (low indel ⇒ the
  alignment A\* is effectively fixed; the chain provably never leaves it).
- **Branch lengths:** a proper Exp(rate) prior in BOTH oracle and MCMC.
- **Exact posterior:** per topology τ, prior-Monte-Carlo marginal likelihood
  `Z(τ) = E_{t~Exp}[ P(A* | τ, t) ]` (= the BL-marginalised likelihood the MCMC
  also integrates), normalised over the enumerated topologies.  Validated tight
  (MC-ESS ≈ 5k–12k; the estimate barely moved between 20k and 200k MC draws).
- **MCMC:** topology moves only, same Exp BL prior; tally topology frequencies.
- **Metric:** total variation TV(exact, MCMC); also ASDSF, true-topology mass.

## The result (n=4, 3 topologies)

Long single TRUE-started chain, 6000 post-burn-in samples, tight oracle:

| topology      | exact P | MCMC P |
|---------------|---------|--------|
| **true (peak)** | **0.951** | **0.839** |
| wrong         | 0.033   | 0.105  |
| wrong         | 0.016   | 0.056  |

**TV = 0.112.**  The peak is pulled DOWN and the low-probability topologies
pushed UP — the posterior is flattened toward uniform.  A flatter fixture
(20 columns; exact 0.565 / 0.349 / 0.086) shows the same: peak 0.565 → 0.463,
the rest inflated, TV ≈ 0.10.

Notably **ASDSF = 0.008** in the 4-chain run — i.e. the chains AGREE with each
other (would pass the < 0.01 "converged" gate just shipped) while collectively
sampling the WRONG posterior.  ASDSF certifies between-chain agreement, not
correctness; a shared bias is invisible to it.

## Controls — what was ruled out

| Hypothesis | Control | Result |
|---|---|---|
| Burn-in / slow mixing | long (40k-iter) chain started AT the true topology | same TV (0.112) — not mixing |
| Oracle MC error | 20k vs 200k MC draws | exact P stable to ~0.2% (0.9528 → 0.9510) |
| Rooting confound | likelihood is root-free (degree-2 root transparent for Felsenstein + TKF semigroup) | n/a |
| Alignment movement | `nni` (no realign) keeps A\* fixed (0 samples move) | still biased |
| Realignment density | `nni` vs `nniAlign` | BOTH biased ≈ equally (TV 0.102 vs 0.110) |
| TreeScaling/BranchSliding | pure `nni` (no TS/BS) vs TS/BS-heavy + nni | both biased — not the BL-only moves |
| Likelihood mismatch | sync `…Components` (oracle) vs async `makeTKFLogLikelihood` (chain) | **bit-identical** (diff 0) |
| Prior dependence | Exp mean 0.3 vs 0.5 in both | bias persists, same character (DB is prior-independent) |

The bias survives all of them.  Because the **TS/BS-heavy** control (correct BL
sampling, validated by SBC) STILL flattens, the defect is localised to the
**topology-change acceptance ratio itself**, not the branch-length proposal.

## Why this matters

- It is a genuine **detailed-balance defect** in the core topology move: the
  sampler does not target the correct topology posterior; it tempers it toward
  uniform.  This is independent of (and compounds with) the known slow topology
  *mixing* — even when the chain explores all topologies, it samples the wrong
  distribution.
- It directly undercuts topology-sensitive results (consensus trees, the
  topology component of joint posteriors) and explains, in part, why MCMC
  consensus barely beats the warm-init point estimate on real data.
- It was invisible to existing validation: SBC never enabled topology moves, and
  the per-state DB diagnostics use a 3-leaf fixture too peaked to exercise it.

## Next step

Focused DB audit of the NNI/PruneGraft topology-change acceptance (the
`\prunegraft` / `\prunegraftalign` Hastings ratio) against `doc/tex/main.tex` —
prime suspect is the proposal-probability / branch-length re-division term in the
log-Hastings ratio.  The calibration harness is the regression oracle: a correct
move drives TV → 0 (within oracle MC error) on this n=4 fixture.

## Bonus bug (fixed this session)

`bipartitions` (diagnostics.ts; underpins RF distance, `splitFrequencies`,
`averageStdDevSplitFrequencies`/ASDSF, `topologyTraceESS`) mis-canonicalised
**balanced splits** on even-leaf trees: a split {a,b}|{c,d} was stored as the
clade's own side, so the same unrooted tree got different split-keys ("a|b" vs
"c|d") under different rootings — making RF / split-frequencies / ASDSF
rooting-dependent.  Fixed with a lexicographic tie-break (the same unrooted
4-leaf topology now dedupes to 1, and the 3 distinct topologies to 3).  This had
been silently affecting the just-shipped ASDSF stop and the topology-ESS guard.
