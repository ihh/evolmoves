# Agent debugging guide for evolmoves

This document captures the standing methodology Ian (the project author)
requires for debugging probability / MCMC bugs in evolmoves. It applies
to any agent (claude-code subagent, third-party, etc.) doing bug
investigation in this codebase.

## Approach

1. **Diagnose systematically, don't rush to fix.** Investigate
   thoroughly first — verify theoretically by reading code/math, then
   verify empirically against gold standards. Only propose a production
   fix when the bug is fully understood. A confident-but-shallow
   diagnosis followed by a quick patch is an anti-pattern.

2. **Use gold standards and oracles.** The codebase has multiple
   reference implementations:
   - `experiments/oracle/rust-oracle/` — Machine Boss-derived Rust
     phylo-HMM with multidimensional-DP Forward algorithm; computes
     exact alignment-marginal posteriors. Use these for "what should
     the chain converge to" questions.
   - `experiments/oracle/fixtures/cases/` — pre-baked exact
     per-alignment posteriors for 2- and 3-leaf binary/DNA cases.
   - The `\jointpairhmm`, `\triadhmm`, `\elimHMM` densities themselves
     are oracles for their respective sample distributions: if the
     kernel claims to sample from one of these, the empirical sample
     distribution should match the analytical density.

3. **Write test code, not production code changes.** During
   investigation, all your code should land under
   `ts/__tests__/_*.test.ts` (the `_` prefix marks these as
   developer-only diagnostics; they run via `npm test` but production
   tests skip them). Do NOT modify production code (`ts/`, `doc/tex/`)
   without explicit human approval — that's how confident-but-wrong
   "fixes" get committed and have to be reverted.

4. **Keep the LaTeX primal.** `doc/tex/main.tex` is the algorithmic
   specification of the project; the TypeScript should follow it, not
   the other way around. Don't edit LaTeX without explicit human
   approval per-change. If you find a TS-vs-LaTeX discrepancy, FLAG it
   in your writeup with the specific line numbers — let the human
   decide whether to fix the LaTeX or the TS.

5. **Match LaTeX style when proposing LaTeX edits.** Use the same
   notation, macros, comment conventions, and algorithm pseudocode
   style. Read nearby lines for context. Don't introduce new macros or
   notations unless necessary.

## Methodology

When investigating a discrepancy between expected and observed
behavior:

1. **Trace the relevant code** until you can articulate exactly which
   functions, in which order, compute the quantity in question.

2. **Design a fine-grained measurement** that probes a specific link
   in the causal chain. Don't broaden the probe — narrow it.

3. **Compare against a gold standard** at each level (oracle, analytic
   density, simulation truth, etc.).

4. **If the measurement matches expectation, the bug is downstream.**
   Move the probe one level closer to the bug. If it disagrees, the
   bug is at or before this level — drill in.

5. **Iterate on the TEST file, not on production code.** Each new
   hypothesis is a new test (or a new probe in the existing test file).
   Production code only changes when the bug is fully isolated.

6. **Document negative results.** When a hypothesis is disproved by
   measurement, write that down in the test's console output or in a
   comment. This is as informative as a positive result.

## Anti-patterns to avoid

- "I think X causes the bug; let me change the code to remove X and
  see if the bug goes away." (Production code churn for weak hypotheses.)
- "Bias is asymmetric, so it must be from {plausible-sounding
  explanation}." (Confident diagnosis without due diligence.)
- "I'll add this fix to the LaTeX and propagate to TS." (LaTeX edits
  without approval.)
- "Let me try N variants in quick succession." (Each variant needs
  careful theoretical justification; trying random variants is wasted
  effort.)

## Useful artifacts already in place

For the current AlignSubtree bias investigation (as of 2026-05-12):

- `ts/__tests__/_alignsubtree_hr_consistency.test.ts` — pins kernel ==
  LaTeX to 1e-9. Useful as a regression check.
- `ts/__tests__/_breakdown_diagnostic.test.ts` — per-component logHR
  breakdown for cross-cell transitions on the 3-leaf 01v10v1 fixture.
  Localizes the bias to `rewindLogHR`.
- `ts/__tests__/_db_diagnostic.test.ts` — empirical detailed-balance
  tally per (A→B, B→A) transition.
- `ts/__tests__/_mcmc_vs_oracle.test.ts` — MCMC empirical marginal vs
  Rust phylo-HMM exact posterior. TV = 0.15 on the 3-leaf fixture.
- `doc/plans/alignsubtree-residual-bias.md` — investigation log.

The pinned bias signature: rewindLogHR mean +0.088 (A→B) and −0.315
(B→A), sum −0.227 nats. Outer Q-density and target ratio account for 0.
Empirical confirmation that the bias is NOT from the guidepair/envelope
(bit-identical bias with K=∞).
