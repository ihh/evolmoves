# M3a — fixture-regime calibration

_2026-06-08 · Lambda · gates M3 Stage 1–3 (`doc/plans/post-webgpu-experimental-plan.md` §M3)_

## Goal

The M3 hyperparameter screen needs five simulated-control fixtures whose **mean
leaf sequence length** hits a target, spanning a range of sizes and divergences:

| Fixture | target L | treeHeight | nLeaves | role |
|---|---|---|---|---|
| F-easy    | ~80  | 0.5 | 4  | sanity baseline |
| F-std     | ~150 | 1.0 | 4  | main discriminating fixture (= V3 regime) |
| F-hard    | ~250 | 2.0 | 4  | stress: heavy indels, multimodal alignments |
| F-big     | ~150 | 1.0 | 8  | tree-size interaction |
| F-holdout | ~150 | 1.0 | 12 | Stage-3 universality check |

Under TKF92 the equilibrium length distribution is set by `(λ, μ, r)` and is (to
first order) **independent of branch length**, so `treeHeight` controls
divergence/saturation while length is tuned via the fragment-extension `r`
(smoother than `λ` near `μ`). We hold `λ=0.475, μ=0.5` (the V3 protein regime)
fixed and sweep `r`.

The probe (`ts/experiments/benchmarks/m3/calibrate-fixtures.ts`) reuses the
recovery harness's **exact** truth-generation path (`randomBifurcatingTree` +
`sampleUniformSimplex(·, treeHeight)` + `buildProteinTkfParams` +
`SimulateHistory`), so the L it reports is precisely what the M3 chains will see.

## L(r) curve (R=20 truths, λ=0.475 μ=0.5 TH=1.0 4-leaf)

| r | mean L | median L | min | max | aln len | gap frac | mean pair-id |
|--|--|--|--|--|--|--|--|
| 0.80 | 101 |  80 | 4 |  378 | 150 | 0.27 | 0.328 |
| 0.85 | 113 |  71 | 0 |  403 | 172 | 0.31 | 0.266 |
| 0.88 | 155 | 100 | 0 |  714 | 227 | 0.32 | 0.312 |
| 0.90 | 174 | 113 | 0 |  546 | 249 | 0.31 | 0.257 |
| 0.92 | 249 | 181 | 0 | 1072 | 368 | 0.29 | 0.317 |
| 0.94 | 324 | 260 | 4 | 1185 | 484 | 0.30 | 0.296 |

**The TKF92 length distribution is heavy-tailed** (mean ≫ median; a handful of
large fragments pull the mean up). Mean-L hits the plan targets at:
`r≈0.80 → ~80–100`, `r≈0.88–0.90 → ~150–174`, `r≈0.92 → ~250`.

A side effect of the heavy tail: at `r ≥ 0.85` some truths draw a **length-0
leaf** (`min=0`). These are degenerate (empty sequence) and the harness's
`run-recovery.ts` already stratifies them out via `SIGNAL_THRESHOLD` (mean L ≥
15). M3 uses a fixed `seedBase` and few replicates, so the specific truths are
checked for adequate signal at smoke time rather than relying on the stratifier.

## Locked fixture regimes

`maxBranchLength = 10 × treeHeight` per fixture: the simulator draws each truth
branch from `sampleUniformSimplex(·, treeHeight)` so every truth branch ≤
treeHeight ⟹ truth support is a **strict subset** of the cap's support. The cap
therefore never biases recovery, but it blocks `treeScale`-driven branch-length
runaway (the M2.E.2 NaN failure mode; see commit `a875c86`) from corrupting the
screen — which matters because `treeScale` weight (`wTS`) is one of the screened
axes.

| Fixture | λ | μ | r | TH | nLeaves | maxBranchLength | measured mean L |
|---|---|---|---|---|---|---|---|
| F-easy    | 0.475 | 0.5 | 0.80 | 0.5 | 4  | 5  | 101 (median 80) |
| F-std     | 0.475 | 0.5 | 0.90 | 1.0 | 4  | 10 | 174 |
| F-hard    | 0.475 | 0.5 | 0.92 | 2.0 | 4  | 20 | 249 |
| F-big     | 0.475 | 0.5 | 0.90 | 1.0 | 8  | 10 | ~174 (per-leaf length ⇒ ≈ F-std; confirm pre-Stage-2) |
| F-holdout | 0.475 | 0.5 | 0.90 | 1.0 | 12 | 10 | ~174 (per-leaf length ⇒ ≈ F-std; confirm pre-Stage-2) |

### Decisions / deviations

- **F-std = the V3 regime** (`r=0.90`, mean L 174) rather than `r=0.88` (mean L
  155, a hair closer to the literal "~150"). Continuity with V3 (SBC) and M2
  (Phase-E baseline), which both used `r=0.90`, is worth more than the 24-residue
  difference; "~150" is an order-of-magnitude target.
- **F-hard = `r=0.92`** (mean 249), not the initial `r=0.94` guess (mean 324 —
  overshoots, and the heavier tail risks 1000+ leaves that make per-iteration
  Forward needlessly slow).
- **F-easy = `r=0.80`** (mean 101, median 80). The median is exactly on the ~80
  target; the heavy-tailed mean sits at 101. Combined with the lower `treeHeight
  0.5` (mean pair-id 0.40 vs F-std's 0.26), this is the genuinely easy corner on
  both length and divergence.
- F-big / F-holdout reuse the F-std length regime (`r=0.90`) at 8 / 12 leaves;
  length is per-leaf so mean L ≈ 174 independent of tree size. To be confirmed
  with a quick lengths-only probe before Stage 2 (not on the Stage-1 path).

These regimes are encoded in `FIXTURES` in
`ts/experiments/benchmarks/m3/design.ts`.
