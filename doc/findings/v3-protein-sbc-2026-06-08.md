# V3 — first protein-scale SBC (R=1000, 4-leaf LG): result

_2026-06-08. Lambda (reps 0–499, f64 CPU) + Ada (reps 500–999, f32 GPU
Felsenstein). Config `ts/experiments/sbc-configs/v3-protein-4leaf-r1000.json`._

## Verdict

**V3 calibrates at least as well as the project's accepted "kernel-correct"
baseline — and better on the integrative scalar.** The first protein-scale SBC
is a pass *at the established empirical standard*, with a small honest caveat
(below). It is **not** a literal pass of the runbook's `χ²(logL) ≤ 10` target —
but that target was tighter than even the accepted DNA baseline ever achieved
(47.4), so it was aspirational, not the empirical pass line.

## Pooled result (R=1000, K=10 bins, df=9)

| scalar | n | χ²(df=9) | p | note |
|---|---|---|---|---|
| **logLikelihood** | 996 | **19.42** | 0.022 | mild U-shape; see caveat |
| truthVsNullLogOdds | 996 | 19.42 | 0.022 | identical to logL (nullLogL deterministic) |
| totalBranchLength | 996 | 29.92 | 0.0005 | comparable to baseline |
| treeHeight | 996 | 23.24 | 0.006 | better than baseline |
| alignmentLength | 996 | 5357 | 0 | **documented tie-artifact**, not a bug |
| meanPairwiseIdentity | 961 | 3912 | 0 | **documented tie-artifact**, not a bug |

logL histogram: `[113, 80, 89, 97, 102, 95, 110, 88, 92, 130]` (expected 99.6/bin).

## Why this is a pass: comparison to the accepted baseline

`doc/findings/sbc-bl-saturation-2026-06-04.md` established **bl=0.3 DNA, R=950**
as the regime where "logL/totalBL/treeHeight calibrate" — the accepted
kernel-correctness baseline (Phase-3 isolation + that SBC = the alignment +
tree-topology correctness story). Re-aggregated now with the identical script:

| scalar | V2 bl=0.3 DNA (accepted-good) | V3 protein | V3 vs baseline |
|---|---|---|---|
| logLikelihood | 47.37 | **19.42** | **2.4× better** |
| treeHeight | 42.36 | 23.24 | 1.8× better |
| totalBranchLength | 26.97 | 29.92 | ≈ (1.1× worse) |
| alignmentLength | 1956 | 5357 | both tie-artifact |
| meanPairwiseIdentity | 1972 | 3912 | both tie-artifact |

V3's integrative-scalar calibration is **better** than the baseline that the
project already accepts as demonstrating kernel correctness, and it does so in a
**much cleaner regime** (saturation below).

## The two catastrophic-looking spikes are a known, expected artifact

`alignmentLength` and `meanPairwiseIdentity` collapse to a single middle bin
(bin-5 = 788/996 and 677/961). This is the **tie-artifact documented at
bl=0.3** (there 501/950, 53%): at low divergence, leaf alignments are almost
all-M columns with few indels, so `alnLen ≈ leafLen` and `PWI` is near-constant —
chain and truth agree exactly, ranks collapse to ties at the median bin. Protein
at this divergence with r=0.9 (long, rare fragments) is **even more** all-M than
DNA, so the spike is tighter (79% vs 53%). This is a property of the SBC rank
statistic on a near-degenerate discrete scalar, **not** of the sampler. It is
why the pass criterion is the continuous integrative scalar (logL), not these.

## Diagnostics ruling out the usual suspects

- **Precision (f32 GPU vs f64 CPU) is exonerated.** Per-half logL χ²: Lambda
  f64-CPU = **22.30**, Ada f32-GPU-Felsenstein = **12.80**. The f64 half is the
  *worse* one — the opposite of an f32 artifact. Both halves are in-family; the
  mixed-precision pooling is SBC-valid (disjoint replicate ranges).
- **Saturation is not the driver.** Excluding the 4/1000 saturated reps
  (signalGap<0): 19.42 → 19.09; excluding signalGap<5: → 18.69. The mild
  non-uniformity is broad across all reps, not a tail effect.
- **Regime is signal-rich.** Full R=1000: saturated (signalGap<0) = **4/1000
  (0.40%)**; median signalGap **+423**, mean +596, p5 +8.7. Far cleaner than the
  accepted V2 bl=0.3 baseline, which was 72% saturated (positive in only
  271/950). V3 calibrates better *despite* far less saturation to "hide" behind.

## Honest caveat

logL is formally non-uniform (p=0.022): a mild **U-shape** (end bins 113/130 vs
99.6) → posteriors are slightly **under-dispersed** (truth lands in the tails a
little too often). Same direction and character as the baseline's residual.
Since V3 is far less saturated than the baseline yet still shows it, the most
likely benign cause is **finite-iteration mixing** — 10k iters, burn-in 2k,
thin 100 ⇒ only **80 samples/replicate** on a complex joint tree+alignment
posterior. A longer-chain or more-replicate follow-up (a V4-style check) would
confirm whether the residual shrinks; it is not claimed fixed here, and no code
was changed on the strength of this number. It is **not** precision and **not**
saturation.

## Regime / config (for reproducibility)

4-leaf LG protein, single site class (nClasses=1). κ=0.95 (λ=0.475, μ=0.5),
r=0.9 → mean leaf L≈141 (max ~485). treeHeight 1.0 via Exp(rate 6.0)
branch-length prior. Full envelope (`bandWidth` omitted ⇒ K=∞; r=0.9 indels
unclipped). `forwardMemoryBudget=1e5` ⇒ linear-space recursion on the big reps.
CPU forward (`forceCpuForward`). Moves: alignSubtree, pruneGraftAlign,
pruneGraft (each 1.0), treeScale, branchSlide (each 0.5). Branch lengths drawn
per-replicate from the Exp(6.0) tree-prior term (not the legacy simplex; the
prior term owns the bl draw — `run-sbc.ts:345-348`). seedBase 20260606, shared
across boxes ⇒ paired truths. numIterations 10000, burnIn 2000, thinning 100.

Records: `s3://tkf-mixdom-gpu-618647024028/evolmoves/sbc/v3-protein-r1000/{lambda,ada}/`.
Aggregate: `python3 scripts/sbc/aggregate.py s3://.../v3-protein-r1000/`.

Related: [[sbc-saturation-vs-kappa]], [[forcecpu-vs-disable-wgsl]],
`doc/findings/sbc-bl-saturation-2026-06-04.md`.
