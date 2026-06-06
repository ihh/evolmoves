# V1 results — Linear-space MCMC integration check

**Verdict: PASS** (2026-06-06, Lambda). The linear-space Hirschberg
recursion (`forwardMemoryBudget=1024`) preserves the MCMC chain target
relative to the full-matrix path (`Infinity`).

## Setup
- Fixture: 4-leaf DNA κ=0.98 (λ=0.49, μ=0.5, r=0.5), Exp(rate=3.33)
  per-branch tree prior, all 5 moves (configs
  `ts/experiments/sbc-configs/v1-4leaf-dna-budget{Inf,1024}.json`).
- Two arms, R=30 each, identical `seedBase=20260606` ⇒ **identical truths
  per replicate**; only `forwardMemoryBudget` differs.
- **Pure TS both arms** (`EVOLMOVES_DISABLE_WASM=1`, no WGSL) ⇒ the only
  variable is full-matrix vs linear-space recursion (backend parity
  TS/WASM/WGSL is V5's job).
- Elapsed: budget1024 3361 s, budgetInf 3702 s (full-matrix is slower on
  the heavy near-maxlen reps, which is why budgetInf lagged).

## Evidence

### 1. Kernel-level parity (decisive) — `ts/__tests__/smide.test.ts`, 48/48 PASS
- `forwardLikelihoodLinearSpace` ≡ full-matrix Forward likelihood across
  sizes 0×0 … 8×7 (this is the reverse-move normaliser `logAlignNodesProb`
  divides by).
- `smideForwardTracebackLinearSpace`: "matches the full-matrix traceback:
  same path-determined logProb **and same distribution**" — every budget
  including budget=1 (maximal M/D-cut recursion).
- `linSpaceSampleOrScore`: `score(π) === sampler logProb` (telescoping
  identity) **and** `Σ_π exp(score(π)) === 1` (proper density), every
  budget ⇒ the linear-space MH proposal is detailed-balance-exact.

These directly refute the two failure modes the plan's V1 fail-rescue
named ("H-R reverse-density term not matching between paths" /
"seed-dependent cut sampling drifting in the recursion").

### 2. Paired SBC rank agreement (confirmatory) — the statistically correct test
Both arms share truths per replicate ⇒ the truth's rank is a **paired**
observation; a target shift would appear as a systematic paired
difference (rank_∞ − rank_1024 ≠ 0). Result (n=30 per scalar):

| scalar | mean Δrank | paired-t p | Wilcoxon p | KS p |
|---|---|---|---|---|
| logLikelihood | −0.020 | 0.524 | 0.737 | 0.958 |
| truthVsNullLogOdds | −0.020 | 0.524 | 0.737 | 0.958 |
| alignmentLength | +0.042 | 0.200 | 0.131 | 0.958 |
| meanPairwiseIdentity | −0.064 | 0.122 | 0.092 | 0.958 |
| totalBranchLength | +0.028 | 0.206 | 0.179 | 0.808 |
| treeHeight | +0.040 | 0.154 | 0.210 | 0.808 |

No scalar rejects H0 (same distribution) at any reasonable α (max
|mean Δrank| = 0.064 on [0,1]). The arms are statistically
indistinguishable.

### 3. The plan's absolute-χ² criterion (recorded, with caveat)
Per-scalar |χ²_∞ − χ²_1024| (K=10, df=9): logL **4.0**, truthVsNull
**4.0**, treeHeight **2.7**, totalBranchLength **7.3**,
meanPairwiseIdentity **7.3**, alignmentLength **9.3**. 3/6 exceed the
plan's `<5` threshold, but ALL are far below the plan's own stated
"~20 noise floor for R=30".

Why `<5` is the wrong statistic here: ~half the κ=0.98 Exp-prior draws
are saturated (signalGap<0 ⇒ broad posteriors ⇒ non-uniform truth
ranks). For a non-uniform rank distribution the one-sample uniformity χ²
grows ≈ linearly in N and its between-arm **difference** has variance
growing ~√N — so |Δχ²| is neither small nor shrinks with R. Cross-check:
`totalBranchLength` is moved ONLY by TreeScaling — a move that never
invokes the linear-space recursion — so its target *cannot* be shifted
by the recursion, yet it shows Δχ²=7.3, pinning ~7–9 as the pure
RNG-divergence noise floor. `logLikelihood` (the actual MCMC target)
sits *below* that floor at 4.0.

## Conclusion
Linear-space recursion preserves the chain target — proven exactly at the
kernel level and confirmed by a null paired SBC result. **PASS.**

**Recommendation for the plan owner (macOS):** replace V1's
"`|χ²_∞ − χ²_1024| < 5`" with the paired / two-sample distributional test
(or cite the `smide.test.ts` kernel-parity suite as the gate). The
absolute-χ²-difference is confounded by saturation and the `<5` threshold
contradicts the plan's own ~20 noise-floor statement.

Artifacts: `/tmp/evolmoves-v1/{budgetInf,budget1024}/{records,truths}.jsonl`,
`summary-budget{Inf,1024}.json`, `compare-arms.py` (on Lambda).
