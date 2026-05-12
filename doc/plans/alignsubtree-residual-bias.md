# AlignSubtree residual bias investigation

## Summary

After the H-R fix in commit d102d5d (LaTeX `\statepath` clarified as
multi-branch set; TS uses `postRebuildPaths` for reverse Q-density and
subtracts `logProbSampledPathsFwd`), the kernel matches the LaTeX
algorithm to 1e-9 precision (`_alignsubtree_hr_consistency.test.ts`).

A residual bias remains, measurable as TV=0.15 vs the Rust phylo-HMM
oracle on a 3-leaf binary fixture (commit ba9a918). The bias is
persistent at 100k iterations — not slow mixing.

## Bias is in the rewind per-step sum

Per-component logHR breakdown (`_breakdown_diagnostic.test.ts`) on the
01v10v1 fixture shows the bias is **entirely** in `rewindLogHR =
Σ(log_h2 − log_h1)`:

```
A→B  rewindLogHR mean = +0.088   Δlogπ = −0.294   TOTAL = −0.206
B→A  rewindLogHR mean = −0.315   Δlogπ = +0.294   TOTAL = −0.021
```

Sum of rewind means: −0.227 nats. Under detailed balance this should
be 0. The outer Q-density terms (`logP(post|h')`, `logP(ψ|h)`) are
exactly 0 on this fixture (short alignments, conditional
P(path|alignment) = 1), so the H-R fix from d102d5d has no effect
here.

## Experiments that didn't move the bias

1. Changing `logSplitAndAlignProb`'s `history` arg from `history_0`
   (forward peel state) to `h_mx` (post-step rewind state): same bias
   (−0.244 vs −0.227).

2. Changing the `guideMSA` arg from `BuildMSA(history_prime)`
   (pre-step) to `BuildMSA(h_mx)` (post-step, matching LaTeX
   `BuildMSA(history'')`): bit-identical results. On this fixture,
   `BuildMSA(history_prime)` and `BuildMSA(h_mx)` happen to produce
   identical effective values for `MakePairGuide`'s internals because
   `envcoords` is null.

## Likely root cause (unverified)

The LaTeX-prescribed `splitandalignprob(history^0, ψ, ...)` call uses
the forward-direction's pre-peel state (`history^0`) and the original
path set (`ψ`). For DB at the augmented (h, ψ) level, the
reverse-direction's per-step density should be computed with respect
to a state consistent with what a *reverse* rewind from h' would
encounter — not the forward peel state.

The auxiliary-variable framework's correctness rests on the rewind
being **involutive in the auxiliary-fixed sense**: applying the rewind
to `(h^flat, ψ)` gives `(h', \statepath)`, and applying it to
`(h'^flat, \statepath)` should give back `(h, ψ)`. If this involution
is exact, then the LaTeX's choice of `history^0` and `ψ` for the
reverse density coincides with the reverse rewind's actual
intermediate state, and the formula is correct.

The 0.227-nat asymmetry suggests the involution is **not exact** for
our kernel. Plausible sources:

1. `SampleMidpoint` is a stochastic Triad HMM traceback. The reverse
   direction's natural sample (from h_mx with statepath) would re-run
   this traceback — but the per-step `log_h2` evaluates the
   probability under a slightly different conditioning than the actual
   reverse stochastic sampling would.

2. `MakePairGuide` outputs differ between forward and reverse
   (different `history.pairwise(m, k)` because of freshly-sampled vs
   original alignments), and `logAlignNodesProb` inherits this
   difference. The H-R then compares probabilities under
   inconsistent guide-pair regimes.

3. The peel-and-merge step is itself stochastic in a hidden way (e.g.,
   `ComposeSmideStatePaths` deterministically composes paths, but the
   resulting `phi_ln` is treated as the "auxiliary" for the next
   peel — and the reverse direction's analog might not be exactly
   `phi_ln` from forward peel).

## Diagnostic infrastructure left in place

- `_mcmc_vs_oracle.test.ts`: TV vs Rust oracle on 3-leaf fixtures.
  Top-level signal: does the chain match the exact posterior?
- `_db_diagnostic.test.ts`: Detailed-balance tally per transition
  with logHR distribution per direction. Top-level signal: per-pair
  N(A→B) vs N(B→A), and mean logHR per direction.
- `_breakdown_diagnostic.test.ts`: per-component logHR breakdown
  (rewindLogHR vs outer Q-density vs target ratio). Localizes the
  bias to a specific code area.
- `_alignsubtree_hr_consistency.test.ts`: pins kernel == LaTeX at
  1e-9, separates from any future incremental kernel changes.

## Deep-dive root cause analysis

The per-step rewind's stochastic decisions are not properly inverse-related between forward and reverse:

**Forward direction's stochastic step at rewind iteration k:**
- Input: composed path `phi_ln_forward = Compose(ψ_lm, ψ_mn)` (from the forward peel of h).
- `SampleMidpoint`: strips `phi_ln_forward` to get `σ_fwd_k` (mid-alphabet sequence), runs Forward DP on the eliminated triad HMM conditioned on `σ_fwd_k`, traceback samples a reduced path π2, then restores ID states stochastically.
- Output: `phi_lm_new, phi_mn_new` (new paths consistent with `σ_fwd_k`).
- `log_h1 = log P(phi_new | σ_fwd_k)` under the conditional triad path distribution.

**Reverse direction's stochastic step (hypothetical) at the same iteration:**
- Input: composed path `phi_ln_reverse = Compose(phi_lm_new, phi_mn_new)` (from peeling h').
- `SampleMidpoint`: strips `phi_ln_reverse` to get `σ_rev_k` (DIFFERENT mid-alphabet from `σ_fwd_k`), runs Forward DP conditioned on `σ_rev_k`.
- To get back to h, would need to sample `ψ_lm, ψ_mn`. The probability of this under `σ_rev_k` is:
   `P(ψ | σ_rev_k)`.

But `ψ_lm, ψ_mn` are generally **inconsistent with `σ_rev_k`**: their composed mid-alphabet equals `σ_fwd_k`, not `σ_rev_k`. So under the natural reverse-direction sampling, `P(ψ | σ_rev_k) = 0` for generic moves — the kernel literally cannot get back to h via this path.

**The LaTeX formula evades this by computing `log_h2 = log P(ψ | σ_fwd_k)`** (using the forward direction's sigma). This isn't the reverse direction's natural density; it's a different quantity that happens to be tractable. The MH ratio it produces doesn't correspond to a properly detailed-balanced kernel.

**Concretely:**
- `log_h2 − log_h1 = log P(ψ | σ_fwd_k) − log P(phi_new | σ_fwd_k)` — both conditioned on σ_fwd_k.
- This is the log ratio of two probs **under the same distribution** P(·| σ_fwd_k).
- The expectation over the chain's path samples doesn't have to equal `log(π_target_ratio − π_proposal_kernel_ratio)`. There's no theorem guaranteeing this.

**User's hint (D↔I swap) was on the right track conceptually:** the issue is that TKF92's structural properties (particularly the conditional pair HMM's asymmetry between I and D emissions) make the forward and reverse direction densities NOT trivially inverse-related. In our binary uniform-rate test, the substitution matrix's symmetry hides part of the issue, but the path-density mismatch (different sigmas for forward vs reverse) remains.

## What a correct fix would require

To genuinely fix this, one of:

1. **Redesign the proposal to be deterministic given auxiliaries.** If the rewind were deterministic (no per-step stochasticity), the auxiliary-variable framework would apply cleanly: forward kernel maps (h, ψ) → (h', statepath); reverse maps (h', statepath) → (h, ψ); involution is exact. The TKF92 triad-traceback's stochasticity (especially ID-state restoration) breaks this.

2. **Compute the proper marginal Q.** Sum/integrate over the per-step auxiliaries (the σ-conditioned sample choices) to get a proper marginal `Q(h' | h)` and `Q(h | h')`. Likely intractable for non-trivial alignments.

3. **Use a fundamentally different MCMC kernel** that doesn't rely on the stochastic-rewind approach — e.g., direct Gibbs resampling of each branch's alignment given fixed alignments on others.

## Suggested next steps

1. **Derive the correct per-step H-R from first principles** using
   the auxiliary-variable framework. Specifically, write out what
   `\splitandalignprob`'s output SHOULD be such that, when summed
   with `\samplepaths`'s densities, the joint MH gives correct π
   marginal. Compare to the current LaTeX formula.

2. **Verify the involution claim numerically.** Pick an h_A,
   forward-AlignSubtree to (h_B, ψ, statepath). Then RUN a "fixed-
   auxiliary" reverse procedure: peel h_B using statepath as the
   composed-paths input, then rewind from h_B^flat. Check whether
   the result is (h_A, ψ). If not, the involution is the issue.

3. **Examine the 3-leaf bias case manually.** With only 24 cells and
   ~5 cells with significant mass, it should be possible to hand-
   compute the per-cell exact transition matrix and identify which
   transitions are mis-weighted.
