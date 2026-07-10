# Time-valid subtree-slide, MULTIPLE-TRY (MTM) variant — design / build spec

**Goal.** Exploit the extra reattachment freedom the relaxed clock gives the
time-valid slide (the merged edge `i–k` is FREE — `ρ_ik·(t_i−t_k)` — vs Mode-1's
forced `ℓ_ij+ℓ_jk`; the split halves get independent rates; the new node age is
free) by drawing MULTIPLE candidate `(age, rates)` and selecting by realign-
marginal posterior weight — instead of the single prior draw the committed
single-try `tryTimeValidSlideMove` (cac8113) uses. The single-try is DB-correct
(`_stat_db_timevalid_slide`, max|log DB-ratio|=0.208) but draws lengths blindly
from the prior, which is the diagnosed Mode-1 bottleneck (#103,
`regraft-branchlen-bottleneck`): blind reattachment lengths → poor likelihood →
reject on strong data. The MTM is what makes the freedom pay off.

**This is gibbsSPR-in-Mode-2.** It reuses `gibbsSPRMove`'s LLW scaffolding
(`ts/mcmc-runner.ts:1792`) VERBATIM in structure — enumerate candidates, weight
each, select ∝ W, build the matched-reverse reference set with the present state
as the home stratum, accept `min(1, ΣW/ΣW̃) = logZF − logZR`. Only the candidate
SET, the per-candidate construction, and the WEIGHT change.

## The two weight substitutions

gibbsSPR candidate weight (`gibbsCandidateWeight`, :1732):
```
log W_b = logLHPrime + prior(H'_b) − logProbSampledPaths − logProbSplit + log(ℓ_b)
```
Time-valid candidate weight:
```
log W_b = logLHPrime + [ sumTermLogProbs(terms, {h'_b, extra'_b}) − rateDrawDensity_b ]
              − logProbSampledPaths − logProbSplit + log(window_b)
```
i.e. exactly two substitutions:
1. `prior(H'_b)` → `sumTermLogProbs(terms, {h'_b, extra'_b}) − rateDrawDensity_b`.
   - `sumTermLogProbs` = coalescent(times'_b) + UCLN(all rates'_b).
   - `rateDrawDensity_b` = Σ lognormalLogDensity(ρ, M, σ) over the 3 drawn created
     rates {ρ_ik, ρ_lm, ρ_mn}. It cancels the UCLN factor of those same 3 rates,
     leaving coalescent(times'_b) + UCLN(unchanged rates) — which IS `π(H'_b)/`
     (the rate-draw part of `q^F`). Algebra: W_b = π(H'_b)/q^F_b, q^F_b includes
     the rate draws ⇒ created-rate UCLN cancels; the (candidate-dependent, since
     the destroyed `ρ_ln` differs) unchanged-rate UCLN correctly stays.
2. `log(ℓ_b)` [offset Jacobian, age u·ℓ_b] → `log(window_b)` [age-window Jacobian,
   `t_m ~ Uniform(max(t_x,t_n), t_l)`, window_b = `t_l − max(t_x,t_n)`].

Per candidate: draw `t_m ~ Uniform(window_b)` and `ρ_ik,ρ_lm,ρ_mn ~ lognormal(M,σ)`;
derive `ℓ_lm=ρ_lm(t_l−t_m)`, `ℓ_mn=ρ_mn(t_m−t_n)`, `ℓ_mx=ρ_jx(t_m−t_x)` (rate
preserved, m=j), `ℓ_ik=ρ_ik(t_i−t_k)`; call `pruneGraftAlignForward(..., {l_mn,
l_ik})` (the Mode-2 kernel hook, already committed). Build `extra'_b`
(nodeTimes: j→t_m; clockRates: delete {ij,jk,ln}, set {ik,lm,mn}; delete-before-
set). The home/contracted `(i,k)` branch is NOT a reattachment candidate — it is
the STAY, scored in place (below), exactly as gibbsSPR's contracted branch.

## Home / "stay" weight (gibbsHomeWeight analogue, :1765)

```
log W_home = logTarget(base) + sumTermLogProbs(terms, {base, currentExtra})
                 − logProbSampledPaths_home − logSplitProb_home + log(window_home)
```
NO `rateDrawDensity` (staying draws no rates ⇒ no cancellation; full UCLN(base)
stays). `window_home = t_i − max(t_x, t_k)` (the age window the current `t_j`
occupies on the contracted `(i,k)`). `logProbSampledPaths_home` / `logSplitProb_home`
are gibbsHomeWeight's existing in-place scores (SamplePaths on {ij,jk,jx} +
logSplitAndAlignProb of the existing (i,k)-split).

**Reverse present-state stratum** (the present state H, scored from the SELECTED
move's reverse densities, gibbsSPRMove :1890): substitute `prior(H)` →
`sumTermLogProbs(terms,{H,currentExtra})`, `log(ℓ_b)` →
`log(window_reverse = t_i − max(t_x,t_k))`, using `bd.logLHistory`,
`bd.logProbSampledPathsPrime`, `bd.logProbSplitPrime` from the selected candidate.

CORRECTION (vs the earlier draft of this spec, which said "NO rateDrawDensity on
the reverse home"): the reverse present-state DOES carry a rate-draw term,
`− [ ld(ρ_ij) + ld(ρ_jk) + ld(ρ_ln) ]`, over the three rates H *destroyed* (= the
reverse move *creates*). The forward-home "stay" and the reverse `(l*,n*)` "stay"
are genuinely rate-free (a self-transition draws no rates), but the present-state
stratum is a real reverse MOVE `H'→H` that re-creates {ρ_ij,ρ_jk,ρ_ln} — exactly
the single-try's reverse rate-draw density (`tryTimeValidSlideMove` :1467-1468).
Derivation: `W̃_present = π(H)/q^R(H'→H)`, and `q^R` includes the lognormal density
of those three created rates; since all three are edges of H, the subtraction
cancels their UCLN factor inside `sumTermLogProbs(H)`, leaving
`coalescent(t_H) + UCLN(rest of H)` — and the MTM's dominant-term acceptance then
reduces EXACTLY to the DB-validated single-try (the candidate-count asymmetry the
single-try carries explicitly is instead absorbed by `ΣW/ΣW̃` over the
different-sized forward/reverse valid-edge sets). Without the term there is an
uncancelled `+[ld(ρ_ij)+ld(ρ_jk)+ld(ρ_ln)]` imbalance → DB violation. Confirmed by
`_stat_db_timevalid_slide_mtm` (max|log DB-ratio| ≪ 0.5).

## Candidate set

`enumerateTimeValidCandidates(base, nodeTimes, root, j, x, i, k)` = `timeValidEdges`
(`ts/timetree/topology.ts`) of the contracted tree T' EXCLUDING the merged `(i,k)`
(that is the home), each as a real reattachment target with its `window_b`, PLUS
the home/contracted `(i,k)` candidate. Optional `reach` cap (graph distance from
j), symmetric ⇒ DB-exact local variant, exactly as gibbsSPR's `reach`. The MTM's
`ΣW/ΣW̃` over the (different-sized forward/reverse) valid-edge sets AUTOMATICALLY
handles the |B_valid(H)|/|B_valid(H')| count asymmetry the single-try carries
explicitly — no explicit count term needed.

## Functions to write (mirror the gibbsSPR four)

- `enumerateTimeValidCandidates` ↔ `enumerateGibbsCandidates`
- `timeValidCandidateWeight` ↔ `gibbsCandidateWeight` (draws age+rates, mode2
  kernel, the substituted weight, returns {logW, bd, extra'_b})
- `timeValidHomeWeight` ↔ `gibbsHomeWeight` (Mode-2 substitution, window_home)
- `tryTimeValidSlideMTM` ↔ `gibbsSPRMove` (thread currentExtra + ucln{M,σ};
  proposedExtra of the selected candidate adopted on accept; reverse home stratum
  Mode-2 substitution at :1890)

Needs `ucln:{logMean,logSd}` (the created-rate marginal) and `terms` (for the
tree-prior part of the weight + the proposedExtra-aware prior). Read the UCLN
params from the `uclnClockTerm` in `config.priorTerms` at wire time.

## DB test

Clone `_stat_db_timevalid_slide.test.ts`, swap `tryTimeValidSlideMove` →
`tryTimeValidSlideMTM`; same flux-balance gate (max|log DB-ratio|<0.5 on lumped
(topology,alignment) cells under fixed-Ne-coalescent × UCLN). Cross-check K=1
reduces to ~the single-try. Then: wire into the runner move-dispatch +
`--weight-timevalid-slide-mtm`, and benchmark on BB12029 vs the BAli-Phy bar
([[baliphy-topology-mixing]]) — the actual test of "do timed trees mix topology
better."

## Risk

Comparable to the original gibbsSPR sub-project (tasks #82–86, its own §3.10.5
LaTeX amendment + keystone diagnostic). The home-stratum rate bookkeeping and the
reverse-home substitution are the error-prone spots; the K=1↔single-try and the
flux-balance gates are the guards.
