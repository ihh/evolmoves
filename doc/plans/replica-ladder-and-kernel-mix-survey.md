# Replica-ladder and kernel-mix survey plan

Status: draft, 2026-06-03.

This plan describes a systematic, time-budgeted survey of two coupled
hyperparameter axes of the EvolMoves sampler: (a) the replica-exchange
temperature ladder (separable `T_sub` and `T_indel` per LaTeX
§"Tempered MCMC and replica exchange", `\seclabel{tempering}`), and
(b) the kernel-weight mix (the seven `MCMCMoveWeights` fields in
`ts/mcmc-runner.ts`).  The headline question is whether the sampler
mixes on synthetic DNA and protein fixtures of the size and divergence
the project actually cares about; everything else here is in service of
making that question answerable in a controlled, falsifiable way.

This is research planning. No code or LaTeX is to be edited. The plan
references existing modules and configuration keys by file:line where
that disambiguates choices.

Companion documents:
- `doc/plans/experimental-plan.md` — Tier 1–3 correctness/effectiveness
  outline; this document is a focused sub-plan of Tier 2/3.
- `doc/tex/main.tex` §"Tempered MCMC and replica exchange" — algorithmic
  spec for separable tempering, the two-term swap criterion, and the
  hard length-cap indicator.

---

## 0. Empirical starting evidence and the questions it raises

Two pilot runs anchor everything below.

**Pilot A (model-wide, T = [1, 2, 4, 8]) on the 4-leaf DNA κ = 0.98
fixture** (`mixed-init-highkappa-replica.json`, λ = 0.49, μ = 0.5,
r = 0.5, ν = r + (1 − r) · κ = 0.99; leaves ~55 residues):
- Ancestor lengths inflated to ~13,000 on the T = 8 rung (LaTeX
  §3422–3520 records ~55, 55, 1500, 13000 on the four rungs against a
  marginal-only prediction of 8×).  Per-branch DP cost scales as
  O(L²); the T = 8 rung's per-move wall-clock came in at roughly
  70,000× the cold-chain per-move cost.
- Swap acceptance: 5–15% on (T = 1 ↔ 2); 0 / 20 on (T = 2 ↔ 4) and
  (T = 4 ↔ 8).  With the upper rungs effectively disconnected, the
  ladder reduces to a single hot pair + two stranded hot chains, and
  the cold chain inherits no benefit.

**Pilot B (sub-only, T_sub = [1, 1.25, 1.5, 2], T_indel = [1, 1, 1, 1])
on the same fixture** (`mixed-init-highkappa-replica-subonly.json`):
- Each replicate finishes in ~5–13 minutes (vs hours for Pilot A).
- Across the 4 replicates: R̂_LL ≈ (5.82, 1.66, 1.07, ?) and
  pTopo = (0.777, 0.523, 0.833, ?).  At least one replicate
  converged; at least two did not.  The variance between replicates
  is the dominant signal — initialization sensitivity, not
  ladder-controlled noise.

**What these two data points actually establish:**
1. The model-wide ladder at the κ = 0.98 fixture is broken for *any*
   tempering goal because it never escapes the per-move-cost runaway.
   The two-temperature LaTeX paragraph predicts this from the marginal
   geometric (ν^(1/T) / (1 − ν^(1/T))) plus an empirical T^(α−1)
   amplification with α ≈ 2.5–3; the κ = 0.98 case sits in the regime
   where the closed form is a lower bound rather than a usable
   prediction.
2. The sub-only ladder is *affordable* but *not yet calibrated*: the
   per-replicate variance in R̂_LL across {5.82, 1.66, 1.07} is too
   large to claim mixing; we have one anecdote of convergence and two
   anecdotes of non-convergence on what should be the same target.

**What they do not establish:**
- Whether T_sub = 2 is enough to bridge alignment-mode pairs on this
  fixture, vs sub-only-but-steeper, vs sub-mostly-with-gentle-indel.
- Whether the kernel mix (alignSubtree : pruneGraftAlign : pruneGraft
  = 1 : 1 : 1, no TreeScaling or BranchSliding) is itself the
  bottleneck independent of tempering.
- Whether κ = 0.98 is hard for the kernel or just hard for this
  particular ladder/mix; the lower-κ recovery configs
  (`smallest.json` at κ = 0.75, `smallest-longer.json` and
  `mixed-init.json` at κ = 0.9) have not been re-run against the new
  tempering and length-cap features.

Section 2 below is structured around progressively answering these.

---

## 1. Theoretical insight: what bridges what

The cold-target log-density of a history `H = (T, B, S, π)` decomposes
(LaTeX §3437–3442) as
```
  log Π(H) = log P(T, B) + f_ind(H) + f_sub(H)
```
where `T` is the tree, `B` the branch lengths, `S` the per-node
sequences, π the pairwise alignments.  The kernels of §3.10 propose
moves in different combinations of these coordinates; tempering
flattens `f_ind` (transitions in the joint pair HMM and the marginal
length distribution `\rootlengthprob`) and/or `f_sub` (the
column profiles via `\columnprofile` and the per-match substitution
factor).  This section asks, for each multi-modal failure pattern
plausible on TKF92 targets, what would bridge it and what would not.

### 1.1 Alignment-topology multi-modality

This is the classic indel-driven failure: two homology assignments
(e.g. "leaf-A column i pairs with leaf-B column j" vs "leaf-A column
i pairs with leaf-B column j+1") have similar `f_sub` but the
intermediate paths require either a coincident insertion+deletion or
a long-range column re-shuffle.  The mode-pair gap is dominated by
`f_ind`: which alignment fits the geometric fragment-length
distribution better and the joint pair HMM's transition matrix.

**T_sub:** indirect.  A flatter substitution column profile makes
two intermediate alignments — neither of which fits f_sub well —
more comparable in target density, so AlignSubtree proposals
threaded through those intermediates accept more often.  But the
*proposal density* of those intermediates is driven by f_ind via
`\samplemidpoint`'s triad HMM transitions; flattening only f_sub
narrows the dynamic range of substitution emission scores without
broadening the proposal set.  Tempering f_sub on its own helps when
the bottleneck is the *acceptance* of intermediates whose
substitution score is bad, not when the bottleneck is the
*proposing* of those intermediates at all.

**T_indel:** direct.  Flatter `\jointpairmatrix` raises the
relative weight of I, D, and short-fragment escape transitions
(LaTeX §3556–3560).  AlignSubtree and PruneGraftAlign propose more
columns per fixed leaf length, which is exactly the geometry
required to bridge alignment-shift modes whose paths necessarily
visit intermediate alignments with extra insertions+deletions.
This is the bridging the ladder is "trying" to do.

**Why the model-wide ladder fails here:** at high κ (ν close to 1)
the marginal length term blows up much faster than the
intermediate-alignment search benefits; expected internal length is
ν^(1/T) / (1 − ν^(1/T)) which diverges as T grows.  The hot chain
spends its time exploring 1000-residue intermediate sequences whose
states have zero structural relationship to the cold-chain target.
Swap acceptance collapses because the typical sets are no longer
overlapping in length.

**Quantitative bridging condition.**  Atchadé, Roberts, and Rosenthal
(2011, Statistics and Computing 21(4): 555–568,
doi:10.1007/s11222-010-9192-1) prove that, under regularity
conditions and in a high-dimensional limit, the optimal spacing of
adjacent rungs in MC³ — measured by the expected squared jumping
distance — yields an average swap-acceptance probability of
approximately **0.234** (paraphrased from the abstract; the exact
sentence was not extractable from the PDF in this round of checking
but was confirmed across multiple bibliographic sources).  This is
the same 0.234 as the canonical result for random-walk Metropolis
scaling.

We adopt this as a *working target*, not an *asserted optimum* for
the present fixture: the high-dimensional asymptotic regime in which
the 0.234 figure is exact does not literally apply to a 4-leaf
short-sequence target.  Concretely, we'll aim for per-pair swap
acceptance in the window $[0.15, 0.35]$ (a roughly $\pm 50\%$
tolerance band around the asymptote) and treat anything outside as
strong evidence the ladder needs re-spacing.

For a swap between adjacent rungs $c$ and $c+1$ the expected log
acceptance is approximately
$(1/T_c - 1/T_{c+1}) \cdot \mathrm{Var}_\pi(f) / 2$ at the small-step
limit, where $f$ is the relevant untempered log-likelihood factor
($f_{\indelterm}$ or $f_{\subterm}$ depending on the axis) and
$\mathrm{Var}_\pi(f)$ is its variance under the cold target.
Equating this to $\log(0.234) \approx -1.45$ and using the geometric
parameterisation $T^c = 2^{s(c-1)}$ gives a per-rung target

\[
2^{-s(c-1)} - 2^{-sc} \;\approx\; \frac{2 \cdot 1.45}{\mathrm{Var}_\pi(f)},
\]

i.e. the doublings-per-rung $s$ should be chosen so that
$\mathrm{Var}_\pi(f) \cdot (2^{-s(c-1)} - 2^{-sc}) \approx 2.9$ for
each adjacent pair $(c, c{+}1)$.  At small $s$ this collapses to
$s \approx 2.9 / (\mathrm{Var}_\pi(f) \cdot \log 2 \cdot 2^{-s(c-1)})$
(small $s$, mid-rung), which is a per-fixture quantity we measure in
Phase A and use to seed the ladders in Phase B/C/D.

The "Δ" governing bridging is NOT the cold logL gap between modes
*at their respective peaks* but the **integrated log-density along
the mode-connecting path**, because a chain that visits a low-density
intermediate gets the equivalent of an O(exp(−Δ)) acceptance hit
per attempted move along the way.  Practically, this means:
- A mode-pair gap of 10 nats in cold target is bridgeable in O(1)
  attempts at T = 1.  No ladder needed; check that the kernel finds
  the mode at all.
- A gap of 30 nats requires either (a) heroic kernel proposals, or
  (b) tempering down to ~1/T such that the effective gap is < 5
  nats on some rung.  T = 6 if gap = 30 nats and acceptance is the
  bottleneck; T_sub or T_indel depending on which term dominates the
  gap.
- A gap of 100 nats almost certainly needs a multi-rung
  geometric ladder.

The plan must therefore *measure* per-fixture σ_f and the
inter-modal gaps in f_sub and f_indel separately, not assume them.
Phase A's first job is to instrument this.

### 1.2 Tree-topology multi-modality

Two trees that differ by an NNI or SPR have:
- Same `f_sub` to first order *if* the alignment is also adjusted to
  the new topology (column-by-column Felsenstein values change
  little when only the branching pattern flips locally).
- Same `f_indel` to first order *if* the new topology's branch
  lengths are also adjusted (the per-branch alignment contribution
  depends on branch length).

In practice, the obstacle to topology-switching is rarely
substitution likelihood and rarely indel marginal-length; it's the
*joint* — proposing a topology change with a poorly-adjusted
alignment is rejected because the alignment isn't compatible with
the new tree.  `PruneGraftAlign` re-aligns through the move, which
in principle solves this but in practice can fail because the
realignment is local (subtree-only) and the rest of the alignment is
held fixed.

**T_sub:** helps indirectly by making mis-Felsensteined alignment
columns less costly, so a topology change that requires a globally
wrong-then-corrected alignment can occur in two steps (PruneGraftAlign
then AlignSubtree) at modest T_sub even if it can't at T_sub = 1.

**T_indel:** helps directly by making subtree-realignment proposals
more diverse, so the PruneGraftAlign step is more likely to land on
a viable alignment for the new topology.

**TreeScaling and BranchSliding cannot bridge topology modes** —
both move within a fixed topology.  Any topology-relevant tempering
must be paired with `pruneGraft` or `pruneGraftAlign` (or NNI/NNIA
when those land — `nni` and `nniAlign` already exist in `MoveType`
in `ts/mcmc-runner.ts:25`) with non-zero weight.

### 1.3 Branch-length basins

Two branch-length configurations of the same topology with the same
alignment have the same `f_ind` up to the per-branch
TKF-probability terms and the same `f_sub` up to the per-branch
substitution-matrix exponential `exp(Q · ℓ)`.  TreeScaling (scaling
all branch lengths by α, log α ~ uniform(−A, A)) and BranchSliding
(redistributing length between adjacent branches at a fixed sum)
both move *within* the branch-length manifold of a topology.

**T_sub:** flattens `f_sub` w.r.t. branch length, so longer-branch
proposals accept more often when the substitution signal is the
bottleneck.

**T_indel:** flattens `f_ind` w.r.t. branch length similarly, which
matters when the alignment is over- or under-fit to the branch
lengths.

**Critical practical note:** the recovery harness in
`ts/experiments/benchmarks/recovery.ts:401` draws truth branch
lengths uniformly from the simplex of total `treeHeight` (so the
*sum* of branch lengths is fixed across replicates, but individual
branch lengths are not).  The MCMC chain's `TreeScaling` move
violates the constant-sum constraint at any single iteration but
not at the stationary distribution; `BranchSliding` preserves it
exactly.  When both kernels are off (as in every current recovery
config — all have `treeScale: 0.0, branchSlide: 0.0`), branch-length
mixing happens only via `pruneGraftAlign` / `pruneGraft` (which
update one or two branches by re-sampling the graft position).
**A plausible reason the sub-only pilot is initialization-sensitive
is that one branch-length mode of the truth is poorly explored
because no continuous-branch-length kernel is enabled.**  This is
testable by re-running the sub-only ladder with TreeScaling and
BranchSliding turned on (`mixed-init-highkappa-tsbs.json` already
provides this for the non-replica baseline; we should add a
combined replica + tsbs variant).

### 1.4 Combined modes

The hard case is two histories that differ by both a topology and
an alignment, with neither change unilaterally improving
target density.  The kernel-level path is `PruneGraftAlign`
(re-aligns within the new topology), but if the necessary alignment
adjustment is global (not subtree-local), it requires a sequence
`PruneGraftAlign → AlignSubtree → ... → AlignSubtree` whose total
log-density along the path is the integrated Δ governing the bridge.

For this case, only a coupled ladder helps: T_indel flattens
proposal-side alignment exploration in the hot chains, and the
proposal-density terms in the M-H ratio (LaTeX §3548–3554) are
tempered accordingly so that the joint proposal distribution on
each chain is detailed-balanced for its own tempered target.  This
is the regime where the two-temperature LaTeX paragraph's "natural
choice" most clearly pays off.

---

## 1bis.  Ladder parameterisation

All ladders in the survey use the geometric form (per LaTeX
§"Recommended ladders"):
\[
T^c_{\indelterm} \;=\; 2^{s_{\indelterm}(c-1)},
\qquad
T^c_{\subterm} \;=\; 2^{s_{\subterm}(c-1)},
\quad c = 1, 2, \dots, N
\]
where $s_\bullet \geq 0$ is **doublings per rung** (the
single survey-wide axis-control parameter).  $s = 0$ disables tempering
on that axis; $s = 1$ recovers the classical doubling ladder $T =
\{1, 2, 4, 8, \dots\}$; $s = 0.5$ gives $\{1, \sqrt{2}, 2, 2\sqrt{2},
\dots\}$.  The equivalent "rungs per doubling"
$S_\bullet = 1/s_\bullet$ (with $S = 0$ meaning the same as $s = 0$,
i.e. tempering disabled — a notational convention worth fixing
once in each config) is used in some legacy and in-progress configs.

The grid we survey for each fixture:

- $s_{\indelterm} \in \{0, 0.25, 0.33, 0.5\}$ — increasingly aggressive
  indel-axis tempering.  Higher $s_{\indelterm}$ is paired with the
  internal-sequence-length cap as a safety net (§4).
- $s_{\subterm} \in \{0, 0.25, 0.33, 0.5, 0.75, 1\}$ — substitution-axis
  tempering from disabled through the classical doubling rate.

Concretely, $(s_{\indelterm}, s_{\subterm})$ pairs to test in early
phases are listed per-experiment below.  Pilot B's
$T_{\subterm} = [1, 1.25, 1.5, 2]$ ladder corresponds approximately to
$s_{\subterm} = 0.33$, and Pilot A's $T = [1, 2, 4, 8]$ corresponds
to $s = 1$.

## 2. Experimental plan: 6-hour budget across five phases

The total wall-clock budget for the initial survey is 6 hours of
chain time, parallelized across however many recovery-worker
subprocesses fit on the machine (the harness already forks one
subprocess per chain via `recovery.ts:434`).  Phase budgets are
*chain-time*; if subprocesses are parallelized N-wide, real time is
~(chain-time / N) plus orchestration overhead, but the survey is
designed so that even single-threaded execution finishes within a
day.

Each experiment specifies: objective, fixture, configuration,
expected wall-clock, diagnostics, decision rule.  Phases are
sequential; later phases depend on findings from earlier ones.

### Phase A — Baseline sanity and per-fixture measurement (≤30 min)

Goal: measure σ_f_sub, σ_f_indel, mode-pair gaps Δ, and per-iteration
wall-clock on small fixtures *before* designing ladders.  Catch
mixing failures unrelated to tempering (e.g., the kernel can't even
find the truth on 2-leaf DNA).

**A.1.** Smallest 2-leaf DNA fixture, κ = 0.5.  λ = 0.25, μ = 0.5,
r = 0.5, treeHeight = 1.0, nLeaves = 2, sequences ~2 residues.
R = 4 replicates; numIterations = 5000; thinning = 50; truth-init,
1 chain per replicate.  Move weights (alignSubtree : pga : pg :
treeScale : branchSlide) = (1 : 1 : 1 : 0.5 : 0.5).  Expected
wall-clock ≤2 min total.

Diagnostics: ESS_LL, p_truth_topology (=1 trivially for nLeaves=2;
keep just for harness consistency), per-move acceptance rates,
`wallClockByMoveType` means, and — new metric for this plan — the
sample standard deviation of `f_ind` and `f_sub` separately,
extracted from the per-thinning history via the existing
`makeTKFLogLikelihoodComponents` function (`ts/mcmc.ts:1203`).  At
nLeaves = 2 these are bounded above by ~5 nats each; the goal is to
calibrate the measurement code path on a fixture small enough to
hand-check.

Decision rule: if any per-move acceptance < 5% at this fixture
size, halt and investigate the kernel — there's nothing to be
learned about tempering until the kernel works.

**A.2.** 3-leaf DNA, κ = 0.7.  λ = 0.35, μ = 0.5, r = 0.5,
treeHeight = 1.0, nLeaves = 3, sequences ~4–8 residues.  Same R, n,
thinning, weights as A.1.  Expected wall-clock ≤4 min total.
Same diagnostics, plus: number of distinct topologies visited
(should approach 3 since nLeaves = 3 has only 3 unrooted
topologies).  This is the smallest fixture where topology
multimodality is measurable; if the chain visits only 1 topology in
a 5000-iter run, single-chain mixing has already failed and the
ladder is the only remaining option.

**A.3.** 3-leaf DNA, κ = 0.9.  Same as A.2 but with λ = 0.45,
μ = 0.5.  Sequences ~9 residues.  This is the regime
`smallest-longer.json` already targets but at 4 leaves; the 3-leaf
variant is cheaper and lets us isolate per-leaf-vs-per-fixture
effects.

**A.4.** 3-leaf DNA, κ = 0.9, with `temperatures: [1, 2]`,
`swapInterval = 50`.  Same fixture as A.3.  R = 4, n = 5000, single
chain per replicate.  Expected wall-clock ~10 min (2× cost from the
ladder; the κ = 0.9 ν ≈ 0.95 case should not blow up to 1000-residue
ancestors so the cost overhead is bounded).
Diagnostics: per-rung mean and stddev of internal sequence length
(extracted from `MCMCTrace.totalSeqLength` / `maxSeqLength` —
already populated at `mcmc-runner.ts:1014` per the recent
instrumentation commit `96b47ea`); per-rung mean per-iter
wall-clock from `wallClockByMoveType`; swap acceptance from
`ReplicaMCMCResult.swapStats`.

Decision rule:
- If cold-rung pTopo and R̂_LL match the no-ladder A.3 result to
  within MC noise, the ladder is *neutral* on this fixture; not a
  proof of value, but not a cost either.
- If pTopo on the cold rung *improves* vs A.3, the ladder is
  bridging modes A.3 wasn't.  This is the first positive evidence.
- If swap acceptance < 5%, the rung gap is too large at this
  fixture; record it and try T = [1, 1.5, 2] in Phase B.
- If T = 2 rung's mean total sequence length is > 2× the cold
  rung's mean total sequence length, indel-length runaway is
  starting even at κ = 0.9 — schedule the length-cap calibration in
  Phase B.

### Phase B — 4-leaf DNA with known multimodality (≤90 min)

Goal: replicate Pilot B's sub-only ladder result with controlled
variation, then test more aggressive sub-only ladders, then test
gentle indel-tempering with a length cap, then test combined
mixes.  4 leaves is the smallest where the recovery harness already
runs and where we have empirical evidence of single-chain mixing
failure (`mixed-init-highkappa` baseline: pTopo varies wildly
across replicates).

All Phase B experiments use:
- `nLeaves = 4`, `treeHeight = 1.0`, `r = 0.5`, DNA K80.
- `R = 4`, `numChains = 4` (no displaced chains for the survey;
  truth-init only.  Displaced-init can be added in Phase E as a
  followup — it tests a different question, "can the chain find
  truth from a wrong start" rather than "does the chain mix once
  near truth").
- `numIterations = 5000`, `burnIn = 1000`, `thinning = 50`.
- `subtreeExpansionProb = 0.6`, `bandWidth = 20`.
- Move weights (alignSubtree : pga : pg : treeScale :
  branchSlide) = (1 : 1 : 1 : 0.5 : 0.5) unless noted.  This
  differs from the existing replica configs by enabling
  continuous-branch-length moves at modest weight; per §1.3 this is
  almost certainly necessary regardless of tempering.

**B.1.** κ = 0.7 (λ = 0.35, μ = 0.5), no ladder.  Baseline for the
medium-divergence regime.  Expected wall-clock ~3 min × 4
replicates × 4 chains = ~50 min if serial; ~12 min if 4-way
parallel.  (The harness forks one subprocess per chain by default
per `recovery.ts:434`.)

Diagnostics: pTopo, R̂_LL, R̂_topo, ESS_LL, per-move acceptance,
per-move wall-clock.  Plus the σ_f_ind and σ_f_sub measurements
from §A.

Decision rule: if R̂_LL < 1.1 and pTopo > 0.7, this fixture is
already mixing fine; lower κ is not a regime that motivates
tempering.  Note and move to B.2.

**B.2.** κ = 0.98 (λ = 0.49, μ = 0.5), no ladder.  Re-run of
`mixed-init-highkappa.json` semantics but with `treeScale = 0.5,
branchSlide = 0.5` (i.e., the same weights as
`mixed-init-highkappa-tsbs.json`).  Expected wall-clock as B.1.
This isolates the contribution of branch-length kernels on the same
hard target.

Decision rule: if pTopo and R̂_LL improve vs the no-tsbs baseline
(known to be ~0.5 and ~5 respectively from prior runs), the kernel
mix matters as much as the ladder, and Phase D's kernel-weight
sweep is high-value.  If they don't improve, the bottleneck is
genuinely alignment-topology and tempering is required.

**B.3.** κ = 0.98, sub-only ladder T_sub = [1, 1.5, 2, 3],
T_indel = [1, 1, 1, 1], swapInterval = 50.  This is more aggressive
than Pilot B's [1, 1.25, 1.5, 2] but still within the regime where
the indel HMM is not tempered.  Expected wall-clock ~5-10 min per
chain × 4 chains × 4 replicates ~80-160 min, the largest single
budget in Phase B.  *Trim to R = 2 if the per-replicate time
exceeds 15 min on the available hardware.*

Diagnostics as above, plus swap-acceptance rates from
`ReplicaMCMCResult.swapStats` (per adjacent pair).

Decision rule:
- Target: swap acceptance 15–35% per pair (per Atchadé–Roberts
  ~23% heuristic, allowing a 1.5× tolerance band).
- If swap acceptance > 60% on a pair, the ladder is wastefully
  fine-grained on that gap; the rungs could be wider.
- If < 5%, the rung gap is too coarse; bisect (insert an
  intermediate rung).
- pTopo (mean over replicates) should improve vs Pilot B (0.71 ±
  0.13) and R̂_LL should drop below 2.0 over R = 4 replicates.

**B.4.** κ = 0.98, gentle indel + matched sub ladder T_sub =
[1, 1.5, 2, 3], T_indel = [1, 1.25, 1.5, 2], swapInterval = 50,
`maxInternalSeqLenRatio = 3`.  This tests whether *gentle* indel
tempering with an indicator cap recovers the alignment-search
benefit without the length runaway.

Important infrastructure check: `maxInternalSeqLenRatio` lives on
`ReplicaMCMCConfig` (`ts/replica-mcmc.ts:92`) and `MCMCConfig`
(`ts/mcmc-runner.ts:110`) but is **not currently exposed in
`RecoveryConfig`** (verified by grep, see
`ts/experiments/benchmarks/recovery.ts`).  The plan flags this as a
small wiring gap to address before Phase B can run; the change is
a single field on `RecoveryConfig` and a pass-through in
`recovery-worker.ts` where it builds `MCMCConfig` and
`ReplicaMCMCConfig`.

Diagnostics: as B.3, plus `MCMCTrace.lengthCapRejections`
(`ts/mcmc-runner.ts:289`) per rung — measures how often the cap
fires.  An ideal regime is: cap rejections > 0 (so the cap is
biting on the hot rung) but < 10% of accepted moves on that rung
(so most of the hot-chain exploration is below the cap).

Decision rule: if B.4 improves pTopo over B.3 *without* per-move
wall-clock blowup (cap is working), it justifies a sweep in Phase D
to find the optimum (T_indel max, c_L) pair.  If wall-clock blows
up despite the cap, the cap is firing too often and either the cap
ratio needs to come down or T_indel max needs to.

**B.5.** κ = 0.98, model-wide T = [1, 1.5, 2] with
`maxInternalSeqLenRatio = 2` and swapInterval = 50.  A short
follow-up testing whether the length cap *alone* makes model-wide
tempering affordable in a regime that Pilot A blew up in.  T_max = 2
deliberately, since T = 4 and T = 8 were the runaway rungs.

Decision rule: pass if per-move wall-clock on the hot rung stays
within 5× the cold-rung cost and `lengthCapRejections` < 30%.
Fail (and abandon the model-wide route for this κ) if either
limit is exceeded.

### Phase C — Protein fixtures (≤90 min)

Goal: the DNA alphabet has 4 letters and the substitution signal is
relatively weak per column; protein has 20 letters and per-column
information is ~log(20)/log(4) ≈ 2.16× higher.  We expect that for
matched κ and tree heights, protein fixtures need *less* sub-side
tempering (the substitution signal pulls topology and alignment
into better register without help) and possibly *more* indel-side
flexibility (longer leaves at the same indel rates means more gap
columns to sample over).  The plan tests this directly.

Protein fixtures use the LG matrix in
`ts/__tests__/__data__/lg.json` via `DenseRateMatrix` (already loaded
by `submat.test.ts:203`); the recovery harness's
`buildDnaTkfParams` would need a protein analogue (call it
`buildProteinTkfParams`) which builds a `DenseRateMatrix` from the
LG JSON.  *This is a second small infrastructure gap that Phase C
depends on.*  The recovery harness currently hard-codes
`dnaAlphabet` (`recovery.ts:47`) and `buildDnaTkfParams`
(`recovery.ts:60`); a small refactor to parameterize alphabet and
substitution-builder is required.

**C.1.** 4-leaf protein, κ_TKF (=λ/μ) = 0.7, indel parameters
matched to B.1's DNA case.  R = 4, n = 5000, no ladder.  Sequences
~6–9 residues.  Expected wall-clock similar to B.1 (per-column DP
cost dominates over the alphabet-size factor; protein is ~5× per
column for Felsenstein but most time is spent in the indel DP).

Diagnostic question: does the higher per-column substitution
information yield a lower R̂_LL than the matched DNA case (B.1) at
the same number of iterations?  This is a *signal-to-noise*
prediction that's independent of tempering.

**C.2.** 4-leaf protein, κ = 0.98, no ladder.  Matched to B.2.
Tests whether the high-divergence protein fixture has the same
single-chain failure pattern as DNA.

**C.3.** 4-leaf protein, κ = 0.98, sub-only T_sub = [1, 1.5, 2, 3],
T_indel = [1, 1, 1, 1].  Matched to B.3.

Decision rule: if R̂_LL on C.3 is uniformly lower than B.3 across
replicates, the sub-only ladder is *more effective* on protein than
on DNA at matched κ — which we'd expect if the substitution-mode
gap is wider in nats (more letters, more discriminative columns)
but easier to flatten because the gap is concentrated in the
substitution term.

**C.4.** 4-leaf protein, κ = 0.98, with B.4's gentle indel + cap
ladder.  Matched to B.4.

### Phase D — 6-leaf and 8-leaf fixtures (≤90 min)

Goal: scaling.  4 leaves is a regime where single-chain mixing
*should* work; 8 leaves has 10395 unrooted bifurcating topologies
(see `eight-leaf.json` description) and is the regime where
topology multimodality genuinely tests the kernel.  Phase D
re-runs Phase B's best configurations at scale.

**D.1.** 6-leaf DNA, κ = 0.9 (λ = 0.45, μ = 0.5), treeHeight = 1.5,
no ladder.  R = 2 (lower replicate count to fit budget).  Baseline.

**D.2.** 6-leaf DNA, κ = 0.9, best Phase B ladder (TBD from
Phase B results).  Same R = 2.

**D.3.** 8-leaf DNA, κ = 0.9, treeHeight = 2.0 (matched to
`eight-leaf.json`), no ladder, R = 2.

**D.4.** 8-leaf DNA, κ = 0.9, best Phase B ladder, R = 2.

Wall-clock per chain on 8-leaf is ~5× that of 4-leaf at matched
sequence length, so D.3 and D.4 are the budget consumers.  Reduce
to R = 1 or n = 2500 if needed to fit.

Decision rule:
- pTopo on 6-leaf and 8-leaf should be substantially smaller than
  on 4-leaf (more topologies to discriminate over), but R̂_LL
  should still be < 2 for a converged chain.  R̂_LL ~ 1 with
  pTopo < 0.1 means the chain is mixing within a wrong topology;
  R̂_LL >> 1 with pTopo high means initialization-stuck.
- The kernel's per-iter wall-clock should scale roughly as
  O(n_leaves²) for tree operations and O(n_leaves · L²) for DP.
  Confirm this via the `wallClockByMoveType` instrumentation;
  any super-linear deviation is a kernel-side optimization target.

### Phase E — Followups on Phase A-D findings (~6h overnight budget)

Phases A-D outcome (recorded for context):
- Phase B (4-leaf): tsbs (treeScale+branchSlide) is the dominant
  intervention; ladder gives no measurable benefit on top.
- Phase C (4-leaf protein): low-signal regime — indel rates λ=0.04,
  μ=0.05 too small to produce phylogenetic signal.
- **Phase D (6/8-leaf): 6 leaves shows no measurable replica benefit
  (D.1 vs D.2 displaced pTopo 0.104 → 0.113); 8 leaves shows a 3.2×
  lift (D.3 vs D.4: 0.033 → 0.106).**  The transition where replica
  earns its keep is between 6 and 8 leaves.

Phase D's 8-leaf signal was based on only R=2 replicates, so Phase E's
first job is to firm that result up.  Phase E also exposed and fixed a
TKF92 γ catastrophic-cancellation bug at small (μ-λ)·t (commit
3113111) — D.2 had crashed on it.  With the kernel hardened, longer
chains and larger trees are now affordable.

**E.1 — Firm up the 8-leaf signal (R=8 expansion of D.3/D.4).**
Re-run D.3 and D.4 with R=8 (4× the original R=2) and a different
`seedBase` (20260604) so the truths are independent draws.  Cleanest
comparison: pair (E.1a, E.1b) share `seedBase` so each replicate
indexes the same truth.  Decision rule: 8-leaf benefit confirmed if
the difference `pTopo_disp(E.1b) − pTopo_disp(E.1a)` is bounded away
from 0 at the n=8 paired-bootstrap SE level (target ≥ 2σ
separation).  Expected wall-clock: ~3.5h (E.1a 60min, E.1b 2.5h).

**E.2 — κ-sweep at 8 leaves (basin-separation gradient).**
Phase D used κ=0.98 (ν≈0.99).  Re-run at κ=0.7 (λ=0.35) and κ=0.9
(λ=0.45) with µ=0.5 fixed, no-ladder vs ladder=[1,1.5,2] capped at
ratio=2.  Four configs (E.2a-d) at R=4.  Decision rule: a smooth
benefit-vs-κ relationship tells us where the ladder starts to help.
Expected wall-clock: ~1.5h (κ=0.7 chains are short, κ=0.9 moderate).

**E.3 — Longer-chain saturation at 8-leaf (DEFERRED — needs ~5h budget).**
Re-run E.1b with numIterations=15000 (3× longer), R=2, to test
whether displaced-chain pTopo saturates further with more time, or
whether 5000 iterations is already plateaued.  Run only if E.1+E.2
complete with budget remaining.

**E.4 — 2D LHS over (s_sub, s_indel) at 8 leaves (DEFERRED).**
Map the cold-chain ESS / displaced-pTopo surface across the
ladder-shape design space.  16-32 Latin-hypercube points in
(s_sub ∈ [0, 1], s_indel ∈ [0, 0.5]) with R=2 each.  Expected:
~10h.  Out of scope this session; targeted for next overnight.

**E.5 — Adaptive parallel tempering (DEFERRED implementation; OPTION).**
Replace the hand-tuned ladder with a Robbins-Monro update on the
inter-rung spacing s_k = log T_{k+1} − log T_k:

    s_k(t+1) = s_k(t) + γ_t · (p̂_k(t) − 0.234)

where p̂_k(t) is the empirical swap acceptance rate observed at
iteration t between rungs k and k+1, 0.234 is the
Atchadé-Roberts-Rosenthal optimum, and γ_t is a diminishing step
size (γ_t = t^{−0.7}).  References: Atchadé/Roberts/Rosenthal 2011
(already in refs.bib); Miasojedow/Moulines/Vihola 2013; Vousden et
al. 2016 (`emcee` PT implementation).

Detailed-balance preservation requires diminishing adaptation
(Roberts-Rosenthal 2007).  Two practical patterns:
(a) adapt aggressively during burn-in, then freeze the ladder and
    collect post-burn samples — simplest, most testable;
(b) continuous diminishing adaptation throughout — relies on the
    theorem, but all samples are usable.

For EvolMoves' separable scheme (T_sub and T_indel independent)
we'd have two interlocked Robbins-Monro processes.  Implementation
estimate: ~2-3h coding + ~1h testing; targeted for an interactive
session, not unattended overnight.

**E.6 — Empirical-HR coverage extension to PruneGraft (DEFERRED).**
Per `doc/plans/experimental-plan.md`, the empirical-HR check
currently covers AlignNodes (and transitively the alignment-side
moves built on it).  PruneGraft (topology-only) is not directly
exercised.  Build a discrete-outcome 4-leaf test that bins
prune-regraft outcomes by canonical tree and asserts empirical
frequencies match `logProb`.  Targeted for next interactive session.

**E.7 — Re-attempt SBC smoke test (DEFERRED).**
The Tier 2.6 SBC harness has been built (`ts/experiments/sbc.ts`,
`ts/__tests__/sbc.test.ts`) but a full SBC run was blocked by
"MCMC-kernel mixing failure on small trees" per the experimental
plan.  Today's TKF92 γ fix (commit 3113111) may have unblocked
this — worth a re-attempt at the SBC smoke test next session.

**E.8 — Indel-rate sensitivity (the prior E.3, retained as low-priority).**
λ ∈ {0.3, 0.4} at µ=0.5 fixed, 8-leaf, ladder.  Tests whether
required indel-side tempering scales with ν = r + (1-r)κ rather
than κ directly.

---

## 3. Kernel-weight optimisation

### 3.1 What each kernel does

This catalogue is a checkpoint against the LaTeX:

| Kernel | LaTeX | What it moves | What it leaves invariant | Cost class |
|---|---|---|---|---|
| AlignSubtree | `\alignsubtree`, doc/tex/main.tex §3.10.4 | Alignments on a sampled subtree (replaces all internal-edge pairwise alignments under the subtree root) | Tree topology, branch lengths, leaf sequences | O(subtree_size · L²) Pair-HMM DP; the dominant kernel cost |
| PruneGraftAlign | `\prunegraftalign`, §3.10.6 | Topology (SPR), branch lengths around the move, alignments local to the move | Leaf sequences, alignments far from the move | O(L²) per affected branch, ~2–3 branches; medium cost |
| PruneGraft | `\prunegraft`, §3.10.7 | Topology (SPR), branch lengths around the move | Leaf sequences, all alignments (this is the alignment-preserving SPR) | O(branches) for topology bookkeeping; cheap |
| NNIAlign | LaTeX §3.10.5 | NNI subset of SPRA (i = l constraint) | As PGA | As PGA |
| NNI | LaTeX §3.10.5 | NNI subset of SPR | As PG | As PG |
| TreeScaling | `mcmc-runner.ts:331` | All branch lengths multiplied by a common α | Topology, alignments, sequence lengths | O(branches); very cheap |
| BranchSliding | `mcmc-runner.ts:373` | Two adjacent branches' lengths (sum-preserving) | Topology, alignments, all other branches | O(1) per move; very cheap |

### 3.2 Theoretical role of each kernel

- **AlignSubtree** is the only kernel that re-samples non-local
  alignment columns at moderate-to-large subtree sizes (controlled
  by `subtreeExpansionProb`).  It is the *primary* alignment-mixing
  kernel.  Disabling it (weight 0) breaks alignment ergodicity in
  any non-trivial case.
- **PruneGraftAlign** is the only kernel that couples topology and
  alignment updates.  It is the primary topology-mixing kernel for
  data where the alignment depends strongly on the topology
  (informally, high-divergence cases).
- **PruneGraft** is cheap but only moves topology; it accepts only
  when the current alignment happens to also be plausible under the
  new topology.  Useful as a "cheap proposer" that lets the chain
  burn through topology space when alignment isn't the bottleneck.
- **NNI/NNIAlign** are restricted SPR/SPRA; they propose local
  topology changes only.  Useful when the global SPR move is too
  diffuse to mix locally (typical large-tree behavior).
- **TreeScaling** is essentially the chain's only path to fixing a
  globally-wrong tree height.  Without it, the chain is constrained
  to the tree-height manifold of its initialization plus whatever
  PGA does.
- **BranchSliding** redistributes length between two adjacent
  branches at fixed sum.  It improves local mixing within the
  branch-length manifold for any fixed topology.

A chain that mixes everything must therefore have:
- AlignSubtree > 0 (otherwise alignments are stuck),
- (PruneGraftAlign OR PruneGraft OR NNIAlign OR NNI) > 0
  (otherwise topology is stuck),
- (TreeScaling AND BranchSliding) > 0 (otherwise branch lengths
  mix only via PGA-induced perturbations),
- and there's no requirement that any individual weight be > some
  threshold — *unless* the corresponding move is needed for the
  fixture's specific multimodality structure.

### 3.3 Per-move cost model and ESS-per-CPU-second figure of merit

The new `wallClockByMoveType` instrumentation
(`MCMCTrace.wallClockByMoveType`, `ts/mcmc-runner.ts:288`) records
per-move-type mean per-iteration wall-clock as
`sumMs / count`.  Combined with per-move acceptance rates from
`acceptanceRates`, we can compute:

```
  cost_per_accepted_move[type] = (sumMs_type / acceptedCount_type)
  ESS_LL_per_second = ESS(logL) / (total wall-clock in seconds)
```

The figure of merit for kernel-weight optimization is
`ESS_LL_per_second` for the cold chain (replica or single).  This
captures both raw mixing speed (ESS_LL) and the cost of moves that
don't help (low acceptance, expensive).

### 3.4 Proposed sweep

A four-dimensional move-weight Latin hypercube *after* Phase B has
established a baseline ladder.  Sweep dimensions (with weights
normalized to sum to 1 internally; the runner only cares about
ratios):

- `alignSubtree` ∈ {0.5, 1.0, 2.0}
- `pruneGraftAlign` ∈ {0.5, 1.0, 2.0}
- `pruneGraft` ∈ {0.0, 0.5, 1.0}
- `treeScale + branchSlide` ∈ {0.0, 0.5, 1.0} (split evenly inside)

That's 81 combinations; reduce to a 16-point LHS for the survey.
Run each at `nLeaves = 4, κ = 0.98, R = 2`, the best Phase B
ladder, `n = 5000`.  Total wall-clock estimate: 16 × 2 × 4 chains
× 5 min/chain = ~10 hr serial; ~3 hr at 4-way parallel.  This is
the second-largest line item after Phase B/C and may slip past the
6-hour initial budget — schedule as Phase F or as a separate
session.

Output per cell: ESS_LL_per_second, pTopo, R̂_LL, per-move
acceptance, per-move wall-clock.  Plot the Pareto frontier of
ESS_LL_per_second vs pTopo (no single number captures both).

Two known constraints to bake into the sweep:
- Per §3.2, `alignSubtree > 0` and at least one of
  `{pga, pg, nniAlign, nni} > 0` are required.  Any LHS draw that
  violates these is replaced by the nearest valid one.
- Per `mcmc-runner.ts:432` (`selectMove`), the weights are
  rejection-sampled from a Categorical over types, so absolute
  scale doesn't matter; only relative.

### 3.5 NNI/NNIAlign deferred

NNIAlign and NNI are wired in but the move-weight fields are
optional (`MCMCMoveWeights.nniAlign?: number`, `.nni?: number`).
Including them in the sweep multiplies the dimension count by 2
and the cell count by ~9 if I want to keep the per-axis level set.
Defer to the followup sweep in §6 until the SPR/SPRA case is
characterized.

---

## 4. Length-cap calibration

The hard cap `maxInternalSeqLenRatio = c_L` enforces
`max_internal L_n ≤ c_L · max_leaf L_n` (LaTeX §3599–3640).  Per the
LaTeX, `c_L = 2` "rules out essentially nothing under typical TKF92
parameters but stops indel-length runaway dead."  In practice the
right value depends on:

- κ (high κ = ν close to 1 = wider equilibrium length tail).
- Whether T_indel > 1 (tempering inflates the length distribution).
- Whether the biological data has the special structure listed in
  the LaTeX (multi-domain protein families, retroelement-rich loci,
  conserved structural RNAs).  All Phase A–D fixtures are
  prior-simulated histories from the recovery harness; none has
  this special structure, so `c_L = 2` should be uniformly safe at
  T_indel = 1.

**Recipe for choosing c_L:**

1. At T_indel = 1, set c_L = ∞ (cap disabled) and run a short
   single-chain pilot.  Record `max_internal L_n` quantiles
   (already available via `MCMCTrace.maxSeqLength`).
2. Set c_L = ceil(2 · q_99(max_internal L_n) / max_leaf L_n) so the
   99th-percentile internal-length excursions remain unclipped.
   This calibrates against actual chain behavior, not the
   prior-equilibrium prediction.
3. For T_indel > 1, the relevant prediction is
   E[L | T_indel] = ν^(1/T_indel) / (1 − ν^(1/T_indel)) (LaTeX
   §3498–3501), with the empirical T_indel^(α-1) amplification
   (α ≈ 2.5–3 at ν = 0.99) on top.  Set c_L = 2 · E[L | T_indel] /
   max_leaf L_n, then *verify by short pilot* — the empirical
   amplification means closed-form c_L can be wrong by an order of
   magnitude at ν close to 1.
4. Monitor `lengthCapRejections` during the production run.  A
   rejection rate > 30% on the hot rung means the cap is biting
   too hard and either T_indel needs to come down or c_L needs to
   go up.  A rejection rate near 0 means the cap is dormant (safe
   but redundant).

---

## 5. Maximally-informative experiment design principles

These follow from the user-memory rules (especially
`feedback_mcmc_diagnostics.md` and
`feedback_no_wild_guess_hypotheses.md`).  They constrain what counts
as evidence.

### 5.1 Finer-grained observability before longer chains

Before extending `numIterations`, exhaust observability.  Per-rung
length distributions (`maxSeqLength`, `totalSeqLength`), per-rung
per-move wall-clock (`wallClockByMoveType`), per-pair swap
acceptance (`swapStats`), and per-move acceptance rates collectively
distinguish "ladder is not bridging" (cold acceptance high,
inter-rung swap acceptance low) from "kernel is broken" (cold
acceptance ~0) from "fixture is just hard" (everything looks fine
but R̂ stays high).

**Concrete change.**  The harness currently writes per-replicate
aggregates only.  For Phase B onward, the harness should also
write per-rung per-thinning samples of `(maxSeqLength,
totalSeqLength, wallClockMs, perMoveAcceptance)` to a JSONL trace
file, so the survey post-hoc can compute conditional diagnostics
(e.g. "swap acceptance as a function of inter-rung logL gap").
This is a small extension to `recovery-worker.ts`; defer the
exact format to implementation time.

### 5.2 Quantitative-match standards

Avoid the "rough number-matching" failure mode the user has called
out repeatedly.  Specifically:

- "The ladder helps" requires *measured* improvement in some
  primary metric (pTopo or R̂_LL or ESS_LL_per_second) at p < 0.05
  by a paired-replicate test, NOT just a single-replicate point
  estimate that looks better.  R = 4 replicates is the minimum
  for that.
- "The length cap is working" requires *measured*
  `lengthCapRejections > 0` AND per-move wall-clock on the hot
  rung within the predicted bound (the prediction itself comes
  from the LaTeX formula).
- "Swap acceptance is too low" requires the lower bound of the
  exact-binomial confidence interval to be < 5%, not the point
  estimate.  At swapInterval = 50 and 5000 iterations, each pair
  has ~80 swap attempts, so the 95% CI on a true acceptance rate
  of 5% spans [1.4%, 12.3%] — borderline-significant; either run
  longer or accept the noise.

### 5.3 Minimum-cost falsification per hypothesis

For each phase's decision rule, identify the cheapest experiment
that could falsify the rule's "pass" branch.  Examples:

- "Sub-only ladder bridges alignment modes" is falsifiable by
  measuring whether the cold-chain's marginal alignment posterior
  matches an independent oracle (Machine Boss alignment posterior
  for 2-leaf and 3-leaf fixtures; LaTeX §"Stationarity test on
  leaf-leaf alignment marginals" in the existing experimental
  plan).  This is *cheaper* than re-running the ladder at higher
  N, and it's a definitive test.
- "Length cap preserves detailed balance" is falsifiable by
  checking that the cold-chain posterior over branch lengths at
  c_L = 2 matches the posterior at c_L = ∞ on a small fixture.
  Cheaper than running longer; cleaner than measuring R̂.

---

## 6. Followup directions

In rough rank order of expected information yield per CPU-second
beyond the 6-hour survey:

**6.1.  2D Latin hypercube over (T_sub, T_indel).**  After Phase B
locates a good 1D sub-only ladder and a good gentle-indel ladder
separately, sweep the cross product.  Concretely: 16-point LHS
over `(T_sub_max, T_indel_max, c_L, swapInterval)` at fixed
nLeaves = 4, κ = 0.98, R = 2.  Wall-clock estimate ~6–12 hr at
4-way parallel.  Output: surface plot of pTopo and
ESS_LL_per_second over the four-dimensional space.

**6.2.  κ-sweep at the best ladder.**  Fix the best (T_sub,
T_indel, c_L) from §6.1.  Sweep κ ∈ {0.5, 0.7, 0.8, 0.9, 0.95,
0.98, 0.99} at nLeaves = 4, R = 2.  Maps the regime where
tempering is required (high κ) vs neutral (low κ) vs
counterproductive (the regime where the ladder overhead exceeds
the kernel mixing improvement).  Wall-clock ~4–6 hr.

**6.3.  Adaptive parallel tempering.**  Implement
Atchadé–Roberts-style ladder adaptation during burn-in
(per-pair swap acceptance is targeted at 23%; the ladder is
adjusted geometrically to drive the per-pair gap toward that
target).  Off after burn-in to preserve detailed balance.  This
is a code change, not a survey experiment; estimated 1–2 days of
implementation work and another 1–2 days of validation.  After
landing, re-run Phase B with the adaptive ladder and compare to
the hand-tuned static ladder.

**6.4.  NNI/NNIAlign weight sweep.**  Once the §3.4 SPR/SPRA
sweep settles, expand to include NNI weights as a 6th
dimension.  Likely most useful at large `n_leaves` (where SPR
proposals are too diffuse to mix locally).

**6.5.  Cross-validate against BAli-Phy.**  Once the ladder is
characterized on synthetic data, run a small BAliBASE RV11
benchmark with EvolMoves and BAli-Phy on the same input, compare
SP-score and column-score against the curated reference.  Per
the existing experimental plan §3.2.  Not a tempering experiment
per se; checks that the tempering+kernel-weight choices that
work on synthetic data also work on real biological data.

**6.6.  Indel-rate calibration.**  TKF92 with `r = 0.5` is the
project default but biological data often has `r ∈ [0.1, 0.9]`.
Run the best ladder at `r ∈ {0.0, 0.1, 0.5, 0.9}` to see whether
the ladder design transfers across fragment-extension regimes.
The marginal-length term scales with ν = r + (1 − r)·κ, so the
predicted T_indel-induced inflation differs across r at fixed κ;
this experiment maps the actual scaling.

---

## 7. Risk and uncertainty register

This is the section I'm *least* sure of.  Each entry is a thing
that could break the plan and what I would do if it does.

### 7.1.  Pilot B's variance might be entirely chain-to-chain stickiness, not a ladder property

The R̂_LL of (5.82, 1.66, 1.07) across three replicates could
indicate that *some* truth fixtures are inherently harder to
recover than others (e.g., truth lands on a basin that the kernel
mixes poorly out of regardless of tempering), and the ladder is
neither helping nor hurting; the variance is fixture-driven.

How to detect: in Phase B.3, examine each replicate's truth Newick
tree and truth alignment in detail.  Are the converging replicates
(R̂_LL ≈ 1) systematically those with shorter sequences, more
balanced trees, or less alignment ambiguity?  If yes, the variance
is fixture-driven and the ladder is being judged on a
heterogeneous benchmark; the right response is to either fix the
truth across replicates (R = 4 of the *same* fixture, varying only
chain seed) or stratify the metrics.

The recovery harness as written *cannot* fix the truth across
replicates (truth is generated per-replicate via
`config.seedBase + 100 * r`).  A fix-truth variant is a useful
sub-experiment in Phase B itself: run R = 4 chains all starting
from the same `seedBase + 100 * 0` truth (varying `100*r + 1 + c`
chain seed only) and compare R̂_LL across that to R̂_LL across
different-truth replicates.  This *disambiguates* truth variance
from chain variance.

### 7.2.  Mode-pair Δ is fixture-specific; one ladder won't work universally

The Δ governing the bridging condition in §1.1 depends on the
specific cold-target geometry, which varies across truth
fixtures.  A ladder tuned for one truth could be coarse for
another and fine for a third.

How to detect: in Phase B.3, measure σ(f_sub) and σ(f_indel)
*per replicate* and check whether the converging replicates have
systematically lower σ.  If yes, the ladder is doing its job on
"average-σ" fixtures and breaking on outliers; adaptive
tempering (§6.3) is the proper fix, not more rungs.

### 7.3.  TreeScaling and BranchSliding might be the dominant fix

Per §1.3, every current replica config has both off.  Phase B.2's
no-ladder + tsbs experiment will measure how much of the
"convergence problem" is actually a "branch-length mixing
problem" misdiagnosed.

If Phase B.2 fixes pTopo on its own, the *entire* tempering story
needs to be re-evaluated — the kernel mix was inadequate and we
mis-attributed mixing failure to topology/alignment multimodality.
This would substantially de-prioritize the tempering work and
re-prioritize the kernel-weight sweep.

### 7.4.  The 23% swap-acceptance optimum is not quantitatively pinned

Per the user-memory rule about quantitative match: I cited the
~23% optimal swap acceptance figure from the
Atchadé–Roberts–Rosenthal-style tempering literature without
re-checking against the original paper for this specific setting
(separable two-temperature, MC³ rather than simulated tempering).
If the actual optimum is in [10%, 40%] for our problem, the
ladder design recipe is approximately right but the precise rung
spacing is wrong.

Mitigation: the survey design is a Latin hypercube over rung
counts and ratios, not a hand-tuned ladder.  The empirical
ESS_LL_per_second maximum from the LHS is the actual figure of
merit; the 23% heuristic only seeds the initial design.  If a
followup wants to assert a specific optimum, it should re-derive
it for our setting or cite a paper that does (per the citation
rule in user-global instructions).

### 7.5.  Pilot A's empirical α ≈ 2.5–3 amplification is one data point at ν = 0.99

The LaTeX records the T_indel^(α-1) amplification at ν = 0.99 as
~2.5–3 empirically.  Whether this transfers to other ν is
unknown; the only data we have is from this single fixture.

Mitigation: §6.6 (indel-rate calibration) measures the
amplification at multiple ν.  Until then, treat the α figure as
specific to ν ≈ 0.99 and use short pilots before designing
ladders at other ν values.

### 7.6.  The recovery harness measures truth-init mixing, not posterior-correctness

`pTruthTopology`, `pBranchLenCI`, `pAlignColumn` measure whether
the chain stays near a *known* truth.  None measure whether the
chain's posterior is the *correct* posterior — for that we need
either the oracle comparison from the existing experimental plan
§2.3, or simulation-based calibration §2.6.  A ladder that
*looks* like it mixes well on the recovery metric could still be
sampling the wrong distribution if there's a subtle kernel bug.

Mitigation: at the end of the survey, take the best ladder + best
mix and run §2.3's leaf-leaf-alignment-marginal comparison on a
2-leaf fixture as a correctness check.  This is mentioned in the
existing experimental plan; it's not new work but it's worth
adding to the post-survey checklist.

### 7.7.  Per-chain subprocess parallelization is throughput-limited

The harness forks one subprocess per chain (`recovery.ts:434`).
On an 8-core laptop, 4 chains × 4 replicates × 4 rungs = 64
parallel processes if we naively spawn everything; the OS will
oversubscribe.  In practice we want ~N_cores parallel chains;
beyond that we serialize.

Mitigation: run the harness with `numChains` ≤ N_cores at any
phase, and serialize across replicates if N_cores < numChains.
The harness as written does not implement a process pool; if
oversubscription becomes a bottleneck, that's a small addition
(a Semaphore around `runChainWorker`).

### 7.8.  Mixing within a wrong topology is invisible to R̂_LL

R̂_LL only catches between-chain disagreement in logL.  Two
chains stuck in the same wrong topology with consistent logL
will report R̂_LL ≈ 1 even though both are at the wrong mode.
The harness's `pTruthTopology` would catch this (it's 0 for
both), but `R̂_LL ≈ 1 + pTruthTopology < 1` should be flagged
as a *worse* outcome than `R̂_LL > 1 + pTruthTopology > 0`
(at least the second case shows the chains are sampling
*something* informative).

Mitigation: explicitly report this combination as a separate
failure pattern in the per-replicate output.  Cheap to add to
`run-recovery.ts`.

---

## Appendix A: configuration template

A representative Phase B config (B.4, gentle indel + cap) for
direct reuse:

```json
{
  "name": "phase-b4-gentle-indel-cap",
  "description": "Phase B.4 of replica-ladder-and-kernel-mix-survey: 4-leaf DNA κ=0.98, sub-only ramped + gentle indel, length cap c_L=3, with TreeScaling+BranchSliding enabled.",
  "R": 4,
  "nLeaves": 4,
  "treeHeight": 1.0,
  "lambda": 0.49,
  "mu": 0.5,
  "r": 0.5,
  "numIterations": 5000,
  "burnIn": 1000,
  "thinning": 50,
  "moveWeights": {
    "alignSubtree": 1.0,
    "pruneGraftAlign": 1.0,
    "pruneGraft": 1.0,
    "treeScale": 0.5,
    "branchSlide": 0.5
  },
  "subtreeExpansionProb": 0.6,
  "bandWidth": 20,
  "logScaleBound": 0.5,
  "seedBase": 20260603,
  "numChains": 4,
  "numDisplacedChains": 0,
  "initPerturbationMoves": 0,
  "temperatures": { "sub": [1, 1.5, 2, 3], "indel": [1, 1.25, 1.5, 2] },
  "swapInterval": 50,
  "maxInternalSeqLenRatio": 3
}
```

Two fields here (`maxInternalSeqLenRatio`) are not currently in
`RecoveryConfig`'s TypeScript shape; the harness change to expose
them is the gating implementation work before Phase B can run.
Phase A configs do not need it.

---

## Appendix B: pre-existing config inventory

Configs already in `ts/experiments/benchmarks/configs/` that the
survey will reuse or supersede:

| Config | Phase | Use |
|---|---|---|
| `smallest.json` | A.2 baseline | DNA 4-leaf κ=0.75; check it still mixes |
| `smallest-longer.json` | A.3 baseline | DNA 4-leaf κ=0.9; medium signal |
| `smallest-longer-displaced.json` | E.2 reference | Displaced-init at κ=0.9 |
| `mixed-init.json` | (deprecated by B series) | DNA 4-leaf κ=0.9, displaced/truth mix |
| `mixed-init-highkappa.json` | B.2 reference | κ=0.98, no ladder, no tsbs |
| `mixed-init-highkappa-tsbs.json` | B.2 reference | κ=0.98, no ladder, tsbs on |
| `mixed-init-highkappa-replica.json` | (Pilot A; expected to fail) | κ=0.98, model-wide T=[1,2,4,8] |
| `mixed-init-highkappa-replica-subonly.json` | (Pilot B baseline) | κ=0.98, T_sub=[1,1.25,1.5,2], T_indel=1 |
| `eight-leaf.json` | D.3 baseline | DNA 8-leaf, κ=0.9, treeHeight=2 |

The plan adds new configs for: Phase A 2-leaf and 3-leaf cells (need
to extend `recovery.ts` to handle `nLeaves = 2, 3`; the harness
internals already handle these per the SBC test suite, but no
benchmark config exists), Phase B.3/B.4/B.5 ladder variants,
Phase C protein cells (need protein-alphabet builder), Phase D
6-leaf cells (new), and the Phase F sweep cells (16 LHS draws).
