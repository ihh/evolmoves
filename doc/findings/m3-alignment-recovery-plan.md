# Systematic plan — alignment-recovery / joint-mixing onset study

_2026-06-09 · Lambda · supersedes the ad-hoc single-chain sweeps in
`m3-topology-mixing-plan.md`. Goal: determine whether the displaced-start
alignment-recovery difficulty is a **regime/efficiency** problem (scalable away
with more samples/rungs) or a **fundamental** one, by finding the ONSET of the
hard regime and probing scalability there — with multi-chain rigor._

## What is already established (don't re-litigate)

- **Tree mixing works** (NNI, weight ≈2). **Joint sampling from a good start mixes
  correctly** (two truth-init chains agree: frac@truth 0.14, logL ≈ −3226).
- **AlignSubtree H-R is correct** — validated by `_stat_alignsubtree_mh_vs_exact`
  (converges to the exact alignment posterior) + `_hr_consistency`,
  `_db_visit_ratio`, `_always_accept`, `_envelope_consistency`. Do NOT pursue
  "AlignSubtree is buggy" without NEW evidence.
- **Not a DB bias** (truth is the posterior mode; no sample beats it).
- **Ruled out for the displaced failure:** bandWidth (24→full), realignment
  weight/size.

## Two methodology fixes REQUIRED before more conclusions

1. **Multi-chain rigor.** Single-chain frac@truth/logL is too noisy (disp1 beat
   disp5 by chance). Per condition: ≥4 chains (mix of truth-init + displaced),
   report **R̂** on logL and on the topology indicator, and the **logL gap**
   (displaced-chain mean logL − truth-init mean logL). Replicate over ≥3 truths.
2. **A WORKING replica ladder.** Current swap acceptance 2–6% ⇒ no communication;
   my "tempering doesn't help" is VOID. Build a ladder tuned to **~20–40% adjacent
   swap** (geometric, ~8–12 rungs, T_max ~2–4) and **always report swap
   acceptance per run**. Until swaps are ~25%, tempering is untested.

## CORE protocol — the recovery-time curve T(D)

The central object is **T(D) = number of MCMC steps to undo D forced displacement
moves** (return to within ε of the truth-init equilibrium: logL gap < ε AND topology
RF=0, sustained, agreed across chains). Build it by **starting at D=1 and
incrementing** — D = 1, 2, 3, 4, … — measuring T(D) at each (multi-chain, run long
enough to actually recover at that D; for small D recovery is fast, so this is
cheap). This replaces "pick a D and a step count, declare failure."

**Wall-clock cap: keep it, but SCALE it with D.** A bound is good (a non-recovering
chain must terminate). The bug tonight was a FIXED 7200 s cap that silently
truncated large-D/large-numIter runs. Instead set the budget ∝ the expected
T(D)·per-step-cost: **start small — ~1800 s (30 min) at D=1**, where recovery
should be fast — and grow it as D rises (a censored D=1 at 1800 s is itself a
strong red flag worth chasing immediately). A chain that exhausts its D-scaled budget
records **T(D) > budget** — a right-censored data point on the curve, explicitly
flagged, not a silent failure. (Censoring is itself signal: if T(D) is censored
for D ≥ D\* at every affordable budget, that locates the barrier.)

The SHAPE of T(D) is the answer:
- **Gentle (linear/polynomial in D)** ⇒ recovery is feasible, just costs steps;
  extrapolate to the compute needed, and report it. An EFFICIENCY result.
- **Blow-up past some D\*** (T(D) jumps by orders of magnitude) ⇒ a real barrier at
  D\*; recovery beyond D\* needs a NEW move, not more steps. A FUNDAMENTAL result.

Then characterise **how D\* (and the slope) shift with regime** — sequence length
L, branch length / divergence, tree size — and whether a WORKING ladder (≈25%
swaps) or new proposals push D\* higher. Same axes as below, but always read
through T(D), not a single (D, nSteps) point.

## The regime axes (read through T(D))

**Hypothesis:** there is an easy regime (short L, long branches / strong signal,
small tree, mild displacement) where the displaced chain recovers, and the
difficulty turns on as we move along specific axes. Finding the boundary tells us
which axis drives it and whether scaling compute crosses it.

**Axes (vary one/two at a time, cheap fixtures first):**
- **L (sequence length)** via r: r=0.6/0.7/0.8/0.9 → E[len] ≈ 25/50/95/190.
- **branch length / divergence** treeHeight = 0.5 / 1 / 2 / 4 (longer branches ⇒
  stronger topology signal AND more real indels — the "bizarre" short-branch
  fixture had weak signal + near-gap-free truth).
- **displacement severity** 1/2/3/5/8 PGA moves (and a re-aligned variant: keep
  the displaced topology but re-optimise its alignment, to isolate
  bad-alignment-as-trap from bad-topology).
- **tree size** 4 / 6 / 8 / 12 leaves.

**Phase A — locate the boundary (cheap):** 4-leaf, full L×treeHeight grid, fixed
moderate displacement, ≥4 chains each, metric = logL-gap → 0 and R̂ → 1. Map
where recovery flips easy→hard. (4-leaf is fast; many conditions in parallel.)

**Phase B — climb tree size:** at the boundary regime, repeat for 6/8/12 leaves —
does the hard regime arrive earlier as the tree grows?

**Phase C — scalability at the onset:** pick a just-hard condition and scale, one
at a time: (i) iterations ×4/×16, (ii) a WORKING replica ladder (8–12 rungs,
swaps ~25%) with rung count ×, (iii) replicates. If recovery improves with scale
⇒ efficiency (more compute fixes it). If it plateaus at every scale ⇒ fundamental
(needs a new joint move — e.g. a topology+alignment co-proposal, or an
alignment-marginalised topology move à la BAli-Phy's "sum over alignments").

**Phase D — the "bizarre" sub-question** (only with evidence, no speculation):
at a hard 12-leaf condition where the chain sits at truth-topology with bad logL,
instrument WHICH part of the −800-nat gap is leaf-alignment vs internal-sequence
vs branch-length (decompose the likelihood by component), to see what the moves
fail to fix. This replaces guessing with measurement.

## Deliverable

A 2-D phase map (L × treeHeight, per tree size) of recovery vs not, the driving
axis identified, and a verdict per axis: efficiency-scalable vs needs-new-move.
Then a concrete recommendation (compute budget, or a new proposal to build).

## Harness work needed

- Extend `diag-topology-sweep.ts` (or a new `recover-onset.ts`): parameterise
  nLeaves/treeHeight/r/initMoves/bandWidth/ladder; run K chains; compute R̂ +
  logL-gap; replicate-average; ALWAYS print swap acceptance for ladder runs.
- Reuse the recovery harness (`runRecovery`) — it already does multi-chain R̂
  (rHatLogLikelihood, rHatTruthTopoIndicator) and supports nni weights — rather
  than rolling new multi-chain logic.

## REVIEW-DRIVEN REVISIONS (design review, 2026-06-09 — supersedes above where conflicting)

A skeptical stats/design review found the plan as written would reproduce the
original error. Adopt these BEFORE running (P0 = blocking):

**P0-1. Wrong estimand.** First-passage T(D) is dominated by the RARITY of the
recovered set (truth-init chains sit at the true topology only ~14% of the time at
stationarity), not by recovery difficulty. → Use an ENSEMBLE **relaxation time
τ_relax(D)**: track the ensemble mean of a recovery observable g_t vs step t, fit
E[g_t]−g_∞ ∝ exp(−t/τ) (2-exp since topology & alignment have different rates).
g_∞ = the truth-init chains' equilibrium level (which already bakes in the 6-nat
MAP offset). Preregister the rule.

**P0-2. ε vs the MAP offset.** NEVER measure ε to the truth's point logL (a perfect
chain is structurally ~6 nats short → recovery never declared = the original bug).
→ Calibrate ε to the truth-init chains' OWN logL fluctuations: target band
logL_t ≥ μ_TI − k·σ_TI (k≈2–3). Likewise topology: the truth-init chains are NOT at
RF=0, so don't demand it — use their RF fluctuation band. Track **τ_topo and
τ_align as SEPARATE clocks** (don't AND two timescales into one scalar).

**P0-3. Circular censoring budget.** Budget ∝ expected T(D) reads the unknown and
manufactures a fake barrier. → EXOGENOUS budget: fixed compute envelope per chain,
or M·τ_TI where τ_TI is the truth-init autocorrelation time measured in a cheap
pilot; freeze it, preregister it. Analyze with **Kaplan–Meier + recovery-probability-
within-budget** (a sigmoid in D whose inflection = D*), NOT mean-of-observed-T.
Report the per-D censoring rate (= the barrier read-out).

**P0-4. Efficiency-vs-fundamental not identifiable from T(D) shape** (a censored tail
hides the blow-up; super-exp ≈ high-degree poly on any finite window). → Recast as a
FALSIFIABLE scalability test at a FIXED just-hard D: does recovery-prob rise toward 1
as compute (iters / working-ladder rungs / chains) grows? Efficiency ⟺ →1; Fundamental
⟺ plateau <1 even with a working ladder + indel tempering. Preregister thresholds
(e.g. plateau across ≥16× iters AND ≥3 truths). Frame D* as a property of the CURRENT
MOVE SET, not the model (BAli-Phy proves the model mixes).

**P1-5. R̂ on a binary topology indicator FALSE-PASSES.** `rHat` is plain (not split)
and returns **1.0 when W=0** — i.e. reports "converged" when all chains are uniformly
STUCK away from truth (`diagnostics.ts:350`). → Use split-R̂ on CONTINUOUS observables
(logL, RF), plus **ASDSF** (`diagnostics.ts:401`) + **topologyTraceESS** (line 750) +
**lugsailESS** (625) — all already implemented, all unused by the plan. Guard the
W=0⇒1 path. Report per-chain recovery fractions + spread (not just a pooled mean,
which hides bimodality).

**P1-6. The recovering move isn't the validated one.** Recovery is carried by NNI;
AlignSubtree (the move with the `_stat_alignsubtree_mh_vs_exact` pedigree) accepts
~0%. → Run the SAME mh-vs-exact + hr-consistency battery on **nni/nniAlign** before
trusting any curve; report which move accepts the recovering transitions. Decompose
AlignSubtree's ~0%-acceptance rejected-logHR (low-acceptance proposal = efficiency
problem, NOT fundamental) before any "fundamental" claim.

**P1-7. D is not a clean axis.** Force-accepted PGA displacements confound
topology+brlen+alignment, can partially cancel (non-monotone — the "disp1 beat disp5"
noise), land on atypical low-prob alignments, and the retry logic can realize FEWER
than D moves unrecorded. → Plot recovery vs **measured** initial severity (RF(start,
truth) and logL-gap(start,truth)), with D only as a generator; record realized
displacement; multiple displacement seeds as a random effect. Keep the re-aligned-
start control (isolates bad-alignment-trap from bad-topology).

**P2 (do also):** bisection not grid (cheaper; pilot signalGap@R≈30 to pre-select
regimes); report T in BOTH steps and wall-clock (per-step cost varies ~10× across
L/tree-size) and ESS-normalized; validate replica swap-move DB + make **indel
tempering** the primary ladder variant (the rejecting term is indel, not sub);
**burn-in MUST be 0** for the relaxation fit (the transient IS the signal —
`runRecovery` currently discards exactly it; take g_∞ from truth-init's burned
trace); do NOT use `pAlignColumn` (monotone-increasing set-membership = useless as a
recovery clock) — use windowed SP-score of the current MSA vs truth; enforce ≥3
truths for HEADLINE conditions, not just Phase A.
