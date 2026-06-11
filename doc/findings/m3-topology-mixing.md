# M3 — topology-mixing failure at 12 leaves (root cause)

_2026-06-08 · Lambda · follow-up to the M3 Stage-3 result (pTopoD=0 at 12 leaves)._

> ### ⚠ CORRECTION (2026-06-08, later) — the "needs replica exchange / hard open
> ### problem" conclusion below was WRONG.
> The acceptance-collapse **diagnosis** is correct, but the **fix is simple: add
> NNI moves** (local nearest-neighbour topology changes with localized
> realignment — BAli-Phy's primary mechanism). M3 never used NNI because
> its move mix simply never SET `nniAlign`/`nni` (they default to 0) —
> `MCMCMoveWeights` has had those fields all along and the async harness dispatches
> them, so the fix is trivial: set the weights, no code change. With NNI the displaced 12-leaf chain
> recovers the true topology (RF 16→0, concentration climbs with length) and the
> truth-init chain mixes around truth instead of freezing. Replica exchange is NOT
> needed (and the sub-only/model-wide ladders below don't help). See
> `doc/findings/m3-topology-mixing-plan.md` for the experiments. The replica
> material below is retained for the record.

## RESOLVED + SHIPPED (2026-06-11)

NNI is now **default-on in the production CLI** (`evolmoves mcmc`
`--weight-nnia`/`--weight-nni`, default 2) and fixed in the M3 screen baseline
(commit 73dda8b). The validated fix had never been wired into any default config —
which is exactly why every M3 screen, including the alignBranchFull "B" re-screen,
showed the pTopo collapse at scale.

**Combined-config validation** (`diag-topology-sweep prod` = B's alignBranchFull
alignment workhorse + NNI + SPR; displaced 12-leaf init RF=14, 5000 iter):
`nniAlign` accepts **13.3 % (106/797)** — the topology workhorse — vs the old
frozen SPR/SPRA (~2–4 %). **RF 14 → min 0** (reaches truth), frac@truth **0.050**,
frac@RF≤2 **0.219**, 51 distinct topologies. The production config recovers and
mixes topology at 12 leaves: alignBranchFull handles alignment, NNI handles
topology, together they mix. **#36 closed.**

## The symptom

M3 Stage 3 (top-3 finalists on the 12-leaf F-holdout) returned **displaced-init
pTopo = 0.000 for every setting** — chains started a few moves off the true
topology never recovered it in 5000 iterations. This is not a quiet caveat: it
means the sampler does no topology mixing at this scale.

## The diagnostic

`ts/experiments/benchmarks/m3/diag-topology-mixing.ts` runs the lean-mix kernel
on the 12-leaf F-holdout instance (seedBase 20260611, mean leaf L≈307) from a
truth init and a 5-PGA-displaced init, instrumenting `onProposal` for per-move
attempt/accept and topology-change counts, and computing the RF-to-truth
trajectory, distinct topologies, and `topologyTraceESS`.

| move | truth-init accept | displaced-init accept |
|---|---|---|
| alignSubtree | **0 / 863 (0.000)** | 17 / 780 (0.022) |
| pruneGraftAlign (SPRA) | **0 / 820 (0.000)** | 17 / 842 (0.020) |
| pruneGraft (SPR) | 1 / 810 (0.001) | 6 / 837 (0.007) |
| treeScale | 317 / 1685 (0.188) | 309 / 1704 (0.181) |
| branchSlide | 262 / 822 (0.319) | 265 / 837 (0.317) |

- **Topology-attempt fraction: 0.33** (PGA+PG), confirming the analytic 1.0/3.0.
- **Truth-init:** exactly **1** accepted topology change in 5000 iter; RF-to-truth
  stays 0; only branch-length moves are ever accepted. The chain is **frozen** at
  the global optimum — every alignment/topology proposal is downhill and rejected.
- **Displaced-init:** descends RF 16→10 in the first ~1000 iter, then **stalls at
  RF≈11** (trajectory `16 16 10 13 11 11 11 11 11 11`); 23 accepted topology
  changes, 6 distinct topologies visited, but **never reaches truth** (fraction at
  truth = 0). It is trapped in a **local** topology/alignment optimum — escaping
  needs an uphill move, which the sharp posterior rejects.

## Root cause

At 12 leaves × L≈307 protein the posterior is **sharp**: the substitution signal
(307 residues × 12 taxa) makes the true alignment/topology preferred by hundreds
of nats over neighbours. The bold proposals — a whole-subtree realignment
(AlignSubtree) or a prune-and-regraft (SPR/SPRA) — jump to regions that far worse,
so single-cold-chain acceptance collapses to ~0. The chain mixes **branch lengths
only**. This is the classic sharp-posterior / multimodal acceptance collapse, and
single-chain MCMC cannot cross the barriers.

## What this means for the M3 result

The M3 figure of merit (ESS_LL/sec) is dominated by what actually moves. At 12
leaves that is **only the branch lengths** — the alignment and topology are
frozen regardless of the move weights. So the M3 "lean mix wins" conclusion, at
scale, really means *"don't spend iterations on moves that are never accepted
anyway."* The per-step-efficiency tuning is valid and still the right default,
but it neither causes nor cures the topology-mixing barrier; it partly **masked**
it (ESS_LL/sec looked fine because branch-length mixing is healthy).

## Recommendation — replica exchange (parallel tempering)

The remedy is unambiguous and the codebase already supports it
(`RecoveryConfig.temperatures` / `swapInterval`, `runReplicaMCMCAsync`): run a
temperature ladder so hot rungs see a **flattened** likelihood, accept the bold
SPR/realign moves, cross the barriers, and propagate the mixing to the cold chain
via swaps. A **substitution-only** ladder (temper `T_sub`, hold `T_indel=1`) is
the right first cut — the sharp signal that rejects the moves is the substitution
likelihood, and sub-only tempering avoids the model-wide indel-length runaway
(see Ada's M2.E.2). `maxBranchLength` caps the hot rungs.

### Empirical test — substitution-only ladder is NOT sufficient

`diag-topology-replica.ts`, sub-only ladder `T_sub=[1,2,4,8,16,32]`, `T_indel=1`,
swapInterval 50, on the same displaced 12-leaf instance (parallel rungs):

| rung | T_sub | alignSubtree | SPRA | SPR | treeScale |
|---|---|---|---|---|---|
| 0 (cold) | 1  | 0.008 | 0.010 | 0.000 | 0.186 |
| 5 (hot)  | 32 | 0.000 | 0.000 | 0.002 | 0.343 |

**Tempering the substitution likelihood did NOT restore the bold-move acceptance
— it slightly lowered it** (only `treeScale`, a branch-length move, rose with T).
The cold chain improved (RF-to-truth 11→6, closer than the single-chain baseline)
but **still never reached truth** (fraction 0.000); swap acceptance was only
1–6% (ladder too sparse).

**Diagnosis:** the bold moves are NOT rejected by the substitution term. The
likely mechanism: on a hot rung the (substitution-tempered) Forward proposes
*wilder* alignments, which the *untempered* indel/alignment likelihood then
rejects even harder. So the rejecting term is the **indel/alignment likelihood
(and/or the proposal mismatch)**, not substitution.

### Empirical test 2 — model-wide tempering re-creates the length runaway

Same `[1,2,4,8,16,32]` ladder but with `T_indel` tempered too (+ a hard
`maxInternalSeqLenRatio=3` cap). Result: **impractical at this T_max.** Tempering
the indel surface to T=32 makes the hot rung immediately balloon its internal
sequences to the cap (~920 residues for this L≈307 truth), where each Forward DP
crawls (~1.2 s/iter, ~10× the cold rate); the parallel rungs barrier-wait on it at
every swap. Killed after 98 min without completing. So model-wide tempering
**re-creates the very indel-length runaway sub-only was meant to avoid** — making
it practical needs a much lower `T_max` and a tight length cap, a delicate
co-tuning rather than a drop-in.

### Implication for the recommendation

"Add replica exchange" is too glib — **neither configuration tested is a working
drop-in:**
1. **Sub-only** tempering doesn't raise the bold-move acceptance (wrong term
   tempered) — only modest cold-chain improvement (RF 11→6, no recovery).
2. **Model-wide** tempering at T=32 triggers the length runaway and is
   impractical; a low-`T_max` + tight-cap version might work but is delicate.
3. A **denser ladder** is needed regardless (×2 spacing gave 1–6% swap
   acceptance; want ~20–40%).
4. **Proposal redesign** is the likely real fix — the bold whole-subtree moves
   (AlignSubtree, SPRA) are fundamentally low-acceptance at 12-leaf scale;
   more-local / guided variants (NNI, single-branch realignment, guided SPR
   toward high-likelihood regrafts) would raise acceptance *directly*, which
   tempering can only do indirectly and (as shown) fragilely.

**Bottom line:** restoring topology/alignment mixing at 12+ leaves is a
non-trivial open problem here — not a config knob. Keep the M3 lean mix (the right
per-step-efficiency default); the mixing fix (carefully co-tuned tempering and/or
new proposals) is the orthogonal, harder half of scaling and warrants its own
Phase-B work item. The M3 figure of merit (ESS_LL/sec) cannot see this barrier
because the alignment/topology weren't moving at scale regardless.

## Batch 8 (2026-06-09) — the bottleneck is pinned: alignment moves accept ~0% because every proposal is worse

New diagnostics (`diag-recover-trajectory.ts` with SEPARATE topo/align/sub clocks
+ burn-in 0; `diag-as-reject-decompose.ts`; `diag-gap-decompose.ts`). This
confirms and QUANTIFIES the Batch-6/7 hypothesis (point 4).

**(a) Per-move acceptance on the 30-min D=1 chains (consistent across 4 chains):**

| move | accept | | move | accept |
|---|---|---|---|---|
| alignSubtree | **0 / 777** | | nni (no realign) | 56 / 3119 (1.8%) |
| pruneGraftAlign | **0 / 785** | | treeScale | 300 / 1520 (20%) |
| nniAlign | **1 / 3108** | | branchSlide | 243 / 786 (31%) |

EVERY alignment-changing move (AlignSubtree, PGA, NNIAlign) accepts ~0%; only
branch-length moves and alignment-free NNI accept. ⇒ the leaf alignment is FROZEN
because nothing that resamples it is ever accepted. The dSub gain that does happen
(D=1: −734 → ~−549 over 30 min) is **branch-length re-fitting of the fixed bad
alignment** (TS/BS), not alignment repair; the residual ~550 nats is mis-paired
residues no accepted move can touch. `alnDist`-to-truth stays ~0.13 (frozen).

**(b) WHY ~0%: every proposal is worse** (`diag-as-reject-decompose`, 250 AlignSubtree
proposals from the D=1 stuck state; logHR split into Target = logL(h')−logL(h),
Q_rewind, Q_paths):

| band | accept | Target mean / median / **BEST** | frac(Target>0) | frac(proposed dSub better) |
|---|---|---|---|---|
| 24 | 0 / 63 | −755 / −679 / **−334** | 0.000 | 0.000 (best subGain −196) |
| ∞ (full) | 0 / 65 | −729 / −692 / **−205** | 0.000 | 0.000 (best subGain −89) |

Not ONE of 128 proposals (both bands) improved the likelihood OR the substitution
term. The single least-bad proposal is still 205–334 nats worse. So it is NOT a
proposal-density (Q) artifact — **the proposal distribution itself only generates
worse alignments.** Full band barely helps (best −205 vs −334) ⇒ envelope width is
not the trap.

**(c) No tuning lever un-sticks it** (D=1 lever screen, same start): full band,
bigger subtrees (subExp 0.7), and heavy alignSubtree weight (6) all leave `alnDist`
frozen (~0.13–0.15) exactly like baseline; full band even drifts topology worse
(RF 4→8). ⇒ the limitation is the MOVE, not its tuning. Final AlignSubtree
acceptance over the full 30-min runs is **exactly zero** under every lever:
bigsub **0/664**, full-band **0/723** (with `forward gpu:7110` — the GPU full-Forward
genuinely engaged, so this is a real full-envelope resample, still 0%), and
alignSubtree-weight-6 **0/5404** (5404 proposals, zero accepted). Airtight.

**Mechanism.** At 307-residue protein length the alignment-conditional is
HIGH-ENTROPY, and AlignSubtree/PGA/NNIAlign resample the ENTIRE subtree (= whole
pairwise) alignment in one shot. A fresh draw from a high-entropy conditional is a
*typical* sample, which essentially never beats the current branch-length-optimized
alignment → Target ≪ 0 → reject. The move is CORRECT (H-R validated by
`_stat_alignsubtree_mh_vs_exact`; on short fixtures the conditional is low-entropy
and it mixes) but **too global to be efficient at protein length**. This is the
classic reason naive whole-alignment resampling fails to mix.

**Implied fix (to be confirmed against the BAli-Phy kernel review):** the missing
capability is a **LOCAL / windowed alignment move** — resample a small contiguous
block of columns (low entropy ⇒ high acceptance ⇒ incremental repair), not the
whole subtree alignment — and/or **marginalize the alignment** inside the topology
move so it doesn't condition on one fixed bad alignment (BAli-Phy's mechanism). A
BAli-Phy MCMC-kernel guide is being written (`baliphy-mcmc-kernel-guide.md`) to
pin down exactly which moves it uses and rank the highest-leverage one to add here.
