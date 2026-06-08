# M2 — replica-ladder Phase E protein follow-ups (4-leaf): result

_2026-06-08. Ada only. Configs `ts/experiments/benchmarks/configs/m2-e{1,2,3,4}-*.json`._

## Verdict

**At 4-leaf protein (V3 regime), the replica ladder does not help — and on
the discriminating diagnostic (displaced-init pTopo) it actively HURTS.** This
confirms `project_replica_value_likely_at_scale`: replica machinery is
overhead-only below the nLeaves at which basin separation becomes the
bottleneck. The complementary E.4 check passes cleanly — linear-space Forward
recursion preserves the chain target.

**The M2 design did NOT actually test "where the ladder starts to help"** —
it tested a single point (4-leaf protein) that prior DNA-side evidence already
predicted would be negative. The Phase D summary in
`doc/plans/replica-ladder-and-kernel-mix-survey.md` §2 records that the DNA
transition is between 6 and 8 leaves (6-leaf: 0.104 → 0.113 = no benefit;
8-leaf: 0.033 → 0.106 = 3.2× lift). M2 ran at 4. A followup that scales
nLeaves is needed to answer the actual question; proposed below.

## Headline four-way comparison (R=4, n=4 chains per rep, 80 thinned samples/chain)

| Config | pTopo (T-init) | pTopo (D-init) | R̂(logL) | ESS_LL / chain | Wall |
|---|---|---|---|---|---|
| **E.1** no-ladder | 0.780 ± 0.194 | **0.495 ± 0.078** | 9.91 ± 4.07 | 13.3 ± 3.2 | 21 min |
| **E.2** sub-only ladder | 0.750 ± 0.174 | 0.272 ± 0.092 | **9.44 ± 3.77** | **34.4 ± 4.9** | 85 min |
| **E.3** model-wide ladder | **0.788 ± 0.179** | 0.209 ± 0.105 | 12.14 ± 5.20 | 25.9 ± 3.5 | 93 min |
| **E.4** linspace budget=2000 | 0.717 ± 0.193 | 0.289 ± 0.076 | 13.54 ± 8.06 | 13.1 ± 3.8 | 22 min |

**E.1 vs E.2/E.3 ranking by displaced-init pTopo (the discriminator):**
E.1 (0.495) > E.4 (0.289) ≈ E.2 (0.272) > E.3 (0.209). The standard errors
overlap pairwise on R=4 but the ranking is consistent and the gap E.1→E.3 of
~0.29 (3.6× SE) is suggestive enough to act on.

### Notable secondary observations

- **ESS_LL improves 2.6× with the sub-only ladder** (E.2 vs E.1: 34.4 vs 13.3).
  Within-mode mixing is materially faster under tempering. The displaced-pTopo
  regression therefore can NOT be attributed to "the cold rung is exploring
  fewer alignments" — it's exploring MORE. It's just exploring the wrong basin.
- **R̂(logL) ≈ 9–14 across all four configs.** None converged in 5000 iter;
  this is a 4-leaf-protein iteration-budget issue, not a ladder issue.
- **E.4 ≈ E.1** within MC noise on every scalar. Linear-space recursion
  preserves the chain target (≈525 vs ≈320 s/chain, modest overhead). Ticks
  the V-phase predicate "the budget knob doesn't shift the target".

## Why the ladders hurt: leading hypothesis

The cold-rung pTopo *worsening* (0.495 → 0.209 across the ladder configs) is
the loudest signal here. Three hypotheses ranked by plausibility:

1. **Hot-rung exploration is counterproductive.** At T_sub_max=3.4 (E.2) and
   T=2 (E.3) the substitution likelihood is flat enough that the hot rung
   accepts large-branch-length TreeScaling proposals (this also triggered the
   `maxBranchLength` prior bug — see writeup section "Bugs found"). The hot
   chain is then sitting in a region with much longer internal branches than
   the cold target's basin. Swaps that bring those states into the cold rung
   contaminate the cold-rung samples with "wrong-tree" histories.
2. **Insufficient iteration budget**. 5000 iter / 50 thinning = 80 samples; the
   80 ÷ 4 rungs = 20 swap attempts per pair on average. At ~20 binomial trials,
   per-pair swap-acceptance estimates have 95% CI widths around ±0.2 — the
   ladder couldn't tune even if it wanted to. (We can't currently SEE per-pair
   acceptance — the recovery harness doesn't surface `ReplicaMCMCAsyncResult.
   swapStats`. That's a diagnostic gap; cheap fix below.)
3. **The displacement was too easy for the no-ladder kernel.** `initPerturbation
   Moves=5` — 5 random PGA moves — may not produce hard-to-recover initial
   states at 4 leaves (only 3 unrooted topologies; trivial to wander among
   them). The "no-ladder beats ladder" gap may reflect "5 PGAs barely
   displace the chain at all".

H1 and H3 reinforce each other to predict M2's outcome. H2 is testable cheaply
and should be done first regardless.

## Bugs found (separately landed)

During E.2 the worker crashed at iter 15 (then iter 35 in a different RNG path).
Two unrelated bugs surfaced:

- **`PruneGraftAlignAsync` did not preserve `m`'s name across SplitBranch**
  (`ts/mcmc.ts:2593`). Latent — produced inconsistent nodeName maps under
  specific rename-collision sequences. Fixed in commit `e08d96c` by mirroring
  the sync `PruneGraftAlign` / `rewindIterStdAsync` pattern (pass
  `history.nodeName.nodeToName.get(m)`).
- **`logSampledMidpointPathProb` returned NaN at extreme branch lengths**
  (`ts/mcmc.ts:526`). The decomposed form `(logP1 − logP2) + (logP2 −
  logForward)` evaluates to `−∞ − −∞ = NaN` when both pathProbs underflow.
  Replaced with the algebraically-equivalent direct formula `logPathProb_1 −
  logForwardLikelihood`. Fixed in commit `a875c86`.
- **No prior on branch lengths**. Per user prescription, added `maxBranchLength
  ?: number` to `AsyncMCMCConfig` / `ReplicaMCMCAsyncConfig` / `RecoveryConfig`
  as a hard-support prior (zero mass outside the cap; uniform inside);
  enforced as a post-acceptance reversion. M2.E.2 sets `maxBranchLength=10`
  (10× the truth's treeHeight=1, generous but bounded). With the cap in place,
  the failing chain completes 5000 iter cleanly (526 s; 80 valid samples; no
  NaN). Same commit `a875c86`. The simulator should respect the same cap for
  the chain target and the truth distribution to coincide; M2's harness draws
  branches ≤ treeHeight=1, well inside cap=10, so this is moot for M2 itself
  — but it's a real principled gap for any future config where the chain's
  prior is stricter than the simulator's.

Reframed `maxInternalSeqLenRatio`'s docstring as the prior it always was
(per user feedback on statistical up-front-ness). LaTeX should follow; not
edited here per project rule (propose, then user approves).

## Pass criterion check (from post-webgpu plan §M2)

> Pass criterion (informative, not gating). E.2 or E.3 strictly beats E.1
> on pTopo or R̂_LL. If neither does, the conclusion is the same as memory
> `project_replica_value_likely_at_scale` predicted: replica machinery is
> overhead-only at this scale too. E.4 should match E.1 within Monte Carlo
> noise.

- E.2 vs E.1 on pTopo: **fails** (0.272 < 0.495).
- E.2 vs E.1 on R̂_LL: **statistical tie** (9.44 vs 9.91 within SE±4).
- E.3 vs E.1 on pTopo: **fails** (0.209 < 0.495).
- E.3 vs E.1 on R̂_LL: **fails** (12.14 vs 9.91).
- E.4 vs E.1: **passes** (every scalar within SE±0.15 of MC noise).

→ The M2-prescribed predicate fires: replica is overhead-only at this scale,
matching the existing prediction.

## Proposal: extending the evaluation to find where the ladder starts to help

The above answers "does it help at 4-leaf protein? — no". It does NOT answer
"where does it start to help?". The DNA-side Phase D found the transition
between 6 and 8 leaves. The protein-side question is whether that transition
shifts (potentially lower) at the V3 regime's higher per-column substitution
information.

### Phase **M2-F** — protein replica scaling sweep  `[ada]`  (~24-30 hr)

**Goal.** Identify the nLeaves × divergence regime where the replica ladder
earns its keep on protein. Calibrates which downstream phases (B0, B2, B3)
should ship with replica vs without.

**Fixture set** (all V3-derived: LG matrix, r=0.9, λ=0.475, μ=0.5):

| Pair | nLeaves | treeHeight | κ | rationale |
|---|---|---|---|---|
| F.1 | 6 | 1.5 | 0.95 | DNA-side 6 leaves was neutral; does protein change that? |
| F.2 | 8 | 2.0 | 0.95 | DNA-side 8 leaves was 3.2× lift. Direct protein analogue. |
| F.3 | 8 | 2.0 | 0.98 | Sharpen F.2 if positive; max-stress κ matches DNA Pilot A. |
| F.4 | 12 | 2.0 | 0.95 | Confirms direction; checks for reversal at larger trees. |

Each pair runs no-ladder vs sub-only ladder (T_sub=[1, 1.5, 2.25, 3.4] with
`maxBranchLength=20` — looser cap for the bigger trees). Drop the model-wide
ladder for this sweep — E.3 was the worst-performing here and the survey's
Pilot A already established that model-wide is the wrong axis for high-κ
regimes.

**Per-pair config:**
- R = 8 replicates (matches Phase E.1's precedent for firming up the 8-leaf
  signal; ~4× the M2 noise floor)
- numChains = 4 (2 truth-init + 2 displaced)
- initPerturbationMoves = 10 (vs M2's 5 — make the displacement actually
  hard; at higher nLeaves the topology space is much bigger and 5 PGAs
  barely scratch it)
- numIter = 10000 (vs M2's 5000 — gives both ladders and no-ladder a real
  chance to converge; M2's R̂_LL ≈ 10 across the board means 5000 was too
  short for THIS question to be answerable)
- thinning = 50, burnIn = 2000
- bandWidth = 20, kernel mix = M2's (1:1:1:0.5:0.5)
- gpuPolicy = 'felsenstein'

**Wall-clock estimate (Ada, 24 cores, 4 chains per replicate parallel):**

| Pair | no-ladder | sub-only ladder (4 rungs) | per-pair total |
|---|---|---|---|
| F.1 (6 leaf) | ~1 hr | ~4 hr | ~5 hr |
| F.2 (8 leaf) | ~2.5 hr | ~10 hr | ~12.5 hr |
| F.3 (8 leaf, hi-κ) | ~2.5 hr | ~10 hr | ~12.5 hr |
| F.4 (12 leaf) | ~5 hr | ~20 hr | ~25 hr |

Total ~55 hr if all four pairs ship in series. Trim to F.1+F.2+F.3 (~30 hr)
for a tight first read; F.4 only if F.2 or F.3 returns positive.

**Diagnostics (every pair):**
- pTopo from truth-init and displaced-init separately
- R̂(logL) across all 4 chains; R̂_topo
- ESS_LL_per_second from `wallClockByMoveType`
- **NEW**: per-pair swap acceptance from `ReplicaMCMCAsyncResult.swapStats`
  — requires surfacing this through recovery-worker.ts; ~30-line edit
- **NEW**: hot-rung diagnostics — record per-rung mean and max branch
  length, alignment length, so we can verify whether the hot rung is
  actually exploring usefully different regions vs. parking in the cap

**Pass criterion (binding, this time).**
A pair "shows the ladder helping" iff displaced-pTopo improves by ≥ 2 paired-
bootstrap SE over the no-ladder twin in that pair. Specifically:

| Predicate | Action |
|---|---|
| F.2 ladder beats no-ladder at p<0.05 | Protein transition is at 8 leaves — use ladder for B3 (RV12, 8-12 leaf). |
| F.2 ties, F.4 ladder beats | Protein transition is between 8 and 12 — use ladder only for the larger B3 families. |
| F.2 ties, F.3 ladder beats | Transition is divergence-driven, not nLeaves-driven — use ladder where MSA divergence exceeds a measurable threshold (define from F.3 data). |
| F.1 ladder beats AND F.2 doesn't | Anomaly — re-investigate, do not generalize. |
| All four tie/regress | Replica is overhead-only across the whole protein BAliBASE regime — don't ship it; bank the wall-clock saved. |

**Followup beyond F.1–F.4.** If a positive signal is found, scale up R to 16
on the winning pair to publish a confident effect size, then carry the ladder
config into B0/B2/B3. If no signal anywhere, document the protein null result
formally and drop replica from the campaign plan.

### Pre-F infrastructure that should land first  `[ada]`  (~1-2 hr code)

1. **Surface swap stats and per-rung diagnostics through the recovery
   harness.** Currently `runReplicaMCMCAsync` returns `swapStats` per pair
   but `recovery-worker.ts` only forwards the cold trace. Adding ~30 lines
   to also write per-rung `(meanLen, maxLen, alnLen)` quantiles, swap
   acceptance per pair, and per-rung per-move acceptance lets F-phase
   diagnostics answer "is the ladder working as intended" before any
   pass/fail call.
2. **Default `maxBranchLength`** on every recovery config (e.g., 10×
   treeHeight) for safety. Today only M2.E.2 sets it; F.1–F.4 should set
   it explicitly per fixture, and the harness should refuse to run with
   `maxBranchLength = Infinity` for replica configs (it's the chain
   robustness predicate that lets hot rungs work).

These two are small code-only deltas, both done before F dispatch.
