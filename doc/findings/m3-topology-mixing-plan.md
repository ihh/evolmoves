# Achieving topology+alignment mixing at 12 leaves — systematic plan

_2026-06-08 · Lambda · overnight investigation. Joint tree+alignment sampling
DOES mix (BAli-Phy/Redelings–Suchard proves it); the task is to find the regime._

## What we know failed (and why the earlier attempts were bad)

- **Lean mix, single cold chain:** acceptance of every bold move collapses
  (AlignSubtree 0/863, SPRA 0/820, SPR 1/810 at truth-init). Displaced chain
  traps at RF≈11.
- **Sub-only ladder T_sub=[1..32]:** badly chosen — T=32 is absurd (campaign norm
  is ~2), ×2 spacing gave 1–6% swaps. Didn't help.
- **Model-wide T=[1..32]:** length runaway (hot rung → 920-residue seqs, crawls).

## What was MISSED (the real levers)

1. **NNI is implemented but was NEVER used.** `nni`/`nniAlign` move types exist in
   the async runner (`nniOnly` = prune-graft restricted to nearest-neighbour
   regrafts = a LOCAL topology move, à la BAli-Phy). `RecoveryConfig.moveWeights`
   has had optional `nniAlign`/`nni` fields all along and the async harness
   dispatches them — the M3 screen just never SET them, so every run had nni
   weight 0. (Fix = set the weights; no code change.)
   **This is the single most likely fix.**
2. **Single-branch realignment** = AlignSubtree with `subtreeExpansionProb=0`
   (SampleSubtree starts from one branch, expands only with prob p). Never
   isolated at subExp=0.
3. **Mild, dense tempering** never tried (T up to ~2, ×1.25 spacing → ~25% swaps).
4. **Rejection decomposition** never measured — AlignSubtree's logHR exposes
   `logProposalRatio` vs `logTarget(History/Prime)`; we never measured WHETHER the
   0% acceptance is a likelihood gap or a proposal/target mismatch, nor HOW MANY
   nats. (Hundreds was an assumption.)

## Experiment matrix (metric: RF-to-truth recovery from a 5-PGA-displaced 12-leaf
## init, + per-move acceptance + distinct topologies)

Harness `diag-topology-sweep.ts` (parameterized, parallelizable — these are
mixing diagnostics, not timing, so many run concurrently on the 20-core box).

| # | name | lever |
|---|---|---|
| 0 | baseline | lean mix, reproduce the failure |
| 1 | nni | lean + heavy nni/nniAlign (local topology) |
| 2 | nniInstead | nni/nniAlign replace SPR (PGA/PG=0) |
| 3 | singleBranch | subExp=0, heavy AlignSubtree (pure local realign) |
| 4 | mildSubTemper | dense sub ladder [1,1.25,1.5,1.75,2] |
| 5 | mildModelwide | dense model-wide ladder + tight len cap |
| 6 | nniTemper | nni + dense sub ladder |
| D | decompose | instrument logHR components of rejected AlignSubtree/SPRA |

## Pass criterion

Displaced 12-leaf chain reaches RF-to-truth 0 (or near) and spends a non-trivial
fraction of post-burn-in samples at/near truth — i.e. genuine topology recovery,
not a stall. Then identify the minimal mix that achieves it and recommend it for
Phase B.

## Method note

Iterate: run a batch in parallel → read results → form the next batch from what
moved the needle. Write every batch's numbers into this file. Do NOT stop at the
first negative; the space (NNI weight, subExp, ladder density/height, indel
tempering, proposal locality) is large and BAli-Phy is the existence proof.

## Batch 1 results — NNI IS THE FIX (5000 iter, displaced init RF=16)

| exp | RF min | mean | final | frac@truth | frac@RF≤2 | distinct topos | notes |
|---|---|---|---|---|---|---|---|
| baseline (lean) | 4 | 6.8 | 4 | 0.000 | 0.000 | 8 | stalls, never reaches truth |
| **nni** (lean + nni/nniAlign=2) | **0** | 4.8 | 2 | **0.019** | **0.294** | 29 | **reaches truth, mixes near it** |
| nniInstead (NNI, no SPR) | 3 | 5.7 | 7 | 0.000 | 0.000 | 20 | close but no truth — SPR helps |
| singleBranch (subExp=0) | 8 | 10.3 | 8 | 0.000 | 0.000 | 6 | worst |

- **Adding NNI recovers the true topology** (min RF 0; 29% of samples within RF≤2)
  where the M3 lean mix stalls. NNI = local topology move with localized
  realignment (BAli-Phy's mechanism). `nniAlign` accept 3.9%, `nni` 1.4%.
- **NNI + SPR > NNI alone** (`nni` beat `nniInstead`): local refinement + occasional
  bold jumps complement each other.
- **AlignSubtree is BROKEN for mixing:** even single-branch (subExp=0) it accepts
  0/2638 (exactly 0%). Not Gibbs behaviour — a proposal/target defect. Alignment
  still mixes via NNIA's localized realignment, but the dedicated AlignSubtree
  realign move contributes nothing. → separate decomposition task.

Conclusion so far: **the M3 "lean mix" should include NNI.** The earlier
"topology mixing fails / replica exchange needed" conclusion was WRONG — it failed
because NNI weights were never SET (the fields exist; the screen omitted them),
not because joint mixing is infeasible.

## Batch 2+3 — NNI weight optimum + convergence is slow

- **Weight optimum ≈ 2** (frac@RF≤2 at 5k: w1=0, w2=0.294, w3=0.10, w4=0, w6=0.12).
  Too low ⇒ doesn't reach truth; too high ⇒ over-explores, won't concentrate.
- **Tempering on top of NNI: no benefit** (nniTemper frac@RF≤2 0.156 < nni 0.294;
  swaps still 2-5%). NNI is the fix, not tempering.
- **NNI un-freezes truth-init:** baseline truth-init visits 2 topologies (glued);
  nniTruth visits 11–25 and returns to near-truth ~53% — healthy exploration.
- **But convergence is SLOW.** displaced @30k frac@truth 0.023 / frac@RF≤2 0.239
  vs truth-init @30k 0.160 / 0.530 — the two chains have NOT met; displaced trace
  non-monotone (0.077@15k → 0.023@30k). NNI gives qualitative mixing (un-frozen,
  reaches truth both directions) but the topology autocorrelation at 12-leaf
  L≈307 is long. A normal efficiency matter, NOT infeasibility.
- **AlignSubtree is low/zero acceptance** (0% at optimum & single-branch; 2-3%
  displaced multi-branch) — separate defect; alignment mixes via NNIA instead.

Next: convergence test (displaced + truth-init @60k — do they meet?); classify
AlignSubtree 0% (structural bug vs scale); consider faster topology mixing.

## Batch 4+5 — convergence is an ALIGNMENT-recovery problem, not a DB bug

Convergence test (nni, displaced vs truth-init): the chains do NOT meet — displaced
frac@truth DECREASES with length (0.077@15k → 0.005@60k) while truth-init is stable
at 0.16. Looked like a bias. The logL check settles it:
- truth(init) logL = -3219.2; NO sample (either chain) beats it ⇒ **truth IS the
  posterior mode** (frac logL>truth = 0).
- The displaced chain, EVEN at the truth topology (RF=0), sits at logL ≈ -4008 —
  ~790 nats below truth. Same topology, BAD alignment.
⇒ NNI recovers the TOPOLOGY but the ALIGNMENT stays stuck near the bad
displaced start. The chains disagree because the displaced chain is trapped at a
bad ALIGNMENT, NOT because of any detailed-balance bias (nothing prefers worse
states). Realistic (good-alignment / truth-init) use mixes fine; it's RECOVERY of
a badly-displaced alignment that fails. Bottleneck = AlignSubtree's low acceptance
(0% optimal, ~2.5% sub-optimal) + possibly the harsh force-accepted-PGA
displacement creating a pathologically bad alignment. Batch 5: does heavier/bigger
realignment climb the 790-nat gap?

## Batch 6+7 + agreement test — what's settled, what's still open

**Setup correction:** the fixture is ONE 12-leaf truth (seed 20260611) with rootLen
308 ⇒ leaf L≈307 — a ~1.8× HIGH tail draw; the param mean (λ=0.475,μ=0.5,r=0.9) is
E[len]=λ/(μ−λ)·1/(1−r)=19·10=**190** (50-truth sample mean 165). Short branches
(treeHeight 1.0 / 22 br ≈ 0.045) ⇒ similar sequences, weak topology signal (truth
posterior ≈14%), easy true alignment.

**SETTLED (good):**
- Two independent good-start (truth-init) chains AGREE: frac@truth 0.142 vs 0.133,
  logL −3225.7 vs −3227.6, exploring 22/31 topologies ⇒ **the joint sampler mixes
  correctly & reproducibly from a reasonable start** (logL ≈ truth−6, frac>truth=0).
- NNI fixes topology mixing (weight ≈2).

**Levers RULED OUT for the displaced-recovery failure:**
- bandWidth (24/64/128/full all plateau ~−4000; topology recovers, alignment
  doesn't, independent of band).
- replica tempering (sub-only & model-wide, hot & mild — none help).
- realignment weight / subtree size (alignHeavy, bigSub — no climb).
- detailed-balance bias (truth IS the mode; NO sample beats it).

**STILL OPEN (the displaced-alignment-recovery trap):** even a 2-PGA displaced
start leaves the alignment 600–800 nats below truth and the chain can't undo the
spurious gaps. Single-chain diagnostics are too NOISY for the fine levers
(displacement severity inconclusive). Needs multi-chain/replicate rigor + the
untested levers: re-aligned start (isolate bad-alignment-as-trap), mild indel-only
tempering (T_indel≈1.2–1.5), AlignSubtree H-R correctness (the documented
investigation), simulated annealing, and a harder/longer-branch regime.
