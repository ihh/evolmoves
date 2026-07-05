# Neural attachment-residual — first go/no-go measurement (2026-07-03)

**Harness:** `ts/experiments/nn-measure.ts` (P3). **Verdict: NO-GO for the minimal baseline** — the
trained linear residual *reduces* topology mixing by ~75%. But the failure is diagnostic, not a bug: it
pins the problem to **reward misalignment**, not regularization, and points at a concrete fix.

## Setup
Oracle mode, DNA, 6 leaves, `λ=0.03 μ=0.035 r=0.5`, displace 15, train 6000 iters → 1913 reattach rows /
2000 samples, A/B 6000 iters × 2 paired-seed replicates, `gpuPolicy:'neither'`, `EVOLMOVES_DISABLE_WGSL=1`.
BASE = likelihood-weighted attachment; TRAINED = BASE + `makeLinearResidualScorer(w)`.

## Runs (all NO-GO; verdict metric = topology-ESS/second)

| training | ‖w‖∞ | BASE topo-ESS | TRAINED topo-ESS | BASE align-ESS | TRAINED align-ESS | topoESS/s Δ |
|---|---|---|---|---|---|---|
| 200 ep, no L2 | 2842 | 206.3 | 49.2 | 123 | 129 | **−77%** |
| 15 ep, no L2  |  206 | 206.3 | 42.5 | 123 | 149 | **−80%** |
| 200 ep, l2=5  |   57 | 206.3 | 55.8 | 123 | 154 | **−74%** |

## Findings

> **Caveat (added later):** §2–§3 below describe the EQUAL-reward runs and an early "reward is
> alignment-dominated" hypothesis. That hypothesis was **REFUTED** — a topology-ONLY reward (`[1,0,0]`) still
> collapsed (UPDATE), and the align-ESS rise is a *symptom* of frozen topology, not the reward rewarding
> alignment. The real root cause is the **biased off-policy trainer** + a **reward-attribution confound** (the
> residual controls only the reattach target but is credited with whole-trajectory displacement). Read UPDATE
> / UPDATE 2 for the corrected diagnosis; conceptual framing (3 separate problems + staging) is in the
> proposal plan's 2026-07-03 postscript.

1. **The collapse is ~constant (−74…−80%) across ‖w‖ ∈ [57, 2842] (a 50× range).** So it is NOT primarily
   over-peaking: shrinking the residual (fewer epochs, or L2) shrinks ‖w‖ 50× but does not lift the verdict.
   The *direction* the residual learns is what hurts, not its scale. (Regularization is still needed —
   unregularized REINFORCE on a softmax drives ‖w‖→∞ toward a deterministic policy — but it is secondary.)

2. **The residual TRADES topology mixing for alignment mixing.** Every trained run: topo-ESS 206→~50 (↓~75%)
   while align-ESS 123→~150 (↑~25%). The residual only touches the ATTACHMENT selection inside reattach
   (SPRA/PGA) moves — a TOPOLOGY move — yet it improves ALIGNMENT ESS and wrecks TOPOLOGY ESS.

3. **Leading mechanism — reward credit-assignment.** The training reward is the equal-weighted backward
   windowed-MSD (`nn-reward.computeWindowedMSD`, `[topo,branch,align]` z-scored equally), and a move is
   credited with the displacement in the window AFTER it. A reattach that makes a SMALL topology change is
   accepted more often and lets subsequent alignment moves mix → it gets credited with that (alignment)
   displacement; a BOLD topology jump is rejected more → credited with ~zero. So REINFORCE teaches the
   attachment residual to prefer HIGH-ACCEPTANCE, LOW-TOPOLOGY-CHANGE regrafts — the opposite of topology
   exploration. This is exactly the "reward is optimized, but it is the wrong measure-theoretic object"
   caution of the design §5 (and the δ-move / acceptance-collapse trap of §1), now observed.

## Recommended next steps (in order)

1. **Fix the reward for the attachment head.** The attachment selection is a topology move; reward it with
   TOPOLOGY displacement (RF²), not the equal-weighted composite dominated by alignment. Concretely: pass
   `weights:[1,0,0]` (or topology-heavy) to `computeWindowedMSD` for the attachment-residual reward — a
   one-line reward-design knob already in `nn-reward.ts`, currently unused by `trainFromData`. Re-run; expect
   the topo-for-align trade to shrink or reverse.
2. **Keep light regularization** (L2 + the design §E entropy bonus + grad clip) so the residual nudges rather
   than overrides — necessary but insufficient alone (shown above).
3. **Only then enrich features** (the deferred marginals / residue-Fitch / ∂ℓ∂t) and test a harder regime
   where topology mixing is genuinely the bottleneck. At 6 leaves the base likelihood policy already mixes
   topology well (BASE topo-ESS 206/2000) — little headroom for a residual to help even if perfectly aimed.

## UPDATE (later 2026-07-03) — the reward-misalignment hypothesis is REFUTED; the ROOT CAUSE is a biased off-policy trainer

The "fix the reward" step (#1 above) was tested and did NOT fix it, which redirected the diagnosis:

| training | ‖w‖∞ | learned `w` (nonzero) | TRAINED topo-ESS | topoESS/s Δ |
|---|---|---|---|---|
| topology reward `[1,0,0]`, l2=5 | 67 | **sSubst −67.3**, graphDist +31.5 | 48 | −77.5% |
| topology reward `[1,0,0]`, l2=5, **freeze `w₀`** | 18 | graphDist **+17.8** | 49 | −77.4% (align-ESS also 123→0) |

With the reward pinned to *exactly the deploy metric* (topology), it still collapses. And the learned `w`
gives the game away: unfrozen, it **inverts the sSubst likelihood anchor** (`w₀=−67` ⇒ effective coeff
`β+w₀≈−67`); frozen, it relocates the same "prefer bold moves" bias to `graphDist=+17.8` (distant regrafts).
Whatever feature can express "bold," the trainer grabs — and bold ⇒ low-acceptance ⇒ reject ⇒ freeze.

**Adversarial audit verdict** (`w7z0wik2x`, 4 agents; source-checked `nn-train.ts`):
- **The v1 trainer is BIASED-OFF-POLICY** — mechanically correct softmax score function, but it full-batch
  ascends over a FIXED dataset sampled ONCE under the base policy, for N epochs, with **no importance ratio
  `π_w/π_base` and no fresh sampling**. Unbiased only at `w=0` (epoch 1); for `w≠0` the bias is unbounded in
  ‖w‖. Its fixed point maximizes `Σᵢ Aᵢ·log π_w(chosenᵢ) − (l2/2)‖w‖²` — an advantage-weighted logistic
  **imitation of the base policy's own logged choices**, NOT `E_{π_w}[R]`.
- **The anchor-inversion / distant-bias are ARTIFACTS**, two independent proofs: (a) *acceptance* — `sSubst`
  is the local acceptance proxy; inverting it concentrates proposals on rejected configs, and the base-policy
  log has acceptance baked in and invariant to `w`, so the off-policy surrogate never pays the rejection cost
  these configs incur at deploy; (b) *empirical* — deploy `rfSq` went 8.10→~3 (DOWN), i.e. the objective the
  trainer climbs is anti-correlated with the deploy objective it purports to estimate.
- **"The residual doesn't help mixing" is PREMATURE.** The residual class contains base at `w=0`, so under any
  VALID optimizer starting at `w=0` it cannot be worse than base. We measured a broken *estimator*, not the
  residual/feature hypothesis. ("Hurts" is the off-policy artifact; "doesn't help" could survive only as a
  weaker, honest finding about the feature set — and only after the estimator is fixed.)

## Corrected next steps (ranked cheapest-correct-first)

1. **Confirm (cheap, no new code):** epoch sweep with reward pinned to topology — `--reward-weights 1,0,0
   --l2 0 --lr 0.02 --epochs {1,5,50,200}`. Hypothesis holds iff `E=1` deploy ≈ BASE and the collapse is
   monotone in epochs; refuted iff already collapsed at `E=1` (⇒ the residual/features/reward really are bad).
   Log `objectiveTrace[0]` vs `[-1]` to *see* the training objective climb while deploy falls.
2. **Cheapest correct estimator (~10 lines, train-only):** a **clipped importance weight** — scale each
   example's advantage by `min(exp(residualLogit_chosen − baseLogit_chosen), c≈10)` inside `trainReinforce`'s
   epoch loop (both terms already in scope). Restores unbiasedness in the action given the visited states;
   collapses to on-policy at `w=0`. If the anchor stops inverting under IS, off-policy staleness is proven
   causal and removable.
3. **Honest fix (moderate):** the on-policy re-log loop — `{train K epochs → deploy π_w → re-collect a
   trajectory UNDER π_w → retrain}` (the only way to also fix the off-policy STATE distribution; IS fixes the
   action, not the visited states). This is the design's "train → freeze → fresh chain, iterated."
4. **Best (the design's method) — RLOO + counterfactual credit:** replace the batch z-score baseline with the
   sibling leave-one-out baseline over `reattachMTM`'s K candidates, and the window-blanketed `perMoveRewards`
   with each candidate's OWN windowed displacement. **Requires a LOGGING change** (record the K−1 counterfactual
   per-sibling windowed rewards at sampling time — not reconstructable from the current chosen-only log).

## Meta
The harness did its job: it produced a clear, mechanistic go/no-go AND, when the numbers didn't add up (the
learned inversion + deploy-`rfSq`-DOWN), it drove a correct root-cause diagnosis. The log→train→deploy→measure
loop is validated; the v1 OFFLINE trainer is the flagged shortcut, now shown invalid. Reproduce:
`EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/nn-measure.ts --mode oracle --leaves 6 --reps 2 --train-iters 6000 --ab-iters 6000 --displace 15 --seed 3000 --reward-weights 1,0,0 [--l2 5] [--freeze-anchor] [--epochs N]`.

## UPDATE 2 — fix #2 (clipped importance weight) does NOT fix it; the confound is the reward, not just off-policy

Implemented the action-level off-policy correction (`TrainOpts.importanceClip`; `nn-measure --is-clip`):
each logged action's advantage is scaled by `min(π_w(chosen)/π_base(chosen), c)`. Same fixture, topology
reward, `l2=0`, `--is-clip 10`:

```
w = { sSubst: -3.6, candidateBranchLen: +32.3, graphDist: +13.1 }  ‖w‖∞=32   (anchor no longer inverts!)
TRAINED topoESS/s 0.276 vs BASE 1.581  →  -82.5% ⇒ still NO-GO
align-ESS: BASE 123 → TRAINED 848   ← the tell
```

- **IS did correct the action-level bias** (`w₀` fell from −67 to −3.6 — the anchor stopped inverting), but
  the trainer relocated the same "prefer bold moves" bias to `candidateBranchLen=+32`, and it **still
  collapsed**. So off-policy action bias was real but NOT the whole story.
- **align-ESS exploding 123→848 while topo-ESS craters is the smoking gun.** The trained residual makes
  reattach proposals bold enough to reject ⇒ topology freezes ⇒ the chain becomes a near alignment-only
  sampler on ONE tree (alignment then mixes great). The residual optimizes a signal — windowed-MSD — that is
  a TRAJECTORY-level quantity dominated by ALIGNMENT moves, and attributing it to the ATTACHMENT SELECTION is
  a category error. **The credit assignment is confounded**, independent of on/off-policy.

**Conclusion:** action-level patches (reward axis, freeze anchor, importance weight) all fail for one reason —
the reward is not causally attributable to the action. The two uncorrected problems are (a) the off-policy
STATE distribution and (b) the reward confound (dominant). Both are fixed only by the design's method (#4):
per-candidate COUNTERFACTUAL credit (each candidate scored by ITS OWN resulting windowed displacement) + the
RLOO sibling baseline + on-policy re-logging — which needs a kernel-side LOGGING change (record the K−1
un-chosen candidates' rewards at sample time). Scale caveat stands: at 6 leaves BASE already mixes topology
(topo-ESS 206/2000), so headroom is small even if #4 works.

## UPDATE 3 — ON-POLICY re-logging WORKS: the first GO (+13% topo-ESS/s)

Fix #3 (`trainOnPolicy`): collect under the CURRENT policy each round, **one** gradient step per fresh
rollout (`--on-policy-rounds 30 --epochs-per-round 1 --lr 0.02`, topology reward). Completely different
behaviour from the offline/multi-epoch path:
- `‖w‖∞` stays **gentle (~2.4, vs 63)** — no blow-up. The multi-epoch overfitting (8 steps/batch) really was
  a second bug: even the on-policy loop with `--epochs-per-round 8` blew up in round 1 (‖δ‖=63) before the
  feedback could steer; one step per rollout fixes it.
- Learned residual is **sensible**: `w = { sSubst: +0.38 (AMPLIFIES the likelihood anchor, not inverts),
  candidateBranchLen: +2.4, graphDist: +1.7 }`.
- Deploy A/B: TRAINED topo-ESS **233.7 vs BASE 206.3**, topo-ESS/s **+12.9% ⇒ GO ✓**; rfSq 9.26 vs 8.10;
  pHit-truth 0.07 vs 0.06; meanRF-to-truth 3.43 vs 3.48 (slightly closer to truth).

**This confirms the diagnosis:** the earlier collapses were ALL training-hygiene — (a) reusing a fixed
base-policy log (off-policy staleness) + (b) many epochs per batch (overfits/blows up) — NOT the residual
being bad. "The residual doesn't help" was premature; with a valid on-policy estimator it HELPS.

**Caveats (do NOT over-claim):** modest (+12.9%, just over the +10% threshold) on only **2 replicates** (weak
error bar) and **one fixture** (seed 3000), at 6 leaves where base already mixes topology. Needs replication
across seeds/fixtures + a topology-limited regime to be a robust GO — but it is the first evidence the
approach works at all. Reproduce:
`EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/nn-measure.ts --mode oracle --leaves 6 --reps 2 --train-iters 1500 --ab-iters 6000 --displace 15 --seed 3000 --reward-weights 1,0,0 --on-policy-rounds 30 --epochs-per-round 1 --lr 0.02`.

## UPDATE 4 (2026-07-04) — E1 oracle-mixing null + realign decomposition; the sSubst protocol mismatch; RECONCILED to the pre-existing pendant kernel

**E1 (`ts/experiments/nn-oracle-mixing.ts`) — toward-truth selection oracle barely helps.** A `candidateScorer`
residual `−λ·rf(graftedTree, truth)` (pushes selection toward truth-consistent edges) vs BASE (`sSubst` alone),
reattach-only, displaced init. Result (paired):

| arm | meanRF-to-truth | P(hit truth) | reattach accept |
|---|---|---|---|
| PGA (realign ON) BASE | 2.660 | 0.4 % | **16.9 %** |
| PGA ORACLE | 2.618 | 0.7 % | 14.6 % |
| PG (realign OFF) BASE | 2.640 | 1.0 % | **15.8 %** |
| PG ORACLE | 2.580 | 1.4 % | 13.8 % |

Two reads: (1) **PG ≈ PGA (~16 % both)** ⇒ the alignment resample is not the acceptance cap on this fixture;
(2) the toward-truth oracle *lowers* acceptance slightly while nudging meanRF down ⇒ **selection is not the
acceptance bottleneck**.

**The mechanism = a scoring↔proposing protocol mismatch.** `sSubst` (`scoreCarriedEdgeSub`, `mcmc-runner.ts:553`)
is scored at the branch MIDPOINT with the INHERITED pendant (substitution-only); the default proposal attaches
at a RANDOM offset (`:1788`, `l_lm=rng()·lTarget`) with the inherited pendant (`:1789`). Score ≠ proposed
config ⇒ ~16 %, not ~100 %. Not a training bug — a proposal-design gap. To approach 100 %: score and propose
with the SAME protocol (+ full factors) AND include a "stay" candidate (Ian, 2026-07-04).

**RECONCILIATION (corrects the "offset is the cap" reading).** These harnesses ran the **weak default path**
(random offset + inherited pendant) — they never set `pendantTries`. That is the #103 "random split" regime.
The production-faithful `ts/experiments/branchlen-spr-diagnostic.ts` (#103, BB12029, fast-LL drift = 0) already
ranked the levers: **offset only +1.3 (NOT the lever); +pendant +31 (the lever); local-3 +12 more; residual
~−12 INDEL-driven.** The offset+pendant MTM is already spec'd (`main.tex` §spraPendantMTM), implemented
(`reattachMtm` pendant path) and CLI-wired (`--pendant-tries`, default 4) — see [[regraft-branchlen-bottleneck]].
So the next experiment is to **enable + benchmark that existing pendant MTM (never turned on in these harnesses)
and add its missing DB gate**, not to build a new kernel. Full next-step map: `doc/plans/tree-mp-framework.md`
§0.4 (E-A…E-E).
