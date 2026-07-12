# NN move-type kernel — does state-dependence beat adaptive operator weighting?

**Date:** 2026-07-11/12. **Status:** PARKED (2026-07-12) — reopened to test the τ_corr-matched window,
then parked again (see the PARKED note); the banked win is the fixed-policy `calibrate-weights`, shipped.

## PARKED 2026-07-12 — final state

Branch `nn-kernel` is parked again. Net of this round:
- **The fixed-policy result is productized + shipped (main):** `calibrate-weights` + the `C_topology=3`
  default that ~DOUBLES topology ESS — the durable outcome, NN or no NN.
- **The earlier "MLP ≈ fixed" verdict was UNDER-POWERED** (topo-ESS at ~1000 iters on a window-8 reward).
  `estimate-tau-corr.ts` measured **τ_corr ≈ 70–560 (fixture-variable, mean ~362)** ⇒ window was ~45× too
  short and the eval unresolvable.
- **A τ_corr-matched-window re-run was PROMISING but INCONCLUSIVE:** one 8-leaf rep gave MLP−fixed **+6.8**
  (vs the ESJD-*trained* fixed, which stalls near uniform), but the definitive test — vs the *strong*
  `C_topology=3` fixed, multi-rep, at adequate chain length — never completed. **The blocker is the MLP
  featurizer's ~250–500 ms/move Felsenstein cost**, which makes long-chain MLP experiments impractically
  slow on ≥12-leaf fixtures. (NOT a length blowup — the 2× `maxInternalSeqLenRatio` cap was on throughout;
  NOT a mixing failure.)
- **The energy-reservoir moveState is BUILT** (`nn-kernel:reservoir.ts`, DB-correct by Option-C
  composition; K=0 vs K=4 isolates `u`) but not run to conclusion — same featurizer-cost obstacle. It is an
  energy reservoir, NOT ballistic momentum.
- **Lifted / non-reversible momentum: not pursued** (Ian — not worth the code).

**To resume:** optimize the featurizer first (carried-CLV peel so long/large-fixture MLP chains are
tractable), THEN run the τ_corr-matched-window MLP + reservoir vs the STRONG fixed baseline at scale.
Everything is committed on `nn-kernel`; DB arguments in `doc/proposals/nn-aux-momentum-movestate.md`.

## UPDATE 2026-07-12 — the verdict is PROVISIONAL: the ESS eval (and reward) were UNDER-POWERED

Two measurement problems, both about chain length, undercut the move-type verdict:

1. **The topo-ESS EVAL was too short.** The experiments measured topo-ESS at ~1000 iters, where it is
   ~5–12 — a tiny, noisy statistic. At that length topology mixing looks flat/insensitive to the policy.

2. **The reward window was short.** Training used the windowed-MSD reward with the default window = 8
   (`computeWindowedMSD`, topology-only) — a multi-lag proxy, but short relative to topology's
   autocorrelation time.

The new `calibrate-weights` tool (topology **trace-ESS** on 3000-iter protein chains, 8+12 leaves)
shows the flatness was an artifact of the short eval: **up-weighting topology roughly DOUBLES topology
ESS** — 20.5 → 43.1 as C_topology goes 1 → 4, plateauing around C≈3. And at this adequate chain length,
ESJD and ESS **rise together** (no divergence) — the "ESJD rises while ESS stays flat" appearance in the
short-chain pilots was itself a too-short-chain artifact, NOT evidence that the reward rewards churn.
(Increasing the sample count, as the ESS→short-chain discussion predicted, made the signal appear.)

**Consequence:** the fixed baseline is STRONGER than the under-powered eval indicated — a plain constant
topology up-weight already ~2×'s topology ESS — and "learned state-dependence doesn't beat a fixed
policy" was measured where the objective couldn't be resolved. So the absolute conclusion is **reopened**,
and the bar for the NN is higher: state-dependence must beat a fixed policy that is itself now known to be
strong. The fair-comparison part still holds (the fixed policy matched the MLP *under the same reward*).

**Resumed direction (Ian, 2026-07-12): simplest thing first.**
1. **FIRST — keep windowed-MSD/ESJD, but LENGTHEN the window to the empirical τ_corr.** The reward
   machinery is already built; only the window changes. Estimate topology's autocorrelation time (part
   of the experiment — from the fixed-policy trace's RF autocorrelation) and set the reward window to
   span it. If that recovers a state-dependent signal that beats the (now strong) fixed policy, we're
   done — no critic needed.
2. **ONLY IF (1) fails — actor-critic, targeting ESS directly.** You can't gradient-train on ESS with
   plain REINFORCE (a single, noisy, long-horizon scalar per chain, no per-step credit ⇒ variance
   explodes). An actor-critic fixes exactly that: a learned value function `V(s)` supplies per-step
   advantage for the sparse long-horizon signal (TD bootstrapping), so the policy is trained toward ESS
   without a hand-crafted surrogate. This is the heavier, principled fallback.

Separately, the never-tried **auxiliary-momentum (Hamiltonian-style) moveState** — an
extra discrete state `u` with an MLP-predicted categorical transition, augmenting π(x)→π(x)·p(u) with DB
via the categorical ratio — is the one NN direction not handicapped by statelessness. Roadmap F2.11 is
back to `~` (in progress).

Everything below is the original write-up; read it through the caveat above.

---

## SESSION SUMMARY (read this first)

**Question:** does a LEARNED, state-dependent move-type policy beat the best STATE-INDEPENDENT policy — i.e. does
conditioning on the history beat global **adaptive operator weighting** (ESJD-tuned mixture weights)?

**Answer: NO — the neural move-type kernel does not earn its keep, on this axis, at this scale.** Across all three
featurizers this program has tried: the **attachment scorer** didn't beat the likelihood surrogate; the **Mamba
MSA-embedding** tied fixed-ESJD; the **63-feature hand-crafted MLP** matches the best fixed policy (MLP − best-fixed
≈ 0) — its apparent win over the *ESJD-trained* fixed was a stronger GLOBAL topology allocation (66% topology), not
state-dependence (interpretability probe: across-state SD 0.036, modest).

**The important methodological caveat (discovered at the end, corrects the middle of this doc):** **topo-ESS at
this scale (≈5–12 over ~1000 iters) is a small, NOISY, fixture-dependent statistic.** The "MLP wins +3" (Runs 2–3)
and "strong-topology fixed helps a lot" (Run 4, best-fixed 11.8) do NOT survive scrutiny: Run 4's best-fixed was
inflated by max-selection over 6 noisy T-values, and the clean reward-vs-T sweep (Run 5, averaged over fixtures)
shows **topo-ESS ~flat across topology up-weight** while only the raw displacement (rfSq) rises. So the robust
statements are: (a) the NN never CLEARLY beats fixed (within noise); (b) raw topology churn rises with topology
weight but does not reliably convert to effective samples; (c) firm ranking of small ESS differences would need
much longer chains (ESS ~50–100).

**Actionable takeaways for Ian:** (1) drop the move-type NN kernel — a fixed operator-weighting is as good and
1000× cheaper. (2) The reward (z-scored windowed-MSD / ESJD) is poorly aligned with topo-ESS AND the metric is too
noisy at this scale — before any more move-type-policy work, fix the MEASUREMENT (long chains / many replicates)
and reconsider the reward (per-move productivity / acceptance-aware, not raw displacement). (3) The signal thesis
still stands: if there's an NN win to be had it's likely NOT the coarse move-type axis (a 3-scalar problem where
global reweighting is near-optimal by construction) — it's the finer WHERE decisions, but the attachment head
already came up empty, so the bar is high. **All infrastructure (63-feat extractor, verified MLP, 5 experiment
modes) is built and reusable if the measurement/reward is fixed first.**

---

**Below: the chronological arc (kept for the record; note the noise caveat above supersedes the mid-doc confidence).**

## Question
Can a learned, STATE-DEPENDENT move-type proposal (`p(m|x) ∝ w_m·exp(g_θ(class(m);x))`) beat the best
STATE-INDEPENDENT policy — i.e. does conditioning on the current history buy anything over global **adaptive
operator weighting** (ESJD-tuned mixture weights; Pasarica–Gelman 2010 / Andrieu–Thoms 2008)? The reward is
windowed-MSD = expected squared jumped distance; here **topology-only** (`[1,0,0]`), because topology can't mix
without alignment mixing anyway (Ian).

## What was already known coming in
- **Neural ATTACHMENT scorer** (the `candidateScorer` / carried-CLV seam): tried previously, did **not** beat the
  likelihood-proportional surrogate. Spent.
- **Mamba move-type policy** (MSA-embedding featurizer, this session): after fixing two setup bugs (below), it
  raised topology-ESS — but a well-trained **fixed ESJD policy matched it** (mean Δtopo 1.9±1.3 Mamba vs 1.8±0.2
  fixed; Mamba higher-variance, failed on the longest fixture). ⇒ For the coarse move-type choice with MSA-marginal
  features, the Mamba is an expensive, less-reliable reinvention of adaptive operator weighting.

## Two setup bugs found and fixed (both were masking the real question)
1. **Reward default `[1,1,1]`** (equal topology/branch/alignment). Branch-length is the only *reliably movable*
   axis (~45% accept vs ~10% for topo/aln), so the policy farmed it → **collapsed to 100% branchLength** and the
   ESS degenerated. Fix: topology-only reward `[1,0,0]`.
2. **Start-at-truth** (`h0 = SimulateHistory(...)`): starting at the topology mode freezes topology (moves only
   leave the mode ⇒ rejected ⇒ constant trace ⇒ zero reward ⇒ no gradient). Fix: **displace 5 PGA moves off
   truth** (`displaceHistory`), so topology recovery is an actual task with dense reward.

## The fixed-ESJD baseline (the bar to beat), topology-only reward, displaced start, 8-leaf LG08
| rep | BASE topo | FIXED topo | Δtopo | learned logits (align/topo/branch) |
|---|---|---|---|---|
| 0 | 4.9 | 7.0 | +2.1 | −0.15 / **+0.15** / −0.09 |
| 2 | 4.5 | 6.1 | +1.6 | −0.16 / **+0.15** / −0.10 |
| 1 | 4.6 | 6.3 | +1.7 | −0.14 / **+0.14** / −0.12 |
| **mean** | | | **1.8 ± 0.2** | every rep learns "up-weight topology ~1.16×" |

## The MLP experiment (this session)
**Hypothesis to test:** richer, alphabet-independent, *topology-relevant* state features (not just residue
marginals) fed to an MLP might carry a state-dependent signal a global reweighting can't.

**63 features** (all alphabet-independent, canonical fns of the history), `state-features.ts`:
14 distributional (×4 moments: mean/var/skew/excess-kurt) + 7 scalar. Distributional: leaf/internal seq-lengths,
ungapped-per-col, branch-lengths, ancestral-entropy, subs-per-branch÷len, endpoint-identity, homoplasy-per-col,
leaf-composition-entropy, per-col log-odds÷ungapped, indel-events÷len, frag-ext÷len, frag-term÷len, subs-per-col.
Scalar: #rows, #cols, #invariant/#informative/#singleton cols, tree-length, Colless.
- Indel #11–13 via TKF92 closed forms (`body-tkf92.tex`: `F_a=n'_aa·r/(r+(1−r)τ_aa)`, `E=Σn'−F`), **no
  Forward–Backward** (alignment fixed).
- Substitution/identity via a product-of-marginals proxy from `computeColumnNodeMarginals` (one pass).
- Extraction ≈ 250 ms/history (Felsenstein-dominated).

**MLP** `63→32→16→3`, hand-coded forward + **closed-form backward (finite-diff-verified maxRel 2e-8)**, Adam,
feature z-score standardization frozen from 20 varied fixtures, zero-init head ⇒ starts at uniform. In-process TS
f64 (a Rust/burn/wasm crate would be overkill for a trivial net — Ian).

**Design:** per rep on a VARIED protein fixture (#leaves {4,6,8,12,16}, random topology, varied divergence + indel
rate; LG08; 5-PGA displaced), three-way head-to-head **uniform vs fixed-ESJD vs MLP**, topology-only reward,
paired. Anti-overspecialization: train/eval across the fixture variety.

## Results

### Run 1 (varied fixtures incl. 4–6 leaf, single-chain EVAL=1000) — INCONCLUSIVE (high variance)
| rep | leaves | BASE | FIXED (Δ) | MLP (Δ) | MLP−FIXED |
|---|---|---|---|---|---|
| 1 | 4 | 8.8 | 7.1 (−1.7) | 18.0 (+9.2) | +11.0 |
| 3 | 4 | 10.2 | 23.5 (+13.2) | 7.9 (−2.4) | −15.6 |
| 2 | 6 | 5.2 | 3.8 (−1.3) | 15.8 (+10.6) | +12.0 |
MLP−FIXED = +11 / −16 / +12 — mean ~+2.5 but ±13 spread; fixed-ESJD itself erratic (Δ −1.7/+13.2/−1.3). **Not a
signal.** Root cause: (1) **4–6-leaf trees are near-degenerate for topology-ESS** (4 leaves ⇒ 3 topologies), which
dominates the cross-fixture variance; (2) single-chain topo-ESS at 1000 iters is a small, noisy statistic.

### Run 2 (≥8-leaf, 3-chain averaged eval, STEPS=6) — PROMISING (MLP beats fixed), but 1 confound
| rep | leaves | BASE | FIXED (Δ) | MLP (Δ) | MLP−FIXED |
|---|---|---|---|---|---|
| 2 | 10 | 8.4 | 8.1 (−0.3) | 12.1 (+3.6) | **+3.9** |
| 1 | 8 | 6.0 | 6.5 (+0.5) | 10.3 (+4.3) | **+3.8** |
| 3 | 8 | 6.4 | 6.1 (−0.3) | 8.1 (+1.8) | **+2.0** |
(rep 0, 16-leaf, killed — too slow at 6 steps.) **MLP wins 3/3, low variance (~+3.2±0.8), grads healthy.**
Fixed-ESJD is FLAT here (Δ≈0) — unlike +1.8 on the clean 8-leaf fixed fixture — so on VARIED trees a single global
reweighting doesn't cut it, and the MLP's state-dependence appears to add real signal. This CONTRADICTS the Mamba
(which tied fixed) ⇒ consistent with the hand-crafted topology-relevant features carrying signal the MSA-marginal
embedding lacked. **CONFOUND to rule out:** fixed baseline may be UNDER-TRAINED at 6 steps (earlier: fixed needed
~8 steps; 5→−0.1, 8→+2.1). If MLP just learns faster, the gap is a training-budget artifact. → Run 3.

### Run 3 (rigor check: both policies to convergence, STEPS=12, {8,10,12} leaves) — MLP BEATS FIXED, CONFOUND RULED OUT
| rep | leaves | BASE | FIXED (Δ) | MLP (Δ) | MLP−FIXED |
|---|---|---|---|---|---|
| 1 | 8 | 6.0 | 5.8 (−0.2) | 7.5 (+1.5) | +1.7 |
| 3 | 8 | 6.4 | 5.5 (−0.8) | 9.4 (+3.1) | +3.9 |
| 4 | 8 | 5.3 | 4.9 (−0.4) | 6.0 (+0.7) | +1.1 |
| 5 | 10 | 5.0 | 6.2 (+1.2) | 6.7 (+1.8) | +0.5 |
| 2 | 8 | 4.6 | 4.5 (−0.1) | 12.9 (+8.2) | +8.3 |
(rep 0, 12-leaf, killed — too slow; 5/6 is unanimous.) **MLP wins 5/5; MLP−FIXED +0.5…+8.3 (mean +3.1); MLP
Δtopo mean +3.1, FIXED Δtopo mean −0.06.** Both fully converged
(grads → ~1e-4), so **NOT an under-training artifact.** Fixed-ESJD FLAT on varied trees (mean Δ ≈ 0, sometimes
slightly worse than uniform) — a single global reweighting doesn't help topology mixing across varied fixtures,
while the state-dependent MLP consistently does.

**Emerging story (tentative, n=5):** on VARIED ≥8-leaf trees the MLP's hand-crafted topology-relevant features
(homoplasy / log-odds / subs / informative-columns) let it decide *when* topology moves are worth attempting,
which beats a blanket up-weighting. This **contrasts with the Mamba** (which tied fixed) — the difference is the
features, not the architecture. **Caveat:** magnitudes noisy; and the CRITICAL open check is whether the MLP is
actually *using* state-dependence (its logits vary across states) or just found a better global constant than the
fixed REINFORCE did — the interpretability probe (next) settles this.

### Interpretability probe (does the MLP USE state-dependence?) — REFRAMES the result
MLP proposed class-distribution over 180 chain states: alignment 0.188±0.028, **topology 0.658±0.054 [0.55,0.74]**,
branchLength 0.155±0.026. **state-dependence = mean across-state SD = 0.036** (below the ~0.05 bar). The
ESJD-trained FIXED policy learned only [align −0.01, **topo +0.06**, bran −0.06] (~1.06× topology).
**⇒ The MLP's win is PRIMARILY a stronger GLOBAL topology allocation (66% vs the fixed's ~40% baseline), NOT
primarily state-dependence** (which is real but modest). New question: **why did the fixed-ESJD REINFORCE stall at
+0.06 when 66% topology is clearly better?** — is the fixed "baseline" just badly optimized (ESJD gradient stuck at
a mild optimum), not fundamentally limited? Decisive test: a hand-set **strong-topology fixed sweep** vs the MLP
(next). If a strong-fixed reaches the MLP's ESS ⇒ the story is "global allocation suffices + fixed REINFORCE was
stuck", and the MLP's real (modest) contribution is the state-dependence on top.

### Run 4 (strong-fixed sweep vs MLP) — VERDICT: global allocation, NOT state-dependence
| rep | MLP | ESJD-fix | strong-fix [T=0,.5,1,1.5,2] | best-fix | MLP−best |
|---|---|---|---|---|---|
| 1 | 11.2 | 6.8 | [6.0,7.1,6.8,8.5,**11.8**] | 11.8 | −0.5 |
| 3 | 9.5 | 6.6 | [6.4,8.6,8.7,7.8,**9.4**] | 9.4 | +0.1 |
(reps 0,2 pending; pattern already unambiguous.)

**VERDICT — the neural move-type kernel does NOT earn its keep.** A hand-set 3-parameter fixed policy at a strong
topology up-weight (T≈1.5–2, ~64–88% topology) MATCHES or beats the MLP (MLP−best ≈ 0: −0.5, +0.1). So the MLP's
5/5 win over the *ESJD-trained* fixed (Runs 2–3) was **entirely a stronger global topology allocation**, which the
MLP reached and the ESJD-REINFORCE fixed did not — NOT state-dependence (probe: SD 0.036, modest). Combined with
the attachment head (didn't beat the likelihood surrogate) and the Mamba (tied fixed): **on the move-type axis,
across MSA-marginal, hand-crafted-feature, and attention featurizers, learned state-dependence does not beat a
well-chosen fixed operator-weighting.** A clean, well-understood negative.

**THE REAL, ACTIONABLE FINDING — the ESJD reward undershoots the topology weight that helps topo-ESS.** The sweep
rises monotonically-ish with topology up-weight (best at T=1.5–2), yet the ESJD-trained fixed stalls at logit +0.06
(~40% topology, topo-ESS ~6.7) — well short of the strong-topology optimum (~9–12). ⇒ **maximizing windowed-MSD /
expected-squared-jump-distance ≠ maximizing topo-ESS**: ESJD peaks at a mild topology weight (bold topology jumps
get rejected → low displacement credit), but topo-ESS keeps improving with more topology *attempts*. So the useful
lever is simply **up-weight topology moves harder than ESJD-adaptation would**, and the open question is a better
mixing reward (per-move productivity / acceptance-aware, not raw displacement). Follow-up: confirm ESJD-vs-ESS
divergence directly (does the ESJD reward peak at mild T?).

## Interpretation guide
- **MLP − FIXED ≈ 0** ⇒ state-dependence adds nothing even with rich topology-relevant features ⇒ the move-type
  axis is fundamentally a global-reweighting problem; the NN kernel doesn't earn its keep here. Clean negative.
- **MLP − FIXED > 0 (consistent)** ⇒ the hand-crafted features carry a real state-dependent signal ⇒ worth
  pursuing (ablate to find which features; then richer heads).
- Read the MLP's behaviour via feature ablations + (later) a linear-probe of what it keys on.
