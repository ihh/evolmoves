# Detailed-balance correctness of the Mode-2 time-valid subtree-slide

**Status:** watertight derivation + independent verification ledger.
**Scope:** `tryTimeValidSlideMove` (`ts/mcmc-runner.ts:1370`), the single-MH Mode-2
topology move (`\secref{timevalidspr}`, `\eqref{eq:timevalidspracc}`), and the
*single-MH design* = this slide composed with the cheap time/rate slice moves.
**Why this doc:** the slide is the only *dimension-shuffling, rate-creating*
kernel in Mode 2; its acceptance ratio is the error-prone object. This file gives
a gap-free derivation, maps every term to the code, and records three mutually
independent verifications (analytic-by-hand, independent from-scratch re-derivation,
numerical flux-balance) plus the composition argument for the whole design.

---

## 0. The claim

The single-MH design samples the Mode-2 posterior

> π(H) = L(A, {Bₑ}, τ) · P_coal(τ, {tₙ}) · ∏ₑ g(ρₑ),  Bₑ = ρₑ·(t_parent − t_child)

exactly (in the MCMC sense: the chain is π-reversible, hence π-stationary), where
L is the TKF92 × Felsenstein likelihood, P_coal the constant-Nₑ Kingman
coalescent over the *ranked* genealogy (topology + node ages), and g a fixed
iid lognormal(M,σ) clock-rate prior per branch.

The design is a **random-scan mixture** of π-reversible kernels:
1. the time-valid slide (this document, §1–§4);
2. node-height slide, times-scaling, up-down, clock-rate slide, clock-rate swap
   (the cheap slices, `\secref{timetreemoves}`/`\secref{timescalingmoves}`,
   `\eqref{eq:scalejacobian}`/`\eqref{eq:updownacc}`, each DB-validated by a
   prior-only chain);
3. the alignment Gibbs/MH moves (alignBranch/alignNode/alignSubtree), whose
   correctness is Mode-independent — the Mode-2 likelihood *reads* `branchLength`
   and is otherwise the Mode-1 target.

A random-scan mixture of π-reversible kernels is π-reversible (§5). So the
design's correctness reduces to each move's, and the only novel one is the slide.

---

## 1. State space, base measure, and dimension (the Jacobian crux)

The Mode-2 state is H = (τ, A, **t**, **ρ**): topology τ (rooted binary, N fixed
leaves), alignment A, internal-node ages **t** = {tₙ} (leaves fixed at 0,
constrained t_parent > t_child), per-branch clock rates **ρ** = {ρₑ}. A rooted
binary tree on N leaves has N−1 internal nodes and 2N−2 branches, so the
*continuous* state is (N−1) ages ⊕ (2N−2) rates.

**The derived lengths Bₑ = ρₑ·(t_p − t_c) are NOT state coordinates.** The target
π is written, and normalised, with respect to the base measure

> (counting on (τ, A)) ⊗ (Lebesgue on the ages) ⊗ (Lebesgue on the rates).

The map B = ρ·Δt appears only *inside the function* L. Evaluating π(H′)/π(H)
plugs the new (**t**, **ρ**) into L via B = ρ·Δt; this is **function
composition, not a change of integration variable**. A B=ρ·Δt Jacobian would
arise *only* if π were written w.r.t. dB and we proposed in B-space — neither is
true. **Hence |J| = 1 for the length derivation** (made rigorous in §3).

---

## 2. The move (exactly as coded)

Forward (`mcmc-runner.ts:1397-1473`):

1. Pick internal non-root node j ~ Uniform (parent i, children x, k); pick the
   moved child x ~ Uniform of the two. *(Selection prob is mirror-identical;
   cancels.)*
2. **Prune & contract:** detach x at j; suppress j, merging (i,j),(j,k) → (i,k).
   Contracted tree T′. (`MergeBranches(i,j,k, DeleteBranch(j,x,history))`, :1408)
3. **Valid edge set** B_valid(T′) = edges (l,n) of T′ with tₗ > max(tₓ, tₙ)
   (non-empty age window below l), **excluding the just-merged (i,k)**
   (`timeValidEdges(...).filter(e => e.edge !== ikKey)`, :1410).
4. Draw (l,n) ~ Uniform(B_valid(T′)); draw tₘ ~ Uniform(max(tₓ,tₙ), tₗ).
   Forward attach log-density = −log|B_valid(T′)| − log(tₗ−max(tₓ,tₙ))
   (`sampleTimeValidAttachment`, topology.ts:102; `forwardAttachLogDensity`, :1414).
5. **Rates:** fresh ρ_ik, ρ_lm, ρ_mn ~ lognormal(M,σ); **ρ_mx = ρ_jx PRESERVED**
   (node j is reused as m, edge (m,x)=(j,x) persists) (:1417-1420). *3 rates drawn,
   not 4.* Derived lengths feed PGA (:1421-1424).
6. **Realign** via `pruneGraftAlignForward` (:1429) — the PGA augmented-MH path-lift,
   reused verbatim from `\secref{prunegraftalign}`.
7. **Reverse construction** (:1466-1473): contract H′ at j (merge (l,m),(m,n)→(l,n))
   → T″; the reverse re-inserts j on (i,k) with window (max(tₓ,t_k), t_i), excluding
   the just-merged (l,n) (`filter(e => e.edge !== lnKey)`). Require (i,k) ∈ revEdges
   and revWidth > 0 (else reject −∞). Reverse attach log-density =
   −log|B_valid(T″)| − log(t_i−max(tₓ,t_k)).

---

## 3. Derivation of log A

The acceptance is the MH ratio A = min(1, [π(H′)/π(H)] · [q(H′→H)/q(H→H′)] · |J|).
Group the factors.

**(a) Jacobian |J| = 1.** Continuous dimension is *preserved*: the move deletes
(t_j, ρ_ij, ρ_jk, ρ_ln) and creates (t_m, ρ_ik, ρ_lm, ρ_mn) — 4 coords each way,
(N−1) ages and (2N−2) rates throughout. The dimension-matching map
(retained, u_fwd) ↦ (retained, u_rev) sends each drawn variable to *itself as a
canonical coordinate* of H′ (tₘ is the new age slot; ρ_ik, ρ_lm, ρ_mn are the new
rate slots; everything else copied). That is a coordinate **permutation** of ℝ⁸,
determinant ±1, so |J| = 1. The relation B=ρ·Δt injects nothing (§1). **Footgun
(verified absent):** if the carried branch preserved its *length* B_mx and
back-solved ρ_mx from the new Δt_mx, that *would* be a genuine change of variable
with Jacobian |∂ρ_mx/∂·| and an uncancelled g — a real DB violation. The code
preserves the **rate** (`rho_mx = clockRates.get(makeBranchKey(j,x))`, :1420), so
the slot is copied, not transformed. Safe.

**(b) Clock prior cancels against the rate draws.** Track every g(ρ):

- π(H′)/π(H) rate part (only differing branches survive; ρ_mx identical both
  sides → cancels): g(ρ_ik)g(ρ_lm)g(ρ_mn) / g(ρ_ij)g(ρ_jk)g(ρ_ln).
- q(H′→H)/q(H→H′) rate part: forward drew {ρ_ik,ρ_lm,ρ_mn}, reverse draws the 3
  restored {ρ_ij,ρ_jk,ρ_ln}, both from g: g(ρ_ij)g(ρ_jk)g(ρ_ln) / g(ρ_ik)g(ρ_lm)g(ρ_mn).

Product = **1**. The clock prior leaves no net term — the textbook "propose
created coordinates from their own prior" cancellation. (Lognormality is
irrelevant; any normalised prior used as the proposal cancels.)

**(c) Surviving prior = coalescent only.** After (b), the only prior left in
π(H′)/π(H) is P_coal(τ′,**t**′)/P_coal(τ,**t**) (no rates; never a proposal). It
does **not** cancel.

**(d) Attachment Hastings (q_rev/q_fwd).** From the uniform edge + age draws:

> count: |B_valid(T′)| / |B_valid(T″)|  (forward count numerator, reverse denom)
> window: (tₗ−max(tₓ,tₙ)) / (t_i−max(tₓ,t_k))  (forward window numerator, reverse denom)

**(e) Realignment + likelihood** → F := [logProbSplit′−logProbSplit] +
[logProbSampledPaths′−logProbSampledPaths] + [logL′−logL], the PGA path-lift
carrying the likelihood ratio and the alignment-path Hastings (inherited verbatim
from the DB-validated `\secref{prunegraftalign}`).

**(f) Selection** cancels (mirror-identical; internal-node count invariant).

**Result:**

> **log A = F + Δlog P_coal + log[ |B_valid(T′)| / |B_valid(T″)| ] +
> log[ (tₗ−max(tₓ,tₙ)) / (t_i−max(tₓ,t_k)) ]**

identical to `\eqref{eq:timevalidspracc}`.

---

## 4. Term-by-term code map (`mcmc-runner.ts`)

| Derived term | Code |
|---|---|
| F (path-lift + likelihood) | `pathLift`, :1476-1478 = Δsplit + Δsampledpaths + ΔlogL |
| Δlog P_coal + (clock cancels) | `priorDelta` (:1479) + `rateDrawLogHR` (:1485). priorDelta = Δcoalescent + ΔUCLN; rateDrawLogHR = Σld(destroyed) − Σld(created); ΔUCLN + rateDrawLogHR = 0 (the §3(b) cancellation, done numerically) ⇒ sum = Δlog P_coal |
| log\|B_valid(T′)\|/\|B_valid(T″)\| + log(W_fwd/W_rev) | `attachment` = `reverseAttachLogDensity − forwardAttachLogDensity` (:1486), each = −log\|edges\| − log(width) |
| \|J\| = 1 | no Jacobian term in `logAccept` (:1487) — correct |

`logAccept = pathLift + priorDelta + rateDrawLogHR + attachment` (:1487) ≡ the
boxed log A. The kernel also asserts `deriveBranchLengths(proposedExtra) ==
h_prime.branchLength` (:1457-1461) — a self-check that the slots and the realigned
history agree, catching any rate/age bookkeeping slip.

**ΔUCLN cancellation, explicitly.** UCLN(H′)−UCLN(H) = [ld(ρ_ik)+ld(ρ_lm)+ld(ρ_mn)]
− [ld(ρ_ij)+ld(ρ_jk)+ld(ρ_ln)] (differing branches; ρ_mx cancels). rateDrawLogHR =
[ld(ρ_ij)+ld(ρ_jk)+ld(ρ_ln)] − [ld(ρ_ik)+ld(ρ_lm)+ld(ρ_mn)]. Sum = 0. So
priorDelta + rateDrawLogHR = Δcoalescent. ∎ The code does NOT assume this
analytically — it computes the full UCLN inside priorDelta and the explicit
rateDrawLogHR and lets them cancel in f64, which is robust *and* lets the
coalescent (which does not cancel) flow through.

---

## 5. Composition: the whole design is π-reversible

Each kernel Kᵢ above satisfies π-reversibility: π(H)Kᵢ(H→H′) = π(H′)Kᵢ(H′→H) (the
slide by §3; the slices by `\eqref{eq:scalejacobian}`/`\eqref{eq:updownacc}` and
their prior-only DB tests; the alignment moves by the Mode-1 DB suite, unchanged
because Mode 2 only re-routes how `branchLength` is produced). The runner uses
**random scan**: each iteration selects one Kᵢ with fixed probability wᵢ/Σw
(`selectMove`, `mcmc-runner.ts:2730+`). The mixture kernel K = Σ (wᵢ/Σw) Kᵢ is then
itself π-reversible (a convex combination of π-reversible kernels is π-reversible).
With the moves jointly irreducible on the (τ, A, **t**, **ρ**) support and
aperiodic (non-zero reject mass), the chain converges to π. ∎ (NB: a *deterministic*
scan would be π-invariant but not π-reversible; the design is random-scan, so the
stronger DB property holds.)

---

## 6. Independent verification ledger

1. **Analytic, by hand** (this doc §3). Matches `\eqref{eq:timevalidspracc}` and
   the code line-by-line (§4).
2. **Independent from-scratch re-derivation.** A separate agent was given ONLY the
   move mechanism + target (neutral terms; the acceptance equation and this
   reasoning withheld) and asked to derive log A. It converged on the identical
   expression and, unprompted, (a) ruled |J| = 1 with the exact "B is derived, not
   a coordinate" argument, (b) showed the clock prior cancels against the rate
   draws, (c) gave coalescent as the only surviving prior, (d) gave the
   count×window attachment factor with the correct fwd/rev placement. It
   independently flagged the two real footguns — *rate-vs-length carry* and
   *symmetric exclusion of the just-merged branch* — both of which the code
   handles (:1420 preserves the rate; :1410/:1468 exclude ikKey/lnKey
   symmetrically). It verified reverse reachability (the :1470 guard).
3. **Numerical flux-balance** (`_stat_db_timevalid_slide.test.ts`): model-
   independent lumped-cell test N(i→j) ≈ N(j→i) at stationarity under the genuine
   Mode-2 target. Makes ZERO use of the analytics, so it catches any missed
   factor/Jacobian. Default gate: max|log DB-ratio| < 0.5 @ 120k. High-N re-run
   (300k/seed): seed 20260617 → **0.105**, seed 20260618 → **0.172** (seed
   20260619 running). Tighter-than-gate; the higher-N runs shrink Monte-Carlo
   noise vs the committed 0.208 @ 120k, exactly as expected. ✓
4. **Spec consistency.** `\eqref{eq:timevalidspracc}` and the code agree with 1–3.

---

## 7. The root case needs NO new move (the Wilson–Balding above-root attachment is redundant)

The earlier plan — a root-2-star extension to `SplitAndAlign` to attach x *above*
the root — is **unnecessary**. Two facts collapse it:

1. **Reachability — the slide already moves the root position.** The contracted
   tree's root-incident edges are valid targets in `B_valid`, so attaching x there
   changes the root's child bipartition (the deepest split). Empirically, under
   the slide + root-height slide alone on a 5-leaf fixture, the root reaches
   **every leaf as the outgroup** (15 distinct root bipartitions, 799 changes in
   30k iters). The slide's acceptance ratio carries the coalescent factor, which
   scores the rooted ranked topology — so the root position is sampled *correctly*,
   not just reached.
2. **The likelihood is EXACTLY root-invariant under re-rooting, so no realignment is
   owed.** The relevant operation is a *re-root* — flip a branch's direction and
   transpose its alignment. Both factors are invariant under it: substitution
   because reversible Q + Felsenstein marginalises the root character; the indel
   because TKF92 is reversible, so the per-branch *joint* gap probability is
   direction-invariant (`_anc_desc_heuristic_bias.test.ts`: "logPairAlignGapProb is
   direction-invariant (sanity, by TKF reversibility)", agrees to 10 dp). The π
   factors telescope along the flipped path ⇒ whole-tree indel likelihood
   root-invariant. **(Caveat on a misleading earlier probe:** `/tmp/pulley-check.ts`
   varied the root's two branch-length *split* with the root presence pattern pinned
   — that is a branch-length perturbation, NOT a re-root (no direction flip), so its
   `logIndel` Δ = 5.5e-3 is expected and irrelevant; `logSub` stayed flat there only
   because Felsenstein marginalises the root *character* while the indel keeps the
   fixed internal presence pattern. The re-rooting invariance above is the correct,
   exact statement.)

**What was actually missing — only the root AGE.** The bounded-window node-height
slide skips the root (unbounded above); previously only the global times-scaling
moved it (coupled to all ages). The fix is one cheap operator:

- **`rootHeightSlideOp`** (`ts/timetree/moves.ts`): `h = t_root − max_child_age`;
  propose `h' = h·e^δ`, `δ ~ U(−D,D)`. Scale on one positive coordinate ⇒ Jacobian
  e^δ ⇒ logHR = δ. Fixed-alignment re-score (no DP), like the clock-rate slide.
  Added to `timeTreeMovesTerm`.
- **DB-validated** (`_stat_timetree_root_height_prior.test.ts`): prior-only chain
  with {nodeHeightSlide, rootHeightSlide} ONLY (no times-scaling), so the root age
  t_R is moved by *nothing but* rootHeightSlide. Recovered gap (t_R−t_P) mean
  0.992 vs Exp(1/Ne) = 1.000 — its Jacobian (logHR = δ) is pinned.

So the whole "WB root case" reduces to: the slide (root-incident edges) for the
root *position* + `rootHeightSlide` for the root *age*. No `SplitAndAlign` change,
no root-2-star kernel, no new DP move.

## 8. Findings for a propose-first LaTeX amendment

The derivation is correct; the spec **prose** has one imprecision worth fixing
(`\secref{timevalidspr}`, propose-first per CLAUDE.md — NOT yet applied):

- "The four created edges (l,m),(m,n),(m,x),(i,k) receive rates drawn from the
  clock prior" → the implementation draws **three** (ρ_ik, ρ_lm, ρ_mn); the fourth,
  (m,x)=(j,x), is **preserved** (node j reused as m). The acceptance equation is
  unchanged (it is count-agnostic: whatever is drawn from g cancels, whatever is
  carried has an identical g both sides), but the prose should say "three created
  edges (l,m),(m,n),(i,k) receive fresh rates; (m,x)=(j,x) carries its rate
  unchanged." This also makes the |J|=1 argument airtight (the carried object is
  the *rate*, not the length — see §3(a) footgun).

Optional strengthening (also propose-first): add one sentence that |J| = 1 because
B is a derived quantity inside L, not a state coordinate, and one that the clock
prior cancels against the rate draws (the current spec asserts "cancellation
principle" without the one-line reason). These are the two crux points an
independent reader needs to reconstruct the result.
