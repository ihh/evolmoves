# BAli-Phy's SPR proposal vs EvolMoves' reattachMTM (2026-07-13)

Source analysis of `~/baliphy/src/mcmc/sample-topology-SPR.cc` (the instrumented fork,
branch `move-instrumentation`), for the topology-mixing comparison. All line refs are
that file unless noted.

## The sophisticated path
`sample_SPR_search_all` → `sample_SPR_search_one` (:1457) → `SPR_search_attachment_points`
(:1142) → `SPR_accept_or_reject_proposed_tree` (:1265). (An older cruder path
`sample_SPR`/`_flat`/`_nodes` picks one target + a 2-way tri sample; not the one that matters.)

## 1. Attachment selection — enumerate-all, ∝ (heated) FULL likelihood × edge length
- Candidate set = `spr_full_range` (:307): **every branch in the rest of the tree** (global,
  no k-away limit). Only time-trees filter by an age constraint (:334–339).
- Score per candidate = `set_attachment_probability` (:1099). Default (`sum_out_A=false`):
  `Pr[edge] = p2.heated_likelihood()` (:1128) — the **full per-partition Felsenstein
  substitution likelihood**, raised to the chain heat β. Made cheap by incremental CLV caching
  (peel to a fixed attachment node, reuse CLVs across a connected walk of candidates —
  `move_pruned_subtree` :1000–1244). This is **the same quantity** EvolMoves' `scoreCarriedEdgeSub`
  computes (`pruneGraftCarriedLogSub` → `makeTKFLogLikelihoodComponents(...).logSub`, the full-tree
  substitution logSub of the carried regraft) — not a different or richer score; both are the full
  Felsenstein substitution likelihood of the carried regraft at a point split.
- Selection ∝ likelihood × **edge length**: `choose_MH(0, PrL)` (:1532),
  `PrL[i]=Pr[i]·branch_length` (:1524; the uniform-along-edge placement Jacobian, :1419–1455).
  `choose_MH` (choose.H:135) is MH-within-Gibbs (Redelings-Suchard) — current index kept with
  correct prob.

## 2. Proposal tempering — NONE beyond MC3 heat
- The only exponent is `get_beta()`, the Metropolis-coupled **chain** heat, via
  `heated_likelihood()=pow(likelihood,beta)` (context.cc:575). On the **cold chain β=1 the
  attachment weight is the true, untempered likelihood** (near-deterministic over a wide
  likelihood range); hot MC3 rungs flatten it only as a side-effect.
- **No separate/tunable proposal temperature** — no `beta_proposal`, no `pow(score,T)`. Unlike
  our `--reattach-attach-beta` (`exp(β·s_sub)`) lever.

## 3. Pendant / alignment — POINT by default, marginal only optionally + at accept
- Pendant length: a **single sampled fraction** `U~uniform` along the edge (:842), reversibility
  via the analytic length Jacobian (not a marginal).
- Alignment default (`sum_out_A=false`, `spr_sum_out_A` default 0.0 :1473): **carries/extends the
  existing homology** (`preserve_homology`, :879) → score is a **single fixed alignment's**
  substitution likelihood, NOT a Forward sum. Dev comment (BDR 05/18/2025, :1352–1378) notes
  they'd ideally score a full per-edge probability / new alignment but currently don't, and flags
  the homology-extension as a possible reversibility concern.
- Opt-in `sum_out_A=true`: `Pr=heated_probability/A_sampling_pr` (:1121) — an importance ratio
  from a resampled 3-way alignment (`pr_sum_out_A_tri`, sample-tri.cc:324). Off by default.
- The **final accept step always sums over alignments** at the attachment via a 3-way Forward DP
  (`run_dp()`, :1265; `tri->choose()`).

## 4. Hastings — MH-within-Gibbs ratio × from-scratch reverse re-score × RS length correction
`SPR_accept_or_reject_proposed_tree` (:1265): forward `rho[0]=len·choose_MH_P(0,C,PrL)` (:1320),
reverse `rho[1]=len·choose_MH_P(C,0,PrL2)` where **PrL2 is recomputed by re-running the whole
attachment search from the proposed tree** (:1306) — the reversibility mechanism. Final accept
`choose_MH(0, Pr)` with `Pr[i]=heated_probability(tree_i)·rho[i]` inside the 3-way DP, plus the
Redelings & Suchard (2007) Appendix-A n4/n5 sequence-length correction (:528, sample-tri.cc:527).

## Comparison to reattachMTM / BMTR (the mixing-relevant deltas)
**CORRECTION (Ian, 2026-07-13):** an earlier draft claimed BAli-Phy scores by the "FULL Felsenstein
likelihood" while EvolMoves scores by a "carried-logSub SURROGATE (a component)", implying different
quantities. **That was wrong.** `scoreCarriedEdgeSub` → `pruneGraftCarriedLogSub` (mcmc.ts:2810) computes
`makeTKFLogLikelihoodComponents(params)(carriedRegraft).logSub` = the **full Felsenstein substitution
log-likelihood of the whole regrafted tree** (all columns, all branches, carried alignment) — the SAME
quantity as BAli-Phy's `heated_likelihood()`. "Surrogate" is accurate only relative to the full MARGINAL
(`deferredWeight` = +indel +∫pendant-alignment +∫split), which BAli-Phy also does NOT use at PROPOSE time
(it marginalises the alignment only at ACCEPT, via the 3-way DP).

| axis | BAli-Phy (cold chain) | EvolMoves SPRA/SPR/reattachMTM |
|---|---|---|
| candidate set | all branches (global) | all branches — same |
| candidate SELECTION score | full Felsenstein substitution logSub of the carried regraft (point split) | `scoreCarriedEdgeSub` = **the SAME** full-tree substitution logSub (carried, geometric-midpoint split) |
| proposal temperature | **none (β=1)** → near-deterministic best edge | **tunable `exp(β_attach·s)`, default 0.1 → flatter** ← the real difference |
| edge weighting | ∝ likelihood **× edge-length** (uniform-placement Jacobian) | `β·logSub`, **no edge-length factor** (split u proposed separately) |
| split point | samples U~uniform along the edge | fixed geometric midpoint u=0.5 |
| alignment marginal | at ACCEPT only (3-way DP) | at ACCEPT (AlignNodes / deferred RB); the MARGINAL `deferredWeight` also available as a BMTR MTM WEIGHT — a lever BAli-Phy lacks |
| alignment at accept | 3-way Forward DP | AlignNodes / deferred RB |

**The mixing-gap driver (corrected):** it is NOT a score difference — the two proposals score edges by the
SAME full-tree substitution logSub. The real drivers are (1) TEMPERING (β=1 vs default 0.1: our flatter
proposal proposes the single best edge less often → lower acceptance), and secondarily (2) the edge-length
weighting + U-vs-midpoint split. The β-sweep confirms (1): β 0.1→0.3 lifts topology acceptance 1.32→1.65 %,
β=0.5 regresses (`doc/findings/topology-mixing-gap-2026-07-13.md` §5). Note both proposals could be improved
by scoring with the MARGINAL (`deferredWeight`: +indel +∫pendant-align +∫split) instead of the point
substitution logSub — a lever EvolMoves has (the BMTR deferred-pendant weight) and BAli-Phy does not.

`refs.bib`: Redelings & Suchard (2007) is the cited SPR/alignment-resampling source.
