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
  substitution likelihood**, raised to the chain heat β. NOT a surrogate; made cheap by
  incremental CLV caching (peel to a fixed attachment node, reuse CLVs across a connected
  walk of candidates — `move_pruned_subtree` :1000–1244). This is the analogue of our
  carried-CLV scorer BUT it scores the **full** likelihood, not a component.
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
| axis | BAli-Phy (cold chain) | EvolMoves reattachMTM |
|---|---|---|
| candidate set | all branches (global) | all branches (`enumerateAttachmentCandidates`) — same |
| candidate score | **FULL Felsenstein likelihood** (CLV-cached) | **carried-logSub surrogate** `scoreCarriedEdgeSub` (a component) |
| proposal temperature | none (β=1 cold) → near-deterministic best edge | tunable `exp(β_attach·s)` (flatter) |
| pendant | point fraction + length Jacobian | marginal (`deferredWeight`) or sampled |
| alignment in score | fixed/carried (default) | full pendant marginal (deferred move) |
| alignment at accept | 3-way Forward DP | AlignNodes / deferred RB |

**Two candidate explanations for the mixing gap, now testable with the frozen fixtures:**
(1) our SURROGATE (carried-logSub) is a worse edge-ranker than the full likelihood — but on
    globins-{7,13,15} it has Spearman ≈0.99 vs the exact true marginal, so at least there it is
    a near-perfect ranker; need the MISS cases to see where it breaks.
(2) our proposal is TEMPERED (β_attach flatter) whereas BAli-Phy's cold proposal is the sharp
    untempered likelihood — a flatter proposal proposes the single best edge less often. Whether
    sharper is better is exactly what the frozen true posteriors + a tempering sweep can measure.

`refs.bib`: Redelings & Suchard (2007) is the cited SPR/alignment-resampling source.
