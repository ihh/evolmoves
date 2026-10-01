# MixDom engine port — plan + slice specs (2026-10-01, task #81)

MixDom (`--sample-mixdom`, `\secref{mixdom}`) — the 10th §A0 plugin, a generalised Phylo-HMM that owns
BOTH likelihood factors via a 1-D O(L²) partition Forward over ψ-ordered columns. The largest §A0 port;
done in gated slices. Comprehensions: workflows `wf_67771784-060` (MixDom) + `wf_ec92a55a-e74`
(withIndelOrdering); their journals have the full item-level specs.

## Slice 1 — SHIPPED (commit df81fa78, bit-identical)

The fixed-param O(L²) partition-Forward LIKELIHOOD over the BuildMSA column order. The pure DP
(`crate::mixdom::mixdom_forward_log_z`) was already a faithful f64 port; slice 1 ported `mixdomPrecompute`
to `engine.rs mixdom_forward_logz` (per-domain Felsenstein `logU` via build_felsenstein_params +
column_log_prob_probspace on each RAW Q=build_gtr_q(exch,freq,false); per-branch TKF91 cond via the new
`tkf92::tkf91_cond_log_transition`; root singlet; per-column TKF types + profile ids). **Branch-sum-order
landmine FIXED**: both tiers iterate branches in canonical ascending-BranchKey order (TS mixdomPrecompute
`[...tree].sort((a,b)=>a-b)`; engine `keys.sort_unstable()`). Gate §A0-MixDom-A (engine vs TS
`mixdomForwardLogZ`, Δ=0.00e+0 DNA/protein/protein-8, ndom=2 F=1). 48 MixDom TS tests stay green.

## MixDom is FIXED-TOPOLOGY v1

Only ALIGNMENT moves (align_branch/node/subtree) + branch-length moves (treeScale/branchSlide; keep the
branch SET so ψ carries unchanged) run. No topology moves. ψ is branch-keyed. This bounds slices 2–4.

## Slice 2a — the ψ-ordered scorer `mixdom_column_order` (NEXT)

The order-AGNOSTIC `mixdom_forward_logz` (slice 1) uses build_msa (all-ins-before-all-del, ignores ψ) — NOT
the ordered target. Port `ts/substmodels/mixdom-colorder.ts mixdomColumnOrder(history, ψ)`: BuildMSA's
column-emission with TWO changes — (1) each node's state path comes from ψ oriented anc→desc (`ordering.get(m,n)`,
m=Anc, n=Desc; root row = `[S, I×seqLen, E]`); (2) leader-selection postorder uses LEAF-LABEL canonical child
order (children ranked by least descendant-leaf NAME, bottom-up) — NOT Tree-Set/max-node. Then
`mixdomForwardLogZForOrdering = mixdom_forward_log_z(mixdom_column_order(h,ψ))` (feed the ψ-ordered columns
through the SAME precompute). **Needs leaf NAMES in the engine** (the base HistoryData wire lacks them — add a
`leaf_names: Vec<(Node,String)>` to the mixdom wire or a separate gate arg). Column loop: leader = first
leaf-label-postorder node whose next state is I (else root); stack from leader, advance k; M/I ⇒ add to column
+ advance j; non-D ⇒ push children. Gate: engine == TS `mixdomForwardLogZForOrdering(h, params, ψ)` for a
fixed ψ (sample one via SamplePaths), bit-identical.

## Slice 2b — the withIndelOrdering seam + engine SubFactor (owns both factors)

ψ = BranchPaths = `Vec<(BranchKey, Vec<u8>)>` (the engine's sample_paths return type), slot `indel.ordering`,
stored canonical lo→hi. Net-new:
- **EngineState.psi** resident (optional; absent ⇒ byte-identical). Seeded ONCE at construction via
  `sample_paths(whole tree, root=canonical_root, h, λ,μ,r)` — NOTE TS `sampleOrdering` passes `history.tree`
  (Set order) to SamplePaths; the per-branch traceback draws are independent but the rng STREAM order is
  tree-iteration order — resolve the order hazard (canonical vs Set) like slice 1.
- **resampleOrdering** term-op (kind mh): canonical-sorted branches, pick idx (1 rng), `logQold =
  log_sampled_paths_prob({bk},root,h,oldψ,params)` [rng-free, FIRST], `(drawn,logQnew)=sample_paths({bk},…)`
  [rng], newψ = oldψ with bk replaced; opLogHR = logQold − logQnew; runner adds target Δ =
  orderedLogLik(h,ψ') − orderedLogLik(h,ψ). Independence sampler.
- **reconcile_ordering** inside the align moves: carried(bk) = oldTree.has(bk) AND sameBranchAlignment (same
  seqLen(lo),seqLen(hi) AND identical pairwise pairs). FORWARD over H'.tree: carried ⇒ copy old path (free);
  else sample_paths({bk}, canonical_root(H'), H', params), logHR −= logQnew. REVERSE over H.tree: each
  non-carried bk, logHR += log_sampled_paths_prob({bk}, oldRoot, H, oldψ, params). = the rjMCMC dim matching.
- **owned-base subtraction (#237)**: on an align move the engine already computes logHR_align with base TKF92
  (new_ll/cur_ll = decoupled base = log_sub + log_indel). ADD psiHR + (losNew − losOld) where los =
  orderedLogLik(H,ψ) − baseOwnedLL(H); baseOwnedLL = full base TKF92 (owns both). The base(H')−base(H) in
  logHR_align cancels baseOwnedLL ⇒ targets exp(mixdomScore) joint with ψ. For term-ops/logL readout the
  override returns the FULL orderedLogLik (NO subtraction — the subtraction is ONLY in the align hook).
- **SubFactor::MixDom** (owns substitution + indel); engine_move_chain integration + a mixdom wire arg.
- Gate §A0-MixDom-B/1: a treeScale+branchSlide+alignBranch+resampleOrdering chain (train moves OFF) == runMCMC
  {mixdomOrderedTarget}, final MSA + ψ + BL bit-identical.

## Slice 3 — mixdomSegmentPosteriors (FB) + holmesRubinMixDomEStep

`mixdomSegmentPosteriors` (reuse `mixdom_block_dp`): forward F/Fbar + backward β̄ (β̄(L)=log(1−κ)) → per-column
γ_d(j) (difference-array column scatter), E[D], E[n^dom]. `holmesRubinMixDomEStep` — DISTINCT from the ported
`holmes_rubin_mixture_estep`: prep_class WEIGHT 1 (γ supplied externally), branch weight `wB = γ_d(j)·exp(
br.scale − cc.logZ_d)` (applies 1/U(j,d) EXPLICITLY per column per domain — the i.i.d.-mixture γ_c/Z
cancellation does NOT hold). Root = chooseRoot (HR inside-outside) NOT max-id. Value gates vs TS.

## Slice 4 — the 6 train moves + paramPrior + slot codec

mixdom.* RealArray slots (freq ndom×A / exch ndom×A(A−1)/2 / indel ndom×2 / kappa [κ] / nu ndom). Moves:
mixdomFreqGibbs (uniformization-Dirichlet sub-simplex block), mixdomExchGibbs (conjugate-Gamma block),
mixdomNuGibbs (full Dirichlet), mixdomKappaMainGibbs (Beta), + 2 indel scalar slides (κ/rate). All
data-informed MH with the reverse-E-step firewall (recompute at proposed). ORDER load-bearing for selectMove
rng. Adaptation fires at iter 99 (Freq S+K, Exch K) ⇒ gate at N>99. Gate §A0-MixDom-B/2: the 6 ops ON ==
runMCMC, final slots + ψ + MSA bit-identical.

## Landmines (both comprehensions)

- Branch-sum order (slice 1 fixed; recurs in reconcile/E-step — canonicalize).
- TWO roots: max-id (forward/precompute/column-order) vs chooseRoot (HR E-step inside-outside).
- RAW non-unit-rate Q (normalize=false; ρ_ij=S_ij in uniformizationAlpha).
- Two sampleGamma rng variants (gtr sample_gamma_dirichlet CLAMPED for Nu/Freq; block_gibbs sample_gamma_block
  UNCLAMPED for Exch + sampleBeta κ).
- getClassWeight-analogs: logNotext = log(1−Σ_g ext) (block-close complement); match the Σ exactly.
- The existing `crate::mixdom::mixdom_forward_log_z` is bit-identical f64 (the 1e-3 is the WGSL f32 tier only).
