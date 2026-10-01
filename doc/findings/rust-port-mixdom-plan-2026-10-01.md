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

### Slice 2a — SHIPPED (commit e5cfd80a, bit-identical + discriminating gate)

`mixdom_column_order` + `mixdom_forward_logz_ordered` in engine.rs; wasm
`engine_mixdom_forward_logz_ordered(history, mixdom, psi_json, leaf_names_json)`. Gate §A0-MixDom-2a: 3
standard fixtures Δ=0.00e+0 + a DISCRIMINATING fixture (siblings Z,A share a P-gap, 'A'<'Z' but Z first in
Newick ⇒ smaller node id) where the leaf-label postorder swaps the insert columns vs BuildMSA: zOrdered ≠
zBuild (Δ=4.7e-3) AND zEng == zOrdered Δ=0.00e+0 (the engine's leaf-label-postorder + ψ-orientation validated).

### Slice 2b — DERIVED IMPLEMENTATION SPEC (the exact engine port)

THE TELESCOPING (proven): the MixDom align-move accept is
`(log_h2−log_h1) + (log_rev−log_fwd) + psiHR + (mixdomOrdered(H',ψ') − mixdomOrdered(H,ψ))`.
The base `logSub+logIndel` of the decoupled realign CANCELS the `−baseOwnedLL` in los, so the engine NEVER
computes base logSub/logIndel for a MixDom align move — it swaps `new_ll` (base) for `mixdomOrdered(H',ψ')`
and carries `cur_ll = mixdomOrdered(H,ψ)`. (Derivation: TS `buildAlignProposal` logAccept =
logHR_align(base, incl. base target Δ) + priorDelta + hookLogHR, hookLogHR = psiHR + (losNew−losOld),
los = mixdom − baseOwned, baseOwned = base logSub+logIndel = the base target Δ ⇒ they telescope.)

RNG ORDER (from TS `buildAlignProposal`): align-proposal draws (branch pick, SamplePaths fwd, AlignNodes
SMIDE traceback) → `reconcileOrdering` fresh draws → accept draw `log(rng())`. The engine's align_branch_move
must insert reconcile BEFORE its existing accept draw.

ψ SEED rng-order (crux): TS `sampleOrdering` = `SamplePaths(rng, history.tree, canonicalRoot, h, baseParams)`
iterates `history.tree` in SET order (NOT sorted). Per-branch AlignTraceback consumes a VARIABLE #draws ⇒ the
branch ORDER changes the actual ψ values, not just the stream position. `serializeHistory` emits `edges` in
`h.tree` Set order, so the engine MUST seed ψ iterating `d.edges` in ARRAY order (= TS Set order), NOT the
canonical-sorted / HashSet order. Seed at construction (consuming chain rng) so the engine stays in lockstep
with TS runMCMC's sampleInitial; the gate (chain vs runMCMC) catches any desync.

RECONCILE for alignBranch: only the picked (u,v) branch changes alignment ⇒ it is the ONLY non-carried
branch. So reconcile = fresh `sample_paths({(u,v)}, canonical_root(H'), H', base)` (logQnew) + reverse
`log_sampled_paths_prob({(u,v)}, canonical_root(H), H, oldψ, base)` (logQold); psiHR = logQold − logQnew;
ψ'(u,v) REPLACES oldψ(u,v) (a fresh interleaving of the NEW homology — NOT phi_mx). No iteration-order
dependence (1 non-carried branch). canonical_root for reconcile (TS reconcileOrdering uses canonicalRoot),
distinct from the align proposal's root `u`.

ENGINE STRUCTURE: `MixDomResident { params: MixDomParamsR, leaf_names: FxHashMap<Node,String>,
psi: Vec<(BranchKey,Vec<u8>)>, w_resample: f64 }`; EngineState field `mixdom_term: Option<MixDomResident>`
(name avoids the existing `mixfrag`). new() param + ψ-seed + cur_ll = mixdom_forward_logz_ordered(H, ψ) +
FIXED-TOPOLOGY guard (ALLOWS align_branch/node/subtree + treeScale/branchSlide; REFUSES topology w_prune_graft/
reattach/nni/nnia + Mode-2 dated-topology; sub.mix trivial — MixDom carries its own domain mixture). The
resident q/pi = baseParams.sub (positional q/pi); lambda/mu/r = baseParams.indel (positional). resampleOrdering
axis = 88. Mutual-exclusivity with the other sub-owners. wasm trailing `mixdom_json` carries
`{kappa_main, dom_dist, domains:[...], leaf_names:[[node,name]], w_resample}`.

### Slice 2b — SHIPPED (bit-identical, gate §A0-MixDom-B/1)

`MixDomResident { params, leaf_names, psi, w_resample }` + `EngineState.mixdom_term`; `new()` seeds ψ at
construction (whole-tree `sample_paths` over `d.edges` ARRAY order = TS Set order, stored canonical) + sets
`cur_ll = mixdom_forward_logz_ordered(H, ψ)` + the FIXED-TOPOLOGY guard. `align_branch_move_mixdom` (the
telescoped realign + ψ reconcile) + `apply_score_accept_mixdom` (treeScale/branchSlide target = ordered
forward) + the `resampleOrdering` term-op (axis 88). wasm `mixdom_json` trailing arg (`MixDomTermWire` +
`parse_mixdom_resident_json`) threaded through `engine_move_chain` + `engine_handle_new` (77 TS call-sites +
23 decls patched with `''`/`mixdomJson: string`). `MoveChainOut.final_psi` for ψ parity.

Gate §A0-MixDom-B/1 (treeScale+branchSlide+alignBranch+resampleOrdering vs runMCMC {mixdomOrderedTarget},
N=60, DNA-4/protein-6/protein-8): **mtMismatch=0, accMismatch=0, maxHRΔ=0.00e+0, final MSA + ψ + branch
lengths all bit-identical** (pwMismatch=0, psiMismatch=0, maxBLΔ=0); non-vacuous (alignBranch 13/11/10,
resampleOrdering 12/17/17 fired, ~49/50 accepts). 26 cargo engine tests green.

**DEFERRED-BY-NAME (slice 2b scope = alignBranch, per the plan's gate):** MixDom × **alignNode /
alignSubtree** — their reconcile realigns MULTIPLE branches, so the fresh-sample loop iterates the
proposed-history branch set and re-introduces the Set-order hazard (the single-realigned-branch alignBranch
has no such hazard). `new()` guards `w_align_node==0 && w_align_subtree==0` for MixDom (loud). The telescoping
derivation applies uniformly, so the extension is the reconcile-over-many-branches machinery + a canonical
iteration order — a follow-up slice.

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
