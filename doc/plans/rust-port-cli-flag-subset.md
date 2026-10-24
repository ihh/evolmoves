# Rust-port §X — CLI-flag-reachable faithful-port subset (Phase 1 close-out)

**Status:** ACTIVE (started 2026-10-05). **Decision:** Ian chose "port the CLI-flag subset now" after Audit 4
(`doc/findings/rust-port-config-faithfulness-audit-2026-10-04.md`) confirmed **0 CLI-default divergences** and
enumerated the non-default faithful-port gaps. This plan ports the behaviors reachable via a real CLI flag;
the programmatic-only trio (`reattachRealign:false`, `betaPower<1`, `minimalEnvFlankErode`) is deferred to the
#82 native runner with refuse-or-port guards.

Each increment is adversarial-review-gated, validated 4/6/8-taxon × DNA/protein, to **0.00e+0** (machine-
precision residual is a canary — diagnose to exact 0, never defer). Every change stays **byte-identical at the
CLI default** (the default selects the engine's existing hardcoded behavior).

## Increments
- **§X1 (#92) — banded envelope (`--band-width <finite>`). ✓ DONE (commit 59394aee).** Threads `band_width`
  (default Infinity ⇒ full ⇒ byte-identical) + the per-move guide pair + the reverse membership guard into
  the realign/reattach forwards (via the in-crate `build_probspace_forward_matrix_enveloped` /
  `make_alignment_banded_envelope`). Gate: 6 realign moves × 3 fixtures × 2 mixtures (1cls/+Γ) @ bandWidth=8 =
  36/36 maxHRΔ=0.00e+0 non-vacuous; full suite 552/552 (Infinity no-regression). Adversarial-review-gated.
  **Deferred-by-name:** dated×band Mode-2 gate (same `prune_graft_align_forward` guide/band code as the
  Mode-1-validated movers; `l_mn` affects only the unbanded triad midpoint; §29 validates the dated move at
  Infinity) — close it when the native runner (#82) exists or if a dated finite-band config is prioritized;
  the `a_mx` Infinity-default perf nit → #32. This is the envelope FOUNDATION for §X2/§X3.
- **§X2 (#93) — minimalRealignEnvelope (`--minimal-realign-envelope`). ✓ DONE.** The F2.10 pin machinery
  (`cross_topology_persistent_pin_columns` + the minimal-pins envelope via `make_minimal_realign_band`,
  resolved PER FRAME fwd/rev off the INVARIANT attachment ⇒ symmetric ⇒ DB-preserving) threaded through
  `prune_graft_align_forward` + the two new LAST wasm args `minimal_realign_envelope` / `minimal_env_flank_erode`.
  Reaches reattachMtm (core-moves.ts:259 `?? false`) + nniAlign (:329 `?? true`); SPRA (:187) is §X5.
  **The DECOUPLING (the crux):** TS forces the realign-proposal edge-peel OFF under minimal
  (`usePeel`, mcmc-runner.ts:3068, `buildMinimalEnv===undefined` conjunct) but KEEPS the WEIGHT carried-CLV
  shortcut ON (`useFastLogSub`, :3141, no such conjunct). The engine splits them into independent base gates:
  `use_edge_peel = single_enough && !minimal_realign_envelope`; `use_fast_logsub = single_enough &&
  gy94.is_none() && indel_factor.is_rates()`.
  **Scope note (expansion over this plan):** `minimalEnvFlankErode` — listed above as "defer to #82" — is
  INTRINSIC to `cross_topology_persistent_pin_columns` (the discriminating-pin erosion), so §X2 PORTED its
  machinery + validated it (not just deferred the CLI exposure). It stays NOT-CLI-reachable (no flag), so the
  #82 native runner still owns deciding whether to expose it; the engine side is done. FAITHFUL detail: TS
  threads `minimalEnvFlankErode` ONLY for reattachMtm (:260), never nniAlign/SPRA — so `nni_move_impl`
  hardcodes flankErode=0 (the dated `time_valid_slide_move` + the standalone export pass `false, 0`).
  Gate (`engine-logsub-parity.test.ts` `describe('§X2 (minimal-realign envelope)')` + `§X2 (GY94 × minimal
  env)`): reattachMtm (uniform + likelihood) + nniAlign × 4/6/8-taxon × DNA/protein × {1cls, +Γ, +I+Γ} =
  27 parity tests @ 0.00e+0, + NON-VACUITY (minimal on/off differ), + FLANK-ERODE (flank 0-vs-2 differ on
  reattachMtm), + nniAlign-ignores-flankErode faithfulness, + GY94×minimal (both-fast-paths-OFF + codon
  ObsTable, 3 tests @ exact 0.00e+0). 33 §X2 tests green; full suite no-regression (Infinity). One
  faithfulness fix en route (nni flankErode=0). Adversarial-review-gated (no reachable divergence; 2
  named coverage gaps [+I+Γ, GY94×minimal] CLOSED in-increment). Builds on §X1 envelope threading.
- **§X3 (#94) — local envelope (`--local-envelope`). ✓ DONE.** The F2.10 uniform-2-anchor env-coord
  proposal on alignSubtree. A new LAST wasm arg `local_envelope` (false ⇒ byte-identical §X2). engine.rs:
  `band_env` gains a `box_coords` BOX ARM (a `LocalAlignmentEnvelope` = inner `AlignmentBandedEnvelope` on the
  sub-box + outer `StatePathEnvelope(MostProbableStatePath)`, built EVEN at bandWidth=Infinity ⇒ confinement
  is the MPSP), so `band_env` now returns `Option<Box<dyn Envelope>>` and `build_fwd_matrix`/
  `reverse_path_in_band` take `Option<&dyn Envelope>`. `align_subtree_move`: the conditional single-rng anchor
  draw (port of `uniformAdmissibleProposeEnvCoords` — ONE `child.random()` iff ≥2 admissible columns, else
  ZERO) + the `log q(env)` Hastings fold (port of `uniformAdmissibleLogEnvCoordsProposalProb`, `.dln()`).
  `split_and_align`/`log_split_and_align_prob` resolve the box PER FRAME via the relay proxy (STD, port of
  MakePairGuide L1062-1064); the rewind DEG arm resolves it frame-independently (port of
  GetPairwiseEnvelopeCoordinates). **★ THE FOLD-ORDER CANARY (adversarial-review finding, fixed):** TS folds
  `(envRev − envFwd)` into logHR BEFORE the SamplePaths+target term (ts/mcmc.ts:2377 then :2398); IEEE
  addition is non-associative, so the engine MUST fold in the same order `(P + E) + RFT` or the iters where the
  admissible count differs between the guide and h' (`E ≠ 0`) diverge by ~1 ULP. Gate
  (`engine-logsub-parity.test.ts` `describe('§X3 (local envelope)')`): alignSubtree localEnvelope=true × 4/6/8-taxon
  × DNA/protein × {1cls, +Γ} = 6 parity tests @ 0.00e+0 (final MSA bit-identical, the draw fires 13×/chain) +
  a NON-VACUITY test on a SIMULATED (populated-internal) history (`parseTreeAndMSA` gives empty internals ⇒ the
  admissible draw is vacuous on the CASES fixtures; a simulated history populates internals ⇒ the box FIRES +
  confines) asserting localEnvelope true ≠ false (seed sweep-picked so ≥1 iter has `E ≠ 0`, exercising the
  fold-order canary) AND both match runMCMC @ 0.00e+0. Adversarial-review-gated (1 real find = the fold-order
  reassociation, fixed; 9 other vectors clean). Builds on §X1 envelope threading.
  **Deferred-by-name:** the separate Rust-unit LocalAlignmentEnvelope.visits test from the gate plan (subsumed
  — the now-firing MCMC non-vacuity exercises the same inside/outside dispatch end-to-end at 0.00e+0).
- **§X4 (#95) — adaptMoveWeights (`--adapt-weights`). IN PROGRESS.** Diminishing-adaptation (Roberts &
  Rosenthal 2007) retuning of the WITHIN-class move weights `m_i` at `(iter+1)%interval==0` boundaries
  (interval default 200, gain0 0.4, `gain=gain0/(1+0.1·count)`); `C_class` is NEVER adapted. Scoping workflow
  found §X4 is MATERIALLY LARGER than §X1–§X3 and LOPSIDED, so it is DECOMPOSED (named, not a scope cut):
  - **§X4a — `objective:'esjd'` (the CLI DEFAULT), `C_class=1`. ✓ DONE.** The self-contained adaptation controller:
    an `AdaptState` (active moves in mwInitial order, raw `m_i`=mwCur, per-class grouping + fixed class
    totals, per-move `esjd`/`prop` accumulators), per-step ESJD = `(cur_ll + log_prior_full())` jump² (reuses
    the EXISTING full-prior — NOT `current_log_target` which is a subset; dT=0 exactly on reject), the
    boundary trigger + `reweight_moves_by_esjd` port (`floorFrac=0.1, clampLo=0.7, clampHi=1.4`, `factor=
    clamp(exp(gain·ln(max(ratio,1e-12))),0.7,1.4)`, within-class floor+renormalise; single-member class STILL
    returns true ⇒ `mwAdaptCount++`), the effective-weight rebuild into the SAME `self.w_*` fields selectMove
    reads next iter, and `esjd`-objective window reset. NO new rng (weight changes deterministic; a ULP flips
    a `sel<acc_w` ⇒ selection desync — so sum order / iteration order / `count` timing are the canaries). NO
    new DP, NO diagnostics subsystem. Threaded as a new `adapt_json` wasm arg (empty ⇒ `adapt=None` ⇒
    byte-identical) + `final_move_weights`/`move_weight_adapt_count` in MoveChainOut. **DO FIRST.**
  - **§X4b — `objective:'mixed'` (opt-in, `--adapt-objective mixed`). ✓ DONE.** Ports a whole
    trace-diagnostics stack the engine LACKS: RF/bipartitions (leaf-id keyed, RF-invariant vs TS by-name) +
    `buildStructureSignatures` (historySplits by max-id root + per-leaf-pair aligned-pair sets from BuildMSA)
    + `distanceTraceESS` (Geyer positive-sequence, strided, byte-order-sensitive) + `windowedStructureESS`
    (Jaccard aln + integer topo distance) + `mixedAdaptScores` + a bounded History-signature ring (cap 200,
    CUMULATIVE window — NOT reset) + per-accepted-topology `rf²` accumulation. "Comparable to a medium kernel
    port, larger than X1–X3 combined." **DO SECOND, on X4a's controller.**
    GATE (`engine-logsub-parity` `describe('§X4a …')`): a mixed-move chain {alignSubtree,alignBranch,alignNode
    (alignment), reattachMtm,nni (topology), treeScale,branchSlide (branchLength)} under `adaptMoveWeights:true,
    objective:'esjd', interval=20, gain0=0.4` × 4/6/8-taxon × DNA/protein, N=120 (>5 adaptations; >99 so the
    σ-boundary cross-checks decoupled): 0 sel/acc mismatch, maxHRΔ=0.00e+0, final MSA bit-identical,
    `move_weight_adapt_count === result.moveWeightAdaptCount` (=6), AND `final_move_weights` bit-identical to
    the runner's adapted `mwCur` (per-move `.toBe`); + NON-VACUITY (adapt on≠off: selection reshaped,
    weightsMoved, adaptCount>0). 4 §X4a tests green; full engine-logsub-parity no-regression; mcmc.test 24/24.
    **Adversarial-review-gated: CLEAN on all 10 in-scope vectors** (order/ESJD-dt/trigger/reweight-float/
    rebuild/no-rng/window-reset/default-off/mixed-refuse). No in-scope divergence.
  - **§X4c — defer-by-name / thin add (review-named):** (1) **`classWeights ≠ 1 × adapt`** — the engine seeds
    `raw` from the EFFECTIVE weights (= m_i·C) and renorms to the effective class total; TS renorms the RAW
    m_i then re-multiplies by C_class. `C` factors out ALGEBRAICALLY but NOT bit-for-bit (float
    non-distributivity `Σ(C·x) ≠ C·Σx`), so C≠1 diverges by ULPs. The engine CANNOT detect C from the
    effective weights it receives ⇒ the refuse-or-port lives at the #82 native-runner boundary (which must
    thread the raw m_i + the `class_weight` map, or refuse adapt×classWeights). NOT CLI-reachable today (the
    CLI drives TS `runMCMC`, not the engine; the gate uses C=1). (2) **Mode-2 dated-move adaptation** —
    `timeValidSlide`/`-Mtm` (codes 54/55) are omitted from `parse_adapt` (their weights are derived, not
    EngineState fields), so a Mode-2 `--adapt-weights` run would adapt the topology class differently than TS;
    #82 owns refuse-or-port. (3) **Boundary contract:** `AdaptCfg` has NO serde defaults — the bridge MUST
    emit all four fields (`objective`/`interval`/`gain0`/`count0`) with TS's own defaults (200/0.4/0) when the
    config omits them. (4) `moveWeightAdaptCount0` continuation across replica blocks; `burnIn>0`
    multi-adaptation (engine has no `burnIn` param — the standing σ-adapt deferral, §15).
  Full scope: scoping-agent output (session eeb83292 task a6f11d987). Independent of envelopes.
- **§X5 (#96) — 4 unported moves (`--weight-{slice-branch,slide-node,slide-node-align,spra}`).** sliceBranch
  (log-slice branch Gibbs), slideNode, slideNodeAlign (realigning), pruneGraftAlign/SPRA (realigning K=1).
  SPRA/slideNodeAlign reuse the §X1 realign forward. selectMove `total` must include their weights.
  - **§X5a — SPRA (pruneGraftAlign, MT=95) + slideNode (96) + slideNodeAlign (97). ✓ DONE (bit-identical).**
    All route through `reattachMTMProposal {K:1, pendant:'inherited'}`. SPRA = `nni_move_impl` with NN-attach
    swapped for the SHARED cfgAttach (uniform/likelihood D3) + its OWN `spra_realign_only`/`spra_minimal_env`
    (TS `config.X ?? true`, serde-default TRUE; flank_erode hardcoded 0 — TS SPRA never threads it).
    slideNode/slideNodeAlign = pruneGraft/pruneGraftAlign under the DISTANCE-WEIGHTED attach
    (`propose_attachment_point_distance` + `distance_attach_log_hr` = TS `distanceWeightedAttachmentProposal`,
    `log Z_fwd − log Z_rev`; slideNodeAlign threads NEITHER realign flag ⇒ both off). Config arrives as ONE
    trailing wasm JSON arg `x5_json` (empty ⇒ byte-identical; `X5Cfg`/`parse_x5`), mirroring `adapt_json`.
    selectMove fold + cascade insert at TS BUILTIN_MOVE_TYPES positions (PGA after alignNode/before PG;
    slice/slide after branchSlide/before reattachMtm). GATES (`engine-logsub-parity` 2 describes): the
    isolated-move gate (4 variants: SPRA likelihood+CLI-default, SPRA uniform+full-env, slideNode reach=2,
    slideNodeAlign reach=2) × 4/6/8-taxon DNA/protein = 12 tests, maxHRΔ=0.00e+0, selection+accept+MSA+BL
    bit-identical, non-vacuous (14–26 accepts/60); PLUS a GTR×{SPRA-L,slideNodeAlign} gate (9 tests, N=100)
    that SAMPLES the generator so the likelihood-attach + realign emission must track the CURRENT folded Q —
    0.00e+0, the adversarial-review Finding-1 regression. **Adversarial-review-gated:** Finding-1 (SPRA
    likelihood attach scored at frozen base `scorer_q` not current `prop_q` → GTR divergence) FIXED (collapse
    to `prop_q` for attach+emission, matching `reattach_mtm`); Finding-2 (serde default false vs TS `?? true`)
    FIXED (default TRUE); Finding-3 (crash-vs-reject on unreachable binary-tree paths) deferred-by-name (same
    as the shipped `prune_graft_move`). mcmc.test 43/43, cargo engine 26/26, full parity no-regression.
    DEFERRED-BY-NAME: the 3 new topology moves are not in the §X4 adapt move-list (idx_of[96] sizing; not
    CLI-reachable for the engine + ungated).
  - **§X5b — sliceBranch (MT=98, branch-length log-slice Gibbs). ✓ DONE (bit-identical).** Reuses the slice
    sampler the CAT α-slice already validated (`slice_exponential1`/`slice_step_out`/`slice_sample`, engine.rs
    :11941, = ts/slice.ts; `f64::from_bits(1)` = Number.MIN_VALUE). `make_peeled_log_sub` = port of
    `makePeeledLogSub` (felsenstein.ts:536): Wu/Wv via `log_history_root_pswm` (gap-B-validated), static-column
    sum via `column_log_prob_probspace` rooted at `canonical_root` (the SAME kernel TS's shim calls), per-length
    combine via `ReversibleExp::log_exp_at` (P0.3 bit-identical) — the PEEL, not the full re-score (they differ
    ~1e-13 per ℓ, which the slice shrink comparisons would see). `slice_branch_move` draws from the CHAIN rng
    DIRECTLY (like treeScale/branchSlide, NOT a forked child): branch pick (1) → slice_sample on `log ℓ_b`;
    `g̃(t)=peel.evaluate(eᵗ)+indel_factor.log_indel(hT)+engine_prior(hT)+t` (constant param-priors cancel in the
    slice's offset-invariant comparisons ⇒ only the ℓ-dependent peel+logIndel+log_bl_prior matter). Gibbs
    (logHR=0, always accept). SINGLE-CLASS + FOLDED-generator v1: `EngineState::new` REFUSES sliceBranch (loud
    assert `w_slice_branch==0 || (sub.mix.is_trivial() && gy94/mutsel/raser/mixfrag all none)`) under a
    rate-mixture (+Γ/+I) OR a factor-override owner (GY94/MutSel/RASER sub, MixFrag indel) — whose TS
    peel/indel uses the BASE params.sub/base-TKF92 while the engine folds them into q/indel_factor (a SILENT
    branch-length divergence; adversarial-review Findings 1-2, run-analysis leaves these enabled ⇒ reachable;
    the widened guard converts silent-wrong → loud refuse, matching the RASER/MutSel align-move refusals).
    GTR/base/codon-base are FOLDED ⇒ supported; cargo `slice_branch_refuses_factor_override` (#[should_panic])
    locks the refuse. GATE (`§X5b (sliceBranch)`): 3 variants
    (no-prior, Exp(10) bl-prior [exercises log_bl_prior in g̃], GTR-sampled [the peel tracks the CURRENT folded
    generator]) × 4/6/8-taxon DNA/protein = 9 @ maxBLΔ=0.00e+0 (+ maxGtrΔ=0.00e+0), moveType+accept bit-identical,
    non-vacuous (branch lengths change). Full suite green; mcmc 43/43; cargo 26/26. Adversarial-review-gated.
    **§X5 (the CLI-flag-subset) is COMPLETE** — all four moves ported bit-identical.

## §X1 implementation plan (from the scoping workflow `wf_f6525bf9-8d2`)
The enveloped forward + banded-envelope builder ALREADY exist in the crate
(`rust/src/kernels/smide_probspace.rs:387 build_probspace_forward_matrix_enveloped`,
`rust/src/kernels/envelope.rs:144 make_alignment_banded_envelope` — mirrors `ts/envelope.ts` AlignmentBandedEnvelope
incl. the connectivity overrides); used today only by standalone wasm exports, never the engine chain. The
whole port = route them into the chain + supply the guide pair.

**Thread `band_width: f64` (default `f64::INFINITY`):** wasm_api.rs `engine_move_chain` (after
`realign_only_when_necessary`) + `engine_handle_new`; engine.rs `engine_move_chain` → `EngineState::new` →
new `EngineState.band_width` field → `step` destructure → the 7 move fns → the atomic fns. TS harness: add a
`bandWidth: number` arg to the `engine_move_chain?`/`engine_handle_new?` type decls and pass `Infinity` in
every existing call (byte-identical), finite in the new gate.

**The two atomic build sites** (`align_nodes` ~7605, `log_align_nodes_prob`'s internal reverse forward ~7670):
`if band_width.is_finite() { build_probspace_forward_matrix_enveloped(…, &make_alignment_banded_envelope(lm,
lxx, 5, STATE_D=3, &pair_xs, &pair_ys, band_width.round() as u32)) } else { build_probspace_forward_matrix(…) }`.
`smide_traceback` is UNCHANGED (get_log_f returns −inf for unwritten out-of-band cells ⇒ self-confines).
**Reverse membership guard (REQUIRED for DB at finite K):** in `log_align_nodes_prob`, when
`band_width.is_finite()`, walk `phi_mx` with cursors gx=gy=0 (M⇒gx++,gy++; I⇒gy++; D⇒gx++; S/E skip) and
AFTER each increment `if !env.visits(gx,gy,st) return NEG_INF` — BEFORE the x_odds scoring loop. No-op at
Infinity.

**Guide pair (band center), per move:**
- **DEG (in scope):** `align_branch_move` fwd = `oriented_pairs(&history, bk, u)` (pre-delete u→v=m→x); rev =
  `state_path_to_pair_align(&phi_mx)`. `align_node_move`-DEG fwd = `state_path_to_pair_align(&phi_ab)`; rev =
  `state_path_to_pair_align(&phi_ab_new)`. `align_subtree`-DEG: extend the `AsSplit` struct to capture
  `a_mx = oriented_pairs(&cur, make_branch_key(m,x), m)` at record time; fwd = that, rev = sampled phi_mx.
- **STD (MakePairGuide relay):** add `relay_k: Option<Node>`, `guide_msa`, `band_width` to `split_and_align` /
  `log_split_and_align_prob`. guide = `compose_pairwise(oriented_pairs(h_m, (m,k), m), get_pair(guide_msa,k,x))`,
  k = `relay_k.unwrap_or(bl(l,m)<bl(m,n)?l:n)`. Callers: `prune_graft_align_forward` (reattachMtm/SPRA/NNIA)
  passes `relay_k=near_far_endpoints(tree,x,l,n).0` fwd / `(h',x,i,k).0` rev + `build_msa` per direction;
  `align_subtree`-STD + `align_node`-STD pass `relay_k=None` (legacy bl pick) + `build_msa(cur)`.

**Axis orientation (landmine):** guide pairs are (mPos on x-axis = Lx = lm = seqm.len, xPos on y-axis = Ly =
lxx = seqx.len); `pair_xs = m-positions, pair_ys = x-positions`. Swapping mis-centers the band.

**Gate plan:** (1) Infinity byte-identity — the whole engine-logsub-parity suite stays 0.00e+0 (every call
passes Infinity ⇒ the FullEnvelope branch = the pre-port call) + a cargo test that a FULL-COVERING band ≡ the
full builder. (2) Finite-K parity vs `runMCMC` with matching `bandWidth` (e.g. K=10/20), built from the TS
PROBSPACE enveloped forward (`buildProbspaceForwardMatrixEnveloped`, NOT the ~1e-15-off log-space tier), per
realign move × 4/6/8-taxon × DNA/protein, 0 sel/acc mismatch, final MSA/BL/topology bit-identical, maxHRΔ=0.
Non-vacuity: K small enough the band confines (some reverse paths hit the −inf guard = structural rejects TS
also makes).

### Execution order (de-risk)
1. Plumbing + `align_branch_move` (DEG) banded + the guard → gate alignBranch finite-K + confirm Infinity 185/185.
2. STD relay in `split_and_align`/`log_split_and_align_prob` + `prune_graft_align_forward` + the other moves →
   gate reattachMtm/SPRA/nniAlign + alignNode + alignSubtree finite-K.

Full scope transcript: `subagents/workflows/wf_f6525bf9-8d2/journal.jsonl`.
