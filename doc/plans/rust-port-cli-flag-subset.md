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
- **§X1 (#92) — banded envelope (`--band-width <finite>`).** FOUNDATION: threads a guide pair + envelope into
  the engine's realign/reattach forwards. Unblocks §X2/§X3.
- **§X2 (#93) — minimalRealignEnvelope (`--minimal-realign-envelope`).** The F2.10 pin machinery
  (`crossTopologyPersistentPinColumns` + the minimal-pins envelope, symmetric fwd/rev). Reaches the DEFAULT
  reattachMtm. Builds on §X1 envelope threading.
- **§X3 (#94) — local envelope (`--local-envelope`).** The `uniformAdmissibleProposeEnvCoords` anchor-draw +
  windowed realign + the `log q(env)` HR term, on alignSubtree. Builds on §X1.
- **§X4 (#95) — adaptMoveWeights (`--adapt-weights`).** ESJD/RF² per-class reweight at the iter boundary.
  Independent of envelopes.
- **§X5 (#96) — 4 unported moves (`--weight-{slice-branch,slide-node,slide-node-align,spra}`).** sliceBranch
  (log-slice branch Gibbs), slideNode, slideNodeAlign (realigning), pruneGraftAlign/SPRA (realigning K=1).
  SPRA/slideNodeAlign reuse the §X1 realign forward. selectMove `total` must include their weights.

## §X1 implementation plan (from the scoping workflow `wf_f6525bf9-8d2`)
The enveloped forward + banded-envelope builder ALREADY exist in the crate
(`rust/src/smide_probspace.rs:387 build_probspace_forward_matrix_enveloped`,
`rust/src/envelope.rs:144 make_alignment_banded_envelope` — mirrors `ts/envelope.ts` AlignmentBandedEnvelope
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
