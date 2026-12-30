//! Length caps, `MoveCtx`, and the realign moves: alignBranch (+ owner variants), alignNode, alignSubtree.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

/// The proposal-length caps the runner applies to every move (ts/mcmc-runner.ts): the
/// `maxProposedNodeLen` FORWARD guard (`proposal_seq_cap = min(ratio·maxLeafLen, maxSeqLength)`;
/// rejects an over-length realign proposal before the O(L²) DP) and the POST-ACCEPT
/// `respectsLengthCap` (internal-node seqLen ≤ `length_cap = ratio·maxLeafLen`, all seqLen ≤
/// `abs_seq_cap = maxSeqLength`, all branch lengths ≤ `branch_length_cap = maxBranchLength`).
/// Derived ONCE from the INITIAL history's max leaf length (a chain constant), exactly as the
/// runner does.  `UNCAPPED` (all `Inf`) is the inert config for direct callers/tests.
#[derive(Clone, Copy)]
pub(crate) struct CapCfg {
    pub(crate) proposal_seq_cap: f64,
    pub(crate) length_cap: f64,
    pub(crate) abs_seq_cap: f64,
    pub(crate) branch_length_cap: f64,
}

impl CapCfg {
    pub(crate) const UNCAPPED: CapCfg = CapCfg {
        proposal_seq_cap: f64::INFINITY,
        length_cap: f64::INFINITY,
        abs_seq_cap: f64::INFINITY,
        branch_length_cap: f64::INFINITY,
    };
    /// Port of the runner's cap derivation (ts/mcmc-runner.ts): `lengthCap = ratio·maxLeafLen`
    /// over the INITIAL history's degree-1 (leaf) nodes; `proposalSeqCap = min(lengthCap, absSeqCap)`.
    pub(crate) fn from_initial(h: &History, ratio: f64, abs_seq_cap: f64, branch_length_cap: f64) -> CapCfg {
        // Config-validation reject paths (runner throws at setup — ts/mcmc-runner.ts:4241/4253/4258).
        // Setup-time (not hot-path); a bad cap config is a user error ⇒ fail loudly like TS.
        assert!(ratio >= 1.0, "maxInternalSeqLenRatio must be >= 1; got {ratio}");
        assert!(
            !abs_seq_cap.is_finite() || abs_seq_cap >= 1.0,
            "maxSeqLength must be >= 1; got {abs_seq_cap}"
        );
        assert!(branch_length_cap > 0.0, "maxBranchLength must be > 0; got {branch_length_cap}");
        let mut max_leaf = 0usize;
        for (&n, &len) in &h.seq_len {
            if degree(n, &h.tree) == 1 && len > max_leaf {
                max_leaf = len;
            }
        }
        let length_cap = ratio * max_leaf as f64;
        CapCfg {
            proposal_seq_cap: length_cap.min(abs_seq_cap),
            length_cap,
            abs_seq_cap,
            branch_length_cap,
        }
    }
}

/// Port of `ts/mcmc.ts maxProposedNodeLen`: max over the SAMPLED branch paths of the ancestor /
/// descendant lengths (M→both, D→ancestor, I→descendant).  Feeds the forward over-length guard.
pub(crate) fn max_proposed_node_len<'a>(paths: impl Iterator<Item = &'a [u8]>) -> usize {
    let mut max_len = 0usize;
    for path in paths {
        let (mut anc, mut desc) = (0usize, 0usize);
        for &s in path {
            match s {
                ST_M => {
                    anc += 1;
                    desc += 1;
                }
                ST_D => anc += 1,
                ST_I => desc += 1,
                _ => {}
            }
        }
        max_len = max_len.max(anc).max(desc);
    }
    max_len
}

/// Port of the runner's `respectsLengthCap`: `false` if any node's seqLen exceeds `abs_seq_cap`,
/// any branch length exceeds `branch_length_cap`, or any INTERNAL (degree≠1) node's seqLen
/// exceeds `length_cap`.  Applied post-accept to `h_prime` (a violating accept is flipped to
/// reject, the accept-draw already consumed — the runner keeps `outcome.logHR`).
// §I1 R4 — lengthCapRejections counter.  `respects_length_cap` is reached ONLY through
// `kernel_accept`'s short-circuit `accept_draw < log && respects_length_cap(...)` — ✔ 94 call sites,
// which since the unification is the ONLY place the expression is written — so it is evaluated ONLY
// on a raw MH accept; a `false` return is therefore EXACTLY TS's `if (outcome.accepted && !respectsLengthCap(...))`
// ⇒ `lengthCapRejections++` (mcmc-runner.ts:4593-4596).  A thread-local counter (wasm is single-threaded)
// in a counting WRAPPER counts it bit-exactly with ZERO change to the accept decision (the return value is
// unchanged ⇒ trajectory-neutral) and ZERO move-arm surgery.  Pure readout ⇒ firewall-safe (never feeds a
// move's rng/decision).  `engine_move_chain` resets it at loop start + reads it into the MoveChainOut.
thread_local! { pub(crate) static LENGTH_CAP_REJ: std::cell::Cell<usize> = std::cell::Cell::new(0); }
// ★★★ W5-57 — **THE PROPOSAL-LEVEL READOUT** (port-debt row H-9), and the reason it has to exist.
//
// ⛔ The chain records only the ACCEPTED trajectory: `run.rs` pushes `state_key_trace` under
// `if accepted`, and `EngineState::step` returns `(move_type, log_hr, accepted)` — NOT the proposed
// history.  So a REJECTED proposal left no record of what was proposed, and `Q` is a property of the
// PROPOSAL, not of the accepted transition.  ✔ TWO register rows need exactly this and no shipped
// channel supplies it: `_stat_db_report`'s per-pair `N_prop`/`N_acc` table, and
// `_stat_kernel_q_density`'s Measurement 1 (the empirical forward/reverse Q-ratio).
//
// ★ This is the `LENGTH_CAP_REJ` shape ABOVE, deliberately, and it inherits that comment's argument:
// a thread-local (wasm is single-threaded) written from inside the mover, with ZERO move-arm surgery
// beyond one call and ZERO change to any decision.  ⛔ **Trajectory-neutral BY CONSTRUCTION**, which
// is stronger than "measured neutral": the call sits AFTER `accepted` is already bound, reads only
// values that already exist, returns `()`, and consumes no rng — so there is no path by which it
// could reach a float or a draw.  (It is measured as well: a 14-config pre/post binary A/B.)
// ⛔ FIREWALL: a pure readout, never fed back into a move's rng or decision.
//
// ⚠ **The census is DECLARED, not implied.**  Exactly ONE arm fills this today —
// `align_subtree_move`'s base fold — because that is the arm both consumers drive, and a recorder
// that silently covered some arms and not others would make an EMPTY pair table indistinguishable
// from a move that never proposed.  `proposal_rows_move_types()` reports which, and
// `the_proposal_recorder_census_is_declared` pins it: adding an arm means adding it there too.
#[derive(Clone)]
pub(crate) struct ProposalRow {
    /// The FULL key of the state proposed FROM (the chain's current state; not yet mutated).
    pub(crate) src: String,
    /// The FULL key of the state proposed TO — recorded whether or not it was accepted.
    pub(crate) tgt: String,
    /// `log π(src)` — the reference's `breakdown.logTargetHistory`.
    pub(crate) src_ll: f64,
    /// `log π(tgt)` — the reference's `breakdown.logTargetHistoryPrime`.  ★ This is the half that
    /// cannot be recovered from the accepted stream: for a REJECTED proposal the chain never visits
    /// `tgt`, so its density is unobservable without recording it here.
    pub(crate) tgt_ll: f64,
    pub(crate) accepted: bool,
    pub(crate) move_type: u8,
}

/// The recorder's state: `(armed, rows, first-seen snapshot per key)`.
///
/// ⚠ The snapshot map is bounded by the number of DISTINCT states (355 on the reference's fixture),
/// NOT by the proposal count (200 000) — it mirrors the reference's own `snapshots` map, which the
/// report needs to render each flagged state's MSA.  Without it the report could name a biased state
/// but not show it, which would be a capability loss rather than a port.
pub(crate) type ProposalRecState =
    (bool, Vec<ProposalRow>, rustc_hash::FxHashMap<String, History>);

thread_local! {
    pub(crate) static PROPOSAL_REC: std::cell::RefCell<ProposalRecState> =
        std::cell::RefCell::new((false, Vec::new(), rustc_hash::FxHashMap::default()));
}

/// Arm (or disarm) the recorder and drop anything already held.  Called by `run.rs` at loop start.
pub(crate) fn proposal_rec_arm(on: bool) {
    PROPOSAL_REC.with(|c| {
        let mut r = c.borrow_mut();
        r.0 = on;
        r.1 = Vec::new();
        r.2 = rustc_hash::FxHashMap::default();
    });
}

/// Take the recorded rows and disarm.  Called by `run.rs` after the loop.
pub(crate) fn proposal_rec_take() -> Vec<ProposalRow> {
    PROPOSAL_REC.with(|c| {
        let mut r = c.borrow_mut();
        r.0 = false;
        std::mem::take(&mut r.1)
    })
}

/// Take the first-seen snapshot per state key (see [`ProposalRecState`]).  Called with
/// `proposal_rec_take`; left separate so a consumer that does not render MSAs pays nothing.
pub(crate) fn proposal_rec_take_snapshots() -> rustc_hash::FxHashMap<String, History> {
    PROPOSAL_REC.with(|c| std::mem::take(&mut c.borrow_mut().2))
}

/// The move types the recorder is WIRED into — the declared census (see the note above).
///
/// ⚠ The literal is unavoidable: `MT_ALIGN_SUBTREE` is a const LOCAL to `align_subtree_move`, so it
/// cannot be named here.  ⛔ It is therefore CHECKED rather than trusted —
/// `the_proposal_recorder_census_is_declared` runs a chain and requires every recorded row's
/// `move_type` to be in this list, so a renumbering fails instead of silently mis-labelling.
pub(crate) fn proposal_rows_move_types() -> &'static [u8] {
    &[7] // alignSubtree
}

/// Record one proposal.  ⛔ Inert (one borrow + a bool test) unless armed, so an ordinary run pays
/// nothing and changes nothing.
pub(crate) fn record_proposal(
    src: &History, tgt: &History, src_ll: f64, tgt_ll: f64, accepted: bool, move_type: u8,
) {
    PROPOSAL_REC.with(|c| {
        let mut r = c.borrow_mut();
        if !r.0 {
            return;
        }
        let sk = crate::analysis::state_lumping::full_state_key(src);
        let tk = crate::analysis::state_lumping::full_state_key(tgt);
        if !r.2.contains_key(&sk) {
            r.2.insert(sk.clone(), src.clone());
        }
        if !r.2.contains_key(&tk) {
            r.2.insert(tk.clone(), tgt.clone());
        }
        let row = ProposalRow { src: sk, tgt: tk, src_ll, tgt_ll, accepted, move_type };
        r.1.push(row);
    });
}
// ★ #114: when set, `midpoint_seqm_edge_peel` uses the MAX-rooted whole-tree `forEdge` peel (TS
// `contentKeyedWholeTreePeel`, used by BMTR's `usePeelBatch`) instead of the l-rooted per-edge
// `contentKeyedEdgePeel` (reattachMtm / SPRA / nni / slideNodeAlign).  The two diverge only on a gapped
// column whose induced subtree excludes the max-node root — the #114 canary.  Set (RAII) ONLY by
// `batch_reattach_move`, so every other mover keeps the l-rooted peel; the guard resets on any exit.
thread_local! { pub(crate) static WHOLE_TREE_PEEL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
pub(crate) struct WholeTreePeelGuard;
impl WholeTreePeelGuard {
    pub(crate) fn new() -> Self { WHOLE_TREE_PEEL.with(|c| c.set(true)); WholeTreePeelGuard }
}
impl Drop for WholeTreePeelGuard {
    fn drop(&mut self) { WHOLE_TREE_PEEL.with(|c| c.set(false)); }
}
/// ★★ **THE single kernel accept step — the port of `ts/mcmc-runner.ts kernelAccept`.**
///
/// ⛔⛔ **WHAT THIS CLOSES: in Rust a NaN acceptance ratio SILENTLY REJECTS.**  `x < NaN` is false in
/// IEEE-754, so `accept_draw < log_accept` turns a NaN — which signals a kernel bug, a `(−∞)−(−∞)`,
/// a density that failed to normalise — into an ordinary rejection.  The run continues, exits 0 and
/// writes a plausible output file; the only symptom is an acceptance rate nobody has a baseline for.
/// The reference instead THROWS at every one of its accept sites (*"AlignSubtree returned NaN logHR
/// (kernel bug)"*, *"reattachMTM produced NaN acceptance ratio"*, *"Term operator '{op}' produced
/// NaN logAccept"*), so the port was silently weaker than the spec at exactly the place a silent
/// weakness is worst.
///
/// ⚠ **AND THE EXPRESSION WAS WRITTEN OUT 94 TIMES.**  The reference has ONE accept function and
/// routes even the plugin-operator path through it (*"Route the plugin-operator accept through the
/// SAME single kernelAccept as core moves"*); the port had it inline at 94 sites — **76 of them in
/// `state.rs`**, the term-operator arms that are precisely the ones the reference unified.
///
/// ⚠⚠ And the 94 were not even spelled the same way, which is how a partial repair happens: the
/// draw appears as a bound `accept_draw` (55), as a bound `ad` (21), and INLINE as
/// `rng.random().dln()` (18).  A first pass keyed on the name `accept_draw` covered 55 and left 39 —
/// *"a guard added to one copy is a guard the next copy does not have"*, demonstrated on the very
/// change that quotes it.  The population is now derived from the CALLEE (`respects_length_cap` has
/// no caller outside this function) rather than from a spelling.
///
/// ⚠ **THE LENGTH CAP IS PART OF THE TEST HERE, AND THAT DIFFERS FROM THE REFERENCE DELIBERATELY.**
/// The reference adopts the proposal and then REVERTS it post-acceptance; this tier folds the cap
/// into the accept so no state is ever adopted and rolled back.  That difference is not incidental:
/// the reference's reversion is what mis-carried `currentLL` in the `--max-branch-length` defect.
///
/// ⛔ **SHORT-CIRCUIT ORDER IS LOAD-BEARING:** `respects_length_cap` INCREMENTS `LENGTH_CAP_REJ`, so
/// it must be reached only when the draw has already passed, exactly as the inline form did.  `&&`
/// preserves that, which is what makes the substitution byte-neutral for every non-NaN input.
///
/// ⚠ **NO MOVE-NAME ARGUMENT, deliberately.**  `#[track_caller]` makes the panic report the CALL
/// SITE's `file:line`, which localises more precisely than the reference's hand-written move names
/// and — unlike a label passed at 56 sites — cannot drift from the move it claims to name.
#[inline]
#[track_caller]
pub(crate) fn kernel_accept(accept_draw: f64, log_accept: f64, h: &History, caps: &CapCfg) -> bool {
    // A panic, not a `die`: this is an INVARIANT violation inside the kernel, not bad user input,
    // and the library must not own the binary's exit path.  It mirrors the reference's `throw`.
    assert!(
        !log_accept.is_nan(),
        "NaN logAccept (kernel bug): a NaN acceptance ratio does not reject reliably — `x < NaN` is \
         false — so it would otherwise be absorbed as an ordinary rejection and the chain would \
         continue against a target that failed to evaluate."
    );
    accept_draw < log_accept && respects_length_cap(h, caps)
}

pub(crate) fn respects_length_cap(h: &History, caps: &CapCfg) -> bool {
    let ok = respects_length_cap_inner(h, caps);
    if !ok {
        LENGTH_CAP_REJ.with(|c| c.set(c.get() + 1));
    }
    ok
}
pub(crate) fn respects_length_cap_inner(h: &History, caps: &CapCfg) -> bool {
    if caps.abs_seq_cap.is_finite() {
        for &l in h.seq_len.values() {
            if l as f64 > caps.abs_seq_cap {
                return false;
            }
        }
    }
    if caps.branch_length_cap.is_finite() {
        for &t in h.branch_length.values() {
            if t > caps.branch_length_cap {
                return false;
            }
        }
    }
    if !caps.length_cap.is_finite() {
        return true;
    }
    for (&n, &len) in &h.seq_len {
        if len as f64 > caps.length_cap && degree(n, &h.tree) != 1 {
            return false;
        }
    }
    true
}

/// The alignBranch move (single-branch Holmes-Bruno realign) — port of the runner's
/// `tryAlignBranchProposal` → `AlignSubtree` (region `{u,v}`, root `u`, one DEG rewind iter),
/// the smallest end-to-end realign move.  `child` is the ALREADY-FORKED move rng (the caller
/// consumed the fork seed from the chain rng).  rng flow on `child`: branch pick (1) →
/// SamplePaths gap draws → AlignNodes SMIDE traceback draws → accept (1).  The augmented-MH
/// logHR (AlignSubtree single-DEG case): `(log_h2 − log_h1)` [reverse − forward AlignNodes] +
/// `log_rev − log_fwd` [reverse − forward SamplePaths] + `Δ full-target` (the bl/indel priors
/// cancel — branch lengths + indel params are unchanged).  Mutates `history`/`cur_ll` on accept.
/// The realign prior delta TS's `buildAlignProposal` (mcmc-runner.ts:2124-2127) folds into a realign move's
/// accept: `logAccept = kernelLogHR + (priorLogProb(h') − priorLogProb(h))`.  A realign CAN perturb a branch
/// length by ~1 ULP in the rebuilt history (observed on alignNode/alignSubtree), so the bl-prior delta is NOT
/// exactly 0; and even for unchanged params the full-prior FOLD is non-associative (`(C+bl')−(C+bl) ≠ bl'−bl`
/// in float — the SAME reattach-move #83/§A5 reason the K-trial weights carry the full `c`), so the engine
/// must fold the SAME full prior TS's `priorLogProb` computes, NOT bl alone.
///
/// ★★ **PHASE 4 (option (a)): both sides are THE registry fold** ([`full_prior_from_param`]) on the resident
/// terms, so the realign delta is scored against exactly the prior every other accept path uses.
/// ⛔ It used to spell `engine_prior(bl folded IN) + trait_c` inline, which omitted the `sub_owner`,
/// `mixfragSampling` and `mixdom` slots AND folded bl at the wrong position (inside `engine_prior`, i.e.
/// BEFORE the owner, where the reference registers `exponentialBranchLength` after it).  All three omitted
/// terms are constant across a realign, so they cancel analytically — and not in f64: a shared addend changes
/// the fold SEED (the Class-E pattern).
/// ⚠ Mode-2 is `None` here, as before: a realign does not move node times or clock rates, so the dated block
/// cancels; folding it would only add cost.
///
/// ✔ Returns EXACTLY `0.0` when no prior term is active AND the branch lengths are unchanged (both folds are
/// the same expression on the same inputs ⇒ `x−x=0`) ⇒ every existing 0.00e+0 realign gate (mix-align,
/// §X1/§X2/§X3, GY94 codon) is preserved bit-for-bit.
pub(crate) fn realign_prior_delta(h_prime: &History, history: &History, bl_prior_rate: Option<f64>, prior_terms: PriorTerms) -> f64 {
    full_prior_from_param(prior_terms, bl_prior_rate, h_prime, None) - full_prior_from_param(prior_terms, bl_prior_rate, history, None)
}

/// INC-O1 item 8 (the align reconcile seam, step 1): the VERBATIM-shared forward prefix of all five
/// `align_branch_move` variants (base / `_mixdom` / `_summed_out` / `_cat` / `_branchsite`) — byte-identical
/// across them modulo the mixture-binding NAME (`sub.mix` / `mix` / `sub_snap.mix`, all the same `t_indel`).
/// It does the 1-draw canonical branch pick, the forward SamplePaths, the forward over-length guard, and the
/// branch delete; the variant-specific `align_nodes`-fwd / reverse-density / fold stays per-variant (that is
/// where they legitimately diverge — base scores the proposal at `scorer_q`/`prop_table`, the others at
/// `q`/`table`).  The rng draw order (branch pick → SamplePaths draws) is reproduced EXACTLY ⇒ bit-neutral.
/// `None` ⇒ reject (empty tree OR over-length guard fired): the caller returns `(MT, −∞, false)` consuming
/// no further draws (`child` is a per-move fork discarded on reject, so skipping the post-guard draws is
/// rng-invariant — same note as the inline guards).
pub(crate) struct AlignBranchPrefix {
    pub(crate) bk: BranchKey,
    pub(crate) u: Node,
    pub(crate) v: Node,
    pub(crate) psi_uv: Vec<u8>,
    pub(crate) hm: History,
    pub(crate) hx: History,
    pub(crate) ell: f64,
    pub(crate) guide_fwd: Option<Vec<[usize; 2]>>,
    pub(crate) log_fwd: f64,
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn align_branch_prefix(
    history: &History, child: &mut MersenneTwister,
    lambda: f64, mu: f64, r_frag: f64, t_indel: f64,
    proposal_seq_cap: f64, band_width: f64, branch_pick: BranchPick,
    // `true` ⇒ build the guide even at `band_width = Infinity`, because a §X3 box will be supplied.
    want_guide: bool,
) -> Option<AlignBranchPrefix> {
    let branches = canonical_sorted_branches(history);
    if branches.is_empty() {
        return None; // empty tree ⇒ no-op (no child draws)
    }
    // Branch pick — 1 child draw, canonical-sorted (rng-stream-stable); u=lo (root/ancestor), v=hi.
    //
    // ⛔ ONE draw in BOTH modes, deliberately: a weighted pick that consumed a different number of
    // draws would re-phase the whole chain, which is a different chain rather than a different
    // proposal.  `BranchPick::Uniform` takes the historical arithmetic verbatim and is therefore
    // bit-identical BY CONSTRUCTION, not by measurement.
    let u01 = child.random();
    let idx = match branch_pick_weights(branch_pick, &branches, history, mu) {
        Some(w) => pick_weighted_index(u01, &w),
        None => ((u01 * branches.len() as f64).floor() as usize).min(branches.len() - 1),
    };
    let (u, v) = parse_branch(branches[idx]);
    let bk = branches[idx];
    // Forward SamplePaths on {(u,v)} rooted at u.
    let (fwd_paths, log_fwd) = sample_paths(&mut || child.random(), &[bk], u, history, lambda, mu, r_frag, t_indel);
    let psi_uv = fwd_paths[0].1.clone();
    // Forward over-length guard (AlignSubtree, ts/mcmc.ts:2293): reject BEFORE the rewind.
    if proposal_seq_cap.is_finite()
        && max_proposed_node_len(fwd_paths.iter().map(|(_, p)| p.as_slice())) as f64 > proposal_seq_cap
    {
        return None;
    }
    // Split at the (u,v) edge → u-side profile source (hm) + v-side (hx).  §X1 DEG band center: fwd = the
    // pre-delete (u,v) pairwise (u→v).
    // ⛔⛔ BUILT WHEN BANDING **OR** PINNING, not only when banding — `band_env` panics
    //    ("local-envelope realign forward requires a guide pair (band center)") if a §X3 box arrives
    //    without one, and the default `band_width` is INFINITY.  ✔ MEASURED: the first version of the
    //    TKF-DP pinned arm exited 101 there.  `regraft.rs` already documents the same contract for its
    //    pin path — *"the guide MSA + relay are needed for the per-frame pin resolution even at
    //    band_width=Infinity"* — so this mirrors an existing precedent rather than inventing one.
    // ★ BYTE-NEUTRAL for every pre-existing caller: `want_guide` is `band_width.is_finite()` unless a box
    //    is passed, and only the TKF-DP arm passes one.
    let guide_fwd = if band_width.is_finite() || want_guide { Some(oriented_pairs(history, bk, u)) } else { None };
    let (hm, hx, ell) = delete_branch(history, u, v);
    Some(AlignBranchPrefix { bk, u, v, psi_uv, hm, hx, ell, guide_fwd, log_fwd })
}

/// INC-O1 item 8 (align reconcile seam, step 2): the VERBATIM-structured core of all five
/// `align_branch_move` variants — the forward AlignNodes (SMIDE traceback draws) + the reverse
/// AlignNodes density of the old path + the install (clone + replace the (u,v) pairwise with phi_mx) +
/// the reverse SamplePaths density.  Structurally identical across variants; they differ ONLY in the
/// PROPOSAL scorer they pass: base scores at `scorer_q`/`prop_table` (TS `params.sub`, to avoid the ~1e-14
/// GY94 imperfect-cancellation residual), the others at `q`/`table`.  The `mix`/`t_indel` come from the
/// variant's own mixture binding (`sub.mix` / `mix` / `sub_snap.mix` — all equal here).  The variant-specific
/// FOLD (the accept step: base inline, else `mixdom_realign_fold`/`cat_realign_fold`/…) stays per-variant —
/// that is the only genuinely-divergent part.  Reproduces the exact statements + the single AlignNodes rng
/// draw ⇒ bit-neutral (0.00e+0).  Returns `(log_h1, log_h2, log_rev, h_prime)`; `phi_mx` is consumed here.
pub(crate) struct AlignBranchCore {
    pub(crate) log_h1: f64,
    pub(crate) log_h2: f64,
    pub(crate) log_rev: f64,
    pub(crate) h_prime: History,
}

/// INC-O1 (item 6): the run-constant immutable config that threads through every MCMC move function.
/// Built once per `run_move` from the resident `EngineState` (so it carries the CURRENT sub/indel/params
/// each step), passed by `&MoveCtx` instead of ~16 separate params.  All fields are `Copy` (shared refs +
/// `SubModel`/`CapCfg`/`GtrPriorArgs`/`Gy94PriorArgs`, all Copy), so a move destructures it back into the
/// same-named locals at the top — the move body stays byte-identical ⇒ bit-neutral by construction.
/// ★ B3 step 4 — the `scorer_q`/`scorer_pi` FIELDS ARE GONE.  They were the base-vs-current proposal
/// selection (`prop_q`/`prop_pi`, `engine/state.rs` run_move) under a name that said "the `-m` base", which
/// is how the step-2 `PeelSpaces` were first assembled from the WRONG pair.  The selection now lives in
/// exactly one place — `spaces.proposal()` — so there is no second spelling to drift.  `'a` = the borrowed run-constants,
/// `'b` = the indel-factor's inner mixfrag borrow (kept distinct to avoid over-constraining covariance).
#[derive(Clone, Copy)]
pub(crate) struct MoveCtx<'a, 'b> {
    pub(crate) q: &'a [f64],
    pub(crate) pi: &'a [f64],
    pub(crate) lambda: f64,
    pub(crate) mu: f64,
    pub(crate) r_frag: f64,
    pub(crate) bl_prior_rate: Option<f64>,
    pub(crate) indel_h: Option<(f64, f64)>,
    pub(crate) sub: SubModel,
    pub(crate) gtr: GtrPriorArgs<'a>,
    pub(crate) gy94: Gy94PriorArgs,
    pub(crate) caps: CapCfg,
    pub(crate) attach_likelihood: Option<f64>,
    /// B3 step 2 — the TARGET + PROPOSAL peel SPACES as ONE value: Cluster D's `PeelTables` with the
    /// GENERATOR folded in (was two adjacent, mutually assignable `&'a ObsTable` fields named `table` /
    /// `prop_table`, then a `PeelTables` pair that still left the table separable from the `q`/`pi` it
    /// must match).  Each move destructures it straight back into the same-named `table` / `prop_table`
    /// locals, so every move BODY stays byte-identical — what changed is that a PEEL ENTRY POINT now takes
    /// a roled space, so handing `spaces.target()` to a proposal scorer is a compile error.
    pub(crate) spaces: PeelSpaces<'a>,
    pub(crate) indel_factor: &'a IndelFactor<'b>,
    pub(crate) band_width: f64,
    /// How a realign move chooses its branch — see [`BranchPick`].  ⚠ `Uniform` (the default)
    /// reproduces the historical single-draw arithmetic BIT-IDENTICALLY.
    pub(crate) branch_pick: BranchPick,
    /// ★★ PHASE 4 (option (a)) — the prior-term REGISTRY for this move: one f64 per prior term at its
    /// own slot, in the reference's `pushTerm` registration order ([`PriorTerms`]).  A move folds it
    /// through the single [`full_prior_from_param`]; a param arm swaps ONE field and re-folds.  ⛔ It
    /// used to be a pre-folded `param_prior_const: f64` scalar, which is what forced every arm to
    /// re-spell the fold — and five of those spellings disagreed.
    pub(crate) prior_terms: PriorTerms,
    pub(crate) trait_ref: Option<&'a TraitModel>,
    /// Cluster A — the resident substitution OWNERS, so every move's TARGET re-score dispatches through
    /// ONE place ([`MoveCtx::sub_factor`]) instead of a hardcoded `SubFactor::Folded` literal.
    ///
    /// DELIBERATELY NARROWED vs the engine's full [`SubOwnerRef`]: `cat`, `branch_site_omega` and
    /// `tkfdp` are forced `None` when the ctx is built (`engine/state.rs` run_move).  `cat` and
    /// `branch_site_omega` are passed to the realign arms as `&mut` (they divert to a bespoke
    /// `*_realign_fold`, whose base factor is the DECOUPLED base by design), and `tkfdp` declares no
    /// move restrictions at all, so routing it here would change which factor a `--sample-tkfdp`
    /// realign scores.  Every owner that IS carried refuses the moves whose `cur_ll` refresh reads this
    /// (see `engine/move_classes.rs` `OWNER_CAPS`), so `sub_factor()` returns `Folded` there — which is
    /// why this is byte-neutral.
    pub(crate) sub_owner: SubOwnerRef<'a>,
    /// T2.2 `--final-target`: the TARGET subst generator (`q`/`pi`) was swapped vs the proposal (`scorer_q`);
    /// gates OFF the carried-CLV reattach-weight fast path so the weight uses the exact peel (TS finalTarget).
    pub(crate) final_target: bool,
}

impl<'a> MoveCtx<'a, '_> {
    /// The ACTIVE substitution factor for this move's TARGET re-score — `SubFactor::Folded { q, pi, mix }`
    /// unless a carried per-column/per-branch owner is resident (see [`MoveCtx::sub_owner`]).  Replaces the
    /// hardcoded `SubFactor::Folded { q, pi, mix: sub.mix }` literals at the topology/align `cur_ll` sites.
    ///
    /// \u{2605}\u{2605} READS ALL THREE FROM THE TARGET SPACE, and that is the correctness content rather than
    /// tidiness.  This used to read `self.q` / `self.pi` / `self.sub.mix` \u{2014} i.e. it re-spelled the target's
    /// substitution identity by hand while its own sibling [`Self::target_likelihood`] read the table from
    /// `spaces.target()`.  Two spellings of one fact, which is exactly the class the doc below describes.
    ///
    /// \u{26d4} INERT UNTIL `--final-target` \u{d7} A RATE MIXTURE, and then a SILENT WRONG ANSWER.  For every other
    /// config the chain's `(q, pi, mix)` and the target space's are the same values, so the two spellings
    /// agreed by coincidence.  Under `--final-target` the swap model is peeled SINGLE-CLASS while the chain
    /// carries a live `--gamma`/`--invariable` mixture, so the hand-spelled form scored the swap generator
    /// under the CHAIN's mixture: \u{2714} MEASURED 2.58 nat off the reference after one realign accept, with
    /// `-o` BYTE-IDENTICAL \u{2014} the same state scored differently, written back into `cur_ll` on accept.
    /// The substitution factor a REALIGN / TOPOLOGY `cur_ll` refresh scores.
    ///
    /// \u{26d4}\u{26d4} NOT the right dispatch for a TERM-OP or a dated arm.  `MoveCtx.sub_owner` deliberately
    /// ZEROES `cat` / `branch_site_omega` / `tkfdp` (they are handed `&mut` to the diverting realign arms,
    /// and `SubOwnerRef` carries a single lifetime parameter), so for those three owners this returns the
    /// DECOUPLED BASE \u{2014} which is exactly what a realign fold wants and exactly wrong for an arm whose
    /// target is the owner's own factor.  \u{2714} MEASURED: routing the five term-op/dated sites through this
    /// accessor moved `--sample-cat --time-tree` against the pre-change binary.  Those sites take
    /// `(q, pi, mix)` and the table from `ctx.spaces.target()` and dispatch on the FULL local `sub_owner`.
    ///
    /// \u{2605} What it DOES guarantee is the half that was wrong nine times over: the `(q, pi, mix)` come from
    /// the TARGET space, so a `--final-target` run peels the swap model single-class rather than the
    /// chain's rate mixture.  See `factor_source_guards` in `engine/state.rs`.
    #[inline]
    pub(crate) fn sub_factor(&self) -> SubFactor<'a> {
        let t = self.spaces.target();
        self.sub_owner.sub_factor(t.q(), t.pi(), t.mix())
    }

    /// ★ 2026-10-29 — THE ACTIVE TARGET LIKELIHOOD, with ALL FOUR of `engine_likelihood`'s factor
    /// arguments supplied from this one ctx: the resident substitution owner ([`Self::sub_factor`]), the
    /// resident indel factor, the TARGET peel space's observation table, and the §A5 trait factor.
    ///
    /// WHY IT EXISTS.  The 2026-10-28 sweep's highest-severity class was a move site RE-SPELLING one of
    /// those four by hand: six term-op arms wrote `IndelFactor::Rates{..}` over a resident `ConstantZero`
    /// / `Override`, and two realign folds passed a literal `None` for the trait factor — each a WRONG
    /// STATIONARY LAW written back into `cur_ll` on accept.  Cluster A had already removed the hardcoded
    /// `SubFactor::Folded` literals from the move sites via `sub_factor()`; this finishes the job for the
    /// OTHER THREE arguments at every site that wants the ACTIVE target, so there is nothing left to
    /// re-spell there.  A site that deliberately wants a DIFFERENT factor still calls `engine_likelihood`
    /// explicitly and is allow-listed in `state.rs`'s `factor_source_guards`, with its reason.
    ///
    /// `#[inline(always)]` is a PERF choice (three hot move sites), not a correctness pin.
    ///
    /// ⛔ **RETRACTED (2026-10-30).**  An earlier revision of this comment claimed the attribute was
    /// LOAD-BEARING for Audit-tier bit-identity — that a plain `#[inline]` shifted `--sample-cmixture`
    /// and `--branch-omega` (the latter by ~2 nats of trace logL from iteration 3, with accept flips).
    /// **That does not reproduce.**  A 23-config Audit sweep (`-o` + `--trace --thinning 1`) shows
    /// **0 of 23 differ** between `#[inline(always)]` and `#[inline]`, at this HEAD *and* at `6d773ad8`
    /// where the claim originated.  Two controls prove the sweep had the power to see a change: the
    /// attribute really does change codegen (distinct, reproducible binary sha), and the blamed call
    /// frame really is emitted under the hint (`nm` finds 0 `target_likelihood` symbols in the
    /// `inline(always)` binary, exactly 1 in the hint binary).  Decisively: **`#[inline]` and
    /// `#[inline(never)]` compile to the BYTE-IDENTICAL binary**, so the "forced frame" discriminator
    /// carries no information and the original bisection cannot have measured what it claimed.
    ///
    /// The likely origin of the "2 of 23" count: `--sample-cmixture` carries a genuine cross-tier
    /// (native-vs-TS) residual of −1.42e-14 at iteration 12 that is present *regardless* of this
    /// attribute, so a native-vs-TS sweep run under only one of the two builds would flag it for an
    /// unrelated reason.  The ~2-nat `--branch-omega` figure reproduces in no pairing.
    ///
    /// The tell, worth reusing: a ~2-nat gap by iteration 3 is NOT a float-reassociation or vector-libm
    /// signature — reassociation opens a ULP-scale residual that may *later* amplify into an accept
    /// flip.  A divergence that large that early means a different QUANTITY was being scored.
    /// So: Audit bit-identity does **not** depend on an inlining decision here.  Keep or drop this
    /// attribute on perf grounds; the full `engine-logsub-parity` backstop remains the only authority
    /// on byte-neutrality.
    #[inline(always)]
    pub(crate) fn target_likelihood(&self, h: &History) -> f64 {
        engine_likelihood(h, &self.sub_factor(), self.indel_factor, self.spaces.target().table(), self.trait_ref)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn align_branch_core(
    history: &History,
    hm: &History, u: Node, hx: &History, v: Node, ell: f64, psi_uv: &[u8], bk: BranchKey,
    guide_fwd: Option<&[[usize; 2]]>,
    // ★ B3 step 3 — the PROPOSAL peel space (was `scorer_q`/`scorer_pi`/`mix`/`prop_table`).
    prop: ProposalSpace,
    lambda: f64, mu: f64, r_frag: f64, band_width: f64,
    // ★★ §X3 LOCAL-ENVELOPE 2-ANCHOR BOX — added 2026-12-29 for the TKF-DP pinned-pair realign.
    // `None` for every pre-existing caller ⇒ byte-identical (`band_env` falls through to §X2/§X1).
    // ⛔⛔ IT IS PASSED TO **BOTH** THE FORWARD SAMPLER AND THE REVERSE DENSITY, and that is the detailed-
    //    balance firewall rather than symmetry for its own sake: an envelope that confines the forward
    //    draw but not the reverse density scores the reverse under a LARGER support, which is the
    //    minimal-envelope defect this estate already paid for once (`§X2` reverse-pin class, fixed in
    //    `regraft.rs` after a 23x acceptance inflation).
    box_coords: Option<[usize; 4]>,
    child: &mut MersenneTwister,
) -> AlignBranchCore {
    // Forward AlignNodes: sample the new m–x path phi_mx (SMIDE traceback draws); proposal density at the
    // BASE generator (scorer_q) = TS's params.sub.
    let (phi_mx, log_h1, _marg) = align_nodes(hm, u, hx, v, ell, prop.sub(), lambda, mu, r_frag, None, guide_fwd, band_width, None, box_coords, &mut || child.random());
    // Reverse AlignNodes density of the OLD sampled path psi_uv (no draws).
    // ⛔ SAME CONTRACT ON THE REVERSE SIDE, and missing it is why the first fix did not take: `band_env`
    //    is called by BOTH `align_nodes` (fwd) and `log_align_nodes_prob` (rev), so a §X3 box needs a guide
    //    on both or the reverse density panics identically.  ✔ MEASURED — patching only the forward guide
    //    left the exact same panic at `kernels.rs:569`.
    let guide_rev = if band_width.is_finite() || box_coords.is_some() { Some(state_path_to_pair_align(&phi_mx)) } else { None };
    let log_h2 = log_align_nodes_prob(hm, u, hx, v, ell, psi_uv, prop.sub(), lambda, mu, r_frag, None, guide_rev.as_deref(), band_width, None, box_coords);
    // Install: clone + replace the (u,v) pairwise with phi_mx (anc=u=lo → desc=v=hi = canonical).
    let mut h_prime = history.clone();
    h_prime.pairwise.insert(bk, state_path_to_pair_align(&phi_mx));
    // Reverse SamplePaths density of phi_mx on the rebuilt history (no draws).
    let log_rev = log_sampled_paths_prob(&[bk], u, &h_prime, &[(bk, phi_mx)], lambda, mu, r_frag, prop.mix().t_indel);
    AlignBranchCore { log_h1, log_h2, log_rev, h_prime }
}

pub(crate) fn align_branch_move(
    history: &mut History, cur_ll: &mut f64, child: &mut MersenneTwister,
    // `q`/`pi` = the resident generator (current ω/GTR) — scores the TARGET likelihood (`new_ll`),
    // which TS's align move gets from the factor-override (current params).  `scorer_q`/`scorer_pi` =
    // the INPUT `params.sub` (base ω=0.4 / initial GTR) — scores the align PROPOSAL density
    // (`align_nodes` fwd + `log_align_nodes_prob` rev), matching TS `AlignSubtree(..., params)` which
    // reads `params.sub` (NOT the override) for the proposal.  They coincide for non-sampled / +Γ chains
    // (`scorer_q == q` ⇒ byte-identical); they DIVERGE for a sampled substitution model (GY94 ω, GTR):
    // the ω-shift is a COMMON factor of the fwd + rev densities that cancels in `log_h2 − log_h1` to ~0,
    // so it never flips a decision, but scoring the proposal at the current ω instead of the base left a
    // ~1e-14 imperfect-cancellation residual in the logHR (GY94 codon fast-path parity).
    ctx: &MoveCtx,
) -> (u8, f64, bool) {
    // alignBranch changes ONLY one branch's pairwise alignment — never a branch length — so its prior delta
    // (`realign_prior_delta`) is provably EXACTLY 0.0; the fold is kept for a uniform realign-move signature
    // + faithfulness (a bit-identical no-op).  `scorer_q`/`scorer_pi` (= prop_q/pi) = the INPUT params.sub
    // (base ω/GTR) scoring the align PROPOSAL density; `q`/`pi` = resident, scoring the TARGET.  Equal for
    // non-sampled / +Γ chains; `prop_table` = the BASE-A proposal-peel table (== `table` off RASER).  cur_ll = LIKELIHOOD.
    // `indel_factor` / `table` are no longer destructured here: the one `engine_likelihood` call this fn
    // made now goes through `ctx.target_likelihood(..)`, which supplies all four factor arguments from the
    // ctx so none of them can be re-spelled at this site (Item 4, 2026-10-29).  `trait_ref` stays — it is
    // also read by `realign_prior_delta` (the PRIOR, not the likelihood).
    let MoveCtx { lambda, mu, r_frag, bl_prior_rate, sub, caps, spaces, band_width, prior_terms, .. } = *ctx;
    const MT_ALIGN_BRANCH: u8 = 5;
    // INC-O1 item 8: the shared forward prefix (branch pick → SamplePaths → over-length guard → delete).
    // `None` ⇒ reject (empty tree / over-length) with no further draws — the per-move fork makes it
    // rng-invariant (see `align_branch_prefix`).
    let AlignBranchPrefix { bk, u, v, psi_uv, hm, hx, ell, guide_fwd, log_fwd } =
        match align_branch_prefix(history, child, lambda, mu, r_frag, sub.mix.t_indel, caps.proposal_seq_cap, band_width, ctx.branch_pick, false) {
            Some(p) => p,
            None => return (MT_ALIGN_BRANCH, f64::NEG_INFINITY, false),
        };
    // INC-O1 item 8: the shared align core (AlignNodes fwd + reverse density + install + reverse SamplePaths).
    // Base scores the PROPOSAL at scorer_q/prop_table (TS's params.sub).
    let AlignBranchCore { log_h1, log_h2, log_rev, h_prime } =
        align_branch_core(history, &hm, u, &hx, v, ell, &psi_uv, bk, guide_fwd.as_deref(),
            spaces.proposal(), lambda, mu, r_frag, band_width, None, child);
    // CO-2: branch-ω scores the TARGET via the per-branch SubFactor::BranchOmega (q==scorer_q==base here, so
    // the PROPOSAL already used the base; only the target is per-branch); no owner ⇒ the plain Folded base
    // fold.  Cluster A: both arms are `ctx.sub_factor()` — branch-ω is the only owner the align guards let
    // reach here, so this is exactly the match it replaced.
    let new_ll = ctx.target_likelihood(&h_prime);
    // logHR ASSOCIATION matched to TS `ts/mcmc.ts` AlignSubtree (line ~2349): TS does
    // `logHR = logProposalRatio;  logHR += logRev − logFwd + logTargetPrime − logTargetHistory;`
    // i.e. `(log_h2 − log_h1) + (((log_rev − log_fwd) + new_ll) − cur_ll)`.  All summands are already
    // bit-identical to TS (align_nodes / SamplePaths / likelihood); matching the GROUPING removes the
    // last-ULP summation-association floor (Phase-1: no discrepancy too small).
    let mut log_hr = (log_h2 - log_h1) + (((log_rev - log_fwd) + new_ll) - *cur_ll);
    // Forward-density underflow guard (AlignSubtree): reject a degenerate forward proposal.
    if !log_h1.is_finite() || !log_fwd.is_finite() {
        log_hr = f64::NEG_INFINITY;
    }
    // TS buildAlignProposal fold (see realign_prior_delta): logAccept = kernelLogHR + priorDelta.  A no-op
    // (exact 0.0) for alignBranch (no branch-length change); kept for faithful uniformity.
    log_hr += realign_prior_delta(&h_prime, history, bl_prior_rate, prior_terms);
    let accept_draw = child.random().dln();
    // Post-accept length-cap flip (runner's respectsLengthCap on h_prime); draw consumed regardless.
    let accepted = kernel_accept(accept_draw, log_hr, &h_prime, &caps);
    if accepted {
        *history = h_prime;
        *cur_ll = new_ll;
    }
    (MT_ALIGN_BRANCH, log_hr, accepted)
}

/// §A2 INC-2: the shared MixDom moving-alignment accept fold — the engine analogue of TS `buildAlignProposal`
/// for a `withIndelOrdering` (MixDom) chain, shared by alignBranch / alignNode / alignSubtree.  Computes the
/// DECOUPLED-base kernel logHR, reconciles ψ (`reconcile_ordering`: carry/resample/drop over ALL branches,
/// canonical order — the multi-branch generalisation of the former alignBranch inline), scores the ψ-ORDERED
/// MixDom forward at `(h', ψ')`, and assembles the EXACT TS fold
///   `logAccept = kernel_log_hr + hook_log_hr`  (priorDelta = 0 — fixed params, no bl/param prior threaded)
/// with `kernel_log_hr = rewind_hr + (((log_rev − log_fwd) + baseNew) − baseOld)` and
///   `hook_log_hr = psiHR + ((mixdom(h',ψ') − baseNew) − (mixdom(h,ψ) − baseOld))`.
/// This is NON-telescoped: TS's `buildAlignProposal` computes `baseNew`/`baseOld` (the decoupled-realign base
/// `logSub+logIndel`, which = `withIndelOrdering`'s `baseOwnedLL` since MixDom owns BOTH factors) in the
/// kernel logHR AND subtracts them in the hook — they cancel in EXACT arithmetic but NOT at the ULP unless
/// computed at the SAME sites the SAME way.  The telescoped `mixdom_new − cur_ll` (which omits baseNew/baseOld
/// entirely) happened to be bit-exact for the SINGLE-branch alignBranch arm but left a ~1e-14 canary for the
/// MULTI-branch alignNode/alignSubtree reconcile ⇒ reproduce TS's structure (cf. `cat_realign_fold`, which
/// does the analogous non-telescoped cancellation; CAT owns only sub ⇒ needs `l_base` separately, MixDom
/// owns both ⇒ one `base` eval serves both the kernel target and the hook's `baseOwnedLL`).
/// `rewind_hr` = the base arm's `log_proposal_ratio` (alignBranch: `log_h2−log_h1`; alignNode: the DEG+STD
/// rewind sum; alignSubtree: the subtree-rewind sum + §X3 env Hastings).  `cur_ll` = the resident ordered
/// MixDom logZ.  RNG order = TS `buildAlignProposal`: the realign-proposal draws are consumed by the CALLER
/// (SamplePaths + the rewind) BEFORE this fold → `reconcile_ordering` fresh draws → accept draw LAST.
/// Mutates `history`/`cur_ll`/`md.psi` on accept.  (A MixDom × bl-prior ~1-ULP realign priorDelta is a
/// deferred-by-name corner — MixDom is fixed-topology and no bl/param prior is threaded into this fold.)
#[allow(clippy::too_many_arguments)]
pub(crate) fn mixdom_realign_fold(
    history: &mut History, cur_ll: &mut f64, md: &mut MixDomResident, child: &mut MersenneTwister,
    h_prime: History, rewind_hr: f64, proposal_finite: bool, log_fwd: f64, log_rev: f64,
    q: &[f64], pi: &[f64], mix: MixtureCfg, lambda: f64, mu: f64, r_frag: f64,
    caps: CapCfg, table: &ObsTable, indel_factor: &IndelFactor,
    trait_ref: Option<&TraitModel>,
) -> (f64, bool) {
    // Decoupled base (TS strips BOTH MixDom overrides for the realign ⇒ base TKF folded).
    // \u{2605}\u{2605} THE TWO BASE EVALS ARE DIFFERENT QUANTITIES, and the \u{a7}A5 trait factor belongs to exactly
    //    ONE of them.  The KERNEL's decoupled base is the reference's realign target with the OWNER's
    //    factors stripped: `stripFactorOverrides` (`ts/mcmc-runner.ts:2269`) deletes ONLY the keys a term
    //    names in `realignDecoupledFactors`, and MixDom names the sub + indel channels alone
    //    (`ts/indel-ordering.ts:344`) \u{2014} so the `'trait-ctmc'` override SURVIVES the decoupling and is
    //    part of this eval.  It cancels ANALYTICALLY across the pair (a realign moves no branch and no
    //    deme) but NOT in f64, because a shared addend changes the fold SEED \u{2014} the Class-E shape this
    //    estate has now paid for six times, so it is folded at the reference's position rather than
    //    dropped as "constant".
    //    \u{26d4} The HOOK's `baseOwnedLL` keeps `None` and that is NOT an oversight: it is
    //    `makeTKFLogLikelihoodComponents(p)`, which returns `{logIndel, logSub}` ONLY, because `los` is
    //    the OWNER's own two factors minus their base \u{2014} the trait channel is in neither term.
    let base_fac = SubFactor::Folded { q, pi, mix };
    let base_new = engine_likelihood(&h_prime, &base_fac, indel_factor, table, trait_ref);
    let base_old = engine_likelihood(history, &base_fac, indel_factor, table, trait_ref);
    // Kernel logHR — the base realign-arm grouping (identical float-assoc to the base align move / CAT fold).
    let mut kernel_log_hr = rewind_hr + (((log_rev - log_fwd) + base_new) - base_old);
    if !proposal_finite {
        kernel_log_hr = f64::NEG_INFINITY;
    }
    // ★★ **TEMPERING SPLITS THE ONE `base` EVAL INTO TWO, and on the cold rung it does not.**  The
    //    KERNEL logHR above scores the decoupled base at the RUNG's temperature (TS strips the
    //    overrides and evaluates `makeTargetLogLikelihood` with the rung's params), while the HOOK's
    //    `baseOwnedLL` is `makeTKFLogLikelihoodComponents(p)`, which pins ALL THREE temperatures to 1
    //    — so the two quantities coincide only at `T_sub = T_indel = 1`.  That is why this fold could
    //    carry one `base` pair for both: it is the cold-rung corner.
    //    ⚠ The reference's own note (`ts/indel-ordering.ts`) records that the resulting cancellation
    //    is APPROXIMATE on a hot rung; the port reproduces that shape rather than improving on it,
    //    because the target is the reference's chain, not a better one.
    //    ⚠ `untempered` short-circuits to the values already computed, so an un-tempered run does ONE
    //    base pair and ONE ordered forward exactly as before — byte-identical, not merely equal.
    let untempered = mix.t_sub == 1.0 && mix.t_indel == 1.0;
    let (base_new_u, base_old_u) = if untempered {
        (base_new, base_old)
    } else {
        let mut mix_u = mix;
        mix_u.t_sub = 1.0;
        mix_u.t_indel = 1.0;
        let fac_u = SubFactor::Folded { q, pi, mix: mix_u };
        let indel_u = indel_factor.untempered();
        (
            engine_likelihood(&h_prime, &fac_u, &indel_u, table, None),
            engine_likelihood(history, &fac_u, &indel_u, table, None),
        )
    };
    // Reconcile ψ (fresh draws — the hook's rng, AFTER the proposal draws, BEFORE the accept draw).
    let (new_psi, psi_hr) = reconcile_ordering(history, &md.sampled.psi, &h_prime, child, lambda, mu, r_frag, mix.t_indel);
    // ⛔ The hook's `orderedLogLik` is UNTEMPERED on both tiers (`mixdomForwardLogZForOrdering` takes no
    //    temperature), while `cur_ll` carries the TEMPERED target — so at `t_sub != 1` the old state's
    //    ordered forward has to be recomputed rather than read off `cur_ll`.
    let mixdom_new = mixdom_forward_logz_ordered(&h_prime, &md.sampled.params, &new_psi, &md.cfg.leaf_names, table);
    // \u{26d4}\u{26d4} ALWAYS RECOMPUTED \u{2014} the `*cur_ll` shortcut is RETIRED, and the reason is the reference's
    //    own shape: `ts/indel-ordering.ts:351` builds `losOld` by calling
    //    `opts.orderedLogLik(oldState.history, oldBP, oldState.extra)`, i.e. it RE-EVALUATES the ordered
    //    forward and never reads `currentLL`.  The shortcut was exact only while `cur_ll` WAS the bare
    //    ordered forward; once the target carries the trait factor it is a different quantity, and a
    //    `cur_ll - trait` reconstruction would be a float subtraction the reference does not perform.
    //    \u{2714} Byte-neutral for a non-trait run, and that is a THEOREM rather than a hope:
    //    `mixdom_forward_logz_ordered` is a deterministic function of `(history, params, psi, names,
    //    table)`, and every writer of `cur_ll` on this owner's path stored the value of that same call
    //    on those same arguments \u{2014} measured as well as argued, in the byte-neutrality A/B.
    let mixdom_old =
        mixdom_forward_logz_ordered(history, &md.sampled.params, &md.sampled.psi, &md.cfg.leaf_names, table);
    // hookLogHR = psiHR + (losNew − losOld), losNew = mixdom(h',ψ') − baseOwnedLL(h'), losOld = mixdom(h,ψ)
    // − baseOwnedLL(h), baseOwnedLL = base_new_u/base_old_u.  logAccept = kernel + hook (priorDelta = 0.0).
    let los_new = mixdom_new - base_new_u;
    let los_old = mixdom_old - base_old_u;
    let hook_log_hr = psi_hr + (los_new - los_old);
    let log_hr = kernel_log_hr + hook_log_hr;
    let accept_draw = child.random().dln();
    let accepted = kernel_accept(accept_draw, log_hr, &h_prime, &caps);
    if accepted {
        *history = h_prime;
        // The carried target is the OWNER's forward PLUS the trait factor \u{2014} `mixdom_target`'s shape,
        // evaluated on the accepted history (`h_prime` has just been moved into `*history`).
        let owned = crate::engine::adapt::temper_logsub(mixdom_new, mix.t_sub);
        *cur_ll = match trait_ref {
            None => owned,
            Some(tm) => owned + trait_log_likelihood(&*history, tm),
        };
        md.sampled.psi = new_psi;
    }
    (log_hr, accepted)
}

/// The MixDom alignBranch move (slice 2b): alignBranch under the `withIndelOrdering` seam, co-sampling the
/// within-gap ordering ψ.  MixDom OWNS both likelihood factors, so the TARGET is the ordered forward
/// `mixdom_forward_logz_ordered(H, ψ)` (carried in `cur_ll`) — NOT base TKF92.  The realign PROPOSAL stays
/// DECOUPLED (AlignNodes / SamplePaths over the BASE generator `q`/`pi` + base λ/μ/r), and the base
/// `logSub+logIndel` of that decoupled realign TELESCOPES against the `withIndelOrdering` `−baseOwnedLL`
/// (the #237 subtraction), so the accept is exactly
///   `(log_h2−log_h1) + (log_rev−log_fwd) + psiHR + (mixdom(H',ψ') − mixdom(H,ψ))`
/// (derivation: `doc/findings/rust-port-mixdom-plan-2026-10-01.md` slice-2b).  RNG order matches TS
/// `buildAlignProposal`: align-proposal draws (branch pick, SamplePaths fwd, AlignNodes traceback) →
/// `reconcileOrdering` fresh draws → accept draw.  `md.psi` is read (old ψ) + updated (ψ') on accept.
#[allow(clippy::too_many_arguments)]
pub(crate) fn align_branch_move_mixdom(
    history: &mut History, cur_ll: &mut f64, child: &mut MersenneTwister,
    md: &mut MixDomResident,
    ctx: &MoveCtx,
) -> (u8, f64, bool) {
    let MoveCtx { q, pi, lambda, mu, r_frag, caps, spaces, indel_factor, band_width, sub, trait_ref, .. } = *ctx;
    let table = spaces.target().table();
    let mix = sub.mix;
    const MT_ALIGN_BRANCH: u8 = 5;
    // INC-O1 item 8: shared forward prefix (branch pick → SamplePaths → over-length guard → delete).
    let AlignBranchPrefix { bk, u, v, psi_uv, hm, hx, ell, guide_fwd, log_fwd } =
        match align_branch_prefix(history, child, lambda, mu, r_frag, mix.t_indel, caps.proposal_seq_cap, band_width, ctx.branch_pick, false) {
            Some(p) => p,
            None => return (MT_ALIGN_BRANCH, f64::NEG_INFINITY, false),
        };
    // INC-O1 item 8: the shared align core — DECOUPLED base generator (q/pi/mix/table, trivial mix).
    let AlignBranchCore { log_h1, log_h2, log_rev, h_prime } =
        align_branch_core(history, &hm, u, &hx, v, ell, &psi_uv, bk, guide_fwd.as_deref(),
            // ⛔ INTENTIONAL: the DECOUPLED BASE is the TARGET space's generator (this arm runs with the
            // owner RESIDENT and scores the realign on the base fold) — NOT `spaces.proposal()`.
            ProposalSpace::decoupled_base(spaces.target()), lambda, mu, r_frag, band_width, None, child);
    // ── reconcile ψ + the telescoped ordered-target fold (the withIndelOrdering `onHistoryProposed`).  The
    //    shared `mixdom_realign_fold` reconciles over ALL branches in CANONICAL order (a single-branch
    //    realign ⇒ exactly one non-carried branch (u,v) ⇒ reduces bit-for-bit to the former inline), then
    //    assembles `(log_h2−log_h1) + (log_rev−log_fwd) + psiHR + (mixdom(h',ψ') − cur_ll)`, accept LAST.
    let (log_hr, accepted) = mixdom_realign_fold(
        history, cur_ll, md, child, h_prime, log_h2 - log_h1,
        log_h1.is_finite() && log_fwd.is_finite(), log_fwd, log_rev,
        q, pi, mix, lambda, mu, r_frag, caps, table, indel_factor, trait_ref,
    );
    (MT_ALIGN_BRANCH, log_hr, accepted)
}

/// The shared CO-3 summed-out moving-alignment accept fold — the engine analogue of TS `withAncestralSeqs`'s
/// `onHistoryProposed` for the 3 realign moves (shared by `align_branch_move_summed_out` + the align_node/
/// align_subtree `so_arm`).  Mirrors `mixdom_realign_fold` EXACTLY: anc-reconcile instead of ψ-reconcile, the
/// `ell(h,anc)` target instead of the ordered forward, the SAME NON-telescoped base_new/base_old structure
/// (reproducing `buildAlignProposal`'s two equal base evals so `los_new − los_old` cancels at the ULP — the
/// telescoped form leaves a multi-branch ~1e-14 canary).  Mutates `history`/`cur_ll`/`so.anc` on accept.
#[allow(clippy::too_many_arguments)]
pub(crate) fn summed_out_realign_fold(
    history: &mut History, cur_ll: &mut f64, so: &mut SummedOutResident, child: &mut MersenneTwister,
    h_prime: History, rewind_hr: f64, proposal_finite: bool, log_fwd: f64, log_rev: f64,
    q: &[f64], pi: &[f64], mix: MixtureCfg, lambda: f64, mu: f64, r_frag: f64,
    caps: CapCfg, table: &ObsTable, indel_factor: &IndelFactor,
    trait_ref: Option<&TraitModel>,
) -> (f64, bool) {
    // Decoupled base (TS strips the summed-out overrides for the realign ⇒ base TKF folded).  The
    // trait split is `mixdom_realign_fold`'s, derived from the same two reference lines \u{2014} see its note.
    let base_fac = SubFactor::Folded { q, pi, mix };
    let base_new = engine_likelihood(&h_prime, &base_fac, indel_factor, table, trait_ref);
    let base_old = engine_likelihood(history, &base_fac, indel_factor, table, trait_ref);
    let mut kernel_log_hr = rewind_hr + (((log_rev - log_fwd) + base_new) - base_old);
    if !proposal_finite {
        kernel_log_hr = f64::NEG_INFINITY;
    }
    // ★★ **TEMPERING SPLITS THE ONE `base` EVAL INTO TWO, and on the cold rung it does not** —
    //    the same split `mixdom_realign_fold` takes, for the same reason read off the same two
    //    reference lines.  The KERNEL logHR above scores the decoupled base at the RUNG's
    //    temperature, while the HOOK's `baseOwnedLL` is `ts/ancestral-target.ts:152`'s
    //    `makeTKFLogLikelihoodComponents(p)`, which pins ALL THREE temperatures to 1 — so the two
    //    coincide only at `T_sub = T_indel = 1`, which is why this fold could carry one `base` pair
    //    for both until a hot rung became reachable.
    //    ⚠ `untempered` short-circuits to the values already computed, so a cold run does ONE base
    //    pair and ONE `ell` exactly as before — byte-identical, not merely equal.
    let untempered = mix.t_sub == 1.0 && mix.t_indel == 1.0;
    let (base_new_u, base_old_u) = if untempered {
        (base_new, base_old)
    } else {
        let mut mix_u = mix;
        mix_u.t_sub = 1.0;
        mix_u.t_indel = 1.0;
        let fac_u = SubFactor::Folded { q, pi, mix: mix_u };
        let indel_u = indel_factor.untempered();
        (
            engine_likelihood(&h_prime, &fac_u, &indel_u, table, None),
            engine_likelihood(history, &fac_u, &indel_u, table, None),
        )
    };
    // Reconcile anc (fresh draws — the hook's rng, AFTER the proposal draws, BEFORE the accept draw).
    let (new_anc, anc_hr) = reconcile_ancestral(history, &so.sampled.anc, &h_prime, child, q, pi, table);
    // ⛔ The hook's `ell` is UNTEMPERED on both tiers, while `cur_ll` carries the TEMPERED target —
    //    so at `t_sub != 1` the old state's `ell` has to be recomputed rather than read off `cur_ll`.
    let ell_new = summed_out_ell(&h_prime, so, &new_anc, q, pi, lambda, mu, r_frag);
    // \u{26d4}\u{26d4} ALWAYS RECOMPUTED \u{2014} `mixdom_realign_fold`'s retirement of the `*cur_ll` shortcut, for the
    //    same reference reason (`ts/ancestral-target.ts`'s hook likewise re-evaluates `ell` on the old
    //    state rather than reading `currentLL`).
    let ell_old = summed_out_ell(history, so, &so.sampled.anc, q, pi, lambda, mu, r_frag);
    let los_new = ell_new - base_new_u;
    let los_old = ell_old - base_old_u;
    let hook_log_hr = anc_hr + (los_new - los_old);
    let log_hr = kernel_log_hr + hook_log_hr;
    let accept_draw = child.random().dln();
    let accepted = kernel_accept(accept_draw, log_hr, &h_prime, &caps);
    if accepted {
        *history = h_prime;
        // `summed_out_target`'s shape, on the accepted history.
        let owned = crate::engine::adapt::temper_logsub(ell_new, mix.t_sub);
        *cur_ll = match trait_ref {
            None => owned,
            Some(tm) => owned + trait_log_likelihood(&*history, tm),
        };
        so.sampled.anc = new_anc;
    }
    (log_hr, accepted)
}

/// Reconcile the ancestral slot across a realign proposal (== TS `withAncestralSeqs.onHistoryProposed`'s
/// ψ-side; mirror of `reconcile_ordering`): logQold (rng-FREE) on the OLD history + old anc → draw new anc on
/// `h_prime` (the rng) → logQnew on `h_prime` + new anc; returns `(new_anc, logQold − logQnew)`.
pub(crate) fn reconcile_ancestral(
    old_history: &History, old_anc: &FxHashMap<Node, Vec<u32>>, h_prime: &History,
    child: &mut MersenneTwister, q: &[f64], pi: &[f64], table: &ObsTable,
) -> (FxHashMap<Node, Vec<u32>>, f64) {
    let log_q_old = log_ancestral_sequences_prob(old_history, old_anc, q, pi, table);
    let new_anc = sample_ancestral_sequences(h_prime, q, pi, table, child);
    let log_q_new = log_ancestral_sequences_prob(h_prime, &new_anc, q, pi, table);
    (new_anc, log_q_old - log_q_new)
}

/// The alignBranch move for a summed-out chain (mirror `align_branch_move_mixdom`): the DECOUPLED base realign
/// proposal (q/pi = the base generator — summed-out is single-class, so `q` is the base, not a compound) + the
/// summed-out reconcile fold.
#[allow(clippy::too_many_arguments)]
pub(crate) fn align_branch_move_summed_out(
    history: &mut History, cur_ll: &mut f64, child: &mut MersenneTwister,
    so: &mut SummedOutResident,
    ctx: &MoveCtx,
) -> (u8, f64, bool) {
    let MoveCtx { q, pi, lambda, mu, r_frag, caps, spaces, indel_factor, band_width, sub, trait_ref, .. } = *ctx;
    let table = spaces.target().table();
    let mix = sub.mix;
    const MT_ALIGN_BRANCH: u8 = 5;
    // INC-O1 item 8: shared forward prefix (branch pick → SamplePaths → over-length guard → delete).
    let AlignBranchPrefix { bk, u, v, psi_uv, hm, hx, ell, guide_fwd, log_fwd } =
        match align_branch_prefix(history, child, lambda, mu, r_frag, mix.t_indel, caps.proposal_seq_cap, band_width, ctx.branch_pick, false) {
            Some(p) => p,
            None => return (MT_ALIGN_BRANCH, f64::NEG_INFINITY, false),
        };
    // INC-O1 item 8: the shared align core — DECOUPLED base generator (q/pi/mix/table, trivial mix).
    let AlignBranchCore { log_h1, log_h2, log_rev, h_prime } =
        align_branch_core(history, &hm, u, &hx, v, ell, &psi_uv, bk, guide_fwd.as_deref(),
            // ⛔ INTENTIONAL: the DECOUPLED BASE is the TARGET space's generator (this arm runs with the
            // owner RESIDENT and scores the realign on the base fold) — NOT `spaces.proposal()`.
            ProposalSpace::decoupled_base(spaces.target()), lambda, mu, r_frag, band_width, None, child);
    let (log_hr, accepted) = summed_out_realign_fold(
        history, cur_ll, so, child, h_prime, log_h2 - log_h1,
        log_h1.is_finite() && log_fwd.is_finite(), log_fwd, log_rev,
        q, pi, mix, lambda, mu, r_frag, caps, table, indel_factor, trait_ref,
    );
    (MT_ALIGN_BRANCH, log_hr, accepted)
}

/// The shared CAT moving-alignment accept fold (§A2 INC-1) — the engine analogue of TS `buildAlignProposal`
/// for a CAT chain: takes a DECOUPLED realign proposal (`h_prime` + its base-generator proposal densities)
/// produced by a CAT align arm, fires the born-only `cat_column_changing_repair` in the mid-move rng slot,
/// and assembles the EXACT TS fold `logAccept = (logHR_kernel + priorDelta) + hookLogHR`, accept draw LAST.
/// Mutates `history`/`cur_ll`/`rs` on accept.  Returns `(log_accept, accepted)`.
///
/// CAT does NOT telescope the base (unlike the MixDom arm's `mixdom_new − *cur_ll`): the base substitution
/// logL is computed by BOTH the kernel target (`new_ll_base`'s sub component via `log_sub_history`) AND the
/// hook (`l_base_new` via `log_sub_history`) at the SAME bits, so `(…+lBaseNew+…) + (…−lBaseNew+…)` cancels
/// in float EXACTLY as TS's two-independent-but-equal evaluations do — reproducing TS to 0.00e+0 rather
/// than leaving a ~1e-14 telescoping residual (plan landmine #3).  `cur_ll` tracks the CAT likelihood:
/// `new_ll_base`/`cur_ll_base` are the BASE target of h'/h (NOT the CAT resident cur_ll); on accept
/// `cur_ll = L_CAT(h',z') + indel(h')`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cat_realign_fold(
    history: &mut History, cur_ll: &mut f64, rs: &mut CatResident, child: &mut MersenneTwister,
    h_prime: History, rewind_hr: f64, proposal_finite: bool, log_fwd: f64, log_rev: f64,
    q: &[f64], pi: &[f64],
    bl_prior_rate: Option<f64>, sub_snap: SubModel, mode2: Option<&Mode2State>,
    caps: CapCfg, table: &ObsTable, indel_factor: &IndelFactor, trait_ref: Option<&TraitModel>, prior_terms: PriorTerms,
) -> (f64, bool) {
    // Decoupled base target (realign scored on the base generator; mix trivial for CAT).  ONLY the
    // SUBSTITUTION factor is decoupled (TS `realignDecoupledFactors:['substitution-felsenstein']`), so the
    // §A5 trait factor rides in both base evals (it cancels EXACTLY in `new − cur` only when computed at
    // both sites — the plan landmine #3 discipline) and in the accepted `cur_ll` below.  `trait_ref=None`
    // ⇒ `+0.0` ⇒ byte-identical for every non-trait chain.
    let base_fac = SubFactor::Folded { q, pi, mix: sub_snap.mix };
    let new_ll_base = engine_likelihood(&h_prime, &base_fac, indel_factor, table, trait_ref);
    let cur_ll_base = engine_likelihood(history, &base_fac, indel_factor, table, trait_ref);
    // Kernel logHR — the base realign-arm grouping.  `rewind_hr` = Σ(log_h2−log_h1): one AlignNodes pair
    // for alignBranch; the DEG+STD / subtree-rewind sum (= the base arm's `log_proposal_ratio`) for the
    // multi-branch arms.  `proposal_finite` = the forward-density underflow guard.
    let mut kernel_log_hr = rewind_hr + (((log_rev - log_fwd) + new_ll_base) - cur_ll_base);
    if !proposal_finite {
        kernel_log_hr = f64::NEG_INFINITY;
    }
    cat_repair_accept_fold(history, cur_ll, rs, child, h_prime, kernel_log_hr, q, pi, sub_snap.mix.t_sub,
        bl_prior_rate, mode2, caps, table, indel_factor, trait_ref, prior_terms)
}

/// ★ The SHARED tail of every CAT `onHistoryProposed` arm: fire the born-only repair, fold the
/// patched-extra prior delta, and decide — TS `buildAlignProposal` (`mcmc-runner.ts:2211`),
/// `logAccept = logHR + priorDelta + hookLogHR`, accept draw LAST.
///
/// ⛔ The `kernel_log_hr` ARGUMENT is why this is a separate function rather than more parameters on
/// `cat_realign_fold`: the realign arms and `tkfdpTopology` form that quantity with DIFFERENT float
/// expressions over the same quantities — the realign arms recompute `(X + new_ll_base) − cur_ll_base`
/// in place, while `tkfdpTopology` is specified over the STANDALONE `PruneGraftAlign` ratio, whose
/// likelihood term is its own grouped subtraction.  Collapsing the two into one spelling would
/// re-baseline one of them, so the SPLIT is the faithful shape and the tail below is what is genuinely
/// shared (the repair, the prior, the accept).
#[allow(clippy::too_many_arguments)]
pub(crate) fn cat_repair_accept_fold(
    history: &mut History, cur_ll: &mut f64, rs: &mut CatResident, child: &mut MersenneTwister,
    h_prime: History, kernel_log_hr: f64,
    q: &[f64], pi: &[f64],
    // The chain's substitution temperature.  ⚠ Threaded rather than assumed 1.0: these folds run
    // with the OWNER resident, and an owner that becomes replica-carried would otherwise silently
    // drop the tempering the reference applies (`ts/mcmc.ts:1148` tempers an override's result).
    t_sub: f64,
    bl_prior_rate: Option<f64>, mode2: Option<&Mode2State>,
    caps: CapCfg, table: &ObsTable, indel_factor: &IndelFactor, trait_ref: Option<&TraitModel>, prior_terms: PriorTerms,
) -> (f64, bool) {
    // Base-only substitution logL for the hook cancellation (SAME bits as new_ll_base's sub component).
    let l_base_new = log_sub_history(&h_prime, q, pi, table);
    let l_base_old = log_sub_history(history, q, pi, table);
    // Born-only repair (mid-move rng: draw_by_weights + G₀ sample_dirichlet per open).
    let rep = cat_column_changing_repair(history, rs, &h_prime, child, table);
    let hook_log_hr = (rep.l_cat_new - l_base_new) - (rep.l_cat_old - l_base_old) + rep.repair_ratio + (rep.rev_draws - rep.fwd_draws);
    // priorDelta = sumPrior(h', z'patched) − sumPrior(h, z) — the SAME full_prior_from_param fold the CAT
    // reassign/alpha arms use (e_prior[indel, NO bl] + cat_log_prior, then bl via CLI order; task #83).
    let cur_prior = full_prior_from_param(prior_terms.with_sub_owner(cat_log_prior(rs, history)), bl_prior_rate, history, mode2);
    let mut patched = rs.clone();
    patched.sampled.z_map = rep.new_z_map.clone();
    patched.sampled.profiles = rep.new_profiles.clone();
    let new_prior = full_prior_from_param(prior_terms.with_sub_owner(cat_log_prior(&patched, &h_prime)), bl_prior_rate, &h_prime, mode2);
    let prior_delta = new_prior - cur_prior;
    // TS buildAlignProposal fold: logAccept = (logHR + priorDelta) + hookLogHR; accept draw LAST.
    let log_accept = (kernel_log_hr + prior_delta) + hook_log_hr;
    let accept_draw = child.random().dln();
    let accepted = kernel_accept(accept_draw, log_accept, &h_prime, &caps);
    if accepted {
        let new_cat_ll = engine_likelihood(&h_prime, &SubFactor::Cat(&patched, t_sub), indel_factor, table, trait_ref);
        *history = h_prime;
        *cur_ll = new_cat_ll;
        rs.sampled.z_map = rep.new_z_map;
        rs.sampled.profiles = rep.new_profiles;
    }
    (log_accept, accepted)
}

/// CAT alignBranch (§A2 INC-1): Holmes-Bruno single-branch realign under the CAT `onHistoryProposed` seam.
/// The realign PROPOSAL (SamplePaths + AlignNodes fwd/rev) uses the BASE generator `q`/`pi` (CAT's resident
/// generator IS base — the per-column mixture lives in the z-map/profiles, not the folded Q), exactly the
/// `align_branch_move` proposal, then `cat_realign_fold` fires the repair + assembles the fold.
#[allow(clippy::too_many_arguments)]
pub(crate) fn align_branch_move_cat(
    history: &mut History, cur_ll: &mut f64, child: &mut MersenneTwister, rs: &mut CatResident,
    ctx: &MoveCtx, mode2: Option<&Mode2State>,
) -> (u8, f64, bool) {
    let MoveCtx { q, pi, lambda, mu, r_frag, bl_prior_rate, sub: sub_snap, caps, spaces, indel_factor, band_width, trait_ref, prior_terms, .. } = *ctx;
    let table = spaces.target().table();
    const MT_ALIGN_BRANCH: u8 = 5;
    // INC-O1 item 8: shared forward prefix (branch pick → SamplePaths → over-length guard → delete).
    let AlignBranchPrefix { bk, u, v, psi_uv, hm, hx, ell, guide_fwd, log_fwd } =
        match align_branch_prefix(history, child, lambda, mu, r_frag, sub_snap.mix.t_indel, caps.proposal_seq_cap, band_width, ctx.branch_pick, false) {
            Some(p) => p,
            None => return (MT_ALIGN_BRANCH, f64::NEG_INFINITY, false),
        };
    // INC-O1 item 8: the shared align core — DECOUPLED base generator (q/pi/sub_snap.mix/table).
    let AlignBranchCore { log_h1, log_h2, log_rev, h_prime } =
        align_branch_core(history, &hm, u, &hx, v, ell, &psi_uv, bk, guide_fwd.as_deref(),
            // ⛔ INTENTIONAL: the DECOUPLED BASE is the TARGET space's generator (this arm runs with the
            // owner RESIDENT and scores the realign on the base fold) — NOT `spaces.proposal()`.
            ProposalSpace::decoupled_base(spaces.target()), lambda, mu, r_frag, band_width, None, child);
    let (log_hr, accepted) = cat_realign_fold(
        history, cur_ll, rs, child, h_prime, log_h2 - log_h1, log_h1.is_finite() && log_fwd.is_finite(), log_fwd, log_rev,
        q, pi, bl_prior_rate, sub_snap, mode2, caps, table, indel_factor, trait_ref, prior_terms,
    );
    (MT_ALIGN_BRANCH, log_hr, accepted)
}

/// ★★★ TKF-DP cap-2 **PINNED-PAIR REALIGN** — `alignBranch` under `--tkfdp-realign` (I-31, F2.5b "real
/// S-1", `\secref{tkfdp-column-changing}`'s "Pinned-pair realign" paragraph).
///
/// The composite `unpair → realign → repair` collapses to a single ordinary alignment move when the
/// realigned span is bounded by two coevolved columns that are MATCHES on the branch: every interior
/// column is then a singleton, the realign maps singletons to singletons, and `C' = C` — *"no key is
/// redrawn, so the cap-2 cap is never tested and no draw is declined"*.
///
/// ⛔⛔ **WHY THERE IS NO PRIOR TERM AT ALL**, where `cat_realign_fold` carries two:
///   * `alignBranch` changes one branch's pairwise alignment and **never a branch length**, so
///     `realign_prior_delta` is provably EXACTLY `0.0` (the base mover's own comment says so);
///   * the CRP partition prior cancels because `C' = C` — the spec's *"why the prior cancels"* paragraph,
///     and here it is the trivial case of it rather than the projectivity argument.
/// ⇒ the fold is the ordinary realign accept with the CLUSTER-AWARE likelihood as the target.
///
/// ⚠ **THE PROPOSAL IS SCORED DECOUPLED, AND BOTH FACTORS ARE STRIPPED.**  TS declares
/// `realignDecoupledFactors: ['substitution-felsenstein', 'coupling-excess']` (`column-crp.ts:317`) — not
/// just the substitution one as CAT does — so the proposal runs on `ProposalSpace::decoupled_base` and the
/// coupling never enters the proposal density, only the accept.
///
/// ★ **THE ANCHOR TERM CANCELS, AND IT IS COMPUTED RATHER THAN ASSUMED.**  Both directions select
/// uniformly over the region's realignable spans, and the partition is invariant across the move — hence
/// the coupled-column set, each column's pin/wall status, and therefore `n_spans` are invariant.  The fold
/// below forms `log_env_rev − log_env_fwd` explicitly from two independent counts instead of writing `0.0`:
/// if they ever differ, the Hastings ratio is wrong and this shows it, whereas a hardcoded zero would hide
/// it.  ⚠ `align_branch` cannot change a node's LENGTH (δ ≡ 0), so the reverse count is taken on the same
/// column keys — which is exactly why the reference's seqpos-shift re-key is the identity here.
#[allow(clippy::too_many_arguments)]
pub(crate) fn align_branch_move_tkfdp(
    history: &mut History, cur_ll: &mut f64, child: &mut MersenneTwister, rs: &TkfDpResident,
    ctx: &MoveCtx,
) -> (u8, f64, bool) {
    let MoveCtx { lambda, mu, r_frag, sub: sub_snap, caps, spaces, indel_factor, band_width, trait_ref, .. } = *ctx;
    let table = spaces.target().table();
    const MT_ALIGN_BRANCH: u8 = 5;
    let AlignBranchPrefix { bk, u, v, psi_uv, hm, hx, ell, guide_fwd, log_fwd } =
        match align_branch_prefix(history, child, lambda, mu, r_frag, sub_snap.mix.t_indel, caps.proposal_seq_cap, band_width, ctx.branch_pick, /* want_guide: a §X3 box follows */ true) {
            Some(p) => p,
            None => return (MT_ALIGN_BRANCH, f64::NEG_INFINITY, false),
        };

    // ── the pinned span, over the CURRENT MSA ──────────────────────────────────────────────────────
    let region: FxHashSet<Node> = [u, v].into_iter().collect();
    let (msa0, keys0) = crate::engine::submodels::tkfdp_msa_and_column_keys(history, rs.cfg.leaf_names.as_ref());
    // ⛔ ONE rng draw, taken unconditionally so the stream does not depend on whether a span exists — the
    //    phase hazard this estate has measured repeatedly (a conditional draw re-phases every later move).
    let u_pick = child.random();
    let span = crate::engine::submodels::tkfdp_select_pinned_realign_span(
        &msa0, &keys0, &rs.sampled.partition, &region, u_pick,
    );
    let Some(span) = span else {
        // No realignable span on this branch ⇒ the move is a no-op REJECT.  ⚠ It must not fall through to
        // a full-envelope realign: that would move a coupled column, which is the one thing the pinned
        // form exists to prevent (the reference returns `null` and `alignBranch` becomes a no-op).
        return (MT_ALIGN_BRANCH, f64::NEG_INFINITY, false);
    };
    // §X3 box, in the `(u, v)` frame.  Both anchors are PINS, so each resolves at BOTH nodes by
    // construction; the `+1` bridges 0-based seqpos → the 1-based DP MATCH cell, exactly as
    // `triad.rs`'s resolver does.  ⚠ No `aligned_pos` indirection is needed here (unlike the graft frame,
    // whose midpoint `m` is a NEW node): `u` and `v` both exist in this MSA.
    let resolve = |ix: usize| -> Option<[usize; 2]> {
        let col = &msa0[ix];
        Some([
            col_get(col, u)? + 1,
            col_get(col, v)? + 1,
        ])
    };
    let (Some(c1), Some(c2)) = (resolve(span.anchors[0]), resolve(span.anchors[1])) else {
        return (MT_ALIGN_BRANCH, f64::NEG_INFINITY, false);
    };
    let box_coords = Some([c1[0], c1[1], c2[0], c2[1]]);

    // ── the realign, proposal-scored on the DECOUPLED BASE ─────────────────────────────────────────
    let AlignBranchCore { log_h1, log_h2, log_rev, h_prime } =
        align_branch_core(history, &hm, u, &hx, v, ell, &psi_uv, bk, guide_fwd.as_deref(),
            ProposalSpace::decoupled_base(spaces.target()), lambda, mu, r_frag, band_width, box_coords, child);

    // ── the anchor-selection Hastings, FORMED rather than assumed zero ─────────────────────────────
    let (msa1, keys1) = crate::engine::submodels::tkfdp_msa_and_column_keys(&h_prime, rs.cfg.leaf_names.as_ref());
    let n_rev = crate::engine::submodels::tkfdp_pinned_realign_spans(&msa1, &keys1, &rs.sampled.partition, &region).len();
    let log_env_fwd = -(span.n_spans as f64).dln();
    let log_env_rev = if n_rev > 0 { -(n_rev as f64).dln() } else { f64::NEG_INFINITY };

    // ── the target: the CLUSTER-AWARE likelihood, at both states ───────────────────────────────────
    // ⛔ `ctx.target_likelihood` is NOT usable here: `MoveCtx.sub_owner` forces `tkfdp` to `None`, so it
    //    would return the DECOUPLED BASE — correct for the proposal and wrong for the accept.
    let tkfdp_fac = SubFactor::TkfDp(rs, sub_snap.mix.t_sub);
    let new_ll = engine_likelihood(&h_prime, &tkfdp_fac, indel_factor, table, trait_ref);

    // The base mover's grouping, with the env term folded FIRST — the add position the sibling arms
    // document as bit-load-bearing.
    let mut log_hr = (log_h2 - log_h1) + (log_env_rev - log_env_fwd) + (((log_rev - log_fwd) + new_ll) - *cur_ll);
    if !log_h1.is_finite() || !log_fwd.is_finite() {
        log_hr = f64::NEG_INFINITY;
    }
    // ★ The base mover's tail verbatim, including `realign_prior_delta` — which is EXACTLY 0.0 here (no
    //   branch-length change) and is kept for the same reason the base keeps it: a uniform realign shape.
    //   ⚠ It is the TREE/branch-length prior, NOT the CRP partition prior; the latter cancels under C' = C.
    log_hr += realign_prior_delta(&h_prime, history, ctx.bl_prior_rate, ctx.prior_terms);
    let accept_draw = child.random().dln();
    // Post-accept length-cap flip (the runner's respectsLengthCap); the draw is consumed regardless.
    let accepted = kernel_accept(accept_draw, log_hr, &h_prime, &caps);
    if accepted {
        *history = h_prime;
        *cur_ll = new_ll;
    }
    (MT_ALIGN_BRANCH, log_hr, accepted)
}

/// branch-site-ω (F2.12, Yang-Nielsen model A) moving-alignment born-only column repair (§A2 INC-3) — the
/// engine port of `branchSiteColumnChangingRepair` (branch-site-omega-repair.ts:102,
/// `\secref{branchsite-moving-align}`).  The FINITE-mixture sibling of [`cat_column_changing_repair`]: 4
/// FIXED site-classes with an explicit length-4 weight vector `w` — NO CRP, NO `G₀` profile draw (the 4
/// generators are fixed by the current (ω0,ω2)).  Diffs old/new columns by the lossless coord key
/// ([`cat_coord_keys`], shared), carries persisting columns' site-classes, seats BORN columns from the
/// categorical prior predictive `z ~ Cat(w)` (one `draw_by_weights(w)` per born, in `born.sort()` order),
/// and returns the assigned-class masked branch-site logL of h'/h + the fwd/reverse seat densities + the
/// repaired class map — WITHOUT the base `ℓ_base` subtraction (the fold recomputes it at the SAME bits so
/// it cancels in float, plan landmine #3).  `w` is UNCHANGED by a column move (the Dirichlet + Gamma
/// factors are column-independent); the multinomial allocation `Σ_k n_k log w_k` changes by exactly
/// `Σ_born log w_{z'} − Σ_destroyed log w_{z}`, which the born-seat `(rev_seat − fwd_seat)` cancels.
pub(crate) struct BranchSiteRepairOut {
    pub(crate) new_z_map: FxHashMap<String, usize>, // coord-key → site-class 0..3 over the NEW columns
    pub(crate) l_bs_new: f64,                       // assigned-class masked branch-site logL of h' under z'
    pub(crate) l_bs_old: f64,                       // assigned-class masked branch-site logL of h under z
    pub(crate) fwd_seat: f64,                       // Σ_born log w_{z'} (forward born-seat density)
    pub(crate) rev_seat: f64,                       // Σ_destroyed log w_{z} (reverse un-birth density)
}

pub(crate) fn branch_site_column_changing_repair(
    history: &History, rs: &BranchSiteOmegaResident, h_prime: &History, child: &mut MersenneTwister, table: &ObsTable,
) -> BranchSiteRepairOut {
    let w = &rs.sampled.weights; // length-4 weights; UNCHANGED by a column-changing move
    let log_w: Vec<f64> = w.iter().map(|x| x.max(1e-300).dln()).collect(); // TS Util.log(max(x,1e-300))
    let z = &rs.sampled.z_map;

    let old_keys = cat_coord_keys(history, rs.cfg.leaf_names.as_ref());
    let new_keys = cat_coord_keys(h_prime, rs.cfg.leaf_names.as_ref());
    let old_set: FxHashSet<&String> = old_keys.iter().collect();
    let new_set: FxHashSet<&String> = new_keys.iter().collect();

    // born = new keys not in old (TS `for (h of newKeys) if (!oldKeys.has(h)) born.push(h)` THEN born.sort()).
    let mut born: Vec<String> = new_keys.iter().filter(|h| !old_set.contains(*h)).cloned().collect();
    born.sort(); // String lexicographic (= JS born.sort() byte order for the ASCII coord keys)

    // z' over the NEW columns: persisting carry their class; born seat from Cat(w).
    let mut z_prime: FxHashMap<String, usize> = FxHashMap::default();
    for h in &new_keys {
        if old_set.contains(h) {
            z_prime.insert(h.clone(), *z.get(h).unwrap_or(&0));
        }
    }
    let mut fwd_seat = 0.0f64;
    for b in &born {
        let k = draw_by_weights(w, child);
        z_prime.insert(b.clone(), k);
        fwd_seat += log_w[k]; // forward born-seat density Σ_born log w_{z'}
    }

    // reverse born-seat: destroyed (old not in new) would be re-seated from Cat(w) on the reverse move.
    let mut rev_seat = 0.0f64;
    for h in &old_keys {
        if !new_set.contains(h) {
            rev_seat += log_w[*z.get(h).unwrap_or(&0)]; // Σ_destroyed log w_{z}
        }
    }

    // assigned-class masked branch-site substitution logL (TS branchSiteSubLogL; the §A0-validated override).
    let l_bs_new = branch_site_omega_log_sub_h(
        h_prime, rs.cfg.kappa, &rs.cfg.codon_freqs, rs.cfg.normalize, &rs.cfg.fg_set, rs.sampled.omega0, rs.sampled.omega2,
        rs.cfg.leaf_names.as_ref(), Some(&z_prime), None, table,
    );
    let l_bs_old = branch_site_omega_log_sub_h(
        history, rs.cfg.kappa, &rs.cfg.codon_freqs, rs.cfg.normalize, &rs.cfg.fg_set, rs.sampled.omega0, rs.sampled.omega2,
        rs.cfg.leaf_names.as_ref(), Some(z), None, table,
    );

    BranchSiteRepairOut { new_z_map: z_prime, l_bs_new, l_bs_old, fwd_seat, rev_seat }
}

/// The shared branch-site-ω moving-alignment accept fold (§A2 INC-3) — the branch-site analogue of
/// [`cat_realign_fold`].  Takes a DECOUPLED realign proposal (`h_prime` + its base-generator densities),
/// fires the born-only [`branch_site_column_changing_repair`] in the mid-move rng slot, and assembles the
/// EXACT TS `buildAlignProposal` fold `logAccept = (kernel_log_hr + prior_delta) + hook_log_hr`, accept
/// draw LAST.  The base substitution logL is computed by BOTH the kernel target (`new_ll_base`) AND the
/// hook (`l_base_new` via `log_sub_history`) at the SAME bits ⇒ cancels in float EXACTLY as TS's two
/// equal evaluations do (plan landmine #3, no telescoping residual).  Mutates `history`/`cur_ll`/`rs` on
/// accept; `cur_ll` tracks the branch-site likelihood (`L_bs(h',z') + indel(h')`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn branch_site_realign_fold(
    history: &mut History, cur_ll: &mut f64, rs: &mut BranchSiteOmegaResident, child: &mut MersenneTwister,
    h_prime: History, rewind_hr: f64, proposal_finite: bool, log_fwd: f64, log_rev: f64,
    q: &[f64], pi: &[f64],
    bl_prior_rate: Option<f64>, sub_snap: SubModel, mode2: Option<&Mode2State>,
    caps: CapCfg, table: &ObsTable, indel_factor: &IndelFactor, trait_ref: Option<&TraitModel>, prior_terms: PriorTerms,
) -> (f64, bool) {
    // Decoupled base target (realign scored on the BASE generator q/pi = GY94(ω=1); mix trivial for
    // branch-site).  Only the SUBSTITUTION factor is decoupled ⇒ the §A5 trait factor rides in both base
    // evals and in the accepted `cur_ll` (see `cat_realign_fold`); `None` ⇒ byte-identical.
    let base_fac = SubFactor::Folded { q, pi, mix: sub_snap.mix };
    let new_ll_base = engine_likelihood(&h_prime, &base_fac, indel_factor, table, trait_ref);
    let cur_ll_base = engine_likelihood(history, &base_fac, indel_factor, table, trait_ref);
    let mut kernel_log_hr = rewind_hr + (((log_rev - log_fwd) + new_ll_base) - cur_ll_base);
    if !proposal_finite {
        kernel_log_hr = f64::NEG_INFINITY;
    }
    // Base-only substitution logL for the hook cancellation (SAME bits as new_ll_base's sub component).
    let l_base_new = log_sub_history(&h_prime, q, pi, table);
    let l_base_old = log_sub_history(history, q, pi, table);
    // Born-only repair (mid-move rng: draw_by_weights per born over the 4 fixed classes; NO G₀).
    let rep = branch_site_column_changing_repair(history, rs, &h_prime, child, table);
    let hook_log_hr = (rep.l_bs_new - l_base_new) - (rep.l_bs_old - l_base_old) + (rep.rev_seat - rep.fwd_seat);
    // priorDelta = sumPrior(h', z'patched) − sumPrior(h, z) — the full_prior_from_param fold the branch-site
    // reassign/weight/ω arms use (e_prior[indel, NO bl] + branch_site prior, then bl via CLI order; task #83).
    let cur_prior = full_prior_from_param(prior_terms.with_sub_owner(branch_site_omega_log_prior(rs, history)), bl_prior_rate, history, mode2);
    let mut patched = rs.clone();
    patched.sampled.z_map = rep.new_z_map.clone();
    let new_prior = full_prior_from_param(prior_terms.with_sub_owner(branch_site_omega_log_prior(&patched, &h_prime)), bl_prior_rate, &h_prime, mode2);
    let prior_delta = new_prior - cur_prior;
    let log_accept = (kernel_log_hr + prior_delta) + hook_log_hr;
    let accept_draw = child.random().dln();
    let accepted = kernel_accept(accept_draw, log_accept, &h_prime, &caps);
    if accepted {
        let new_bs_ll = engine_likelihood(&h_prime, &SubFactor::BranchSiteOmega(&patched, sub_snap.mix.t_sub), indel_factor, table, trait_ref);
        *history = h_prime;
        *cur_ll = new_bs_ll;
        rs.sampled.z_map = rep.new_z_map;
    }
    (log_accept, accepted)
}

/// branch-site-ω alignBranch (§A2 INC-3): Holmes-Bruno single-branch realign under the branch-site
/// `onHistoryProposed` seam.  The realign PROPOSAL uses the BASE generator `q`/`pi` (= GY94(ω=1), the
/// decoupled realign scorer), exactly `align_branch_move`/`align_branch_move_cat`, then
/// `branch_site_realign_fold` fires the repair + assembles the fold.
#[allow(clippy::too_many_arguments)]
pub(crate) fn align_branch_move_branchsite(
    history: &mut History, cur_ll: &mut f64, child: &mut MersenneTwister, rs: &mut BranchSiteOmegaResident,
    ctx: &MoveCtx, mode2: Option<&Mode2State>,
) -> (u8, f64, bool) {
    let MoveCtx { q, pi, lambda, mu, r_frag, bl_prior_rate, sub: sub_snap, caps, spaces, indel_factor, band_width, trait_ref, prior_terms, .. } = *ctx;
    let table = spaces.target().table();
    const MT_ALIGN_BRANCH: u8 = 5;
    // INC-O1 item 8: shared forward prefix (branch pick → SamplePaths → over-length guard → delete).
    let AlignBranchPrefix { bk, u, v, psi_uv, hm, hx, ell, guide_fwd, log_fwd } =
        match align_branch_prefix(history, child, lambda, mu, r_frag, sub_snap.mix.t_indel, caps.proposal_seq_cap, band_width, ctx.branch_pick, false) {
            Some(p) => p,
            None => return (MT_ALIGN_BRANCH, f64::NEG_INFINITY, false),
        };
    // INC-O1 item 8: the shared align core — DECOUPLED base generator (q/pi/sub_snap.mix/table).
    let AlignBranchCore { log_h1, log_h2, log_rev, h_prime } =
        align_branch_core(history, &hm, u, &hx, v, ell, &psi_uv, bk, guide_fwd.as_deref(),
            // ⛔ INTENTIONAL: the DECOUPLED BASE is the TARGET space's generator (this arm runs with the
            // owner RESIDENT and scores the realign on the base fold) — NOT `spaces.proposal()`.
            ProposalSpace::decoupled_base(spaces.target()), lambda, mu, r_frag, band_width, None, child);
    let (log_hr, accepted) = branch_site_realign_fold(
        history, cur_ll, rs, child, h_prime, log_h2 - log_h1, log_h1.is_finite() && log_fwd.is_finite(), log_fwd, log_rev,
        q, pi, bl_prior_rate, sub_snap, mode2, caps, table, indel_factor, trait_ref, prior_terms,
    );
    (MT_ALIGN_BRANCH, log_hr, accepted)
}

/// The alignNode move (Redelings-Suchard 3-star realign) — port of the runner's
/// `tryAlignNodeProposal` → `AlignSubtree` on region `{m,a,b,c}` (root `a`, ordered leaves
/// `[b,c]`).  The peel is exactly one STD + one DEG iter, so it is specialised here (vs the
/// general AlignSubtree recursion).  `child` is the ALREADY-FORKED move rng.  Child rng flow:
/// node pick (1) → SamplePaths (3 branches, gap draws) → DEG rewind (AlignNodes SMIDE traceback)
/// → STD rewind (SplitAndAlign = SampleMidpoint triad+restore THEN AlignNodes) → accept (1).
/// logHR = Σ(log_h2−log_h1) [rewind] + log_rev − log_fwd [SamplePaths] + Δ full-target.
#[allow(clippy::too_many_arguments)]
pub(crate) fn align_node_move(
    history: &mut History, cur_ll: &mut f64, child: &mut MersenneTwister,
    // `q`/`pi` score the TARGET (`new_ll`, current params); `scorer_q`/`scorer_pi` (base `params.sub`)
    // score the align PROPOSAL density — see the note on `align_branch_move`.  Equal (byte-identical) for
    // non-sampled / +Γ chains; distinct for a sampled substitution model (GY94 ω / GTR).
    ctx: &MoveCtx,
    // §A2 INC-1b: Some ⇒ a CAT chain — divert the fold to `cat_realign_fold` (the moving-alignment born-only
    // column repair) at the fold point.  None ⇒ the ordinary base fold runs ⇒ byte-identical.
    cat_arm: Option<&mut CatResident>, cat_mode2: Option<&Mode2State>,
    // §A2 INC-3: Some ⇒ a branch-site-ω moving chain — divert to `branch_site_realign_fold`.
    bs_arm: Option<&mut BranchSiteOmegaResident>,
    // §A2 INC-2: Some ⇒ a MixDom (withIndelOrdering) chain — divert to `mixdom_realign_fold` (ψ reconcile +
    // telescoped ordered target).  None ⇒ the ordinary base fold ⇒ byte-identical.
    md_arm: Option<&mut MixDomResident>, so_arm: Option<&mut SummedOutResident>) -> (u8, f64, bool) {
    let MoveCtx { q, pi, lambda, mu, r_frag, bl_prior_rate, sub, caps, spaces, indel_factor, band_width, trait_ref, prior_terms, .. } = *ctx;
    let table = spaces.target().table();
    let prop_space = spaces.proposal();
    const MT_ALIGN_NODE: u8 = 6;
    // §X1 guide-MSA builder (canonical root): BuildMSA(h) for the STD split_and_align relay's GetPair.
    let bmsa = |h: &History| -> Vec<Vec<(Node, usize)>> {
        let r = canonical_root(&h.tree);
        let d = directed_topology(&h.tree, r);
        let p = postorder(&h.tree, r);
        build_msa(h, r, &d, &p)
    };
    // 1. Pick a degree-3 node m (canonical ascending), 1 child draw.
    let mut internal: Vec<Node> =
        get_tree_nodes(&history.tree).into_iter().filter(|&n| degree(n, &history.tree) == 3).collect();
    if internal.is_empty() {
        return (MT_ALIGN_NODE, f64::NEG_INFINITY, false);
    }
    internal.sort_unstable();
    let m = internal[((child.random() * internal.len() as f64).floor() as usize).min(internal.len() - 1)];
    // Neighbours a<b<c.
    let mut nb: Vec<Node> = Vec::new();
    for &bk in history.tree.iter() {
        let (u, v) = parse_branch(bk);
        if u == m {
            nb.push(v);
        } else if v == m {
            nb.push(u);
        }
    }
    if nb.len() != 3 {
        return (MT_ALIGN_NODE, f64::NEG_INFINITY, false);
    }
    nb.sort_unstable();
    let (a, bn, cn) = (nb[0], nb[1], nb[2]);
    // Original sub-branch lengths (captured before any surgery).
    let l_am = *history.branch_length.get(&make_branch_key(a, m)).unwrap_or(&0.0);
    let l_mc = *history.branch_length.get(&make_branch_key(cn, m)).unwrap_or(&0.0);
    // 2. SamplePaths on the 3 region branches (canonical order), root a.
    let mut subtree = vec![make_branch_key(a, m), make_branch_key(bn, m), make_branch_key(cn, m)];
    subtree.sort_unstable();
    let (sampled, log_fwd) = sample_paths(&mut || child.random(), &subtree, a, history, lambda, mu, r_frag, sub.mix.t_indel);
    // Forward over-length guard (AlignSubtree, ts/mcmc.ts:2293): reject BEFORE the rewind.
    if caps.proposal_seq_cap.is_finite()
        && max_proposed_node_len(sampled.iter().map(|(_, p)| p.as_slice())) as f64 > caps.proposal_seq_cap
    {
        return (MT_ALIGN_NODE, f64::NEG_INFINITY, false);
    }
    let psi: FxHashMap<BranchKey, Vec<u8>> = sampled.into_iter().collect();
    let psi_am = psi.get(&make_branch_key(a, m)).cloned().unwrap_or_default(); // a→m
    let psi_mb = psi.get(&make_branch_key(bn, m)).cloned().unwrap_or_default(); // m→b
    let psi_mc = psi.get(&make_branch_key(cn, m)).cloned().unwrap_or_default(); // m→c
    // 3. Record (peel): STD(l=a,m,n=b,x=c) then DEG(a,x=b).  phi_ab = compose(psi_am, psi_mb).
    let phi_ab = compose_smide_state_paths(&psi_am, &psi_mb);
    let (h_after_del_mc, hx_c, _l_mc2) = delete_branch(history, m, cn); // remove (m,c)
    let history_ln = merge_branches(a, m, bn, &h_after_del_mc); // (a,m)+(m,b) → (a,b)
    let (history_flat, hx_b, l_ab) = delete_branch(&history_ln, a, bn); // a-side + b-side
    // 4a. Rewind DEG (x=b, m'=a): AlignNodes(a, b) on the flat history.
    // §X1 DEG band center: fwd = the OLD (a,b) composed path; rev = the just-sampled fwd path.
    let g_deg_fwd = if band_width.is_finite() { Some(state_path_to_pair_align(&phi_ab)) } else { None };
    let (phi_ab_new, log_h1_deg, _) = align_nodes(&history_flat, a, &hx_b, bn, l_ab, prop_space.sub(), lambda, mu, r_frag, None, g_deg_fwd.as_deref(), band_width, None, None, &mut || child.random());
    let g_deg_rev = if band_width.is_finite() { Some(state_path_to_pair_align(&phi_ab_new)) } else { None };
    let log_h2_deg = log_align_nodes_prob(&history_flat, a, &hx_b, bn, l_ab, &phi_ab, prop_space.sub(), lambda, mu, r_frag, None, g_deg_rev.as_deref(), band_width, None, None);
    let history_prime1 = add_branch(a, bn, &history_flat, &hx_b, l_ab, state_path_to_pair_align(&phi_ab_new));
    // 4b. Rewind STD (x=c, l=a,m,n=b): SplitAndAlign inserts m on (a,b), attaches c.  Proposal density
    // over the BASE generator (scorer_q); target (new_ll) over the current q.
    // §X1 STD band: relay_k None (rewindIterStd's legacy bl pick); fwd guide_msa = BuildMSA(original
    // history), rev guide_msa = BuildMSA(h_mx) [the fwd-realigned history] — TS's per-direction guideMSA.
    let g_std_fwd = if band_width.is_finite() { bmsa(history) } else { Vec::new() };
    let (_phi_am_new, _phi_mb_new, _phi_mc_new, h_mx, log_h1_std, _, _) =
        split_and_align(&mut || child.random(), a, m, bn, cn, &history_prime1, &hx_c, &phi_ab_new, l_am, l_mc, prop_space.sub(), lambda, mu, r_frag, false, None, None, &g_std_fwd, band_width, &[], None, &mut None);
    let g_std_rev = if band_width.is_finite() { bmsa(&h_mx) } else { Vec::new() };
    let (log_h2_std, _, _) = log_split_and_align_prob(a, m, bn, cn, history, &psi_am, &psi_mb, &psi_mc, prop_space.sub(), lambda, mu, r_frag, false, None, &g_std_rev, band_width, &[], None, &mut None);
    // 5. Reverse SamplePaths density on the rebuilt history, using the post-rebuild paths.
    let post_rebuild: Vec<(BranchKey, Vec<u8>)> = vec![
        (make_branch_key(a, m), _phi_am_new),
        (make_branch_key(bn, m), _phi_mb_new),
        (make_branch_key(cn, m), _phi_mc_new),
    ];
    let log_rev = log_sampled_paths_prob(&subtree, a, &h_mx, &post_rebuild, lambda, mu, r_frag, sub.mix.t_indel);
    // Cluster A: the ACTIVE factor (CO-2 per-branch ω when resident, else the Folded base fold).
    let new_ll = ctx.target_likelihood(&h_mx);
    let log_proposal_ratio = (log_h2_deg - log_h1_deg) + (log_h2_std - log_h1_std);
    // §A2 INC-1b: a CAT chain diverts to the moving-alignment born-only repair (rewind_hr = log_proposal_ratio,
    // the DEG+STD rewind Hastings; underflow guard = the same three-density finiteness check).
    if let Some(rs) = cat_arm {
        let (hr, acc) = cat_realign_fold(
            history, cur_ll, rs, child, h_mx, log_proposal_ratio,
            log_h1_deg.is_finite() && log_h1_std.is_finite() && log_fwd.is_finite(), log_fwd, log_rev,
            q, pi, bl_prior_rate, sub, cat_mode2, caps, table, indel_factor, trait_ref, prior_terms,
        );
        return (MT_ALIGN_NODE, hr, acc);
    }
    // §A2 INC-3: a branch-site-ω moving chain diverts to the finite-mixture born-only repair fold.
    if let Some(rs) = bs_arm {
        let (hr, acc) = branch_site_realign_fold(
            history, cur_ll, rs, child, h_mx, log_proposal_ratio,
            log_h1_deg.is_finite() && log_h1_std.is_finite() && log_fwd.is_finite(), log_fwd, log_rev,
            q, pi, bl_prior_rate, sub, cat_mode2, caps, table, indel_factor, trait_ref, prior_terms,
        );
        return (MT_ALIGN_NODE, hr, acc);
    }
    // CO-3: a summed-out chain diverts to the anc-reconcile fold (same rewind_hr + densities as MixDom).
    if let Some(so) = so_arm {
        let (hr, acc) = summed_out_realign_fold(
            history, cur_ll, so, child, h_mx, log_proposal_ratio,
            log_h1_deg.is_finite() && log_h1_std.is_finite() && log_fwd.is_finite(), log_fwd, log_rev,
            q, pi, sub.mix, lambda, mu, r_frag, caps, table, indel_factor, trait_ref,
        );
        return (MT_ALIGN_NODE, hr, acc);
    }
    // §A2 INC-2: a MixDom chain diverts to the ψ-reconcile + telescoped ordered-target fold.  rewind_hr =
    // log_proposal_ratio (the DEG+STD rewind Hastings); the underflow guard = the same three-density check.
    if let Some(md) = md_arm {
        let (hr, acc) = mixdom_realign_fold(
            history, cur_ll, md, child, h_mx, log_proposal_ratio,
            log_h1_deg.is_finite() && log_h1_std.is_finite() && log_fwd.is_finite(), log_fwd, log_rev,
            q, pi, sub.mix, lambda, mu, r_frag, caps, table, indel_factor, trait_ref,
        );
        return (MT_ALIGN_NODE, hr, acc);
    }
    // logHR ASSOCIATION matched to TS AlignSubtree (see align_branch_move): TS assembles
    // `logProposalRatio + (((logRev − logFwd) + logTargetPrime) − logTargetHistory)`.
    let mut log_hr = log_proposal_ratio + (((log_rev - log_fwd) + new_ll) - *cur_ll);
    // Forward-underflow guard (AlignSubtree): reject if any forward density is non-finite.
    if !log_h1_deg.is_finite() || !log_h1_std.is_finite() || !log_fwd.is_finite() {
        log_hr = f64::NEG_INFINITY;
    }
    // TS buildAlignProposal fold (see realign_prior_delta): logAccept = kernelLogHR + priorDelta.  Non-zero
    // when a bl-prior sees alignNode's ~1-ULP branch-length perturbation; no-op otherwise.
    log_hr += realign_prior_delta(&h_mx, history, bl_prior_rate, prior_terms);
    let accept_draw = child.random().dln();
    // Post-accept length-cap flip (runner's respectsLengthCap on h_prime); draw consumed regardless.
    let accepted = kernel_accept(accept_draw, log_hr, &h_mx, &caps);
    if accepted {
        *history = h_mx;
        *cur_ll = new_ll;
    }
    (MT_ALIGN_NODE, log_hr, accepted)
}

/// BOT sentinel for a DEG split entry's `l`/`n` (ts BOT).
pub(crate) const AS_BOT: Node = u32::MAX;

/// One recorded peel split (ts `AlignSubtreeSplitEntry`): STD carries `(l,m,n,x)`, DEG carries
/// `(l=BOT, m, n=BOT, x)`.  `history_0` = the history AT the split; `history_x` = the peeled x-side.
pub(crate) struct AsSplit {
    pub(crate) l: Node,
    pub(crate) m: Node,
    pub(crate) n: Node,
    pub(crate) x: Node,
    pub(crate) history_0: History,
    pub(crate) history_x: History,
    pub(crate) l_lm: f64,
    pub(crate) l_mx: f64,
    // §X1 DEG band center: the (m,x) pairwise captured at delete time (TS DeleteBranch's a_mx), used as the
    // DEG-rewind forward guide.  Unused by STD iters + at Infinity.
    pub(crate) a_mx: Vec<[usize; 2]>,
}

/// Port of `ts/mcmc.ts AlignSubtreeRecordSplits` (general N-iter peel): pop each ordered leaf `x`,
/// find its parent `m` (rooted at `root`) + in-region siblings; |sibs|=1 ⇒ STD (MergeBranches
/// `(l,m)+(m,n)→(l,n)`, compose the two sampled paths into `phi_ln`); |sibs|=0 ⇒ DEG (m dangles).
/// Mutates `sampled` (adds merged `(l,n)` paths).  Returns `(splits, historyFlat)`.
pub(crate) fn align_subtree_record_splits(
    region: &FxHashSet<Node>, mut ordered_leaves: Vec<Node>, root: Node, history: &History,
    sampled: &mut FxHashMap<BranchKey, Vec<u8>>,
) -> (Vec<AsSplit>, History) {
    let mut splits = Vec::new();
    let mut cur = history.clone();
    while let Some(x) = ordered_leaves.pop() {
        let dir = directed_topology(&cur.tree, root);
        let m = match dir.parent.get(&x) {
            Some(&p) => p,
            None => return (splits, cur), // Parent(x) null — malformed; bail
        };
        let sibs: Vec<Node> = dir
            .children
            .get(&m)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|&c| c != x && region.contains(&c))
            .collect();
        let a_mx = oriented_pairs(&cur, make_branch_key(m, x), m); // §X1 DEG band center (pre-delete m→x)
        let (h_post_del, hx, l_mx) = delete_branch(&cur, m, x);
        if sibs.len() == 1 {
            let n = sibs[0];
            let l = match dir.parent.get(&m) {
                Some(&p) => p,
                None => return (splits, cur),
            };
            let llm = *cur.branch_length.get(&make_branch_key(l, m)).unwrap_or(&0.0);
            let history_ln = merge_branches(l, m, n, &h_post_del);
            let phi_lm = sampled.get(&make_branch_key(l, m)).cloned().unwrap_or_default();
            let phi_mn = sampled.get(&make_branch_key(m, n)).cloned().unwrap_or_default();
            let phi_ln = compose_smide_state_paths(&phi_lm, &phi_mn);
            sampled.insert(make_branch_key(l, n), phi_ln);
            splits.push(AsSplit { l, m, n, x, history_0: cur.clone(), history_x: hx, l_lm: llm, l_mx, a_mx });
            cur = history_ln;
        } else if sibs.is_empty() {
            splits.push(AsSplit { l: AS_BOT, m, n: AS_BOT, x, history_0: cur.clone(), history_x: hx, l_lm: 0.0, l_mx, a_mx });
            cur = h_post_del;
        } else {
            return (splits, cur); // non-peripheral root — unsupported (SampleSubtree never does this)
        }
    }
    (splits, cur)
}

/// Port of `ts/mcmc.ts AlignSubtreeRewindSplits` (general): replay `splits` in reverse — STD drives
/// `split_and_align` (fwd) + `log_split_and_align_prob` (rev, from `history_0`); DEG drives
/// `align_nodes` (fwd, on the accumulating `history_prime`) + `log_align_nodes_prob` (rev, from
/// DeleteBranch of `history_0`).  Returns `(history_prime, logProposalRatio, sumLog_h1, postRebuild)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn align_subtree_rewind_splits(
    splits: &[AsSplit], history_flat: History, sampled: &FxHashMap<BranchKey, Vec<u8>>, _root: Node,
    // ★ B3 step 3 — the align PROPOSAL peel space (was `q`/`pi`/`mix`/`table`): the caller passes the
    // PROPOSAL space (= TS `params.sub`), NOT the target/resident one.  See the note on `align_branch_move`.
    prop: ProposalSpace, lambda: f64, mu: f64, r_frag: f64, child: &mut MersenneTwister,
    // §X1: the SHARED fwd guide MSA = BuildMSA(move-input history) [TS AlignSubtree's guideMSA, used for
    // every STD fwd iter], + band_width (Infinity ⇒ full ⇒ byte-identical; empty guide_msa_shared then).
    guide_msa_shared: &[Vec<(Node, usize)>],
    band_width: f64,
    // §X3: the local-envelope 2-anchor COLUMNS drawn ONCE in align_subtree_move (SAME box across all iters,
    // like TS's single `envcoords`).  `Some` ⇒ per-frame STD box (via split_and_align) + frame-independent DEG
    // box (GetPairwiseEnvelopeCoordinates).  `None` ⇒ §X2/§X1 (byte-identical).
    box_cols: Option<&[Vec<(Node, usize)>; 2]>,
) -> (History, f64, f64, FxHashMap<BranchKey, Vec<u8>>) {
    // §X1 per-iter guide-MSA builder (canonical root): rev STD uses BuildMSA(h_mx) per TS.  Also built when
    // the §X3 box is present (its band-centre guide needs it even at band_width=Infinity).
    let want_guide = band_width.is_finite() || box_cols.is_some();
    let bmsa = |h: &History| -> Vec<Vec<(Node, usize)>> {
        let r = canonical_root(&h.tree);
        let d = directed_topology(&h.tree, r);
        let p = postorder(&h.tree, r);
        build_msa(h, r, &d, &p)
    };
    let mut history_prime = history_flat;
    let mut post_rebuild: FxHashMap<BranchKey, Vec<u8>> = sampled.clone();
    let mut log_hr = 0.0f64;
    let mut sum_log_h1 = 0.0f64;
    for split in splits.iter().rev() {
        if split.n != AS_BOT {
            // STD
            let phi_ln_acc = post_rebuild.get(&make_branch_key(split.l, split.n)).cloned().unwrap_or_default();
            let (phi_lm, phi_mn, phi_mx, h_mx, log_h1, _, _) = split_and_align(
                &mut || child.random(), split.l, split.m, split.n, split.x, &history_prime, &split.history_x,
                &phi_ln_acc, split.l_lm, split.l_mx, prop.sub(), lambda, mu, r_frag, false, None,
                None, guide_msa_shared, band_width, &[], box_cols, // §X1 STD fwd + §X2 no pins + §X3 box (alignSubtree ∉ reattach-family)
                &mut None, // INC-O2d: fresh cache per split (alignSubtree re-splits different trees ⇒ MUST NOT share)
            );
            let psi_lm = sampled.get(&make_branch_key(split.l, split.m)).cloned().unwrap_or_default();
            let psi_mn = sampled.get(&make_branch_key(split.m, split.n)).cloned().unwrap_or_default();
            let psi_mx = sampled.get(&make_branch_key(split.m, split.x)).cloned().unwrap_or_default();
            let g_std_rev = if want_guide { bmsa(&h_mx) } else { Vec::new() }; // §X1 rev: BuildMSA(h_mx) (+§X3)
            let (log_h2, _, _) = log_split_and_align_prob(
                split.l, split.m, split.n, split.x, &split.history_0, &psi_lm, &psi_mn, &psi_mx, prop.sub(), lambda, mu, r_frag, false,
                None, &g_std_rev, band_width, &[], box_cols, &mut None, // INC-O2d: fresh cache per split
            );
            log_hr += log_h2 - log_h1;
            sum_log_h1 += log_h1;
            post_rebuild.insert(make_branch_key(split.l, split.m), phi_lm);
            post_rebuild.insert(make_branch_key(split.m, split.n), phi_mn);
            post_rebuild.insert(make_branch_key(split.m, split.x), phi_mx);
            history_prime = h_mx;
        } else {
            // DEG
            let psi_mx = sampled.get(&make_branch_key(split.m, split.x)).cloned().unwrap_or_default();
            // §X3 DEG box: frame-INDEPENDENT GetPairwiseEnvelopeCoordinates(m, x, box_cols) — reads the anchor
            // columns' m,x positions DIRECTLY (+1 bridges to the DP match cell), the SAME box fwd + rev
            // (ts/mcmc.ts rewindIterDeg L2124 / history.ts GetPairwiseEnvelopeCoordinates L1098-1118).  A
            // column missing m or x ⇒ None (fall through to §X1/full), matching TS's `.get()`→undefined→null.
            let box_deg: Option<[usize; 4]> = box_cols.and_then(|[a1, a2]| {
                let resolve = |a: &Vec<(Node, usize)>| -> Option<[usize; 2]> {
                    Some([col_get(a, split.m)? + 1, col_get(a, split.x)? + 1])
                };
                match (resolve(a1), resolve(a2)) {
                    (Some(c1), Some(c2)) => Some([c1[0], c1[1], c2[0], c2[1]]),
                    _ => None,
                }
            });
            // §X1 DEG band center: fwd = the stored a_mx (pre-delete m→x); rev = the just-sampled fwd path.
            // Built when banding OR when the §X3 box is present (MPSP guide needs it at Infinity).
            let g_deg_fwd = if want_guide { Some(split.a_mx.clone()) } else { None };
            let (phi_mx, log_h1, _) = align_nodes(
                &history_prime, split.m, &split.history_x, split.x, split.l_mx, prop.sub(), lambda, mu, r_frag,
                None, g_deg_fwd.as_deref(), band_width, None, box_deg, &mut || child.random(),
            );
            let (hm0, hx0, _) = delete_branch(&split.history_0, split.m, split.x);
            let g_deg_rev = if want_guide { Some(state_path_to_pair_align(&phi_mx)) } else { None };
            let log_h2 = log_align_nodes_prob(&hm0, split.m, &hx0, split.x, split.l_mx, &psi_mx, prop.sub(), lambda, mu, r_frag, None, g_deg_rev.as_deref(), band_width, None, box_deg);
            log_hr += log_h2 - log_h1;
            sum_log_h1 += log_h1;
            let a_mx = state_path_to_pair_align(&phi_mx);
            post_rebuild.insert(make_branch_key(split.m, split.x), phi_mx);
            history_prime = add_branch(split.m, split.x, &history_prime, &split.history_x, split.l_mx, a_mx);
        }
    }
    (history_prime, log_hr, sum_log_h1, post_rebuild)
}

/// §X3 port of `ts/envelope.ts admissibleColumns`: the MSA columns assigning a coordinate to EVERY node in
/// `nodeset` (the fully-aligned columns), in BuildMSA (canonical, task #12) column order — so the uniform
/// 2-anchor pair draw indexes the SAME columns here as in the TS reference.
pub(crate) fn admissible_columns<'a>(msa: &'a [Vec<(Node, usize)>], nodeset: &FxHashSet<Node>) -> Vec<&'a Vec<(Node, usize)>> {
    msa.iter()
        .filter(|col| nodeset.iter().all(|&n| col_get(col.as_slice(), n).is_some()))
        .collect()
}

/// §X3 port of `ts/envelope.ts uniformAdmissibleLogEnvCoordsProposalProb`: the log density of the uniform
/// env-coord proposal.  `env_coords = None` (ε) ⇒ `0` iff `N<2` (the proposer's forced fallback) else `−∞`;
/// `Some` ⇒ `−∞` iff `N<2` else `−ln(N(N−1)/2)` — the `ln` via det-math (`.dln()` = TS `Util.log`, same libm).
pub(crate) fn uniform_admissible_log_env_coords_prob(msa: &[Vec<(Node, usize)>], nodeset: &FxHashSet<Node>, env_coords: Option<&[Vec<(Node, usize)>; 2]>) -> f64 {
    let n = admissible_columns(msa, nodeset).len();
    match env_coords {
        None => if n < 2 { 0.0 } else { NEG_INF },
        Some(_) => if n < 2 { NEG_INF } else { -(((n * (n - 1) / 2) as f64).dln()) },
    }
}

/// The alignSubtree move (random-subtree realign) — port of the runner's `tryAlignSubtreeProposal`
/// → `AlignSubtree` (general).  SampleSubtree → SamplePaths(region) → the N-iter peel/rewind → the
/// augmented-MH logHR.  `child` = the forked move rng.
#[allow(clippy::too_many_arguments)]
pub(crate) fn align_subtree_move(
    history: &mut History, cur_ll: &mut f64, child: &mut MersenneTwister, expansion_prob: f64,
    // `q`/`pi` score the TARGET (`new_ll`); `scorer_q`/`scorer_pi` (base `params.sub`) score the align
    // PROPOSAL density (the rewind) — see the note on `align_branch_move`.  Equal for non-sampled / +Γ.
    // alignSubtree CAN perturb a branch length by ~1 ULP in the rebuilt history ⇒ `realign_prior_delta`
    // folds the full `priorLogProb(h')−priorLogProb(h)` TS's buildAlignProposal adds (no-op without a prior).
    ctx: &MoveCtx,
    local_envelope: bool, // §X3 --local-envelope (false ⇒ no draw, no box ⇒ byte-identical to §X2)
    // §A2 INC-1b: Some ⇒ a CAT chain — divert to `cat_realign_fold`.  None ⇒ base fold ⇒ byte-identical.
    cat_arm: Option<&mut CatResident>, cat_mode2: Option<&Mode2State>,
    // §A2 INC-2: Some ⇒ a MixDom (withIndelOrdering) chain — divert to `mixdom_realign_fold`.  None ⇒ base.
    md_arm: Option<&mut MixDomResident>, so_arm: Option<&mut SummedOutResident>) -> (u8, f64, bool) {
    let MoveCtx { q, pi, lambda, mu, r_frag, bl_prior_rate, sub, caps, spaces, indel_factor, band_width, trait_ref, prior_terms, .. } = *ctx;
    let table = spaces.target().table();
    let prop_space = spaces.proposal();
    const MT_ALIGN_SUBTREE: u8 = 7;
    let (subtree, root, leaves) = sample_subtree(child, &history.tree, expansion_prob);
    if leaves.len() < 2 {
        return (MT_ALIGN_SUBTREE, f64::NEG_INFINITY, false);
    }
    let filtered: Vec<Node> = leaves.iter().copied().filter(|&l| l != root).collect();
    if filtered.len() < 2 {
        return (MT_ALIGN_SUBTREE, f64::NEG_INFINITY, false);
    }
    let mut region: FxHashSet<Node> = FxHashSet::default();
    for &bk in &subtree {
        let (u, v) = parse_branch(bk);
        region.insert(u);
        region.insert(v);
    }
    region.insert(root);
    // SamplePaths over the region branches (canonical order), root.
    let mut subtree_sorted = subtree.clone();
    subtree_sorted.sort_unstable();
    let (sampled_vec, log_fwd) = sample_paths(&mut || child.random(), &subtree_sorted, root, history, lambda, mu, r_frag, sub.mix.t_indel);
    // Forward over-length guard (AlignSubtree, ts/mcmc.ts:2293): reject BEFORE the rewind.
    if caps.proposal_seq_cap.is_finite()
        && max_proposed_node_len(sampled_vec.iter().map(|(_, p)| p.as_slice())) as f64 > caps.proposal_seq_cap
    {
        return (MT_ALIGN_SUBTREE, f64::NEG_INFINITY, false);
    }
    let mut sampled: FxHashMap<BranchKey, Vec<u8>> = sampled_vec.into_iter().collect();
    // §X1/§X3 shared fwd guide MSA = BuildMSA(move-input history) [TS AlignSubtree's guideMSA].  Built when
    // banding OR under --local-envelope (the env-coord draw + the box's band-centre/MPSP guide need it); empty
    // otherwise ⇒ byte-identical.  BEFORE the §X3 draw + RecordSplits, matching ts/mcmc.ts:2358.
    let guide_msa_shared: Vec<Vec<(Node, usize)>> = if band_width.is_finite() || local_envelope {
        let r = canonical_root(&history.tree);
        let d = directed_topology(&history.tree, r);
        let p = postorder(&history.tree, r);
        build_msa(history, r, &d, &p)
    } else {
        Vec::new()
    };
    // §X3 env-coord draw (ts/mcmc.ts:2361 uniformAdmissibleProposeEnvCoords): AFTER SamplePaths + the
    // over-length guard, BEFORE RecordSplits.  CONDITIONAL rng consumption — ONE child.random() iff ≥2
    // admissible columns (every nodesToRealign=`region` node present), else ZERO draws (TS returns null
    // before any rng()).  The admissible list is in BuildMSA (canonical, task #12) column order ⇒ the uniform
    // pair index selects the same columns as TS.  k = ⌊u·N(N−1)/2⌋ → the (i<j) pair via the linear→triangular
    // unrank loop.
    let box_cols: Option<[Vec<(Node, usize)>; 2]> = if local_envelope {
        let adm = admissible_columns(&guide_msa_shared, &region);
        let n = adm.len();
        if n < 2 {
            None
        } else {
            let total = (n * (n - 1) / 2) as f64;
            let k = (child.random() * total).floor() as usize;
            let mut i = 0usize;
            let mut remaining = k;
            while remaining >= n - 1 - i {
                remaining -= n - 1 - i;
                i += 1;
            }
            let j = i + 1 + remaining;
            Some([adm[i].clone(), adm[j].clone()])
        }
    } else {
        None
    };
    let (splits, history_flat) = align_subtree_record_splits(&region, filtered, root, history, &mut sampled);
    let (history_prime, log_proposal_ratio, sum_log_h1, post_rebuild) =
        align_subtree_rewind_splits(&splits, history_flat, &sampled, root, prop_space, lambda, mu, r_frag, child, &guide_msa_shared, band_width, box_cols.as_ref());
    // Reverse SamplePaths density on the rebuilt history for the region branches.
    let post_vec: Vec<(BranchKey, Vec<u8>)> =
        subtree_sorted.iter().map(|&bk| (bk, post_rebuild.get(&bk).cloned().unwrap_or_default())).collect();
    let log_rev = log_sampled_paths_prob(&subtree_sorted, root, &history_prime, &post_vec, lambda, mu, r_frag, sub.mix.t_indel);
    // Cluster A: the ACTIVE factor (CO-2 per-branch ω when resident, else the Folded base fold).
    let new_ll = ctx.target_likelihood(&history_prime);
    // §A2 INC-1b: a CAT chain diverts to the moving-alignment born-only repair (rewind_hr = log_proposal_ratio).
    // CAT + local-envelope is DEFERRED-BY-NAME (the §X3 env-coord Hastings is not folded into cat_realign_fold);
    // the CAT CLI default + the §A2-CAT-NS gate use the full envelope.
    if let Some(rs) = cat_arm {
        assert!(!local_envelope, "engine: CAT alignSubtree + --local-envelope is deferred-by-name (use the full envelope)");
        let (hr, acc) = cat_realign_fold(
            history, cur_ll, rs, child, history_prime, log_proposal_ratio,
            sum_log_h1.is_finite() && log_fwd.is_finite(), log_fwd, log_rev,
            q, pi, bl_prior_rate, sub, cat_mode2, caps, table, indel_factor, trait_ref, prior_terms,
        );
        return (MT_ALIGN_SUBTREE, hr, acc);
    }
    // CO-3: a summed-out chain diverts to the anc-reconcile fold.  rewind_hr = log_proposal_ratio + the §X3
    // env-coord Hastings (folded FIRST, same as the MixDom/base arms below — bit-load-bearing add order).
    if let Some(so) = so_arm {
        let mut rewind_hr = log_proposal_ratio;
        if local_envelope {
            let log_env_fwd = uniform_admissible_log_env_coords_prob(&guide_msa_shared, &region, box_cols.as_ref());
            let msa_prime = {
                let r = canonical_root(&history_prime.tree);
                let d = directed_topology(&history_prime.tree, r);
                let p = postorder(&history_prime.tree, r);
                build_msa(&history_prime, r, &d, &p)
            };
            let log_env_rev = uniform_admissible_log_env_coords_prob(&msa_prime, &region, box_cols.as_ref());
            rewind_hr += log_env_rev - log_env_fwd;
        }
        let (hr, acc) = summed_out_realign_fold(
            history, cur_ll, so, child, history_prime, rewind_hr,
            sum_log_h1.is_finite() && log_fwd.is_finite(), log_fwd, log_rev,
            q, pi, sub.mix, lambda, mu, r_frag, caps, table, indel_factor, trait_ref,
        );
        return (MT_ALIGN_SUBTREE, hr, acc);
    }
    // §A2 INC-2: a MixDom chain diverts to the ψ-reconcile + telescoped ordered-target fold.  rewind_hr =
    // log_proposal_ratio + the §X3 env-coord Hastings (folded FIRST, BEFORE the target term, exactly as the
    // base arm below — the add order is bit-load-bearing; inert when !local_envelope).  underflow = sum_log_h1.
    if let Some(md) = md_arm {
        let mut rewind_hr = log_proposal_ratio;
        if local_envelope {
            let log_env_fwd = uniform_admissible_log_env_coords_prob(&guide_msa_shared, &region, box_cols.as_ref());
            let msa_prime = {
                let r = canonical_root(&history_prime.tree);
                let d = directed_topology(&history_prime.tree, r);
                let p = postorder(&history_prime.tree, r);
                build_msa(&history_prime, r, &d, &p)
            };
            let log_env_rev = uniform_admissible_log_env_coords_prob(&msa_prime, &region, box_cols.as_ref());
            rewind_hr += log_env_rev - log_env_fwd;
        }
        let (hr, acc) = mixdom_realign_fold(
            history, cur_ll, md, child, history_prime, rewind_hr,
            sum_log_h1.is_finite() && log_fwd.is_finite(), log_fwd, log_rev,
            q, pi, sub.mix, lambda, mu, r_frag, caps, table, indel_factor, trait_ref,
        );
        return (MT_ALIGN_SUBTREE, hr, acc);
    }
    // logHR ASSOCIATION matched to TS AlignSubtree EXACTLY (the add ORDER is bit-load-bearing — IEEE addition
    // is non-associative).  TS: `logHR = logProposalRatio` (ts/mcmc.ts:2372); then `+= (envRev − envFwd)`
    // (L2377, BEFORE the target); then `+= (rev − fwd) + (targetPrime − target)` (L2398).  So the env-coord
    // Hastings MUST fold into `log_proposal_ratio` BEFORE the SamplePaths+target term, or `E ≠ 0` iters (when
    // the admissible-column count over the region differs between the guide MSA and h') diverge by ~1 ULP.
    let mut log_hr = log_proposal_ratio;
    // §X3 env-coord proposal Hastings: `+ (log q(env|h') − log q(env|h))`.  Reverse density on
    // BuildMSA(history_prime); forward on the move-input guideMSA.  Inert when !local_envelope.
    if local_envelope {
        let log_env_fwd = uniform_admissible_log_env_coords_prob(&guide_msa_shared, &region, box_cols.as_ref());
        let msa_prime = {
            let r = canonical_root(&history_prime.tree);
            let d = directed_topology(&history_prime.tree, r);
            let p = postorder(&history_prime.tree, r);
            build_msa(&history_prime, r, &d, &p)
        };
        let log_env_rev = uniform_admissible_log_env_coords_prob(&msa_prime, &region, box_cols.as_ref());
        log_hr += log_env_rev - log_env_fwd;
    }
    log_hr += ((log_rev - log_fwd) + new_ll) - *cur_ll;
    if !sum_log_h1.is_finite() || !log_fwd.is_finite() {
        log_hr = f64::NEG_INFINITY;
    }
    // TS buildAlignProposal fold (see realign_prior_delta): logAccept = kernelLogHR + priorDelta.  Non-zero
    // when a bl-prior sees alignSubtree's ~1-ULP branch-length perturbation; no-op otherwise.
    log_hr += realign_prior_delta(&history_prime, history, bl_prior_rate, prior_terms);
    let accept_draw = child.random().dln();
    // Post-accept length-cap flip (runner's respectsLengthCap on h_prime); draw consumed regardless.
    let accepted = kernel_accept(accept_draw, log_hr, &history_prime, &caps);
    // ★ W5-57 (port-debt H-9): the proposal-level readout.  `history` is still the SOURCE here (it is
    //   replaced below, on accept), so this records BOTH endpoints and both their log-targets — the
    //   reference's `onProposal(h_pre, h_proposed, …, breakdown)` payload exactly.  Inert unless armed.
    record_proposal(history, &history_prime, *cur_ll, new_ll, accepted, MT_ALIGN_SUBTREE);
    if accepted {
        *history = history_prime;
        *cur_ll = new_ll;
    }
    (MT_ALIGN_SUBTREE, log_hr, accepted)
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/branch-site-omega-repair.test.ts` — the born-seat REVERSE-DENSITY
// identity (`\secref{branchsite-moving-align}`).
//
// ⛔ The census calls this the clearest instance of the third assertion kind W12 exists for: the
// correction is ALGEBRAIC, so the test re-derives it from the output rather than comparing to a frozen
// number. The seat densities are what cancel the runner's multinomial priorDelta, leaving the net
// accept as `align-H-R + ΔL_bs` — if either side were dropped, column-creating realigns would be
// systematically favoured or penalised with no other symptom.
// ============================================================================
#[cfg(test)]
mod branch_site_repair_tests {
    use super::*;

    fn bs_fixture(n_cols: usize) -> HistoryData {
        let ung: Vec<[usize; 2]> = (0..n_cols).map(|i| [i, i]).collect();
        HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![(0, 4, 0.3), (1, 4, 0.4), (2, 5, 0.5), (3, 5, 0.25), (4, 6, 0.2), (5, 6, 0.35)],
            seq_len: (0..7).map(|k| (k as Node, n_cols)).collect(),
            seqs: (0..4)
                .map(|k| (k as Node, (0..n_cols).map(|c| ((c * 3 + k as usize) % 61) as u32).collect()))
                .collect(),
            pairwise: vec![
                PairwiseData { lo: 0, hi: 4, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 4, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 3, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 4, hi: 6, pairs: ung.clone() },
                PairwiseData { lo: 5, hi: 6, pairs: ung },
            ],
        }
    }

    fn bs_resident(h: &History, classes: &[usize]) -> BranchSiteOmegaResident {
        let keys = cat_coord_keys(h, None);
        assert_eq!(keys.len(), classes.len(), "one class per column");
        BranchSiteOmegaResident {
            sampled: BranchSiteOmegaSampled { omega0: 0.2, omega2: 2.5, z_map: keys.into_iter().zip(classes.iter().copied()).collect(), weights: vec![0.4, 0.3, 0.2, 0.1] },
            adapt: BranchSiteOmegaAdapt { sigma0: 0.3, sigma2: 0.3 },
            prior: BranchSiteOmegaPrior { delta: 1.0, omega0_shape: 1.0, omega0_rate: 1.0, omega2_shape: 1.0, omega2_rate: 1.0 },
            cfg: BranchSiteOmegaCfg { kappa: 2.0, codon_freqs: vec![1.0 / 61.0; 61], normalize: true, fg_set: [make_branch_key(0, 4), make_branch_key(4, 6)].into_iter().collect(), leaf_names: None, w_reassign: 0.0, w_weight: 0.0, w_omega0: 0.0, w_omega2: 0.0, subsample: 1.0, moving: true },
        }
    }

    /// **AN UNCHANGED COLUMN SET PAYS NOTHING, exactly.**
    ///
    /// ⛔ The repair runs on every realign, so on the many that do not change the columns it must leave
    /// the acceptance ratio untouched. Both seat densities must be `+0.0` and the two likelihoods
    /// BITWISE equal, since `l_bs_new − l_bs_old` enters the accept directly.
    #[test]
    fn an_unchanged_column_set_pays_no_branch_site_seat_density() {
        let h = History::from_data(&bs_fixture(4));
        let rs = bs_resident(&h, &[0, 2, 1, 3]);
        let out = branch_site_column_changing_repair(&h, &rs, &h, &mut MersenneTwister::new(5), &ObsTable::default());
        assert_eq!(out.fwd_seat.to_bits(), 0.0f64.to_bits(), "fwd_seat = {} on an unchanged column set", out.fwd_seat);
        assert_eq!(out.rev_seat.to_bits(), 0.0f64.to_bits(), "rev_seat = {} on an unchanged column set", out.rev_seat);
        assert_eq!(out.l_bs_new.to_bits(), out.l_bs_old.to_bits(), "the branch-site logL moved on an unchanged history");
        assert_eq!(out.new_z_map, rs.sampled.z_map, "the class assignment changed on an unchanged history");
        // ⛔ NON-VACUITY: the likelihood must depend on the assignment, or the bitwise equality is
        //    about two copies of a constant.
        let other = branch_site_column_changing_repair(
            &h, &bs_resident(&h, &[0, 0, 0, 0]), &h, &mut MersenneTwister::new(5), &ObsTable::default(),
        );
        assert!(out.l_bs_new.is_finite() && (other.l_bs_new - out.l_bs_new).abs() > 1e-6,
            "the branch-site logL does not depend on z");
    }

    /// **THE ALGEBRAIC IDENTITY: `fwd_seat` is `Σ_born log w_{z'}` and `rev_seat` is
    /// `Σ_destroyed log w_z`, RE-DERIVED from the output rather than compared to a number.**
    ///
    /// ⛔ This is the correction that cancels the runner's multinomial priorDelta. Re-deriving it means
    /// the test states the FORMULA: a changed weight vector, a changed number of born columns, or a
    /// seat drawn from the wrong distribution all break it, whereas a frozen number would only catch
    /// the last of those and would have to be re-baselined for the first two.
    ///
    /// ⚠ Unlike CAT's Dirichlet draws, these ARE log-PROBABILITIES (a finite `Cat(w)`), so `≤ 0` is a
    /// real assertion here and not a category error.
    #[test]
    fn the_born_seat_densities_are_exactly_the_log_weights_of_the_seated_classes() {
        let h = History::from_data(&bs_fixture(4));
        let hp = History::from_data(&bs_fixture(6));
        let rs = bs_resident(&h, &[0, 2, 1, 3]);
        let log_w: Vec<f64> = rs.sampled.weights.iter().map(|x| x.max(1e-300).dln()).collect();

        let old_keys: FxHashSet<String> = cat_coord_keys(&h, None).into_iter().collect();
        let new_keys: Vec<String> = cat_coord_keys(&hp, None);
        let born: Vec<&String> = new_keys.iter().filter(|k| !old_keys.contains(*k)).collect();
        assert!(!born.is_empty(), "no column was born — the fixture does not exercise the seat");

        let out = branch_site_column_changing_repair(&h, &rs, &hp, &mut MersenneTwister::new(9), &ObsTable::default());
        // ★ fwd_seat re-derived from the RETURNED assignment.
        let want_fwd: f64 = born.iter().map(|k| log_w[*out.new_z_map.get(*k).expect("a born column was not seated")]).sum();
        assert!((out.fwd_seat - want_fwd).abs() < 1e-12, "fwd_seat {} != Σ_born log w = {want_fwd}", out.fwd_seat);
        assert!(out.fwd_seat <= 0.0, "a Cat(w) log-probability is positive: {}", out.fwd_seat);

        // ★ The REVERSE direction: rev_seat re-derived from the INPUT assignment over the destroyed keys.
        let rs6 = bs_resident(&hp, &[0, 2, 1, 3, 1, 2]);
        let back = branch_site_column_changing_repair(&hp, &rs6, &h, &mut MersenneTwister::new(9), &ObsTable::default());
        let new_set: FxHashSet<String> = cat_coord_keys(&h, None).into_iter().collect();
        let destroyed: Vec<String> = cat_coord_keys(&hp, None).into_iter()
            .filter(|k| !new_set.contains(k)).collect();
        assert!(!destroyed.is_empty(), "no column was destroyed in the reverse direction");
        let want_rev: f64 = destroyed.iter().map(|k| log_w[*rs6.sampled.z_map.get(k).unwrap_or(&0)]).sum();
        assert!((back.rev_seat - want_rev).abs() < 1e-12, "rev_seat {} != Σ_destroyed log w = {want_rev}", back.rev_seat);
        assert!(back.rev_seat <= 0.0, "a Cat(w) log-probability is positive: {}", back.rev_seat);

        // ⛔ NON-VACUITY: the weights must be NON-UNIFORM, or every seat has the same log-weight and
        //    the identity cannot tell which class was drawn.
        assert!(
            rs.sampled.weights.windows(2).any(|w| (w[0] - w[1]).abs() > 1e-6),
            "the weights are uniform — the seat identity cannot distinguish classes"
        );
        // And determinism at a fixed seed: the repair runs on the forked CHILD rng mid-move.
        let again = branch_site_column_changing_repair(&h, &rs, &hp, &mut MersenneTwister::new(9), &ObsTable::default());
        assert_eq!(again.fwd_seat.to_bits(), out.fwd_seat.to_bits(), "the seat is not reproducible at a fixed seed");
    }
}

/// ★★ **W5-38 — `_stat_db_branch_site_omega_moving`: the branch-site born-column re-seat, against
/// an ANALYTICALLY w-MARGINALISED closed form.**
///
/// ```text
///   log π(H, z) = log P_indel(H) + log DirMult(n(z); δ·1₄) + log P_sub(H | z)
/// ```
///
/// ★ The mixture is FINITE (four fixed generators), so the weights `w` are integrated out in CLOSED
/// FORM by a Dirichlet-multinomial — no importance sampling at all, which is the stated contrast
/// with the CAT sibling `moving_align_db_tests`, whose profiles are continuous and must be
/// estimated.  The substitution term is the engine's own `log P_sub(H | z)`: the INDEPENDENT
/// content of this gate is the `w`-marginalisation, so re-deriving the peel would test two of my
/// own functions against each other.
///
/// ⚠ **PLAN CORRECTION — this drives the REAL alignment kernel, where the reference could not.**
/// The TypeScript suite uses a SYNTHETIC column toggle only because of a TS-side codon realign
/// crash ([[codon-alignment-rewind-bug]]); the native `--branch-site-omega-moving` path is wired
/// with the real `alignBranch`, so this port is strictly stronger than its reference.  ✔ Verified
/// by running it, not assumed — the non-vacuity assertion below requires the chain to visit
/// alignments with DIFFERENT column counts, which only a working realign produces.
#[cfg(test)]
mod branch_site_moving_db_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, BranchSiteOmegaWire, HistoryData, NativeRunConfig, PairwiseData};
    use std::collections::HashMap;

    const NCLASS: usize = 4;
    const DELTA: f64 = 1.0;
    const KAPPA: f64 = 2.0;
    const OMEGA0: f64 = 0.2;
    const OMEGA2: f64 = 2.5;

    /// 3 taxa of RAGGED codon sequence, so `alignBranch` has work to do.
    fn data() -> HistoryData {
        // ⚠ THREE codons, not four, and the reason is RESOLUTION rather than speed: at four the
        //   chain spread over 318 states with only 40 well-visited, and TV read 0.0437 against a
        //   0.05 bound — passing on 1.15× headroom, which is not a gate.  A smaller state space
        //   concentrates the visits AND costs less.
        let a = vec![0u32, 4, 13];
        let b = vec![0u32, 4];
        let c = vec![0u32, 5, 14];
        HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 4], [3, 4]],
            branch_length: vec![(0, 3, 0.30), (1, 3, 0.35), (2, 4, 0.40), (3, 4, 0.25)],
            seq_len: vec![(0, 3), (1, 2), (2, 3), (3, 3), (4, 3)],
            seqs: vec![(0, a), (1, b), (2, c)],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 3, pairs: (0..3).map(|i| [i, i]).collect() },
                PairwiseData { lo: 1, hi: 3, pairs: (0..2).map(|i| [i, i]).collect() },
                PairwiseData { lo: 2, hi: 4, pairs: (0..3).map(|i| [i, i]).collect() },
                PairwiseData { lo: 3, hi: 4, pairs: (0..3).map(|i| [i, i]).collect() },
            ],
        }
    }

    /// The FOREGROUND branch — the whole point of a branch-site model.
    fn fg() -> Vec<(Node, Node)> {
        vec![(2, 4)]
    }

    fn codon_freqs() -> Vec<f64> {
        let n = crate::models::codon::N_SENSE_CODONS;
        vec![1.0 / n as f64; n]
    }

    fn rec_to_data(r: &crate::engine::HistoryRecord) -> HistoryData {
        HistoryData {
            edges: r.edges.clone(),
            branch_length: r.branch_length.clone(),
            seq_len: r.seq_len.clone(),
            seqs: r.seqs.clone(),
            pairwise: r
                .pairwise
                .iter()
                .map(|(lo, hi, pairs)| PairwiseData { lo: *lo, hi: *hi, pairs: pairs.clone() })
                .collect(),
        }
    }

    /// `log DirMult(n; δ·1_K)` — the exact weight marginal for a FINITE mixture.
    fn log_dirichlet_multinomial(counts: &[usize]) -> f64 {
        let lg = crate::numerics::gamma::log_gamma;
        let k = counts.len() as f64;
        let n: usize = counts.iter().sum();
        let mut v = lg(k * DELTA) - lg(n as f64 + k * DELTA);
        for &c in counts {
            v += lg(c as f64 + DELTA) - lg(DELTA);
        }
        v
    }

    fn wire(moving: bool) -> BranchSiteOmegaWire {
        BranchSiteOmegaWire {
            kappa: KAPPA,
            codon_freqs: codon_freqs(),
            normalize: true,
            fg_set: fg(),
            omega0: OMEGA0,
            omega2: OMEGA2,
            z_map: Vec::new(),
            weights: vec![1.0 / NCLASS as f64; NCLASS],
            delta: DELTA,
            omega0_shape: 2.0,
            omega0_rate: 2.0,
            omega2_shape: 2.0,
            omega2_rate: 2.0,
            leaf_names: Vec::new(),
            sigma0: 0.3,
            sigma2: 0.3,
            w_reassign: 1.0,
            w_weight: 1.0,
            // ⛔ ω FIXED: the closed form conditions on the four generators, so a moving ω would
            //    compare the chain against the wrong reference.
            w_omega0: 0.0,
            w_omega2: 0.0,
            subsample: 1.0,
            moving,
        }
    }

    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_branch_site_repair_samples_the_w_marginalised_joint() {
        let n = crate::models::codon::N_SENSE_CODONS;
        let (lambda, mu, r_frag) = (0.05f64, 0.06f64, 0.4f64);
        // A base generator is still required at the config boundary even though the branch-site
        // factor overrides substitution.
        let (q, pi) = crate::models::codon::build_gy94_rate_matrix(1.0, KAPPA, &codon_freqs(), true)
            .expect("base GY94 generator");
        assert_eq!(pi.len(), n);

        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = lambda;
        c.mu = mu;
        c.r = r_frag;
        c.seed = 20_271_101;
        // ⚠ 60 000, not the reference's 200 000, and the reason is MEASURED cost rather than
        //   impatience: this is a 61-state CODON peel under a MOVING alignment, and the reference
        //   additionally evaluates a full branch-site log-sub per DISTINCT visited state.  At 200k
        //   the cell ran past 20 minutes on its own — longer than the entire STAT lane — so it
        //   would have been a cell nobody runs.
        c.n = 60_000;
        c.thinning = 10;
        c.burn_in = 3_000;
        c.scale_bound = 0.1;
        c.max_internal_seq_len_ratio = 2.0;
        c.band_width = f64::INFINITY;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0;
        c.temperature_sub = 1.0;
        c.temperature_indel = 1.0;
        c.subtree_expansion_prob = 0.5;
        c.reattach_attach_beta = 0.1;
        c.w_align_branch = 1.0;
        c.record_trace = true;
        c.branch_site_omega = Some(wire(true));

        let out = run_mcmc_native(&data(), &q, &pi, c);
        assert_eq!(
            out.sampled_histories.len(),
            out.sampled_site_classes.len(),
            "the class channel is not parallel to the history channel"
        );
        assert!(!out.sampled_histories.is_empty(), "the chain traced nothing");

        let mut counts: HashMap<String, f64> = HashMap::new();
        let mut logpi: HashMap<String, f64> = HashMap::new();
        let mut col_counts: std::collections::BTreeSet<usize> = Default::default();

        for (rec, zrow) in out.sampled_histories.iter().zip(&out.sampled_site_classes) {
            let hd = rec_to_data(rec);
            let h = crate::engine::History::from_data(&hd);
            let root = canonical_root(&h.tree);
            let dir = directed_topology(&h.tree, root);
            let post = crate::tree::postorder_from_dir(&dir, root);
            let msa = build_msa(&h, root, &dir, &post);
            let canon = canonicalize_tree(&h.tree, root, None);
            let keys: Vec<String> =
                msa.iter().map(|col| crate::engine::column_coords_key(col, &canon)).collect();
            col_counts.insert(keys.len());
            // ⛔ CHECKED: the traced row is the z_map flattened by SORTED coord key, so the
            //    re-association below is valid only if the map's keys ARE this MSA's columns.
            assert_eq!(
                zrow.len(),
                keys.len(),
                "the traced class row has {} entries for an MSA of {} columns",
                zrow.len(),
                keys.len()
            );
            let mut order: Vec<usize> = (0..keys.len()).collect();
            order.sort_by(|&a, &b| keys[a].cmp(&keys[b]));
            let mut z = vec![0usize; keys.len()];
            for (slot, &ci) in order.iter().enumerate() {
                z[ci] = zrow[slot] as usize;
            }

            let state = format!(
                "{}||Z={}",
                keys.join("|"),
                z.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
            );
            *counts.entry(state.clone()).or_insert(0.0) += 1.0;
            if logpi.contains_key(&state) {
                continue;
            }
            let mut nz = vec![0usize; NCLASS];
            for &cl in &z {
                nz[cl.min(NCLASS - 1)] += 1;
            }
            let lp = crate::engine::engine_log_indel(&hd, lambda, mu, r_frag)
                + log_dirichlet_multinomial(&nz)
                + crate::engine::branch_site_omega_logsub_from_data(
                    &hd, KAPPA, &codon_freqs(), true, &fg(), OMEGA0, OMEGA2, &z,
                );
            logpi.insert(state, lp);
        }

        // ⛔ NON-VACUITY, and it is what PROVES the plan correction: the real realign must produce
        //    alignments of DIFFERENT column counts.  A chain pinned at one column set would reduce
        //    this to the fixed-alignment cell, and the TypeScript suite's synthetic toggle exists
        //    precisely because its own kernel could not get here.
        assert!(
            col_counts.len() >= 2,
            "every sample had {:?} columns — the alignment never moved, so this is not a \
             MOVING-alignment gate",
            col_counts
        );

        let mut keys: Vec<&String> = counts.keys().filter(|k| counts[*k] >= 30.0).collect();
        keys.sort();
        assert!(keys.len() >= 6, "only {} well-visited states — too few to compare", keys.len());
        let cv: Vec<f64> = keys.iter().map(|k| counts[*k]).collect();
        let lv: Vec<f64> = keys.iter().map(|k| logpi[*k]).collect();
        let tot: f64 = cv.iter().sum();
        let mx = lv.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = lv.iter().map(|l| (l - mx).exp()).collect();
        let z: f64 = w.iter().sum();
        let tv = 0.5 * cv.iter().zip(&w).map(|(a, b)| (a / tot - b / z).abs()).sum::<f64>();

        // ⛔⛔ The bound is DERIVED from the sample size and the support, not chosen.  A PERFECT
        //    sampler still shows a positive TV: with `n` draws over `K` cells each cell's count is
        //    binomial, so `E|p̂_k − p_k| ≈ √(2p_k(1−p_k)/(πn))` and the expected TV is half their
        //    sum.  ✔ MEASURED: at four codons the chain read TV 0.0437 against a FIXED 0.05 — a
        //    1.15× margin that is noise, not evidence — and the observed TV tracks this formula
        //    closely, i.e. the chain is already as close as the sample size allows.  A constant
        //    bound here is simultaneously near-vacuous (it can't resolve a small defect) and
        //    flaky (a thinner chain drifts through it), which is exactly what this repo's
        //    no-invisible-constants rule is about.
        let tv_exp: f64 = 0.5
            * w.iter()
                .map(|wi| {
                    let p = wi / z;
                    (2.0 * p * (1.0 - p) / (std::f64::consts::PI * tot)).sqrt()
                })
                .sum::<f64>();
        let ratio = tv / tv_exp;
        println!(
            "branch-site moving: {} states (of {} visited), column counts {:?}, TV {tv:.4} vs \
             sampling-noise floor {tv_exp:.4} (ratio {ratio:.2}), {tot} draws",
            keys.len(),
            counts.len(),
            col_counts
        );
        assert!(
            ratio < 2.0,
            "the chain is {tv:.4} from the w-marginalised joint target — {ratio:.2}× the TV a \
             CORRECT sampler would show at this sample size ({tv_exp:.4})"
        );
    }
}

/// ★★★ **W5-49 — `_stat_sbc` SETTLED: the alignSubtree SBC failure is TIE HANDLING, and on this
/// fixture the rank test has NO POWER.**  ⛔ The suite is therefore NOT ported as a gate; what is
/// ported is the pair of FACTS below, which pin what the investigation actually established.
///
/// # The three wrong answers, all from the same chains
///
/// ✔ MEASURED on the reference's own fixture: **76 % of simulated histories are GAPLESS**, so the
/// alignment posterior is an ATOM and **89 % of thinned samples equal the truth EXACTLY**.  With
/// that much tying the histogram is decided by the tie convention alone (400 replicates, 7 bins):
///
/// ```text
///   midrank            (the TS reference)   [0,0,19,1] of 20        χ²  52.40   one bin
///   strict #{x < t}    (the first port)     [59,22,27,25,19,23,15]  χ²  47.04   spike at rank 0
///   fair coin per tie  (the obvious fix)    [14,9,90,168,95,13,11]  χ² 403.53   central hump
///   U₀ jitter          (CORRECT)            [57,55,63,56,48,59,62]  χ²   2.64   flat
/// ```
///
/// ⇒ the rank-0 spike that `doc/findings/sbc-alignsubtree-rank-zero-spike-2026-12-08.md` attributed
/// to non-exchangeable draws was `stat_harness::normalised_rank`'s strict-`<` convention.  That
/// attribution is REFUTED below.
///
/// # ⛔⛔ AND THE CELL CANNOT FAIL, so it is not shipped
///
/// ✔ MEASURED: tempering the alignSubtree accept to `π^1.30` — a gross defect — leaves the
/// histogram at **χ² 2.11** (acceptance moves 363936 → 363452, so the perturbation demonstrably
/// APPLIED).  Scaling the rewind Hastings by 0.90 does not move a single bin.  Both are invisible
/// because 89 % of ranks are decided by the tie-break, which is uniform BY CONSTRUCTION however the
/// sampler behaves.  ⇒ a green rank cell here would assert nothing; shipping one is the §H defect
/// (a cell tuned to pass) wearing a correctness fix as a disguise.
///
/// ⚠ This is the reference's own fixture doing what its header predicts — *"the prior on this
/// fixture produces alignments too short for discrete or ratio-based scalars to escape tie-handling
/// artifacts"* — it simply does not say that the log-likelihood scalar is in the same position.
/// The larger fixture it points at is `_ultrastat_sbc_long.test.ts`, a SEPARATE register row.
///
/// # What IS gated here
///
/// The two facts the investigation established, so that neither can rot:
/// - **τ = 2.74 iterations** for this scalar (ESS 21 871 of 60 000).  The reference burns in 500
///   (**182 τ**) and thins by 50 (**18 τ**), so the chain forgets `H⁰` many times over ⇒ "the chain
///   is started at the truth" CANNOT produce a persistent rank bias.  That was the published
///   explanation; it is refuted by this number.
/// - **Target identity** (the W5-47 failure mode): `|cur_ll − recomputed|` is `0.000e0` against the
///   public density entry points, and the prior spread over 60 000 iterations is `0.000e0`.
#[cfg(test)]
mod align_subtree_sbc_tests {
    use crate::analysis::simulator::simulate_history;
    use crate::engine::likelihood::ObsTable;
    use crate::engine::{engine_log_indel, engine_log_sub, run_mcmc_native, NativeRunConfig};
    use crate::numerics::rng::MersenneTwister;
    use crate::stat_harness::{chi_squared_uniformity, histogram_ranks, normalised_rank_with_ties};
    use crate::tree::make_branch_key;
    use rustc_hash::FxHashMap;

    // The reference's own fixture: ((a:0.3,b:0.2)e:0.1,(c:0.25,d:0.15)f:0.1)g; λ=.05 μ=.07 r=.3,
    // DNA with every off-diagonal rate 0.1.  Node ids follow the Newick TOKEN STREAM.
    const LAM: f64 = 0.05;
    const MU: f64 = 0.07;
    const R: f64 = 0.3;
    const ROOT: u32 = 6;
    const ITERS: usize = 1_500;
    const BURN: usize = 500;
    const THIN: usize = 50;
    const EXPANSION: f64 = 0.6;
    const SEED_BASE: u32 = 20_260_511;
    // ⚠ R = 400, not the reference's 20.  Its own sizing note calls 20 ranks over 4 bins "a lower
    //    bound for chi² approximation reliability"; 400 over 7 bins is ~57 per bin.  More power, and
    //    the direction that cannot manufacture a pass.
    const REPS: usize = 400;
    const BINS: usize = 7; // 21 ranks = 7 × 3 — see the module doc
    const CHI2_CRIT: f64 = 22.46; // χ²_{6, 0.999}

    fn edges() -> Vec<[u32; 2]> { vec![[0, 2], [1, 2], [2, 6], [3, 5], [4, 5], [5, 6]] }
    fn lens() -> Vec<f64> { vec![0.3, 0.2, 0.1, 0.25, 0.15, 0.1] }
    fn qpi() -> (Vec<f64>, Vec<f64>) {
        let mut q = vec![0.1f64; 16];
        for i in 0..4 { q[i * 4 + i] = -0.3; }
        (q, vec![0.25f64; 4])
    }
    fn bl_map() -> FxHashMap<crate::tree::BranchKey, f64> {
        let mut bl = FxHashMap::default();
        for (e, l) in edges().iter().zip(lens()) { bl.insert(make_branch_key(e[0], e[1]), l); }
        bl
    }
    fn cfg(seed: u32, n: usize, thin: usize, burn: usize) -> NativeRunConfig {
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = LAM; c.mu = MU; c.r = R;
        c.seed = seed; c.n = n; c.thinning = thin; c.burn_in = burn;
        c.w_align_subtree = 1.0;
        c.subtree_expansion_prob = EXPANSION;
        // FULL envelope, the project's standing default; the reference bands at 12 and ✔ that is
        // measured to move χ² only 47.04 → 43.36 under the old convention, i.e. nothing material.
        c.band_width = f64::INFINITY;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.max_internal_seq_len_ratio = 1e9;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0; c.temperature_sub = 1.0; c.temperature_indel = 1.0;
        c.record_trace = true;
        c
    }

    /// ★ The premise the thinning rests on, asserted rather than inherited, and the number that
    /// REFUTES the start-coupling explanation this cell was once written around.  Also pins the
    /// target identity, which is the W5-47 failure mode.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_chain_forgets_its_start_long_before_the_burn_in_ends() {
        let (q, pi) = qpi();
        let tbl = ObsTable::default();
        let mut trng = MersenneTwister::new(SEED_BASE);
        let truth = simulate_history(&mut trng, &edges(), &bl_map(), ROOT, LAM, MU, R, &q, &pi);
        let out = run_mcmc_native(&truth, &q, &pi, cfg(4242, 60_000, 1, 0));
        let s = &out.log_likelihood_thinned;
        let tau = s.len() as f64 / crate::analysis::trace_diag::effective_sample_size(s);
        println!("alignSubtree SBC: tau = {tau:.2} iters/independent draw; burn-in {BURN} = {:.0} tau, thinning {THIN} = {:.0} tau", BURN as f64 / tau, THIN as f64 / tau);
        assert!(
            tau < BURN as f64 / 20.0,
            "tau = {tau:.1} is not small against the burn-in of {BURN} — if this ever fails, a \
             start-coupling explanation for a rank artifact becomes admissible again; today it is not"
        );
        // W5-47's failure mode: the chain's target must BE the simulator's density, nothing added.
        let recomputed: Vec<f64> = out.sampled_histories.iter().map(|hr| {
            let d = crate::engine::HistoryData {
                edges: hr.edges.clone(), branch_length: hr.branch_length.clone(),
                seq_len: hr.seq_len.clone(), seqs: hr.seqs.clone(),
                pairwise: hr.pairwise.iter().map(|(lo, hi, pairs)| crate::engine::PairwiseData {
                    lo: *lo, hi: *hi, pairs: pairs.clone() }).collect(),
            };
            engine_log_indel(&d, LAM, MU, R) + engine_log_sub(&d, &q, &pi, &tbl)
        }).collect();
        let worst = s.iter().zip(&recomputed).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        let p0 = out.log_priors[0];
        let prior_spread = out.log_priors.iter().map(|p| (p - p0).abs()).fold(0.0f64, f64::max);
        assert_eq!(worst, 0.0, "the chain's carried cur_ll is NOT the simulator's density");
        assert_eq!(prior_spread, 0.0, "the prior is not constant — topology and lengths are fixed, so it must be");
    }

}

/// ★★ The contract of `kernel_accept` — the three properties the 55 inline copies had between them
/// and no single place asserted.
///
/// ⛔ Every case here drives the SHIPPED function; none re-implements the predicate, so a test
/// cannot pass by agreeing with a copy of the thing under test.
#[cfg(test)]
mod kernel_accept_tests {
    use super::*;

    /// A 4-leaf history with distinct branch lengths, so a cap can be made to bind on exactly one.
    fn h() -> History {
        History::from_data(&HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 5]],
            branch_length: vec![(0, 4, 0.11), (1, 4, 0.23), (2, 5, 0.37), (3, 5, 0.59), (4, 5, 0.71)],
            seq_len: vec![(0, 2), (1, 2), (2, 2), (3, 2), (4, 2), (5, 2)],
            seqs: vec![(0, vec![0, 1]), (1, vec![1, 0]), (2, vec![0, 0]), (3, vec![1, 1])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 4, pairs: vec![[0, 0], [1, 1]] },
                PairwiseData { lo: 1, hi: 4, pairs: vec![[0, 0], [1, 1]] },
                PairwiseData { lo: 2, hi: 5, pairs: vec![[0, 0], [1, 1]] },
                PairwiseData { lo: 3, hi: 5, pairs: vec![[0, 0], [1, 1]] },
                PairwiseData { lo: 4, hi: 5, pairs: vec![[0, 0], [1, 1]] },
            ],
        })
    }

    #[test]
    #[should_panic(expected = "NaN logAccept")]
    fn a_nan_log_accept_panics_instead_of_being_absorbed_as_a_rejection() {
        // ⛔ THE WHOLE POINT. Before the unification this returned `false` — `x < NaN` is false — at
        //    all 55 sites, so a target that failed to evaluate was indistinguishable from a move the
        //    chain simply declined. The reference throws; so does this.
        kernel_accept(f64::NEG_INFINITY, f64::NAN, &h(), &CapCfg::UNCAPPED);
    }

    #[test]
    fn it_reproduces_the_inline_expression_on_every_non_nan_input() {
        // The 55 substitutions are byte-neutral only if this holds. Both arms are evaluated here;
        // the right-hand side is the literal expression the call sites used to contain.
        let hh = h();
        let caps = CapCfg::UNCAPPED;
        for &draw in &[f64::NEG_INFINITY, -10.0, -1.0, -1e-300, 0.0, 1e-300, 1.0] {
            for &la in &[f64::NEG_INFINITY, -10.0, -1.0, 0.0, 1.0, f64::INFINITY] {
                let got = kernel_accept(draw, la, &hh, &caps);
                let want = draw < la && respects_length_cap(&hh, &caps);
                assert_eq!(got, want, "draw={draw} logAccept={la}");
            }
        }
    }

    #[test]
    fn the_cap_is_not_consulted_when_the_draw_has_already_rejected() {
        // ⛔ LOAD-BEARING, and the reason the helper keeps `&&` rather than computing both halves:
        //    `respects_length_cap` INCREMENTS `LENGTH_CAP_REJ`, which §I1 R4 reports as
        //    `lengthCapRejections`. Evaluating it on a draw that already failed would inflate a
        //    user-visible counter — a silent readout defect with no effect on the trajectory, i.e.
        //    exactly the kind that survives a byte-identity gate.
        let hh = h();
        // A cap that DOES bind (the longest branch is 0.71), so a consultation would be counted.
        let caps = CapCfg { branch_length_cap: 0.5, ..CapCfg::UNCAPPED };
        let before = LENGTH_CAP_REJ.with(|c| c.get());
        // draw > logAccept ⇒ the first half is false ⇒ the cap must not be reached.
        assert!(!kernel_accept(0.0, -1.0, &hh, &caps));
        assert_eq!(LENGTH_CAP_REJ.with(|c| c.get()), before, "the cap was consulted after a rejection");
        // ⛔ NON-VACUITY: the same cap on an ACCEPTING draw must reach it, or the check above passes
        //    against a cap that simply never binds.
        assert!(!kernel_accept(f64::NEG_INFINITY, 0.0, &hh, &caps));
        assert_eq!(LENGTH_CAP_REJ.with(|c| c.get()), before + 1, "the cap was not consulted on an accept");
    }
}
