//! ★ **W12-106 — the `onHistoryProposed` reconcile SEAM
//! (`ts/__tests__/priors-onHistoryProposed-wire.test.ts`).**
//!
//! THE SUBJECT: `applyHistoryProposedHooks` (`ts/priors.ts:1203`), called from the reattach/align
//! movers.  The reference asserts TWO things about the wire-up: the hook's `logHR` enters the move's
//! acceptance **ADDITIVELY**, and the seam is a **zero-rng NO-OP** when no term defines a hook.
//!
//! ⛔ **RE-EXPRESSED OVER A LIVE CONSUMER, NOT A TOY TERM, because Rust has no generic seam.**  The
//! §A2 consumers are BESPOKE arms (`align_branch_move_mixdom`, `cat_realign_fold`,
//! `branch_site_realign_fold`, the standalone `ancestral_onhp`); the DRY unification is deferred as
//! #32.  The reference's toy-closure half has no Rust subject and is deliberately NOT synthesised —
//! and could not be, since this crate's HARD RULE forbids a stored closure over state.
//!
//! The consumer chosen is the STANDALONE ANCESTRAL hook, because it is the only one whose
//! contribution is ISOLATABLE: it fires on `reattachMtm` at **K = 1 only**, carries `logHR = 0` by
//! construction, and composes with nothing else.
//!
//! ⛔⛔ **A CAPABILITY-REACHABILITY DEFECT FOUND AND FIXED WHILE PORTING THIS.**  ✔ MEASURED: the
//! `ancestral_onhp` flag was read only from the raw `x5_json`, the native CLI never set it, and
//! `NativeRunConfig` did not carry it — so the ONLY driver in the repo that could reach §A2 INC-4 was
//! `engine-logsub-parity`'s hand-built `x5_json` string, **which dies with TypeScript**.  Under D-C
//! ("no capability losses") a feature reachable solely from a retiring test tier is a loss waiting to
//! happen.  The field now exists on `NativeRunConfig` (serde-default `false` ⇒ the key is omitted from
//! `x5_json` ⇒ byte-identical), which is what makes this file possible at all.

use evolmoves::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};

/// A 5-taxon gapped DNA history.  ⚠ Gaps are a PRECONDITION: the hook redraws ancestral residues on
/// the selected candidate, and a fully-matched alignment leaves the realigning reattach almost no
/// freedom, so the two arms would barely diverge.
fn fixture() -> HistoryData {
    let m4: Vec<[usize; 2]> = (0..4).map(|i| [i, i]).collect();
    let gap: Vec<[usize; 2]> = vec![[0, 0], [1, 1], [3, 2]];
    HistoryData {
        edges: vec![[0, 5], [1, 5], [2, 6], [3, 6], [4, 7], [5, 7], [6, 7]],
        branch_length: vec![
            (0, 5, 0.31), (1, 5, 0.42), (2, 6, 0.27), (3, 6, 0.55),
            (4, 7, 0.19), (5, 7, 0.23), (6, 7, 0.37),
        ],
        seq_len: (0..8).map(|k| (k, 4)).collect(),
        seqs: vec![
            (0, vec![0, 1, 2, 3]),
            (1, vec![0, 2, 2, 3]),
            (2, vec![1, 1, 2, 0]),
            (3, vec![0, 1, 3, 2]),
            (4, vec![2, 1, 0, 3]),
        ],
        pairwise: vec![
            PairwiseData { lo: 0, hi: 5, pairs: gap.clone() },
            PairwiseData { lo: 1, hi: 5, pairs: m4.clone() },
            PairwiseData { lo: 2, hi: 6, pairs: gap.clone() },
            PairwiseData { lo: 3, hi: 6, pairs: m4.clone() },
            PairwiseData { lo: 4, hi: 7, pairs: gap.clone() },
            PairwiseData { lo: 5, hi: 7, pairs: m4.clone() },
            PairwiseData { lo: 6, hi: 7, pairs: m4 },
        ],
    }
}

fn dna() -> (Vec<f64>, Vec<f64>) {
    let pi = vec![0.3, 0.2, 0.25, 0.25];
    let exch = vec![1.0, 2.6, 0.8, 1.3, 0.9, 1.7];
    (evolmoves::kernels::block_gibbs::build_gtr_q(&exch, &pi, true), pi)
}

/// ⚠ `pendant_tries = 1` is MANDATORY, not a tuning choice: `reattach_mtm_move` PANICS BY NAME on
/// `hook + K > 1` (the MTM+hook composition is not DB-validated on either tier), so the production
/// default K = 4 cannot carry this hook at all.
fn cfg(n: usize, hook: bool) -> NativeRunConfig {
    let mut c = NativeRunConfig { ..Default::default() };
    c.lambda = 0.05;
    c.mu = 0.06;
    c.r = 0.4;
    c.seed = 20261202;
    c.n = n;
    c.scale_bound = 0.3;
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
    c.pendant_tries = 1; // see the doc above — K>1 + hook is a named panic
    c.w_tree_scale = 1.0;
    c.w_branch_slide = 1.0;
    c.w_reattach_mtm = 4.0;
    c.ancestral_onhp = hook;
    // ⚠ `per_iter_move_type` is gated on the x5-only `record_per_iter`, which `NativeRunConfig` does
    // NOT expose: ✔ measured, it comes back EMPTY, so every `== 0` count silently passes.  The trace
    // at `thinning = 1` is the exposed per-iteration record (`run.rs` documents the same trap).
    c.record_trace = true;
    c.thinning = 1;
    c
}

fn run(n: usize, hook: bool) -> evolmoves::engine::MoveChainOut {
    let (q, pi) = dna();
    run_mcmc_native(&fixture(), &q, &pi, cfg(n, hook))
}

/// ⛔ **NON-VACUITY FLOOR.**  Every cell below contrasts hook-on with hook-off; if the mover never
/// fired, or the chain never moved, both arms would be trivially equal (or trivially different for
/// the wrong reason).  ★ The reattach mover MUST be observed proposing AND accepting.
#[test]
fn the_hook_bearing_mover_actually_fires_and_accepts() {
    let out = run(160, true);
    let proposed = out.trace.iter().filter(|r| r.move_type == 9).count();
    let accepted = out.trace.iter().filter(|r| r.move_type == 9 && r.accepted).count();
    assert!(proposed > 10, "reattachMtm proposed only {proposed} times — the cells have no power");
    assert!(accepted > 0, "reattachMtm never ACCEPTED, so the hook's adopt-on-accept path never ran");
    assert!(
        out.log_likelihoods.iter().map(|x| x.to_bits()).collect::<std::collections::BTreeSet<_>>().len() > 1,
        "the chain is frozen"
    );
}

/// ★★ **THE HOOK DRAWS FROM THE FORKED CHILD STREAM, NOT THE CHAIN STREAM — and that is a
/// faithfulness property, not an implementation detail.**
///
/// ✔ MEASURED: with the hook ON the trajectory DIVERGES from the hook-free arm (at trace index 4 on
/// this fixture), while the chain's final 624-word MT state is **IDENTICAL**.  Both halves matter and
/// they say different things:
///
/// * the DIVERGENCE is the non-vacuity witness — it proves the hook actually drew.  Without it every
///   other cell here is satisfied by a hook that is wired and inert.
/// * the IDENTICAL CHAIN STATE is the correctness half.  The chain rng is consumed only for move
///   SELECTION and for forking one child per proposal, and that consumption must not depend on
///   whether a term defines a hook — otherwise every move AFTER a hook-bearing move would be
///   re-phased in the selection stream, which is the "different chain, not a rounding difference"
///   failure mode.  ⛔ This is the Rust re-expression of the reference's *"zero-rng no-op"*
///   assertion: the reference's toy term has no child stream, so there the claim is about the one
///   stream; here it is about the one stream the hook must NOT touch.
#[test]
fn the_hook_draws_from_the_child_stream_and_leaves_the_chain_stream_alone() {
    let off = run(160, false);
    let off2 = run(160, false);
    assert_eq!(off.final_rng_state, off2.final_rng_state, "the OFF chain is not deterministic");

    let on = run(160, true);
    let diverged = off
        .trace
        .iter()
        .zip(on.trace.iter())
        .any(|(a, b)| a.move_type != b.move_type || a.log_hr.to_bits() != b.log_hr.to_bits() || a.accepted != b.accepted);
    assert!(
        diverged,
        "the hook changed NOTHING over {} moves — it is wired but inert, so every cell here is vacuous",
        off.trace.len()
    );
    assert_eq!(
        off.final_rng_state, on.final_rng_state,
        "the hook consumed CHAIN rng — the move-selection stream is re-phased for every later \
         iteration, so a hook-bearing chain is not the same chain"
    );
}

/// ★★ **THE ADDITIVE FOLD, with the ancestral hook's `logHR = 0` as the discriminating case.**
///
/// The hook fires AFTER `log_a = logZF − logZR + logAttach` is computed and BEFORE the accept draw
/// (matching the reference, whose hooks fire at `mcmc-runner.ts:3600`).  So with a ZERO-`logHR` hook
/// the ACCEPTANCE ARITHMETIC must be untouched — the two arms must agree on every `logHR` up to the
/// first iteration at which the re-phased accept draw changes a decision.
///
/// ⛔ That prefix is what is asserted, and it is the only formulation that can fail usefully: if a
/// future change folded the hook's contribution into `log_a` NON-additively (or folded a nonzero
/// value), the very FIRST reattach proposal would differ — before any rng re-phasing could explain
/// it.
#[test]
fn a_zero_log_hr_hook_does_not_change_the_acceptance_arithmetic() {
    let off = run(160, false);
    let on = run(160, true);

    // The first reattach proposal in each arm: same iteration, same proposal, so same logHR.
    let first_reattach = |o: &evolmoves::engine::MoveChainOut| -> Option<usize> {
        o.trace.iter().position(|r| r.move_type == 9)
    };
    let (i_off, i_on) = (first_reattach(&off).expect("no reattach OFF"), first_reattach(&on).expect("no reattach ON"));
    assert_eq!(
        i_off, i_on,
        "the hook moved WHICH iteration first proposes a reattach — it is drawing rng before the \
         proposal instead of after it, so the move SELECTION stream is re-phased"
    );

    // Up to and including that proposal the two arms compute the SAME acceptance arithmetic.
    //
    // ⚠ `accepted` is DELIBERATELY EXCLUDED from the comparison, and the exclusion is the point: the
    // hook fires between `log_a` and the accept draw, so it legitimately shifts that draw and may
    // flip the decision on its very first firing.  Including `accepted` would make the cell pass or
    // fail on which side of the threshold a re-phased uniform happened to land — a coin toss, not a
    // property.  What CANNOT change is `log_hr`, because the hook's contribution is zero and enters
    // additively.  ⚠ Compared BITWISE: a `logHR` that moved by a ULP is a different accept threshold.
    let n = i_off + 1;
    let a: Vec<(u8, u64)> = off.trace[..n].iter().map(|r| (r.move_type, r.log_hr.to_bits())).collect();
    let b: Vec<(u8, u64)> = on.trace[..n].iter().map(|r| (r.move_type, r.log_hr.to_bits())).collect();
    assert_eq!(
        a, b,
        "the hook changed the acceptance arithmetic — a nonzero or non-additive fold"
    );
}

/// ★ **THE HOOK'S OUTPUT IS ADOPTED, not merely drawn.**  Without this the three cells above are all
/// satisfied by an implementation that draws the ancestral residues and throws them away: the rng
/// advances, the arithmetic is untouched, and nothing observable records the redraw.
///
/// ⚠ What is checked is that the ancestral slot EXISTS and is populated only in the ON arm — the
/// standalone hook is the only thing that can create it here (`w_resample_ancestral` is 0, so op-108
/// is never selected).
#[test]
fn the_redrawn_ancestral_slot_is_adopted_only_in_the_hook_arm() {
    let on = run(160, true);
    let off = run(160, false);
    assert!(
        off.final_ancestral.is_none(),
        "the hook-free arm carries an ancestral slot — something other than the hook is creating it, \
         so the ON-arm's slot is not evidence that the hook ran"
    );
    let anc = on.final_ancestral.expect("the hook arm has no ancestral slot — the redraw is not adopted");
    assert!(!anc.is_empty(), "the adopted ancestral slot is empty");
    // Every INTERNAL node, and only internal nodes (the leaves are observed and must not be redrawn).
    for (node, residues) in anc.iter() {
        assert!(*node >= 5, "leaf {node} appears in the ancestral slot — observed residues were redrawn");
        assert!(!residues.is_empty(), "node {node} has an empty residue vector");
    }
}

