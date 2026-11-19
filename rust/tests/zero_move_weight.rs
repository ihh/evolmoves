//! Task #188 — zeroing every move weight must FAIL BY NAME, not on a bare `Option::unwrap()`.
//!
//! `engine/state.rs run_move` draws `sel = rng.random() * total`, where `total` is the move-selection
//! normalizer (the builtin left-fold PLUS the term-operator pool).  Every arm of the dispatch is a
//! `sel < acc_w` test against a running prefix sum, and the fall-through default is "the LAST pooled
//! term-op".  That default was `term_axes.last().map(..).unwrap()`, resting on a comment — "reached only
//! when term-op mass is nonzero, so `term_axes` is non-empty" — which is FALSE for a non-positive or
//! non-finite `total`, since then NO prefix comparison can ever be true:
//!
//!   * `total == 0` ⇒ `sel == 0` and every prefix is 0 ⇒ fall-through on an EMPTY pool ⇒ the bare panic.
//!   * `total` NaN ⇒ every comparison false, but the pool may be NON-empty ⇒ the `unwrap` SUCCEEDS and the
//!     chain silently runs the last term-op every iteration — a WRONG SAMPLER, exit 0.
//!   * `total < 0` ⇒ `sel` negative ⇒ the FIRST arm wins unconditionally ⇒ alignSubtree every iteration.
//!
//! The reference refuses all three with ONE predicate (`ts/mcmc-runner.ts`:4318-4323,
//! `if (!(totalWeight > 0)) throw`), whose own comment records that `!(>0)` was chosen over `<= 0`
//! precisely to catch a NaN weight "which ... let NaN through to silently break move selection".  The
//! engine now asserts the same predicate at the one site that computes `total`.
//!
//! ⛔ Every case below pins the assert MESSAGE (`should_panic(expected = ..)`), never merely "it panics":
//! a panic cannot say WHICH invariant fired, and `run_move` has other panics (`BranchSliding returned
//! null`, the `OWNER_CAPS` refusals).  Each was verified to FAIL against the pre-fix engine — cases 1-2
//! on the OLD bare `unwrap` message, case 3 by not panicking at all.
//!
//! The last test is the ANTI-OVER-REFUSAL control: a chain whose BUILTIN mass is entirely zero but whose
//! TERM-OP mass is positive is LEGAL and must still run.  That is not a hypothetical shape — it is what
//! the four `native-cli-parity` "dated chain" cells do (`--time-tree` zeroes every Mode-1 builtin and the
//! dated movers ride in the term-op pool), so a guard written on the BUILTIN sum instead of on `total`
//! would break live, passing gates.

use evolmoves::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};

/// The 4-leaf ungapped DNA history of `engine_move_chain_runs_natively` (`src/engine/tests.rs`).
fn fixture() -> HistoryData {
    let ung = vec![[0usize, 0], [1, 1], [2, 2]];
    HistoryData {
        edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
        branch_length: vec![(0, 4, 0.3), (1, 4, 0.4), (2, 5, 0.3), (3, 5, 0.4), (4, 6, 0.2), (5, 6, 0.2)],
        seq_len: vec![(0, 3), (1, 3), (2, 3), (3, 3), (4, 3), (5, 3), (6, 3)],
        seqs: vec![(0, vec![0, 1, 2]), (1, vec![0, 1, 3]), (2, vec![1, 1, 2]), (3, vec![0, 2, 2])],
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

/// A JC-like 4-state generator + uniform equilibrium.
fn jc() -> (Vec<f64>, Vec<f64>) {
    let a = 4usize;
    let mut q = vec![0.0f64; a * a];
    for i in 0..a {
        for j in 0..a {
            q[i * a + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
        }
    }
    (q, vec![0.25; a])
}

/// The base config, built through the SERDE path (`#[serde(default)]` on the struct) rather than
/// `..Default::default()`.  That is deliberate: `run.rs` documents the derive-`Default` of eight fields as
/// a FOOTGUN (`max_internal_seq_len_ratio` derives 0.0 but must be 2.0, `band_width`/`max_seq_length`/
/// `slide_reach` derive 0.0 but must be ∞, `realign_only_when_necessary` derives false but must be true,
/// …), and an engine run built that way panics in `align/moves.rs` on the cap guard long before move
/// selection — so a `..Default::default()` config would make all five tests below pass or fail for the
/// wrong reason.  `{}` through serde is the same path the wasm boundary takes, i.e. a realistic config
/// whose every move weight is 0.
fn cfg(n: usize) -> NativeRunConfig {
    let mut c: NativeRunConfig = serde_json::from_str("{}").expect("serde defaults");
    c.lambda = 0.05;
    c.mu = 0.06;
    c.r = 0.4;
    c.seed = 999;
    c.n = n;
    c
}

/// ROUTE 1 — every weight zero.  Reachable from the CLI with no exotic flag: `--class-weight-alignment 0
/// --class-weight-topology 0 --class-weight-branch-length 0 --class-weight-param 0` multiplies every
/// class's weights by zero, and so does zeroing the six nonzero-default builtins by hand.  Pre-fix this
/// was `called 'Option::unwrap()' on a 'None' value` at `state.rs:2850`.
#[test]
#[should_panic(expected = "total move weight must be a positive finite number (got 0)")]
fn all_weights_zero_fails_by_name() {
    let (q, pi) = jc();
    let _ = run_mcmc_native(&fixture(), &q, &pi, cfg(1));
}

/// ROUTE 2 — a NaN weight, with a NON-EMPTY term-op pool.  This is the route that did NOT fail at all
/// pre-fix: the `unwrap` succeeded and the chain ran the last pooled term-op every iteration (MEASURED on
/// the binary: `--weight-scale nan --sample-indel` exited 0 with 40/40 iterations on `termOperator` and
/// zero builtins proposed).  The pool is non-empty here for the same reason — an indel wire pools axes
/// 2/3/4 — so this case pins that a poisoned normalizer is refused even when the fall-through has a
/// value to return.
#[test]
#[should_panic(expected = "total move weight must be a positive finite number (got NaN)")]
fn a_nan_weight_fails_by_name_even_with_a_nonempty_term_op_pool() {
    let (q, pi) = jc();
    let mut c = cfg(1);
    c.w_tree_scale = f64::NAN;
    c.indel_prior_h = 100.0; // pools the three indel axes
    c.w_indel_rate = 1.0;
    let _ = run_mcmc_native(&fixture(), &q, &pi, c);
}

/// ROUTE 3 — a NEGATIVE total.  Pre-fix this did not panic either: `sel` is negative, so the first arm's
/// `sel < acc_w` is true and alignSubtree is selected unconditionally (MEASURED: `--weight-scale=-100`
/// exited 0 with 40/40 on alignSubtree).  TS reports the negative total and refuses.
#[test]
#[should_panic(expected = "total move weight must be a positive finite number (got -99")]
fn a_negative_total_fails_by_name() {
    let (q, pi) = jc();
    let mut c = cfg(1);
    c.w_tree_scale = -100.0;
    c.w_branch_slide = 1.0;
    let _ = run_mcmc_native(&fixture(), &q, &pi, c);
}

/// THE ANTI-OVER-REFUSAL CONTROL.  Zero BUILTIN mass is legal as long as the TERM-OP pool carries weight
/// — the shape of every Mode-2 dated chain.  A guard on the builtin sum would reject this; the guard is on
/// `total`, which includes the pool, so the chain runs and the trajectory is a real one.
#[test]
fn zero_builtin_mass_with_a_positive_term_op_pool_still_runs() {
    let (q, pi) = jc();
    let mut c = cfg(40);
    c.indel_prior_h = 100.0;
    c.w_indel_rate = 1.0; // the ONLY positive weight in the whole config
    let out = run_mcmc_native(&fixture(), &q, &pi, c);
    assert_eq!(out.trace.len(), 40, "the chain must complete");
    assert!(out.trace.iter().all(|t| t.move_type == 3), "every iteration should be the indel rate slide");
    assert!(out.trace.iter().any(|t| t.accepted), "the trajectory should accept at least once");
}

/// And the ordinary nonzero-weight path must be untouched: the guard's predicate is `total > 0.0`, so a
/// config with any positive mass never reaches it.  (The real byte-neutrality evidence is the full cargo
/// suite plus the native-CLI byte-identity gates; this is the cheap in-file sanity leg.)
#[test]
fn an_ordinary_two_builtin_chain_is_unaffected() {
    let (q, pi) = jc();
    let mut c = cfg(200);
    c.w_tree_scale = 1.0;
    c.w_branch_slide = 1.0;
    let out = run_mcmc_native(&fixture(), &q, &pi, c);
    assert_eq!(out.trace.len(), 200);
    let acc = out.trace.iter().filter(|t| t.accepted).count();
    assert!(acc > 0 && acc < 200, "trajectory should accept AND reject (got {acc}/200)");
    assert!(out.trace.iter().any(|t| t.move_type == 0) && out.trace.iter().any(|t| t.move_type == 1));
}
