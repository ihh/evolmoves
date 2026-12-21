//! ★★ **W12 port of `batch-reattach-runmcmc.test.ts` + `batch-reattach-wasm-parity.test.ts`.**
//!
//! # ⛔ Why this file had to be written from scratch
//!
//! Both census rows claimed the Rust side already covered them — *"EXPLOIT THE OVERLAP — zero new test
//! code"* and *"DISCHARGED by machinery Rust already has twice over"*. ✔ MEASURED 2026-11-29, both are
//! false, three ways:
//!
//! * `rust/tests/zero_move_weight.rs` has **no BMTR row** (zero mentions of `batch_reattach`/`bmtr`);
//! * **no golden cell** passes `--weight-batch-reattach` — the one `bmtr` hit under `tests/golden/` is
//!   an option-spec dump carrying `bmtrCandidates` at its default, where the move never runs;
//! * `batch_reattach_move` had **ZERO test callers repo-wide** — only the production dispatch at
//!   `engine/state.rs:2899`.
//!
//! ⇒ a shipped, DB-validated topology move with no Rust test at all. That is what this file fixes.
//!
//! ⚠ **And `runner.rs`'s own doc comment says BMTR cannot fire** — *"the other TS acceptanceCounts keys
//! (alignBranchFull/alignNodeFull/batchReattach/tkfdpTopology) are unported ⇒ never fire ⇒ stay 0"* —
//! while the `match` arm four lines below it maps `116 => "batchReattach"`. The comment is STALE
//! (Pattern 8: a claim asserting a fact the code contradicts). The first test below settles it by
//! measurement rather than by reading either one.
//!
//! # What the TypeScript asserted, and how it maps here
//!
//! `batch-reattach-runmcmc.test.ts` (3 blocks): the move fires and accepts under exhaustive candidates;
//! a subsampled run mixed with realigning movers runs clean; and weight 0 means it never fires.
//! `batch-reattach-wasm-parity.test.ts` (2 blocks): under bit-exact mode two independent calls replay
//! identically, and the sanity floor that `logHR` is finite with some accepts.
//!
//! ⚠ The replay block is expressed here as **same-seed determinism of a whole chain**, which is the
//! property that survives TypeScript: the TS version compared a TS call against a WASM call, and after
//! retirement both legs are the same Rust engine, so that comparison would compare a thing to itself.

use evolmoves::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};

/// The 4-leaf ungapped DNA history shared with `zero_move_weight.rs` and
/// `engine_move_chain_runs_natively` — two cherries under a root, so every internal node has degree 3
/// and the regraft has somewhere to go.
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
    for (i, row) in q.chunks_mut(a).enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = if i == j { -1.0 } else { 1.0 / 3.0 };
        }
    }
    (q, vec![0.25; a])
}

/// ⛔ Built through SERDE, not `..Default::default()` — `run.rs` documents the derive-`Default` of eight
/// fields as a footgun (`band_width`/`max_seq_length` derive `0.0` but must be `∞`,
/// `max_internal_seq_len_ratio` derives `0.0` but must be `2.0`, …), and a config built that way panics
/// on the cap guard long before move selection. Same reasoning as `zero_move_weight.rs::cfg`.
fn cfg(n: usize, seed: u32) -> NativeRunConfig {
    let mut c: NativeRunConfig = serde_json::from_str("{}").expect("serde defaults");
    c.lambda = 0.05;
    c.mu = 0.06;
    c.r = 0.4;
    c.seed = seed;
    c.n = n;
    c
}

/// `[accepted, proposed]` for a builtin, or `[0, 0]` if it never fired.
fn counts(out: &evolmoves::engine::MoveChainOut, name: &str) -> [u32; 2] {
    out.acceptance.builtin.get(name).copied().unwrap_or([0, 0])
}

/// **TS block 1 — the move FIRES and ACCEPTS.**
///
/// ★ This is also what settles `runner.rs`'s stale "batchReattach … never fires" comment: if the claim
/// were true, `proposed` would be 0 and this test would fail.
#[test]
fn batch_reattach_fires_and_accepts_with_exhaustive_candidates() {
    let (q, pi) = jc();
    let mut c = cfg(300, 7);
    c.w_batch_reattach = 1.0;
    c.bmtr_candidates = 1000; // >= |candidate set| ⇒ the EXHAUSTIVE regime (no subsampling)
    let out = run_mcmc_native(&fixture(), &q, &pi, c);

    let [acc, prop] = counts(&out, "batchReattach");
    assert!(
        prop > 20,
        "batchReattach proposed only {prop} times in 300 iterations — if this is 0, either the move is \
         not wired into selection or `runner.rs`'s claim that it 'never fires' has become true"
    );
    assert!(acc > 0, "batchReattach proposed {prop} times and accepted NONE — a move that can only \
         reject carries no information about the sampler");
    assert_eq!(out.acceptance.iterations, 300);
    // ⛔ NON-VACUITY on the chain itself: a frozen chain would satisfy the counters above while
    //    sampling nothing. Require the likelihood to actually move.
    let distinct = {
        let mut v: Vec<u64> = out.log_likelihoods.iter().map(|x| x.to_bits()).collect();
        v.sort_unstable();
        v.dedup();
        v.len()
    };
    assert!(distinct > 5, "only {distinct} distinct logL over 300 iterations — the chain is frozen");
}

/// **TS block 2 — the SUBSAMPLED regime, mixed with the realigning movers.**
///
/// ⚠ Subsampling is a different code path, not a smaller version of the same one: with
/// `bmtr_candidates < |candidates|` the external proposal `g` stops being inert and its normaliser
/// `Z_g(H')/Z_g(H)` is folded into the per-candidate weights. Running it beside `alignBranch` and
/// `pruneGraftAlign` is what the TS block did, and it is the combination that exercises the
/// whole-tree-peel thread-local `batch_reattach_move` sets.
#[test]
fn batch_reattach_runs_clean_when_subsampled_and_mixed_with_realigning_movers() {
    let (q, pi) = jc();
    let mut c = cfg(300, 11);
    c.w_batch_reattach = 1.0;
    c.bmtr_candidates = 2; // < |candidate set| ⇒ SUBSAMPLED
    c.bmtr_external = "carried".to_string();
    c.w_align_branch = 1.0;
    c.w_prune_graft_align = 1.0;
    let out = run_mcmc_native(&fixture(), &q, &pi, c);

    let [_, prop] = counts(&out, "batchReattach");
    assert!(prop > 20, "batchReattach proposed only {prop} times when subsampled");
    // The companions must ALSO have run — otherwise this is just test 1 again under another name.
    assert!(counts(&out, "alignBranch")[1] > 0, "alignBranch never fired; the mix is not exercised");
    assert!(counts(&out, "pruneGraftAlign")[1] > 0, "pruneGraftAlign never fired");
    assert!(out.log_likelihoods.iter().all(|x| x.is_finite()), "a non-finite logL escaped the chain");
}

/// **TS block 3 — the DEFAULT-OFF contract.**
///
/// ⛔ Load-bearing beyond this suite: every other engine test, every golden cell and every `native-cli`
/// byte-identity gate runs with `w_batch_reattach` at its 0 default and would be re-baselined if BMTR
/// started entering move selection. "It is off unless asked for" is what makes this file's additions
/// byte-neutral for the rest of the estate.
#[test]
fn batch_reattach_never_fires_at_its_default_weight() {
    let (q, pi) = jc();
    let mut c = cfg(200, 7);
    c.w_tree_scale = 1.0; // something must run, or move selection has no mass at all
    let out = run_mcmc_native(&fixture(), &q, &pi, c);
    assert_eq!(counts(&out, "batchReattach"), [0, 0], "BMTR fired at weight 0");
    assert!(counts(&out, "treeScale")[1] > 0, "nothing ran — the control itself is vacuous");
}

/// **wasm-parity blocks 1-2, re-expressed as same-seed determinism.**
///
/// ⚠ The TypeScript compared a TS-library call against a WASM call under `bitExactMode()`. That
/// comparison **cannot survive the retirement**: after it, both legs are the same Rust engine, so it
/// would compare a thing to itself. What survives — and is the property the TS test was really
/// protecting — is that the BMTR arm is a deterministic function of its seed, with no iteration-order
/// or hash-order dependence leaking in.
///
/// ⛔ BMTR is where that could plausibly break: it builds a per-candidate weight set and selects from
/// it, so any non-canonical enumeration would show up here as a seed-stable-but-run-unstable
/// trajectory ([[canonical-enumeration-ledger-reproducibility]]).
#[test]
fn the_batch_reattach_arm_is_a_deterministic_function_of_its_seed() {
    let (q, pi) = jc();
    let run = |seed: u32, cands: usize, external: &str| {
        let mut c = cfg(120, seed);
        c.w_batch_reattach = 1.0;
        c.bmtr_candidates = cands;
        c.bmtr_external = external.to_string();
        let out = run_mcmc_native(&fixture(), &q, &pi, c);
        let bits: Vec<u64> = out.log_likelihoods.iter().map(|x| x.to_bits()).collect();
        (bits, counts(&out, "batchReattach"))
    };

    // Three BMTR shapes × three seeds — the TS test's 3-configs × 12-seeds structure, scaled to a
    // cargo-tier runtime.
    for (cands, external) in [(1000usize, "carried"), (2, "carried"), (2, "uniform")] {
        for seed in [3u32, 7, 42] {
            let (a, ca) = run(seed, cands, external);
            let (b, cb) = run(seed, cands, external);
            assert_eq!(a, b, "same seed replayed differently (cands={cands}, external={external}, seed={seed})");
            assert_eq!(ca, cb, "acceptance counts differ across identical runs");
            assert!(ca[1] > 0, "BMTR never fired at (cands={cands}, external={external}, seed={seed})");
            assert!(a.iter().all(|&u| f64::from_bits(u).is_finite()), "non-finite logL");
        }
    }

    // ⛔ NON-VACUITY: identical replay is trivially satisfied by a chain that ignores the seed. Two
    //    DIFFERENT seeds must give DIFFERENT trajectories, or the test above proves nothing.
    let (x, _) = run(3, 1000, "carried");
    let (y, _) = run(7, 1000, "carried");
    assert_ne!(x, y, "two different seeds produced the same trajectory — the seed is not reaching the RNG");
}

/// A GAPPY 4-leaf fixture — unequal leaf lengths, so the pendant alignment has MULTIPLE state paths.
///
/// ⛔⛔ THE FIXTURE IS THE POINT, and the ungapped `fixture()` above cannot stand in for it.  The
/// deferred weight is the pendant MARGINAL, `log Σ_φ`; on a fully-matched pendant that sum has ONE
/// term, so `deferredWeight ≡ logLHPrime − logProbAlignFwd` and the deferred path is the trivial
/// reduction of the sampled one.  ✔ The reference's own gate says so in as many words: *"the divergent
/// length-5 sequences + high indel drive multi-state-path pendant alignments … exactly where
/// deferredWeight ≠ logLHPrime − logProbAlignFwd"*.  A smoke test on the ungapped fixture would
/// exercise the deferred CODE and none of its CONTENT.
fn gappy_fixture() -> HistoryData {
    // Leaves of length 5/4/5/4 under two cherries; the internal nodes carry 5, so each pendant has
    // genuine insert/delete freedom.
    let m5 = vec![[0usize, 0], [1, 1], [2, 2], [3, 3], [4, 4]];
    let m4 = vec![[0usize, 0], [1, 1], [2, 2], [3, 3]]; // leaf shorter than its parent ⇒ a gap region
    HistoryData {
        edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
        branch_length: vec![(0, 4, 0.4), (1, 4, 0.4), (2, 5, 0.4), (3, 5, 0.4), (4, 6, 0.3), (5, 6, 0.3)],
        seq_len: vec![(0, 5), (1, 4), (2, 5), (3, 4), (4, 5), (5, 5), (6, 5)],
        seqs: vec![
            (0, vec![0, 1, 0, 1, 0]),
            (1, vec![1, 0, 1, 0]),
            (2, vec![0, 0, 1, 1, 0]),
            (3, vec![1, 1, 0, 0]),
        ],
        pairwise: vec![
            PairwiseData { lo: 0, hi: 4, pairs: m5.clone() },
            PairwiseData { lo: 1, hi: 4, pairs: m4.clone() },
            PairwiseData { lo: 2, hi: 5, pairs: m5.clone() },
            PairwiseData { lo: 3, hi: 5, pairs: m4 },
            PairwiseData { lo: 4, hi: 6, pairs: m5.clone() },
            PairwiseData { lo: 5, hi: 6, pairs: m5 },
        ],
    }
}

/// **M3b `--bmtr-defer-pendant` smoke (port of `ts/__tests__/deferred-reattach-move.test.ts`).**
///
/// ★ WHAT THE REFERENCE SUITE ASSERTS, and why two of its four assertions are STRONGER here as
/// PRECONDITIONS of the run completing rather than as checks:
///   - *"logHR is never NaN"* — `kernel_accept` is `#[track_caller]` and PANICS on a NaN acceptance
///     ratio (I3), so a run that RETURNS has already proved it, at every accept site, not just the
///     ones a test happened to sample.  ⛔ `x < NaN` is false in IEEE-754, so without that guard a NaN
///     would be an ordinary rejection — exit 0 and a plausible file.
///   - *"every accepted h′ passes isValidHistory"* — `batch_reattach_move` checks it on the winner
///     before the reverse set is built, mirroring the reference.
/// ⇒ what is left to assert is NON-VACUITY, which is the half a smoke test can get wrong: that the
/// move fired, accepted, and that the DEFERRED path is the one that ran.
///
/// ⚠ The ACCEPTANCE-PARITY half of the reference suite (|plainRate − deferRate| < 0.25) is
/// deliberately NOT ported: its own header concedes the correctness proof lives in the flux gate
/// `_stat_db_deferred_reattach`, and a 0.25-wide band on two rates is a weak restatement of it.
#[test]
fn deferred_pendant_bmtr_fires_and_accepts_on_a_multi_path_fixture() {
    let (q, pi) = jc();
    let mut c = cfg(400, 11);
    c.w_batch_reattach = 4.0;
    c.bmtr_candidates = 32;
    c.bmtr_realign = true;
    c.bmtr_defer_pendant = true;
    let out = run_mcmc_native(&gappy_fixture(), &q, &pi, c);
    let [acc, prop] = counts(&out, "batchReattach");
    assert!(prop > 10, "the deferred BMTR proposed only {prop} times — the smoke is vacuous");
    assert!(acc > 0, "the deferred BMTR accepted {acc} of {prop} — an inert move proves nothing");
}

/// **The deferred flag CHANGES the chain** — the control that makes the smoke above mean something.
///
/// ⛔ Without it, that test would pass identically against a binary that parsed `bmtr_defer_pendant`
/// and ignored it: the issue-#159 silent-drop class, which this estate has shipped before.
/// ⚠ The comparison is the per-move ACCEPT COUNT, not the final history: on a short chain two
/// different samplers can land on the same state.
#[test]
fn the_deferred_flag_changes_the_chain_rather_than_being_ignored() {
    let (q, pi) = jc();
    let run = |defer: bool| {
        let mut c = cfg(400, 11);
        c.w_batch_reattach = 4.0;
        c.bmtr_candidates = 32;
        c.bmtr_realign = true;
        c.bmtr_defer_pendant = defer;
        let out = run_mcmc_native(&gappy_fixture(), &q, &pi, c);
        let ll = *out.log_likelihoods.last().expect("a run of 400 iterations records a logL");
        (counts(&out, "batchReattach"), ll)
    };
    let (plain, ll_plain) = run(false);
    let (defer, ll_defer) = run(true);
    assert!(plain[1] > 10 && defer[1] > 10, "both arms must propose: {plain:?} vs {defer:?}");
    assert!(
        plain != defer || (ll_plain - ll_defer).abs() > 1e-12,
        "the deferred arm produced the IDENTICAL chain ({plain:?}, logL {ll_plain}) — the flag is \
         being parsed and ignored, or the fixture's pendants are single-path so the deferred weight \
         reduces to the sampled one"
    );
}
