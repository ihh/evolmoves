//! ★★ W12 port of `ts/__tests__/mcmc-resume-invariance.test.ts` — PER-MOVE straight == resume.
//!
//! ⛔ This is the one suite in the W12 estate whose assertion is BOTH still answerable after the
//! TypeScript retirement AND not already covered: both of its legs are NATIVE, so retirement does
//! not weaken it at all.
//!
//! ⚠ It is NOT subsumed by the eleven `native-cli-resume-*` jest suites.  Those cross-section by
//! MODEL/OWNER family at DEFAULT move weights; this one cross-sections by MOVE — each cell forces
//! exactly ONE mover live, so a move whose selection path reads a hash order (rather than tree
//! CONTENT) is caught in isolation rather than being averaged away by the default weight mix.
//!
//! THE PROPERTY, from the TS suite's own framing: a move must depend ONLY on current-state CONTENT,
//! never on how the state was BUILT.  A resume rebuilds the history from its serialized form, so an
//! rng-indexed selection over a `FxHashSet`/`FxHashMap` iteration order picks a DIFFERENT candidate
//! after the round trip — a silently different chain, with every output still finite and plausible.

use evolmoves::engine::{run_mcmc_native, HistoryData, HistoryRecord, NativeRunConfig, PairwiseData};
use evolmoves::numerics::rng::MersenneTwister;

/// A 6-taxon gapped DNA history with a TRIFURCATING root: `((0,1)6,(2,3)7,(4,5)8)9`.
///
/// ⚠⚠ The root's DEGREE is a precondition, not a detail.  ✔ MEASURED on a first fixture with the
/// usual degree-2 root: `enumerate_nni_moves` disqualifies any edge with an endpoint of degree < 3,
/// so a 5-taxon rooted-binary shape leaves exactly ONE eligible edge, the NNI candidate set is
/// nearly deterministic, and the tail trace carried a SINGLE distinct `logHR` — a cell with no
/// power.  A trifurcating root makes all three internal edges eligible (6 interchanges).
///
/// ⚠ Gaps on four of the nine branches, so the realign movers have alignment freedom (a fully
/// matched branch has exactly one indel ordering and the realign kernels become deterministic).
fn fixture() -> HistoryData {
    let m4: Vec<[usize; 2]> = (0..4).map(|i| [i, i]).collect();
    let gap: Vec<[usize; 2]> = vec![[0, 0], [1, 1], [3, 2]]; // one unmatched position on EACH side
    HistoryData {
        edges: vec![[0, 6], [1, 6], [2, 7], [3, 7], [4, 8], [5, 8], [6, 9], [7, 9], [8, 9]],
        branch_length: vec![
            (0, 6, 0.31), (1, 6, 0.42), (2, 7, 0.27), (3, 7, 0.55), (4, 8, 0.19),
            (5, 8, 0.36), (6, 9, 0.23), (7, 9, 0.37), (8, 9, 0.44),
        ],
        seq_len: (0..10).map(|k| (k, 4)).collect(),
        seqs: vec![
            (0, vec![0, 1, 2, 3]),
            (1, vec![0, 2, 2, 3]),
            (2, vec![1, 1, 2, 0]),
            (3, vec![0, 1, 3, 2]),
            (4, vec![2, 1, 0, 3]),
            (5, vec![1, 3, 2, 0]),
        ],
        pairwise: vec![
            PairwiseData { lo: 0, hi: 6, pairs: gap.clone() },
            PairwiseData { lo: 1, hi: 6, pairs: m4.clone() },
            PairwiseData { lo: 2, hi: 7, pairs: gap.clone() },
            PairwiseData { lo: 3, hi: 7, pairs: m4.clone() },
            PairwiseData { lo: 4, hi: 8, pairs: gap.clone() },
            PairwiseData { lo: 5, hi: 8, pairs: m4.clone() },
            PairwiseData { lo: 6, hi: 9, pairs: m4.clone() },
            PairwiseData { lo: 7, hi: 9, pairs: gap.clone() },
            PairwiseData { lo: 8, hi: 9, pairs: m4 },
        ],
    }
}

/// The same shape with FULLY MATCHED alignments — the fixture the NON-REALIGNING topology movers
/// need.
///
/// ⛔⛔ MEASURED, and it is the reason this second fixture exists.  `nni` and `pruneGraft` CARRY the
/// alignment through a topology change, and on the gapped fixture the carried homology becomes
/// infeasible immediately: after the single accepted NNI at iteration 1, EVERY subsequent proposal
/// scores `logHR = −∞` — a structural reject, forever.  The cell then compares an all-`−∞` tail to
/// an all-`−∞` tail and has no power at all.  With matched alignments the carry is always feasible
/// and the mover keeps exploring.
///
/// ⚠ The trade is explicit: this fixture gives the REALIGN movers nothing (one indel ordering per
/// branch), which is why the two fixtures are kept separate rather than compromised into one.
fn fixture_ungapped() -> HistoryData {
    let m4: Vec<[usize; 2]> = (0..4).map(|i| [i, i]).collect();
    let mut d = fixture();
    for p in d.pairwise.iter_mut() {
        p.pairs = m4.clone();
    }
    d
}

fn dna() -> (Vec<f64>, Vec<f64>) {
    let pi = vec![0.3, 0.2, 0.25, 0.25];
    let exch = vec![1.0, 2.6, 0.8, 1.3, 0.9, 1.7];
    (evolmoves::kernels::block_gibbs::build_gtr_q(&exch, &pi, true), pi)
}

fn base_cfg(n: usize) -> NativeRunConfig {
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
    c.pendant_tries = 4;
    c.reattach_attach_beta = 0.1;
    c
}

/// Force exactly ONE mover live.  ⛔ The isolation is the point: with the default weight mix a
/// move that selected on a hash order would be fired only a fraction of the time and its
/// divergence could be absorbed by the other movers' accepts.
fn with_only(n: usize, set: impl Fn(&mut NativeRunConfig)) -> NativeRunConfig {
    let mut c = base_cfg(n);
    set(&mut c);
    c
}

/// A comparable, content-only summary of a run's END STATE.  ⚠ Deliberately NOT the trajectory
/// digest: the two legs are scored at different iteration offsets, so what must agree is the
/// STATE, branch for branch and column for column.
fn end_state(h: &HistoryRecord) -> String {
    let mut edges: Vec<[u32; 2]> = h.edges.iter().map(|&[a, b]| if a < b { [a, b] } else { [b, a] }).collect();
    edges.sort_unstable();
    let mut bl: Vec<(u32, u32, u64)> = h
        .branch_length
        .iter()
        .map(|&(a, b, l)| if a < b { (a, b, l.to_bits()) } else { (b, a, l.to_bits()) })
        .collect();
    bl.sort_unstable();
    let mut pw: Vec<(u32, u32, Vec<[usize; 2]>)> = h
        .pairwise
        .iter()
        .map(|(a, b, p)| if a < b { (*a, *b, p.clone()) } else { (*b, *a, p.iter().map(|q| [q[1], q[0]]).collect()) })
        .collect();
    pw.sort_by_key(|(a, b, _)| (*a, *b));
    let mut sl: Vec<(u32, usize)> = h.seq_len.clone();
    sl.sort_unstable();
    format!("{edges:?}|{bl:?}|{pw:?}|{sl:?}")
}

/// Run `n` iterations straight, and the same `n` as `n/2` + a RESUME of `n/2`, and require the
/// resumed leg to reproduce the straight leg's TAIL — trajectory AND end state.
///
/// ⚠⚠ The TRAJECTORY comparison is what gives the non-realigning topology movers any power at all.
/// ✔ MEASURED: `nni` accepts exactly ONCE in 600 iterations on this fixture and `pruneGraft` 7
/// times — carrying a gapped alignment through a topology change is almost always a large
/// likelihood hit.  So an END-STATE-only test is VACUOUS for them: the second half changes nothing
/// whether or not the selection path is resume-safe.  The per-iteration `log_hr` is the observable
/// that moves when a DIFFERENT candidate is selected, accepted or not.
fn straight_eq_resume_on(d: HistoryData, label: &str, n: usize, set: impl Fn(&mut NativeRunConfig) + Copy) {
    let (q, pi) = dna();
    let traced = |mut c: NativeRunConfig| {
        c.record_trace = true;
        c.thinning = 1;
        c
    };

    let straight = run_mcmc_native(&d, &q, &pi, traced(with_only(n, set)));

    let half = n / 2;
    let first = run_mcmc_native(&d, &q, &pi, traced(with_only(half, set)));
    // The resume leg starts from the SERIALIZED end state of the first leg — the round trip that
    // rebuilds every hash collection, which is exactly what the property is about.
    let mid = HistoryData {
        edges: first.final_history.edges.clone(),
        branch_length: first.final_history.branch_length.clone(),
        seq_len: first.final_history.seq_len.clone(),
        seqs: first.final_history.seqs.clone(),
        pairwise: first
            .final_history
            .pairwise
            .iter()
            .map(|(a, b, p)| PairwiseData { lo: *a, hi: *b, pairs: p.clone() })
            .collect(),
    };
    let mut c2 = traced(with_only(n - half, set));
    c2.resume_rng_hex =
        Some(MersenneTwister::from_state(&first.final_rng_state.0, first.final_rng_state.1).save_state_hex());
    // ⚠ `cfg.n` is a COUNT, not an absolute stop iteration — `engine_move_chain_inner(s, cfg.n)`
    //   runs exactly `n` more steps.  `resume_iter` only sets the ABSOLUTE counter `s.iter`, which
    //   is what the hundred-boundary adaptation reads.  ✔ Setting `c2.n = n` instead ran 60 more
    //   iterations and every branch length came out larger — a failure that LOOKS like a resume
    //   defect and is actually a miscounted leg.
    c2.resume_iter = half;
    let resumed = run_mcmc_native(&mid, &q, &pi, c2);

    // (1) The TAIL TRAJECTORY must match iteration for iteration, bitwise in `log_hr`.
    assert_eq!(straight.trace.len(), n, "{label}: the straight leg traced {} of {n}", straight.trace.len());
    assert_eq!(resumed.trace.len(), n - half, "{label}: the resumed leg traced {}", resumed.trace.len());
    for (k, r) in resumed.trace.iter().enumerate() {
        let sref = &straight.trace[half + k];
        assert_eq!(r.move_type, sref.move_type, "{label}: iteration {} selected a different MOVE", half + k);
        assert_eq!(
            r.log_hr.to_bits(), sref.log_hr.to_bits(),
            "{label}: iteration {} scored logHR {} against the straight leg's {} — the resumed leg \
             selected a DIFFERENT candidate",
            half + k, r.log_hr, sref.log_hr
        );
        assert_eq!(r.accepted, sref.accepted, "{label}: iteration {} differed in ACCEPT", half + k);
    }

    // (2) ...and so must the end state.
    assert_eq!(
        end_state(&straight.final_history),
        end_state(&resumed.final_history),
        "{label}: straight-{n} != {half} + resume-{}",
        n - half
    );
    assert!(
        (straight.final_log_sub_untempered - resumed.final_log_sub_untempered).abs() < 1e-12,
        "{label}: logSub {} vs {}",
        straight.final_log_sub_untempered,
        resumed.final_log_sub_untempered
    );

    // ⛔ NON-VACUITY: the tail must be an INFORMATIVE trajectory — the mover must be proposing
    //    genuinely different things, or an all-identical `log_hr` sequence would match trivially.
    //    ⚠ This replaces an end-state-moved floor, which `nni` and `pruneGraft` cannot satisfy.
    let mut hrs: Vec<u64> = resumed.trace.iter().map(|r| r.log_hr.to_bits()).collect();
    hrs.sort_unstable();
    hrs.dedup();
    assert!(
        hrs.len() >= 5,
        "{label}: only {} distinct logHR values in the {}-iteration tail — the mover is not exploring",
        hrs.len(),
        n - half
    );
    assert!(
        resumed.trace.iter().all(|r| r.move_type == resumed.trace[0].move_type),
        "{label}: more than one move type fired — the cell is not isolating a single mover"
    );
}

fn straight_eq_resume(label: &str, n: usize, set: impl Fn(&mut NativeRunConfig) + Copy) {
    straight_eq_resume_on(fixture(), label, n, set)
}

#[test]
fn tree_scale_is_resume_invariant() {
    straight_eq_resume("treeScale", 60, |c| c.w_tree_scale = 1.0);
}

#[test]
fn branch_slide_is_resume_invariant() {
    straight_eq_resume("branchSlide", 60, |c| c.w_branch_slide = 1.0);
}

#[test]
fn align_branch_is_resume_invariant() {
    straight_eq_resume("alignBranch", 40, |c| c.w_align_branch = 1.0);
}

#[test]
fn align_node_is_resume_invariant() {
    straight_eq_resume("alignNode", 40, |c| c.w_align_node = 1.0);
}

#[test]
fn align_subtree_is_resume_invariant() {
    straight_eq_resume("alignSubtree", 40, |c| c.w_align_subtree = 1.0);
}

#[test]
fn prune_graft_is_resume_invariant() {
    straight_eq_resume_on(fixture_ungapped(), "pruneGraft", 40, |c| c.w_prune_graft = 1.0);
}

#[test]
fn nni_is_resume_invariant() {
    straight_eq_resume_on(fixture_ungapped(), "nni", 40, |c| c.w_nni = 1.0);
}

#[test]
fn reattach_mtm_is_resume_invariant() {
    straight_eq_resume("reattachMtm", 40, |c| c.w_reattach_mtm = 1.0);
}

/// **The cells are DISCRIMINATING: the forced movers reach genuinely different end states.**
///
/// ⛔ Without this, eight green cells could all be measuring the same frozen chain.  ⚠ `nni` is
/// permitted to coincide with `pruneGraft` (an NNI IS a short-range SPR), so the floor is on the
/// number of DISTINCT end states rather than on all-pairs distinctness.
#[test]
fn the_per_move_cells_are_not_all_the_same_chain() {
    let d = fixture();
    let (q, pi) = dna();
    let runs: Vec<(&str, String)> = vec![
        ("treeScale", end_state(&run_mcmc_native(&d, &q, &pi, with_only(40, |c| c.w_tree_scale = 1.0)).final_history)),
        ("branchSlide", end_state(&run_mcmc_native(&d, &q, &pi, with_only(40, |c| c.w_branch_slide = 1.0)).final_history)),
        ("alignBranch", end_state(&run_mcmc_native(&d, &q, &pi, with_only(40, |c| c.w_align_branch = 1.0)).final_history)),
        ("alignNode", end_state(&run_mcmc_native(&d, &q, &pi, with_only(40, |c| c.w_align_node = 1.0)).final_history)),
        ("alignSubtree", end_state(&run_mcmc_native(&d, &q, &pi, with_only(40, |c| c.w_align_subtree = 1.0)).final_history)),
        ("pruneGraft", end_state(&run_mcmc_native(&d, &q, &pi, with_only(40, |c| c.w_prune_graft = 1.0)).final_history)),
        ("nni", end_state(&run_mcmc_native(&d, &q, &pi, with_only(40, |c| c.w_nni = 1.0)).final_history)),
        ("reattachMtm", end_state(&run_mcmc_native(&d, &q, &pi, with_only(40, |c| c.w_reattach_mtm = 1.0)).final_history)),
    ];
    let start = end_state(&{
        let out = run_mcmc_native(&d, &q, &pi, with_only(0, |_| {}));
        out.final_history
    });
    for (name, s) in &runs {
        assert_ne!(*s, start, "{name} left the fixture unchanged over 40 iterations — that cell is vacuous");
    }
    let mut distinct: Vec<&String> = runs.iter().map(|(_, s)| s).collect();
    distinct.sort();
    distinct.dedup();
    assert!(
        distinct.len() >= 6,
        "only {} distinct end states across 8 movers — the cells are not exercising different code",
        distinct.len()
    );
}

/// **A resume must restore the ADAPTATION STATE, not just the rng and the history.**
///
/// ⛔⛔ THIS IS THE CELL WITH REAL POWER, and finding that out is the increment's main measurement.
/// ✔ The TS suite's central hazard — an rng-indexed selection over a `Set`'s INSERTION order — is
/// STRUCTURALLY ABSENT in Rust: `Tree` is an `FxHashSet`, whose iteration order is a function of the
/// KEY SET alone, and a resume rebuilds exactly the same key set.  Measured: DELETING the
/// `ordered.sort_unstable()` from `enumerate_attachment_candidates` leaves all nine per-move cells
/// GREEN.  ⇒ those cells pin the property but cannot be made to fail by a hash-order defect; what
/// they would catch is a round trip that LOSES something.
///
/// ★ So this cell exercises a quantity the serialized history genuinely does not carry: the indel
/// slides' per-axis σ and their (proposed, accepted) adaptation WINDOWS.  A resume that forgot them
/// would restart every slide at its initial width — a different proposal distribution, a different
/// chain, and every output still finite.
#[test]
fn a_resume_must_restore_the_indel_slide_adaptation_state() {
    let d = fixture();
    let (q, pi) = dna();
    let sampling = |mut c: NativeRunConfig| {
        c.indel_prior_h = 1.0 / 0.05;
        c.w_indel_kappa = 1.0;
        c.w_indel_rate = 1.0;
        c.w_indel_r = 1.0;
        c.record_trace = true;
        c.thinning = 1;
        c
    };
    let n = 240usize; // past the iteration-99 adaptation boundary, so σ has genuinely moved
    let half = n / 2;

    let straight = run_mcmc_native(&d, &q, &pi, sampling(base_cfg(n)));
    let first = run_mcmc_native(&d, &q, &pi, sampling(base_cfg(half)));

    let mid = HistoryData {
        edges: first.final_history.edges.clone(),
        branch_length: first.final_history.branch_length.clone(),
        seq_len: first.final_history.seq_len.clone(),
        seqs: first.final_history.seqs.clone(),
        pairwise: first
            .final_history
            .pairwise
            .iter()
            .map(|(a, b, p)| PairwiseData { lo: *a, hi: *b, pairs: p.clone() })
            .collect(),
    };
    let mut c2 = sampling(base_cfg(n - half));
    c2.resume_rng_hex =
        Some(MersenneTwister::from_state(&first.final_rng_state.0, first.final_rng_state.1).save_state_hex());
    c2.resume_iter = half;
    // The drifted rates ride on the config (the engine rebuilds `cur_ll` at them)...
    c2.lambda = first.final_indel_rates[0];
    c2.mu = first.final_indel_rates[1];
    c2.r = first.final_indel_rates[2];
    // ...and the ADAPTATION state on its own channel.
    c2.resume_indel_sigma = Some(first.final_indel_sigma);
    c2.resume_indel_window = Some(first.final_indel_window);
    let resumed = run_mcmc_native(&mid, &q, &pi, c2);

    for (k, r) in resumed.trace.iter().enumerate() {
        let sref = &straight.trace[half + k];
        assert_eq!(
            r.log_hr.to_bits(), sref.log_hr.to_bits(),
            "iteration {} scored logHR {} against the straight leg's {}",
            half + k, r.log_hr, sref.log_hr
        );
    }
    for a in 0..3 {
        assert_eq!(
            straight.final_indel_rates[a].to_bits(), resumed.final_indel_rates[a].to_bits(),
            "indel axis {a} ended at {} straight vs {} resumed",
            straight.final_indel_rates[a], resumed.final_indel_rates[a]
        );
    }

    // ⛔ NON-VACUITY, three ways.  (a) The adaptation must actually have FIRED: σ must have moved off
    //    its 0.3 initial value, or "restore σ" is a claim about a constant.  (b) The rates must have
    //    DRIFTED, or the chain is frozen.  (c) The windows must be non-empty.
    let sigma_moved = first.final_indel_sigma.iter().any(|&s| (s - 0.3).abs() > 1e-9);
    assert!(sigma_moved, "σ is still {:?} — the iteration-99 adaptation never fired", first.final_indel_sigma);
    let drifted = (first.final_indel_rates[0] - 0.05).abs() > 1e-9 || (first.final_indel_rates[2] - 0.4).abs() > 1e-9;
    assert!(drifted, "the indel rates never moved off their initial values — the chain is frozen");
    let proposed: u32 = first.final_indel_window.iter().map(|w| w.0).sum();
    assert!(proposed > 0, "no indel slide was ever proposed");
}

/// ★★ **W12-107 — the TWO remaining blocks of `ts/__tests__/priors-extra-state.test.ts`.**
///
/// The census routes that suite here: its transferable half is *"a SAMPLED latent survives the
/// snapshot boundary"*.  Two of its four blocks are already discharged above and by
/// `rust/tests/onhistoryproposed_wire.rs` (`onHistoryProposed` patches survive accept; a term with
/// no hook leaves the state unchanged).  These are the other two.
///
/// ⚠ The row names *"`--sample-indel` **or** `--sample-gtr`"*; the indel axis is covered by
/// `a_resume_must_restore_the_indel_slide_adaptation_state`.  GTR is a materially different channel
/// — a 6-vector, a 4-simplex and TWO independent block-Gibbs adaptation controllers — so it is
/// carried rather than treated as the same assertion twice.
mod extra_state_boundary {
    use super::*;
    use evolmoves::engine::GtrModelWire;

    fn gtr_cfg(n: usize) -> NativeRunConfig {
        let mut c = base_cfg(n);
        c.gtr = Some(GtrModelWire {
            exch: vec![1.0, 2.6, 0.8, 1.3, 0.9, 1.7],
            freq: vec![0.3, 0.2, 0.25, 0.25],
            normalize: true,
            w_freq: 1.0,
            freq_k: 4,
            freq_s: 8.0,
            a_pi: 1.0,
            w_exch: 1.0,
            exch_k: 4,
            a_rho: 1.0,
            b_rho: 1.0,
        });
        c.record_trace = true;
        c.thinning = 1;
        c
    }

    /// **The GTR latent survives the boundary.**  Both block-Gibbs samplers run, the exchangeability
    /// 6-vector and the frequency simplex drift, and a resume carrying `resume_gtr` reproduces the
    /// straight leg's tail bit-for-bit.
    #[test]
    fn a_resume_restores_the_gtr_block_gibbs_state() {
        let d = fixture();
        let (q, pi) = dna();
        let n = 240usize; // past the iteration-99 adaptation boundary
        let half = n / 2;

        let straight = run_mcmc_native(&d, &q, &pi, gtr_cfg(n));
        let first = run_mcmc_native(&d, &q, &pi, gtr_cfg(half));

        let mid = HistoryData {
            edges: first.final_history.edges.clone(),
            branch_length: first.final_history.branch_length.clone(),
            seq_len: first.final_history.seq_len.clone(),
            seqs: first.final_history.seqs.clone(),
            pairwise: first
                .final_history
                .pairwise
                .iter()
                .map(|(a, b, p)| PairwiseData { lo: *a, hi: *b, pairs: p.clone() })
                .collect(),
        };
        let mut c2 = gtr_cfg(n - half);
        c2.resume_rng_hex =
            Some(MersenneTwister::from_state(&first.final_rng_state.0, first.final_rng_state.1).save_state_hex());
        c2.resume_iter = half;
        c2.resume_gtr = first.final_gtr_resume.clone();
        let resumed = run_mcmc_native(&mid, &q, &pi, c2);

        for (k, r) in resumed.trace.iter().enumerate() {
            let sref = &straight.trace[half + k];
            assert_eq!(
                r.log_hr.to_bits(),
                sref.log_hr.to_bits(),
                "iteration {} scored logHR {} against the straight leg's {}",
                half + k,
                r.log_hr,
                sref.log_hr
            );
        }
        let (se, re) = (straight.final_gtr.clone().expect("straight gtr"), resumed.final_gtr.clone().expect("resumed gtr"));
        assert_eq!(
            se.0.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            re.0.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "the exchangeabilities ended elsewhere"
        );
        assert_eq!(
            se.1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            re.1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "the frequencies ended elsewhere"
        );

        // ⛔ NON-VACUITY: the GTR parameters must genuinely have MOVED, or "restore the GTR state"
        // is a claim about the constants the config supplied.
        let g = first.final_gtr.clone().expect("gtr after the first leg");
        let exch_moved = g.0.iter().zip([1.0, 2.6, 0.8, 1.3, 0.9, 1.7]).any(|(a, b)| (a - b).abs() > 1e-9);
        let freq_moved = g.1.iter().zip([0.3, 0.2, 0.25, 0.25]).any(|(a, b)| (a - b).abs() > 1e-9);
        assert!(exch_moved && freq_moved, "the GTR block-Gibbs never moved (exch {exch_moved}, freq {freq_moved})");
    }

    /// ★★ **TS `snapshot without extra field is back-compat (re-walks sampleInitial)` — and it is
    /// ALSO the non-vacuity proof for every "a resume restores X" cell in this file.**
    ///
    /// A resume that OMITS the latent channel must not error: the engine re-seeds that term from its
    /// initial config, exactly as the reference re-walks `sampleInitial` when a snapshot predates the
    /// `extra` field.  ⛔ But it must then produce a DIFFERENT tail — because the adaptation state
    /// really was lost.  Those two halves together are what make the restore channel load-bearing:
    /// without the second, "the resumed leg matches" would be satisfied by an engine that ignored the
    /// channel entirely and happened to re-derive the same σ.
    #[test]
    fn a_resume_that_omits_the_latent_channel_re_seeds_instead_of_failing() {
        let d = fixture();
        let (q, pi) = dna();
        let sampling = |mut c: NativeRunConfig| {
            c.indel_prior_h = 1.0 / 0.05;
            c.w_indel_kappa = 1.0;
            c.w_indel_rate = 1.0;
            c.w_indel_r = 1.0;
            c.record_trace = true;
            c.thinning = 1;
            c
        };
        let n = 240usize;
        let half = n / 2;

        let straight = run_mcmc_native(&d, &q, &pi, sampling(base_cfg(n)));
        let first = run_mcmc_native(&d, &q, &pi, sampling(base_cfg(half)));

        let mid = HistoryData {
            edges: first.final_history.edges.clone(),
            branch_length: first.final_history.branch_length.clone(),
            seq_len: first.final_history.seq_len.clone(),
            seqs: first.final_history.seqs.clone(),
            pairwise: first
                .final_history
                .pairwise
                .iter()
                .map(|(a, b, p)| PairwiseData { lo: *a, hi: *b, pairs: p.clone() })
                .collect(),
        };
        let mut c2 = sampling(base_cfg(n - half));
        c2.resume_rng_hex =
            Some(MersenneTwister::from_state(&first.final_rng_state.0, first.final_rng_state.1).save_state_hex());
        c2.resume_iter = half;
        c2.lambda = first.final_indel_rates[0];
        c2.mu = first.final_indel_rates[1];
        c2.r = first.final_indel_rates[2];
        // ...and DELIBERATELY NOT `resume_indel_sigma` / `resume_indel_window`.
        let reseeded = run_mcmc_native(&mid, &q, &pi, c2);

        // (a) It RUNS — a missing channel is a back-compat case, not an error.
        assert_eq!(reseeded.trace.len(), n - half, "the re-seeded resume did not complete");
        assert!(
            reseeded.trace.iter().any(|r| r.log_hr.is_finite()),
            "the re-seeded resume produced no finite proposal — it did not re-walk the initial seeding"
        );

        // (b) ...and it is a DIFFERENT chain, because the adaptation state really was lost.
        let same = reseeded
            .trace
            .iter()
            .enumerate()
            .all(|(k, r)| r.log_hr.to_bits() == straight.trace[half + k].log_hr.to_bits());
        assert!(
            !same,
            "dropping the σ channel changed NOTHING — the restore path is inert, so every \
             'a resume restores X' cell in this file is vacuous"
        );
    }
}
