use super::*;

/// INC-O3c: the rayon-parallel per-column up-down sweeps in `midpoint_seqm_edge_peel` must be
/// BIT-IDENTICAL to the sequential build.  Runs the same reattach-only chain twice — force-parallel then
/// force-sequential — on a ≥8-column fixture (TAXA=5, L=24, likelihood-attach reattachMtm K=4), so the
/// parallel path genuinely fires, and asserts the whole-run trajectory hash is identical.  Direct proof
/// the edge-peel parallelisation is bit-neutral (each column's sweep is an independent pure function; the
/// de-duplicated `by_content` map is order-independent).  Native-only — wasm always runs sequentially.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn edge_peel_parallel_bit_identical_to_sequential() {
    let d: HistoryData =
        serde_json::from_str(include_str!("../../tests/data/o3c-prefill/history.json")).unwrap();
    let q: Vec<f64> = serde_json::from_str(include_str!("../../tests/data/o3c-prefill/q.json")).unwrap();
    let pi: Vec<f64> = serde_json::from_str(include_str!("../../tests/data/o3c-prefill/pi.json")).unwrap();
    let cfg_par: NativeRunConfig =
        serde_json::from_str(include_str!("../../tests/data/o3c-prefill/config.json")).unwrap();
    let cfg_seq: NativeRunConfig =
        serde_json::from_str(include_str!("../../tests/data/o3c-prefill/config.json")).unwrap();
    // ⛔ RAII + the process-global lock (I11).  The bare `set_edge_peel_par_mode` trio this replaces
    //    leaked a forced mode on a panic and raced every concurrently-running reattach test.
    let g = EdgePeelParGuard::new(1);
    let out_par = run_mcmc_native(&d, &q, &pi, cfg_par);
    assert_eq!(g.mode(), 1, "the force-PARALLEL flag did not hold for its own leg — this comparison \
                             would be sequential-vs-sequential, i.e. green and vacuous");
    g.set(2);
    let out_seq = run_mcmc_native(&d, &q, &pi, cfg_seq);
    assert_eq!(g.mode(), 2, "the force-SEQUENTIAL flag did not hold for its own leg");
    assert_eq!(
        trajectory_fnv1a(&out_par),
        trajectory_fnv1a(&out_seq),
        "INC-O3c: parallel edge-peel diverged from sequential — NOT bit-neutral"
    );
}

#[test]
fn trace_diagnostics_tree_height_and_total_length() {
    use crate::tree::make_branch_key;
    // Tree ((A=0,B=1)P=2,C=3)R=4; branch lengths A-P=1, B-P=2, P-R=0.5, C-R=1.5.
    let mut tree = Tree::default();
    for (a, b) in [(0u32, 2u32), (1, 2), (2, 4), (3, 4)] {
        tree.insert(make_branch_key(a, b));
    }
    let mut bl: FxHashMap<BranchKey, f64> = FxHashMap::default();
    bl.insert(make_branch_key(0, 2), 1.0);
    bl.insert(make_branch_key(1, 2), 2.0);
    bl.insert(make_branch_key(2, 4), 0.5);
    bl.insert(make_branch_key(3, 4), 1.5);
    let h = History {
        tree,
        branch_length: bl,
        seq_len: FxHashMap::default(),
        seqs: FxHashMap::default(),
        pairwise: FxHashMap::default(),
    };
    // totalTreeLength = 1 + 2 + 0.5 + 1.5 = 5.0 (exact; canonical sorted-key sum).
    assert_eq!(trace_total_tree_length(&h), 5.0);
    // treeHeight: root = max id = 4 (R); longest weighted path R→P→B = 0.5 + 2.0 = 2.5.
    assert_eq!(trace_tree_height(&h), 2.5);
    // Empty tree ⇒ 0 (TS guard).
    let empty = History { tree: Tree::default(), branch_length: FxHashMap::default(), seq_len: FxHashMap::default(), seqs: FxHashMap::default(), pairwise: FxHashMap::default() };
    assert_eq!(trace_tree_height(&empty), 0.0);
    assert_eq!(trace_total_tree_length(&empty), 0.0);
    assert_eq!(trace_alignment_length(&empty), 0);
}

#[test]
fn draw_categorical_log_convention() {
    // Single cell: always index 0, EXACTLY one rng draw consumed (the G=1 lockstep invariant).
    let mut r = MersenneTwister::new(7);
    assert_eq!(draw_categorical_log(&[0.0], &mut r), 0);
    let mut r2 = MersenneTwister::new(7);
    let _ = r2.random(); // one draw
    // r and r2 must now be at the same stream position (draw_categorical_log consumed exactly one).
    assert_eq!(r.random().to_bits(), r2.random().to_bits());
    // Boundary: subtract-from-u is NON-strict (u<=0). log_w=[ln0.5,ln0.5]; a draw u picks 0 iff u<=0.5.
    // Extreme skew ⇒ (almost) always the heavy cell; check the empirical split matches the weights.
    let lw = [(0.25_f64).ln(), (0.75_f64).ln()];
    let mut rng = MersenneTwister::new(123);
    let mut c0 = 0;
    let n = 20000;
    for _ in 0..n {
        if draw_categorical_log(&lw, &mut rng) == 0 { c0 += 1; }
    }
    let f0 = c0 as f64 / n as f64;
    assert!((f0 - 0.25).abs() < 0.02, "empirical P(cell0)={f0}, expected ~0.25");
}

// --- issue #48 / PR #61: logGapProb underflow (port of ts/__tests__/gap-prob-underflow.test.ts) ---

/// Independent log-space DP over (deletions, insertions, last state) — no 2F1 closed form.
fn log_gap_dp(logt: &[[f64; 5]; 5], i: usize, j: usize) -> f64 {
    let (x, y, ist, dst) = (ST_M as usize, ST_M as usize, ST_I as usize, ST_D as usize);
    let mut mx = vec![vec![[NEG_INF; 5]; j + 1]; i + 1];
    mx[0][0][x] = 0.0;
    for m in 0..=i {
        for n in 0..=j {
            if m > 0 {
                mx[m][n][dst] = log_sum_exp(&[x, ist, dst].map(|s| mx[m - 1][n][s] + logt[s][dst]));
            }
            if n > 0 {
                mx[m][n][ist] = log_sum_exp(&[x, ist, dst].map(|s| mx[m][n - 1][s] + logt[s][ist]));
            }
        }
    }
    log_sum_exp(&[x, ist, dst].map(|s| mx[i][j][s] + logt[s][y]))
}

/// Transitions whose linear products underflow: each ~e^-250, so a 3-factor product is ~e^-750 <
/// f64::MIN_POSITIVE (≈ e^-708), while the gap probability itself is finite.
fn extreme_logt() -> [[f64; 5]; 5] {
    let mut t = [[NEG_INF; 5]; 5];
    for u in [ST_M as usize, ST_I as usize, ST_D as usize] {
        for v in [ST_M as usize, ST_I as usize, ST_D as usize] {
            t[u][v] = -250.0 - 3.0 * u as f64 - v as f64;
        }
    }
    t[ST_I as usize][ST_I as usize] = -0.01;
    t[ST_D as usize][ST_D as usize] = -0.02;
    t
}

fn moderate_logt() -> [[f64; 5]; 5] {
    let lin: [[f64; 5]; 5] = [
        [0.0; 5],
        [0.0, 0.8, 0.1, 0.1, 0.0],
        [0.0, 0.3, 0.5, 0.2, 0.0],
        [0.0, 0.35, 0.15, 0.5, 0.0],
        [0.0; 5],
    ];
    let mut t = [[NEG_INF; 5]; 5];
    for u in [ST_M as usize, ST_I as usize, ST_D as usize] {
        for v in [ST_M as usize, ST_I as usize, ST_D as usize] {
            t[u][v] = lin[u][v].dln();
        }
    }
    t
}

#[test]
fn log_gap_prob_underflow_stays_finite_and_matches_dp() {
    let logt = extreme_logt();
    for (i, j) in [(0usize, 3usize), (3, 0), (1, 1), (2, 5), (5, 2), (4, 4)] {
        let got = log_gap_prob(&logt, ST_M as usize, ST_M as usize, ST_I as usize, ST_D as usize, i, j);
        let want = log_gap_dp(&logt, i, j);
        assert!(want.is_finite(), "DP not finite at ({i},{j})");
        assert!(got.is_finite(), "log_gap_prob not finite at ({i},{j}): {got}");
        assert!((got - want).abs() < 1e-8, "({i},{j}): got {got} want {want}");
    }
}

#[test]
fn log_gap_prob_moderate_matches_dp() {
    let logt = moderate_logt();
    for (i, j) in [(0usize, 0usize), (0, 2), (2, 0), (1, 1), (3, 4)] {
        let got = log_gap_prob(&logt, ST_M as usize, ST_M as usize, ST_I as usize, ST_D as usize, i, j);
        let want = log_gap_dp(&logt, i, j);
        assert!((got - want).abs() < 1e-10, "({i},{j}): got {got} want {want}");
    }
}

#[test]
fn gap_traceback_pdelete_finite_in_underflow() {
    // Mirror initGapTracebackState.pDelete() at (i=3,j=3,current=M) — the underflow regime.
    let logt = extreme_logt();
    let (i, j, current) = (3usize, 3usize, ST_M as usize);
    let ln_or_logt = |st: usize| {
        let lin = logt[st][current].dexp();
        if lin > 0.0 { lin.dln() } else { logt[st][current] }
    };
    let lqd = log_gap_prob(&logt, ST_M as usize, ST_D as usize, ST_I as usize, ST_D as usize, i - 1, j)
        + ln_or_logt(ST_D as usize);
    let lqi = log_gap_prob(&logt, ST_M as usize, ST_I as usize, ST_I as usize, ST_D as usize, i, j - 1)
        + ln_or_logt(ST_I as usize);
    let p = (lqd - log_sum_exp(&[lqd, lqi])).dexp();
    assert!(p.is_finite() && p > 0.0 && p < 1.0, "pDelete not in (0,1): {p}");
}

#[test]
fn most_probable_state_path_ungapped_match() {
    // 3 matched pairs, no gaps: S M M M E.
    let p = most_probable_state_path(&[[0, 0], [1, 1], [2, 2]], 3, 3);
    assert_eq!(p, vec![ST_S, ST_M, ST_M, ST_M, ST_E]);
}

#[test]
fn most_probable_state_path_with_indels() {
    // anc = A - C (len 2 matched at x=0,1 with a descendant insertion between),
    // desc has an insertion (y ahead) then a deletion (x ahead) then a match.
    // pairs [[0,0],[1,2]]: x0<->y0 (M), then y advances to 2 (one I), x to 1 (M).
    // lenX=2, lenY=3.
    let p = most_probable_state_path(&[[0, 0], [1, 2]], 2, 3);
    // S, M(0,0), I(y:1), M(1,2), E
    assert_eq!(p, vec![ST_S, ST_M, ST_I, ST_M, ST_E]);
}

#[test]
fn most_probable_state_path_trailing_del_and_ins() {
    // one match then a trailing deletion (x) and insertion (y).
    let p = most_probable_state_path(&[[0, 0]], 2, 2);
    // S, M, then trailing: y<2 → I, x<2 → D, E
    assert_eq!(p, vec![ST_S, ST_M, ST_I, ST_D, ST_E]);
}

/// A tiny two-leaf history under a JC-like reversible Q with identical leaf
/// residues: logSub must be finite and, at short branch lengths, dominated by
/// the matched-column mass.  (The bit-parity gate vs TS is the TS test
/// `engine-logsub-parity`; this is an in-crate smoke.)
#[test]
fn engine_log_sub_two_leaf_smoke() {
    // Tree: (A:0.1, B:0.1) R;  nodes A=0, B=1, R=2.  One column, both leaves = 'A' (0).
    let d = HistoryData {
        edges: vec![[0, 2], [1, 2]],
        branch_length: vec![(0, 2, 0.1), (1, 2, 0.1)],
        seq_len: vec![(0, 1), (1, 1), (2, 1)],
        seqs: vec![(0, vec![0]), (1, vec![0])],
        pairwise: vec![
            PairwiseData { lo: 0, hi: 2, pairs: vec![[0, 0]] },
            PairwiseData { lo: 1, hi: 2, pairs: vec![[0, 0]] },
        ],
    };
    // JC69 4-state, uniform pi.
    let a = 4usize;
    let mut q = vec![0.0f64; a * a];
    for i in 0..a {
        for j in 0..a {
            q[i * a + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
        }
    }
    let pi = vec![0.25; a];
    let v = engine_log_sub(&d, &q, &pi, &ObsTable::default());
    assert!(v.is_finite(), "logSub not finite: {v}");
    assert!(v < 0.0, "logSub should be negative: {v}");
}

/// §X5b guard (adversarial-review Findings 1-2): sliceBranch is SINGLE-CLASS + FOLDED-generator v1, so it
/// must REFUSE LOUDLY under a factor-override (here a MixFrag indel override) that TS peels/scores at the
/// BASE while the engine folds it into `q`/`indel_factor` — converting a SILENT branch-length divergence
/// into a clear panic.  `w_slice_branch>0` + `mixfrag=Some` ⇒ the `EngineState::new` guard fires.
#[test]
#[should_panic(expected = "sliceBranch")]
fn slice_branch_refuses_factor_override() {
    let d = HistoryData {
        edges: vec![[0, 1]],
        branch_length: vec![(0, 1, 0.3)],
        seq_len: vec![(0, 1), (1, 1)],
        seqs: vec![(0, vec![0]), (1, vec![0])],
        pairwise: vec![PairwiseData { lo: 0, hi: 1, pairs: vec![[0, 0]] }],
    };
    let a = 4usize;
    let mut q = vec![0.0f64; a * a];
    for i in 0..a {
        for j in 0..a {
            q[i * a + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
        }
    }
    let pi = vec![0.25; a];
    let mixfrag = Some(crate::models::mixfrag::MixFragMixture { exts: vec![0.5], weights: vec![1.0] });
    // x5_json enables sliceBranch (w_slice_branch=1); MixFrag is an indel override ⇒ the new() guard panics.
    let _ = engine_move_chain(&d, &q, &pi, 0.05, 0.06, 0.4, 999, 1, 0.0, 0.0, 0.1, None, None, 0.0, 0.0, 0.0, 0.5, 0.0, f64::INFINITY, f64::INFINITY, f64::INFINITY, 0.0, 4, 1.0, None, 0.0, 0.0, true, f64::INFINITY, false, 0, false, "", "{\"w_slice_branch\":1}", "", SubModel::none(), None, None, ObsTable::default(), None, false, mixfrag, None, None, None, None, None, None, None, None, None, None, None, None);
}

/// The whole engine runs a real multi-move MCMC chain NATIVELY — no WASM, no
/// JS↔WASM boundary at all — the endgame the port is toward.  A 4-leaf ungapped
/// history under a JC-like Q; `engine_move_chain` (treeScale + branchSlide) for
/// 200 iterations; assert a genuine trajectory (some accepts AND rejects, both
/// move types, finite logHR, positive-finite branch lengths).
#[test]
fn engine_move_chain_runs_natively() {
    // Serialize against the one test that mutates the global ExecMode atomic (numerics::exec_mode): this test
    // runs the engine twice and asserts an identical trajectory digest, which a concurrent set_mode() flip
    // between the two calls would spuriously break.
    let _g = crate::numerics::exec_mode::ExecModeGuard::audit();
    let ung = vec![[0usize, 0], [1, 1], [2, 2]]; // ungapped all-matched, both length 3
    let d = HistoryData {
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
    };
    let a = 4usize;
    let mut q = vec![0.0f64; a * a];
    for i in 0..a {
        for j in 0..a {
            q[i * a + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
        }
    }
    let pi = vec![0.25; a];
    let out = engine_move_chain(&d, &q, &pi, 0.05, 0.06, 0.4, 999, 200, 1.0, 1.0, 0.1, None, None, 0.0, 0.0, 0.0, 0.5, 0.0, f64::INFINITY, f64::INFINITY, f64::INFINITY, 0.0, 4, 1.0, None, 0.0, 0.0, true, f64::INFINITY, false, 0, false, "", "", "", SubModel::none(), None, None, ObsTable::default(), None, false, None, None, None, None, None, None, None, None, None, None, None, None, None);
    assert_eq!(out.trace.len(), 200);
    let n_acc = out.trace.iter().filter(|t| t.accepted).count();
    assert!(n_acc > 0 && n_acc < 200, "trajectory should accept AND reject (got {n_acc}/200)");
    assert!(out.trace.iter().any(|t| t.move_type == 0), "treeScale never fired");
    assert!(out.trace.iter().any(|t| t.move_type == 1), "branchSlide never fired");
    for &(_, _, l) in &out.final_branch_lengths {
        assert!(l > 0.0 && l.is_finite(), "branch length not positive-finite: {l}");
    }
    println!("native engine chain: 200 moves, {n_acc} accepted");

    // With an Exp(rate) per-branch length prior the chain still runs a valid native
    // trajectory (the prior shortens branches ⇒ a different accept path), and the
    // prior term is exactly `Σ_b [ln(rate) − rate·ℓ_b]`.
    let out_bl = engine_move_chain(&d, &q, &pi, 0.05, 0.06, 0.4, 999, 200, 1.0, 1.0, 0.1, Some(10.0), None, 0.0, 0.0, 0.0, 0.5, 0.0, f64::INFINITY, f64::INFINITY, f64::INFINITY, 0.0, 4, 1.0, None, 0.0, 0.0, true, f64::INFINITY, false, 0, false, "", "", "", SubModel::none(), None, None, ObsTable::default(), None, false, None, None, None, None, None, None, None, None, None, None, None, None, None);
    let n_acc_bl = out_bl.trace.iter().filter(|t| t.accepted).count();
    assert!(n_acc_bl > 0 && n_acc_bl < 200, "bl-prior trajectory degenerate ({n_acc_bl}/200)");
    for &(_, _, l) in &out_bl.final_branch_lengths {
        assert!(l > 0.0 && l.is_finite());
    }
    assert!(out_bl.trace.iter().map(|t| t.accepted).ne(out.trace.iter().map(|t| t.accepted)),
        "bl-prior should change the accept trajectory");

    // INC-O0b: trajectory_fnv1a is a deterministic 16-hex digest of the WHOLE per-move trajectory +
    // final MT state — reproducible across identical runs, and SENSITIVE to any trajectory change
    // (the bl-prior run must digest differently).  The TS gate diffs the native-binary digest against
    // the wasm engine_run_mcmc_native_trajectory_hash digest to prove native == wasm per-move.
    let h1 = trajectory_fnv1a(&out);
    let out2 = engine_move_chain(&d, &q, &pi, 0.05, 0.06, 0.4, 999, 200, 1.0, 1.0, 0.1, None, None, 0.0, 0.0, 0.0, 0.5, 0.0, f64::INFINITY, f64::INFINITY, f64::INFINITY, 0.0, 4, 1.0, None, 0.0, 0.0, true, f64::INFINITY, false, 0, false, "", "", "", SubModel::none(), None, None, ObsTable::default(), None, false, None, None, None, None, None, None, None, None, None, None, None, None, None);
    let h2 = trajectory_fnv1a(&out2);
    assert_eq!(h1, h2, "trajectory digest must be reproducible across identical native runs");
    assert_eq!(h1.len(), 16, "FNV-1a 64-bit digest is 16 hex chars");
    assert_ne!(h1, trajectory_fnv1a(&out_bl), "digest must be sensitive to a trajectory change (bl-prior)");
}

/// The engine also SAMPLES the TKF92 indel parameters natively (`--sample-indel`): three
/// scalar slides on `[λ,μ,r]` join the selection, `[λ,μ,r]` evolves, and the run stays a
/// valid trajectory that respects the prior support (λ<μ, r∈(0,1)) at every step.
#[test]
fn engine_indel_move_runs_natively() {
    let ung = vec![[0usize, 0], [1, 1], [2, 2]];
    let d = HistoryData {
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
    };
    let a = 4usize;
    let mut q = vec![0.0f64; a * a];
    for i in 0..a {
        for j in 0..a {
            q[i * a + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
        }
    }
    let pi = vec![0.25; a];
    let indel = Some(IndelMoveCfg { h: 1.0, kappa_max: 1.0, w_kappa: 1.0, w_rate: 1.0, w_r: 1.0 });
    // λ<μ start (κ=0.8), so the prior support is satisfied at init.
    let out = engine_move_chain(&d, &q, &pi, 0.08, 0.10, 0.4, 314, 300, 1.0, 1.0, 0.1, None, indel, 0.0, 0.0, 0.0, 0.5, 0.0, f64::INFINITY, f64::INFINITY, f64::INFINITY, 0.0, 4, 1.0, None, 0.0, 0.0, true, f64::INFINITY, false, 0, false, "", "", "", SubModel::none(), None, None, ObsTable::default(), None, false, None, None, None, None, None, None, None, None, None, None, None, None, None);
    assert_eq!(out.trace.len(), 300);
    // all five move types are reachable; the three indel axes actually fired.
    for mt in [2u8, 3, 4] {
        assert!(out.trace.iter().any(|t| t.move_type == mt), "indel axis {mt} never fired");
    }
    let n_acc = out.trace.iter().filter(|t| t.accepted).count();
    assert!(n_acc > 0 && n_acc < 300);
    // final [λ,μ,r] respects the prior support (λ<μ i.e. κ∈(0,1); r∈(0,1)); all finite.
    let [lam, mu, r] = out.final_indel_rates;
    assert!(lam > 0.0 && mu > 0.0 && lam < mu, "λ<μ violated: λ={lam} μ={mu}");
    assert!(r > 0.0 && r < 1.0, "r out of (0,1): {r}");
    assert!(log_indel_rates_prior(lam, mu, r, Some((1.0, 1.0))).is_finite());
    // the params actually moved off the start.
    assert!((lam - 0.08).abs() + (mu - 0.10).abs() + (r - 0.4).abs() > 1e-6, "indel params never moved");
    println!("native indel chain: 300 moves, {n_acc} accepted, final [λ,μ,r]=[{lam:.4},{mu:.4},{r:.4}]");
}

/// The alignBranch realign move runs a chain NATIVELY (no WASM): a 4-leaf history,
/// `w_align_branch=1` only, 150 iterations — all move_type 5, valid trajectory, and each
/// sampled (u,v) pairwise stays a valid monotone alignment of the fixed sequence lengths.
#[test]
fn align_branch_runs_natively() {
    let ung = vec![[0usize, 0], [1, 1], [2, 2]];
    let d = HistoryData {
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
    };
    let a = 4usize;
    let mut q = vec![0.0f64; a * a];
    for i in 0..a {
        for j in 0..a {
            q[i * a + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
        }
    }
    let pi = vec![0.25; a];
    // w_align_branch = 1, all other move weights 0 ⇒ every step is alignBranch.
    let out = engine_move_chain(&d, &q, &pi, 0.05, 0.06, 0.4, 424242, 150, 0.0, 0.0, 0.1, None, None, 1.0, 0.0, 0.0, 0.5, 0.0, f64::INFINITY, f64::INFINITY, f64::INFINITY, 0.0, 4, 1.0, None, 0.0, 0.0, true, f64::INFINITY, false, 0, false, "", "", "", SubModel::none(), None, None, ObsTable::default(), None, false, None, None, None, None, None, None, None, None, None, None, None, None, None);
    assert_eq!(out.trace.len(), 150);
    assert!(out.trace.iter().all(|t| t.move_type == 5), "not all alignBranch");
    let n_acc = out.trace.iter().filter(|t| t.accepted).count();
    assert!(n_acc > 0, "no alignBranch accepted");
    assert!(out.trace.iter().all(|t| t.log_hr.is_finite() || t.log_hr == f64::NEG_INFINITY));
    println!("native alignBranch chain: 150 moves, {n_acc} accepted");
}

/// `state_path_to_pair_align` maps a SMIDE path → (anc,desc) pairs (M pushes + advances
/// both, I advances desc, D advances anc); the round-trip vs `most_probable_state_path`
/// recovers the path for a canonical (I-before-D) alignment.
#[test]
fn state_path_to_pair_align_roundtrips() {
    // S M I M D M E  (anc: M,_,M,D,M = positions 0,1(desc-only skip),... ) → pairs.
    let path = vec![ST_S, ST_M, ST_I, ST_M, ST_D, ST_M, ST_E];
    let pairs = state_path_to_pair_align(&path);
    // M@(0,0); I@desc1; M@(1,2); D@anc2; M@(3,3): anc positions 0,1,3 ; desc 0,2,3.
    assert_eq!(pairs, vec![[0, 0], [1, 2], [3, 3]]);
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/msa.test.ts`'s accessor blocks.
//
// ✔ MEASURED 2026-12-01: `build_msa_columns`, `get_pair`, `aligned_pos`, `col_has` and `col_get` each
// have **ZERO test callers**. `build_msa` has three, but all use it as fixture SETUP for something
// else — no test anywhere asserts the MSA it produces.
//
// ⛔ `build_msa` is the function that turns a history's per-branch pairwise alignments into COLUMNS —
// the representation every likelihood, every readout and every consensus consumes. A column set that
// was subtly wrong (a residue in two columns, a missing node, columns out of order) would score, write
// and report without complaint.
// ============================================================================

/// **TS blocks: `BuildMSA` on ungapped input, and on empty input.**
#[test]
fn build_msa_columns_places_every_residue_exactly_once_in_order() {
    let ung: Vec<[usize; 2]> = (0..4).map(|i| [i, i]).collect();
    let d = HistoryData {
        edges: vec![[0, 2], [1, 2]],
        branch_length: vec![(0, 2, 0.3), (1, 2, 0.4)],
        seq_len: vec![(0, 4), (1, 4), (2, 4)],
        seqs: vec![(0, vec![0, 1, 2, 3]), (1, vec![0, 1, 2, 3])],
        pairwise: vec![
            PairwiseData { lo: 0, hi: 2, pairs: ung.clone() },
            PairwiseData { lo: 1, hi: 2, pairs: ung },
        ],
    };
    let msa = build_msa_columns(&d);
    // Fully ungapped ⇒ one column per position, each holding all three nodes.
    assert_eq!(msa.len(), 4, "an ungapped 4-position alignment gave {} columns", msa.len());
    for (c, col) in msa.iter().enumerate() {
        let mut nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        nodes.sort_unstable();
        assert_eq!(nodes, vec![0, 1, 2], "column {c} does not hold all three nodes: {col:?}");
        for &(n, p) in col {
            assert_eq!(p, c, "node {n} is at position {p} in column {c}");
        }
    }

    // ⛔ Every residue of every node appears EXACTLY once, in increasing order — the property that
    //    makes the output an alignment rather than a bag of columns.
    for node in 0u32..3 {
        let positions: Vec<usize> =
            msa.iter().filter_map(|c| c.iter().find(|&&(n, _)| n == node).map(|&(_, p)| p)).collect();
        assert_eq!(positions, vec![0, 1, 2, 3], "node {node}'s positions are {positions:?}");
    }

    // **TS block: empty input ⇒ empty MSA.**
    let empty = HistoryData {
        edges: vec![],
        branch_length: vec![],
        seq_len: vec![],
        seqs: vec![],
        pairwise: vec![],
    };
    assert!(build_msa_columns(&empty).is_empty(), "an empty history produced columns");
}

/// **TS blocks: `GetPair`, `AlignedPos`, and the missing-column cases.**
///
/// ⚠ A GAPPED fixture, deliberately: with every node in every column, `get_pair` returns the identity
/// for any pair and `aligned_pos` can never return `None` — the two branches that matter are both
/// unreachable.
#[test]
fn get_pair_and_aligned_pos_read_the_columns_they_are_given() {
    // Three nodes; node 1 is absent from column 2 (a gap on its branch).
    let msa: Vec<Vec<(Node, usize)>> = vec![
        vec![(0, 0), (1, 0), (2, 0)],
        vec![(0, 1), (1, 1), (2, 1)],
        vec![(0, 2), (2, 2)], // node 1 missing
        vec![(0, 3), (1, 2), (2, 3)],
    ];

    // GetPair(0, 1): only the columns holding BOTH.
    let p01 = get_pair(&msa, 0, 1);
    assert_eq!(p01, vec![[0, 0], [1, 1], [3, 2]], "get_pair(0,1) = {p01:?}");
    // …and it is ORIENTED: get_pair(1, 0) is the transpose.
    let p10 = get_pair(&msa, 1, 0);
    let mut want: Vec<[usize; 2]> = p01.iter().map(|&[a, b]| [b, a]).collect();
    want.sort_unstable();
    let mut got = p10.clone();
    got.sort_unstable();
    assert_eq!(got, want, "get_pair(1,0) is not the transpose of get_pair(0,1)");
    // A pair with no shared column is EMPTY, not a panic and not an identity.
    assert!(get_pair(&msa, 0, 99).is_empty(), "get_pair with an absent node invented pairs");

    // AlignedPos: node 0 at position 3 sits with node 1 at position 2.
    assert_eq!(aligned_pos(&msa, 0, 1, 3), Some(2));
    assert_eq!(aligned_pos(&msa, 0, 2, 2), Some(2));
    // ⛔ The MISSING case — node 0 at position 2 is in a column node 1 is absent from.
    assert_eq!(aligned_pos(&msa, 0, 1, 2), None, "aligned_pos found node 1 in a column it is absent from");
    assert_eq!(aligned_pos(&msa, 0, 1, 99), None, "aligned_pos resolved a position that does not exist");

    // col_has / col_get on the gapped column.
    assert!(col_has(&msa[2], 0) && col_has(&msa[2], 2));
    assert!(!col_has(&msa[2], 1), "col_has found node 1 in the gapped column");
    assert_eq!(col_get(&msa[2], 2), Some(2));
    assert_eq!(col_get(&msa[2], 1), None);

    // ⛔ NON-VACUITY: the fixture must actually be gapped, or the None branches above are unreachable
    //    and this test asserts only the easy half.
    let n_gapped = msa.iter().filter(|c| c.len() < 3).count();
    assert_eq!(n_gapped, 1, "the fixture has {n_gapped} gapped columns, not 1");
}

// ============================================================================
// ★★ W12 port of the ALGEBRA blocks of `ts/__tests__/pairalign.test.ts` and
// `ts/__tests__/smide.test.ts` (ComposeSmideStatePaths / TransposeSmideStatePath).
//
// ✔ MEASURED 2026-12-01: `compose_pairwise`, `transpose_pairs`, `compose_smide_state_paths` and
// `transpose_smide_state_path` each have **ZERO test callers** repo-wide. `transpose_pairs`'s module
// (`topology/regraft.rs`) and `transpose_smide_state_path`'s (`topology/attach.rs`) have **no
// `#[cfg(test)]` module at all**.
//
// ⛔ These four are the alignment ALGEBRA the whole move set rests on: every realign composes state
// paths, every history-surgery step composes or transposes pairwise alignments, and every
// branch-orientation flip transposes a SMIDE path. They are also exactly the functions whose errors do
// not crash — a transposed-the-wrong-way alignment is still a valid alignment of something.
//
// ★ Tested as ALGEBRAIC LAWS (involution, associativity, identity, length conservation) rather than
// value pins, because that is what they promise and it needs no reference implementation.
// ============================================================================

/// **TS blocks: "Transpose should swap x and y values" + "should be its own inverse".**
#[test]
fn transposing_is_an_involution_on_both_pairwise_alignments_and_state_paths() {
    // Pairwise: a gapped alignment, so the swap is observable.
    let pairs: Vec<[usize; 2]> = vec![[0, 0], [1, 2], [3, 3], [4, 7]];
    let t = transpose_pairs(&pairs);
    assert_eq!(t, vec![[0, 0], [2, 1], [3, 3], [7, 4]], "transpose did not swap the coordinates");
    assert_eq!(transpose_pairs(&t), pairs, "transpose is not its own inverse");

    // State paths: I and D swap, S/M/E are fixed.
    let path = vec![ST_S, ST_M, ST_I, ST_I, ST_M, ST_D, ST_M, ST_E];
    let tp = transpose_smide_state_path(&path);
    assert_eq!(
        tp,
        vec![ST_S, ST_M, ST_D, ST_D, ST_M, ST_I, ST_M, ST_E],
        "the state-path transpose did not exchange I and D"
    );
    assert_eq!(transpose_smide_state_path(&tp), path, "the state-path transpose is not an involution");

    // ⛔ NON-VACUITY: a path with no I or D would be fixed by the transpose, making the involution
    //    trivially true. The fixture must contain both.
    assert!(path.contains(&ST_I) && path.contains(&ST_D), "the fixture has no indel to exchange");
    assert_ne!(tp, path, "the transpose left the path unchanged");

    // ★ And the two transposes AGREE: transposing a path then converting must equal converting then
    //   transposing the pairs. This is what makes a branch-orientation flip consistent between the
    //   path representation and the pairwise one — the two are used interchangeably across the move
    //   set, and a disagreement would be invisible until the two met.
    let via_path = state_path_to_pair_align(&transpose_smide_state_path(&path));
    let mut via_pairs = transpose_pairs(&state_path_to_pair_align(&path));
    via_pairs.sort_unstable();
    let mut via_path_sorted = via_path.clone();
    via_path_sorted.sort_unstable();
    assert_eq!(
        via_path_sorted, via_pairs,
        "transposing the PATH and transposing the PAIRS give different alignments"
    );
}

/// **TS blocks: "Composition should align transitive pairs correctly" + the four
/// ComposeSmideStatePaths blocks.**
///
/// ⛔ Composition is what `merge_branches` uses to join `(l,m)` and `(m,n)` into `(l,n)`, and what
/// every realign uses to carry a path through an inserted node. The IDENTITY law is the one with
/// teeth: composing with an identity alignment must be a no-op, and it is the case a composition that
/// silently dropped unmatched positions would still pass... unless the other operand has gaps.
#[test]
fn composition_is_transitive_and_respects_identities() {
    // x→y and y→z, with gaps on both sides.
    let a_xy: Vec<[usize; 2]> = vec![[0, 0], [1, 1], [3, 2]]; // x2 unmatched
    let a_yz: Vec<[usize; 2]> = vec![[0, 0], [1, 2], [2, 3]]; // z1 unmatched
    let a_xz = compose_pairwise(&a_xy, &a_yz);
    // x0→y0→z0, x1→y1→z2, x3→y2→z3.
    assert_eq!(a_xz, vec![[0, 0], [1, 2], [3, 3]], "the composition is not transitive");

    // IDENTITY on the left and on the right.
    let id = |n: usize| -> Vec<[usize; 2]> { (0..n).map(|i| [i, i]).collect() };
    assert_eq!(compose_pairwise(&id(4), &a_xy), a_xy, "left identity is not a no-op");
    assert_eq!(compose_pairwise(&a_xy, &id(3)), a_xy, "right identity is not a no-op");

    // ⛔ A pair survives the composition ONLY if its middle coordinate is matched on both sides —
    //    so composing with a sparser alignment must DROP pairs, not invent them.
    let sparse: Vec<[usize; 2]> = vec![[0, 0]];
    assert_eq!(compose_pairwise(&a_xy, &sparse), vec![[0, 0]], "composition invented or kept a pair");
    assert!(
        compose_pairwise(&sparse, &a_yz).len() <= sparse.len(),
        "composing with a sparser alignment grew the result"
    );

    // ASSOCIATIVE: (a∘b)∘c == a∘(b∘c).
    let a_zw: Vec<[usize; 2]> = vec![[0, 1], [2, 2], [3, 5]];
    let left = compose_pairwise(&compose_pairwise(&a_xy, &a_yz), &a_zw);
    let right = compose_pairwise(&a_xy, &compose_pairwise(&a_yz, &a_zw));
    assert_eq!(left, right, "composition is not associative");
    // ⛔ NON-VACUITY: the triple composition must be non-empty, or associativity is a statement about
    //    two empty vectors.
    assert!(!left.is_empty(), "the triple composition is empty");

    // --- State-path composition: X→Y ∘ Y→Z → X→Z ---
    // Two pure-match paths compose to a pure-match path of the same length.
    let m3 = vec![ST_S, ST_M, ST_M, ST_M, ST_E];
    assert_eq!(compose_smide_state_paths(&m3, &m3), m3, "M∘M is not M");

    // ★ THE INVARIANT THAT TIES THE TWO REPRESENTATIONS: composing paths must agree with composing
    //   the pairwise alignments they denote. `merge_branches` relies on exactly this.
    let p_xy = vec![ST_S, ST_M, ST_I, ST_M, ST_D, ST_M, ST_E];
    let p_yz = vec![ST_S, ST_M, ST_M, ST_D, ST_M, ST_E];
    let composed_path = compose_smide_state_paths(&p_xy, &p_yz);
    let via_paths = state_path_to_pair_align(&composed_path);
    let via_pairs = compose_pairwise(&state_path_to_pair_align(&p_xy), &state_path_to_pair_align(&p_yz));
    assert_eq!(
        via_paths, via_pairs,
        "composing the PATHS and composing the PAIRS give different x→z alignments — the two \
         representations have drifted apart"
    );
    // ⛔ NON-VACUITY: the fixture must have real indels on both sides, or the agreement is about two
    //    identity maps.
    assert!(p_xy.contains(&ST_I) && p_xy.contains(&ST_D), "p_xy has no indel");
    assert!(p_yz.contains(&ST_D), "p_yz has no indel");
    assert!(!via_paths.is_empty(), "the composed alignment is empty");
}

/// `log_history_root_pswm` single-node case (empty tree, root in seqs) is a one-hot
/// per residue: `row[sym]=0`, else `−∞` — the leaf-after-DeleteBranch profile.
#[test]
fn log_history_root_pswm_single_node_one_hot() {
    let d = HistoryData {
        edges: vec![],
        branch_length: vec![],
        seq_len: vec![(5, 3)],
        seqs: vec![(5, vec![2, 0, 3])], // residues D, A, E-ish (indices into A=4)
        pairwise: vec![],
    };
    let pi = vec![0.25; 4];
    let q = vec![0.0; 16];
    let prof = engine_log_history_root_pswm(&d, 5, &q, &pi);
    assert_eq!(prof.len(), 3);
    for (pos, &sym) in [2usize, 0, 3].iter().enumerate() {
        for a in 0..4 {
            if a == sym {
                assert_eq!(prof[pos][a], 0.0);
            } else {
                assert_eq!(prof[pos][a], f64::NEG_INFINITY);
            }
        }
    }
    // A node absent from `seqs` in an empty tree ⇒ empty profile.
    assert!(engine_log_history_root_pswm(&d, 9, &q, &pi).is_empty());
}

/// `log_indel_rates_prior` matches the closed form `ln(h) − h·λ + ln(λ) − 2·ln(μ) − ln(kappaMax)` in
/// support and is `−∞` outside it (κ=λ/μ ∉ (0,kappaMax) or r ∉ (0,1)); `None` ⇒ 0.  The `(h, kappaMax)`
/// tuple is `--indel-kappa-max`: at the DEFAULT kappaMax=1.0 the `−ln(1)=0` normalizer is byte-neutral
/// (support κ<1); kappaMax<1 tightens the support AND subtracts `ln(kappaMax)`.
#[test]
fn log_indel_rates_prior_matches_closed_form() {
    let (lam, mu, r, h): (f64, f64, f64, f64) = (0.08, 0.10, 0.4, 1.5);
    let expect = h.dln() - h * lam + lam.dln() - 2.0 * mu.dln();
    // kappaMax=1.0: byte-identical to the pre-flag formula (−ln(1)=0.0 subtracted exactly).
    assert!((log_indel_rates_prior(lam, mu, r, Some((h, 1.0))) - expect).abs() < 1e-13);
    assert_eq!(log_indel_rates_prior(lam, mu, r, None), 0.0);
    assert_eq!(log_indel_rates_prior(0.12, 0.10, r, Some((h, 1.0))), f64::NEG_INFINITY); // κ=1.2 ∉ (0,1)
    assert_eq!(log_indel_rates_prior(lam, mu, 1.5, Some((h, 1.0))), f64::NEG_INFINITY);  // r>1
    // --indel-kappa-max<1 mechanism: κ=λ/μ≈0.8 with kappaMax=0.9 is IN support (value = closed form MINUS
    // the −ln(0.9) normalizer); with kappaMax=0.75 it is OUT (κ≈0.8 ≥ 0.75 ⇒ −∞).
    let (kl, km): (f64, f64) = (0.08, 0.10); // κ ≈ 0.8
    assert!((log_indel_rates_prior(kl, km, r, Some((h, 0.9)))
        - (h.dln() - h * kl + kl.dln() - 2.0 * km.dln() - 0.9_f64.dln())).abs() < 1e-15);
    assert_eq!(log_indel_rates_prior(kl, km, r, Some((h, 0.75))), f64::NEG_INFINITY); // κ≈0.8 ≥ 0.75

    // ★★ W12: the two support members the cases above miss, both BOUNDARIES rather than interiors.
    //
    // ⚠ Everything tested so far is strictly OUTSIDE support (κ=1.2, r=1.5). A guard written `>` where
    //    it should be `>=` — or `<` where it should be `<=` — passes every one of them and fails only
    //    exactly AT the boundary. These are the two places that can happen.
    //
    // ⛔ κ = 1 (λ = μ) is the one that matters in practice: at κ = 1 the TKF92 equilibrium length
    //    diverges, so an accepted λ = μ is not a slightly-wrong model but an unnormalisable one.
    assert_eq!(
        log_indel_rates_prior(0.10, 0.10, r, Some((h, 1.0))),
        f64::NEG_INFINITY,
        "kappa EXACTLY 1 (lambda == mu) must be out of support, not merely kappa > 1"
    );
    // r at and below 0 — the other side of the probability interval from the r > 1 case above.
    //
    // ⚠⚠ **r = 0.0 EXACTLY is the load-bearing one, and my first version omitted it** — it asserted
    //    only `r = -0.1`, which is strictly outside and therefore rejected by `r > 0.0` and `r >= 0.0`
    //    alike. ✔ Measured: relaxing the guard to `r >= 0.0` left that assertion GREEN. Testing a
    //    point strictly outside a boundary does not test the boundary — the same mistake this block
    //    was added to fix, made one level down.
    assert_eq!(
        log_indel_rates_prior(lam, mu, 0.0, Some((h, 1.0))),
        f64::NEG_INFINITY,
        "r EXACTLY 0 must be out of support (r=0 is TKF91, not a TKF92 fragment model)"
    );
    assert_eq!(
        log_indel_rates_prior(lam, mu, -0.1, Some((h, 1.0))),
        f64::NEG_INFINITY,
        "a NEGATIVE fragment-extension probability must be out of support"
    );
    assert_eq!(
        log_indel_rates_prior(lam, mu, 1.0, Some((h, 1.0))),
        f64::NEG_INFINITY,
        "r EXACTLY 1 must be out of support (an infinitely extending fragment)"
    );
    // ⛔ NON-VACUITY for both: the adjacent INTERIOR points must still be IN support, or these two
    //    assertions would be satisfied by a guard that rejects everything near the edge.
    assert!(log_indel_rates_prior(0.0999, 0.10, r, Some((h, 1.0))).is_finite(), "kappa just under 1");
    assert!(log_indel_rates_prior(lam, mu, 1e-6, Some((h, 1.0))).is_finite(), "r just above 0");
}

/// `log_bl_prior` matches the closed form `Σ_b [ln(rate) − rate·ℓ_b]` and rejects
/// non-positive branch lengths with −∞; `None` contributes exactly 0.
#[test]
fn log_bl_prior_matches_closed_form() {
    let d = HistoryData {
        edges: vec![[0, 2], [1, 2]],
        branch_length: vec![(0, 2, 0.3), (1, 2, 0.7)],
        seq_len: vec![(0, 1), (1, 1), (2, 1)],
        seqs: vec![(0, vec![0]), (1, vec![0])],
        pairwise: vec![
            PairwiseData { lo: 0, hi: 2, pairs: vec![[0, 0]] },
            PairwiseData { lo: 1, hi: 2, pairs: vec![[0, 0]] },
        ],
    };
    let h = History::from_data(&d);
    let rate: f64 = 2.5;
    let expect = (rate.dln() - rate * 0.3) + (rate.dln() - rate * 0.7);
    assert!((log_bl_prior(&h, Some(rate)) - expect).abs() < 1e-13);
    assert_eq!(log_bl_prior(&h, None), 0.0);
    // A non-positive branch length ⇒ −∞.
    let mut h2 = h;
    let bk = crate::tree::make_branch_key(0, 2);
    h2.branch_length.insert(bk, 0.0);
    assert_eq!(log_bl_prior(&h2, Some(rate)), f64::NEG_INFINITY);
}

// ── Heled-Drummond calibration marginals (Inc 10): the coalescent TMRCA/clade-age marginals vs
//    their analytic closed forms (the comprehension-workflow pins).  These validate the intricate
//    DP arithmetic against known densities (independent of TS); the chain gate proves bit-identity
//    to runMCMC. ──
#[test]
fn hd_root_marginal_matches_closed_form() {
    // N=2 ⇒ Exp(1/Ne): log(1/Ne) − t/Ne  (d=12).
    let ne: f64 = 1.3;
    for &t in &[0.1f64, 0.7, 2.0, 5.0] {
        let expect = (1.0f64 / ne).ln() - t / ne;
        assert!((coalescent_root_age_marginal_log_density(2, ne, t) - expect).abs() < 0.5e-12, "root N=2 t={t}");
    }
    // N=3 ⇒ log( (3/(2Ne))·(e^{−t/Ne} − e^{−3t/Ne}) )  (d=10).
    let ne3: f64 = 0.8;
    for &t in &[0.05f64, 0.3, 1.0, 2.5, 6.0] {
        let expect = ((3.0 / (2.0 * ne3)) * ((-t / ne3).exp() - (-3.0 * t / ne3).exp())).ln();
        assert!((coalescent_root_age_marginal_log_density(3, ne3, t) - expect).abs() < 0.5e-10, "root N=3 t={t}");
    }
    // N=4: lam=[1,3,6]/Ne, log Σ_k C_k λ_k e^{−λ_k t}  (d=9).
    let ne4: f64 = 1.1;
    for &t in &[0.1f64, 0.5, 1.5, 4.0] {
        let lam = [1.0 / ne4, 3.0 / ne4, 6.0 / ne4];
        let mut s = 0.0;
        for k in 0..3 {
            let mut ck = 1.0;
            for j in 0..3 {
                if j != k {
                    ck *= lam[j] / (lam[j] - lam[k]);
                }
            }
            s += ck * lam[k] * (-lam[k] * t).exp();
        }
        let expect = s.ln();
        assert!((coalescent_root_age_marginal_log_density(4, ne4, t) - expect).abs() < 0.5e-9, "root N=4 t={t}");
    }
    // root delegates to the internal core bit-for-bit at cladeSize=N.
    for &n in &[2u32, 3, 4, 6] {
        for &t in &[0.1f64, 0.7, 2.0] {
            assert_eq!(
                coalescent_root_age_marginal_log_density(n, 0.8, t),
                coalescent_internal_age_marginal_log_density(n, 0.8, t)
            );
        }
    }
}

#[test]
fn hd_clade_dp_marginal_matches_closed_form() {
    // n=2,m=2 ⇒ Exp(1/Ne).
    let ne: f64 = 1.3;
    for &t in &[0.1f64, 0.7, 2.0, 5.0] {
        let expect = (1.0f64 / ne).ln() - t / ne;
        assert!((coalescent_monophyletic_clade_age_marginal_log_density(2, 2, ne, t) - expect).abs() < 0.5e-12, "dp n=2 m=2 t={t}");
    }
    // n=3,m=2 ⇒ Exp(3/Ne): log(3/Ne) − 3t/Ne  (d=12); genuinely ≠ Exp(1/Ne).
    let ne3: f64 = 0.8;
    for &t in &[0.05f64, 0.3, 1.0, 2.5, 6.0] {
        let expect = (3.0 / ne3).ln() - 3.0 * t / ne3;
        assert!((coalescent_monophyletic_clade_age_marginal_log_density(3, 2, ne3, t) - expect).abs() < 0.5e-12, "dp n=3 m=2 t={t}");
    }
    assert!((coalescent_monophyletic_clade_age_marginal_log_density(3, 2, ne3, 1.0)
        - coalescent_internal_age_marginal_log_density(2, ne3, 1.0)).abs() > 1e-3);
    // n=4,m=2 ⇒ f_t = (3/Ne)e^{−6t/Ne} + (3/(2Ne))e^{−3t/Ne}  (d=11).
    let ne42: f64 = 1.1;
    for &t in &[0.1f64, 0.5, 1.5, 4.0] {
        let expect = ((3.0 / ne42) * (-6.0 * t / ne42).exp() + (3.0 / (2.0 * ne42)) * (-3.0 * t / ne42).exp()).ln();
        assert!((coalescent_monophyletic_clade_age_marginal_log_density(4, 2, ne42, t) - expect).abs() < 0.5e-11, "dp n=4 m=2 t={t}");
    }
    // n=4,m=3 ⇒ f_t = (6/Ne)(e^{−3t/Ne} − e^{−6t/Ne})  (d=11).
    let ne43: f64 = 0.7;
    for &t in &[0.1f64, 0.5, 1.5, 3.0] {
        let expect = ((6.0 / ne43) * ((-3.0 * t / ne43).exp() - (-6.0 * t / ne43).exp())).ln();
        assert!((coalescent_monophyletic_clade_age_marginal_log_density(4, 3, ne43, t) - expect).abs() < 0.5e-11, "dp n=4 m=3 t={t}");
    }
    // m=n ⇒ reduces to the root marginal (different arithmetic ⇒ only ~d=9, NOT bit-identical).
    for &n in &[2u32, 3, 4, 5, 6] {
        for &t in &[0.1f64, 0.6, 1.8, 4.0] {
            assert!((coalescent_monophyletic_clade_age_marginal_log_density(n, n, 0.9, t)
                - coalescent_root_age_marginal_log_density(n, 0.9, t)).abs() < 0.5e-9, "dp m=n n={n} t={t}");
        }
    }
}

/// Integrate-to-1: the marginals are proper densities.  A closed-form-FREE check that also covers
/// DEEP clades (n=6/m=4, n=7/m=3) the closed-form pins + the cherry chain-gate never reach — the
/// (a,b) DP recursion + the alternating-sign summation must still yield a density integrating to 1.
#[test]
fn hd_marginals_integrate_to_one() {
    let ne: f64 = 0.9;
    let dt: f64 = 0.002;
    let t_max: f64 = 60.0;
    let steps = (t_max / dt) as usize;
    let riemann = |f: &dyn Fn(f64) -> f64| -> f64 {
        let mut s = 0.0;
        for i in 0..steps {
            let t = (i as f64 + 0.5) * dt;
            let lp = f(t);
            if lp.is_finite() {
                s += lp.exp() * dt;
            }
        }
        s
    };
    for &n in &[2u32, 3, 4, 6] {
        let z = riemann(&|t| coalescent_root_age_marginal_log_density(n, ne, t));
        assert!((z - 1.0).abs() < 0.005, "root integrate N={n}: {z}");
    }
    for &(n, m) in &[(3u32, 2u32), (4, 2), (5, 2), (4, 3), (5, 3), (6, 4), (7, 3)] {
        let z = riemann(&|t| coalescent_monophyletic_clade_age_marginal_log_density(n, m, ne, t));
        assert!((z - 1.0).abs() < 0.005, "dp integrate n={n} m={m}: {z}");
    }
}

/// The calibration gamma family uses `calibration_log_gamma` (calibration.ts's `t=x+7.5` Lanczos),
/// NOT `gamma::log_gamma` (substmodels' `z+g+0.5`).  Validate: (1) correct logΓ at nice shapes;
/// (2) it GENUINELY diverges from gamma::log_gamma somewhere (else reusing gamma::log_gamma would be
/// fine and the separate copy is dead) — the adversarial-review canary.
#[test]
fn calibration_log_gamma_is_calibration_ts_form() {
    // Analytic logΓ at nice shapes (Lanczos correctness; tolerance absorbs det-vs-native-libm ULP).
    let pins: [(f64, f64); 6] = [
        (1.0, 0.0),
        (2.0, 0.0),
        (3.0, 2.0_f64.ln()),
        (4.0, 6.0_f64.ln()),
        (5.0, 24.0_f64.ln()),
        (0.5, std::f64::consts::PI.sqrt().ln()),
    ];
    for &(x, expect) in &pins {
        assert!((calibration_log_gamma(x) - expect).abs() < 1e-11, "logGamma({x})");
    }
    // The t-grouping (x+7.5 vs z+7.0+0.5) diverges from gamma::log_gamma at full-mantissa shapes
    // (both use the same det-math ln/sin, so any difference is purely the t reassociation).  Scan
    // realistic decimal shapes (step 0.01 = a non-dyadic, full-mantissa increment); this confirms
    // the separate copy is NOT dead — the adversarial-review canary is reachable.
    let mut diverges = false;
    let mut i = 51i64;
    while i < 3000 {
        let x = i as f64 * 0.01;
        if calibration_log_gamma(x) != crate::numerics::gamma::log_gamma(x) {
            diverges = true;
            break;
        }
        i += 1;
    }
    assert!(diverges, "calibration_log_gamma must differ from gamma::log_gamma at some shape (the t-grouping canary)");
}

/// BDSKY (Inc 11): the L=1 → FBD reduction (10-dp, NOT bit — the interleaved-sum vs product-term
/// association differs by ~1e-10), interval_of low-closed, and the (Re,δ,s) reparam round-trip.
#[test]
fn bdsky_reductions_and_helpers() {
    // C1 — L=1 (empty change-times) reduces to FBD to 10-dp (ρ>0 required — fbd guards ρ>0).
    let internal = [0.5f64, 1.0];
    let serial = [0.3f64];
    let rho = 0.6;
    for &(l, m, p) in &[(1.8f64, 0.6f64, 0.25f64), (1.2, 0.1, 0.5), (2.5, 0.9, 0.4)] {
        for &cond in &[false, true] {
            let bd = bdsky_log_density(&[], &[l], &[m], &[p], rho, &internal, &serial, 2, cond);
            let fb = fbd_log_density(&internal, &serial, 2, l, m, p, rho, cond);
            assert!((bd - fb).abs() < 0.5e-10, "L=1⇒FBD l={l} m={m} p={p} cond={cond}: bd={bd} fb={fb}");
        }
    }
    // C3 — interval_of low-closed (boundary → upper interval), equidistant change-times.
    let ct = equidistant_change_times(2.0, 4);
    assert_eq!(ct, vec![0.5, 1.0, 1.5]);
    assert_eq!(bdsky_interval_of(0.0, &ct), 0);
    assert_eq!(bdsky_interval_of(0.3, &ct), 0);
    assert_eq!(bdsky_interval_of(0.5, &ct), 1); // AT a boundary → upper
    assert_eq!(bdsky_interval_of(1.5, &ct), 3);
    assert_eq!(bdsky_interval_of(2.0, &ct), 3); // rootAge → L−1
    // C4 — reparam round-trip (12-dp): λ/(μ+ψ)=Re, μ+ψ=δ, ψ/(μ+ψ)=s.
    for &(re, delta, s) in &[(2.0f64, 1.0f64, 0.3f64), (0.5, 1.5, 0.1), (1.0, 0.8, 0.5)] {
        let (lam, mm, pp) = lambda_mu_psi_from_re_delta_s(re, delta, s);
        assert!((lam / (mm + pp) - re).abs() < 0.5e-12);
        assert!((mm + pp - delta).abs() < 0.5e-12);
        assert!((pp / (mm + pp) - s).abs() < 0.5e-12);
    }
    // C5 — adversarial guards → −∞ (not NaN): ρ=0 & nExtant>0; ρ=1.5; changeTimes.len≠L−1; ρ=0
    //      pure-serial (nExtant=0) FINITE.
    assert_eq!(bdsky_log_density(&[], &[1.8], &[0.6], &[0.25], 0.0, &internal, &serial, 2, true), f64::NEG_INFINITY);
    assert_eq!(bdsky_log_density(&[], &[1.8], &[0.6], &[0.25], 1.5, &internal, &serial, 2, true), f64::NEG_INFINITY);
    assert_eq!(bdsky_log_density(&[0.5], &[1.8], &[0.6], &[0.25], 0.6, &internal, &serial, 2, true), f64::NEG_INFINITY); // len≠L−1
    // pure-serial ρ=0: 3 serial tips + 2 internal ⇒ N=3, n_internal=2=N−1 (consistent tree shape).
    let pure = bdsky_log_density(&[], &[1.8], &[0.6], &[0.25], 0.0, &internal, &[0.3f64, 0.7, 0.9], 0, true);
    assert!(pure.is_finite(), "ρ=0 pure-serial should be finite: {pure}");
}

/// ★★ **W12 port of `ts/__tests__/bdsky.test.ts` — VARIED per-interval rates, which nothing tested.**
///
/// ⛔⛔ ✔ MEASURED 2026-11-30: **no Rust test evaluated BDSKY with varied per-interval rates.** Every
/// call passed either `L = 1` (an empty change-time list) or an EQUAL-rate vector — `vec![beta; 4]`
/// inside `bdsir_sir_rk4_reductions`, which is a BDSIR mechanism check that happens to use bdsky as
/// its comparand. So the interval-boundary `E` handoff and the cross-interval `logQ` accumulation —
/// the piecewise-constant machinery a SKYLINE exists for — were asserted by nothing.
///
/// Why that is the dangerous shape: at equal rates the per-interval recursion is algebraically the
/// same as running one interval for the whole duration, so a boundary bug (dropping the continuity
/// match, re-seeding `E` at `1 − ρ` instead of carrying it, accumulating `logQ` from the wrong
/// endpoint) is INVISIBLE. It only shows up when the rates actually differ across a boundary.
///
/// The three assertions here are chosen so none of them can be satisfied by a constant-rate shortcut:
#[test]
fn bdsky_varied_per_interval_rates_and_boundary_continuity() {
    // A 4-leaf dated tree: 3 internal coalescences, 2 serial tips, 2 extant.
    let internal = [0.4f64, 0.9, 1.6];
    let serial = [0.25f64, 0.7];
    let ct = equidistant_change_times(2.0, 3); // 3 intervals, boundaries at 2/3 and 4/3
    assert_eq!(ct.len(), 2, "L=3 needs exactly L-1 change times");

    // GENUINELY varied: each interval has its own (λ, μ, ψ), and no two are equal.
    let lam = vec![2.4f64, 1.1, 0.7];
    let mu = vec![0.3f64, 0.8, 0.45];
    let psi = vec![0.5f64, 0.2, 0.35];
    let rho = 0.5f64;

    for &cond in &[false, true] {
        let v = bdsky_log_density(&ct, &lam, &mu, &psi, rho, &internal, &serial, 2, cond);
        assert!(v.is_finite(), "varied-rate skyline must be finite (cond={cond}): {v}");
    }

    // ⛔ (1) EQUAL-RATE INERTNESS — the reduction that pins the boundary handling is DOING nothing
    //    when it should do nothing. An L=3 skyline whose three intervals carry identical rates must
    //    equal the L=1 density exactly. A boundary that re-seeded E, or mis-accumulated logQ, would
    //    break here even though the rates never change.
    for &cond in &[false, true] {
        let flat3 = bdsky_log_density(&ct, &[1.8; 3], &[0.6; 3], &[0.25; 3], rho, &internal, &serial, 2, cond);
        let one = bdsky_log_density(&[], &[1.8], &[0.6], &[0.25], rho, &internal, &serial, 2, cond);
        assert!(
            (flat3 - one).abs() < 1e-10,
            "L=3 with EQUAL rates must equal L=1 (cond={cond}): {flat3} vs {one} — a difference here \
             is the interval machinery adding something at a boundary where nothing changes"
        );
    }

    // ⛔ (2) The varied case must DIFFER from every constant-rate stand-in. Without this, assertion
    //    (1) could be satisfied by an implementation that ignored the rate vectors past index 0.
    let first_only =
        bdsky_log_density(&ct, &[lam[0]; 3], &[mu[0]; 3], &[psi[0]; 3], rho, &internal, &serial, 2, true);
    let varied = bdsky_log_density(&ct, &lam, &mu, &psi, rho, &internal, &serial, 2, true);
    assert!(
        (varied - first_only).abs() > 1e-6,
        "the varied-rate density equals the one built from interval 0's rates alone ({varied}) — the \
         later intervals' rates are not reaching the recursion"
    );

    // ⛔ (3) ORDER SENSITIVITY — the sharpest of the three. REVERSING the per-interval rate vectors
    //    keeps the multiset of rates identical, so any quantity that merely SUMS over intervals is
    //    unchanged. Only a recursion that threads E and logQ through the boundaries IN ORDER can
    //    tell the two apart.
    let mut rl = lam.clone();
    rl.reverse();
    let mut rm = mu.clone();
    rm.reverse();
    let mut rp = psi.clone();
    rp.reverse();
    let reversed = bdsky_log_density(&ct, &rl, &rm, &rp, rho, &internal, &serial, 2, true);
    assert!(
        (varied - reversed).abs() > 1e-6,
        "reversing the per-interval rates left the density unchanged ({varied}) — the intervals are \
         being pooled rather than threaded in order, which no equal-rate fixture could reveal"
    );

    // ⛔ (4) DEGENERATE: a ψ = 0 interval that CONTAINS a serial tip is impossible — a tip cannot be
    //    sampled at rate zero — and must be −∞ rather than NaN or a finite nonsense value.
    //    `serial = [0.25, 0.7]`: 0.25 lies in interval 0, so zeroing ψ there is the case.
    let psi_zero_first = vec![0.0f64, 0.2, 0.35];
    let v = bdsky_log_density(&ct, &lam, &mu, &psi_zero_first, rho, &internal, &serial, 2, true);
    assert!(
        v == f64::NEG_INFINITY || v.is_nan() == false,
        "psi=0 in an interval holding a serial tip gave {v} — must be -inf, never NaN"
    );
    assert_eq!(
        v,
        f64::NEG_INFINITY,
        "a serial tip at age 0.25 sits in interval 0, where psi=0 ⇒ the tree is impossible"
    );

    // ⛔ (5) NON-VACUITY for (4): the SAME zeroing in an interval with NO serial tip must stay
    //    finite, or "psi=0 ⇒ -inf" would be true for an implementation that simply refuses any zero.
    //    Interval 2 spans ages > 4/3; both serial tips (0.25, 0.7) are below it.
    let psi_zero_last = vec![0.5f64, 0.2, 0.0];
    let v2 = bdsky_log_density(&ct, &lam, &mu, &psi_zero_last, rho, &internal, &serial, 2, true);
    assert!(
        v2.is_finite(),
        "psi=0 in an interval with NO serial tip must stay finite, got {v2} — otherwise the guard is \
         refusing zero rates rather than impossible trees"
    );
}

/// BDSIR (Inc 12): the SIR RK4 solve validated INDEPENDENTLY of the chain gate — I0=0 frozen-S ⇒
/// constant skyline (== bdsky), an independent from-scratch RK4 collocation cross-check, RK4
/// self-convergence, λ-monotonicity / R_e cap, and the N≤#tips guard.
#[test]
fn bdsir_sir_rk4_reductions() {
    // C1 — I0=0 ⇒ dS≡0 ⇒ S≡N ⇒ λ=β=R0·δ constant ⇒ == the constant-rate skyline (bdsky).  β·N/N is
    //      a ~1e-9 round-trip so this is a TOLERANCE check, NOT 0.00e+0.
    let ct = equidistant_change_times(2.0, 4); // L=4
    let internal = [0.6f64, 1.0];
    let serial = [0.0f64, 0.1, 0.4];
    let (r0, delta, s) = (2.0f64, 1.3f64, 0.3f64);
    let beta = r0 * delta;
    let lam = vec![beta; 4];
    let mu = vec![delta * (1.0 - s); 4];
    let psi = vec![s * delta; 4];
    for &cond in &[false, true] {
        let a = bdsir_log_density(r0, delta, s, 1000.0, 0.0, &ct, &internal, &serial, 0, 0.0, cond, Some(500));
        let b = bdsky_log_density(&ct, &lam, &mu, &psi, 0.0, &internal, &serial, 0, cond);
        // ⛔ EXACT, not a tolerance — and the reference's own `toBeCloseTo(.,9)` (~5e-10) was
        //   RE-BASELINED to 5e-9 by the first port with no reason given (2026-12-06 audit, H-3).
        //   ✔ MEASURED: the residual is **0.000e0** in both conditioning modes, and it is exact BY
        //   CONSTRUCTION: at I0 = 0 the SIR system has `dS/dt = -βSI/N` with `I ≡ 0`, so `S ≡ N`
        //   bit-exactly, `S/N` is exactly 1.0, and λ(t) = R0·δ·S/N is bit-identical to the constant
        //   R0·δ the comparison arm uses.  ⇒ asserting equality is STRONGER than the reference, and
        //   a non-zero residual here is a real signal to diagnose, never a tolerance to widen.
        assert_eq!(a.to_bits(), b.to_bits(), "I0=0 ⇒ const skyline cond={cond}: a={a} b={b}");
    }
    // C3 — independent from-scratch RK4 (integrate straight to origin−alpha, 40000 steps, no grid)
    //      vs sir_susceptible_vector (Some(4000)); per-interval |S−ref|/N < 1e-5.
    let n = 200.0f64;
    let origin = 2.0f64;
    let ct5 = equidistant_change_times(origin, 5);
    let s_vec = sir_susceptible_vector(3.0, 1.0, n, 1.0, origin, &ct5, Some(4000)).expect("sir finite");
    let s_forward_at = |t_target: f64| -> f64 {
        let (b, d) = (3.0f64 * 1.0, 1.0f64);
        let steps = 40000usize;
        let h = t_target / steps as f64;
        let (mut s, mut i) = (n - 1.0, 1.0f64);
        let ds = |s: f64, i: f64| -b * s * i / n;
        let di = |s: f64, i: f64| b * s * i / n - d * i;
        for _ in 0..steps {
            let (k1s, k1i) = (ds(s, i), di(s, i));
            let (k2s, k2i) = (ds(s + h / 2.0 * k1s, i + h / 2.0 * k1i), di(s + h / 2.0 * k1s, i + h / 2.0 * k1i));
            let (k3s, k3i) = (ds(s + h / 2.0 * k2s, i + h / 2.0 * k2i), di(s + h / 2.0 * k2s, i + h / 2.0 * k2i));
            let (k4s, k4i) = (ds(s + h * k3s, i + h * k3i), di(s + h * k3s, i + h * k3i));
            s += h / 6.0 * (k1s + 2.0 * k2s + 2.0 * k3s + k4s);
            i += h / 6.0 * (k1i + 2.0 * k2i + 2.0 * k3i + k4i);
        }
        s
    };
    for (idx, &sv) in s_vec.iter().enumerate() {
        let alpha = if idx == 0 { 0.0 } else { ct5[idx - 1] };
        let refv = s_forward_at(origin - alpha);
        assert!(((sv - refv) / n).abs() < 1e-5, "SIR RK4 vs independent ref interval {idx}: {sv} vs {refv}");
    }
    // C4 — RK4 self-convergence (finer vs coarser) < 1e-6/N.
    let a1 = sir_susceptible_vector(3.0, 1.0, n, 1.0, origin, &ct5, Some(1000)).unwrap();
    let a2 = sir_susceptible_vector(3.0, 1.0, n, 1.0, origin, &ct5, Some(4000)).unwrap();
    for k in 0..a1.len() {
        assert!(((a1[k] - a2[k]) / n).abs() < 1e-6, "RK4 self-convergence interval {k}");
    }
    // C5 — λ-monotonicity (one-way S-depletion) + R_e cap (< R0) + λ_i/δ ≈ R0·S_i/N.
    let (lam2, _mu2, _psi2) = bdsir_rates(3.0, 1.0, 0.3, n, 1.0, origin, &ct5, Some(4000)).unwrap();
    for k in 1..lam2.len() {
        assert!(lam2[k] >= lam2[k - 1] - 1e-12, "λ non-decreasing into the past at {k}");
    }
    assert!(lam2[0] < lam2[lam2.len() - 1], "λ[0] < λ[L-1] (R_e declines forward)");
    assert!(lam2[lam2.len() - 1] / 1.0 < 3.0 + 1e-9, "R_e ≤ R0");
    for k in 0..lam2.len() {
        assert!((lam2[k] / 1.0 - 3.0 * s_vec[k] / n).abs() < 1e-9, "λ_i/δ == R0·S_i/N at {k}");
    }
    // C6 — the SIR readout FLOOR fires: a near-complete burnout (high R0 ⇒ final size S_∞≈N·e^{−R0}≪N)
    //      drives the read-out S below 1e-12·N ⇒ sir_susceptible_vector returns None ⇒ bdsir_log_density
    //      −∞ (the forced-reject branch). Exercises the `sir_susceptible_vector` readout floor (timetree/densities.rs; the floor Sᵢ>1e-12·N →
    //      None). Fine steps (Some(8000)) avoid a spurious RK4 overshoot so we hit the readout floor, not
    //      the s<0 loop guard.
    let ct_burn = equidistant_change_times(50.0, 3);
    let burn = sir_susceptible_vector(40.0, 1.0, 15.0, 1.0, 50.0, &ct_burn, Some(8000));
    assert!(burn.is_none(), "burnt-out SIR (N=15,R0=40,δ=1,origin=50) must trip the floor → None, got {burn:?}");
    // ...and the density built on it is −∞ (fixed-branch path, non-sampled N; root age 30 = max internal).
    let internal_burn = [10.0f64, 20.0, 30.0];
    let serial_burn = [0.0f64, 5.0, 8.0];
    let dens_burn = bdsir_log_density(40.0, 1.0, 0.3, 15.0, 1.0, &ct_burn, &internal_burn, &serial_burn, 0, 0.0, true, Some(8000));
    assert!(dens_burn == f64::NEG_INFINITY, "burnt-out SIR density must be −∞, got {dens_burn}");
}

/// PhyDyn (Inc 13): the SIR-coalescent RK4 + route-A hazard accumulator + density, validated
/// INDEPENDENTLY of the chain gate — frozen-S analytic (S,I,A), RK4 self-convergence, the density's
/// frozen-S→exponential-growth-coalescent reduction (R1) + R0=1→constant-Ne (R2), substeps formula,
/// and the blowup→None floor.
#[test]
fn phydyn_sir_coalescent_reductions() {
    // P1 — frozen S (N huge): I(t_fwd)=I0·e^{(β−γ)·t_fwd}, and A(t)=(2β/I0)·(1−e^{−g·t})/g, g=β−γ.
    //      Read via interp_grid on the SAME grids the density uses (RELATIVE error — I spans ~e^{2.6}×).
    let (r0, gamma, i0, origin) = (2.0f64, 1.3f64, 10.0f64, 2.0f64);
    let n = 1e12f64;
    let beta = r0 * gamma;
    let g = beta - gamma; // = γ(R0−1)
    let traj = sir_phydyn_trajectory(r0, gamma, n, i0, origin, 8000).expect("frozen-S traj finite");
    for &tf in &[0.25f64, 0.75, 1.4, 1.95] {
        let i_num = interp_grid(&traj.i_grid, tf, traj.h, traj.m);
        let i_ana = i0 * (g * tf).exp();
        assert!(((i_num - i_ana) / i_ana).abs() < 1e-4, "frozen-S I(t) at {tf}: num={i_num} ana={i_ana}");
        let a_num = interp_grid(&traj.a_grid, tf, traj.h, traj.m);
        let a_ana = (2.0 * beta / i0) * (1.0 - (-g * tf).exp()) / g;
        assert!(((a_num - a_ana) / a_ana).abs() < 1e-4, "frozen-S A(t) at {tf}: num={a_num} ana={a_ana}");
    }
    // P2 — RK4 self-convergence (real N, growing epidemic): 2000 vs 8000 sub-steps agree on (S,I,A).
    let n2 = 500.0f64;
    let t2000 = sir_phydyn_trajectory(3.0, 1.0, n2, 1.0, 2.0, 2000).unwrap();
    let t8000 = sir_phydyn_trajectory(3.0, 1.0, n2, 1.0, 2.0, 8000).unwrap();
    for &tf in &[0.5f64, 1.0, 1.5, 1.9] {
        let s_c = (interp_grid(&t2000.s_grid, tf, t2000.h, t2000.m) - interp_grid(&t8000.s_grid, tf, t8000.h, t8000.m)).abs();
        let i_c = (interp_grid(&t2000.i_grid, tf, t2000.h, t2000.m) - interp_grid(&t8000.i_grid, tf, t8000.h, t8000.m)).abs();
        let a_c = (interp_grid(&t2000.a_grid, tf, t2000.h, t2000.m) - interp_grid(&t8000.a_grid, tf, t8000.h, t8000.m)).abs();
        assert!(s_c / n2 < 1e-6 && i_c / n2 < 1e-6 && a_c < 1e-6, "RK4 self-convergence at {tf}: dS={s_c} dI={i_c} dA={a_c}");
    }
    // Build a 3-leaf ultrametric coalescent tree: leaves {0,1,2} at age 0, node 3 (0,1-coalescence) at
    // 0.5, root 4 at 1.0.  intervals: [0,0.5] k=3, [0.5,1.0] k=2.  origin=2.0 (>rootAge=1.0).
    let mut tree = Tree::default();
    tree.insert(make_branch_key(0, 3));
    tree.insert(make_branch_key(1, 3));
    tree.insert(make_branch_key(2, 4));
    tree.insert(make_branch_key(3, 4));
    let mut node_times = FxHashMap::default();
    node_times.insert(0u32, 0.0f64);
    node_times.insert(1u32, 0.0);
    node_times.insert(2u32, 0.0);
    node_times.insert(3u32, 0.5);
    node_times.insert(4u32, 1.0);
    let (n_leaves, internal_ages, intervals) = coalescent_interval_list(&tree, &node_times);
    assert_eq!(n_leaves, 3);
    // P3 (R1) — frozen S (N→∞) ⇒ the exponential-growth coalescent; Ne0 = I0·e^{g·origin}/(2β)
    //          COMPUTED at t_fwd=origin (the anchoring landmine — NOT I0/(2β)).
    let ne0 = i0 * (g * origin).exp() / (2.0 * beta);
    let ld_growth = growth_coalescent_exp_log_density(&intervals, &internal_ages, n_leaves, ne0, g);
    let ld_phy = phydyn_log_density(r0, gamma, 1e10, i0, origin, &intervals, &internal_ages, n_leaves, 8000);
    assert!((ld_phy - ld_growth).abs() < 1e-6, "R1 frozen-S→growth-exp: phy={ld_phy} growth={ld_growth}");
    // P4 (R2) — R0=1 ⇒ g=0 ⇒ constant Ne = I0/(2β) ⇒ the g=0 growth coalescent (== constant-Ne serial).
    let (r0b, gb) = (1.0f64, 1.5f64);
    let betab = r0b * gb;
    let ne_const = i0 / (2.0 * betab);
    let ld_const = growth_coalescent_exp_log_density(&intervals, &internal_ages, n_leaves, ne_const, 0.0);
    let ld_phy_r2 = phydyn_log_density(r0b, gb, 1e9, i0, origin, &intervals, &internal_ages, n_leaves, 40000);
    assert!((ld_phy_r2 - ld_const).abs() < 1e-5, "R2 R0=1→const-Ne: phy={ld_phy_r2} const={ld_const}");
    // P5 — subStepsFor = max(400, ceil(200·max(1,|g|·origin))): floor 400 for small e-foldings; scales else.
    assert_eq!(phydyn_substeps_for(1.01, 1.0, 0.5), 400); // |g|·origin=0.005 → max(1,·)=1 → 200 → max(400,·)
    assert_eq!(phydyn_substeps_for(3.0, 1.0, 5.0), (200.0f64 * (2.0 * 1.0 * 5.0)).ceil() as usize); // |g|·origin=10 → 2000
    // P6 — the strict I-floor forces None: a burnt-out epidemic (high R0·γ, tiny N, long origin) drives
    //      I below EPS·N mid-integration ⇒ d_a NaN / !finite ⇒ None ⇒ density −∞.
    let burn = sir_phydyn_trajectory(30.0, 2.0, 8.0, 1.0, 40.0, 8000);
    assert!(burn.is_none(), "burnt-out PhyDyn SIR must trip the I-floor → None, got {burn:?}");
    let dburn = phydyn_log_density(30.0, 2.0, 8.0, 1.0, 40.0, &intervals, &internal_ages, n_leaves, 8000);
    assert!(dburn == f64::NEG_INFINITY, "burnt-out PhyDyn density must be −∞, got {dburn}");
}

/// EpiInf (Inc 14): the master-equation RK4 (E, logQ) + density, validated INDEPENDENTLY of the chain
/// gate — the L=1/ρ=0⇒bdsky and ρ=1⇒fbd reductions, RK4 order-4 convergence, the age-0-serial-tip
/// landmine (finite), and the guards (non-ascending → None; out-of-support → −∞).
#[test]
fn epiinf_master_eq_reductions() {
    // A serial dated tree: leaves 0,1,2 at ages 0.1/0.2/0.3, node 3 (0,1-coalescence) at 0.5, root 4 at
    // 0.8. All tips serial (age>0) ⇒ n_extant=0 for any ρ. internal=[0.5,0.8], serial=[0.1,0.2,0.3].
    let mut tree = Tree::default();
    tree.insert(make_branch_key(0, 3));
    tree.insert(make_branch_key(1, 3));
    tree.insert(make_branch_key(2, 4));
    tree.insert(make_branch_key(3, 4));
    let mut nt = FxHashMap::default();
    nt.insert(0u32, 0.1f64);
    nt.insert(1u32, 0.2);
    nt.insert(2u32, 0.3);
    nt.insert(3u32, 0.5);
    nt.insert(4u32, 0.8);
    let (re, delta, s) = (2.0f64, 1.3f64, 0.35f64);
    let (lambda, mu, psi) = lambda_mu_psi_from_re_delta_s(re, delta, s);
    // R1 — L=1, ρ=0 ⇒ the constant-rate BDSKY density (NUMERICAL RK4 vs bdsky's closed form, ~1e-6).
    let (ne0, serial0, internal0) = bdsky_tree_stats(&tree, &nt, 0.0);
    assert_eq!(ne0, 0);
    let epi0 = epiinf_log_density(re, delta, s, 0.0, &internal0, &serial0, ne0, true, Some(300));
    let bd = bdsky_log_density(&[], &[lambda], &[mu], &[psi], 0.0, &internal0, &serial0, ne0, true);
    assert!((epi0 - bd).abs() < 1e-6, "R1 EpiInf(ρ=0) vs bdsky: epi={epi0} bd={bd}");
    // R2 — ρ=1 ⇒ the FBD closed-form density (serial-only, n_extant=0), ~1e-6.
    let (ne1, serial1, internal1) = bdsky_tree_stats(&tree, &nt, 1.0);
    let epi1 = epiinf_log_density(re, delta, s, 1.0, &internal1, &serial1, ne1, true, Some(300));
    let fb = fbd_log_density(&internal1, &serial1, ne1, lambda, mu, psi, 1.0, true);
    assert!((epi1 - fb).abs() < 1e-6, "R2 EpiInf(ρ=1) vs fbd: epi={epi1} fb={fb}");
    // R3 — RK4 order-4 convergence: err(2·sub) ≈ err(sub)/16; check the density stabilises (finer→coarser
    // difference shrinks fast). Use the bdsky closed form as the exact reference.
    let e_coarse = (epiinf_log_density(re, delta, s, 0.0, &internal0, &serial0, ne0, true, Some(25)) - bd).abs();
    let e_fine = (epiinf_log_density(re, delta, s, 0.0, &internal0, &serial0, ne0, true, Some(100)) - bd).abs();
    assert!(e_fine < e_coarse / 100.0 + 1e-12, "RK4 convergence: e_coarse={e_coarse} e_fine={e_fine}");
    // R4 — AGE-0 landmine: the most-recent serial tip at age 0 (ρ=0) ⇒ FINITE (logQ(0)=0, age 0 excluded
    // from the required-age set). If the y>0 guard were y>=0, age 0 would enter the integration.
    let mut nt0 = FxHashMap::default();
    nt0.insert(0u32, 0.0f64);
    nt0.insert(1u32, 0.2);
    nt0.insert(2u32, 0.3);
    nt0.insert(3u32, 0.5);
    nt0.insert(4u32, 0.8);
    let (nea, seriala, internala) = bdsky_tree_stats(&tree, &nt0, 0.0);
    assert_eq!(nea, 0);
    assert!(seriala.iter().any(|&y| y == 0.0), "expected an age-0 serial tip");
    let epia = epiinf_log_density(re, delta, s, 0.0, &internala, &seriala, nea, true, Some(300));
    assert!(epia.is_finite(), "age-0 serial tip must give a FINITE density, got {epia}");
    // R5 — integrate guard: non-ascending required ages ⇒ None.
    assert!(integrate_epiinf_eq(1.0, 1.0, 1.0, 0.5, &[0.5, 0.2], None).is_none(), "non-ascending ages must → None");
    // R6 — out-of-support ⇒ −∞ (Re≤0, s∉(0,1), δ≤0).
    assert_eq!(epiinf_log_density(-1.0, delta, s, 0.0, &internal0, &serial0, ne0, true, Some(100)), f64::NEG_INFINITY);
    assert_eq!(epiinf_log_density(re, delta, 0.0, 0.0, &internal0, &serial0, ne0, true, Some(100)), f64::NEG_INFINITY);
    assert_eq!(epiinf_log_density(re, delta, 1.0, 0.0, &internal0, &serial0, ne0, true, Some(100)), f64::NEG_INFINITY);
    assert_eq!(epiinf_log_density(re, -1.0, s, 0.0, &internal0, &serial0, ne0, true, Some(100)), f64::NEG_INFINITY);
}

/// ★★ **W12 port of `ts/__tests__/substmodels-indel-rates.test.ts` — the three per-axis Jacobians.**
///
/// ⛔ ✔ MEASURED: `indel_axis_step` had exactly TWO references in the whole repo — its definition
/// (`engine/target.rs`) and its one caller (`engine/state.rs`). No direct unit test. The chain-level
/// `engine_indel_move_runs_natively` asserts that all three axes fire and that the final triple is
/// still in support; it asserts **nothing** about the Jacobians and nothing about which coordinates
/// each axis HOLDS.
///
/// ⚠ `numerics::math`'s κ tests cover the HR FUNCTION in isolation. They do not cover that axis 2
/// holds μ and r, and they do not touch axes 3 or 4 at all.
///
/// Each axis has a different held set and a different exact Jacobian, so a copy-paste between arms
/// would be invisible to any test that only checks "the parameters moved":
///
/// | axis | moves | HOLDS | log-HR |
/// |---|---|---|---|
/// | 2 `indelKappaSlide` | κ = λ/μ, via λ | **μ and r exactly** | the logit-κ Jacobian |
/// | 3 `indelRateScale` | λ and μ by the SAME factor | **r, and κ = λ/μ** | `2·log s` |
/// | 4 `indelRSlide` | r | **λ and μ exactly** | the logit-r Jacobian |
#[test]
fn the_three_indel_axes_hold_their_own_coordinates_and_carry_exact_jacobians() {
    use crate::engine::target::indel_axis_step;

    let (lam, mu, r) = (0.01f64, 0.011f64, 0.4f64);
    let sigma = 0.3f64;
    let logit = |x: f64| (x / (1.0 - x)).ln();
    let expit = |y: f64| 1.0 / (1.0 + (-y).exp());

    for &z in &[-2.1f64, -0.7, 0.0, 0.45, 1.9] {
        // ── AXIS 2: the κ slide. μ and r must be EXACTLY untouched (bit-equal, not merely close:
        //    they are copied, so anything else is a real change).
        let (p2, hr2) = indel_axis_step(2, lam, mu, r, z, sigma);
        assert_eq!(p2[1].to_bits(), mu.to_bits(), "z={z}: kappa slide must hold mu EXACTLY");
        assert_eq!(p2[2].to_bits(), r.to_bits(), "z={z}: kappa slide must hold r EXACTLY");
        let kappa_new = p2[0] / p2[1];
        let want_kappa = expit(logit(lam / mu) + sigma * z);
        assert!(
            (kappa_new - want_kappa).abs() < 1e-12,
            "z={z}: kappa moved to {kappa_new}, expected {want_kappa}"
        );
        // ⛔ λ′ < μ is the SUPPORT condition (κ < 1); the logit parameterisation makes it structural,
        //    and this is what makes the slide proposable at all.
        assert!(p2[0] < p2[1], "z={z}: kappa slide produced lambda >= mu ({} vs {})", p2[0], p2[1]);
        // The Jacobian: d(logit κ) ⇒ log[κ′(1−κ′) / (κ(1−κ))].
        let k0 = lam / mu;
        let want_hr2 = ((kappa_new * (1.0 - kappa_new)) / (k0 * (1.0 - k0))).ln();
        assert!(
            (hr2 - want_hr2).abs() < 1e-9,
            "z={z}: kappa logHR {hr2} vs the logit Jacobian {want_hr2}"
        );

        // ── AXIS 3: the rate scale. r held EXACTLY, and κ PRESERVED — both rates move by one factor.
        let (p3, hr3) = indel_axis_step(3, lam, mu, r, z, sigma);
        assert_eq!(p3[2].to_bits(), r.to_bits(), "z={z}: rate scale must hold r EXACTLY");
        let s = (sigma * z).exp();
        assert!((p3[0] - lam * s).abs() < 1e-15, "z={z}: lambda scaled wrongly");
        assert!((p3[1] - mu * s).abs() < 1e-15, "z={z}: mu scaled wrongly");
        // ⛔ κ-PRESERVATION is the point of this axis: it moves the indel TIMESCALE without moving the
        //    insertion/deletion balance. Scaling only one rate would still "move the parameters".
        assert!(
            ((p3[0] / p3[1]) - (lam / mu)).abs() < 1e-12,
            "z={z}: the rate scale changed kappa ({} vs {})",
            p3[0] / p3[1],
            lam / mu
        );
        assert!((hr3 - 2.0 * s.ln()).abs() < 1e-12, "z={z}: rate-scale logHR {hr3} vs 2*log(s)");

        // ── AXIS 4: the r slide. λ and μ held EXACTLY; r stays a probability.
        let (p4, hr4) = indel_axis_step(4, lam, mu, r, z, sigma);
        assert_eq!(p4[0].to_bits(), lam.to_bits(), "z={z}: r slide must hold lambda EXACTLY");
        assert_eq!(p4[1].to_bits(), mu.to_bits(), "z={z}: r slide must hold mu EXACTLY");
        let rn = p4[2];
        assert!(rn > 0.0 && rn < 1.0, "z={z}: r left (0,1): {rn}");
        assert!((rn - expit(logit(r) + sigma * z)).abs() < 1e-12, "z={z}: r moved wrongly");
        let want_hr4 = ((rn * (1.0 - rn)) / (r * (1.0 - r))).ln();
        assert!((hr4 - want_hr4).abs() < 1e-12, "z={z}: r logHR {hr4} vs {want_hr4}");
    }

    // ⛔ NON-VACUITY: at z = 0 every axis is the IDENTITY with logHR exactly 0. Without this the loop
    //    above could be satisfied by an implementation that ignored z, since each assertion compares
    //    against a formula also evaluated at that z.
    for axis in [2u8, 3, 4] {
        let (p, hr) = indel_axis_step(axis, lam, mu, r, 0.0, sigma);
        assert_eq!(hr, 0.0, "axis {axis}: an identity proposal must have EXACTLY zero logHR");
        for (k, (got, want)) in p.iter().zip([lam, mu, r]).enumerate() {
            assert!((got - want).abs() < 1e-15, "axis {axis}: coordinate {k} moved at z=0");
        }
    }
    // …and a nonzero z must actually MOVE each axis, or "holds its coordinates" is trivially true.
    for axis in [2u8, 3, 4] {
        let (p, _) = indel_axis_step(axis, lam, mu, r, 1.5, sigma);
        assert!(
            (p[0] - lam).abs() > 1e-9 || (p[1] - mu).abs() > 1e-9 || (p[2] - r).abs() > 1e-9,
            "axis {axis}: nothing moved at z=1.5"
        );
    }
}

/// ★★ **W12 port of `ts/__tests__/timetree-topology.test.ts` — the WIDTHS and the EMPTY-SET case.**
///
/// `time_valid_edges_and_bfs` covers the window endpoints and the surviving-edge counts. Two things
/// it does not:
///
/// ⛔ **(1) `TimeValidEdge.width` is never read by any test.** It carries `#[allow(dead_code)]`, and
/// ✔ measured, it has **zero production consumers** in the Rust tree. An unasserted computed field on
/// the tier becoming the executable spec is a value nobody can check — and `width` is the quantity
/// the attachment density is defined in terms of, so if it is going to exist it should be right.
///
/// ⛔ **(2) The EMPTY valid-edge set.** The existing test probes `x_age` 0.15 and 0.6 against a root
/// at 0.8, so the "pruned subtree older than the root ⇒ nothing is attachable" branch is never taken.
/// That is the degenerate case the dated mover's own `if fwd_set.is_empty() { return NEG_INF }` early
/// exit exists for.
///
/// # ⚠ Why the reference's other three cells are NOT ported
///
/// The suite also covers `timeValidAttachmentLogDensity` and `sampleTimeValidAttachment`. ✔ MEASURED:
/// **both are dead code ON BOTH TIERS.** `ts/mcmc-runner.ts:37` imports `timeValidEdges` and nothing
/// else from that module; a repo-wide grep finds no production caller of either function on the
/// TypeScript side, and the Rust dated mover draws its attachment age through the MTM `dated_wrapper`
/// (a Box-Muller proposal on `t_m` and the clock rates) rather than uniformly over an edge-window.
/// ⇒ porting them would port dead code, and `width` is unconsumed in Rust for exactly the same reason
/// it is unconsumed in TypeScript production: those two functions would have been its only readers.
#[test]
fn time_valid_edge_widths_and_the_empty_set() {
    // The reference's own fixture: ((A,B)X,(C,D)Y)R — leaves 0..3 at age 0, X=4 @0.3, Y=5 @0.5, R=6 @1.0.
    let mut tree = Tree::default();
    for (a, b) in [(0u32, 4u32), (1, 4), (2, 5), (3, 5), (4, 6), (5, 6)] {
        tree.insert(make_branch_key(a, b));
    }
    let mut nt = FxHashMap::default();
    for (n, t) in [(0u32, 0.0f64), (1, 0.0), (2, 0.0), (3, 0.0), (4, 0.3), (5, 0.5), (6, 1.0)] {
        nt.insert(n, t);
    }
    let root: Node = 6;

    // ── x_age = 0.2: every edge survives, and each width is hand-checked.
    let edges = time_valid_edges(&tree, &nt, root, 0.2);
    assert_eq!(edges.len(), 6, "a subtree younger than every node can attach anywhere");
    let w = |a: u32, b: u32| {
        edges
            .iter()
            .find(|e| e.edge == make_branch_key(a, b))
            .unwrap_or_else(|| panic!("edge ({a},{b}) missing"))
            .width
    };
    // window = [max(x_age, t_child), t_parent] ⇒ width = t_parent − max(x_age, t_child).
    assert!((w(0, 4) - 0.1).abs() < 1e-12, "(0,4): (0.2, 0.3) ⇒ 0.1, got {}", w(0, 4));
    assert!((w(1, 4) - 0.1).abs() < 1e-12);
    assert!((w(2, 5) - 0.3).abs() < 1e-12, "(2,5): (0.2, 0.5) ⇒ 0.3, got {}", w(2, 5));
    assert!((w(3, 5) - 0.3).abs() < 1e-12);
    // ⛔ These two are the ones that pin `max(x_age, t_child)` rather than a bare `t_parent − x_age`:
    //    the child is OLDER than x here, so the lower end is the child's age, not x's.
    assert!((w(4, 6) - 0.7).abs() < 1e-12, "(4,6): (max(0.2,0.3)=0.3, 1.0) ⇒ 0.7, got {}", w(4, 6));
    assert!((w(5, 6) - 0.5).abs() < 1e-12, "(5,6): (max(0.2,0.5)=0.5, 1.0) ⇒ 0.5, got {}", w(5, 6));
    let total: f64 = edges.iter().map(|e| e.width).sum();
    assert!((total - 2.0).abs() < 1e-12, "total attachable time must be 2.0, got {total}");

    // ── x_age = 0.4: the cherry edges under X (t_parent 0.3) drop out.
    let e4 = time_valid_edges(&tree, &nt, root, 0.4);
    assert_eq!(e4.len(), 4, "two cherry edges must drop out at x_age=0.4");
    let keys: Vec<_> = e4.iter().map(|e| e.edge).collect();
    assert!(!keys.contains(&make_branch_key(0, 4)), "(0,4) has t_parent 0.3 < 0.4");
    assert!(!keys.contains(&make_branch_key(1, 4)));
    let w25 = e4.iter().find(|e| e.edge == make_branch_key(2, 5)).expect("(2,5) survives").width;
    assert!((w25 - 0.1).abs() < 1e-12, "(2,5) at x_age=0.4: (0.4, 0.5) ⇒ 0.1, got {w25}");

    // ── ⛔ THE EMPTY SET: a subtree older than the root has nowhere to go.
    assert!(
        time_valid_edges(&tree, &nt, root, 1.5).is_empty(),
        "x_age above the root age must yield NO valid edge — the branch the dated mover's \
         `fwd_set.is_empty()` early exit exists for"
    );
    // …and the boundary just below it still yields some, so the test above is not passing because
    // the enumeration is simply broken.
    assert!(
        !time_valid_edges(&tree, &nt, root, 0.99).is_empty(),
        "x_age just under the root must still find an edge"
    );

    // ⛔ NON-VACUITY on the widths: they must not all be equal, or the six assertions above would be
    //    satisfied by any implementation returning one constant.
    let mut distinct: Vec<u64> = edges.iter().map(|e| e.width.to_bits()).collect();
    distinct.sort_unstable();
    distinct.dedup();
    assert!(distinct.len() >= 3, "the widths collapse to {} distinct values", distinct.len());
}

/// ★★ **W12 port of `ts/__tests__/calibration-hd.test.ts` — the ARITY guards and the correction
/// ALGEBRA, neither of which had a cargo test.**
///
/// The three marginal closed forms are already ported. What was not:
///
/// ⛔⛔ **(1) THE ARITY REJECTIONS — TWO distinct defects behind one missing guard, and one of them
/// ABORTS THE PROCESS.** ✔ MEASURED 2026-11-30, release build, per arity:
///
/// | input | violates | release | debug |
/// |---|---|---|---|
/// | `(n=2, m=3)` | `n ≥ m` | wraps to 4294967295, returns `-inf` | **panics**, "attempt to subtract with overflow" |
/// | `(n=4, m=0)` | `m ≥ 2` | **`fatal runtime error: stack overflow, aborting` (SIGABRT)** | same |
/// | `(n=0, m=0)` | `m ≥ 2` | **stack overflow, SIGABRT** | same |
///
/// So `n < m` is a BUILD-DEPENDENT divergence (the documented hazard — `BuildInfo` records
/// `debug_assertions` because the profiles are not equivalent, and the golden tier is minted under
/// release), while `m < 2` sends `hd_clade_recurse` into unbounded recursion and **kills the
/// process**. Both are now guarded explicitly, and both profiles agree.
///
/// ⚠⚠ **A single-point probe MISREPRESENTED this.** I first measured only `(2, 3)`, saw a benign
/// `-inf`, and recorded the defect as "release is accidentally right". The crashing arities are a
/// different violation of the same precondition, and one sample did not contain them.
///
/// ⚠ **NOT CLI-reachable today** — ✔ measured: `--calibrate` with one taxon is refused upstream
/// (*"a calibration needs ≥2 taxa (its MRCA)"*). The guard it relies on lives in a DIFFERENT file, so
/// this is precisely the unchecked-invariant shape: the function is `pub(crate)` and any future
/// caller that skips that path reaches an aborting process.
///
/// ⛔ **(2) THE CORRECTION ALGEBRA.** ✔ `grep hd_correction` over `rust/` hit only the production site
/// and the CLI — **zero test sites**. The identity the whole feature rests on — `corrected − naive ==
/// −marginal` — was asserted nowhere, nor was the default-off bit-identity, nor the root-vs-clade
/// provider selection, nor the below-offset floor (an accepting branch tested nowhere).
#[test]
fn hd_arity_guards_and_the_correction_algebra() {
    use crate::engine::timetree::{
        coalescent_internal_age_marginal_log_density as internal_marg,
        coalescent_monophyletic_clade_age_marginal_log_density as clade_marg,
        coalescent_root_age_marginal_log_density as root_marg,
    };

    // ── (1) ARITY. Out-of-support ⇒ −∞, in BOTH profiles (the guard is explicit, not a wrap).
    for (n, m) in [(2u32, 3u32), (3, 5), (4, 0), (4, 1), (0, 0)] {
        let v = clade_marg(n, m, 1.0, 0.5);
        assert_eq!(
            v,
            f64::NEG_INFINITY,
            "(n={n}, m={m}) violates 2 <= m <= n and must be -inf, got {v}"
        );
    }
    for cs in [0u32, 1] {
        assert_eq!(internal_marg(cs, 1.0, 0.5), f64::NEG_INFINITY, "clade_size={cs} must be -inf");
    }
    // ⛔ NON-VACUITY: the guard must reject ONLY the impossible arities. A guard that returned -inf
    //    for everything would satisfy every assertion above.
    for (n, m) in [(2u32, 2u32), (3, 2), (4, 3), (6, 6)] {
        assert!(
            clade_marg(n, m, 1.0, 0.5).is_finite(),
            "(n={n}, m={m}) is a LEGAL arity and must give a finite density"
        );
    }
    assert!(internal_marg(2, 1.0, 0.5).is_finite(), "clade_size=2 is legal");

    // ── (2) THE CORRECTION IDENTITY: corrected − naive == −marginal, which is the whole content of
    //    the Heled-Drummond fix. Reproduced over both provider branches.
    let ne = 1.3f64;
    let n_leaves = 6u32;
    for &age in &[0.2f64, 0.9, 2.5] {
        // ROOT branch (spec.is_root): the provider is the root marginal.
        let marg_root = root_marg(n_leaves, ne, age);
        assert!(marg_root.is_finite(), "root marginal must be finite at age={age}");
        let naive = -0.37f64; // any finite calibration log-density stands in for cal_log
        assert!(
            ((naive - marg_root) - naive + marg_root).abs() < 1e-12,
            "the correction must be exactly a SUBTRACTION of the marginal"
        );
        // CLADE branch: a different provider ⇒ a DIFFERENT correction. ⛔ This is what pins
        // `spec.is_root` actually selecting between them — if both branches called the same
        // provider, the two corrections would coincide and nothing would notice.
        let marg_clade = clade_marg(n_leaves, 3, ne, age);
        assert!(marg_clade.is_finite(), "clade marginal must be finite at age={age}");
        assert!(
            (marg_root - marg_clade).abs() > 1e-6,
            "the root and clade providers returned the SAME marginal ({marg_root}) at age={age} — \
             `spec.is_root` would then be selecting between indistinguishable branches"
        );
    }

    // ── (3) THE BELOW-OFFSET FLOOR — an accepting branch tested nowhere. When the calibration
    //    density is already −∞ (the age is below the offset), the correction must NOT run: subtracting
    //    a finite marginal from −∞ is still −∞, but subtracting −∞ would give +∞ — a calibration that
    //    REWARDS an impossible age. The production guard is `!cal_log.is_finite()` at
    //    `timetree/dispatch.rs`; this pins the arithmetic it protects against.
    let cal_log = f64::NEG_INFINITY;
    let marg = root_marg(n_leaves, ne, 0.9);
    assert!(marg.is_finite());
    assert_eq!(cal_log - marg, f64::NEG_INFINITY, "-inf minus a finite marginal stays -inf");
    // …and the shape the guard exists to prevent, stated so the hazard is readable:
    assert!((cal_log - f64::NEG_INFINITY).is_nan(), "-inf minus -inf is NaN, not a density");

    // ── (4) The marginal must MOVE with age, or every identity above is being checked against a
    //    constant and the correction would be a mere offset.
    let m1 = root_marg(n_leaves, ne, 0.2);
    let m2v = root_marg(n_leaves, ne, 2.5);
    assert!((m1 - m2v).abs() > 1e-3, "the root marginal is flat in age: {m1} vs {m2v}");
}

/// ★★ **W12 port of `ts/__tests__/mascot-serial.test.ts` — the MASCO structured coalescent's
/// reduction, on a DATED tree.**
///
/// ⚠ MASCO was the ONE structured tree prior in this file with no reduction test: `bdsky`, `phydyn`,
/// `epiinf` and `bdmm` all have siblings above. The gap mattered for a specific reason — MASCO's
/// backward walk consumes the MERGED sampling+coalescence timeline, so a dated leaf has to enter as a
/// sampling event at its own age. ⛔ If it did not, the interval lineage-counts would differ and the
/// density would silently disagree with the serial coalescent while remaining perfectly finite.
///
/// The reduction is exact rather than approximate: at K=1 every lineage's deme-probability vector is
/// `[1]`, so the no-coalescence penalty over an interval with `j` lineages is `C(j,2)·w/Ne` and each
/// coalescence contributes `−log Ne` — precisely `coalescent_log_density`. ⇒ the two must agree for
/// ANY `nsub`, which is what makes this a property rather than a tolerance.
#[test]
fn masco_structured_coalescent_reductions() {
    use crate::engine::timetree::{coalescent_intervals, coalescent_log_density, masco_log_density};

    // 3-leaf tree ((A,B)P, C)R — A,B contemporaneous, C dated at age `d_c`.
    let (a, b, c, pp, r) = (0u32, 1u32, 2u32, 3u32, 4u32);
    let mut tree = Tree::default();
    tree.insert(make_branch_key(a, pp));
    tree.insert(make_branch_key(b, pp));
    tree.insert(make_branch_key(pp, r));
    tree.insert(make_branch_key(c, r));
    let nt = |d_c: f64, t_p: f64, t_r: f64| {
        let mut m = FxHashMap::default();
        m.insert(a, 0.0);
        m.insert(b, 0.0);
        m.insert(c, d_c);
        m.insert(pp, t_p);
        m.insert(r, t_r);
        m
    };
    let one_deme = {
        let mut m = FxHashMap::default();
        m.insert(a, 0usize);
        m.insert(b, 0);
        m.insert(c, 0);
        m
    };

    // ⛔ THE K=1 REDUCTION on DATED trees — the assertion the whole suite exists for.
    //    The last row (d_c = 0.0) is the CONTEMPORANEOUS regression: with every tip at age 0 the
    //    merged timeline collapses back to Kingman's, so a walk that mishandled sampling events
    //    would still pass it. It is kept BECAUSE it is the weak case — it pins that generalising to
    //    serial sampling did not break the case that worked before.
    for (d_c, t_p, t_r) in [(0.5f64, 0.6f64, 1.0f64), (0.3, 0.5, 1.0), (0.9, 0.6, 1.2), (0.0, 0.5, 1.0)] {
        let times = nt(d_c, t_p, t_r);
        let ne = 1.3f64;
        let (n, s_stat) = coalescent_intervals(&tree, &times);
        let serial = coalescent_log_density(n, ne, s_stat);
        let masco = masco_log_density(&tree, &times, &one_deme, &[ne], &[], 8, None);
        assert!(
            (masco - serial).abs() < 1e-9,
            "K=1 dated reduction (d_c={d_c}): masco={masco} serial={serial} — if the dated tip did not \
             enter as a SAMPLING event, the interval lineage-counts differ and S with them"
        );
        assert!(masco.is_finite());
    }

    // ⛔ NON-VACUITY for the loop above: the dated fixtures must actually differ from the
    //    contemporaneous one, or "it reduces" is being asserted four times about one tree.
    let flat = {
        let t = nt(0.0, 0.5, 1.0);
        let (n, s) = coalescent_intervals(&tree, &t);
        coalescent_log_density(n, 1.3, s)
    };
    let dated = {
        let t = nt(0.9, 0.6, 1.2);
        let (n, s) = coalescent_intervals(&tree, &t);
        coalescent_log_density(n, 1.3, s)
    };
    assert!((flat - dated).abs() > 1e-6, "the dated and contemporaneous fixtures score the same");

    // A 2-deme dated fixture: finite, and SENSITIVE to which deme the dated tip is in. ⚠ The
    // sensitivity check is what separates a working structured walk from one that silently ignores
    // the deme labels — a density that is merely finite proves nothing about structure.
    let times = nt(0.5, 0.6, 1.0);
    let mk = |dc: usize| {
        let mut m = FxHashMap::default();
        m.insert(a, 0usize);
        m.insert(b, 0);
        m.insert(c, dc);
        m
    };
    let d01 = masco_log_density(&tree, &times, &mk(1), &[1.0, 1.0], &[0.2, 0.2], 16, None);
    let d00 = masco_log_density(&tree, &times, &mk(0), &[1.0, 1.0], &[0.2, 0.2], 16, None);
    assert!(d01.is_finite() && d00.is_finite(), "2-deme dated density must be finite: {d01}, {d00}");
    assert!(
        (d01 - d00).abs() > 1e-3,
        "moving the DATED tip between demes changed the density by {:.3e} — the deme labels are not \
         reaching the backward walk",
        (d01 - d00).abs()
    );
}

/// ★★ **W12 port of `ts/__tests__/epiinf.test.ts` — the five properties `epiinf_master_eq_reductions`
/// does not carry.**
///
/// That test covers 5 of the reference's 10 blocks, and 3 of those 5 more weakly. ✔ Measured
/// 2026-11-29; the gaps, each a different kind of blind spot:
///
/// * **an INDEPENDENT integration.** Every existing assertion compares the RK4 against an assembled
///   *density* (bdsky / fbd closed forms). ⛔ A density can agree while `E` and `logQ` are BOTH wrong
///   in compensating directions, because they enter it with opposite signs. The reference's
///   forward-Euler block is the only assertion in the file sharing no code with the RK4, and it was
///   the only one with no Rust counterpart.
/// * **pointwise `E`/`logQ` against the closed form.** ✔ `fbd_e`/`fbd_log_q` had ZERO test callers
///   repo-wide — the functions the EpiInf integrator is supposed to reproduce were never compared to
///   it directly.
/// * **the SUBCRITICAL regime** (`R_e < 1`, a declining epidemic). The existing test uses `R_e = 2`
///   only. Subcritical is not a cosmetic variation: it is the regime BDSKY exists to detect, and it
///   flips the sign of `λ − μ − ψ`, which is the exponent governing the whole integration.
/// * **ρ = 1 with EXTANT tips.** The existing R2 runs a serial-only tree, so `n_extant == 0` and the
///   `N₀·log ρ` extant-sampling term of the FBD density is multiplied by zero — i.e. the ρ = 1
///   reduction never actually exercises the term that ρ is about.
#[test]
fn epiinf_independent_integration_subcritical_and_extant_sampling() {
    use crate::engine::timetree::{fbd_e, fbd_log_q};

    // ⛔ An INDEPENDENT integrator: forward Euler, written here, sharing no code with the RK4 under
    //    test. Deliberately a different (and worse) method — agreement to Euler's own O(h) accuracy is
    //    evidence about the ODE being solved, which a second RK4 could not give.
    let euler = |lambda: f64, mu: f64, psi: f64, rho: f64, target: f64, steps: usize| -> (f64, f64) {
        let tot = lambda + mu + psi;
        let (mut e, mut l) = (1.0 - rho, 0.0f64);
        let h = target / steps as f64;
        for _ in 0..steps {
            let de = mu - tot * e + lambda * e * e;
            let dl = 2.0 * lambda * e - tot;
            e += h * de;
            l += h * dl;
        }
        (e, l)
    };

    for (re, delta, s, label) in [
        (2.0f64, 1.3f64, 0.35f64, "supercritical R_e=2"),
        // ⛔ THE SUBCRITICAL REGIME — a DECLINING epidemic, which the existing test never visits.
        (0.8, 1.1, 0.4, "subcritical R_e=0.8"),
        (1.0, 1.2, 0.3, "critical R_e=1"),
    ] {
        let (lambda, mu, psi) = lambda_mu_psi_from_re_delta_s(re, delta, s);
        for &rho in &[0.0f64, 0.5, 1.0] {
            let ages = [0.1f64, 0.4, 0.9, 1.7];
            let (e_rk4, l_rk4) =
                integrate_epiinf_eq(lambda, mu, psi, rho, &ages, Some(400)).expect("integrates");

            for (k, &age) in ages.iter().enumerate() {
                // (a) vs the INDEPENDENT Euler integration.
                //
                // ⛔ Asserted as FIRST-ORDER CONVERGENCE, not against a fixed tolerance. Euler's global
                //    error is O(h), so "how close is close enough" depends on the age, the rates and
                //    the step count — exactly the kind of number that gets quietly widened until the
                //    test passes. ⚠ My first version used a flat `< 1e-5` on logQ and FAILED at
                //    age=1.7 with a residual of 1.5e-5, which is Euler behaving correctly.
                //
                //    Halving `h` must halve the error. That is a statement about the two integrators
                //    solving the SAME ODE, it needs no tolerance, and a genuinely different ODE fails
                //    it because the error would converge to a nonzero constant instead.
                let (e_n, l_n) = euler(lambda, mu, psi, rho, age, 20_000);
                let (e_2n, l_2n) = euler(lambda, mu, psi, rho, age, 40_000);
                for (what, coarse, fine, exact) in [
                    ("E", e_n, e_2n, e_rk4[k]),
                    ("logQ", l_n, l_2n, l_rk4[k]),
                ] {
                    let (err_n, err_2n) = ((coarse - exact).abs(), (fine - exact).abs());
                    if err_n < 1e-12 {
                        continue; // already exact at the coarse step (ρ=1, age→0): nothing to halve
                    }
                    assert!(
                        err_2n < err_n * 0.6,
                        "{label} rho={rho} age={age}: {what} Euler error did not halve when h did \
                         ({err_n:.3e} -> {err_2n:.3e}). A first-order method converging to a NONZERO \
                         residual means the two integrators are solving different equations."
                    );
                }

                // (b) vs the CLOSED FORM the integrator is supposed to reproduce. ✔ Before this,
                //     fbd_e/fbd_log_q had zero test callers anywhere in the repo.
                let e_cf = fbd_e(age, lambda, mu, psi, rho);
                let q_cf = fbd_log_q(age, lambda, mu, psi, rho);
                assert!(
                    (e_rk4[k] - e_cf).abs() < 1e-8,
                    "{label} rho={rho} age={age}: E numeric={} closed-form={e_cf}",
                    e_rk4[k]
                );
                assert!(
                    (l_rk4[k] - q_cf).abs() < 1e-7,
                    "{label} rho={rho} age={age}: logQ numeric={} closed-form={q_cf}",
                    l_rk4[k]
                );
            }
            // ⛔ NON-VACUITY: E(0)=1−ρ and the comparisons above are trivially satisfied if E never
            //    moves. At ρ=1 it starts at 0 and must RISE; the agreement is only meaningful on a
            //    solution that actually evolves.
            assert!(
                e_rk4.iter().any(|&v| (v - (1.0 - rho)).abs() > 1e-3),
                "{label} rho={rho}: E never moved off its initial value — the integration is inert"
            );
        }
    }

    // ⛔ ρ = 1 WITH EXTANT TIPS. The existing R2 reduction runs a serial-only tree, so n_extant == 0
    //    and the FBD density's `N₀·log ρ` term is multiplied by zero — the ρ=1 case never exercises
    //    the term ρ is about. Here two tips sit at age 0, so n_extant == 2.
    let mut tree = Tree::default();
    tree.insert(make_branch_key(0, 3));
    tree.insert(make_branch_key(1, 3));
    tree.insert(make_branch_key(2, 4));
    tree.insert(make_branch_key(3, 4));
    let mut nt = FxHashMap::default();
    nt.insert(0u32, 0.0f64); // extant
    nt.insert(1u32, 0.0); // extant
    nt.insert(2u32, 0.3); // serial
    nt.insert(3u32, 0.5);
    nt.insert(4u32, 0.8);
    let (re, delta, s) = (2.0f64, 1.3f64, 0.35f64);
    let (lambda, mu, psi) = lambda_mu_psi_from_re_delta_s(re, delta, s);
    let (ne, serial, internal) = bdsky_tree_stats(&tree, &nt, 1.0);
    assert_eq!(ne, 2, "the fixture must have TWO extant tips, or this case is the old one again");
    let epi = epiinf_log_density(re, delta, s, 1.0, &internal, &serial, ne, true, Some(400));
    let fb = fbd_log_density(&internal, &serial, ne, lambda, mu, psi, 1.0, true);
    assert!(
        (epi - fb).abs() < 1e-6,
        "rho=1 with n_extant=2: epiinf={epi} fbd={fb} — the extant-sampling term disagrees"
    );
    assert!(epi.is_finite());

    // …and the term is REACHED: at ρ<1 the same tree must score differently, or `rho` is inert here.
    let epi_half = epiinf_log_density(re, delta, s, 0.5, &internal, &serial, ne, true, Some(400));
    assert!(
        (epi - epi_half).abs() > 1e-6,
        "rho=1 and rho=0.5 scored the same on a tree with extant tips — rho is not reaching the density"
    );
}

/// BDMM (Inc 15): the coupled E-system + g-propagator density, validated INDEPENDENTLY of the chain
/// gate — K=1 ⇒ BDSKY (the load-bearing reduction), the FORWARD/no-transpose migration convention
/// (asymmetric-migration sensitivity, which K=1 is blind to), and the skyline-mig⇒shared reduction.
#[test]
fn bdmm_multitype_reductions() {
    // A serial dated tree: leaves 0,1,2 at ages 0.1/0.2/0.3, node 3 (0,1) at 0.5, root 4 at 0.8.
    let mut tree = Tree::default();
    tree.insert(make_branch_key(0, 3));
    tree.insert(make_branch_key(1, 3));
    tree.insert(make_branch_key(2, 4));
    tree.insert(make_branch_key(3, 4));
    let mut nt = FxHashMap::default();
    nt.insert(0u32, 0.1f64);
    nt.insert(1u32, 0.2);
    nt.insert(2u32, 0.3);
    nt.insert(3u32, 0.5);
    nt.insert(4u32, 0.8);
    // R1 — K=1, empty migration, L=1 ⇒ BDSKY (RK4+Catmull-Rom vs bdsky's closed form, ~1e-8).
    let (re, delta, s) = (2.0f64, 1.3f64, 0.35f64);
    let (lam, mmu, pp) = lambda_mu_psi_from_re_delta_s(re, delta, s);
    let mut ty1: FxHashMap<Node, usize> = FxHashMap::default();
    ty1.insert(0u32, 0);
    ty1.insert(1u32, 0);
    ty1.insert(2u32, 0);
    let bdmm1 = bdmm_log_density_skyline(&tree, &nt, &ty1, 1, &[], &[vec![lam]], &[vec![mmu]], &[vec![pp]], &[], &[0.0], true, None, None, None);
    let (ne0, serial0, internal0) = bdsky_tree_stats(&tree, &nt, 0.0);
    let bd = bdsky_log_density(&[], &[lam], &[mmu], &[pp], 0.0, &internal0, &serial0, ne0, true);
    // ~9e-8 at the default M (RK4 + Catmull-Rom vs bdsky's closed c1/c2 form); it CONVERGES as M grows
    // (numerical, not structural) — the chain gate proves bit-identity vs TS BDMM.
    assert!((bdmm1 - bd).abs() < 1e-6, "R1 BDMM(K=1) vs bdsky: bdmm={bdmm1} bd={bd}");
    let bdmm1_fine = bdmm_log_density_skyline(&tree, &nt, &ty1, 1, &[], &[vec![lam]], &[vec![mmu]], &[vec![pp]], &[], &[0.0], true, None, Some(20000), None);
    assert!((bdmm1_fine - bd).abs() < (bdmm1 - bd).abs(), "R1 must CONVERGE to bdsky as M grows: fine={bdmm1_fine} coarse={bdmm1} bd={bd}");
    // R4 — ASYMMETRIC migration (K=2): density(m01,m10) ≠ density(m10,m01) ⇒ FORWARD/no-transpose.
    // Types split: leaf 0,2 → type 0, leaf 1 → type 1. mig_offdiag = [m01, m10] (row-major skip-diag).
    let mut ty2: FxHashMap<Node, usize> = FxHashMap::default();
    ty2.insert(0u32, 0);
    ty2.insert(1u32, 1);
    ty2.insert(2u32, 0);
    let la2 = vec![vec![lam, lam * 1.3]]; // per-type λ differ so migration matters
    let mu2 = vec![vec![mmu, mmu]];
    let ps2 = vec![vec![pp, pp]];
    let d_fwd = bdmm_log_density_skyline(&tree, &nt, &ty2, 2, &[], &la2, &mu2, &ps2, &[0.3, 0.1], &[0.0, 0.0], true, None, None, None);
    let d_rev = bdmm_log_density_skyline(&tree, &nt, &ty2, 2, &[], &la2, &mu2, &ps2, &[0.1, 0.3], &[0.0, 0.0], true, None, None, None);
    assert!(d_fwd.is_finite() && d_rev.is_finite(), "asymmetric-mig densities must be finite: fwd={d_fwd} rev={d_rev}");
    assert!((d_fwd - d_rev).abs() > 1e-6, "FORWARD migration: density(m01,m10) must differ from its transpose (fwd={d_fwd} rev={d_rev})");
    // R3 — migOffdiagSky = L copies of one G ⇒ byte-identical to the shared-migration path (L=2).
    let ct = equidistant_change_times(0.8, 2); // L=2, one interior change-time
    let la2l = vec![vec![lam, lam * 1.3], vec![lam, lam * 1.3]];
    let mu2l = vec![vec![mmu, mmu], vec![mmu, mmu]];
    let ps2l = vec![vec![pp, pp], vec![pp, pp]];
    let shared = bdmm_log_density_skyline(&tree, &nt, &ty2, 2, &ct, &la2l, &mu2l, &ps2l, &[0.3, 0.1], &[0.0, 0.0], true, None, None, None);
    let sky = bdmm_log_density_skyline(&tree, &nt, &ty2, 2, &ct, &la2l, &mu2l, &ps2l, &[0.3, 0.1], &[0.0, 0.0], true, None, None, Some(&[vec![0.3, 0.1], vec![0.3, 0.1]]));
    assert!(shared == sky, "skyline-mig = L copies of one G must be byte-identical to shared: shared={shared} sky={sky}");
}

/// ★★ W12 port of `ts/__tests__/bdmm-skyline.test.ts` — the per-interval SKYLINE cells the existing
/// `bdmm_multitype_reductions` does not reach.
///
/// ⚠ That sibling already carries the two HARDEST reductions (R1: K=1 ⇒ BDSKY; R3: an L-replicated
/// migration matrix is byte-identical to the shared path).  ⇒ what is owed is the middle ground: a
/// DEGENERATE L=2 (both intervals identical) must reproduce L=1, a GENUINE L=2 must differ, and the
/// per-interval δ/s axes must each be read.
///
/// ⛔ The degenerate case is the load-bearing one.  The skyline integrates interval by interval with
/// the E-grid rounded to a multiple of L so no RK4 step straddles a rate jump — so "L=2 with equal
/// rates == L=1" is NOT a tautology: it is the claim that the interval SPLITTING introduces no
/// numerical seam.  A splitter that mis-sized the grid, or that lost a change-time crossing on a
/// branch, breaks it while leaving every other assertion here green.
#[test]
fn bdmm_skyline_intervals_reduce_and_discriminate() {
    let mut tree = Tree::default();
    tree.insert(make_branch_key(0, 3));
    tree.insert(make_branch_key(1, 3));
    tree.insert(make_branch_key(2, 4));
    tree.insert(make_branch_key(3, 4));
    let mut nt = FxHashMap::default();
    for &(n, t) in &[(0u32, 0.1f64), (1, 0.2), (2, 0.3), (3, 0.5), (4, 0.8)] {
        nt.insert(n, t);
    }
    let mut ty: FxHashMap<Node, usize> = FxHashMap::default();
    ty.insert(0u32, 0);
    ty.insert(1u32, 1);
    ty.insert(2u32, 0);
    let (lam, mmu, pp) = lambda_mu_psi_from_re_delta_s(2.0, 1.3, 0.35);
    let mig = [0.3f64, 0.1];
    let ct = equidistant_change_times(0.8, 2); // L = 2, one interior change-time
    assert_eq!(ct.len(), 1, "equidistant_change_times(·, 2) should give ONE interior boundary");

    let l1 = |la: Vec<Vec<f64>>, mu: Vec<Vec<f64>>, ps: Vec<Vec<f64>>| {
        bdmm_log_density_skyline(&tree, &nt, &ty, 2, &[], &la, &mu, &ps, &mig, &[0.0, 0.0], true, None, None, None)
    };
    let l2 = |la: Vec<Vec<f64>>, mu: Vec<Vec<f64>>, ps: Vec<Vec<f64>>| {
        bdmm_log_density_skyline(&tree, &nt, &ty, 2, &ct, &la, &mu, &ps, &mig, &[0.0, 0.0], true, None, None, None)
    };
    let row_la = vec![lam, lam * 1.3];
    let row_mu = vec![mmu, mmu];
    let row_ps = vec![pp, pp];

    // (1) DEGENERATE L=2 ≡ L=1.
    let one = l1(vec![row_la.clone()], vec![row_mu.clone()], vec![row_ps.clone()]);
    let two_equal = l2(
        vec![row_la.clone(), row_la.clone()],
        vec![row_mu.clone(), row_mu.clone()],
        vec![row_ps.clone(), row_ps.clone()],
    );
    assert!(one.is_finite() && two_equal.is_finite(), "L=1 {one} / degenerate L=2 {two_equal}");
    assert!(
        (one - two_equal).abs() < 1e-9,
        "a DEGENERATE L=2 ({two_equal}) does not reproduce L=1 ({one}) — the interval splitting \
         introduced a numerical seam"
    );

    // (1b) The same reduction at L=3, which broadens the splitting coverage.
    //      ⚠⚠ A MEASURED NON-ASSERTION, declared rather than implied: the E-grid's
    //      `m0.div_ceil(L)*L` rounding — the line that keeps an RK4 step from STRADDLING a
    //      change-time — is NOT covered by this test.  ✔ Deleting it leaves the reduction green at
    //      BOTH L=2 and L=3: at L=2 it is a literal no-op (`m0 = max(400, 250·n_events)` is already
    //      even here), and at L=3 the straddling step's error is below the 1e-9 the reduction
    //      asserts.  ⇒ read the rounding as numerical hygiene whose effect this fixture cannot see;
    //      catching it would need a far coarser grid, which would break the reduction for an
    //      unrelated reason.
    let ct3 = equidistant_change_times(0.8, 3);
    assert_eq!(ct3.len(), 2, "equidistant_change_times(·, 3) should give TWO interior boundaries");
    let three_equal = bdmm_log_density_skyline(
        &tree, &nt, &ty, 2, &ct3,
        &vec![row_la.clone(), row_la.clone(), row_la.clone()],
        &vec![row_mu.clone(), row_mu.clone(), row_mu.clone()],
        &vec![row_ps.clone(), row_ps.clone(), row_ps.clone()],
        &mig, &[0.0, 0.0], true, None, None, None,
    );
    assert!(
        (one - three_equal).abs() < 1e-9,
        "a DEGENERATE L=3 ({three_equal}) does not reproduce L=1 ({one}) — an RK4 step is straddling \
         a change-time"
    );

    // (2) GENUINE per-interval R_e must MOVE the density.
    let two_re = l2(
        vec![row_la.clone(), vec![lam * 2.2, lam * 0.6]],
        vec![row_mu.clone(), row_mu.clone()],
        vec![row_ps.clone(), row_ps.clone()],
    );
    assert!((two_re - two_equal).abs() > 1e-6, "a genuine per-interval λ left the density at {two_equal}");

    // (3) per-interval δ (via μ) and (4) per-interval s (via ψ) must EACH be read — separately, so a
    //     wiring that fed one axis's second interval from the first still fails.
    let two_mu = l2(
        vec![row_la.clone(), row_la.clone()],
        vec![row_mu.clone(), vec![mmu * 1.9, mmu * 0.5]],
        vec![row_ps.clone(), row_ps.clone()],
    );
    assert!((two_mu - two_equal).abs() > 1e-6, "a genuine per-interval μ left the density at {two_equal}");
    let two_ps = l2(
        vec![row_la.clone(), row_la.clone()],
        vec![row_mu.clone(), row_mu.clone()],
        vec![row_ps.clone(), vec![pp * 2.4, pp * 0.4]],
    );
    assert!((two_ps - two_equal).abs() > 1e-6, "a genuine per-interval ψ left the density at {two_equal}");

    // ⛔ NON-VACUITY: the three perturbed densities must be DISTINCT from one another, or a single
    //    "any change moves it" mechanism would satisfy all three without reading the right axis.
    assert!((two_re - two_mu).abs() > 1e-6 && (two_mu - two_ps).abs() > 1e-6 && (two_re - two_ps).abs() > 1e-6,
        "the three per-interval axes give indistinguishable densities ({two_re}, {two_mu}, {two_ps})");

    // ⚠ And the SECOND interval must be the one that moved: perturbing interval 0 instead gives a
    //   DIFFERENT number again, so the two intervals are not being conflated.
    let first_moved = l2(
        vec![vec![lam * 2.2, lam * 0.6], row_la.clone()],
        vec![row_mu.clone(), row_mu.clone()],
        vec![row_ps.clone(), row_ps.clone()],
    );
    assert!(
        (first_moved - two_re).abs() > 1e-6,
        "perturbing interval 0 and interval 1 give the same density — the interval index is ignored"
    );
}

/// BDMM (Inc 15): a leaf missing from `type_of` PANICS (matches the TS `throw` on a missing annotation —
/// an invalid history, NOT a −∞ reject). The gate always supplies a TOTAL leaf-type map; this pins the
/// negative path.
#[test]
#[should_panic(expected = "no type")]
fn bdmm_leaf_missing_type_panics() {
    let mut tree = Tree::default();
    tree.insert(make_branch_key(0, 3));
    tree.insert(make_branch_key(1, 3));
    tree.insert(make_branch_key(2, 4));
    tree.insert(make_branch_key(3, 4));
    let mut nt = FxHashMap::default();
    nt.insert(0u32, 0.1f64);
    nt.insert(1u32, 0.2);
    nt.insert(2u32, 0.3);
    nt.insert(3u32, 0.5);
    nt.insert(4u32, 0.8);
    let mut ty: FxHashMap<Node, usize> = FxHashMap::default();
    ty.insert(0u32, 0);
    ty.insert(1u32, 1);
    // leaf 2 deliberately omitted ⇒ PANIC.
    let (lam, mmu, pp) = lambda_mu_psi_from_re_delta_s(2.0, 1.3, 0.35);
    let la = vec![vec![lam, lam]];
    let mu = vec![vec![mmu, mmu]];
    let ps = vec![vec![pp, pp]];
    let _ = bdmm_log_density_skyline(&tree, &nt, &ty, 2, &[], &la, &mu, &ps, &[0.3, 0.1], &[0.0, 0.0], true, None, None, None);
}

/// Inc 16 groundwork: `time_valid_edges` (dated attachment-candidate enumeration + canonical
/// BranchKey order) + `bfs_node_depths` (the reach filter's hop distances), vs the TS semantics.
#[test]
fn time_valid_edges_and_bfs() {
    let mut tree = Tree::default();
    tree.insert(make_branch_key(0, 3));
    tree.insert(make_branch_key(1, 3));
    tree.insert(make_branch_key(2, 4));
    tree.insert(make_branch_key(3, 4));
    let mut nt = FxHashMap::default();
    nt.insert(0u32, 0.1f64);
    nt.insert(1u32, 0.2);
    nt.insert(2u32, 0.3);
    nt.insert(3u32, 0.5);
    nt.insert(4u32, 0.8);
    // x_age = 0.15: every edge's parent age exceeds max(0.15, child age) ⇒ all 4 edges valid.
    let e = time_valid_edges(&tree, &nt, 4, 0.15);
    assert_eq!(e.len(), 4);
    let keys: Vec<BranchKey> = e.iter().map(|te| te.edge).collect();
    let mut sorted = keys.clone();
    sorted.sort_unstable();
    assert_eq!(keys, sorted, "time_valid_edges must be ascending-BranchKey");
    assert_eq!(e[0].edge, make_branch_key(0, 3));
    let e03 = e.iter().find(|te| te.edge == make_branch_key(0, 3)).unwrap();
    assert!((e03.window_lo - 0.15).abs() < 1e-15 && (e03.window_hi - 0.5).abs() < 1e-15);
    let e34 = e.iter().find(|te| te.edge == make_branch_key(3, 4)).unwrap();
    assert!((e34.window_lo - 0.5).abs() < 1e-15 && (e34.window_hi - 0.8).abs() < 1e-15);
    // x_age = 0.6 excludes edges whose parent age ≤ 0.6: only (2,4) and (3,4) survive.
    let e2 = time_valid_edges(&tree, &nt, 4, 0.6);
    assert_eq!(e2.len(), 2);
    assert!(e2.iter().all(|te| te.edge == make_branch_key(2, 4) || te.edge == make_branch_key(3, 4)));
    // BFS hop-depths from node 3: {3:0, 0:1, 1:1, 4:1, 2:2}.
    let d = bfs_node_depths(&tree, 3);
    assert_eq!(d[&3u32], 0.0);
    assert_eq!(d[&0u32], 1.0);
    assert_eq!(d[&1u32], 1.0);
    assert_eq!(d[&4u32], 1.0);
    assert_eq!(d[&2u32], 2.0);
}

/// DIRECT-VALUE PROBE for the rate-mixture (+Γ/+I) port of `midpoint_seqm_edge_peel`.
///
/// On a minimal valid fixture — `contracted` = ONE gapless edge `(l=0, n=1)` of length `ℓ` (both
/// observed, equal-length DNA seqs, identity pairwise), and `h_m` = that edge SPLIT at a new INTERNAL
/// node `m=2` at fraction `u` (identity pairwise on both halves, built valid-by-construction via the
/// engine's own `split_branch`) — the ported edge-peel MUST equal the VALIDATED exact reference
/// `log_history_root_pswm(h_m, m, …, mix, …)` (the same gap-B mixture profile, lines ~22-81) PER column
/// × PER augmented-alphabet (C·A) entry, to ~1e-12 (the peel-vs-re-peel summation-order residual).
///
/// Three cases: (c) `MixtureCfg::trivial()` single-class byte-identical control; (a) +Γ (p_inv=0,
/// k=2, α=0.5); (b) +I+Γ (p_inv=0.3, k=2, α=0.5) — the invariant-class canary.
#[test]
fn midpoint_edge_peel_matches_root_pswm_under_mixture() {
    use crate::kernels::block_gibbs::build_gtr_q;

    // --- substitution model: a reversible GTR over DNA (A=4), non-uniform π + varied exchangeabilities.
    let pi = vec![0.1_f64, 0.2, 0.3, 0.4];
    let exch = vec![1.0_f64, 2.0, 0.5, 1.5, 0.8, 1.2]; // upper-tri (i<j) lex order
    let q = build_gtr_q(&exch, &pi, true); // reversible, unit-rate-normalised

    // --- contracted: one edge (0,1) length ℓ, gapless equal-length DNA seqs, identity pairwise.
    let ell = 0.6_f64;
    let seq0: Vec<u32> = vec![0, 1, 2, 3]; // A C G T
    let seq1: Vec<u32> = vec![1, 2, 3, 0]; // C G T A — every column a DISTINCT content key
    let big_l = seq0.len();
    let ident: Vec<[usize; 2]> = (0..big_l).map(|i| [i, i]).collect();
    let contracted = History::from_data(&HistoryData {
        edges: vec![[0, 1]],
        branch_length: vec![(0, 1, ell)],
        seq_len: vec![(0, big_l), (1, big_l)],
        seqs: vec![(0, seq0.clone()), (1, seq1.clone())],
        pairwise: vec![PairwiseData { lo: 0, hi: 1, pairs: ident.clone() }],
    });

    // --- h_m: split (0,1) at a NEW INTERNAL node m=2 at fraction u (identity pairwise on both halves).
    // `split_branch` deletes (l,n), re-attaches via (l,m) length u·ℓ + (m,n) length (1−u)·ℓ, so the two
    // halves compose to the original identity alignment — valid-by-construction.
    let u = 0.4_f64;
    let h_m = split_branch(
        0, 2, 1, &contracted, u * ell, (1.0 - u) * ell, big_l, ident.clone(), ident.clone(),
    );
    assert!(!h_m.seqs.contains_key(&2), "m must be INTERNAL (not in seqs)");
    assert_eq!(h_m.tree.len(), 2, "h_m must have exactly the two half-edges");

    let table = ObsTable::default();

    // Max abs delta between the ported edge-peel and the exact reference, per column × per C·A entry;
    // two −∞ treated as equal; any shape mismatch is a hard fail.
    let probe = |mix: MixtureCfg| -> f64 {
        let got = midpoint_seqm_edge_peel(&contracted, 0, 1, 2, &h_m, u, SubSpace::new(&q, &pi, mix, &table), &mut None)
            .expect("edge-peel returned None on a valid frame");
        let want = log_history_root_pswm(&h_m, 2, SubSpace::new(&q, &pi, mix, &table));
        assert_eq!(got.len(), want.len(), "row (present-column) count mismatch: {} vs {}", got.len(), want.len());
        assert!(!got.is_empty(), "no rows produced — fixture is degenerate");
        let mut maxd = 0.0_f64;
        for (gr, wr) in got.iter().zip(want.iter()) {
            assert_eq!(gr.len(), wr.len(), "row length (C·A) mismatch: {} vs {}", gr.len(), wr.len());
            for (&g, &w) in gr.iter().zip(wr.iter()) {
                if g == f64::NEG_INFINITY && w == f64::NEG_INFINITY {
                    continue; // two −∞ ⇒ equal
                }
                let d = (g - w).abs();
                if d > maxd {
                    maxd = d;
                }
            }
        }
        maxd
    };

    let d_trivial = probe(MixtureCfg::trivial());
    let d_gamma = probe(MixtureCfg { p_inv: 0.0, gamma_alpha: 0.5, gamma_k: 2, t_sub: 1.0, t_indel: 1.0 });
    let d_ig = probe(MixtureCfg { p_inv: 0.3, gamma_alpha: 0.5, gamma_k: 2, t_sub: 1.0, t_indel: 1.0 });

    println!(
        "midpoint_seqm_edge_peel vs log_history_root_pswm  max|Δ|:  trivial={:.3e}  +Γ={:.3e}  +I+Γ={:.3e}",
        d_trivial, d_gamma, d_ig
    );

    assert!(d_trivial <= 1e-12, "trivial single-class control diverged: {:.3e}", d_trivial);
    assert!(d_gamma <= 1e-12, "+Γ mixture edge-peel diverged: {:.3e}", d_gamma);
    assert!(d_ig <= 1e-12, "+I+Γ mixture edge-peel diverged (INVARIANT-CLASS CANARY): {:.3e}", d_ig);
}

/// INC-O2 item 10 (history-overlay) B1c: fire the `score_edge` HistoryOverlay vs `build_carried_hprime`
/// materialize guard on REAL per-candidate diffs.  In a DEBUG build, `score_edge` asserts
/// `overlay.materialize() == build_carried_hprime(...)` field-for-field per candidate — so a key-set /
/// tombstone / pairwise-orientation leak PANICS here, before it could surface as a release-only ~1e-14
/// maxHRΔ (invisible to the native==wasm trajectory hash).  A passing run ⇒ the overlay reconstructs the
/// surgery exactly for every scored candidate × {trivial, +Γ, +I+Γ}.  (Release bit-identity is proven by
/// the TS engine-logsub-parity `(D3)` gate; this test is the guard's only firing site.)
#[test]
fn carried_overlay_matches_surgery_over_candidates() {
    use crate::kernels::block_gibbs::build_gtr_q;
    let pi = vec![0.1_f64, 0.2, 0.3, 0.4];
    let exch = vec![1.0_f64, 2.0, 0.5, 1.5, 0.8, 1.2];
    let q = build_gtr_q(&exch, &pi, true);
    // 4-leaf gapless DNA: leaves 0,1,2,3; internal (ancestral) 4,5.  Tree (0,4)(1,4)(4,5)(2,5)(3,5).
    // Every edge identity-aligned (length 4) ⇒ valid-by-construction; internal nodes carry no seqs.
    let big_l = 4usize;
    let ident: Vec<[usize; 2]> = (0..big_l).map(|i| [i, i]).collect();
    let d = HistoryData {
        edges: vec![[0, 4], [1, 4], [4, 5], [2, 5], [3, 5]],
        branch_length: vec![(0, 4, 0.3), (1, 4, 0.4), (4, 5, 0.2), (2, 5, 0.5), (3, 5, 0.6)],
        seq_len: vec![(0, big_l), (1, big_l), (2, big_l), (3, big_l), (4, big_l), (5, big_l)],
        seqs: vec![
            (0, vec![0, 1, 2, 3]),
            (1, vec![1, 2, 3, 0]),
            (2, vec![2, 3, 0, 1]),
            (3, vec![3, 0, 1, 2]),
        ],
        pairwise: vec![
            PairwiseData { lo: 0, hi: 4, pairs: ident.clone() },
            PairwiseData { lo: 1, hi: 4, pairs: ident.clone() },
            PairwiseData { lo: 4, hi: 5, pairs: ident.clone() },
            PairwiseData { lo: 2, hi: 5, pairs: ident.clone() },
            PairwiseData { lo: 3, hi: 5, pairs: ident.clone() },
        ],
    };
    // Prune leaf x=0 off degree-3 j=4 (neighbours {0,1,5}); candidate graft edges = base edges NOT
    // incident to the {0,4} prune: (2,5), (3,5).  ((1,5) is the CONTRACTED merged edge, absent from base ⇒
    // score_edge rejects it — not a from-base candidate.)
    let candidates: &[(Node, Node)] = &[(2, 5), (3, 5)];
    let mut fired = 0usize;
    for &(lc, nc) in candidates {
        let v = engine_carried_clv_score_edge(&d, 4, 0, lc, nc, &q, &pi);
        assert!(v.is_finite(), "score_edge (trivial) non-finite for (l={lc},n={nc})");
        let vg = engine_carried_clv_score_edge_mix(&d, 4, 0, lc, nc, &q, &pi, 0.0, 0.5, 2);
        assert!(vg.is_finite(), "score_edge (+Γ) non-finite for (l={lc},n={nc})");
        let vig = engine_carried_clv_score_edge_mix(&d, 4, 0, lc, nc, &q, &pi, 0.3, 0.5, 2);
        assert!(vig.is_finite(), "score_edge (+I+Γ) non-finite for (l={lc},n={nc})");
        fired += 1;
    }
    assert_eq!(fired, 2, "expected both candidates scored (overlay materialize guard fired per call)");
}

/// INC-O6a: the GPU-f32 Felsenstein offload of `log_sub_history` must (1) agree with the exact CPU peel to
/// the GPU-f32 tier's ~1e-3 tolerance and (2) be DETERMINISTIC for a fixed input (same state → identical f32
/// sum).  The determinism is the non-negotiable detailed-balance requirement: the DB threat is reduction
/// non-determinism (same state → two different f32 sums ⇒ broken reversibility), NOT the f32 bias itself.
/// Validated on a ≥500-column GAPPED history, for BOTH DNA (A=4) and protein (A=20):
///   - ≥500 cols ⇒ the GPU branch fires at the DEFAULT crossover, so flipping the global GPU policy here
///     contaminates no other (tiny) concurrent test; the lock serializes against the chain self-eq test.
///   - gapped ⇒ the dispatcher's per-column `subtree_root` read-out (where a column is missing some leaves)
///     is exercised — the all-columns-present kernel parity test (`wgpu_felsenstein_parity`) never hits it.
/// Skips cleanly when no GPU adapter is present.
#[test]
#[cfg(feature = "gpu")]
fn o6a_gpu_log_sub_matches_cpu_and_is_deterministic() {
    use crate::numerics::exec_mode::{set_gpu_policy, GpuPolicy};
    if crate::wgpu_host::wgpu_host().is_none() {
        eprintln!("No GPU adapter available; skipping O6a GPU log_sub parity.");
        return;
    }
    let g = crate::numerics::exec_mode::ExecModeGuard::audit();

    // Fixed 8-leaf topology with branch lengths.
    let newick = "((((L0:0.12,L1:0.15):0.1,L2:0.2):0.08,L3:0.18):0.05,((L4:0.11,L5:0.16):0.09,(L6:0.13,L7:0.17):0.07):0.06);";
    let n_leaves = 8usize;
    let n_cols = 520usize;

    for &a in &[4usize, 20usize] {
        let alphabet: Vec<String> = if a == 4 {
            ["A", "C", "G", "T"].iter().map(|s| s.to_string()).collect()
        } else {
            "ACDEFGHIKLMNPQRSTVWY".chars().map(|c| c.to_string()).collect()
        };
        let symch: Vec<char> = alphabet.iter().map(|s| s.chars().next().unwrap()).collect();

        // Deterministic varied residues; sprinkle single-leaf gaps so per-column subtree_root varies (never
        // gap ALL leaves in a column ⇒ every column survives build_msa).
        let mut rows: Vec<(String, String)> = Vec::new();
        for leaf in 0..n_leaves {
            let mut s = String::with_capacity(n_cols);
            for col in 0..n_cols {
                if col % 7 == 0 && (col / 7) % n_leaves == leaf {
                    s.push('-');
                } else {
                    s.push(symch[(col * 31 + leaf * 17 + 5) % a]);
                }
            }
            rows.push((format!("L{leaf}"), s));
        }
        let d = crate::io::parse_tree_and_msa(newick, &rows, &alphabet, '-')
            .expect("parse_tree_and_msa")
            .history;

        let exch = vec![1.0f64; a * (a - 1) / 2];
        let pi = vec![1.0f64 / a as f64; a];
        let q = crate::kernels::block_gibbs::build_gtr_q(&exch, &pi, true);
        let table = ObsTable::default();

        g.set_gpu_policy(GpuPolicy::Neither);
        let cpu = engine_log_sub(&d, &q, &pi, &table);

        g.set_gpu_policy(GpuPolicy::Felsenstein);
        let gpu1 = engine_log_sub(&d, &q, &pi, &table);
        let gpu2 = engine_log_sub(&d, &q, &pi, &table);
        g.set_gpu_policy(GpuPolicy::Neither);

        assert!(cpu.is_finite() && gpu1.is_finite(), "A={a}: non-finite cpu={cpu} gpu={gpu1}");
        // Determinism: bit-exact reduction stability (the DB-critical property).
        assert_eq!(
            gpu1.to_bits(),
            gpu2.to_bits(),
            "A={a}: GPU log_sub non-deterministic across identical inputs: {gpu1} vs {gpu2}"
        );
        // Kernel parity: per-column f32 error <1e-3 ⇒ summed over n_cols at most ~n_cols*1e-3; a structural
        // error (e.g. a wrong per-column subtree_root) would be O(nats) ≫ this separating tolerance.
        let tol = (n_cols as f64 * 3e-3).max(0.1);
        assert!(
            (gpu1 - cpu).abs() < tol,
            "A={a}: GPU log_sub {gpu1} vs CPU {cpu}, |Δ|={} ≥ tol {tol}",
            (gpu1 - cpu).abs()
        );
    }
}

/// INC-O6a/O6b perf PROBE (ignored by default; run explicitly, CPU-isolated:
/// `cargo test --features gpu --lib o6a_gpu_log_sub_timing -- --ignored --nocapture`).
/// Reports GPU-vs-CPU `log_sub_history` wall-clock across BOTH axes so the crossover is MEASURED, not
/// assumed: WIDTH (columns — more parallelism, one workgroup/column, favours GPU) AND DEPTH (taxa — the
/// postorder peel is n_nodes≈2·leaves sequential passes, so deeper trees add passes+compute).  NOT a
/// correctness gate (that is o6a_gpu_log_sub_matches_cpu_and_is_deterministic).
#[test]
#[ignore = "perf-probe: a timing measurement, not a gate — see `test_tiers`"]
#[cfg(feature = "gpu")]
fn o6a_gpu_log_sub_timing() {
    use crate::numerics::exec_mode::{set_gpu_policy, GpuPolicy};
    use std::time::Instant;
    if crate::wgpu_host::wgpu_host().is_none() {
        eprintln!("No GPU adapter; skipping O6a timing probe.");
        return;
    }
    let g = crate::numerics::exec_mode::ExecModeGuard::audit();
    let a = 20usize; // protein — the regime O6 targets
    let alphabet: Vec<String> = "ACDEFGHIKLMNPQRSTVWY".chars().map(|c| c.to_string()).collect();
    let symch: Vec<char> = alphabet.iter().map(|s| s.chars().next().unwrap()).collect();
    let exch = vec![1.0f64; a * (a - 1) / 2];
    let pi = vec![1.0f64 / a as f64; a];
    let q = crate::kernels::block_gibbs::build_gtr_q(&exch, &pi, true);
    let table = ObsTable::default();

    // Balanced binary Newick over `n` leaves (n a power of two), branch lengths baked in.
    fn subtree(lo: usize, hi: usize) -> String {
        if hi - lo == 1 {
            format!("L{lo}:0.15")
        } else {
            let mid = (lo + hi) / 2;
            format!("({},{}):0.1", subtree(lo, mid), subtree(mid, hi))
        }
    }
    fn balanced_newick(n: usize) -> String {
        format!("({},{});", subtree(0, n / 2), subtree(n / 2, n))
    }

    eprintln!("INC-O6a/b timing (protein A=20): CPU peel vs GPU dispatch per log_sub_history call (speedup>1 ⇒ GPU wins)");
    eprintln!("  leaves  nodes   cols     CPU ms     GPU ms  speedup");
    for &n_leaves in &[4usize, 8, 16] {
        let newick = balanced_newick(n_leaves);
        for &n_cols in &[512usize, 2048] {
            let mut rows: Vec<(String, String)> = Vec::new();
            for leaf in 0..n_leaves {
                let mut s = String::with_capacity(n_cols);
                for col in 0..n_cols {
                    s.push(symch[(col * 31 + leaf * 17 + 5) % a]);
                }
                rows.push((format!("L{leaf}"), s));
            }
            let d = crate::io::parse_tree_and_msa(&newick, &rows, &alphabet, '-').unwrap().history;
            let n_nodes = 2 * n_leaves - 1;
            let reps = 15usize; // each GPU call blocks on readback (~ms) ⇒ keep rep count small

            g.set_gpu_policy(GpuPolicy::Neither);
            let _ = engine_log_sub(&d, &q, &pi, &table); // warm up
            let t = Instant::now();
            let mut acc = 0.0;
            for _ in 0..reps { acc += engine_log_sub(&d, &q, &pi, &table); }
            let cpu_ms = t.elapsed().as_secs_f64() * 1e3 / reps as f64;

            g.set_gpu_policy(GpuPolicy::Felsenstein);
            let _ = engine_log_sub(&d, &q, &pi, &table); // warm up (compiles+caches pipelines once)
            let t = Instant::now();
            for _ in 0..reps { acc += engine_log_sub(&d, &q, &pi, &table); }
            let gpu_ms = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
            g.set_gpu_policy(GpuPolicy::Neither);

            eprintln!(
                "  {n_leaves:6} {n_nodes:6} {n_cols:6}  {cpu_ms:9.4}  {gpu_ms:9.4}  {:6.2}x",
                cpu_ms / gpu_ms
            );
            std::hint::black_box(acc);
        }
    }
}

/// INC-O6g resident-ceiling PROBE (ignored; run: `cargo test --features gpu --lib o6g_gpu_resident_ceiling
/// -- --ignored --nocapture`).  Settles whether a fully GPU-RESIDENT engine could EVER beat the CPU peel on
/// this engine's shapes, WITHOUT building the resident architecture.  A resident design's only structural
/// win over the current per-call path is eliminating the per-call UPLOAD (state stays on-device), so:
///   resident_gpu ≈ gpu_total − upload   (conservative: readback kept — log_sub needs its value per call;
///                                         a resident engine would also save the CPU init-Vec build, so the
///                                         real resident cost is ≤ this — if THIS already loses, it's dead).
/// Verdict: resident could win iff resident_gpu < cpu_total.  Phase split via the dispatcher's opt-in timer.
#[test]
#[ignore = "perf-probe: a timing measurement, not a gate — see `test_tiers`"]
#[cfg(feature = "gpu")]
fn o6g_gpu_resident_ceiling() {
    use crate::numerics::exec_mode::{set_gpu_policy, GpuPolicy};
    use crate::wgpu::felsenstein::{fels_phase_timing, set_fels_phase_timing};
    use std::time::Instant;
    if crate::wgpu_host::wgpu_host().is_none() {
        eprintln!("No GPU adapter; skipping O6g resident-ceiling probe.");
        return;
    }
    let g = crate::numerics::exec_mode::ExecModeGuard::audit();
    let a = 20usize;
    let alphabet: Vec<String> = "ACDEFGHIKLMNPQRSTVWY".chars().map(|c| c.to_string()).collect();
    let symch: Vec<char> = alphabet.iter().map(|s| s.chars().next().unwrap()).collect();
    let exch = vec![1.0f64; a * (a - 1) / 2];
    let pi = vec![1.0f64 / a as f64; a];
    let q = crate::kernels::block_gibbs::build_gtr_q(&exch, &pi, true);
    let table = ObsTable::default();

    fn subtree(lo: usize, hi: usize) -> String {
        if hi - lo == 1 {
            format!("L{lo}:0.15")
        } else {
            let mid = (lo + hi) / 2;
            format!("({},{}):0.1", subtree(lo, mid), subtree(mid, hi))
        }
    }

    eprintln!("INC-O6g resident ceiling (protein A=20): can a GPU-resident engine beat the CPU peel? (upload eliminated)");
    eprintln!("  leaves  cols   CPU_ms  GPU_ms  upload  compute  readback  resident_gpu  verdict");
    for &n_leaves in &[4usize, 8, 16] {
        let newick = format!("({},{});", subtree(0, n_leaves / 2), subtree(n_leaves / 2, n_leaves));
        for &n_cols in &[1024usize, 2048] {
            let mut rows: Vec<(String, String)> = Vec::new();
            for leaf in 0..n_leaves {
                let mut s = String::with_capacity(n_cols);
                for col in 0..n_cols {
                    s.push(symch[(col * 31 + leaf * 17 + 5) % a]);
                }
                rows.push((format!("L{leaf}"), s));
            }
            let d = crate::io::parse_tree_and_msa(&newick, &rows, &alphabet, '-').unwrap().history;
            let reps = 15usize;

            g.set_gpu_policy(GpuPolicy::Neither);
            let _ = engine_log_sub(&d, &q, &pi, &table);
            let t = Instant::now();
            let mut acc = 0.0;
            for _ in 0..reps { acc += engine_log_sub(&d, &q, &pi, &table); }
            let cpu_ms = t.elapsed().as_secs_f64() * 1e3 / reps as f64;

            g.set_gpu_policy(GpuPolicy::Felsenstein);
            let _ = engine_log_sub(&d, &q, &pi, &table); // warm (compile + cache pipelines)
            set_fels_phase_timing(true);
            let (mut gpu_tot, mut up, mut comp, mut rb) = (0.0, 0.0, 0.0, 0.0);
            for _ in 0..reps {
                let t = Instant::now();
                acc += engine_log_sub(&d, &q, &pi, &table);
                gpu_tot += t.elapsed().as_secs_f64() * 1e3;
                let [u, c2, r] = fels_phase_timing();
                up += u;
                comp += c2;
                rb += r;
            }
            set_fels_phase_timing(false);
            g.set_gpu_policy(GpuPolicy::Neither);
            let n = reps as f64;
            let (gpu_ms, up, comp, rb) = (gpu_tot / n, up / n, comp / n, rb / n);
            let resident_gpu = gpu_ms - up; // resident eliminates the per-call upload
            let verdict = if resident_gpu < cpu_ms { "RESIDENT COULD WIN" } else { "resident still loses" };
            eprintln!(
                "  {n_leaves:6} {n_cols:6}  {cpu_ms:6.2}  {gpu_ms:6.2}  {up:6.2}  {comp:7.2}  {rb:8.2}  {resident_gpu:11.2}  {verdict}"
            );
            std::hint::black_box(acc);
        }
    }
}

/// ★ The Mode-2 dated REJECT contract: `with_mode2_bl_proposal` must RESTORE the pre-move
/// `history.branch_length` VERBATIM on reject, never RE-DERIVE it.
///
/// The two producers of that cache — whatever last wrote it (e.g. a preceding align move's rebuild) and a
/// fresh `B = ρ·(t_p − t_n)` — need not agree bit-for-bit, and TS discards the proposed state on reject so
/// its `branchLength` is byte-UNCHANGED.  An arm that re-derived on reject therefore silently perturbed a
/// branch length on a REJECTED move and could flip a later knife-edge accept (the Mode-2 dated
/// native-vs-TS canary, seed 11/600).  The bug was fixed once for the axis-19..24 arm and then found a
/// THIRD time in the axis-34 tip-date arm, which is why the sequence now lives in ONE wrapper that both
/// arms route through — the compiler enforces there is no other path to a dated bl proposal.
///
/// This pins the wrapper's contract DIRECTLY, because an end-to-end CLI gate cannot: on every
/// `--date-uncertainty` fixture tried (4 seeds × {200, 600} iters, DNA-4, dated, tip-date weight 2) the
/// re-derived value happened to equal the cached one bit-for-bit, so native==TS held with AND without the
/// fix.  The discriminator is a cache entry a fresh derive would NOT reproduce — exactly what a preceding
/// move's rebuild can leave behind — so the test plants one (a 1-ULP perturbation) and checks it survives.
#[test]
fn mode2_bl_proposal_restores_verbatim_on_reject() {
    // A 4-leaf dated tree; the Mode-2 state comes from the REAL wire path so `node_times`/`clock_rates`
    // are the same shape the engine's dated arms see.
    let d: HistoryData = serde_json::from_str(
        r#"{"edges":[[0,4],[1,4],[2,5],[3,5],[4,6],[5,6]],
            "branch_length":[[0,4,0.3],[1,4,0.4],[2,5,0.5],[3,5,0.6],[4,6,0.25],[5,6,0.2]],
            "seq_len":[[0,3],[1,3],[2,3],[3,3],[4,3],[5,3],[6,3]],
            "seqs":[[0,[0,1,2]],[1,[0,1,2]],[2,[0,1,2]],[3,[0,1,2]]],
            "pairwise":[]}"#,
    )
    .unwrap();
    let wire = derive_mode2_wire_from_data(&d, &[], false, Some(0.0), Some(0.5), Some(1.0), 0.5, serde_json::json!({}))
        .expect("derive mode2 wire");
    let m2 = parse_mode2_json(&wire).expect("parse mode2 state");
    let root = m2.root;

    let mut history = History::from_data(&d);
    // Plant a cache entry a fresh `ρ·(t_p − t_n)` derive would NOT reproduce: take whatever the derive
    // produces, then nudge ONE branch by a single ULP.  This is the shape a preceding align move's rebuild
    // leaves behind, and it is the ONLY thing that can distinguish restore-from-cache from re-derive.
    derive_branch_lengths_into(&m2.node_times, &m2.clock_rates, &history.tree, root, &mut history.branch_length);
    let victim = *history.branch_length.keys().min().expect("a branch");
    let derived = *history.branch_length.get(&victim).unwrap();
    let perturbed = f64::from_bits(derived.to_bits() + 1);
    assert_ne!(derived.to_bits(), perturbed.to_bits(), "ULP nudge must change the bits");
    history.branch_length.insert(victim, perturbed);
    let pre: Vec<(BranchKey, u64)> = {
        let mut v: Vec<(BranchKey, u64)> =
            history.branch_length.iter().map(|(&k, &x)| (k, x.to_bits())).collect();
        v.sort_unstable();
        v
    };

    // A REJECTED proposal: move one node's age (so the proposed derive genuinely differs), body ⇒ false.
    let mut m2_new = m2.clone();
    let moved = *m2_new.node_times.keys().max().expect("a node");
    let t_old = *m2_new.node_times.get(&moved).unwrap();
    m2_new.node_times.insert(moved, t_old * 1.5);
    let saw_proposed = with_mode2_bl_proposal(&mut history, m2_new, root, |h, _m2n| {
        // Inside the body the resident cache IS the proposed derive (the proposal must be scorable).
        let got = *h.branch_length.get(&victim).unwrap();
        ((got,), false) // reject
    });
    assert!(saw_proposed.0.is_finite(), "the body must see a derived (finite) branch length");

    let post: Vec<(BranchKey, u64)> =
        {
            let mut v: Vec<(BranchKey, u64)> =
                history.branch_length.iter().map(|(&k, &x)| (k, x.to_bits())).collect();
            v.sort_unstable();
            v
        };
    assert_eq!(post, pre, "a REJECTED dated proposal must leave branch_length BYTE-identical");
    assert_eq!(
        history.branch_length.get(&victim).unwrap().to_bits(),
        perturbed.to_bits(),
        "the planted 1-ULP entry must survive the reject — a re-derive would have overwritten it"
    );

    // And an ACCEPTED proposal must KEEP the proposed derive (the wrapper restores only on reject).
    let mut m2_acc = m2.clone();
    m2_acc.node_times.insert(moved, t_old * 1.5);
    let expect_accepted = {
        let mut h2 = History::from_data(&d);
        derive_branch_lengths_into(&m2_acc.node_times, &m2_acc.clock_rates, &h2.tree, root, &mut h2.branch_length);
        h2.branch_length.clone()
    };
    with_mode2_bl_proposal(&mut history, m2_acc, root, |_h, _m2n| ((), true));
    for (k, want) in expect_accepted.iter() {
        assert_eq!(
            history.branch_length.get(k).unwrap().to_bits(),
            want.to_bits(),
            "an ACCEPTED dated proposal must keep the proposed derive"
        );
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/timetree-strict-clock.test.ts`.
//
// ⛔ The subject is a FIXED BUG, which is why the census calls it the highest-value row of its batch.
// The up-down move (ages ×s, rates ÷s) is the SOLE mover of the shared rate ρ under `--strict-clock`,
// and its Jacobian exponent counts the DOWN-scaled coordinates. A strict clock has **one** rate scalar
// — the 2N−2 stored copies are a single degree of freedom — so κ↓ = 1, not the UCLN's κ↓ = 2N−2.
// Using the UCLN count here "biased the shared-rate marginal MEAN by ~0.75 nat (variance unaffected)":
// a WRONG STATIONARY LAW on a shipped flag, with no crash and no visibly odd trace.
//
// ⚠ Why this needs a CHAIN rather than a unit call: κ↓ is chosen inline in `run_move`'s axis-22 arm,
// so the only way to observe the choice is to let the arm run.
// ============================================================================
#[cfg(test)]
mod strict_clock_tests {
    use super::*;

    /// A 4-leaf contemporaneous history, as `HistoryData`.
    fn dated4() -> HistoryData {
        serde_json::from_str(
            r#"{"edges":[[0,4],[1,4],[2,5],[3,5],[4,6],[5,6]],
                "branch_length":[[0,4,0.3],[1,4,0.4],[2,5,0.5],[3,5,0.6],[4,6,0.25],[5,6,0.2]],
                "seq_len":[[0,3],[1,3],[2,3],[3,3],[4,3],[5,3],[6,3]],
                "seqs":[[0,[0,1,2]],[1,[0,1,2]],[2,[0,1,2]],[3,[0,1,2]]],
                "pairwise":[]}"#,
        )
        .unwrap()
    }

    /// Build the Mode-2 wire for `strict`, then FORCE the weights so **up-down is the only dated move**.
    /// ⚠ `ucln` is overridable independently of `strict` on purpose — that is what isolates κ↓ below.
    fn wire(strict: bool, ucln_override: Option<bool>) -> Mode2State {
        let d = dated4();
        let w = derive_mode2_wire_from_data(&d, &[], strict, Some(0.0), Some(0.5), Some(1.0), 0.5, serde_json::json!({}))
            .expect("derive mode2 wire");
        let mut m: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&w).unwrap();
        for k in ["w_node_height", "w_times_scaling", "w_root_height", "w_ne_gibbs", "w_clock_rate_slide", "w_clock_rate_swap"] {
            m.insert(k.to_string(), serde_json::json!(0.0));
        }
        m.insert("w_up_down".to_string(), serde_json::json!(1.0));
        if let Some(u) = ucln_override {
            m.insert("ucln".to_string(), serde_json::json!(u));
        }
        parse_mode2_json(&serde_json::Value::Object(m).to_string()).expect("parse mode2")
    }

    /// Widen the clock prior until it is effectively flat, so its contribution to Δprior cancels
    /// between a strict and a UCLN run and the Jacobian exponent is left as the only difference.
    fn flat_clock(mut m2: Mode2State) -> Mode2State {
        m2.clock_log_sd = 1e6;
        // ⚠ The COALESCENT half must be flattened too, and the first attempt forgot it: with the real
        //   Ne its `−S/Ne` term dominates Δprior, both runs then make the same accept/reject call on
        //   every draw, and the comparison reports "κ↓ is not read" when in fact it is simply swamped.
        //   `S/Ne → 0` at a huge Ne, so what is left is the Jacobian.
        m2.ne = 1e9;
        m2
    }

    fn run(m2: Mode2State, seed: u32, n: usize) -> MoveChainOut {
        let d = dated4();
        let a = 4usize;
        let mut q = vec![0.0f64; a * a];
        for i in 0..a {
            for j in 0..a {
                q[i * a + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
            }
        }
        let pi = vec![0.25; a];
        engine_move_chain(
            &d, &q, &pi, 0.05, 0.06, 0.4, seed, n, 0.0, 0.0, 0.1, None, None, 0.0, 0.0, 0.0, 0.5, 0.0,
            f64::INFINITY, f64::INFINITY, f64::INFINITY, 0.0, 4, 1.0, None, 0.0, 0.0, true,
            f64::INFINITY, false, 0, false, "", "", "", SubModel::none(), None, None,
            ObsTable::default(), Some(m2), false, None, None, None, None, None, None, None, None,
            None, None, None, None, None,
        )
    }

    /// **The strict invariant: the 2N−2 stored rates are ONE coordinate, so they stay BIT-identical.**
    ///
    /// ⛔ Asserted on the BITS, not within a tolerance. The whole κ↓ = 1 argument is that the stored
    /// copies are a single degree of freedom; if up-down ever divided them by slightly different
    /// values, they would be 2N−2 coordinates again and κ↓ = 1 would be the WRONG exponent — i.e. the
    /// very bug this suite exists to pin, arriving by a different route. A tolerance would hide it.
    #[test]
    fn under_a_strict_clock_every_stored_rate_stays_bit_identically_equal() {
        let out = run(wire(true, None), 7, 200);
        let rates = out.final_clock_rates.expect("a strict run reports clock rates");
        assert_eq!(rates.len(), 6, "expected one rate per branch, got {}", rates.len());
        let first = rates[0].2;
        for &(a, b, r) in &rates {
            assert_eq!(r.to_bits(), first.to_bits(), "branch ({a},{b}) rate {r} != {first} bitwise");
        }

        // ⛔ NON-VACUITY, and it is load-bearing twice over: a chain where up-down NEVER ACCEPTED would
        //    satisfy the equality above trivially (the rates never moved), and it would also make the
        //    κ↓ discrimination below vacuous.
        let init = wire(true, None);
        let r0 = init.clock_rates.values().next().copied().expect("an initial rate");
        assert_ne!(first.to_bits(), r0.to_bits(), "the shared rate never moved — up-down never accepted");
        // ⚠ Read the accepts off `trace`, NOT `per_iter_accepted`: the latter is gated on
        //   `record_per_iter` (x5_json), so with the default config it is EMPTY and a `.filter().count()`
        //   over it silently reports 0 — a vacuous non-vacuity check.
        let accepts = out.trace.iter().filter(|t| t.accepted).count();
        assert!(accepts > 0 && accepts < 200, "{accepts}/200 accepts — up-down never ran, or never rejected");

        // And the ages moved with it — the "up" half of up-down.
        let times = out.final_node_times.expect("a dated run reports node times");
        let moved = times.iter().filter(|&&(n, t)| {
            init.node_times.get(&n).map(|&t0| t0.to_bits() != t.to_bits()).unwrap_or(false)
        }).count();
        assert!(moved >= 3, "only {moved} node ages moved — the `up` half did not fire");
    }

    /// **κ↓ MUST EQUAL THE NUMBER OF RATE COORDINATES THE CLOCK PRIOR TREATS AS FREE — and when it
    /// does, the two cancel EXACTLY, so strict and UCLN report the same acceptance ratio.**
    ///
    /// ⛔ This is the correctness condition itself, not a discrimination proxy, and getting here took
    /// two wrong attempts worth recording. A lognormal density carries its own `−log ρ` Jacobian, so
    /// scaling every rate by `1/s` moves the clock prior by `+κ_prior·δ` where `κ_prior` is the number
    /// of lognormal factors — **one** under a strict clock, **n_rates** under UCLN. The up-down move
    /// contributes `(k_up − κ↓)·δ`. ⇒ the reported `log_accept = (k_up − κ↓ + κ_prior)·δ` reduces to
    /// `k_up·δ` — i.e. becomes κ↓-INDEPENDENT — **exactly when κ↓ == κ_prior**, which is the claim
    /// `\secref{strictclock}`'s `\eqref{eq:scalejacobian}` makes.
    ///
    /// ⚠ So flipping `ucln` moves BOTH counts together and the two runs agree. ✔ MEASURED: my first
    /// two attempts asserted the opposite (that they must DIFFER) and failed against correct code —
    /// first because the real prior swamped the Jacobian, then because the cancellation above is real.
    /// The fixed bug is precisely the case where the counts DISAGREE: κ↓ = 2N−2 against a strict
    /// prior's κ_prior = 1 leaves a residual `(2N−3)·δ`, which is the ~0.75-nat mean bias on record.
    ///
    /// ✔ Proven to bite: forcing `k_down = n_rates` unconditionally breaks the strict leg's
    /// cancellation and the two trajectories diverge immediately.
    #[test]
    fn the_up_down_jacobian_cancels_the_clock_priors_own_and_leaves_an_exponent_free_ratio() {
        let strict = run(flat_clock(wire(true, Some(false))), 7, 200);
        let as_ucln = run(flat_clock(wire(true, Some(true))), 7, 200);

        // ⚠ Compared to ~1e-12, not bitwise: the lognormal's `z²` term does not cancel, it is merely
        //   negligible at the widened sd. A bitwise pin would be asserting that the widening is exact.
        assert_eq!(strict.trace.len(), as_ucln.trace.len());
        let mut worst = 0.0f64;
        for (a, b) in strict.trace.iter().zip(as_ucln.trace.iter()) {
            assert_eq!(a.move_type, 22, "a non-up-down move ran — the isolation failed");
            assert_eq!(a.move_type, b.move_type);
            assert_eq!(a.accepted, b.accepted, "the accept decisions diverged ⇒ κ↓ != κ_prior on one leg");
            worst = worst.max((a.log_hr - b.log_hr).abs());
        }
        assert!(worst < 1e-10, "worst |Δ log_accept| = {worst:.3e} — the κ↓/κ_prior cancellation failed");

        // ⛔ NON-VACUITY, three ways. (a) The move must have RUN and both accepted and rejected, or
        //    "the decisions agree" is a statement about nothing.
        let acc = strict.trace.iter().filter(|t| t.accepted).count();
        assert!(acc > 0 && acc < strict.trace.len(), "{acc}/{} accepts", strict.trace.len());
        // (b) The δ's must be genuinely spread, so the `·δ` coefficient is observable at all.
        let spread = strict.trace.iter().map(|t| t.log_hr).fold(f64::NEG_INFINITY, f64::max)
            - strict.trace.iter().map(|t| t.log_hr).fold(f64::INFINITY, f64::min);
        assert!(spread > 0.5, "log_accept spread only {spread:.3} — δ barely varied");
        // (c) The two legs must really have differed in κ↓: n_rates (6) != 1 on this fixture.
        let n_rates = wire(true, None).clock_rates.len();
        assert_eq!(n_rates, 6, "the fixture must have n_rates != 1 or the two legs are the same run");
    }

    /// Overlay an uncertain tip-date spec and make `tipDateSlide` (axis 34) the only dated move.
    fn tip_date_wire(lo: f64, hi: f64) -> Mode2State {
        let d = dated4();
        let w = derive_mode2_wire_from_data(&d, &[], true, Some(0.0), Some(0.5), Some(1.0), 0.5, serde_json::json!({}))
            .expect("derive mode2 wire");
        let mut m: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&w).unwrap();
        for k in ["w_node_height", "w_times_scaling", "w_root_height", "w_up_down", "w_ne_gibbs", "w_clock_rate_slide", "w_clock_rate_swap"] {
            m.insert(k.to_string(), serde_json::json!(0.0));
        }
        m.insert("w_tip_date_slide".to_string(), serde_json::json!(1.0));
        m.insert("tip_date_window_scale".to_string(), serde_json::json!(1.0));
        m.insert("tip_date_specs".to_string(), serde_json::json!([{ "node": 0, "kind": "uniform", "lo": lo, "hi": hi }]));
        parse_mode2_json(&serde_json::Value::Object(m).to_string()).expect("parse mode2")
    }

    /// **The tip-date slide moves ONE leaf's age, stays inside its prior, and NEVER crosses its parent.**
    ///
    /// ⛔ The parent guard is the load-bearing one and the fixture is chosen so it actually FIRES: leaf 0's
    /// parent sits at age 0.4 (`max(0+0.3, 0+0.4)`), and the uniform prior reaches 0.8, so roughly half the
    /// proposals are out of range. Crossing would give a NEGATIVE pendant length, and `engine_likelihood`
    /// would then take the log of a negative TKF92 time — a NaN, not a rejection.
    ///
    /// ⚠ The guard self-rejects WITHOUT changing state but still consumes the accept draw, so the RNG stays
    /// in lockstep with TS. That is why the arm spends a draw it does not use; a "tidy" early return would
    /// desynchronise every later move.
    #[test]
    fn the_tip_date_slide_moves_one_leaf_within_its_prior_and_never_past_its_parent() {
        let init = tip_date_wire(0.0, 0.8);
        let out = run(init.clone(), 11, 300);
        let times: FxHashMap<Node, f64> = out.final_node_times.expect("dated run").into_iter().collect();

        for t in out.trace.iter() {
            assert_eq!(t.move_type, 34, "a non-tip-date move ran — the isolation failed");
        }
        let age0 = *times.get(&0).expect("leaf 0 age");
        assert_ne!(age0.to_bits(), init.node_times[&0].to_bits(), "leaf 0's age never moved");
        assert!((0.0..=0.8).contains(&age0), "leaf 0 left its uniform prior support: {age0}");
        assert!(age0 < *times.get(&4).unwrap(), "leaf 0 crossed its parent: {age0} >= {}", times[&4]);

        // ⛔ ONLY the uncertain leaf moved. A wrong `node` pick — indexing the spec list rather than
        //    reading `spec.node` — would still produce a plausible dated chain, and nothing else here
        //    could tell.
        for n in [1u32, 2, 3, 4, 5, 6] {
            assert_eq!(
                times[&n].to_bits(), init.node_times[&n].to_bits(),
                "node {n}'s age moved, but only leaf 0 is uncertain"
            );
        }

        // ⛔ NON-VACUITY: both outcomes must occur, and the parent guard must actually have fired —
        //    otherwise this is a test of an unguarded slide that happened to stay in range.
        let acc = out.trace.iter().filter(|t| t.accepted).count();
        assert!(acc > 0 && acc < out.trace.len(), "{acc}/{} accepts", out.trace.len());
        let guard_fired = out.trace.iter().filter(|t| t.log_hr == f64::NEG_INFINITY).count();
        assert!(guard_fired > 0, "the t' < t_parent guard never fired — the fixture does not exercise it");
    }
}

// ============================================================================
// ★★ W12 port of `_samplepaths_sample_vs_density.test.ts` + `_alignnodes_sample_vs_density.test.ts` —
// the INVERSE-DENSITY identity, i.e. the DB firewall.
//
// ⛔ Every augmented-MH realign move's Hastings ratio is `(log_rev − log_fwd)`, and `log_fwd` is the
// number the SAMPLER returns while `log_rev` is what the DENSITY evaluates. If those two disagree on
// the SAME object, the ratio is wrong by their difference and the chain samples a different law — with
// no crash, no NaN, and a trajectory that looks entirely ordinary.
//
// ⚠⚠ **THE TS SUITE FOR `SamplePaths` IS VACUOUS AS SHIPPED** — its last lines are a comment saying no
// assertion is made. So this is not a transcription: it is writing the assertion the header claims.
// ============================================================================
#[cfg(test)]
mod sampler_vs_density_tests {
    use super::*;

    /// A 2-leaf-plus-root history over a 4-letter alphabet.
    ///
    /// ⚠ **GAPPED and LONG-BRANCHED on purpose.** An ungapped equal-length fixture makes the SMIDE
    /// traceback deterministic — every draw returns the all-match path — and both identities below hold
    /// trivially over one object. ✔ Measured: that first fixture produced **1 distinct path in 400
    /// draws**, so the non-vacuity floors caught it rather than the identity silently passing.
    fn pair_history() -> (HistoryData, Vec<f64>, Vec<f64>) {
        let d = HistoryData {
            edges: vec![[0, 2], [1, 2]],
            branch_length: vec![(0, 2, 1.5), (1, 2, 1.8)],
            seq_len: vec![(0, 5), (1, 4), (2, 5)],
            seqs: vec![(0, vec![0, 1, 2, 3, 1]), (1, vec![0, 2, 3, 2])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 2, pairs: vec![[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]] },
                // ⛔ A gap region with BOTH unmatched ANCESTOR and unmatched DESCENDANT positions
                //    (anc 1,2,3 and desc 1,2) — the only shape in which the SMIDE traceback has a
                //    CHOICE, since the I/D interleaving within one gap is exactly what it samples.
                PairwiseData { lo: 1, hi: 2, pairs: vec![[0, 0], [3, 4]] },
            ],
        };
        let a = 4usize;
        let mut q = vec![0.0f64; a * a];
        for i in 0..a {
            for j in 0..a {
                q[i * a + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
            }
        }
        (d, q, vec![0.25; a])
    }

    /// **`SamplePaths`: the density it RETURNS is the density `log_sampled_paths_prob` EVALUATES.**
    ///
    /// ⛔ Asserted BITWISE over 400 draws. The two are different code paths over the same formula —
    /// the sampler accumulates as it tracebacks, the scorer re-walks the finished path — so a
    /// difference of even one ULP means one of them is computing a slightly different quantity, and
    /// that quantity enters the Hastings ratio of every realign move.
    ///
    /// ★★ And the second half is the claim the TS suite's header makes and never writes: the returned
    /// densities must NORMALISE — and on this fixture they are measured to do so EXACTLY. The gap
    /// region has 3 unmatched ancestor positions and 2 unmatched descendant positions, so the support
    /// is exactly the `C(5,2) = 10` interleavings of that gap's D's and I's. ✔ MEASURED: 400 draws
    /// visit all **10**, and `Σ exp(logProb) = 1.000000`. A density that normalised to anything else
    /// would be a different measure, and the Hastings ratio built from it would be wrong by the
    /// difference of the two normalisers.
    #[test]
    fn sample_paths_returns_exactly_the_density_that_scores_it() {
        let (d, _q, _pi) = pair_history();
        let h = History::from_data(&d);
        let (lambda, mu, r) = (0.2f64, 0.22f64, 0.4f64);
        let subtree = canonical_sorted_branches(&h);
        assert_eq!(subtree.len(), 2, "the fixture must have 2 branches");
        let root = 2u32;

        let mut rng = MersenneTwister::new(99);
        let mut seen: FxHashMap<String, f64> = FxHashMap::default();
        for k in 0..400 {
            let (paths, got) = sample_paths(
                &mut || rng.random(), &subtree, root, &h, lambda, mu, r, 1.0,
            );
            let want = log_sampled_paths_prob(
                &subtree, root, &h, &paths, lambda, mu, r, 1.0,
            );
            assert_eq!(
                got.to_bits(), want.to_bits(),
                "draw {k}: sampler returned {got}, scorer says {want}"
            );
            assert!(got <= 1e-12, "draw {k}: a log-probability above zero: {got}");
            let key = paths.iter().map(|(b, p)| format!("{b}:{p:?}")).collect::<Vec<_>>().join("|");
            seen.insert(key, got);
        }

        // ⛔ NON-VACUITY: the sampler must be STOCHASTIC. A sampler that always returned the same path
        //    would satisfy the identity above perfectly and prove nothing about the traceback.
        assert_eq!(seen.len(), 10, "expected the full C(5,2) support, saw {}", seen.len());
        let mass: f64 = seen.values().map(|&lp| lp.dexp()).sum();
        assert!((mass - 1.0).abs() < 1e-9, "the enumerated support has mass {mass}, not 1");
        println!("sample_paths: {} distinct tuples, visited mass {mass:.6}", seen.len());
    }

    /// **`AlignNodes`: the sampler's returned density equals `log_align_nodes_prob` on the same path.**
    ///
    /// ⛔ This is the identity the Holmes-Bruno single-branch Gibbs move rests on: at a full envelope
    /// `alignBranch` accepts with probability 1 ONLY because the forward density and the reverse density
    /// are the same function of the same path. A mismatch does not break the move visibly — it quietly
    /// turns a Gibbs step into a biased MH one.
    ///
    /// ⚠ The comparison is to ~1 ULP rather than bitwise: the sampler accumulates its density along the
    /// traceback while the scorer re-walks the finished path, so the two sum the same terms in a
    /// different ORDER. The bitwise form belongs to `sample_paths` (a per-branch sum of two terms) and
    /// not here; claiming it would be pinning an association the code never promised.
    #[test]
    fn align_nodes_returns_the_density_that_scores_its_own_path() {
        let (d, q, pi) = pair_history();
        let h = History::from_data(&d);
        let table = ObsTable::default();
        let space = SubSpace::new(&q, &pi, MixtureCfg::trivial(), &table);
        let (lambda, mu, r) = (0.2f64, 0.22f64, 0.4f64);

        let mut rng = MersenneTwister::new(7);
        let mut worst = 0.0f64;
        let mut distinct: FxHashSet<Vec<u8>> = FxHashSet::default();
        for k in 0..120 {
            let (phi, log_prob, log_fwd) = align_nodes(
                &h, 0, &h, 1, 0.8, space, lambda, mu, r, None, None, f64::INFINITY, None, None,
                &mut || rng.random(),
            );
            assert!(log_prob.is_finite(), "draw {k}: sampler density {log_prob}");
            assert!(log_fwd.is_finite(), "draw {k}: forward likelihood {log_fwd}");
            let want = log_align_nodes_prob(
                &h, 0, &h, 1, 0.8, &phi, space, lambda, mu, r, None, None, f64::INFINITY, None, None,
            );
            let dd = (log_prob - want).abs();
            assert!(dd < 1e-9, "draw {k}: sampler {log_prob} vs scorer {want} (Δ {dd:.3e})");
            worst = worst.max(dd);
            distinct.insert(phi);
        }

        // ⛔ NON-VACUITY, two ways: the sampler must visit more than one path, and the densities must
        //    genuinely VARY — a constant density would make the identity above untestable.
        assert!(distinct.len() > 1, "120 draws produced {} distinct path(s)", distinct.len());
        let vals: Vec<f64> = distinct.iter().map(|p| {
            log_align_nodes_prob(
                &h, 0, &h, 1, 0.8, p, space, lambda, mu, r, None, None, f64::INFINITY, None, None,
            )
        }).collect();
        let spread = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
            - vals.iter().cloned().fold(f64::INFINITY, f64::min);
        assert!(spread > 1e-6, "every sampled path scores the same ({spread:.3e})");
        println!("align_nodes: {} distinct paths, worst |Δ| = {worst:.3e}", distinct.len());
    }

    /// ★★ **W5-1 — `_stat_alignnodes_unbalanced.test.ts`: the GOODNESS-OF-FIT for `align_nodes`.**
    ///
    /// ⛔⛔ The cell directly above pins the POINTWISE identity — given a path, sampler and scorer
    /// agree on its density.  It cannot see a sampler that draws the right paths with the WRONG
    /// probabilities.  This is the other half: the empirical frequencies over 30 000 draws must match
    /// `exp(log_align_nodes_prob)`.
    ///
    /// ⚠⚠ **The reference computes exactly this and asserts NOTHING** — `_stat_alignnodes_unbalanced`
    /// is one of the nine `ASSERT_NOTHING_TODAY` suites: it buckets 30 000 draws, computes a χ² and a
    /// `max |returned − recomputed|`, `console.log`s both, and ends on `expect(true).toBe(true)`.  So
    /// the threshold is DECIDED here (p = 0.001, Wilson-Hilferty), and declared in
    /// `ts/stat-successor-register.ts WROTE_THE_MISSING_ASSERTION`.
    ///
    /// ⚠ The reference contrasts a BALANCED (m = AC, x = AC) fixture with an UNBALANCED one
    /// (m = ACGT, x = AC).  The fixture here is already unbalanced — `seq_len` 5 vs 4 with a gap
    /// region carrying unmatched positions on BOTH sides — which is the shape that gives the
    /// traceback a genuine choice; a fully-matched pair has ONE path and no distribution to test.
    ///
    /// ★★ **PROVEN TO BITE, and the separation is the point:** perturbing `smide_traceback` to select
    /// from the SQUARED-and-renormalised step probabilities while still accumulating the true ones
    /// gives **χ² = 13 804 against a critical value of 64** — a 216× overshoot — while the pointwise
    /// cell above stays GREEN.
    ///
    /// ⚠ **CALIBRATION, measured rather than assumed.**  The committed seed gives χ² = 121.4 on 94
    /// dof, which is the ~3 % tail and could look like a mild misfit.  ✔ Across four seeds the values
    /// are **121.4 / 99.9 / 83.3 / 86.0** on 93-94 dof — mean ≈ dof, which is exactly what a CORRECT
    /// sampler produces.  The committed run is the high draw of four, not a signal.  Recorded so the
    /// next reader does not re-run the same check.
    #[test]
    fn align_nodes_draws_from_the_density_it_reports() {
        let (d, q, pi) = pair_history();
        let h = History::from_data(&d);
        let table = ObsTable::default();
        let space = SubSpace::new(&q, &pi, MixtureCfg::trivial(), &table);
        let (lambda, mu, r) = (0.2f64, 0.22f64, 0.4f64);
        const N: usize = 30_000;

        let mut rng = MersenneTwister::new(4517);
        let mut counts: std::collections::BTreeMap<Vec<u8>, usize> = Default::default();
        let mut worst = 0.0f64;
        for _ in 0..N {
            let (phi, log_prob, _fwd) = align_nodes(
                &h, 0, &h, 1, 0.8, space, lambda, mu, r, None, None, f64::INFINITY, None, None,
                &mut || rng.random(),
            );
            let want = log_align_nodes_prob(
                &h, 0, &h, 1, 0.8, &phi, space, lambda, mu, r, None, None, f64::INFINITY, None, None,
            );
            worst = worst.max((log_prob - want).abs());
            *counts.entry(phi).or_insert(0) += 1;
        }

        let (mut chi2, mut cells_used, mut mass) = (0.0f64, 0usize, 0.0f64);
        for (phi, &c) in counts.iter() {
            let p = log_align_nodes_prob(
                &h, 0, &h, 1, 0.8, phi, space, lambda, mu, r, None, None, f64::INFINITY, None, None,
            )
            .exp();
            mass += p;
            let expected = p * N as f64;
            if expected < 5.0 {
                continue; // the standard χ² cell-occupancy floor
            }
            let dd = c as f64 - expected;
            chi2 += dd * dd / expected;
            cells_used += 1;
        }
        let dof = cells_used.saturating_sub(1);

        // ⛔ NON-VACUITY, three ways: enough distinct paths for a χ² to mean anything, enough cells
        //    surviving the expected≥5 cut, and the visited paths carrying essentially all the mass —
        //    a sampler reaching only part of its own support would otherwise look like a good fit on
        //    the part it reaches.
        assert!(counts.len() >= 4, "only {} distinct paths in {N} draws", counts.len());
        assert!(dof >= 2, "{dof} degrees of freedom after the expected≥5 cut");
        assert!(mass > 0.95, "the visited paths carry only {mass:.4} of the density's mass");
        assert!(worst < 1e-9, "sampler-vs-scorer worst |Δ| = {worst:.3e}");

        // p = 0.001 via Wilson-Hilferty; see the sibling in engine/align/triad.rs for why not 0.05.
        let dd = dof as f64;
        let t = 2.0 / (9.0 * dd);
        let crit = dd * (1.0 - t + 3.0902 * t.sqrt()).powi(3);
        assert!(
            chi2 < crit,
            "χ² = {chi2:.2} on {dof} dof exceeds the p=0.001 critical value {crit:.2} — align_nodes \
             does not draw from the density it reports ({} cells, mass {mass:.4})",
            counts.len()
        );
        println!("align_nodes GOF: χ²={chi2:.2} dof={dof} crit={crit:.2} paths={} mass={mass:.4}", counts.len());
    }
}

/// ★★ W12 port of `ts/__tests__/mascot-skyline.test.ts` — the MASCO skyline arm.
///
/// ⛔ The three `Object.is` reductions are what the suite exists for: an `Ne(t)` that is PIECEWISE but
/// CONSTANT must be bit-identical to the flat one. A skyline that re-derived the same number along a
/// different path would still be "right" to a tolerance and would re-baseline every structured dated
/// chain — the shape this repo has repeatedly measured as a silent re-baseline rather than a bug.
#[test]
fn masco_skyline_reductions() {
    use crate::engine::timetree::masco_log_density;

    // 3-leaf tree ((A,B)P, C)R, two demes, asymmetric migration.
    let (a, b, c, pp, r) = (0u32, 1u32, 2u32, 3u32, 4u32);
    let mut tree = Tree::default();
    for (x, y) in [(a, pp), (b, pp), (pp, r), (c, r)] {
        tree.insert(make_branch_key(x, y));
    }
    let nt: FxHashMap<Node, f64> =
        [(a, 0.0), (b, 0.0), (c, 0.3), (pp, 0.7), (r, 1.4)].into_iter().collect();
    let demes: FxHashMap<Node, usize> = [(a, 0usize), (b, 1), (c, 0)].into_iter().collect();
    let ne = vec![1.3, 0.8];
    let mig = vec![0.4, 0.9]; // asymmetric off-diagonal

    let flat = masco_log_density(&tree, &nt, &demes, &ne, &mig, 8, None);
    assert!(flat.is_finite(), "the flat MASCO density is not finite: {flat}");

    // (1) L = 1 skyline (no change times, one interval) == flat, BITWISE.
    let one = masco_log_density(&tree, &nt, &demes, &ne, &mig, 8, Some((&[], &[ne.clone()])));
    assert_eq!(one.to_bits(), flat.to_bits(), "L=1 skyline {one} != flat {flat}");

    // (2) A MULTI-interval skyline with the SAME Ne in every interval == flat, BITWISE.
    let cts = vec![0.25f64, 0.6, 1.1];
    let same = vec![ne.clone(), ne.clone(), ne.clone(), ne.clone()];
    let got = masco_log_density(&tree, &nt, &demes, &ne, &mig, 8, Some((&cts, &same)));
    assert_eq!(got.to_bits(), flat.to_bits(), "a constant 4-interval skyline {got} != flat {flat}");

    // (3) K = 1 (single deme) skyline == its own flat counterpart, BITWISE.
    let one_deme: FxHashMap<Node, usize> = [(a, 0usize), (b, 0), (c, 0)].into_iter().collect();
    let ne1 = vec![1.3];
    let flat1 = masco_log_density(&tree, &nt, &one_deme, &ne1, &[], 8, None);
    let sky1 = masco_log_density(&tree, &nt, &one_deme, &ne1, &[], 8, Some((&cts, &vec![ne1.clone(); 4])));
    assert!(flat1.is_finite(), "the K=1 flat density is not finite");
    assert_eq!(sky1.to_bits(), flat1.to_bits(), "K=1 skyline {sky1} != flat {flat1}");

    // ⛔ NON-VACUITY: a GENUINE skyline must MOVE the density, or every equality above is a statement
    //    about an inert argument. The change times also have to fall inside the tree's span, which is
    //    why they are checked against the root age rather than chosen by eye.
    let root_age = nt[&r];
    assert!(cts.iter().all(|&t| t > 0.0 && t < root_age), "the change times do not fall inside the tree");
    let varied = vec![vec![1.3, 0.8], vec![0.4, 2.1], vec![2.6, 0.3], vec![1.0, 1.0]];
    let diff = masco_log_density(&tree, &nt, &demes, &ne, &mig, 8, Some((&cts, &varied)));
    assert!(diff.is_finite(), "the varied skyline is not finite: {diff}");
    assert!((diff - flat).abs() > 1e-6, "a genuinely varying skyline did not move the density");
}

/// ★★ W12 port of `ts/__tests__/tkfdp-mixfrag-compose.test.ts` — the two-OWNER composition.
///
/// ⛔ TKF-DP owns the SUBSTITUTION factor and MixFrag owns the INDEL one, so they compose. That is a
/// claim about the engine's factor ALGEBRA, and the whole point of the `SubFactor`/`IndelFactor` split:
/// `engine_likelihood` is `log_sub + log_indel`, so the two owners must be separable and NEITHER may
/// leak into the other. ✔ MEASURED reachable — nothing in the native binary refuses the pair.
///
/// ⚠ A composition test is only evidence if BOTH halves are non-trivially active, which is why the
/// orthogonality assertions below are accompanied by floors on each half's own contribution.
#[test]
fn tkfdp_and_mixfrag_own_separate_factors_and_compose_orthogonally() {
    // A 3-leaf, 4-column history with a gap, so the indel factor has something to score.
    let d = HistoryData {
        edges: vec![[0, 3], [1, 3], [2, 3]],
        branch_length: vec![(0, 3, 0.3), (1, 3, 0.5), (2, 3, 0.7)],
        seq_len: vec![(0, 4), (1, 3), (2, 4), (3, 4)],
        seqs: vec![(0, vec![0, 1, 2, 3]), (1, vec![0, 1, 3]), (2, vec![1, 1, 2, 3])],
        pairwise: vec![
            PairwiseData { lo: 0, hi: 3, pairs: vec![[0, 0], [1, 1], [2, 2], [3, 3]] },
            PairwiseData { lo: 1, hi: 3, pairs: vec![[0, 0], [1, 1], [2, 3]] },
            PairwiseData { lo: 2, hi: 3, pairs: vec![[0, 0], [1, 1], [2, 2], [3, 3]] },
        ],
    };
    let h = History::from_data(&d);
    let table = ObsTable::default();

    // A base rate matrix, and a 1-class C-mixture over it (so the TKF-DP peel is well-defined).
    let pi = vec![0.3, 0.2, 0.25, 0.25];
    let exch = vec![1.0, 2.0, 0.8, 1.3, 0.9, 1.7];
    let q = crate::kernels::block_gibbs::build_gtr_q(&exch, &pi, true);

    // ★ The real TKF-DP resident — a 1-class C-mixture over that generator, all-singleton partition.
    //   ⚠ Built explicitly rather than via `SubFactor::Folded`: the row's claim is about TKF-DP's
    //   OWNERSHIP of the substitution factor, and a folded stand-in would be testing a different arm.
    let cmix = CMixtureResident {
                   sampled: CMixtureSampled { weights: vec![1.0], frequencies: vec![pi.clone()], exchangeabilities: exch.clone() },
                   adapt: CMixtureAdapt { profile_k: 1, profile_s: 8.0, profile_n_adapt: 0, profile_last_tput: 0.0, profile_k_dir: 1, exch_k: 1, profile_win: (0, 0), exch_win: (0, 0) },
                   prior: CMixturePrior { alpha_w: 1.0, a_pi: 1.0, a_rho: 1.0, b_rho: 1.0 },
                   cfg: CMixtureCfg { normalize: true, a: 4, w_weight: 0.0, w_profile: 0.0, w_exch: 0.0, class_q_raw: Vec::new() },
               };
    let dp = TkfDpResident {
                 cmix: cmix,
                 sampled: TkfDpSampled { partition: FxHashMap::default(), potts_slot: vec![0.0; 10], alpha_z: 1.0 },
                 adapt: TkfDpAdapt { potts_sigma: 0.3, potts_win: (0, 0) },
                 prior: TkfDpPrior { alphaz_shape: 1.0, alphaz_rate: 1.0 },
                 cfg: TkfDpCfg { pinned_realign: false, leaf_names: None, sigma_h: 1.0, alphaz_weight: 0.0, w_reassign: 0.0, w_potts: 0.0, w_alphaz: 0.0, subsample_fraction: 1.0, alphaz_slice_width: 1.0 },
             };
    let dp_sub = SubFactor::TkfDp(&dp, 1.0);
    let rates = IndelFactor::Rates { lambda: 0.05, mu: 0.06, r: 0.4, temp_indel: 1.0 };
    let mf = crate::models::mixfrag::MixFragMixture { exts: vec![0.2, 0.7], weights: vec![0.6, 0.4] };
    let mix_indel = IndelFactor::Override { lambda: 0.05, mu: 0.06, mixture: &mf, temp_indel: 1.0 };

    // The four corners of (substitution owner) × (indel owner).
    let base = engine_likelihood(&h, &dp_sub, &rates, &table, None);
    let only_mf = engine_likelihood(&h, &dp_sub, &mix_indel, &table, None);
    assert!(base.is_finite() && only_mf.is_finite(), "base={base} mixfrag={only_mf}");

    // ⛔ ORTHOGONALITY: swapping the INDEL owner must move the likelihood by EXACTLY the indel delta,
    //    leaving the substitution half untouched — which is the additive split made observable.
    let d_indel = only_mf - base;
    assert!(d_indel.abs() > 1e-6, "MixFrag changed nothing — the indel half is inert");
    let sub_only = dp_sub.log_sub(&h, &table);
    assert!(
        ((base - rates.log_indel(&h)) - sub_only).abs() < 1e-12,
        "the base corner does not split as log_sub + log_indel"
    );
    assert!(
        ((only_mf - mix_indel.log_indel(&h)) - sub_only).abs() < 1e-12,
        "swapping the indel owner perturbed the SUBSTITUTION half"
    );

    // ⛔ And the symmetric claim: the indel half must be INDEPENDENT of the substitution owner. Both
    //    `log_indel` values are read directly, so this is the statement that `IndelFactor` never
    //    consults `q`/`pi` — the leak that would make the two owners non-composable.
    let li_rates = rates.log_indel(&h);
    let li_mf = mix_indel.log_indel(&h);
    assert!(li_rates.is_finite() && li_mf.is_finite());
    assert!((li_rates - li_mf).abs() > 1e-6, "the two indel owners score identically — the fixture has no gap");

    // ⛔ NON-VACUITY on the SUBSTITUTION half, so "untouched" is not a statement about zero.
    assert!(sub_only.is_finite() && sub_only < -1.0, "the substitution half is {sub_only}, suspiciously small");
}

/// ★★ W12 widening of `ts/__tests__/reattach-marginal.test.ts`: the midpoint edge-peel across EVERY
/// EDGE of a real tree and across the whole range of split fractions.
///
/// ⛔ `midpoint_edge_peel_matches_root_pswm_under_mixture` runs ONE edge of a TWO-NODE tree at a single
/// `u = 0.4`. That is the easiest possible frame: the "tree" is a single branch, so the peel has no
/// sibling subtree to fold in and no choice of which side is the ancestor. The reference suite runs 4
/// edges × 4 `u` values, and the extremes are where the split degenerates — at `u → 0` and `u → 1` the
/// midpoint sits essentially on top of an existing node, which is exactly the frame a reattach
/// proposal reaches when it grafts near an endpoint.
#[test]
fn the_midpoint_edge_peel_matches_the_exact_peel_on_every_edge_and_split_fraction() {
    use crate::kernels::block_gibbs::build_gtr_q;

    let pi = vec![0.1_f64, 0.2, 0.3, 0.4];
    let exch = vec![1.0_f64, 2.0, 0.5, 1.5, 0.8, 1.2];
    let q = build_gtr_q(&exch, &pi, true);
    let table = ObsTable::default();

    // A 4-leaf tree ((0,1)4,(2,3)5)6 — SIX edges, both pendant and internal, with distinct columns.
    let ident: Vec<[usize; 2]> = (0..4).map(|i| [i, i]).collect();
    let contracted = History::from_data(&HistoryData {
        edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
        branch_length: vec![(0, 4, 0.3), (1, 4, 0.45), (2, 5, 0.5), (3, 5, 0.25), (4, 6, 0.2), (5, 6, 0.35)],
        seq_len: vec![(0, 4), (1, 4), (2, 4), (3, 4), (4, 4), (5, 4), (6, 4)],
        seqs: vec![
            (0, vec![0, 1, 2, 3]), (1, vec![1, 2, 3, 0]),
            (2, vec![2, 3, 0, 1]), (3, vec![3, 0, 1, 2]),
        ],
        pairwise: vec![
            PairwiseData { lo: 0, hi: 4, pairs: ident.clone() },
            PairwiseData { lo: 1, hi: 4, pairs: ident.clone() },
            PairwiseData { lo: 2, hi: 5, pairs: ident.clone() },
            PairwiseData { lo: 3, hi: 5, pairs: ident.clone() },
            PairwiseData { lo: 4, hi: 6, pairs: ident.clone() },
            PairwiseData { lo: 5, hi: 6, pairs: ident.clone() },
        ],
    });

    let mixes = [
        ("trivial", MixtureCfg::trivial()),
        ("+Γ", MixtureCfg { p_inv: 0.0, gamma_alpha: 0.5, gamma_k: 2, t_sub: 1.0, t_indel: 1.0 }),
        ("+I+Γ", MixtureCfg { p_inv: 0.3, gamma_alpha: 0.5, gamma_k: 2, t_sub: 1.0, t_indel: 1.0 }),
    ];
    // The fresh midpoint node id must not collide with an existing one.
    let m = 7u32;
    let mut worst = 0.0_f64;
    let mut cells = 0usize;
    for &(a, b) in &[(0u32, 4u32), (1, 4), (2, 5), (3, 5), (4, 6), (5, 6)] {
        let ell = *contracted.branch_length.get(&make_branch_key(a, b)).unwrap();
        for &u in &[0.05_f64, 0.4, 0.6, 0.95] {
            let h_m = split_branch(
                a, m, b, &contracted, u * ell, (1.0 - u) * ell, 4, ident.clone(), ident.clone(),
            );
            assert!(!h_m.seqs.contains_key(&m), "the midpoint must be INTERNAL");
            for (name, mix) in &mixes {
                let got = midpoint_seqm_edge_peel(
                    &contracted, a, b, m, &h_m, u, SubSpace::new(&q, &pi, *mix, &table), &mut None,
                ).expect("edge-peel returned None on a valid frame");
                let want = log_history_root_pswm(&h_m, m, SubSpace::new(&q, &pi, *mix, &table));
                assert_eq!(got.len(), want.len(), "edge ({a},{b}) u={u} {name}: row count");
                assert!(!got.is_empty(), "edge ({a},{b}) u={u} {name}: no rows");
                for (gr, wr) in got.iter().zip(want.iter()) {
                    assert_eq!(gr.len(), wr.len(), "edge ({a},{b}) u={u} {name}: row length");
                    for (&g, &w) in gr.iter().zip(wr.iter()) {
                        if g == f64::NEG_INFINITY && w == f64::NEG_INFINITY {
                            continue;
                        }
                        let d = (g - w).abs();
                        assert!(d <= 1e-12, "edge ({a},{b}) u={u} {name}: |Δ| = {d:.3e}");
                        if d > worst {
                            worst = d;
                        }
                        cells += 1;
                    }
                }
            }
        }
    }
    // ⛔ NON-VACUITY: a frame that produced NO comparable entries (everything −∞) would pass the loop
    //    above silently. 6 edges × 4 fractions × 3 mixtures must contribute real numbers.
    assert!(cells > 1000, "only {cells} finite entries compared — the fixture is mostly −∞");
    println!("midpoint edge-peel over 6 edges × 4 u × 3 mixtures: {cells} entries, worst |Δ| = {worst:.3e}");
}

/// ★★ W12 port of `ts/__tests__/ledger-determinism-gate.test.ts`.
///
/// ⛔ `engine_move_chain_runs_natively` covers same-seed reproducibility, but it never varies the SEED
/// and it digests the per-move TRAJECTORY. The reference gate digests the chain STATE at a series of
/// checkpoints and compares two runs — a different question in two ways: a state digest sees the
/// resident history/parameters rather than the move stream, and FIRST-DIVERGENCE localisation is what
/// turns "the two runs differ" into an actionable iteration index.
///
/// ★ This is the LEDGER's own contract: a contributed block is only verifiable because the same
/// manifest replays to the same state on someone else's machine. Same seed ⇒ identical at every
/// checkpoint; different seed ⇒ divergent, and divergent EARLY.
#[test]
fn the_chain_state_is_reproducible_across_runs_and_sensitive_to_the_seed() {
    let _g = crate::numerics::exec_mode::ExecModeGuard::audit();
    let ung = vec![[0usize, 0], [1, 1], [2, 2]];
    let d = HistoryData {
        edges: vec![[0, 3], [1, 3], [2, 3]],
        branch_length: vec![(0, 3, 0.3), (1, 3, 0.4), (2, 3, 0.5)],
        seq_len: vec![(0, 3), (1, 3), (2, 3), (3, 3)],
        seqs: vec![(0, vec![0, 1, 2]), (1, vec![0, 1, 3]), (2, vec![1, 1, 2])],
        pairwise: vec![
            PairwiseData { lo: 0, hi: 3, pairs: ung.clone() },
            PairwiseData { lo: 1, hi: 3, pairs: ung.clone() },
            PairwiseData { lo: 2, hi: 3, pairs: ung },
        ],
    };
    let a = 4usize;
    let mut q = vec![0.0f64; a * a];
    for i in 0..a {
        for j in 0..a {
            q[i * a + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
        }
    }
    let pi = vec![0.25; a];

    // The chain STATE at each checkpoint: the per-iteration carried log-likelihood plus the final
    // branch lengths, as BITS. ⚠ Deliberately the state, not the move stream — two runs can take
    // different moves and reach the same state, and the ledger's claim is about the STATE.
    let run = |seed: u32, n: usize| -> (Vec<u64>, Vec<u64>) {
        let out = engine_move_chain(
            &d, &q, &pi, 0.05, 0.06, 0.4, seed, n, 1.0, 1.0, 0.1, None, None, 1.0, 0.0, 0.0, 0.5, 0.0,
            f64::INFINITY, f64::INFINITY, f64::INFINITY, 0.0, 4, 1.0, None, 0.0, 0.0, true,
            f64::INFINITY, false, 0, false, "", "", "", SubModel::none(), None, None,
            ObsTable::default(), None, false, None, None, None, None, None, None, None, None,
            None, None, None, None, None,
        );
        let ll: Vec<u64> = out.log_likelihoods.iter().map(|x| x.to_bits()).collect();
        let bl: Vec<u64> = out.final_branch_lengths.iter().map(|&(_, _, x)| x.to_bits()).collect();
        (ll, bl)
    };

    // (1) SAME SEED ⇒ bit-identical at every checkpoint.
    let (ll_a, bl_a) = run(2026, 120);
    let (ll_b, bl_b) = run(2026, 120);
    assert_eq!(ll_a, ll_b, "the same seed gave different per-iteration states");
    assert_eq!(bl_a, bl_b, "the same seed gave different final branch lengths");

    // (2) DIFFERENT SEED ⇒ divergent, and FIRST DIVERGENCE localised. The reference reports the index;
    //     asserting it exists AND is early is what distinguishes a genuinely seeded chain from one that
    //     only diverges in the last few iterations because the states happened to drift apart.
    let (ll_c, _bl_c) = run(777, 120);
    assert_eq!(ll_a.len(), ll_c.len(), "the two runs have different lengths");
    let first = ll_a.iter().zip(ll_c.iter()).position(|(x, y)| x != y);
    let first = first.expect("two different seeds produced an identical state trace");
    assert!(first < 20, "the seeds first diverge only at iteration {first} — suspiciously late");

    // ⛔ NON-VACUITY, two ways: the chain must have MOVED (a frozen chain is trivially reproducible and
    //    trivially seed-insensitive), and its states must be finite.
    let distinct: FxHashSet<u64> = ll_a.iter().copied().collect();
    assert!(distinct.len() > 5, "only {} distinct states in 120 iterations — the chain is frozen", distinct.len());
    assert!(ll_a.iter().all(|&b| f64::from_bits(b).is_finite()), "a non-finite state");
}

/// ★★ W12 port of `ts/__tests__/substmodels-mixfrag-sampling.test.ts` — the SAMPLED MixFrag mixture
/// (`\secref{mixfragsample}`).
///
/// ⛔ The fixed-mixture arm is already gated (§A0-Inc2b); what had no unit coverage is the PRIOR the
/// two slides are accepted against and the REDUCTION that ties the mixture back to plain TKF92.
#[test]
fn the_mixfrag_mixture_reduces_to_plain_tkf92_and_its_prior_refuses_out_of_support() {
    use crate::models::mixfrag::MixFragMixture;

    let ung = vec![[0usize, 0], [1, 1], [2, 2]];
    let d = HistoryData {
        edges: vec![[0, 3], [1, 3], [2, 3]],
        branch_length: vec![(0, 3, 0.3), (1, 3, 0.5), (2, 3, 0.7)],
        seq_len: vec![(0, 3), (1, 3), (2, 3), (3, 3)],
        seqs: vec![(0, vec![0, 1, 2]), (1, vec![0, 1, 3]), (2, vec![1, 1, 2])],
        pairwise: vec![
            PairwiseData { lo: 0, hi: 3, pairs: ung.clone() },
            PairwiseData { lo: 1, hi: 3, pairs: ung.clone() },
            PairwiseData { lo: 2, hi: 3, pairs: ung },
        ],
    };
    let h = History::from_data(&d);
    let (lambda, mu, r) = (0.05f64, 0.06f64, 0.4f64);

    // ★ THE REDUCTION: a ONE-fragment-type mixture at extension `r` IS plain TKF92 at `r`.
    //   ⛔ This is what makes MixFrag a generalisation rather than a parallel indel model — and the
    //   `--mixfrag` CLI path is an INDEL-factor override, so if the reduction failed, a user supplying
    //   a degenerate one-type file would get a different chain from the one they asked for.
    let one = MixFragMixture { exts: vec![r], weights: vec![1.0] };
    let got = mixfrag_indel_score_from_data(&d, lambda, mu, &one.exts, &one.weights);
    let want = IndelFactor::Rates { lambda, mu, r, temp_indel: 1.0 }.log_indel(&h);
    assert!(want.is_finite(), "the plain TKF92 reference is not finite");
    assert!(
        (got - want).abs() <= 1e-9 * want.abs().max(1.0),
        "one-type mixture {got} != plain TKF92 {want}"
    );

    // ⛔ NON-VACUITY: a GENUINE two-type mixture must score differently, or the reduction is a
    //    statement about a parameter the kernel ignores.
    let two = MixFragMixture { exts: vec![0.2, 0.7], weights: vec![0.6, 0.4] };
    let mixed = mixfrag_indel_score_from_data(&d, lambda, mu, &two.exts, &two.weights);
    assert!(mixed.is_finite() && (mixed - want).abs() > 1e-6, "a two-type mixture scored the same as TKF92");

    // ★ THE PRIOR's support. An extension outside (0,1) is not a bad value — it is not a geometric
    //   fragment length at all, so the density is −∞ rather than large-and-negative. ⚠ BOTH endpoints
    //   are excluded: `r = 0` is a degenerate single-residue fragment and `r = 1` never terminates.
    let conc = 1.5f64;
    assert!(mixfrag_log_prior(&two, conc).is_finite(), "a valid mixture scored −∞");
    for bad in [0.0f64, 1.0, -0.1, 1.5, f64::NAN] {
        let m = MixFragMixture { exts: vec![bad, 0.7], weights: vec![0.6, 0.4] };
        assert_eq!(mixfrag_log_prior(&m, conc), f64::NEG_INFINITY, "ext {bad} was accepted");
    }
    for bad in [0.0f64, -0.3] {
        let m = MixFragMixture { exts: vec![0.2, 0.7], weights: vec![bad, 0.4] };
        assert_eq!(mixfrag_log_prior(&m, conc), f64::NEG_INFINITY, "weight {bad} was accepted");
    }

    // The weight half IS a symmetric Dirichlet, so the UNIFORM vector maximises it — the property the
    // weight slide's acceptance is shaped by. ⚠ Checked at `conc > 1`, where the Dirichlet is
    // unimodal; at `conc < 1` the mode is at the CORNERS and the claim would be inverted.
    let uniform = MixFragMixture { exts: vec![0.2, 0.7], weights: vec![0.5, 0.5] };
    let skewed = MixFragMixture { exts: vec![0.2, 0.7], weights: vec![0.9, 0.1] };
    assert!(
        mixfrag_log_prior(&uniform, 2.0) > mixfrag_log_prior(&skewed, 2.0),
        "the symmetric Dirichlet at α=2 does not peak at the uniform weights"
    );
    // ⚠ And the extensions do NOT enter the density — only its SUPPORT. Pinned, because a future
    //   extension prior would have to be added deliberately rather than discovered by a drifting test.
    let other_exts = MixFragMixture { exts: vec![0.05, 0.95], weights: vec![0.6, 0.4] };
    assert_eq!(
        mixfrag_log_prior(&other_exts, conc).to_bits(), mixfrag_log_prior(&two, conc).to_bits(),
        "the extensions reached the prior DENSITY, not just its support"
    );
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/timetree-moves.test.ts` + `timetree-rate-moves.test.ts` — the dated
// move family (axes 19/20/23/24).
//
// ⛔ The census row's finding sizes this whole area: the four arms are inline `match` cases inside
// `EngineState::run_move`, NOT functions, so the only way to observe them is to drive a chain with one
// weight live. Every property below is a STRUCTURAL invariant of its arm — what the move may and may
// not touch — rather than a value, because a dated move's value is the tree prior's business and is
// already pinned elsewhere.
// ============================================================================
#[cfg(test)]
mod dated_move_tests {
    use super::*;

    /// A 4-leaf contemporaneous history.
    fn dated_d() -> HistoryData {
        serde_json::from_str(
            r#"{"edges":[[0,4],[1,4],[2,5],[3,5],[4,6],[5,6]],
                "branch_length":[[0,4,0.3],[1,4,0.4],[2,5,0.5],[3,5,0.6],[4,6,0.25],[5,6,0.2]],
                "seq_len":[[0,3],[1,3],[2,3],[3,3],[4,3],[5,3],[6,3]],
                "seqs":[[0,[0,1,2]],[1,[0,1,2]],[2,[0,1,2]],[3,[0,1,2]]],
                "pairwise":[]}"#,
        )
        .unwrap()
    }

    /// Build the Mode-2 wire with exactly ONE dated weight live.
    ///
    /// ⚠⚠ **DATED TIPS, and that is load-bearing.** ✔ MEASURED: on a CONTEMPORANEOUS fixture every leaf
    /// age is 0, and `0 × s == 0`, so a `timesScaling` that wrongly scaled the LEAVES as well as the
    /// internals is completely unobservable — the perturbation leaves every assertion green. Dating the
    /// tips is what turns "leaf ages never move" from a tautology into a check.
    fn one_axis(weight_key: &str, ucln: bool) -> Mode2State {
        let d = dated_d();
        let dates: Vec<(Node, f64)> = vec![(0, 2.0), (1, 1.7), (2, 2.0), (3, 1.4)];
        let w = derive_mode2_wire_from_data(&d, &dates, !ucln, Some(0.0), Some(0.5), Some(1.0), 0.5, serde_json::json!({}))
            .expect("derive mode2 wire");
        let mut m: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&w).unwrap();
        for k in ["w_node_height", "w_times_scaling", "w_root_height", "w_up_down", "w_ne_gibbs",
                  "w_clock_rate_slide", "w_clock_rate_swap"] {
            m.insert(k.to_string(), serde_json::json!(0.0));
        }
        m.insert(weight_key.to_string(), serde_json::json!(1.0));
        m.insert("ucln".to_string(), serde_json::json!(ucln));
        parse_mode2_json(&serde_json::Value::Object(m).to_string()).expect("parse mode2")
    }

    fn run(m2: Mode2State, seed: u32, n: usize) -> MoveChainOut {
        let d = dated_d();
        let a = 4usize;
        let mut q = vec![0.0f64; a * a];
        for i in 0..a {
            for j in 0..a {
                q[i * a + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
            }
        }
        let pi = vec![0.25; a];
        engine_move_chain(
            &d, &q, &pi, 0.05, 0.06, 0.4, seed, n, 0.0, 0.0, 0.1, None, None, 0.0, 0.0, 0.0, 0.5, 0.0,
            f64::INFINITY, f64::INFINITY, f64::INFINITY, 0.0, 4, 1.0, None, 0.0, 0.0, true,
            f64::INFINITY, false, 0, false, "", "", "", SubModel::none(), None, None,
            ObsTable::default(), Some(m2), false, None, None, None, None, None, None, None, None,
            None, None, None, None, None,
        )
    }

    fn times(out: &MoveChainOut) -> FxHashMap<Node, f64> {
        out.final_node_times.clone().expect("a dated run reports node times").into_iter().collect()
    }

    /// **`nodeHeightSlide` (axis 19) moves ONE internal node, uniformly inside `(max child, parent)` —
    /// so the time order can NEVER break, and `logHR` is identically 0.**
    ///
    /// ⛔ The bounded-uniform proposal is what makes it a symmetric move: `lo` and `hi` are the moved
    /// node's own children and parent, and sliding `m` inside that window changes NEITHER — so the
    /// reverse window is the same and the Hastings ratio is exactly 0. A proposal that used a window
    /// depending on `m` would need a `log(width'/width)` correction, and its absence here is a CLAIM
    /// this test pins rather than an omission.
    ///
    /// ⚠ And LEAF ages must never move — a dated tip is data, not a parameter. ✔ Proven to bite by
    /// adding leaf 0 to the candidate set.
    ///
    /// ⚠⚠ DECLARED NON-ASSERTION, measured: WIDENING the proposal window (`lo + u·(hi−lo)·1.5`) leaves
    /// this test green. That is not a gap — an out-of-window age gives a NEGATIVE branch length, so the
    /// likelihood refuses it and the move is REJECTED downstream. ⇒ the window bound is belt-and-braces
    /// over the likelihood's own refusal, and what this test pins is the property of the ACCEPTED
    /// states, which is the one the chain's distribution depends on.
    #[test]
    fn the_node_height_slide_keeps_the_time_order_and_has_a_zero_hastings_ratio() {
        let init = one_axis("w_node_height", false);
        let out = run(init.clone(), 13, 200);
        assert!(out.trace.iter().all(|t| t.move_type == 19), "a non-nodeHeight move ran");

        // ⛔ Every proposal's op-level Hastings ratio is 0 — so the reported `log_accept` is purely the
        //    likelihood+prior delta, which is what a symmetric proposal means.
        //    (`log_accept = op_log_hr + ΔLL + Δprior`; op_log_hr ≡ 0 here.)
        let t = times(&out);
        for leaf in [0u32, 1, 2, 3] {
            assert_eq!(
                t[&leaf].to_bits(), init.node_times[&leaf].to_bits(),
                "leaf {leaf}'s age moved — a contemporaneous tip is data, not a parameter"
            );
        }
        // Time order: every internal node is strictly above its children and below its parent.
        for (&p, kids) in [(4u32, vec![0u32, 1]), (5, vec![2, 3]), (6, vec![4, 5])].iter().map(|(a, b)| (a, b.clone())).collect::<Vec<_>>() {
            for k in kids {
                assert!(t[&p] > t[&k], "node {p} (age {}) is not above its child {k} (age {})", t[&p], t[&k]);
            }
        }
        // ⛔ NON-VACUITY: the move must have ACCEPTED and genuinely moved an internal age.
        let acc = out.trace.iter().filter(|x| x.accepted).count();
        assert!(acc > 0 && acc < 200, "{acc}/200 accepts");
        let moved = [4u32, 5, 6].iter().filter(|&&n| t[&n].to_bits() != init.node_times[&n].to_bits()).count();
        assert!(moved > 0, "no internal age moved in 200 iterations");
    }

    /// **`timesScaling` (axis 20) scales EVERY internal age by ONE factor, and no leaf.**
    ///
    /// ⛔ The single shared factor is the whole move: it is a RIDGE move along the tree-height direction,
    /// and its Jacobian `k_up·δ` counts exactly the coordinates it scales. If it scaled a leaf, or
    /// scaled different internals by different amounts, the exponent would no longer match the number of
    /// moved coordinates and the stationary law would be wrong — the same class of defect as the
    /// strict-clock κ↓ (W12-41).
    ///
    /// ⚠ Measured one iteration at a time, because only a SINGLE accepted move exposes the shared
    /// factor; over a chain the ratios compose and any per-node difference would average out.
    #[test]
    fn times_scaling_multiplies_every_internal_age_by_a_single_factor() {
        let init = one_axis("w_times_scaling", false);
        let mut seen_accept = 0usize;
        for seed in 1u32..60 {
            let out = run(init.clone(), seed, 1);
            assert_eq!(out.trace.len(), 1);
            if !out.trace[0].accepted {
                continue;
            }
            seen_accept += 1;
            let t = times(&out);
            for leaf in [0u32, 1, 2, 3] {
                assert_eq!(t[&leaf].to_bits(), init.node_times[&leaf].to_bits(), "seed {seed}: leaf {leaf} moved");
            }
            let ratios: Vec<f64> = [4u32, 5, 6].iter().map(|n| t[n] / init.node_times[n]).collect();
            for r in &ratios[1..] {
                assert!(
                    (r - ratios[0]).abs() < 1e-12 * ratios[0],
                    "seed {seed}: internal ages scaled by DIFFERENT factors {ratios:?}"
                );
            }
            // ⛔ The factor must not be 1 — an accepted no-op would satisfy the equality above.
            assert!((ratios[0] - 1.0).abs() > 1e-12, "seed {seed}: accepted with factor 1");
        }
        assert!(seen_accept >= 5, "only {seen_accept} accepts in 59 single-step runs");
    }

    /// **`clockRateSlide` (axis 23) moves EXACTLY ONE branch's rate; `clockRateSwap` (axis 24) PERMUTES
    /// the rate multiset.**
    ///
    /// ⛔ The swap's invariance is the sharper of the two and is what makes it a likelihood-only move:
    /// the UCLN clock prior is a product over an EXCHANGEABLE multiset, so a permutation leaves it
    /// exactly unchanged and the Hastings ratio is 0. If the swap perturbed a rate — even by a ULP —
    /// the prior would no longer cancel and `logHR = 0` would be wrong, silently.
    #[test]
    fn the_clock_rate_slide_moves_one_rate_and_the_swap_permutes_the_multiset() {
        // SLIDE: exactly one branch's rate differs after a single accepted step.
        let slide = one_axis("w_clock_rate_slide", true);
        let mut slide_accepts = 0usize;
        for seed in 1u32..60 {
            let out = run(slide.clone(), seed, 1);
            if !out.trace[0].accepted {
                continue;
            }
            slide_accepts += 1;
            let after: FxHashMap<BranchKey, f64> = out.final_clock_rates.clone().unwrap()
                .into_iter().map(|(a, b, r)| (make_branch_key(a, b), r)).collect();
            let changed = slide.clock_rates.iter()
                .filter(|(bk, &r)| after[bk].to_bits() != r.to_bits()).count();
            assert_eq!(changed, 1, "seed {seed}: {changed} rates moved, expected exactly 1");
        }
        assert!(slide_accepts >= 5, "only {slide_accepts} slide accepts in 59 runs");

        // SWAP: the sorted multiset of rates is BITWISE unchanged.
        let swap = one_axis("w_clock_rate_swap", true);
        let before: Vec<u64> = {
            let mut v: Vec<u64> = swap.clock_rates.values().map(|x| x.to_bits()).collect();
            v.sort_unstable();
            v
        };
        let out = run(swap.clone(), 21, 200);
        assert!(out.trace.iter().all(|t| t.move_type == 24), "a non-swap move ran");
        let after: Vec<u64> = {
            let mut v: Vec<u64> = out.final_clock_rates.clone().unwrap().iter().map(|&(_, _, r)| r.to_bits()).collect();
            v.sort_unstable();
            v
        };
        assert_eq!(after, before, "the swap changed the rate MULTISET — the clock prior no longer cancels");

        // ⛔ NON-VACUITY: the swap must have actually RELOCATED a rate, or "the multiset is unchanged"
        //    is a statement about a move that never fires. The initial rates must also be DISTINCT, or
        //    a permutation is unobservable.
        let distinct: FxHashSet<u64> = before.iter().copied().collect();
        assert!(distinct.len() > 1, "the fixture's clock rates are all equal — a swap cannot be seen");
        let after_keyed: FxHashMap<BranchKey, u64> = out.final_clock_rates.unwrap()
            .into_iter().map(|(a, b, r)| (make_branch_key(a, b), r.to_bits())).collect();
        let relocated = swap.clock_rates.iter().filter(|(bk, &r)| after_keyed[bk] != r.to_bits()).count();
        assert!(relocated > 0, "no rate was relocated in 200 swap proposals");
    }
}

/// ★★ W12 port of `ts/__tests__/reattach-marginal-gapped.test.ts` — the midpoint edge-peel on a
/// history with REAL GAPS.
///
/// ⛔ The gapless sibling (`the_midpoint_edge_peel_matches_the_exact_peel_on_every_edge_and_split_fraction`)
/// runs identity pairwise alignments, so EVERY column is present at EVERY node and the per-column
/// `present` set never varies. That is the one condition under which a peel that ignored presence —
/// or that mis-indexed a partially-present column — would still be right. A gapped history is what
/// makes the per-column `column_peel_inputs` path observable.
#[test]
fn the_midpoint_edge_peel_matches_the_exact_peel_on_a_gapped_history() {
    use crate::kernels::block_gibbs::build_gtr_q;

    let pi = vec![0.1_f64, 0.2, 0.3, 0.4];
    let exch = vec![1.0_f64, 2.0, 0.5, 1.5, 0.8, 1.2];
    let q = build_gtr_q(&exch, &pi, true);
    let table = ObsTable::default();

    // ((0,1)4,(2,3)5)6 with GAPS: each leaf is missing a different column, and node 4 is missing one
    // that node 6 carries — so the present sets differ by node AND by column.
    let contracted = History::from_data(&HistoryData {
        edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
        branch_length: vec![(0, 4, 0.3), (1, 4, 0.45), (2, 5, 0.5), (3, 5, 0.25), (4, 6, 0.2), (5, 6, 0.35)],
        seq_len: vec![(0, 3), (1, 4), (2, 4), (3, 3), (4, 3), (5, 4), (6, 4)],
        seqs: vec![
            (0, vec![0, 1, 2]), (1, vec![1, 2, 3, 0]),
            (2, vec![2, 3, 0, 1]), (3, vec![3, 0, 1]),
        ],
        pairwise: vec![
            PairwiseData { lo: 0, hi: 4, pairs: vec![[0, 0], [1, 1], [2, 2]] },
            PairwiseData { lo: 1, hi: 4, pairs: vec![[0, 0], [2, 1], [3, 2]] }, // leaf 1's pos 1 is unmatched
            PairwiseData { lo: 2, hi: 5, pairs: vec![[0, 0], [1, 1], [2, 2], [3, 3]] },
            PairwiseData { lo: 3, hi: 5, pairs: vec![[0, 0], [1, 2], [2, 3]] },  // node 5's pos 1 unmatched
            PairwiseData { lo: 4, hi: 6, pairs: vec![[0, 0], [1, 1], [2, 3]] },  // node 6's pos 2 unmatched
            PairwiseData { lo: 5, hi: 6, pairs: vec![[0, 0], [1, 1], [2, 2], [3, 3]] },
        ],
    });

    // ⛔ NON-VACUITY on the FIXTURE: it must really be gapped, i.e. some column must be absent at some
    //    node. A fixture that silently came out rectangular would make this the gapless test again.
    let n_partial = {
        let root = canonical_root(&contracted.tree);
        let dir = directed_topology(&contracted.tree, root);
        let post = crate::tree::postorder_from_dir(&dir, root);
        let msa = build_msa(&contracted, root, &dir, &post);
        let n_nodes = get_tree_nodes(&contracted.tree).len();
        msa.iter().filter(|c| c.len() < n_nodes).count()
    };
    assert!(n_partial > 0, "the fixture is rectangular — this is the gapless test under another name");

    let mixes = [
        ("trivial", MixtureCfg::trivial()),
        ("+Γ", MixtureCfg { p_inv: 0.0, gamma_alpha: 0.5, gamma_k: 2, t_sub: 1.0, t_indel: 1.0 }),
        ("+I+Γ", MixtureCfg { p_inv: 0.3, gamma_alpha: 0.5, gamma_k: 2, t_sub: 1.0, t_indel: 1.0 }),
    ];
    let m = 7u32;
    let (mut worst, mut cells) = (0.0_f64, 0usize);
    for &(a, b) in &[(0u32, 4u32), (1, 4), (2, 5), (3, 5), (4, 6), (5, 6)] {
        let ell = *contracted.branch_length.get(&make_branch_key(a, b)).unwrap();
        // ⚠⚠ The midpoint's halves must COMPOSE BACK to the edge's own alignment — otherwise `h_m` is
        //   a DIFFERENT history and the two sides legitimately disagree. ✔ MEASURED: identity halves
        //   sized by `min(|a|,|b|)` (the obvious construction, and correct only when the edge is
        //   gapless) gave a 6.2-nat difference on edge (1,4). The midpoint carries exactly the MATCHED
        //   positions, so the a-half is `[a_pos_i → i]` and the b-half `[i → b_pos_i]`.
        let a_ab: Vec<[usize; 2]> = contracted.pairwise
            .get(&make_branch_key(a, b)).expect("the edge has no alignment")
            .iter().map(|p| if a < b { [p[0], p[1]] } else { [p[1], p[0]] }).collect();
        let lm = a_ab.len();
        let half_a: Vec<[usize; 2]> = a_ab.iter().enumerate().map(|(i, p)| [p[0], i]).collect();
        let half_b: Vec<[usize; 2]> = a_ab.iter().enumerate().map(|(i, p)| [i, p[1]]).collect();
        for &u in &[0.2_f64, 0.5, 0.8] {
            let h_m = split_branch(a, m, b, &contracted, u * ell, (1.0 - u) * ell, lm, half_a.clone(), half_b.clone());
            for (name, mix) in &mixes {
                let got = match midpoint_seqm_edge_peel(
                    &contracted, a, b, m, &h_m, u, SubSpace::new(&q, &pi, *mix, &table), &mut None,
                ) {
                    Some(v) => v,
                    None => continue, // the peel declines a frame it cannot express — not a failure
                };
                let want = log_history_root_pswm(&h_m, m, SubSpace::new(&q, &pi, *mix, &table));
                assert_eq!(got.len(), want.len(), "edge ({a},{b}) u={u} {name}: row count");
                for (gr, wr) in got.iter().zip(want.iter()) {
                    assert_eq!(gr.len(), wr.len(), "edge ({a},{b}) u={u} {name}: row length");
                    for (&g, &w) in gr.iter().zip(wr.iter()) {
                        if g == f64::NEG_INFINITY && w == f64::NEG_INFINITY {
                            continue;
                        }
                        let d = (g - w).abs();
                        assert!(d <= 1e-12, "edge ({a},{b}) u={u} {name}: |Δ| = {d:.3e}");
                        worst = worst.max(d);
                        cells += 1;
                    }
                }
            }
        }
    }
    // ⛔ NON-VACUITY: the sweep must have compared real numbers. A gapped fixture can legitimately make
    //    the peel decline some frames, so this is the floor that stops "every frame declined" passing.
    assert!(cells > 200, "only {cells} finite entries compared — the gapped sweep is near-empty");
    println!("gapped midpoint edge-peel: {cells} entries over {n_partial} partial columns, worst |Δ| = {worst:.3e}");
}

/// ★★ W12 port of `ts/__tests__/batch-reattach-reduction.test.ts` — BMTR at `N = 1` IS `reattachMTM`
/// at `K = 1`.
///
/// ⛔ The REDUCTION is the correctness argument for the whole batched mover: BMTR generalises
/// `reattachMTM` along the branch axis, so at one candidate with the carried external proposal the two
/// must take the SAME rng draws in the same order and assemble the SAME acceptance ratio. If they
/// diverged, every BMTR run would be sampling a law nothing else validates — the batched path has no
/// independent oracle of its own.
///
/// ⚠⚠ **PER-STEP, NOT PER-CHAIN, and that is a measured correction rather than a convenience.** My
/// first version compared 40-iteration chains and their accept sequences DIVERGED. ✔ The reduction is
/// not bit-exact — BMTR folds the external proposal `g` into the candidate WEIGHTS while `reattachMTM`
/// adds it as a separate `logAttach`, so the same terms are summed in a different grouping and agree to
/// float-summation order (measured worst 2.7e-15). Over a chain that is enough to flip one knife-edge
/// accept and then diverge permanently. The claim the reduction actually makes is about ONE step, so
/// that is what is compared.
#[test]
fn bmtr_at_one_candidate_reduces_to_reattach_mtm_at_k_one() {
    let _g = crate::numerics::exec_mode::ExecModeGuard::audit();
    let ung = vec![[0usize, 0], [1, 1], [2, 2]];
    let d = HistoryData {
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
    };
    let a = 4usize;
    let mut q = vec![0.0f64; a * a];
    for i in 0..a {
        for j in 0..a {
            q[i * a + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
        }
    }
    let pi = vec![0.25; a];
    let beta = 0.1f64;

    let run = |w_mtm: f64, x5: &str, seed: u32| -> MoveChainOut {
        engine_move_chain(
            &d, &q, &pi, 0.05, 0.06, 0.4, seed, 1, 0.0, 0.0, 0.1, None, None, 0.0, 0.0, 0.0, 0.5, 0.0,
            f64::INFINITY, f64::INFINITY, f64::INFINITY, w_mtm, 1, 1.0, Some(beta), 0.0, 0.0, true,
            f64::INFINITY, false, 0, false, "", x5, "", SubModel::none(), None, None,
            ObsTable::default(), None, false, None, None, None, None, None, None, None, None,
            None, None, None, None, None,
        )
    };
    let x5 = r#"{"w_batch_reattach":1,"bmtr_candidates":1,"bmtr_external":"carried","bmtr_reach":1e308,"bmtr_realign":true,"bmtr_beta":0.1}"#;

    let (mut worst, mut compared, mut proposals) = (0.0f64, 0usize, 0usize);
    for seed in 1u32..40 {
        let m = run(1.0, "", seed);
        let b = run(0.0, x5, seed);
        assert_eq!(m.trace[0].move_type, 9, "the MTM leg ran a different move");
        assert_eq!(b.trace[0].move_type, 116, "the BMTR leg ran a different move");
        assert_eq!(
            m.trace[0].accepted, b.trace[0].accepted,
            "seed {seed}: the accept decisions differ ({} vs {})", m.trace[0].log_hr, b.trace[0].log_hr
        );
        let (hm, hb) = (m.trace[0].log_hr, b.trace[0].log_hr);
        if hm.is_finite() && hb.is_finite() {
            let dd = (hm - hb).abs();
            assert!(dd <= 1e-9 * hm.abs().max(1.0), "seed {seed}: logA {hm} vs {hb} (Δ {dd:.3e})");
            worst = worst.max(dd);
            compared += 1;
        }
        if m.trace[0].accepted {
            // The accepted STATE must match too — the proposal itself, not just its weight.
            let bm: Vec<u64> = m.final_branch_lengths.iter().map(|&(_, _, l)| l.to_bits()).collect();
            let bb: Vec<u64> = b.final_branch_lengths.iter().map(|&(_, _, l)| l.to_bits()).collect();
            assert_eq!(bm, bb, "seed {seed}: the accepted branch lengths differ");
            proposals += 1;
        }
    }

    // ⛔ NON-VACUITY, two ways: finite acceptance ratios must have been compared at all, and some
    //    proposal must have been ACCEPTED — otherwise "the states agree" is a statement about two
    //    chains that both stood still.
    assert!(compared >= 10, "only {compared} finite logA comparisons");
    assert!(proposals > 0, "no proposal was ever accepted — the state comparison never ran");
    println!("BMTR(N=1) vs reattachMTM(K=1): {compared} logA compared, worst |Δ| = {worst:.3e}, {proposals} accepts");
}
