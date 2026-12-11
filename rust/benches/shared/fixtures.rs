// Shared engine-chain FIXTURES + driver for the two perf instruments.
//
// ⛔ WHY THIS FILE EXISTS.  `benches/engine_chain.rs` (wall clock, CPU-isolated, manual) and
// `examples/perf_probe.rs` (instruction counts, deterministic, gated) must measure THE SAME WORK, or
// their numbers are not comparable and the gate is costing a chain the bench never runs.  Keeping two
// copies in step with a drift TEST is the hand-maintained-list class this repo keeps being bitten by;
// `include!`ing one source makes the drift UNREPRESENTABLE instead.
//
// ⚠ It lives under `benches/shared/` on purpose: cargo auto-discovers `benches/*.rs` as bench targets,
// so a sibling file here would be compiled as a bench with no `main` and fail the build.  A
// SUBDIRECTORY without `main.rs` is not auto-discovered.
//
// ⚠ `include!`d, not a `mod` — the two includers are separate crates (a bench and an example), so there
// is no shared parent module to hang it off.  Each includer brings its own `use` lines.

/// JC-like DNA generator: off-diagonal 1/3, diagonal −1, uniform π.
fn jc_dna() -> (Vec<f64>, Vec<f64>) {
    let a = 4usize;
    let mut q = vec![0.0f64; a * a];
    for i in 0..a {
        for j in 0..a {
            q[i * a + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
        }
    }
    (q, vec![0.25; a])
}

/// An ungapped all-matched pairwise over `len` columns.
fn ungapped(len: usize) -> Vec<[usize; 2]> {
    (0..len).map(|i| [i, i]).collect()
}

/// A balanced binary rooted history over `n_leaves` leaves (power-of-two shapes are cleanest), each leaf a
/// length-`len` sequence over alphabet size `a` (residues from a deterministic pattern), ungapped matched.
/// Node ids: leaves 0..n_leaves, internal nodes assigned bottom-up.  Returns (HistoryData, q, pi).
fn balanced_history(n_leaves: u32, len: usize, a: u32, q: Vec<f64>, pi: Vec<f64>) -> (HistoryData, Vec<f64>, Vec<f64>) {
    // Build a balanced binary tree by repeatedly pairing the current frontier.
    let mut next_id = n_leaves;
    let mut frontier: Vec<u32> = (0..n_leaves).collect();
    let mut edges: Vec<[u32; 2]> = Vec::new();
    let mut branch_length: Vec<(u32, u32, f64)> = Vec::new();
    // deterministic-ish branch lengths (vary so the Felsenstein/align work is non-degenerate).
    let mut bl = 0.3f64;
    while frontier.len() > 1 {
        let mut nxt = Vec::new();
        let mut i = 0;
        while i + 1 < frontier.len() {
            let (c0, c1) = (frontier[i], frontier[i + 1]);
            let parent = next_id;
            next_id += 1;
            edges.push([c0, parent]);
            edges.push([c1, parent]);
            branch_length.push((c0, parent, bl));
            branch_length.push((c1, parent, bl + 0.1));
            bl = 0.3 + ((parent as f64 * 0.17) % 0.6);
            nxt.push(parent);
            i += 2;
        }
        if i < frontier.len() { nxt.push(frontier[i]); } // carry an odd one up
        frontier = nxt;
    }
    let total_nodes = next_id;
    // seq_len for every node (leaves + internals), all `len` (ungapped matched throughout).
    let seq_len: Vec<(u32, usize)> = (0..total_nodes).map(|n| (n, len)).collect();
    // leaf sequences: deterministic residue pattern per leaf.
    let seqs: Vec<(u32, Vec<u32>)> = (0..n_leaves)
        .map(|leaf| (leaf, (0..len as u32).map(|c| (leaf.wrapping_mul(7).wrapping_add(c.wrapping_mul(3))) % a).collect()))
        .collect();
    let ung = ungapped(len);
    let pairwise: Vec<PairwiseData> = edges.iter()
        .map(|&[lo, hi]| {
            let (l, h) = if lo < hi { (lo, hi) } else { (hi, lo) };
            PairwiseData { lo: l, hi: h, pairs: ung.clone() }
        })
        .collect();
    (HistoryData { edges, branch_length, seq_len, seqs, pairwise }, q, pi)
}

/// Protein generator from the built-in LG matrix (A=20) — the P2 wins are protein-dominated.
fn lg_protein() -> (Vec<f64>, Vec<f64>) {
    let (q, pi) = evolmoves::models::protein_matrices::built_in_matrix("lg").expect("built-in LG matrix");
    (q, pi)
}

/// Run a full-default-move-mix chain of `n` iters.  Weights mirror the native CLI defaults:
/// treeScale 2, branchSlide 3, alignBranch 5, alignNode 3, alignSubtree 5, reattachMtm 4 (K=4,
/// σ-pendant 1.0, likelihood-attach β=0.1 — the production default that fires the carried-CLV peel).
#[allow(clippy::too_many_arguments)]
// ⚠ Returns the chain output rather than discarding it: the probe needs the trajectory digest, and
//   the bench keeps the value live by returning it from its `iter` closure.  `std::hint::black_box`,
//   NOT criterion's — the example has no criterion dependency, and a shared driver must compile in both.
fn run_chain(d: &HistoryData, q: &[f64], pi: &[f64], a: u32, seed: u32, n: usize) -> evolmoves::engine::MoveChainOut {
    let out = engine_move_chain(
        d, q, pi, 0.05, 0.06, 0.4, seed, n,
        /*w_tree_scale*/ 2.0, /*w_branch_slide*/ 3.0, /*log_scale_bound*/ 0.1,
        /*bl_prior_rate*/ None, /*indel*/ None,
        /*w_align_branch*/ 5.0, /*w_align_node*/ 3.0, /*w_align_subtree*/ 5.0,
        /*subtree_expansion_prob*/ 0.5, /*w_prune_graft*/ 0.0,
        /*max_internal_seq_len_ratio*/ 2.0, /*max_seq_length*/ f64::INFINITY, /*max_branch_length*/ f64::INFINITY,
        /*w_reattach_mtm*/ 4.0, /*reattach_k*/ 4, /*pendant_sigma*/ 1.0, /*attach_likelihood*/ Some(0.1),
        /*w_nni*/ 0.0, /*w_nnia*/ 0.0, /*realign_only_when_necessary*/ true, /*band_width*/ f64::INFINITY,
        /*minimal_realign_envelope*/ false, /*minimal_env_flank_erode*/ 0, /*local_envelope*/ false,
        /*adapt_json*/ "", /*x5_json*/ "", /*trait_json*/ "",
        SubModel::none(), /*gtr*/ None, /*gy94*/ None, ObsTable::default(), /*mode2*/ None,
        /*indel_off*/ false, /*mixfrag*/ None, /*mixfrag_sample*/ None, /*raser*/ None, /*mutsel*/ None,
        /*site_omega*/ None, /*branch_omega*/ None, /*branch_site_omega*/ None, /*mutsel_sites*/ None,
        /*cat*/ None, /*partition*/ None, /*cmixture*/ None, /*mixdom_term*/ None, /*site_nu*/ None,
    );
    let _ = a; // (alphabet size documents the fixture; not needed past construction)
    std::hint::black_box(out.trace.len());
    std::hint::black_box(out.final_rng_state.1);
    out
}

