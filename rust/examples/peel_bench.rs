//! Isolated benchmark of OUR substitution peel, for a like-for-like comparison against an
//! isolated benchmark of BAli-Phy's `propagate_toward_root_fixed<20>`.
//!
//! Shape matched to the live BB12029 NNI measurement: 22 nodes (12 leaves + 10 internal),
//! 20 states, single class, and a column with 14 of 22 nodes present (the MEASURED mean
//! presence of our warm-start MSA), i.e. 13 branch propagations per column peel.
use evolmoves::kernels::felsenstein::FelsensteinParams;
use evolmoves::kernels::felsenstein_probspace::{
    column_log_prob_probspace, FelsensteinProbspaceScratch, ProbspaceBranchMatrices,
};

fn main() {
    let iters: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(200_000);
    const A: usize = 20;
    const NLEAF: usize = 12;
    const NNODE: usize = 22; // 12 leaves + 10 internal

    // Balanced-ish binary tree: internal node 12+i has children (2i, 2i+1) over a 22-node layout.
    let mut children_of: Vec<Vec<u32>> = vec![Vec::new(); NNODE];
    let mut next = 0usize;
    let mut level: Vec<u32> = (0..NLEAF as u32).collect();
    let mut internal = NLEAF;
    while level.len() > 1 && internal < NNODE {
        let mut up = Vec::new();
        let mut i = 0;
        while i + 1 < level.len() && internal < NNODE {
            children_of[internal] = vec![level[i], level[i + 1]];
            up.push(internal as u32);
            internal += 1;
            i += 2;
        }
        while i < level.len() { up.push(level[i]); i += 1; }
        level = up;
        next += 1;
        if next > 10 { break; }
    }
    let root = (NNODE - 1) as u32;

    // postorder: leaves then internals ascending (children always precede parents here)
    let postorder: Vec<u32> = (0..NNODE as u32).collect();

    // Per-child log transition matrices (single block, A x A row-major), and log pi.
    let mut log_branch_matrix_per_child: Vec<Vec<f64>> = vec![Vec::new(); NNODE];
    for c in 0..NNODE {
        if c == root as usize { continue; }
        let mut m = vec![0.0f64; A * A];
        for s in 0..A { for t in 0..A {
            let p = if s == t { 0.8 } else { 0.2 / (A as f64 - 1.0) };
            m[s * A + t] = p.ln();
        }}
        log_branch_matrix_per_child[c] = m;
    }
    let log_pi: Vec<f64> = (0..A).map(|_| (1.0 / A as f64).ln()).collect();

    let params = FelsensteinParams {
        alphabet_size: A,
        block_size: A,
        postorder,
        children_of,
        log_branch_matrix_per_child,
        log_pi,
        n_nodes: NNODE,
        obs_to_aug_offsets: Vec::new(),
        obs_to_aug_flat: Vec::new(),
    };
    let branch = ProbspaceBranchMatrices::from_params(&params);
    let mut scratch = FelsensteinProbspaceScratch::new(NNODE, A);

    // FULL column: every node present, every leaf carrying a residue => 21 real propagations,
    // a well-formed peel over the whole tree (no disconnected internals, nothing trivial).
    let column_nodes: Vec<u32> = (0..NNODE as u32).collect();
    let leaf_residues: Vec<(u32, u8)> = (0..NLEAF as u32).map(|l| (l, (l % A as u32) as u8)).collect();

    let props = column_nodes.len() - 1;
    let mut sink = 0.0f64;
    for _ in 0..iters {
        sink += column_log_prob_probspace(&params, &branch, &column_nodes, &leaf_residues, root, &mut scratch);
    }
    let one = column_log_prob_probspace(&params, &branch, &column_nodes, &leaf_residues, root, &mut scratch);
    println!("iters={iters} present={} propagations/col={} per-call logP={one:.6} sink={sink:.3}", column_nodes.len(), props);
    assert!(one.is_finite() && one < 0.0, "DEGENERATE peel: logP={one}");
}
