//! Three-way parity for the Felsenstein WGSL dispatcher:
//! TS reference (f64) ↔ Rust f64 (`column_log_prob`) ↔ Rust+wgpu (f32).
//!
//! The TS↔Rust arrow is checked by the existing `felsenstein_parity.rs`
//! at `atol = 1e-9`; this test checks Rust f64 ↔ wgpu f32 at
//! `atol = 1e-3` per `webgpu-port.md §4`.
//!
//! Skips silently when `wgpu_host()` returns `None` (no GPU available).
//!
//! Feature-gated under `gpu`.

#![cfg(feature = "gpu")]

use evolmoves::kernels::felsenstein::{column_log_prob, FelsensteinParams, FelsensteinScratch};
use evolmoves::wgpu::felsenstein::{felsenstein_log_col_prob, FelsensteinJob};
use evolmoves::wgpu_host::wgpu_host;

/// Build a simple 3-leaf rooted JC tree:
///       4 (root)
///      / \
///     3   2 (leaf)
///    / \
///   0   1   (leaves)
/// All branches at length 0.5 (one big "branch matrix" lookup).
struct Fixture3Leaf {
    a: usize,
    n_nodes: usize,
    root: u32,
    postorder: Vec<u32>,
    parent_of: Vec<u32>,
    children_of: Vec<Vec<u32>>,
    log_pi: Vec<f64>,
    log_branch_matrix_per_child: Vec<Vec<f64>>, // n_nodes × A × A in log-space
}

fn make_3leaf_jc() -> Fixture3Leaf {
    let a = 4usize;
    let n_nodes = 5usize;
    let root = 4u32;

    // JC at branch length 0.5, A=4: P(stay) = 1/4 + 3/4 · exp(-4·0.5/3),
    // P(change) = 1/4 - 1/4 · exp(-4·0.5/3).
    // For each branch (here all the same):
    let beta = (-4.0_f64 * 0.5 / 3.0).exp();
    let p_stay = 0.25 + 0.75 * beta;
    let p_change = 0.25 - 0.25 * beta;
    let mut branch = vec![0.0_f64; a * a];
    for i in 0..a {
        for j in 0..a {
            branch[i * a + j] = if i == j { p_stay } else { p_change };
        }
    }
    let log_branch: Vec<f64> = branch.iter().map(|p| p.ln()).collect();

    // Branch matrix per child node: only nodes 0, 1, 2, 3 have a branch
    // (4 is the root).
    let log_zero = vec![0.0_f64; a * a];
    let log_branch_matrix_per_child = vec![
        log_branch.clone(), // 0
        log_branch.clone(), // 1
        log_branch.clone(), // 2
        log_branch.clone(), // 3
        log_zero,           // 4 (root, unused)
    ];

    let postorder = vec![0u32, 1, 2, 3, 4];
    let parent_of = vec![3u32, 3, 4, 4, u32::MAX];
    let children_of = vec![
        vec![],
        vec![],
        vec![],
        vec![0u32, 1],
        vec![2u32, 3],
    ];

    let log_pi: Vec<f64> = (0..a).map(|_| (1.0_f64 / a as f64).ln()).collect();

    Fixture3Leaf {
        a,
        n_nodes,
        root,
        postorder,
        parent_of,
        children_of,
        log_pi,
        log_branch_matrix_per_child,
    }
}

/// Three MSA columns of (leaf0, leaf1, leaf2) observations.  Tests:
/// match, mismatch, and ambiguous patterns.
fn make_columns() -> Vec<[u8; 3]> {
    vec![
        [0, 0, 0], // all A
        [0, 1, 2], // A C G
        [3, 3, 0], // T T A
        [2, 0, 1], // G A C
        [1, 1, 1], // C C C
    ]
}

/// CPU oracle: per-column log P(leaves observed | JC).
fn cpu_oracle(fix: &Fixture3Leaf, cols: &[[u8; 3]]) -> Vec<f64> {
    let params = FelsensteinParams {
        alphabet_size: fix.a,
        block_size: fix.a, // single-class fixture
        postorder: fix.postorder.clone(),
        children_of: fix.children_of.clone(),
        log_branch_matrix_per_child: fix.log_branch_matrix_per_child.clone(),
        log_pi: fix.log_pi.clone(),
        n_nodes: fix.n_nodes,
        obs_to_aug_offsets: vec![],
        obs_to_aug_flat: vec![],
    };
    let mut scratch = FelsensteinScratch::new(fix.n_nodes, fix.a);
    let column_nodes: Vec<u32> = (0..fix.n_nodes as u32).collect();
    cols.iter()
        .map(|col| {
            let leaf_residues: Vec<(u32, u8)> =
                vec![(0, col[0]), (1, col[1]), (2, col[2])];
            column_log_prob(&params, &column_nodes, &leaf_residues, fix.root, &mut scratch)
        })
        .collect()
}

#[test]
fn felsenstein_wgpu_matches_cpu_f64_within_1e_3() {
    let host = match wgpu_host() {
        Some(h) => h,
        None => {
            eprintln!("No GPU adapter available; skipping wgpu Felsenstein parity test.");
            return;
        }
    };

    let fix = make_3leaf_jc();
    let cols = make_columns();
    let oracle = cpu_oracle(&fix, &cols);

    // Build GPU inputs.  Linear-space sub-matrices (exp of log entries).
    let a = fix.a;
    let r = fix.n_nodes;
    let c = cols.len();
    let mut sub_matrices: Vec<f32> = vec![0.0; r * a * a];
    for node in 0..r {
        for i in 0..a {
            for j in 0..a {
                sub_matrices[node * a * a + i * a + j] =
                    fix.log_branch_matrix_per_child[node][i * a + j].exp() as f32;
            }
        }
    }

    // Initial likelihood: leaves with observations get one-hot at obs;
    // everyone else (internals, root) gets all-ones.
    let mut init_likelihood: Vec<f32> = vec![1.0; r * c * a];
    for (col_idx, col) in cols.iter().enumerate() {
        for (leaf_idx, &obs) in col.iter().enumerate() {
            let leaf_node = leaf_idx as usize;
            let base = leaf_node * c * a + col_idx * a;
            for b in 0..a {
                init_likelihood[base + b] = 0.0;
            }
            init_likelihood[base + obs as usize] = 1.0;
        }
    }

    let log_pi_f32: Vec<f32> = fix.log_pi.iter().map(|&v| v as f32).collect();
    // Synthetic fixture: chain root is the same across all columns.
    let col_subtree_roots: Vec<u32> = vec![fix.root; c];

    let job = FelsensteinJob {
        alphabet_size: a as u32,
        n_nodes: r as u32,
        n_columns: c as u32,
        root: fix.root,
        col_subtree_roots: &col_subtree_roots,
        log_pi: &log_pi_f32,
        postorder: &fix.postorder,
        parent_of: &fix.parent_of,
        sub_matrix_per_child: &sub_matrices,
        init_likelihood: &init_likelihood,
    };

    let gpu_out = felsenstein_log_col_prob(host, &job).expect("dispatch ok");
    assert_eq!(gpu_out.len(), c, "expected {} columns, got {}", c, gpu_out.len());

    eprintln!("Column | CPU f64               | GPU f32               | diff");
    for i in 0..c {
        let diff = (gpu_out[i] as f64 - oracle[i]).abs();
        eprintln!("{:>6} | {:>22.15} | {:>22.15} | {:>10.2e}", i, oracle[i], gpu_out[i], diff);
        assert!(
            diff < 1e-3,
            "column {} differs: GPU {} vs CPU {} (diff {})",
            i, gpu_out[i], oracle[i], diff
        );
    }
}
