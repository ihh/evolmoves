//! Regression test for the sparse-postorder bug fixed 2026-06-05:
//! `felsenstein_batch_columns_log_prob` was returning all-NaN when
//! `postorder.len() < n_nodes` (which happens when a History is
//! derived from a larger History via Split/Merge — node IDs get
//! sparse).  Bug surfaced as `makeTKFLogLikelihood returned NaN for
//! a history with 6 branches` in `mcmc.test.ts` after wiring WASM
//! as the default Felsenstein backend.
//!
//! This test feeds the exact inputs from the failing JS call (an
//! H_abcdefg-derived history: 7 tree nodes spread across [0, 10],
//! `n_nodes = 11`, `postorder.len() = 7`) and asserts the column log
//! prob matches the TS reference at 1e-9.

use evolmoves::kernels::felsenstein::{column_log_prob, FelsensteinParams, FelsensteinScratch};

#[test]
fn h_abcdefg_col0_does_not_return_nan() {
    let a = 4;
    let n_nodes = 11;

    let postorder: Vec<u32> = vec![5, 1, 0, 10, 9, 7, 6];

    let children_of: Vec<Vec<u32>> = vec![
        vec![],         // 0
        vec![],         // 1
        vec![],         // 2 (absent)
        vec![],         // 3 (absent)
        vec![],         // 4 (absent)
        vec![],         // 5
        vec![7],        // 6 (root)
        vec![5, 9],     // 7
        vec![],         // 8 (absent)
        vec![1, 10],    // 9
        vec![0],        // 10
    ];

    // Exact values from JS dump.
    let lbm_jc: Vec<f64> = vec![
        -0.2840353504635185, -2.4959272927088203, -2.49592729270882, -2.49592729270882,
        -2.4959272927088203, -0.28403535046351747, -2.4959272927088194, -2.4959272927088194,
        -2.49592729270882, -2.4959272927088194, -0.28403535046351736, -2.4959272927088194,
        -2.4959272927088203, -2.4959272927088194, -2.4959272927088194, -0.28403535046351835,
    ];
    let lbm_zero: Vec<f64> = vec![0.0; a * a];
    let log_branch_matrix_per_child: Vec<Vec<f64>> = vec![
        lbm_jc.clone(),    // 0
        lbm_jc.clone(),    // 1
        lbm_zero.clone(),  // 2 (absent)
        lbm_zero.clone(),  // 3 (absent)
        lbm_zero.clone(),  // 4 (absent)
        lbm_jc.clone(),    // 5
        lbm_zero.clone(),  // 6 (root)
        lbm_jc.clone(),    // 7
        lbm_zero.clone(),  // 8 (absent)
        lbm_jc.clone(),    // 9
        lbm_jc.clone(),    // 10
    ];

    let log_pi: Vec<f64> = vec![-1.3862943611198906; a];

    let params = FelsensteinParams {
        alphabet_size: a,
        block_size: a, // single-class fixture
        postorder,
        children_of,
        log_branch_matrix_per_child,
        log_pi,
        n_nodes,
        obs_to_aug_offsets: vec![],
        obs_to_aug_flat: vec![],
    };

    let column_nodes: Vec<u32> = vec![10, 9, 7, 6, 5, 1, 0];
    let leaf_residues: Vec<(u32, u8)> = vec![(6, 0), (5, 0), (1, 0), (0, 0)];
    let subtree_root: u32 = 6;

    let mut scratch = FelsensteinScratch::new(n_nodes, a);
    let result = column_log_prob(&params, &column_nodes, &leaf_residues, subtree_root, &mut scratch);

    eprintln!("Rust column 0 result: {}", result);
    eprintln!("Expected (TS reference): -3.0417630329571352");
    assert!(!result.is_nan(), "column_log_prob returned NaN");
    assert!(result.is_finite(), "column_log_prob returned non-finite");
    assert!((result - (-3.0417630329571352)).abs() < 1e-9,
            "got {result}, expected -3.04176...");
}
