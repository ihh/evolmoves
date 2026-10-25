//! Standalone callgrind/wall-clock profiling target for the PROTEIN-8 engine chain.
//! Mirrors `benches/engine_chain.rs::run_chain` EXACTLY (same default CLI move mix, same fixture
//! builders) but as a plain `main()` so `valgrind --tool=callgrind` can attribute cycles/instructions
//! per engine function without criterion's harness in the picture.
//!
//! Env knobs (all optional):
//!   EVM_LEAVES  (default 8)     number of leaves
//!   EVM_LEN     (default 160)   per-sequence length (L=160 = the realistic protein regime)
//!   EVM_ITERS   (default 50)    chain steps
//!   EVM_SEED    (default 909)
//!   EVM_ALPHA   (default protein) "dna" selects the JC4 generator instead of LG protein
//!
//! Build: cargo build --release --example engine_chain_profile
//! Wall-clock: ./target/release/examples/engine_chain_profile
//! Callgrind:  valgrind --tool=callgrind --cache-sim=yes --branch-sim=yes \
//!               ./target/release/examples/engine_chain_profile

use evolmoves::engine::{engine_move_chain, HistoryData, PairwiseData, SubModel, ObsTable};
use std::time::Instant;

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

fn lg_protein() -> (Vec<f64>, Vec<f64>) {
    let (q, pi) = evolmoves::models::protein_matrices::built_in_matrix("lg").expect("built-in LG matrix");
    (q, pi)
}

fn ungapped(len: usize) -> Vec<[usize; 2]> {
    (0..len).map(|i| [i, i]).collect()
}

fn balanced_history(n_leaves: u32, len: usize, a: u32, q: Vec<f64>, pi: Vec<f64>) -> (HistoryData, Vec<f64>, Vec<f64>) {
    let mut next_id = n_leaves;
    let mut frontier: Vec<u32> = (0..n_leaves).collect();
    let mut edges: Vec<[u32; 2]> = Vec::new();
    let mut branch_length: Vec<(u32, u32, f64)> = Vec::new();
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
        if i < frontier.len() { nxt.push(frontier[i]); }
        frontier = nxt;
    }
    let total_nodes = next_id;
    let seq_len: Vec<(u32, usize)> = (0..total_nodes).map(|n| (n, len)).collect();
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

#[allow(clippy::too_many_arguments)]
fn run_chain(d: &HistoryData, q: &[f64], pi: &[f64], seed: u32, n: usize) -> usize {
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
    out.trace.len()
}

fn getenv_usize(k: &str, dflt: usize) -> usize {
    std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(dflt)
}

fn main() {
    // EVM_FAST=1 ⇒ Throughput (--fast) tier: the reassociated/SIMD hot kernels (up-down sweep, peel,
    // INC-O2f Forward emission dot).  Unset ⇒ Audit (bit-identical) default.
    if std::env::var("EVM_FAST").is_ok() {
        evolmoves::numerics::exec_mode::set_mode(evolmoves::numerics::exec_mode::ExecMode::Throughput);
    }
    let leaves = getenv_usize("EVM_LEAVES", 8) as u32;
    let len = getenv_usize("EVM_LEN", 160);
    let iters = getenv_usize("EVM_ITERS", 50);
    let seed = getenv_usize("EVM_SEED", 909) as u32;
    let is_dna = std::env::var("EVM_ALPHA").map(|s| s == "dna").unwrap_or(false);

    let (a, qg, pig) = if is_dna {
        let (q, pi) = jc_dna();
        (4u32, q, pi)
    } else {
        let (q, pi) = lg_protein();
        (20u32, q, pi)
    };
    let (d, q, pi) = balanced_history(leaves, len, a, qg, pig);

    eprintln!(
        "engine_chain_profile: leaves={leaves} len={len} iters={iters} seed={seed} alpha={}",
        if is_dna { "dna4" } else { "protein20" }
    );
    let t0 = Instant::now();
    let tl = run_chain(&d, &q, &pi, seed, iters);
    let dt = t0.elapsed();
    eprintln!(
        "trace_len={tl}  wall={:.3}s  per_iter={:.3}ms",
        dt.as_secs_f64(),
        dt.as_secs_f64() * 1000.0 / iters as f64
    );
}
