//! Phase-2 engine-chain perf macro-bench (optimization-phase plan, infra-prereq #5).
//!
//! Measures `engine_move_chain` — the P2 "whole chain = one entry" hot path — under the REALISTIC
//! default CLI move mix (treeScale + branchSlide + alignBranch + alignNode + alignSubtree + reattachMtm
//! with likelihood-attach β=0.1).  This fires the Felsenstein peel + the align Forward + the carried-CLV
//! attach scorer — exactly the kernels INC-O2 (resident ReversibleExp, obs-table Rc, history-overlay) and
//! INC-O3 (single-numeric-space peel, gemm/rayon Felsenstein, incremental CLV) will speed up — so the
//! before/after here is the quantitative evidence those increments quote.
//!
//! Run CPU-ISOLATED (nothing else on the box — see [[timed-ab-needs-cpu-isolation]]):
//!   cargo bench --bench engine_chain -- --save-baseline p2-pre   # capture the pre-optimization baseline
//!   cargo bench --bench engine_chain -- --baseline p2-pre        # compare a later change to it
//! NOT a CI gate (shared-runner timing is too noisy for an absolute-threshold gate); it is the local
//! measurement tool.  Default-config (ExecMode::Audit) so the numbers reflect the bit-identical engine.

use criterion::{criterion_group, criterion_main, black_box, Criterion};
use evolmoves::engine::{engine_move_chain, HistoryData, PairwiseData, SubModel, ObsTable};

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
fn run_chain(d: &HistoryData, q: &[f64], pi: &[f64], a: u32, seed: u32, n: usize) {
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
    black_box(out.trace.len());
    black_box(out.final_rng_state.1);
}

fn bench(c: &mut Criterion) {
    let n = 100usize;

    // DNA-4 (small tree, A=4): the baseline chain.
    {
        let (q, pi) = jc_dna();
        let (d, q, pi) = balanced_history(4, 20, 4, q, pi);
        c.bench_function("engine_chain/dna4_len20_n100", |b| b.iter(|| run_chain(&d, &q, &pi, 4, 7, n)));
    }
    // DNA-8 (bigger tree ⇒ more Felsenstein peel + align/reattach work).
    {
        let (q, pi) = jc_dna();
        let (d, q, pi) = balanced_history(8, 30, 4, q, pi);
        c.bench_function("engine_chain/dna8_len30_n100", |b| b.iter(|| run_chain(&d, &q, &pi, 4, 12345, n)));
    }
    // Protein-6 (A=20 — the P2-dominant case; LG generator).
    {
        let (q, pi) = lg_protein();
        let (d, q, pi) = balanced_history(6, 20, 20, q, pi);
        c.bench_function("engine_chain/protein6_len20_n100", |b| b.iter(|| run_chain(&d, &q, &pi, 20, 321, n)));
    }
    // Protein-8 (A=20, bigger tree — the heaviest realistic macro-bench).
    {
        let (q, pi) = lg_protein();
        let (d, q, pi) = balanced_history(8, 24, 20, q, pi);
        c.bench_function("engine_chain/protein8_len24_n100", |b| b.iter(|| run_chain(&d, &q, &pi, 20, 909, n)));
    }
    // Protein-8 LARGE-L (L=160): the realistic protein regime (alignments are typically L=100-500).  Fewer
    // samples / chain-steps bound the wall-clock (per-iter cost is ~6-7× protein8_len24).  Added for the
    // history-overlay (INC-O2 item 10) A/B: it confirmed a per-candidate reattach History clone is bulk
    // memcpy (not a bottleneck even at this L), so the weight-path overlay measured perf-neutral and was not
    // shipped — see doc/findings/history-overlay-weight-path-neutral-2026-10-25.md.  Kept as a reusable
    // large-L macro-bench for future perf A/Bs.
    {
        let (q, pi) = lg_protein();
        let (d, q, pi) = balanced_history(8, 160, 20, q, pi);
        let mut g = c.benchmark_group("engine_chain_large");
        g.sample_size(20);
        g.bench_function("protein8_len160_n40", |b| b.iter(|| run_chain(&d, &q, &pi, 20, 909, 40)));
        g.finish();
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
