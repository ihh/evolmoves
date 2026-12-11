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

include!("shared/fixtures.rs");

fn bench(c: &mut Criterion) {
    let n = 100usize;

    // DNA-4 (small tree, A=4): the baseline chain.
    {
        let (q, pi) = jc_dna();
        let (d, q, pi) = balanced_history(4, 20, 4, q, pi);
        c.bench_function("engine_chain/dna4_len20_n100", |b| b.iter(|| black_box(run_chain(&d, &q, &pi, 4, 7, n))));
    }
    // DNA-8 (bigger tree ⇒ more Felsenstein peel + align/reattach work).
    {
        let (q, pi) = jc_dna();
        let (d, q, pi) = balanced_history(8, 30, 4, q, pi);
        c.bench_function("engine_chain/dna8_len30_n100", |b| b.iter(|| black_box(run_chain(&d, &q, &pi, 4, 12345, n))));
    }
    // Protein-6 (A=20 — the P2-dominant case; LG generator).
    {
        let (q, pi) = lg_protein();
        let (d, q, pi) = balanced_history(6, 20, 20, q, pi);
        c.bench_function("engine_chain/protein6_len20_n100", |b| b.iter(|| black_box(run_chain(&d, &q, &pi, 20, 321, n))));
    }
    // Protein-8 (A=20, bigger tree — the heaviest realistic macro-bench).
    {
        let (q, pi) = lg_protein();
        let (d, q, pi) = balanced_history(8, 24, 20, q, pi);
        c.bench_function("engine_chain/protein8_len24_n100", |b| b.iter(|| black_box(run_chain(&d, &q, &pi, 20, 909, n))));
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
        g.bench_function("protein8_len160_n40", |b| b.iter(|| black_box(run_chain(&d, &q, &pi, 20, 909, 40))));
        g.finish();
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
