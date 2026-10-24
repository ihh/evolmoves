//! Three-way parity for the SMIDE Forward Pattern B wgpu dispatcher:
//! TS reference (f64) ↔ Rust f64 (`SmideForwardMatrix`) ↔ Rust+wgpu
//! (f32, Pattern B cooperative row-scan).
//!
//! TS↔Rust f64 is checked by `smide_parity.rs` at atol=1e-9; this test
//! checks Rust f64 ↔ wgpu f32 at atol=1e-3 per webgpu-port.md §4.
//!
//! Skips silently when `wgpu_host()` returns None.
//!
//! Feature-gated under `gpu`.

#![cfg(feature = "gpu")]

use evolmoves::kernels::envelope::FullEnvelope;
use evolmoves::kernels::hmm::LogProfile;
use evolmoves::numerics::math::NEG_INF;
use evolmoves::kernels::smide::SmideForwardMatrix;
use evolmoves::wgpu::smide::{smide_log_forward_internal, SmideJob};
use evolmoves::wgpu_host::wgpu_host;

/// Build a small 2D alignment fixture and run SMIDE Forward on both
/// the CPU f64 reference and the GPU f32 Pattern B dispatcher.  Assert
/// that the final-cell M/I/D values agree at atol=1e-3.
#[test]
fn smide_pattern_b_matches_cpu_f64_within_1e_3() {
    let host = match wgpu_host() {
        Some(h) => h,
        None => {
            eprintln!("No GPU adapter; skipping SMIDE Pattern B parity test.");
            return;
        }
    };

    // Toy fixture: alphabet size 2, Lx=3, Ly=2.
    let alphabet_size = 2;
    let lx = 3usize;
    let ly = 2usize;

    // SMIDE 5×5 log-transition: just give M/I/D self-loops and
    // S→M/I/D + M/I/D→E small values; everything else NEG_INF.
    let mut log_trans = [[NEG_INF; 5]; 5];
    log_trans[0][1] = (0.7_f64).ln(); // S → M
    log_trans[0][2] = (0.1_f64).ln(); // S → I
    log_trans[0][3] = (0.1_f64).ln(); // S → D
    log_trans[0][4] = (0.1_f64).ln(); // S → E
    log_trans[1][1] = (0.7_f64).ln(); // M → M
    log_trans[1][2] = (0.1_f64).ln(); // M → I
    log_trans[1][3] = (0.1_f64).ln(); // M → D
    log_trans[1][4] = (0.1_f64).ln(); // M → E
    log_trans[2][1] = (0.5_f64).ln(); // I → M
    log_trans[2][2] = (0.3_f64).ln(); // I → I
    log_trans[2][3] = (0.1_f64).ln(); // I → D
    log_trans[2][4] = (0.1_f64).ln(); // I → E
    log_trans[3][1] = (0.5_f64).ln(); // D → M
    log_trans[3][2] = (0.1_f64).ln(); // D → I
    log_trans[3][3] = (0.3_f64).ln(); // D → D
    log_trans[3][4] = (0.1_f64).ln(); // D → E

    // Emissions (linear-space): emit each symbol with prob 0.5
    // (uniform across alphabet).
    let log_sub: Vec<f64> = vec![(0.5_f64).ln(); alphabet_size * alphabet_size];
    let log_ins: Vec<f64> = vec![(0.5_f64).ln(); alphabet_size];
    let log_del: Vec<f64> = vec![(0.5_f64).ln(); alphabet_size];

    // x and y are concentrated PSWMs at specific symbols.
    let x: LogProfile = vec![
        vec![0.0, NEG_INF], // sym 0
        vec![NEG_INF, 0.0], // sym 1
        vec![0.0, NEG_INF], // sym 0
    ];
    let y: LogProfile = vec![
        vec![0.0, NEG_INF], // sym 0
        vec![NEG_INF, 0.0], // sym 1
    ];

    // CPU reference.
    let env = FullEnvelope::new(lx as u32, ly as u32, 5);
    let cpu_fwd = SmideForwardMatrix::new(
        log_trans,
        &log_sub,
        &log_ins,
        &log_del,
        &x,
        &y,
        &env,
        alphabet_size,
    );
    let cpu_log_z = cpu_fwd.get_log_forward();
    let cpu_m = cpu_fwd.get_log_f(lx, ly, 1);
    let cpu_i = cpu_fwd.get_log_f(lx, ly, 2);
    let cpu_d = cpu_fwd.get_log_f(lx, ly, 3);
    eprintln!("CPU: F[Lx,Ly,M/I/D] = ({}, {}, {}); total log Z = {}", cpu_m, cpu_i, cpu_d, cpu_log_z);

    // Build GPU inputs.  We need:
    //   - log_trans flat
    //   - log_match[i, j] = profile-level odds[E] match emission =
    //       lse_k(x_odds[i,k] + y[j,k]) - log_ex_d[i] - log_ey_i[j],
    //     where x_odds[i,k] = lse_b(x[i,b] + log_sub[b,k]) PREMULTIPLIES the
    //     ancestral PSWM by the substitution matrix.  This matches the fixed CPU
    //     SmideForwardMatrix; the per-residue E[odds] it replaced (logOdds =
    //     sub - del - ins, then summed over the profile) was wrong for soft
    //     Felsenstein profiles at non-uniform π.
    let log_trans_flat: Vec<f32> = (0..5)
        .flat_map(|i| (0..5).map(move |j| log_trans[i][j] as f32))
        .collect();

    let logaddexp = |a: f64, b: f64| -> f64 {
        if a <= NEG_INF {
            b
        } else if b <= NEG_INF {
            a
        } else {
            let m = a.max(b);
            m + ((a - m).exp() + (b - m).exp()).ln()
        }
    };
    // x_odds[i][k] = lse_b (x[i][b] + log_sub[b][k])  (premultiply by substitution matrix)
    let mut x_odds = vec![NEG_INF; lx * alphabet_size];
    for i in 0..lx {
        for k in 0..alphabet_size {
            let mut acc = NEG_INF;
            for b in 0..alphabet_size {
                acc = logaddexp(acc, x[i][b] + log_sub[b * alphabet_size + k]);
            }
            x_odds[i * alphabet_size + k] = acc;
        }
    }
    // Single-sequence backgrounds: log_ex_d[i] = lse_b (x[i][b] + log_del[b]),
    // log_ey_i[j] = lse_k (y[j][k] + log_ins[k]).
    let mut log_ex_d = vec![NEG_INF; lx];
    for i in 0..lx {
        let mut acc = NEG_INF;
        for b in 0..alphabet_size {
            acc = logaddexp(acc, x[i][b] + log_del[b]);
        }
        log_ex_d[i] = acc;
    }
    let mut log_ey_i = vec![NEG_INF; ly];
    for j in 0..ly {
        let mut acc = NEG_INF;
        for k in 0..alphabet_size {
            acc = logaddexp(acc, y[j][k] + log_ins[k]);
        }
        log_ey_i[j] = acc;
    }
    // log_match[i][j] = lse_k (x_odds[i][k] + y[j][k]) - log_ex_d[i] - log_ey_i[j]
    let mut log_match = vec![NEG_INF; lx * ly];
    for i in 0..lx {
        for j in 0..ly {
            let mut acc = NEG_INF;
            for k in 0..alphabet_size {
                acc = logaddexp(acc, x_odds[i * alphabet_size + k] + y[j][k]);
            }
            log_match[i * ly + j] = acc - log_ex_d[i] - log_ey_i[j];
        }
    }
    let log_match_f32: Vec<f32> = log_match.iter().map(|&v| v as f32).collect();

    let job = SmideJob {
        lx: lx as u32,
        ly: ly as u32,
        log_trans: &log_trans_flat,
        log_match: &log_match_f32,
    };
    let (gpu_m, gpu_i, gpu_d) = smide_log_forward_internal(host, &job).expect("dispatch ok");
    eprintln!("GPU: F[Lx,Ly,M/I/D] = ({}, {}, {})", gpu_m, gpu_i, gpu_d);

    let dm = (gpu_m as f64 - cpu_m).abs();
    let di = (gpu_i as f64 - cpu_i).abs();
    let dd = (gpu_d as f64 - cpu_d).abs();
    eprintln!("Diffs (GPU f32 vs CPU f64): M={:.2e}, I={:.2e}, D={:.2e}", dm, di, dd);
    assert!(dm < 1e-3, "M mismatch: GPU={} vs CPU={} (diff {})", gpu_m, cpu_m, dm);
    assert!(di < 1e-3, "I mismatch: GPU={} vs CPU={} (diff {})", gpu_i, cpu_i, di);
    assert!(dd < 1e-3, "D mismatch: GPU={} vs CPU={} (diff {})", gpu_d, cpu_d, dd);
}

// ----- empty-sequence parity tests -----
//
// These cases are subtle: the Pattern B kernel returns early at `i > LX`
// and gates Phase 1 (M, D) on `i > 0`, so the row-0 I scan runs even when
// the ancestor is empty.  Conversely, the descendant-only case must NOT
// run the I scan and must correctly fall through to the D cascade.
//
// The parity check compares the GPU dispatcher's final-cell M/I/D
// values against the f64 CPU reference; under WGSL Pattern B with
// `dispatch_workgroups(1, 1, 1)` per row, LY_PADDED is `next_pow2 ≥
// LY + 1` capped at 256.  For empty descendant (LY = 0), LY_PADDED = 1.

fn run_empty_case(lx: u32, ly: u32, expected_m: f64, expected_i: f64, expected_d: f64) {
    let host = match wgpu_host() {
        Some(h) => h,
        None => {
            eprintln!("No GPU adapter; skipping empty-case Lx={lx} Ly={ly}.");
            return;
        }
    };

    let alphabet_size = 2;
    let mut log_trans = [[NEG_INF; 5]; 5];
    log_trans[0][1] = (0.7_f64).ln(); // S → M
    log_trans[0][2] = (0.1_f64).ln(); // S → I
    log_trans[0][3] = (0.1_f64).ln(); // S → D
    log_trans[0][4] = (0.1_f64).ln(); // S → E
    log_trans[1][1] = (0.7_f64).ln();
    log_trans[1][2] = (0.1_f64).ln();
    log_trans[1][3] = (0.1_f64).ln();
    log_trans[1][4] = (0.1_f64).ln();
    log_trans[2][1] = (0.5_f64).ln();
    log_trans[2][2] = (0.3_f64).ln();
    log_trans[2][3] = (0.1_f64).ln();
    log_trans[2][4] = (0.1_f64).ln();
    log_trans[3][1] = (0.5_f64).ln();
    log_trans[3][2] = (0.1_f64).ln();
    log_trans[3][3] = (0.3_f64).ln();
    log_trans[3][4] = (0.1_f64).ln();

    // For the empty-sequence GPU dispatch, log_match has shape Lx × Ly;
    // when either is 0, the buffer is empty and the kernel never reads
    // it.  But wgpu rejects zero-sized buffers, so we always allocate
    // at least one f32 — the dispatcher uses `lx * ly` for the bounds
    // check (relaxed to `≥`), and the kernel's index calculation never
    // dereferences when the corresponding axis is 0.
    let log_match_size = ((lx as usize) * (ly as usize)).max(1);
    let log_match: Vec<f32> = vec![0.0; log_match_size];
    let log_trans_flat: Vec<f32> = (0..5)
        .flat_map(|i| (0..5).map(move |j| log_trans[i][j] as f32))
        .collect();

    let job = SmideJob {
        lx,
        ly,
        log_trans: &log_trans_flat,
        log_match: &log_match,
    };
    let (gpu_m, gpu_i, gpu_d) = smide_log_forward_internal(host, &job).expect("dispatch ok");
    eprintln!(
        "(Lx={lx}, Ly={ly}): GPU(M/I/D) = ({}, {}, {})",
        gpu_m, gpu_i, gpu_d
    );

    let dm = (gpu_m as f64 - expected_m).abs();
    let di = (gpu_i as f64 - expected_i).abs();
    let dd = (gpu_d as f64 - expected_d).abs();

    // Compare with reasonable handling of -∞.  WGSL's NEG_INF sentinel
    // is -3.4028235e38 (f32::MIN); treat any value below -1e30 as
    // logically -∞ for comparison.
    let near_neg_inf = |v: f64| -> bool { v < -1e30 };
    let approx = |g: f64, e: f64, d: f64| -> bool {
        if near_neg_inf(g) && near_neg_inf(e) {
            return true;
        }
        d < 1e-3
    };
    assert!(
        approx(gpu_m as f64, expected_m, dm),
        "M mismatch at (Lx={lx}, Ly={ly}): GPU={gpu_m} vs CPU={expected_m}"
    );
    assert!(
        approx(gpu_i as f64, expected_i, di),
        "I mismatch at (Lx={lx}, Ly={ly}): GPU={gpu_i} vs CPU={expected_i}"
    );
    assert!(
        approx(gpu_d as f64, expected_d, dd),
        "D mismatch at (Lx={lx}, Ly={ly}): GPU={gpu_d} vs CPU={expected_d}"
    );
}

/// Both empty: only path is S → E.  Internal F[0, 0, M/I/D] all -∞;
/// F[0, 0, E] = log_trans[S→E].  The dispatcher reads M/I/D at
/// (Lx, Ly), so all three should be -∞.
#[test]
fn empty_both_pattern_b_matches_cpu() {
    run_empty_case(0, 0, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
}

/// Empty descendant: path is S → D^Lx → E.  F[Lx, 0, D] = log_trans[S→D]
/// + (Lx-1)·log_trans[D→D]; M and I stay at -∞.
#[test]
fn empty_descendant_pattern_b_matches_cpu() {
    let log_s_to_d = (0.1_f64).ln();
    let log_d_to_d = (0.3_f64).ln();
    let lx = 3;
    let expected_d = log_s_to_d + (lx as f64 - 1.0) * log_d_to_d;
    run_empty_case(lx as u32, 0, f64::NEG_INFINITY, f64::NEG_INFINITY, expected_d);
}

/// Empty ancestor: path is S → I^Ly → E.  F[0, Ly, I] = log_trans[S→I]
/// + (Ly-1)·log_trans[I→I]; M and D stay at -∞.
#[test]
fn empty_ancestor_pattern_b_matches_cpu() {
    let log_s_to_i = (0.1_f64).ln();
    let log_i_to_i = (0.3_f64).ln();
    let ly = 2;
    let expected_i = log_s_to_i + (ly as f64 - 1.0) * log_i_to_i;
    run_empty_case(0, ly as u32, f64::NEG_INFINITY, expected_i, f64::NEG_INFINITY);
}
