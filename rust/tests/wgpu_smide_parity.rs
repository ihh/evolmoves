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

use evolmoves::envelope::FullEnvelope;
use evolmoves::hmm::LogProfile;
use evolmoves::math::NEG_INF;
use evolmoves::smide::SmideForwardMatrix;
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
    //   - log_match[i, j] = log Σ_k x_odds[i, k] + y[j, k]
    //     where x_odds[i, k] = log Σ_b x[i][b] · sub[b][k] / (del[b] · ins[k]).
    let log_trans_flat: Vec<f32> = (0..5)
        .flat_map(|i| (0..5).map(move |j| log_trans[i][j] as f32))
        .collect();

    // logOdds[b][k] = log_sub[b][k] - log_del[b] - log_ins[k]
    let mut log_odds = vec![0.0_f64; alphabet_size * alphabet_size];
    for b in 0..alphabet_size {
        for k in 0..alphabet_size {
            log_odds[b * alphabet_size + k] =
                log_sub[b * alphabet_size + k] - log_del[b] - log_ins[k];
        }
    }
    // xOdds[i][k] = logaddexp_b (x[i][b] + log_odds[b][k])
    let mut x_odds = vec![NEG_INF; lx * alphabet_size];
    for i in 0..lx {
        for k in 0..alphabet_size {
            let mut acc = NEG_INF;
            for b in 0..alphabet_size {
                let v = x[i][b] + log_odds[b * alphabet_size + k];
                acc = if acc <= NEG_INF { v } else if v <= NEG_INF { acc } else {
                    let m = acc.max(v);
                    m + ((acc - m).exp() + (v - m).exp()).ln()
                };
            }
            x_odds[i * alphabet_size + k] = acc;
        }
    }
    // log_match[i][j] = logaddexp_k (x_odds[i][k] + y[j][k])
    let mut log_match = vec![NEG_INF; lx * ly];
    for i in 0..lx {
        for j in 0..ly {
            let mut acc = NEG_INF;
            for k in 0..alphabet_size {
                let v = x_odds[i * alphabet_size + k] + y[j][k];
                acc = if acc <= NEG_INF { v } else if v <= NEG_INF { acc } else {
                    let m = acc.max(v);
                    m + ((acc - m).exp() + (v - m).exp()).ln()
                };
            }
            log_match[i * ly + j] = acc;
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
