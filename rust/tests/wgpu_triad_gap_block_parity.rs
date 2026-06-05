//! Three-way parity for the triad gap-block wgpu dispatcher.

#![cfg(feature = "gpu")]

use evolmoves::math::NEG_INF;
use evolmoves::triad_gap_block::{GapStateType, TriadGapBlockMatrix};
use evolmoves::wgpu::triad_gap_block::{state_type_code, triad_gap_block_log_dp, TriadGapBlockJob};
use evolmoves::wgpu_host::wgpu_host;

#[test]
fn gap_block_one_d_emitter_matches_cpu() {
    let host = match wgpu_host() {
        Some(h) => h,
        None => {
            eprintln!("No GPU adapter; skipping gap-block parity.");
            return;
        }
    };
    // 3-state gap HMM: S=0, D=1, E=2.  Same fixture as the CPU unit
    // test in `triad_gap_block.rs`.
    let n = 3usize;
    let s_state = 0usize;
    let d_state = 1usize;
    let e_state = 2usize;
    let mut log_t_f64 = vec![NEG_INF; n * n];
    log_t_f64[s_state * n + d_state] = (0.5_f64).ln();
    log_t_f64[d_state * n + e_state] = (0.25_f64).ln();
    // Add a small self-loop on D so multi-D blocks have a chance.
    log_t_f64[d_state * n + d_state] = (0.5_f64).ln();
    let types = vec![GapStateType::Start, GapStateType::D, GapStateType::End];
    let d_max = 3usize;
    let s_max = 0usize;
    let cpu = TriadGapBlockMatrix::new(&log_t_f64, &types, d_max, s_max);

    let log_t_f32: Vec<f32> = log_t_f64.iter().map(|&v| v as f32).collect();
    let state_codes: Vec<u32> = types.iter().map(|&t| state_type_code(t)).collect();
    let job = TriadGapBlockJob {
        d_max: d_max as u32,
        s_max: s_max as u32,
        log_t: &log_t_f32,
        state_type_codes: &state_codes,
    };
    let gpu = triad_gap_block_log_dp(host, &job).expect("dispatch ok");

    for d in 0..=d_max {
        let cpu_v = cpu.get_log_prob(d, 0);
        let gpu_v = gpu[d * (s_max + 1) * n + 0 * n + e_state] as f64;
        let diff = (cpu_v - gpu_v).abs();
        eprintln!("(d={}): cpu={:.10}, gpu={:.10}, diff={:.2e}", d, cpu_v, gpu_v, diff);
        // Both -inf is fine: skip diff check when both unreachable.
        if !cpu_v.is_finite() && !gpu_v.is_finite() {
            continue;
        }
        assert!(
            diff < 1e-3,
            "(d={}): cpu={} vs gpu={} (diff {})",
            d, cpu_v, gpu_v, diff
        );
    }
}

#[test]
fn gap_block_d_plus_i_emitters_match_cpu() {
    let host = match wgpu_host() {
        Some(h) => h,
        None => return,
    };
    // 4-state HMM: S=0, D=1, I=2, E=3.
    let n = 4usize;
    let s_state = 0usize;
    let d_state = 1usize;
    let i_state = 2usize;
    let e_state = 3usize;
    let mut log_t_f64 = vec![NEG_INF; n * n];
    log_t_f64[s_state * n + d_state] = (0.4_f64).ln();
    log_t_f64[s_state * n + i_state] = (0.3_f64).ln();
    log_t_f64[s_state * n + e_state] = (0.1_f64).ln();
    log_t_f64[d_state * n + d_state] = (0.3_f64).ln();
    log_t_f64[d_state * n + i_state] = (0.2_f64).ln();
    log_t_f64[d_state * n + e_state] = (0.2_f64).ln();
    log_t_f64[i_state * n + d_state] = (0.2_f64).ln();
    log_t_f64[i_state * n + i_state] = (0.3_f64).ln();
    log_t_f64[i_state * n + e_state] = (0.2_f64).ln();
    let types = vec![
        GapStateType::Start,
        GapStateType::D,
        GapStateType::I,
        GapStateType::End,
    ];
    let d_max = 3usize;
    let s_max = 3usize;
    let cpu = TriadGapBlockMatrix::new(&log_t_f64, &types, d_max, s_max);

    let log_t_f32: Vec<f32> = log_t_f64.iter().map(|&v| v as f32).collect();
    let state_codes: Vec<u32> = types.iter().map(|&t| state_type_code(t)).collect();
    let job = TriadGapBlockJob {
        d_max: d_max as u32,
        s_max: s_max as u32,
        log_t: &log_t_f32,
        state_type_codes: &state_codes,
    };
    let gpu = triad_gap_block_log_dp(host, &job).expect("dispatch ok");

    let mut max_diff = 0.0_f64;
    for d in 0..=d_max {
        for s in 0..=s_max {
            let cpu_v = cpu.get_log_prob(d, s);
            let gpu_v = gpu[(d * (s_max + 1) + s) * n + e_state] as f64;
            let diff = (cpu_v - gpu_v).abs();
            if cpu_v.is_finite() && gpu_v.is_finite() {
                if diff > max_diff {
                    max_diff = diff;
                }
            }
            eprintln!("(d={}, s={}): cpu={:.6}, gpu={:.6}, diff={:.2e}", d, s, cpu_v, gpu_v, diff);
        }
    }
    eprintln!("Max diff across all (d, s): {:.2e}", max_diff);
    assert!(max_diff < 1e-3, "max diff {:.2e} exceeds 1e-3", max_diff);
}
