//! Parity for the log-semiring matrix prefix-scan dispatcher.

#![cfg(feature = "gpu")]

use evolmoves::math::{log_sum_exp, NEG_INF};
use evolmoves::wgpu::triad_prefix_scan::matrix_prefix_scan_log;
use evolmoves::wgpu_host::wgpu_host;

/// CPU reference: cumulative log-semiring matrix products.
fn cpu_prefix_log(mats: &[f64], l: usize, s: usize) -> Vec<f64> {
    let ss = s * s;
    let mut out = vec![NEG_INF; l * ss];
    out[..ss].copy_from_slice(&mats[..ss]);
    let mut acc_buf = vec![NEG_INF; s];
    for p in 1..l {
        let left_base = (p - 1) * ss;
        let right_base = p * ss;
        let dst_base = p * ss;
        for i in 0..s {
            for k in 0..s {
                for j in 0..s {
                    acc_buf[j] = out[left_base + i * s + j] + mats[right_base + j * s + k];
                }
                out[dst_base + i * s + k] = log_sum_exp(&acc_buf);
            }
        }
    }
    out
}

#[test]
fn prefix_scan_small_matrices_match_cpu() {
    let host = match wgpu_host() {
        Some(h) => h,
        None => return,
    };

    // 6 matrices of size 4×4, all the same; cumulative product should
    // equal M^p at position p.
    let l = 6usize;
    let s = 4u32;
    let ss = (s as usize) * (s as usize);
    let mut m = vec![0.0_f64; ss];
    // Diagonal-ish in linear space: P_stay = 0.7, P_change = 0.1 each.
    for i in 0..s as usize {
        for k in 0..s as usize {
            m[i * s as usize + k] = if i == k { (0.7_f64).ln() } else { (0.1_f64).ln() };
        }
    }
    let mut mats_f64 = Vec::with_capacity(l * ss);
    for _ in 0..l {
        mats_f64.extend_from_slice(&m);
    }
    let cpu = cpu_prefix_log(&mats_f64, l, s as usize);

    let mats_f32: Vec<f32> = mats_f64.iter().map(|&v| v as f32).collect();
    let gpu = matrix_prefix_scan_log(host, &mats_f32, l as u32, s).expect("dispatch ok");

    let mut max_diff: f64 = 0.0;
    for idx in 0..(l * ss) {
        let cv = cpu[idx];
        let gv = gpu[idx] as f64;
        let d = (cv - gv).abs();
        if d > max_diff { max_diff = d; }
    }
    eprintln!("Prefix-scan max |diff| over {} entries: {:.2e}", l * ss, max_diff);
    assert!(max_diff < 1e-3, "max diff {:.2e} exceeds 1e-3", max_diff);
}

#[test]
fn prefix_scan_varying_matrices_match_cpu() {
    let host = match wgpu_host() {
        Some(h) => h,
        None => return,
    };
    let l = 8usize;
    let s = 5u32;
    let ss = (s as usize) * (s as usize);

    // Deterministic per-position matrices: M_p[i][k] = log((i+1)*(k+1)/(p+1) + 0.01)
    let mut mats_f64 = vec![0.0_f64; l * ss];
    for p in 0..l {
        for i in 0..s as usize {
            for k in 0..s as usize {
                let v = ((i as f64 + 1.0) * (k as f64 + 1.0) / (p as f64 + 1.0) + 0.01).ln();
                mats_f64[p * ss + i * s as usize + k] = v;
            }
        }
    }
    let cpu = cpu_prefix_log(&mats_f64, l, s as usize);
    let mats_f32: Vec<f32> = mats_f64.iter().map(|&v| v as f32).collect();
    let gpu = matrix_prefix_scan_log(host, &mats_f32, l as u32, s).expect("dispatch ok");

    let mut max_diff: f64 = 0.0;
    for idx in 0..(l * ss) {
        let cv = cpu[idx];
        let gv = gpu[idx] as f64;
        let d = (cv - gv).abs();
        if d > max_diff { max_diff = d; }
    }
    eprintln!("Prefix-scan varying max |diff| over {} entries: {:.2e}", l * ss, max_diff);
    assert!(max_diff < 1e-3, "max diff {:.2e} exceeds 1e-3", max_diff);
}
