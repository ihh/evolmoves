//! Rescaled probability-space band-compact (enveloped, analytic-delete) SMIDE
//! Forward — the fast Rust counterpart of the LOG-SPACE
//! [`crate::smide::SmideForwardBandCompact`], and the port of the validated
//! TypeScript reference `ts/smide-probspace-band.ts` (`smideProbspaceBandLogForward`).
//!
//! The log-space band-compact Forward spends ~3 `logSumExp(&[≤4])` per cell for
//! the M/I/D recurrence plus a per-cell `logSumExp` over the alphabet for the
//! match emission — the dominant cost of an enveloped alignment move.  This runs
//! the IDENTICAL recurrence (same band, same trailing-delete staircase, same
//! odds-ratio emission convention) in LINEAR probability space: the transition
//! matrix + emission tables are exponentiated ONCE (via [`probspace_band_prep`],
//! the block-packed prep shared with `crate::smide_probspace`), so the per-cell
//! work is pure mul-add — ZERO transcendentals in the DP hot loop — with a
//! per-ROW rescale (a running `log_scale` keyed by the outer descendant row `j`)
//! for numerical range.  The log is taken only at the end.  Matches
//! `SmideForwardBandCompact::get_log_forward()` (and, since they agree,
//! `SmideForwardMatrix::get_log_forward()`) to ~machine precision.
//!
//! Orientation matches the log-space band-compact: OUTER over descendant rows
//! `j`, INNER over the contiguous ancestor band `i ∈ [xbegin[j], xend[j])` — the
//! band bounds are read from the `CoordEnvelope` ONCE per row and used as LOOP
//! BOUNDS (NO per-cell `visits()`).  `D` recurs WITHIN a row (`D[i,j]<-(i-1,j)`),
//! while `M`/`I` read the previous row.  The trailing-delete staircase
//! (`i >= xend[j]`, up to `lx`) is the closed-form geometric D-continuation
//! `F(i,j,D) = seed · t_DD^{i-xend[j]}` — its scale is its row's scale.
//!
//! Staircase upper bound: the log-space `internal_f` returns the staircase D for
//! any `i <= lx` (its only guard is `i > lx`), so the effective `xreach` is
//! `lx + 1`; this port matches that (the `CoordEnvelope`'s `x_max` is not used as
//! a tighter reach — parity is against the log-space Rust kernel).
//!
//! HOT-LOOP: the DP allocates NOTHING per cell.  Two flat rolling row buffers
//! (`prev_band` / `cur_band`, each `(Lx+1)*3`, addressed by absolute `i`), the
//! prep tables, and the loop scalars are all pre-allocated up front; the inner
//! loop is mul-add + a running max only.

use crate::envelope::CoordEnvelope;
use crate::envelope::{STATE_D, STATE_E, STATE_I, STATE_M, STATE_S};
use crate::hmm::{LogProfile, LogTrans5};
use crate::math::{log_sum_exp, NEG_INF};

const S: usize = STATE_S as usize;
const M: usize = STATE_M as usize;
const I: usize = STATE_I as usize;
const D: usize = STATE_D as usize;
const E: usize = STATE_E as usize;

/// Exponentiated preprocessing shared with the log-space band-compact Forward —
/// identical math (log-space precompute), exp'd once for the linear-space DP.
/// Mirrors `crate::smide_probspace::probspace_prep` and the log-space
/// `SmideForwardBandCompact::new_blocky` precompute.
struct BandPrep {
    trans: [[f64; 5]; 5],
    /// `px_odds[i*A + k]` = exp(xOdds[i][k]); shape `lx × A`.
    px_odds: Vec<f64>,
    /// `py[j*A + k]` = exp(y[j][k]); shape `ly × A`.
    py: Vec<f64>,
    /// `exd[i]` = exp(log E_D(i)); length `lx`.
    exd: Vec<f64>,
    /// `eyi[j]` = exp(log E_I(j)); length `ly`.
    eyi: Vec<f64>,
    log_del_total: f64,
    log_ins_total: f64,
    alphabet_size: usize,
}

/// Build the exponentiated block-packed preprocessing (the log-space precompute,
/// then `exp`'d once).  Same inputs / layout as
/// `SmideForwardBandCompact::new_blocky`.
#[allow(clippy::too_many_arguments)]
fn probspace_band_prep(
    log_trans: &LogTrans5,
    log_sub: &[f64], // alphabet_size × block_size row-major (block-packed)
    log_ins: &[f64], // alphabet_size
    log_del: &[f64], // alphabet_size
    x_log_profile: &LogProfile,
    y_log_profile: &LogProfile,
    alphabet_size: usize,
    block_size: usize,
) -> BandPrep {
    let a = alphabet_size;
    let bs = block_size;
    let lx = x_log_profile.len();
    let ly = y_log_profile.len();
    assert_eq!(log_sub.len(), a * bs); // block-packed
    assert_eq!(log_ins.len(), a);
    assert_eq!(log_del.len(), a);

    let mut exd_buf = vec![0.0f64; a];
    let log_ex_d: Vec<f64> = x_log_profile
        .iter()
        .map(|xi| {
            for j in 0..a {
                exd_buf[j] = xi[j] + log_del[j];
            }
            log_sum_exp(&exd_buf)
        })
        .collect();
    let mut eyi_buf = vec![0.0f64; a];
    let log_ey_i: Vec<f64> = y_log_profile
        .iter()
        .map(|yi| {
            for j in 0..a {
                eyi_buf[j] = yi[j] + log_ins[j];
            }
            log_sum_exp(&eyi_buf)
        })
        .collect();
    let log_del_total: f64 = log_ex_d.iter().sum();
    let log_ins_total: f64 = log_ey_i.iter().sum();

    // xOdds[i][j] = log Σ_{κ in j's block} (x[i][κ] + log_sub[κ][j]) — block-packed.
    let mut log_x_odds = vec![NEG_INF; lx * a];
    let mut row = vec![NEG_INF; bs];
    for i in 0..lx {
        for j in 0..a {
            let c = j / bs;
            let bbase = c * bs * bs + (j - c * bs);
            let anc_off = c * bs;
            for kk in 0..bs {
                row[kk] = x_log_profile[i][anc_off + kk] + log_sub[bbase + kk * bs];
            }
            log_x_odds[i * a + j] = log_sum_exp(&row);
        }
    }

    let mut trans = [[0.0f64; 5]; 5];
    for s in 0..5 {
        for t in 0..5 {
            trans[s][t] = log_trans[s][t].exp();
        }
    }
    let px_odds: Vec<f64> = log_x_odds.iter().map(|v| v.exp()).collect();
    let mut py = vec![0.0f64; ly * a];
    for j in 0..ly {
        for k in 0..a {
            py[j * a + k] = y_log_profile[j][k].exp();
        }
    }
    let exd: Vec<f64> = log_ex_d.iter().map(|v| v.exp()).collect();
    let eyi: Vec<f64> = log_ey_i.iter().map(|v| v.exp()).collect();

    BandPrep {
        trans,
        px_odds,
        py,
        exd,
        eyi,
        log_del_total,
        log_ins_total,
        alphabet_size: a,
    }
}

/// Single-class convenience wrapper (block_size = alphabet_size).
#[allow(clippy::too_many_arguments)]
pub fn probspace_band_log_forward(
    log_trans: &LogTrans5,
    log_sub: &[f64],
    log_ins: &[f64],
    log_del: &[f64],
    x_log_profile: &LogProfile,
    y_log_profile: &LogProfile,
    coord: &CoordEnvelope,
    alphabet_size: usize,
) -> f64 {
    probspace_band_log_forward_blocky(
        log_trans,
        log_sub,
        log_ins,
        log_del,
        x_log_profile,
        y_log_profile,
        coord,
        alphabet_size,
        alphabet_size,
    )
}

/// Rescaled probability-space band-compact log-Forward — returns the same value
/// as `SmideForwardBandCompact::get_log_forward()` (block-packed / site-class
/// aware).  See the module note for the recurrence + rescale discipline.
#[allow(clippy::too_many_arguments)]
pub fn probspace_band_log_forward_blocky(
    log_trans: &LogTrans5,
    log_sub: &[f64],
    log_ins: &[f64],
    log_del: &[f64],
    x_log_profile: &LogProfile,
    y_log_profile: &LogProfile,
    coord: &CoordEnvelope,
    alphabet_size: usize,
    block_size: usize,
) -> f64 {
    let lx = x_log_profile.len();
    let ly = y_log_profile.len();
    let p = probspace_band_prep(
        log_trans,
        log_sub,
        log_ins,
        log_del,
        x_log_profile,
        y_log_profile,
        alphabet_size,
        block_size,
    );
    let a = p.alphabet_size;
    let trans = &p.trans;

    let xbegin = &coord.params_begin;
    let xend = &coord.params_end;
    assert_eq!(xbegin.len(), ly + 1);
    assert_eq!(xend.len(), ly + 1);

    // Local copies of the transitions (mul-add hot loop reads these).
    let (t_mm, t_im, t_dm) = (trans[M][M], trans[I][M], trans[D][M]);
    let (t_mi, t_ii, t_di) = (trans[M][I], trans[I][I], trans[D][I]);
    let (t_md, t_id, t_dd) = (trans[M][D], trans[I][D], trans[D][D]);
    let (t_sm, t_si, t_sd) = (trans[S][M], trans[S][I], trans[S][D]);
    let (t_me, t_ie, t_de, t_se) = (trans[M][E], trans[I][E], trans[D][E], trans[S][E]);

    // Two rolling row buffers, addressed by ABSOLUTE ancestor index i ∈ [0, lx]:
    // band[i*3 + s] = [pM, pI, pD] scaled by exp(row_scale).  Pre-allocated once;
    // cells outside a row's band stay 0.0 (the staircase D is handled analytically
    // via dseed + t_dd^k, NOT stored).
    let stride = (lx + 1) * 3;
    let mut prev_band = vec![0.0f64; stride];
    let mut cur_band = vec![0.0f64; stride];

    // Previous-row band window + staircase state (all @ prev_scale).
    let mut prev_xbegin = 0usize;
    let mut prev_xend = 0usize; // clamped exclusive band end
    let mut prev_dseed = 0.0f64; // pD at i = prev_xend, @ prev_scale (0 if none)
    let mut prev_scale = 0.0f64;

    // Result-cell (Lx,Ly) accumulator (final row frame).
    let mut end_m = 0.0f64;
    let mut end_i = 0.0f64;
    let mut end_d = 0.0f64;
    let mut final_row_scale = 0.0f64;

    for j in 0..=ly {
        let xb = xbegin[j] as usize;
        let xe = (xend[j] as usize).min(lx + 1); // clamp exclusive end to lx+1
        // Start terms are raw probs @ scale 0; bring into the incoming (prev) frame.
        let start_f = (-prev_scale).exp();
        let pyj = if j > 0 { (j - 1) * a } else { 0 };
        let eyi_j = if j > 0 { p.eyi[j - 1] } else { 1.0 };

        // Clear the band cells this row will (re)use; staircase reach means the
        // previous row can seed indices up to lx, so cur_band cells beyond xe are
        // read only through the analytic staircase, never from cur_band — but D's
        // in-band predecessor reads cur_band[i-1], so we must zero the band span.
        for i in xb..xe {
            let b = i * 3;
            cur_band[b] = 0.0;
            cur_band[b + 1] = 0.0;
            cur_band[b + 2] = 0.0;
        }

        let mut row_max = 0.0f64;
        for i in xb..xe {
            let base = i * 3;

            // --- Match: M[i][j] <- (i-1, j-1); odds-ratio emission ---
            let mut p_m = 0.0f64;
            if i > 0 && j > 0 {
                let ip = i - 1;
                // previous-row cell at absolute ip: band cell if in-band, else
                // staircase D (analytic), else 0.
                let (pm_prev, pi_prev, pd_prev) = prev_cell(
                    &prev_band, prev_xbegin, prev_xend, prev_dseed, t_dd, ip,
                );
                let mut s = if i == 1 && j == 1 { t_sm * start_f } else { 0.0 };
                s += pm_prev * t_mm + pi_prev * t_im + pd_prev * t_dm;
                if s != 0.0 {
                    let pxo = (i - 1) * a;
                    let mut emit = 0.0f64;
                    for k in 0..a {
                        emit += p.px_odds[pxo + k] * p.py[pyj + k];
                    }
                    let match_emit = emit / (p.exd[i - 1] * eyi_j);
                    p_m = s * match_emit;
                }
            }

            // --- Insert: I[i][j] <- (i, j-1) previous row, same i ---
            let mut p_i = 0.0f64;
            if j > 0 {
                let (pm_prev, pi_prev, pd_prev) =
                    prev_cell(&prev_band, prev_xbegin, prev_xend, prev_dseed, t_dd, i);
                let mut s = if i == 0 && j == 1 { t_si * start_f } else { 0.0 };
                s += pm_prev * t_mi + pi_prev * t_ii + pd_prev * t_di;
                p_i = s;
            }

            // Write M/I before D so the same-row D-recurrence reads the just-set cell.
            cur_band[base] = p_m;
            cur_band[base + 1] = p_i;

            // --- Delete: D[i][j] <- (i-1, j) SAME row ---
            let mut p_d = 0.0f64;
            if i > 0 {
                let ip = i - 1;
                let (pm_same, pi_same, pd_same) = if ip >= xb && ip < xe {
                    let b = ip * 3;
                    (cur_band[b], cur_band[b + 1], cur_band[b + 2])
                } else {
                    (0.0, 0.0, 0.0)
                };
                let mut s = if i == 1 && j == 0 { t_sd * start_f } else { 0.0 };
                s += pm_same * t_md + pi_same * t_id + pd_same * t_dd;
                p_d = s;
            }
            cur_band[base + 2] = p_d;

            if p_m > row_max {
                row_max = p_m;
            }
            if p_i > row_max {
                row_max = p_i;
            }
            if p_d > row_max {
                row_max = p_d;
            }
        }

        // This row's staircase seed = pD at i = xe, = Σ_s F(last band cell)·t[s][D].
        let mut cur_dseed = 0.0f64;
        if xe > xb {
            let last = (xe - 1) * 3;
            cur_dseed = cur_band[last] * t_md + cur_band[last + 1] * t_id + cur_band[last + 2] * t_dd;
            if cur_dseed > row_max {
                row_max = cur_dseed;
            }
        }

        // Rescale row j by its max; accumulate the log-scale.
        let mut row_scale = prev_scale;
        if row_max > 0.0 && row_max.is_finite() {
            let inv = 1.0 / row_max;
            for i in xb..xe {
                let b = i * 3;
                cur_band[b] *= inv;
                cur_band[b + 1] *= inv;
                cur_band[b + 2] *= inv;
            }
            cur_dseed *= inv;
            row_scale = prev_scale + row_max.ln();
        }

        if j == ly {
            // Read the result cell (Lx, Ly): band cell, staircase D, or 0.
            final_row_scale = row_scale;
            if lx >= xb && lx < xe {
                let b = lx * 3;
                end_m = cur_band[b];
                end_i = cur_band[b + 1];
                end_d = cur_band[b + 2];
            } else if lx >= xe {
                // staircase D (analytic); reach is lx+1 (matches log-space).
                end_m = 0.0;
                end_i = 0.0;
                end_d = cur_dseed * t_dd.powi((lx - xe) as i32);
            } else {
                end_m = 0.0;
                end_i = 0.0;
                end_d = 0.0;
            }
        }

        // Advance the rolling window.
        std::mem::swap(&mut prev_band, &mut cur_band);
        prev_xbegin = xb;
        prev_xend = xe;
        prev_dseed = cur_dseed;
        prev_scale = row_scale;
    }

    // Final E: log(Σ_s F[Lx][Ly][s]·t[s][E]) + finalRowScale (+ empty S->E).
    let mut e_sum = end_m * t_me + end_i * t_ie + end_d * t_de;
    let log_forward_internal: f64 = if lx == 0 && ly == 0 {
        e_sum += t_se;
        e_sum.ln() + final_row_scale
    } else if e_sum > 0.0 {
        e_sum.ln() + final_row_scale
    } else {
        NEG_INF
    };
    log_forward_internal + p.log_del_total + p.log_ins_total
}

/// Read a previous-row cell at absolute ancestor index `i` (@ prev frame): band
/// cell if in-band, staircase D (analytic geometric) if past the band, else 0.
/// Inlined, allocation-free; the staircase reach is `lx` (unbounded above the
/// band, matching the log-space `internal_f`).
#[inline]
fn prev_cell(
    prev_band: &[f64],
    prev_xbegin: usize,
    prev_xend: usize,
    prev_dseed: f64,
    t_dd: f64,
    i: usize,
) -> (f64, f64, f64) {
    if i >= prev_xbegin && i < prev_xend {
        let b = i * 3;
        (prev_band[b], prev_band[b + 1], prev_band[b + 2])
    } else if i >= prev_xend {
        // staircase D only (M/I are 0 past the band).
        (0.0, 0.0, prev_dseed * t_dd.powi((i - prev_xend) as i32))
    } else {
        (0.0, 0.0, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envelope::{make_alignment_banded_envelope, CoordEnvelope, FullEnvelope};
    use crate::smide::{SmideForwardBandCompact, SmideForwardMatrix};
    use std::time::Instant;

    struct Lcg(u64);
    impl Lcg {
        fn next_f64(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
        }
    }

    fn rand_trans(rng: &mut Lcg) -> LogTrans5 {
        let mut t = [[NEG_INF; 5]; 5];
        for &from in &[S, M, I, D] {
            let mut w = [0.0f64; 4];
            let mut sum = 0.0;
            for x in w.iter_mut() {
                *x = 0.1 + rng.next_f64();
                sum += *x;
            }
            let to = [M, I, D, E];
            for (k, &tt) in to.iter().enumerate() {
                t[from][tt] = (w[k] / sum).ln();
            }
        }
        t
    }

    fn rand_sub_ins_del(a: usize, rng: &mut Lcg) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut log_sub = vec![0.0; a * a];
        for i in 0..a {
            let mut w = vec![0.0f64; a];
            let mut sum = 0.0;
            for x in w.iter_mut() {
                *x = 0.05 + rng.next_f64();
                sum += *x;
            }
            for j in 0..a {
                log_sub[i * a + j] = (w[j] / sum).ln();
            }
        }
        let li = vec![(1.0 / a as f64).ln(); a];
        let ld = vec![(1.0 / a as f64).ln(); a];
        (log_sub, li, ld)
    }

    fn rand_profile(len: usize, a: usize, rng: &mut Lcg) -> LogProfile {
        (0..len)
            .map(|_| {
                let mut w = vec![0.0f64; a];
                let mut sum = 0.0;
                for x in w.iter_mut() {
                    *x = 0.01 + rng.next_f64();
                    sum += *x;
                }
                w.iter().map(|&v| (v / sum).ln()).collect()
            })
            .collect()
    }

    /// Build a diagonal-band CoordEnvelope of the given half-width around the
    /// main diagonal (genuinely banded when bw < max(lx,ly)).
    fn banded_env(lx: usize, ly: usize, bw: u32) -> CoordEnvelope {
        // main-diagonal guide pairs (min(lx,ly) of them).
        let n = lx.min(ly);
        let pair_xs: Vec<u32> = (0..n as u32).collect();
        let pair_ys: Vec<u32> = (0..n as u32).collect();
        make_alignment_banded_envelope(
            lx as u32, ly as u32, 5, STATE_D, &pair_xs, &pair_ys, bw,
        )
    }

    /// Full envelope expressed as a CoordEnvelope (xbegin=0, xend=lx+1).
    fn full_coord(lx: usize, ly: usize) -> CoordEnvelope {
        let xbegin = vec![0u32; ly + 1];
        let xend = vec![(lx + 1) as u32; ly + 1];
        CoordEnvelope::new(lx as u32, ly as u32, 5, STATE_D, xbegin, xend)
    }

    /// Parity of probspace-band vs (a) log-space band-compact, (b) full-matrix
    /// oracle, on one banded case.  Returns max |Δ| over both comparisons.
    fn parity_banded(a: usize, lx: usize, ly: usize, bw: u32, seed: u64) -> f64 {
        let mut rng = Lcg(seed);
        let trans = rand_trans(&mut rng);
        let (log_sub, log_ins, log_del) = rand_sub_ins_del(a, &mut rng);
        let x = rand_profile(lx, a, &mut rng);
        let y = rand_profile(ly, a, &mut rng);
        let coord = banded_env(lx, ly, bw);

        let bc = SmideForwardBandCompact::new(trans, &log_sub, &log_ins, &log_del, &x, &y, &coord, a);
        let log_bc = bc.get_log_forward();

        // Full-matrix oracle constrained to the same envelope.
        let oracle =
            SmideForwardMatrix::new(trans, &log_sub, &log_ins, &log_del, &x, &y, &coord, a);
        let log_full = oracle.get_log_forward();

        let ps = probspace_band_log_forward(
            &trans, &log_sub, &log_ins, &log_del, &x, &y, &coord, a,
        );

        assert!(log_bc.is_finite(), "log band-compact not finite (bw={bw}, {lx}x{ly})");
        let d_bc = (log_bc - ps).abs();
        assert!(
            d_bc < 1e-9,
            "probspace vs band-compact (a={a},{lx}x{ly},bw={bw}): bc={log_bc} ps={ps} d={d_bc}"
        );
        // The band-compact and full-matrix agree over the same envelope; confirm ps too.
        let d_full = (log_full - ps).abs();
        assert!(
            d_full < 1e-9,
            "probspace vs full-oracle (a={a},{lx}x{ly},bw={bw}): full={log_full} ps={ps} d={d_full}"
        );
        d_bc.max(d_full)
    }

    #[test]
    fn probspace_band_matches_logspace_dna() {
        let a = 4;
        let mut md = 0.0f64;
        // several band widths + rectangular Lx≠Ly, up to L~159.
        for (idx, &(lx, ly, bw)) in [
            (10usize, 10usize, 2u32),
            (40, 40, 4),
            (40, 40, 12),
            (159, 159, 8),
            (159, 159, 24),
            (159, 100, 16),
            (60, 159, 10),
        ]
        .iter()
        .enumerate()
        {
            md = md.max(parity_banded(a, lx, ly, bw, 0x1234_0000 + idx as u64));
        }
        println!("SMIDE band DNA (A=4) max|Δ| (vs band-compact & full): {md:.3e}");
    }

    #[test]
    fn probspace_band_matches_logspace_protein() {
        let a = 20;
        let mut md = 0.0f64;
        for (idx, &(lx, ly, bw)) in [
            (12usize, 12usize, 3u32),
            (40, 40, 6),
            (159, 159, 10),
            (159, 159, 30),
            (159, 80, 20),
            (80, 159, 12),
        ]
        .iter()
        .enumerate()
        {
            md = md.max(parity_banded(a, lx, ly, bw, 0xABCD_0000 + idx as u64));
        }
        println!("SMIDE band protein (A=20) max|Δ| (vs band-compact & full): {md:.3e}");
    }

    #[test]
    fn probspace_band_full_envelope_matches() {
        // A full CoordEnvelope (no real banding) must still match both kernels.
        let a = 20;
        let mut rng = Lcg(0x0FED_1234);
        for &(lx, ly) in &[(3usize, 3usize), (40, 40), (159, 40), (40, 159)] {
            let trans = rand_trans(&mut rng);
            let (log_sub, log_ins, log_del) = rand_sub_ins_del(a, &mut rng);
            let x = rand_profile(lx, a, &mut rng);
            let y = rand_profile(ly, a, &mut rng);
            let coord = full_coord(lx, ly);
            let env = FullEnvelope::new(lx as u32, ly as u32, 5);
            let oracle =
                SmideForwardMatrix::new(trans, &log_sub, &log_ins, &log_del, &x, &y, &env, a);
            let log_ref = oracle.get_log_forward();
            let ps = probspace_band_log_forward(
                &trans, &log_sub, &log_ins, &log_del, &x, &y, &coord, a,
            );
            let d = (log_ref - ps).abs();
            assert!(d < 1e-9, "full-coord ({lx}x{ly}): ref={log_ref} ps={ps} d={d}");
        }
    }

    #[test]
    fn probspace_band_empty_corners() {
        let a = 4;
        let mut rng = Lcg(0x5151_5151);
        for &(lx, ly) in &[(0usize, 0usize), (5, 0), (0, 4)] {
            let trans = rand_trans(&mut rng);
            let (log_sub, log_ins, log_del) = rand_sub_ins_del(a, &mut rng);
            let x = rand_profile(lx, a, &mut rng);
            let y = rand_profile(ly, a, &mut rng);
            let coord = full_coord(lx, ly);
            let env = FullEnvelope::new(lx as u32, ly as u32, 5);
            let log_ref = SmideForwardMatrix::new(trans, &log_sub, &log_ins, &log_del, &x, &y, &env, a)
                .get_log_forward();
            let ps = probspace_band_log_forward(
                &trans, &log_sub, &log_ins, &log_del, &x, &y, &coord, a,
            );
            if log_ref.is_finite() {
                let d = (log_ref - ps).abs();
                assert!(d < 1e-9, "corner ({lx}x{ly}): ref={log_ref} ps={ps} d={d}");
            } else {
                assert!(!ps.is_finite(), "finiteness mismatch ({lx}x{ly})");
            }
        }
    }

    /// Micro-benchmark: probspace-band vs log-space band-compact ns/call at
    /// L=159 protein, banded.  Printed with `cargo test -- --nocapture`.
    #[test]
    fn probspace_band_speedup_l159_protein() {
        let a = 20;
        let (lx, ly, bw) = (159usize, 159usize, 24u32);
        let mut rng = Lcg(0xF00D_9999);
        let trans = rand_trans(&mut rng);
        let (log_sub, log_ins, log_del) = rand_sub_ins_del(a, &mut rng);
        let x = rand_profile(lx, a, &mut rng);
        let y = rand_profile(ly, a, &mut rng);
        let coord = banded_env(lx, ly, bw);

        let log_ref =
            SmideForwardBandCompact::new(trans, &log_sub, &log_ins, &log_del, &x, &y, &coord, a)
                .get_log_forward();
        let ps = probspace_band_log_forward(
            &trans, &log_sub, &log_ins, &log_del, &x, &y, &coord, a,
        );
        assert!((log_ref - ps).abs() < 1e-9);

        let reps = 200u32;
        let mut acc = 0.0f64;
        let t0 = Instant::now();
        for _ in 0..reps {
            acc += SmideForwardBandCompact::new(
                trans, &log_sub, &log_ins, &log_del, &x, &y, &coord, a,
            )
            .get_log_forward();
        }
        let log_ns = t0.elapsed().as_nanos() as f64 / reps as f64;

        let t1 = Instant::now();
        for _ in 0..reps {
            acc += probspace_band_log_forward(
                &trans, &log_sub, &log_ins, &log_del, &x, &y, &coord, a,
            );
        }
        let ps_ns = t1.elapsed().as_nanos() as f64 / reps as f64;

        std::hint::black_box(acc);
        println!(
            "L=159 protein banded (bw={bw}): log-space band-compact={log_ns:.0} ns/call  \
             probspace-band={ps_ns:.0} ns/call ({:.2}×)",
            log_ns / ps_ns
        );
    }
}
