//! SMIDE 5-state Pair-HMM Forward DP, mirroring `ts/smide.ts`.
//!
//! Implements the **odds-ratio emission convention** documented at
//! length in `ts/smide.ts:300-360`.  Briefly: every Pair-HMM path
//! emits every position of both sequences exactly once, so the
//! per-path emission product factorises as
//!
//!   pathEmitProb(π) = (Π_x e_D(x)) · (Π_y e_I(y))
//!                     · Π_{match cells (i,j) ∈ π} (e_M(x_i, y_j) /
//!                                                   (e_D(x_i) · e_I(y_j)))
//!
//! The first two factors are path-independent constants
//! (`log_del_total + log_ins_total`); the per-match factor is the
//! **odds-ratio** `e_M / (e_D · e_I)`.  Consequence: insert and delete
//! cells have NO per-cell emission inside the Forward recursion;
//! match cells use the odds-ratio.  The total
//! `getLogForward() = internalLogForward + logDelTotal + logInsTotal`.
//!
//! Bit-for-bit parity with TS at f64 precision is required.

use crate::envelope::{CoordEnvelope, Envelope, STATE_D, STATE_E, STATE_I, STATE_M, STATE_S};
use crate::hmm::{LogProfile, LogTrans5};
use crate::math::{log_add_exp, log_sum_exp, NEG_INF};

/// Forward matrix + the log-Z total.  Holds enough state for both
/// `get_log_forward()` and stochastic traceback.
///
/// The matrix is stored as a flat row-major buffer of shape
/// `(Lx+1) × (Ly+1) × 3`, with the trailing axis holding the three
/// emitting states `M, I, D` (index 0 = M, 1 = I, 2 = D).
pub struct SmideForwardMatrix {
    pub lx: usize,
    pub ly: usize,
    pub alphabet_size: usize,
    /// 3D log-Forward matrix; index = `i * (Ly+1) * 3 + j * 3 + (state - 1)`.
    pub log_f: Vec<f64>,
    /// "Internal" log-forward total (no `logDel/InsTotal` baked in).
    pub log_forward_internal: f64,
    pub log_del_total: f64,
    pub log_ins_total: f64,
    /// Per-x-position odds-ratio emission cache; shape `Lx × A`.
    pub x_odds: Vec<f64>,
    /// y log-profile; shape `Ly × A`.  Retained for traceback.
    pub y_log_profile: Vec<f64>,
    /// SMIDE log-transition matrix.
    pub log_trans: LogTrans5,
}

impl SmideForwardMatrix {
    /// Build a `SmideForwardMatrix` for the given log-form Pair-HMM
    /// transitions + emissions + envelope.  Matches
    /// `ts/smide.ts:573-661` line-for-line.
    /// Single-class convenience wrapper (block_size = alphabet_size).
    pub fn new<E: Envelope>(
        log_trans: LogTrans5,
        log_sub: &[f64],
        log_ins: &[f64],
        log_del: &[f64],
        x_log_profile: &LogProfile,
        y_log_profile: &LogProfile,
        envelope: &E,
        alphabet_size: usize,
    ) -> Self {
        Self::new_blocky(
            log_trans, log_sub, log_ins, log_del, x_log_profile, y_log_profile,
            envelope, alphabet_size, alphabet_size,
        )
    }

    /// Site-class-mixture-aware Forward.  The M-emission `log_sub` is
    /// block-diagonal over `alphabet_size / block_size` classes (cross-block =
    /// −∞), so the xOdds premultiply is confined to each symbol's block —
    /// O(C·A²) instead of O((C·A)²), bit-identical (the skipped terms are −∞).
    /// `block_size == alphabet_size` ⇒ single class ⇒ the dense full sum.
    pub fn new_blocky<E: Envelope>(
        log_trans: LogTrans5,
        log_sub: &[f64], // alphabet_size × alphabet_size row-major (block-diagonal)
        log_ins: &[f64], // alphabet_size
        log_del: &[f64], // alphabet_size
        x_log_profile: &LogProfile,
        y_log_profile: &LogProfile,
        envelope: &E,
        alphabet_size: usize,
        block_size: usize,
    ) -> Self {
        let lx = x_log_profile.len();
        let ly = y_log_profile.len();
        assert_eq!(log_sub.len(), alphabet_size * block_size); // block-packed: numBlocks·bs²
        assert_eq!(log_ins.len(), alphabet_size);
        assert_eq!(log_del.len(), alphabet_size);
        for prof in x_log_profile {
            assert_eq!(prof.len(), alphabet_size);
        }
        for prof in y_log_profile {
            assert_eq!(prof.len(), alphabet_size);
        }

        // Profile-level odds: premultiply ancestral PSWM by the substitution matrix
        // (xOdds below) and subtract per-cell E_D(i)/E_I(j) backgrounds in logMatch.
        // NOT a per-residue odds e_M/(e_D·e_I), which is only exact for one-hot
        // profiles or uniform pi.  Per-position single-sequence backgrounds:
        let log_ex_d: Vec<f64> = x_log_profile.iter().map(|xi| {
            let mut buf = vec![0.0; alphabet_size];
            for j in 0..alphabet_size { buf[j] = xi[j] + log_del[j]; }
            log_sum_exp(&buf)
        }).collect();
        let log_ey_i: Vec<f64> = y_log_profile.iter().map(|yi| {
            let mut buf = vec![0.0; alphabet_size];
            for j in 0..alphabet_size { buf[j] = yi[j] + log_ins[j]; }
            log_sum_exp(&buf)
        }).collect();
        let log_del_total: f64 = log_ex_d.iter().sum();
        let log_ins_total: f64 = log_ey_i.iter().sum();

        // xOdds[i][j] = log Σ_{κ in j's block} (x[i][κ] + logSub[κ][j]).  Confined
        // to j's class block (cross-block logSub = −∞) — O(C·A²), bit-identical.
        let mut x_odds = vec![NEG_INF; lx * alphabet_size];
        let mut row = vec![NEG_INF; block_size];
        for i in 0..lx {
            for j in 0..alphabet_size {
                let c = j / block_size;
                let bbase = c * block_size * block_size + (j - c * block_size); // block-packed offset for child j
                let anc_off = c * block_size;
                for kk in 0..block_size {
                    row[kk] = x_log_profile[i][anc_off + kk] + log_sub[bbase + kk * block_size];
                }
                x_odds[i * alphabet_size + j] = log_sum_exp(&row);
            }
        }

        // Initialize Forward.  Indexed (i, j, state-1) with state ∈ {M=1, I=2, D=3}.
        let nrow_w = (ly + 1) * 3;
        let mut log_f = vec![NEG_INF; (lx + 1) * nrow_w];

        // Flatten y log profile.
        let mut y_log_profile_flat = vec![0.0; ly * alphabet_size];
        for i in 0..ly {
            for j in 0..alphabet_size {
                y_log_profile_flat[i * alphabet_size + j] = y_log_profile[i][j];
            }
        }

        let idx = |i: usize, j: usize, state_minus_one: usize| -> usize {
            i * nrow_w + j * 3 + state_minus_one
        };

        for i in 0..=lx {
            for j in 0..=ly {
                // Match
                if i > 0 && j > 0 && envelope.visits(i as u32, j as u32, STATE_M) {
                    // logMatch = log Σ_k (xOdds[i-1][k] + y[j-1][k])
                    let mut buf = vec![0.0; alphabet_size];
                    for k in 0..alphabet_size {
                        buf[k] = x_odds[(i - 1) * alphabet_size + k]
                            + y_log_profile_flat[(j - 1) * alphabet_size + k];
                    }
                    let log_match = log_sum_exp(&buf) - log_ex_d[i - 1] - log_ey_i[j - 1];

                    let log_prev_start = if i == 1 && j == 1 {
                        log_trans[STATE_S as usize][STATE_M as usize]
                    } else {
                        NEG_INF
                    };
                    let log_prev_m =
                        log_f[idx(i - 1, j - 1, 0)] + log_trans[STATE_M as usize][STATE_M as usize];
                    let log_prev_i =
                        log_f[idx(i - 1, j - 1, 1)] + log_trans[STATE_I as usize][STATE_M as usize];
                    let log_prev_d =
                        log_f[idx(i - 1, j - 1, 2)] + log_trans[STATE_D as usize][STATE_M as usize];
                    log_f[idx(i, j, 0)] =
                        log_sum_exp(&[log_prev_start, log_prev_m, log_prev_i, log_prev_d])
                            + log_match;
                }

                // Insert
                if j > 0 && envelope.visits(i as u32, j as u32, STATE_I) {
                    let log_prev_start = if i == 0 && j == 1 {
                        log_trans[STATE_S as usize][STATE_I as usize]
                    } else {
                        NEG_INF
                    };
                    let log_prev_m =
                        log_f[idx(i, j - 1, 0)] + log_trans[STATE_M as usize][STATE_I as usize];
                    let log_prev_i =
                        log_f[idx(i, j - 1, 1)] + log_trans[STATE_I as usize][STATE_I as usize];
                    let log_prev_d =
                        log_f[idx(i, j - 1, 2)] + log_trans[STATE_D as usize][STATE_I as usize];
                    log_f[idx(i, j, 1)] =
                        log_sum_exp(&[log_prev_start, log_prev_m, log_prev_i, log_prev_d]);
                }

                // Delete
                if i > 0 && envelope.visits(i as u32, j as u32, STATE_D) {
                    let log_prev_start = if i == 1 && j == 0 {
                        log_trans[STATE_S as usize][STATE_D as usize]
                    } else {
                        NEG_INF
                    };
                    let log_prev_m =
                        log_f[idx(i - 1, j, 0)] + log_trans[STATE_M as usize][STATE_D as usize];
                    let log_prev_i =
                        log_f[idx(i - 1, j, 1)] + log_trans[STATE_I as usize][STATE_D as usize];
                    let log_prev_d =
                        log_f[idx(i - 1, j, 2)] + log_trans[STATE_D as usize][STATE_D as usize];
                    log_f[idx(i, j, 2)] =
                        log_sum_exp(&[log_prev_start, log_prev_m, log_prev_i, log_prev_d]);
                }
            }
        }

        // Final E state at (Lx, Ly): logsumexp over M/I/D + their →E transitions,
        // plus an empty-empty S→E shortcut when both sequences are length 0.
        let mut e_terms = Vec::with_capacity(4);
        for (state_minus_one, state) in [(0usize, STATE_M), (1usize, STATE_I), (2usize, STATE_D)] {
            let v =
                log_f[idx(lx, ly, state_minus_one)] + log_trans[state as usize][STATE_E as usize];
            e_terms.push(v);
        }
        if lx == 0 && ly == 0 {
            e_terms.push(log_trans[STATE_S as usize][STATE_E as usize]);
        }
        let log_forward_internal = log_sum_exp(&e_terms);

        Self {
            lx,
            ly,
            alphabet_size,
            log_f,
            log_forward_internal,
            log_del_total,
            log_ins_total,
            x_odds,
            y_log_profile: y_log_profile_flat,
            log_trans,
        }
    }

    /// Total log-Forward likelihood: `internal + logDelTotal + logInsTotal`.
    #[inline]
    pub fn get_log_forward(&self) -> f64 {
        self.log_forward_internal + self.log_del_total + self.log_ins_total
    }

    /// Log forward at `(i, j, state)` — bridge to `getLogF` in TS.
    pub fn get_log_f(&self, i: usize, j: usize, state: u8) -> f64 {
        if i > self.lx || j > self.ly {
            return NEG_INF;
        }
        match state {
            s if s == STATE_S => {
                if i == 0 && j == 0 {
                    0.0
                } else {
                    NEG_INF
                }
            }
            s if s == STATE_M => self.log_f[i * (self.ly + 1) * 3 + j * 3 + 0],
            s if s == STATE_I => self.log_f[i * (self.ly + 1) * 3 + j * 3 + 1],
            s if s == STATE_D => self.log_f[i * (self.ly + 1) * 3 + j * 3 + 2],
            s if s == STATE_E => {
                if i == self.lx && j == self.ly {
                    self.log_forward_internal
                } else {
                    NEG_INF
                }
            }
            _ => NEG_INF,
        }
    }
}

// ============================================================
// Band-compact, analytic-delete Forward (mirrors
// `ts/smide.ts:SmideForwardBandCompact`).  The OPTIMIZED form of the envelope
// Forward: materializes only the coordinate band `[xbegin(y), xend(y))` per
// descendant row; the trailing-delete staircase (`i >= xend(y)`, LaTeX line
// 1292) is computed as a closed-form geometric D-continuation
// `F(i,y,D) = F(xend(y), y, D) · t_DD^{i-xend(y)}`, seeded by the last band
// cell, and fed into the next row's overhang `[xend(y), xend(y+1))`.  Computes
// the IDENTICAL F(i,j,k) / ForwardLikelihood as `SmideForwardMatrix` — an
// implementation optimization, not a spec change (LaTeX line 1498 invites it).
//
// Orientation: outer over descendant rows `j`, inner over ancestor band `i`
// (transposed from `SmideForwardMatrix`), because `D` recurs WITHIN a row
// (`D[i,j] <- (i-1,j)`) while `M`/`I` read the previous row.  Requires a
// `CoordEnvelope` (banded/full); for path/local envelopes use
// `SmideForwardMatrix`.
// ============================================================

/// Band-compact analytic-delete Forward.  See module-level note above.
pub struct SmideForwardBandCompact {
    pub lx: usize,
    pub ly: usize,
    log_trans: LogTrans5,
    log_del_total: f64,
    log_ins_total: f64,
    xbegin: Vec<u32>,
    xend: Vec<u32>,
    /// band[j] is a flat `width_j * 3` buffer, `[M,I,D]` per cell at
    /// `i - xbegin[j]`.  The staircase is never stored.
    band: Vec<Vec<f64>>,
    /// log_dseed[j] = log F(xend[j], j, D), the first staircase cell of row j.
    log_dseed: Vec<f64>,
    log_forward_internal: f64,
}

impl SmideForwardBandCompact {
    /// `F(i,j,state-1)` for a completed (or previous) row: band cell from
    /// storage, staircase `D` from the closed form, else `-inf`.
    #[inline]
    fn internal_f(
        band: &[Vec<f64>],
        xbegin: &[u32],
        xend: &[u32],
        log_dseed: &[f64],
        log_trans: &LogTrans5,
        lx: usize,
        ly: usize,
        i: usize,
        j: usize,
        sm1: usize,
    ) -> f64 {
        if j > ly || i > lx {
            return NEG_INF;
        }
        let xb = xbegin[j] as usize;
        let xe = xend[j] as usize;
        if i >= xb && i < xe {
            let pos = (i - xb) * 3 + sm1;
            let rowj = &band[j];
            if pos < rowj.len() {
                return rowj[pos];
            }
            return NEG_INF;
        }
        if i >= xe && sm1 == 2 {
            let seed = log_dseed[j];
            if seed == NEG_INF {
                return NEG_INF;
            }
            return seed + ((i - xe) as f64) * log_trans[STATE_D as usize][STATE_D as usize];
        }
        NEG_INF
    }

    /// Single-class convenience wrapper (block_size = alphabet_size).
    pub fn new(
        log_trans: LogTrans5,
        log_sub: &[f64],
        log_ins: &[f64],
        log_del: &[f64],
        x_log_profile: &LogProfile,
        y_log_profile: &LogProfile,
        coord: &CoordEnvelope,
        alphabet_size: usize,
    ) -> Self {
        Self::new_blocky(
            log_trans, log_sub, log_ins, log_del, x_log_profile, y_log_profile,
            coord, alphabet_size, alphabet_size,
        )
    }

    /// Site-class-mixture-aware band-compact Forward: xOdds confined to each
    /// symbol's class block (cross-block log_sub = −∞) — O(C·A²), bit-identical.
    /// See {@link SmideForwardMatrix::new_blocky}.
    #[allow(clippy::too_many_arguments)]
    pub fn new_blocky(
        log_trans: LogTrans5,
        log_sub: &[f64],
        log_ins: &[f64],
        log_del: &[f64],
        x_log_profile: &LogProfile,
        y_log_profile: &LogProfile,
        coord: &CoordEnvelope,
        alphabet_size: usize,
        block_size: usize,
    ) -> Self {
        let lx = x_log_profile.len();
        let ly = y_log_profile.len();
        assert_eq!(log_sub.len(), alphabet_size * block_size); // block-packed: numBlocks·bs²
        assert_eq!(log_ins.len(), alphabet_size);
        assert_eq!(log_del.len(), alphabet_size);

        // Profile-level odds (identical to SmideForwardMatrix): premultiply ancestral
        // PSWM by the substitution matrix; subtract per-cell E_D/E_I in logMatch.
        let log_ex_d: Vec<f64> = x_log_profile.iter().map(|xi| {
            let mut buf = vec![0.0; alphabet_size];
            for j in 0..alphabet_size { buf[j] = xi[j] + log_del[j]; }
            log_sum_exp(&buf)
        }).collect();
        let log_ey_i: Vec<f64> = y_log_profile.iter().map(|yi| {
            let mut buf = vec![0.0; alphabet_size];
            for j in 0..alphabet_size { buf[j] = yi[j] + log_ins[j]; }
            log_sum_exp(&buf)
        }).collect();
        let log_del_total: f64 = log_ex_d.iter().sum();
        let log_ins_total: f64 = log_ey_i.iter().sum();
        let mut x_odds = vec![NEG_INF; lx * alphabet_size];
        {
            let mut row = vec![NEG_INF; block_size];
            for i in 0..lx {
                for j in 0..alphabet_size {
                    let c = j / block_size;
                    let bbase = c * block_size * block_size + (j - c * block_size); // block-packed offset
                    let anc_off = c * block_size;
                    for kk in 0..block_size {
                        row[kk] = x_log_profile[i][anc_off + kk] + log_sub[bbase + kk * block_size];
                    }
                    x_odds[i * alphabet_size + j] = log_sum_exp(&row);
                }
            }
        }
        let mut y_flat = vec![0.0; ly * alphabet_size];
        for i in 0..ly {
            for j in 0..alphabet_size {
                y_flat[i * alphabet_size + j] = y_log_profile[i][j];
            }
        }

        let xbegin = coord.params_begin.clone();
        let xend = coord.params_end.clone();
        assert_eq!(xbegin.len(), ly + 1);
        assert_eq!(xend.len(), ly + 1);

        let s = STATE_S as usize;
        let m = STATE_M as usize;
        let ins = STATE_I as usize;
        let d = STATE_D as usize;
        let e = STATE_E as usize;
        let t = log_trans;

        let mut band: Vec<Vec<f64>> = vec![Vec::new(); ly + 1];
        let mut log_dseed = vec![NEG_INF; ly + 1];

        for j in 0..=ly {
            let xb = xbegin[j] as usize;
            let xe = xend[j] as usize;
            let xe_clamped = xe.min(lx + 1);
            let width = if xe_clamped > xb { xe_clamped - xb } else { 0 };
            let mut rowv = vec![NEG_INF; width * 3];
            let mut i = xb;
            while i < xe && i <= lx {
                let w = i - xb;
                // M[i][j] <- (i-1, j-1) (previous row), + odds-ratio match emission.
                let mut log_m = NEG_INF;
                if i > 0 && j > 0 {
                    let mut terms: Vec<f64> = Vec::with_capacity(4);
                    if i == 1 && j == 1 {
                        terms.push(t[s][m]);
                    }
                    terms.push(Self::internal_f(&band, &xbegin, &xend, &log_dseed, &t, lx, ly, i - 1, j - 1, 0) + t[m][m]);
                    terms.push(Self::internal_f(&band, &xbegin, &xend, &log_dseed, &t, lx, ly, i - 1, j - 1, 1) + t[ins][m]);
                    terms.push(Self::internal_f(&band, &xbegin, &xend, &log_dseed, &t, lx, ly, i - 1, j - 1, 2) + t[d][m]);
                    let mut buf = vec![0.0; alphabet_size];
                    for k in 0..alphabet_size {
                        buf[k] = x_odds[(i - 1) * alphabet_size + k] + y_flat[(j - 1) * alphabet_size + k];
                    }
                    log_m = log_sum_exp(&terms) + log_sum_exp(&buf) - log_ex_d[i - 1] - log_ey_i[j - 1];
                }
                // I[i][j] <- (i, j-1) (previous row).
                let mut log_i = NEG_INF;
                if j > 0 {
                    let mut terms: Vec<f64> = Vec::with_capacity(4);
                    if i == 0 && j == 1 {
                        terms.push(t[s][ins]);
                    }
                    terms.push(Self::internal_f(&band, &xbegin, &xend, &log_dseed, &t, lx, ly, i, j - 1, 0) + t[m][ins]);
                    terms.push(Self::internal_f(&band, &xbegin, &xend, &log_dseed, &t, lx, ly, i, j - 1, 1) + t[ins][ins]);
                    terms.push(Self::internal_f(&band, &xbegin, &xend, &log_dseed, &t, lx, ly, i, j - 1, 2) + t[d][ins]);
                    log_i = log_sum_exp(&terms);
                }
                // D[i][j] <- (i-1, j) (SAME row, just-filled previous cell w-1).
                let (pm, pi, pd) = if i > xb {
                    let base = (i - 1 - xb) * 3;
                    (rowv[base], rowv[base + 1], rowv[base + 2])
                } else {
                    (NEG_INF, NEG_INF, NEG_INF)
                };
                let mut log_d = NEG_INF;
                if i > 0 {
                    let mut terms: Vec<f64> = Vec::with_capacity(4);
                    if i == 1 && j == 0 {
                        terms.push(t[s][d]);
                    }
                    terms.push(pm + t[m][d]);
                    terms.push(pi + t[ins][d]);
                    terms.push(pd + t[d][d]);
                    log_d = log_sum_exp(&terms);
                }
                rowv[w * 3] = log_m;
                rowv[w * 3 + 1] = log_i;
                rowv[w * 3 + 2] = log_d;
                i += 1;
            }
            band[j] = rowv;
            // Seed this row's staircase from its last band cell (xend[j]-1).
            if xe_clamped > xb {
                let last_w = xe_clamped - 1 - xb;
                let base = last_w * 3;
                let rowj = &band[j];
                log_dseed[j] = log_sum_exp(&[
                    rowj[base] + t[m][d],
                    rowj[base + 1] + t[ins][d],
                    rowj[base + 2] + t[d][d],
                ]);
            }
        }

        let mut e_terms = vec![
            Self::internal_f(&band, &xbegin, &xend, &log_dseed, &t, lx, ly, lx, ly, 0) + t[m][e],
            Self::internal_f(&band, &xbegin, &xend, &log_dseed, &t, lx, ly, lx, ly, 1) + t[ins][e],
            Self::internal_f(&band, &xbegin, &xend, &log_dseed, &t, lx, ly, lx, ly, 2) + t[d][e],
        ];
        if lx == 0 && ly == 0 {
            e_terms.push(t[s][e]);
        }
        let log_forward_internal = log_sum_exp(&e_terms);

        Self {
            lx,
            ly,
            log_trans,
            log_del_total,
            log_ins_total,
            xbegin,
            xend,
            band,
            log_dseed,
            log_forward_internal,
        }
    }

    #[inline]
    pub fn get_log_forward(&self) -> f64 {
        self.log_forward_internal + self.log_del_total + self.log_ins_total
    }

    pub fn get_log_f(&self, i: usize, j: usize, state: u8) -> f64 {
        if i > self.lx || j > self.ly {
            return NEG_INF;
        }
        match state {
            s if s == STATE_S => {
                if i == 0 && j == 0 {
                    0.0
                } else {
                    NEG_INF
                }
            }
            s if s == STATE_E => {
                if i == self.lx && j == self.ly {
                    self.log_forward_internal
                } else {
                    NEG_INF
                }
            }
            s if s == STATE_M => Self::internal_f(&self.band, &self.xbegin, &self.xend, &self.log_dseed, &self.log_trans, self.lx, self.ly, i, j, 0),
            s if s == STATE_I => Self::internal_f(&self.band, &self.xbegin, &self.xend, &self.log_dseed, &self.log_trans, self.lx, self.ly, i, j, 1),
            s if s == STATE_D => Self::internal_f(&self.band, &self.xbegin, &self.xend, &self.log_dseed, &self.log_trans, self.lx, self.ly, i, j, 2),
            _ => NEG_INF,
        }
    }
}

// ============================================================
// Linear-space stochastic Forward sampling (LaTeX §3.5.5), mirroring
// `ts/smide.ts: smideForwardTracebackLinearSpace` (#170/#171).
//
// Exact posterior path samples — same conditional distribution as a full-
// matrix stochastic traceback — in O(SMIDE·min(Lx,Ly)) rolling-strip memory
// + O(budget) base-case memory, via Hirschberg-style M/D row-cut divide and
// conquer.  The recursion only ever cuts by row; the spec's "cut the longer
// axis" is obtained by orienting the longer sequence onto the row axis once
// at the top (transpose), so the row-cut strips roll over the shorter axis.
//
// Array layout for a cell's emitting states is `[M, I, D]` = state-1 indexed
// (M=index 0, I=1, D=2), matching the full `SmideForwardMatrix::log_f`.
// ============================================================

const TB_M: usize = 0; // STATE_M - 1
const TB_I: usize = 1; // STATE_I - 1
const TB_D: usize = 2; // STATE_D - 1

/// Envelope adapter implementing `visits^T(i,j,s) = visits(j,i,π(s))` with π
/// swapping I↔D (S/M/E fixed).  Pairs with the transposed HMM so the row-cut
/// recursion realises the longer-axis cut without a separate column-strip DP.
struct TransposedEnvelope<'a> {
    inner: &'a dyn Envelope,
}
impl<'a> Envelope for TransposedEnvelope<'a> {
    #[inline]
    fn visits(&self, i: u32, j: u32, state: u8) -> bool {
        let s = match state {
            STATE_I => STATE_D,
            STATE_D => STATE_I,
            other => other,
        };
        self.inner.visits(j, i, s)
    }
    #[inline]
    fn lx(&self) -> u32 {
        self.inner.ly()
    }
    #[inline]
    fn ly(&self) -> u32 {
        self.inner.lx()
    }
}

/// Precompute shared by all strip/subrect DPs — the odds-convention emission
/// (`lm`) and the log-transition matrix.  No logDel/InsTotal: the traceback
/// works entirely in the internal odds domain, where those path-independent
/// factors cancel out of the conditional path probability.
struct SmideLinSpaceCtx<'a> {
    lx: usize,
    ly: usize,
    alphabet_size: usize,
    log_trans: LogTrans5,
    x_odds: Vec<f64>,        // lx × A row-major: ancestral PSWM × substitution matrix
    y_log_profile: Vec<f64>, // ly × A row-major
    log_ex_d: Vec<f64>,      // lx: per-position log E_D(i)
    log_ey_i: Vec<f64>,      // ly: per-position log E_I(j)
    env: &'a dyn Envelope,
}

impl<'a> SmideLinSpaceCtx<'a> {
    fn new(
        log_trans: LogTrans5,
        log_sub: &[f64],
        log_ins: &[f64],
        log_del: &[f64],
        x_log_profile: &LogProfile,
        y_log_profile: &LogProfile,
        envelope: &'a dyn Envelope,
        alphabet_size: usize,
    ) -> Self {
        let a = alphabet_size;
        let lx = x_log_profile.len();
        let ly = y_log_profile.len();
        let log_ex_d: Vec<f64> = x_log_profile.iter().map(|xi| {
            let mut buf = vec![0.0; a];
            for j in 0..a { buf[j] = xi[j] + log_del[j]; }
            log_sum_exp(&buf)
        }).collect();
        let log_ey_i: Vec<f64> = y_log_profile.iter().map(|yi| {
            let mut buf = vec![0.0; a];
            for j in 0..a { buf[j] = yi[j] + log_ins[j]; }
            log_sum_exp(&buf)
        }).collect();
        // xOdds[i][k] = log Σ_κ (x[i][κ] + logSub[κ][k]); per-cell E_D/E_I subtracted in lm().
        let mut x_odds = vec![NEG_INF; lx * a];
        let mut row = vec![NEG_INF; a];
        for i in 0..lx {
            for j in 0..a {
                for k in 0..a {
                    row[k] = x_log_profile[i][k] + log_sub[k * a + j];
                }
                x_odds[i * a + j] = log_sum_exp(&row);
            }
        }
        let mut y_flat = vec![0.0; ly * a];
        for i in 0..ly {
            for j in 0..a {
                y_flat[i * a + j] = y_log_profile[i][j];
            }
        }
        Self {
            lx,
            ly,
            alphabet_size: a,
            log_trans,
            x_odds,
            y_log_profile: y_flat,
            log_ex_d,
            log_ey_i,
            env: envelope,
        }
    }

    /// Profile-level odds match emission of an M step landing at (i+1, j+1).
    #[inline]
    fn lm(&self, i: usize, j: usize) -> f64 {
        let a = self.alphabet_size;
        let mut buf = vec![0.0; a];
        for k in 0..a {
            buf[k] = self.x_odds[i * a + k] + self.y_log_profile[j * a + k];
        }
        log_sum_exp(&buf) - self.log_ex_d[i] - self.log_ey_i[j]
    }
}

/// Full Forward DP over the subrectangle `[i0,i1]×[j0,j1]`, seeded so the path
/// is in state `s0` at `(i0,j0)` (`s0 ∈ {S,M,D}`; S only at the global origin).
/// Returns `F[i-i0][j-j0] = [M,I,D]`.  Used by the base case.
fn forward_subrect(
    c: &SmideLinSpaceCtx,
    i0: usize,
    j0: usize,
    s0: u8,
    i1: usize,
    j1: usize,
) -> Vec<Vec<[f64; 3]>> {
    let lt = &c.log_trans;
    let rows = i1 - i0 + 1;
    let cols = j1 - j0 + 1;
    let mut f = vec![vec![[NEG_INF; 3]; cols]; rows];
    let (s, m, ii, d) = (
        STATE_S as usize,
        STATE_M as usize,
        STATE_I as usize,
        STATE_D as usize,
    );
    for i in i0..=i1 {
        for j in j0..=j1 {
            let ri = i - i0;
            let rj = j - j0;
            if i > i0 && j > j0 && c.env.visits(i as u32, j as u32, STATE_M) {
                let ps = if s0 == STATE_S && i == i0 + 1 && j == j0 + 1 {
                    lt[s][m]
                } else {
                    NEG_INF
                };
                f[ri][rj][TB_M] = log_sum_exp(&[
                    ps,
                    f[ri - 1][rj - 1][TB_M] + lt[m][m],
                    f[ri - 1][rj - 1][TB_I] + lt[ii][m],
                    f[ri - 1][rj - 1][TB_D] + lt[d][m],
                ]) + c.lm(i - 1, j - 1);
            }
            if i > i0 && c.env.visits(i as u32, j as u32, STATE_D) {
                let ps = if s0 == STATE_S && i == i0 + 1 && j == j0 {
                    lt[s][d]
                } else {
                    NEG_INF
                };
                f[ri][rj][TB_D] = log_sum_exp(&[
                    ps,
                    f[ri - 1][rj][TB_M] + lt[m][d],
                    f[ri - 1][rj][TB_I] + lt[ii][d],
                    f[ri - 1][rj][TB_D] + lt[d][d],
                ]);
            }
            if j > j0 && c.env.visits(i as u32, j as u32, STATE_I) {
                let ps = if s0 == STATE_S && i == i0 && j == j0 + 1 {
                    lt[s][ii]
                } else {
                    NEG_INF
                };
                f[ri][rj][TB_I] = log_sum_exp(&[
                    ps,
                    f[ri][rj - 1][TB_M] + lt[m][ii],
                    f[ri][rj - 1][TB_I] + lt[ii][ii],
                    f[ri][rj - 1][TB_D] + lt[d][ii],
                ]);
            }
            if i == i0 && j == j0 && s0 != STATE_S {
                let si = (s0 - 1) as usize;
                f[ri][rj][si] = log_add_exp(f[ri][rj][si], 0.0); // seed mass
            }
        }
    }
    f
}

/// Forward strip: same recurrence, rolling two rows, returning only row `icut`
/// as `[j-j0] = [M,I,D]`.  O(SMIDE·(j1-j0+1)) memory.
fn forward_strip_last_row(
    c: &SmideLinSpaceCtx,
    i0: usize,
    j0: usize,
    s0: u8,
    icut: usize,
    j1: usize,
) -> Vec<[f64; 3]> {
    let lt = &c.log_trans;
    let cn = j1 - j0 + 1;
    let mut prev = vec![[NEG_INF; 3]; cn];
    let mut cur = vec![[NEG_INF; 3]; cn];
    let (s, m, ii, d) = (
        STATE_S as usize,
        STATE_M as usize,
        STATE_I as usize,
        STATE_D as usize,
    );
    for i in i0..=icut {
        for cell in cur.iter_mut() {
            *cell = [NEG_INF; 3];
        }
        for j in j0..=j1 {
            let rj = j - j0;
            if i > i0 && j > j0 && c.env.visits(i as u32, j as u32, STATE_M) {
                let ps = if s0 == STATE_S && i == i0 + 1 && j == j0 + 1 {
                    lt[s][m]
                } else {
                    NEG_INF
                };
                cur[rj][TB_M] = log_sum_exp(&[
                    ps,
                    prev[rj - 1][TB_M] + lt[m][m],
                    prev[rj - 1][TB_I] + lt[ii][m],
                    prev[rj - 1][TB_D] + lt[d][m],
                ]) + c.lm(i - 1, j - 1);
            }
            if i > i0 && c.env.visits(i as u32, j as u32, STATE_D) {
                let ps = if s0 == STATE_S && i == i0 + 1 && j == j0 {
                    lt[s][d]
                } else {
                    NEG_INF
                };
                cur[rj][TB_D] = log_sum_exp(&[
                    ps,
                    prev[rj][TB_M] + lt[m][d],
                    prev[rj][TB_I] + lt[ii][d],
                    prev[rj][TB_D] + lt[d][d],
                ]);
            }
            if j > j0 && c.env.visits(i as u32, j as u32, STATE_I) {
                let ps = if s0 == STATE_S && i == i0 && j == j0 + 1 {
                    lt[s][ii]
                } else {
                    NEG_INF
                };
                cur[rj][TB_I] = log_sum_exp(&[
                    ps,
                    cur[rj - 1][TB_M] + lt[m][ii],
                    cur[rj - 1][TB_I] + lt[ii][ii],
                    cur[rj - 1][TB_D] + lt[d][ii],
                ]);
            }
            if i == i0 && j == j0 && s0 != STATE_S {
                let si = (s0 - 1) as usize;
                cur[rj][si] = log_add_exp(cur[rj][si], 0.0);
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev // row icut (after the final swap)
}

/// Reverse strip: backward mass over `[icut,i1]×[j0,j1]`, ending at `s1` at
/// `(i1,j1)` (`s1 ∈ {M,D,E}`; E only at the global end).  Returns row `icut`.
fn reverse_strip_last_row(
    c: &SmideLinSpaceCtx,
    icut: usize,
    j0: usize,
    i1: usize,
    j1: usize,
    s1: u8,
) -> Vec<[f64; 3]> {
    let lt = &c.log_trans;
    let cn = j1 - j0 + 1;
    let mut next = vec![[NEG_INF; 3]; cn];
    let mut cur = vec![[NEG_INF; 3]; cn];
    let calc = |i: usize, j: usize, s: u8, cur: &[[f64; 3]], next: &[[f64; 3]]| -> f64 {
        let rj = j - j0;
        let su = s as usize;
        let mut terms: Vec<f64> = Vec::with_capacity(5);
        if i == i1 && j == j1 && s == s1 {
            terms.push(0.0);
        }
        if s1 == STATE_E && i == c.lx && j == c.ly {
            terms.push(lt[su][STATE_E as usize]);
        }
        if i < i1 && j < j1 && c.env.visits((i + 1) as u32, (j + 1) as u32, STATE_M) {
            terms.push(lt[su][STATE_M as usize] + c.lm(i, j) + next[rj + 1][TB_M]);
        }
        if j < j1 && c.env.visits(i as u32, (j + 1) as u32, STATE_I) {
            terms.push(lt[su][STATE_I as usize] + cur[rj + 1][TB_I]);
        }
        if i < i1 && c.env.visits((i + 1) as u32, j as u32, STATE_D) {
            terms.push(lt[su][STATE_D as usize] + next[rj][TB_D]);
        }
        log_sum_exp(&terms)
    };
    for i in (icut..=i1).rev() {
        for cell in cur.iter_mut() {
            *cell = [NEG_INF; 3];
        }
        for j in (j0..=j1).rev() {
            let rj = j - j0;
            let mv = calc(i, j, STATE_M, &cur, &next);
            let iv = calc(i, j, STATE_I, &cur, &next);
            let dv = calc(i, j, STATE_D, &cur, &next);
            cur[rj] = [mv, iv, dv];
        }
        std::mem::swap(&mut next, &mut cur);
    }
    next // row icut
}

/// Sample one entry from a categorical given by `log_weights`, returning the
/// chosen index and `log(weight / Σ weights)`.  Mirrors the TS inverse-CDF walk.
fn sample_categorical<R: FnMut() -> f64>(log_weights: &[f64], rng: &mut R) -> (usize, f64) {
    let lz = log_sum_exp(log_weights);
    let r = rng();
    let mut acc = 0.0;
    let mut chosen = 0;
    for (idx, &lw) in log_weights.iter().enumerate() {
        acc += (lw - lz).exp();
        chosen = idx;
        if r <= acc {
            break;
        }
    }
    (chosen, log_weights[chosen] - lz)
}

/// Base case: full subrect Forward + stochastic backward sampling from
/// `s1@(i1,j1)` to `s0@(i0,j0)`.  Returns the states `s0 … (excluding s1)` and
/// the accumulated log sampling probability.
fn base_subrect_traceback<R: FnMut() -> f64>(
    c: &SmideLinSpaceCtx,
    i0: usize,
    j0: usize,
    s0: u8,
    i1: usize,
    j1: usize,
    s1: u8,
    rng: &mut R,
) -> (Vec<u8>, f64) {
    let f = forward_subrect(c, i0, j0, s0, i1, j1);
    let lt = &c.log_trans;
    let mut states: Vec<u8> = vec![s1];
    let (mut i, mut j, mut k) = (i1, j1, s1);
    let mut log_prob = 0.0;
    while !(i == i0 && j == j0 && k == s0) {
        let prevs: &[(u8, i64, i64)] = match k {
            STATE_M => &[
                (STATE_M, -1, -1),
                (STATE_I, -1, -1),
                (STATE_D, -1, -1),
                (STATE_S, -1, -1),
            ],
            STATE_I => &[
                (STATE_M, 0, -1),
                (STATE_I, 0, -1),
                (STATE_D, 0, -1),
                (STATE_S, 0, -1),
            ],
            STATE_D => &[
                (STATE_M, -1, 0),
                (STATE_I, -1, 0),
                (STATE_D, -1, 0),
                (STATE_S, -1, 0),
            ],
            STATE_E => &[
                (STATE_M, 0, 0),
                (STATE_I, 0, 0),
                (STATE_D, 0, 0),
                (STATE_S, 0, 0),
            ],
            _ => &[],
        };
        let mut cand: Vec<(u8, usize, usize, f64)> = Vec::with_capacity(4);
        for &(p, di, dj) in prevs {
            let ni = i as i64 + di;
            let nj = j as i64 + dj;
            if ni < i0 as i64 || nj < j0 as i64 {
                continue;
            }
            let (ni, nj) = (ni as usize, nj as usize);
            let lf = if p == STATE_S {
                if !(ni == i0 && nj == j0 && s0 == STATE_S) {
                    continue;
                }
                0.0
            } else {
                f[ni - i0][nj - j0][(p - 1) as usize]
            };
            let ltpk = lt[p as usize][k as usize];
            if lf > NEG_INF && ltpk > NEG_INF {
                cand.push((p, ni, nj, lf + ltpk));
            }
        }
        assert!(
            !cand.is_empty(),
            "linear-space traceback: no predecessor path"
        );
        let weights: Vec<f64> = cand.iter().map(|c| c.3).collect();
        let (chosen, lp) = sample_categorical(&weights, rng);
        log_prob += lp;
        let (p, ni, nj, _) = cand[chosen];
        i = ni;
        j = nj;
        k = p;
        states.push(k);
    }
    states.reverse(); // s0 … s1
    states.pop(); // drop s1 (inclusive of s0, exclusive of s1)
    (states, log_prob)
}

/// Recursion over a subproblem `((i0,j0,s0),(i1,j1,s1))`.  Returns the states
/// `s0 … (excluding s1)` and the accumulated log sampling probability.
fn linspace_rec<R: FnMut() -> f64>(
    c: &SmideLinSpaceCtx,
    i0: usize,
    j0: usize,
    s0: u8,
    i1: usize,
    j1: usize,
    s1: u8,
    budget: f64,
    rng: &mut R,
) -> (Vec<u8>, f64) {
    let cells = ((i1 - i0 + 1) * (j1 - j0 + 1)) as f64;
    if cells <= budget || i1 - i0 <= 1 {
        return base_subrect_traceback(c, i0, j0, s0, i1, j1, s1, rng);
    }
    let cut = (i0 + i1) / 2;
    let fr = forward_strip_last_row(c, i0, j0, s0, cut, j1);
    let rr = reverse_strip_last_row(c, cut, j0, i1, j1, s1);
    // Sample the first-entry cut cell (cut, j, s∈{M,D}) ∝ F·R.
    let mut opts: Vec<(usize, u8, f64)> = Vec::new();
    for j in j0..=j1 {
        let rj = j - j0;
        for &(s, si) in &[(STATE_M, TB_M), (STATE_D, TB_D)] {
            let lf = fr[rj][si];
            let lr = rr[rj][si];
            if lf > NEG_INF && lr > NEG_INF && c.env.visits(cut as u32, j as u32, s) {
                opts.push((j, s, lf + lr));
            }
        }
    }
    assert!(!opts.is_empty(), "linear-space traceback: no cut cell");
    let weights: Vec<f64> = opts.iter().map(|o| o.2).collect();
    let (chosen, lp) = sample_categorical(&weights, rng);
    let (cj, cs, _) = opts[chosen];
    let (mut upper, ulp) = linspace_rec(c, i0, j0, s0, cut, cj, cs, budget, rng);
    let (lower, llp) = linspace_rec(c, cut, cj, cs, i1, j1, s1, budget, rng);
    upper.extend(lower);
    (upper, lp + ulp + llp)
}

#[inline]
fn transpose_trans(lt: &LogTrans5) -> LogTrans5 {
    let swap = |s: usize| -> usize {
        match s as u8 {
            STATE_I => STATE_D as usize,
            STATE_D => STATE_I as usize,
            _ => s,
        }
    };
    let mut t = [[NEG_INF; 5]; 5];
    for a in 0..5 {
        for b in 0..5 {
            t[a][b] = lt[swap(a)][swap(b)];
        }
    }
    t
}

#[inline]
fn transpose_sub(log_sub: &[f64], a: usize) -> Vec<f64> {
    let mut t = vec![0.0; a * a];
    for i in 0..a {
        for j in 0..a {
            t[i * a + j] = log_sub[j * a + i];
        }
    }
    t
}

#[inline]
fn transpose_path(path: &[u8]) -> Vec<u8> {
    path.iter()
        .map(|&s| match s {
            STATE_I => STATE_D,
            STATE_D => STATE_I,
            other => other,
        })
        .collect()
}

/// Linear-space stochastic Forward traceback — `\linearspacetraceback`
/// (LaTeX §3.5.5).  Samples a state path (S … E) from the same conditional
/// posterior as a full-matrix stochastic traceback, in O(SMIDE·min(Lx,Ly))
/// strip memory + O(`memory_budget`) base case.  Returns `(path, log_prob)`
/// where `log_prob = log P(path | Forward)`.  `rng` yields uniforms in [0,1).
///
/// `memory_budget` is an envelope-cell count: subrectangles of ≤ that many
/// cells fall back to a one-shot constrained traceback, larger ones are M/D
/// row-cut and recursed.  `f64::INFINITY` ⇒ a single base case over the whole
/// rectangle.  When `Ly > Lx` the problem is transposed (longer axis onto
/// rows) so the strips roll over the shorter axis; the sampled distribution
/// and log_prob are invariant under that transpose.
#[allow(clippy::too_many_arguments)]
pub fn smide_forward_traceback_linear_space<R: FnMut() -> f64>(
    log_trans: &LogTrans5,
    log_sub: &[f64],
    log_ins: &[f64],
    log_del: &[f64],
    x_log_profile: &LogProfile,
    y_log_profile: &LogProfile,
    envelope: &dyn Envelope,
    alphabet_size: usize,
    memory_budget: f64,
    rng: &mut R,
) -> (Vec<u8>, f64) {
    if y_log_profile.len() > x_log_profile.len() {
        // Orient longer-on-rows: recurse on the transposed problem (its y is
        // the old x, so the guard is false on re-entry — terminates at once).
        let lt_t = transpose_trans(log_trans);
        let sub_t = transpose_sub(log_sub, alphabet_size);
        let env_t = TransposedEnvelope { inner: envelope };
        let (path_t, lp) = smide_forward_traceback_linear_space(
            &lt_t,
            &sub_t,
            log_del, // insᵀ = del
            log_ins, // delᵀ = ins
            y_log_profile,
            x_log_profile,
            &env_t,
            alphabet_size,
            memory_budget,
            rng,
        );
        return (transpose_path(&path_t), lp);
    }
    let c = SmideLinSpaceCtx::new(
        *log_trans,
        log_sub,
        log_ins,
        log_del,
        x_log_profile,
        y_log_profile,
        envelope,
        alphabet_size,
    );
    let (mut states, lp) = linspace_rec(&c, 0, 0, STATE_S, c.lx, c.ly, STATE_E, memory_budget, rng);
    states.push(STATE_E);
    (states, lp)
}

/// Rolling-strip Forward LIKELIHOOD in `O(SMIDE·(Ly+1))` memory — the
/// linear-space analog of `SmideForwardMatrix::get_log_forward`, and the Rust
/// mirror of the TS `forwardLikelihoodLinearSpace`.  Runs the `\forwardstrip`
/// primitive once end-to-end (rolling over the `i`/x axis, retaining `Ly+1`
/// cells) and reads the absorbing-state mass.  Unlike the traceback it does NOT
/// transpose the `Ly > Lx` case (matching the TS reference — the retained axis
/// is always `y`, so peak memory is `O(SMIDE·(Ly+1))`, not `O(SMIDE·min)`).
///
/// `internal = true` returns the odds-convention internal Forward — exactly
/// `getLogF(Lx,Ly,E)` / `SmideForwardMatrix`'s internal normaliser, WITHOUT the
/// path-independent `logDelTotal`/`logInsTotal` factors; `false` adds them back
/// for the full `getLogForward()` value.  The strip/emission recurrence is the
/// SAME (tested) primitive the linear-space traceback uses.
#[allow(clippy::too_many_arguments)]
pub fn smide_forward_likelihood_linear_space(
    log_trans: &LogTrans5,
    log_sub: &[f64],
    log_ins: &[f64],
    log_del: &[f64],
    x_log_profile: &LogProfile,
    y_log_profile: &LogProfile,
    envelope: &dyn Envelope,
    alphabet_size: usize,
    internal: bool,
) -> f64 {
    let c = SmideLinSpaceCtx::new(
        *log_trans, log_sub, log_ins, log_del, x_log_profile, y_log_profile, envelope,
        alphabet_size,
    );
    // Final row (i = Lx) of the rolling forward strip, in the odds convention.
    let final_row = forward_strip_last_row(&c, 0, 0, STATE_S, c.lx, c.ly);
    let lt = &c.log_trans;
    let cell = final_row[c.ly];
    let mut terms = vec![
        cell[TB_M] + lt[STATE_M as usize][STATE_E as usize],
        cell[TB_I] + lt[STATE_I as usize][STATE_E as usize],
        cell[TB_D] + lt[STATE_D as usize][STATE_E as usize],
    ];
    // Empty-vs-empty: the only path is S→E.
    if c.lx == 0 && c.ly == 0 {
        terms.push(lt[STATE_S as usize][STATE_E as usize]);
    }
    let log_forward = log_sum_exp(&terms);
    if internal {
        log_forward
    } else {
        let log_del_total: f64 = c.log_ex_d.iter().sum();
        let log_ins_total: f64 = c.log_ey_i.iter().sum();
        log_forward + log_del_total + log_ins_total
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envelope::{make_alignment_banded_envelope, CoordEnvelope, FullEnvelope};

    // ---- Band-compact (SmideForwardBandCompact) vs oracle (SmideForwardMatrix) ----

    fn toy_hmm() -> [[f64; 5]; 5] {
        let mut t = [[NEG_INF; 5]; 5];
        let (s, m, i, d, e) = (
            STATE_S as usize, STATE_M as usize, STATE_I as usize, STATE_D as usize, STATE_E as usize,
        );
        t[s][m] = (0.6f64).ln(); t[s][i] = (0.2f64).ln(); t[s][d] = (0.15f64).ln(); t[s][e] = (0.05f64).ln();
        t[m][m] = (0.7f64).ln(); t[m][i] = (0.1f64).ln(); t[m][d] = (0.1f64).ln(); t[m][e] = (0.1f64).ln();
        t[i][m] = (0.6f64).ln(); t[i][i] = (0.2f64).ln(); t[i][d] = (0.1f64).ln(); t[i][e] = (0.1f64).ln();
        t[d][m] = (0.6f64).ln(); t[d][i] = (0.1f64).ln(); t[d][d] = (0.2f64).ln(); t[d][e] = (0.1f64).ln();
        t
    }
    fn one_hot(syms: &[usize], a: usize) -> LogProfile {
        syms.iter().map(|&s| { let mut v = vec![NEG_INF; a]; v[s] = 0.0; v }).collect()
    }
    fn cmp_all(oracle: &SmideForwardMatrix, bc: &SmideForwardBandCompact, lx: usize, ly: usize) {
        for i in 0..=lx {
            for j in 0..=ly {
                for st in [STATE_M, STATE_I, STATE_D] {
                    let av = oracle.get_log_f(i, j, st);
                    let bv = bc.get_log_f(i, j, st);
                    assert_eq!(av.is_finite(), bv.is_finite(), "finiteness ({i},{j},{st}) oracle={av} bc={bv}");
                    if av.is_finite() {
                        let dd = (av - bv).abs();
                        assert!(dd < 1e-9, "cell ({i},{j},{st}) oracle={av} bc={bv} d={dd}");
                    }
                }
            }
        }
        let lo = oracle.get_log_forward();
        let lb = bc.get_log_forward();
        assert!((lo - lb).abs() < 1e-9, "logZ oracle={lo} bc={lb}");
    }
    fn sub_ins_del(a: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut log_sub = vec![0.0; a * a];
        for i in 0..a {
            for j in 0..a {
                log_sub[i * a + j] = (if i == j { 0.7 } else { 0.1f64 }).ln();
            }
        }
        (log_sub, vec![(0.25f64).ln(); a], vec![(0.25f64).ln(); a])
    }

    #[test]
    fn band_compact_matches_oracle_banded_with_indels() {
        let t = toy_hmm();
        let a = 4;
        let (log_sub, log_ins, log_del) = sub_ins_del(a);
        let (lx, ly) = (24usize, 20usize);
        let xs: Vec<usize> = (0..lx).map(|i| (i * 7 + 3) % a).collect();
        let ys: Vec<usize> = (0..ly).map(|j| (j * 5 + 1) % a).collect();
        let x = one_hot(&xs, a);
        let y = one_hot(&ys, a);
        // Guide with deletions (x advances faster than y) so the band shifts
        // row-to-row → exercises the analytic overhang bridge.
        let pair_xs = [0u32, 1, 2, 4, 5, 6, 9, 10, 12, 14];
        let pair_ys = [0u32, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        for &bw in &[4u32, 6, 10] {
            let coord = make_alignment_banded_envelope(lx as u32, ly as u32, 5, STATE_D, &pair_xs, &pair_ys, bw);
            let oracle = SmideForwardMatrix::new(t, &log_sub, &log_ins, &log_del, &x, &y, &coord, a);
            let bc = SmideForwardBandCompact::new(t, &log_sub, &log_ins, &log_del, &x, &y, &coord, a);
            cmp_all(&oracle, &bc, lx, ly);
            assert!(bc.get_log_forward().is_finite(), "bw={bw}: logForward should be finite (connected band)");
        }
    }

    #[test]
    fn band_compact_matches_oracle_full_and_degenerate() {
        let t = toy_hmm();
        let a = 4;
        let (log_sub, log_ins, log_del) = sub_ins_del(a);
        // Full envelope via explicit CoordEnvelope (xbegin=0, xend=lx+1).
        let (lx, ly) = (10usize, 8usize);
        let x = one_hot(&(0..lx).map(|i| i % a).collect::<Vec<_>>(), a);
        let y = one_hot(&(0..ly).map(|j| (j + 1) % a).collect::<Vec<_>>(), a);
        let coord = CoordEnvelope::new(
            lx as u32, ly as u32, 5, STATE_D,
            vec![0u32; ly + 1], vec![(lx + 1) as u32; ly + 1],
        );
        let oracle = SmideForwardMatrix::new(t, &log_sub, &log_ins, &log_del, &x, &y, &coord, a);
        let bc = SmideForwardBandCompact::new(t, &log_sub, &log_ins, &log_del, &x, &y, &coord, a);
        cmp_all(&oracle, &bc, lx, ly);

        // Degenerate Ly=0 (all-delete), Lx=0 (all-insert), and empty-empty.
        for &(lx, ly) in &[(7usize, 0usize), (0, 6), (0, 0)] {
            let x = one_hot(&(0..lx).map(|i| i % a).collect::<Vec<_>>(), a);
            let y = one_hot(&(0..ly).map(|j| j % a).collect::<Vec<_>>(), a);
            let coord = make_alignment_banded_envelope(lx as u32, ly as u32, 5, STATE_D, &[], &[], 4);
            let oracle = SmideForwardMatrix::new(t, &log_sub, &log_ins, &log_del, &x, &y, &coord, a);
            let bc = SmideForwardBandCompact::new(t, &log_sub, &log_ins, &log_del, &x, &y, &coord, a);
            cmp_all(&oracle, &bc, lx, ly);
        }
    }

    /// Sanity check: empty-empty alignment with a simple log-transition
    /// matrix.  At `lx = ly = 0`, the only contribution to `logForward`
    /// is the `S → E` transition.
    #[test]
    fn empty_alignment_uses_s_to_e() {
        // 5×5 log-transition; only S → E is finite.
        let mut log_trans = [[NEG_INF; 5]; 5];
        log_trans[STATE_S as usize][STATE_E as usize] = 0.0;
        // Make the others -inf so they can't contribute.
        let alphabet_size = 4;
        let log_sub = vec![NEG_INF; alphabet_size * alphabet_size];
        let log_ins = vec![NEG_INF; alphabet_size];
        let log_del = vec![NEG_INF; alphabet_size];
        let x = LogProfile::new();
        let y = LogProfile::new();
        let env = FullEnvelope::new(0, 0, 5);
        let fwd = SmideForwardMatrix::new(
            log_trans,
            &log_sub,
            &log_ins,
            &log_del,
            &x,
            &y,
            &env,
            alphabet_size,
        );
        // logDelTotal + logInsTotal = 0 + 0 (empty sums)
        assert_eq!(fwd.get_log_forward(), 0.0);
    }

    /// Empty descendant (Ly = 0).  Only valid path is S → D^Lx → E.
    /// Internal F[Lx, 0, E] = log_trans[S→D] + (Lx-1)·log_trans[D→D]
    /// + log_trans[D→E].  Total adds logDelTotal (= Σ log_del[x_i] for
    /// one-hot x) and logInsTotal = 0.
    ///
    /// This is exactly the boundary where i > 0 branches of the
    /// recurrence fire but j > 0 branches don't — a classic spot for
    /// off-by-one bugs in Pair-HMM Forward DPs.
    #[test]
    fn empty_descendant_path_is_S_to_Dx_to_E() {
        let alphabet_size = 2;
        let mut log_trans = [[NEG_INF; 5]; 5];
        log_trans[STATE_S as usize][STATE_D as usize] = (0.1_f64).ln();
        log_trans[STATE_D as usize][STATE_D as usize] = (0.3_f64).ln();
        log_trans[STATE_D as usize][STATE_E as usize] = (0.1_f64).ln();
        let log_sub = vec![(0.5_f64).ln(); alphabet_size * alphabet_size];
        let log_ins = vec![(0.5_f64).ln(); alphabet_size];
        let log_del = vec![(0.5_f64).ln(); alphabet_size];
        let x: LogProfile = vec![
            vec![0.0, NEG_INF], // sym 0
            vec![NEG_INF, 0.0], // sym 1
            vec![0.0, NEG_INF], // sym 0
        ];
        let y: LogProfile = Vec::new();
        let env = FullEnvelope::new(3, 0, 5);
        let fwd = SmideForwardMatrix::new(
            log_trans,
            &log_sub,
            &log_ins,
            &log_del,
            &x,
            &y,
            &env,
            alphabet_size,
        );
        // Internal: log(0.1) + 2·log(0.3) + log(0.1).
        let expected_internal = (0.1_f64).ln() + 2.0 * (0.3_f64).ln() + (0.1_f64).ln();
        // logDelTotal: 3 × log(0.5).
        let expected_log_del_total = 3.0 * (0.5_f64).ln();
        let expected = expected_internal + expected_log_del_total;
        let got = fwd.get_log_forward();
        assert!(
            (got - expected).abs() < 1e-12,
            "got {got}, expected {expected}, diff {}",
            (got - expected).abs(),
        );
        // Sanity: F[Lx, 0, M] and F[Lx, 0, I] must be -∞.
        assert_eq!(fwd.get_log_f(3, 0, STATE_M), NEG_INF);
        assert_eq!(fwd.get_log_f(3, 0, STATE_I), NEG_INF);
    }

    /// Empty ancestor (Lx = 0).  Only valid path is S → I^Ly → E.
    /// Symmetric to `empty_descendant_*` — guards the j > 0 branches.
    #[test]
    fn empty_ancestor_path_is_S_to_Iy_to_E() {
        let alphabet_size = 2;
        let mut log_trans = [[NEG_INF; 5]; 5];
        log_trans[STATE_S as usize][STATE_I as usize] = (0.1_f64).ln();
        log_trans[STATE_I as usize][STATE_I as usize] = (0.3_f64).ln();
        log_trans[STATE_I as usize][STATE_E as usize] = (0.1_f64).ln();
        let log_sub = vec![(0.5_f64).ln(); alphabet_size * alphabet_size];
        let log_ins = vec![(0.5_f64).ln(); alphabet_size];
        let log_del = vec![(0.5_f64).ln(); alphabet_size];
        let x: LogProfile = Vec::new();
        let y: LogProfile = vec![
            vec![0.0, NEG_INF], // sym 0
            vec![NEG_INF, 0.0], // sym 1
        ];
        let env = FullEnvelope::new(0, 2, 5);
        let fwd = SmideForwardMatrix::new(
            log_trans,
            &log_sub,
            &log_ins,
            &log_del,
            &x,
            &y,
            &env,
            alphabet_size,
        );
        // Internal: log(0.1) + log(0.3) + log(0.1) (= S→I + I→I + I→E).
        let expected_internal = (0.1_f64).ln() + (0.3_f64).ln() + (0.1_f64).ln();
        // logInsTotal: 2 × log(0.5).
        let expected_log_ins_total = 2.0 * (0.5_f64).ln();
        let expected = expected_internal + expected_log_ins_total;
        let got = fwd.get_log_forward();
        assert!(
            (got - expected).abs() < 1e-12,
            "got {got}, expected {expected}, diff {}",
            (got - expected).abs(),
        );
        // Sanity: F[0, Ly, M] and F[0, Ly, D] must be -∞.
        assert_eq!(fwd.get_log_f(0, 2, STATE_M), NEG_INF);
        assert_eq!(fwd.get_log_f(0, 2, STATE_D), NEG_INF);
    }

    /// Tiny 1×1 case: a single match with deterministic emissions.  The
    /// Forward should equal the path probability.
    #[test]
    fn one_by_one_match() {
        let alphabet_size = 2;
        // S→M = log(1), M→E = log(1), everything else = -inf.
        let mut log_trans = [[NEG_INF; 5]; 5];
        log_trans[STATE_S as usize][STATE_M as usize] = 0.0;
        log_trans[STATE_M as usize][STATE_E as usize] = 0.0;
        // Emission: M emits any pair with prob 0.5, ins/del = 0.5 too.
        let log_sub = vec![(0.5_f64).ln(); alphabet_size * alphabet_size];
        let log_ins = vec![(0.5_f64).ln(); alphabet_size];
        let log_del = vec![(0.5_f64).ln(); alphabet_size];
        // x = [point mass on symbol 0], y = [point mass on symbol 0].
        let x = vec![vec![0.0, NEG_INF]];
        let y = vec![vec![0.0, NEG_INF]];
        let env = FullEnvelope::new(1, 1, 5);
        let fwd = SmideForwardMatrix::new(
            log_trans,
            &log_sub,
            &log_ins,
            &log_del,
            &x,
            &y,
            &env,
            alphabet_size,
        );
        // logDelTotal = log Σ_j (x[0][j] + log_del[j]) = log(1 * 0.5) = log(0.5)
        // logInsTotal = log(0.5)
        // logF at (1,1,M) = logMatch + S→M = log(odds-ratio for matched 0,0)
        //   odds = sub(0,0) / (del(0) * ins(0)) = 0.5 / (0.5 * 0.5) = 2
        // internal forward = log(2) + log(1) = log(2)
        // total = log(2) + log(0.5) + log(0.5) = log(0.5)
        let expected = (0.5_f64).ln();
        let got = fwd.get_log_forward();
        assert!(
            (got - expected).abs() < 1e-12,
            "got {got}, expected {expected}, diff {}",
            (got - expected).abs()
        );
    }

    // ---- Linear-space stochastic traceback (#171) ----

    /// Tiny SplitMix-style LCG (no external dep) yielding f64 in [0, 1).
    fn lcg(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64)
        }
    }

    /// SMIDE-ish 5×5 log-transition + DNA emissions (purine/pyrimidine sub).
    fn ls_fixture() -> ([[f64; 5]; 5], Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut lt = [[NEG_INF; 5]; 5];
        let tp = 0.05_f64;
        let stay = 1.0 - 3.0 * tp;
        let (s, m, ii, d, e) = (
            STATE_S as usize,
            STATE_M as usize,
            STATE_I as usize,
            STATE_D as usize,
            STATE_E as usize,
        );
        lt[s][m] = stay.ln();
        lt[s][ii] = tp.ln();
        lt[s][d] = tp.ln();
        lt[s][e] = tp.ln();
        lt[m][m] = stay.ln();
        lt[m][ii] = tp.ln();
        lt[m][d] = tp.ln();
        lt[m][e] = tp.ln();
        lt[ii][m] = tp.ln();
        lt[ii][ii] = stay.ln();
        lt[ii][d] = tp.ln();
        lt[ii][e] = tp.ln();
        lt[d][m] = tp.ln();
        lt[d][d] = (stay + tp).ln(); // D→I disallowed
        lt[d][e] = tp.ln();
        let sub: [f64; 16] = [
            0.1, 0.0, 0.15, 0.0, //
            0.0, 0.175, 0.0, 0.075, //
            0.15, 0.0, 0.1, 0.0, //
            0.0, 0.075, 0.0, 0.175,
        ];
        let log_sub: Vec<f64> = sub
            .iter()
            .map(|&v| if v > 0.0 { v.ln() } else { NEG_INF })
            .collect();
        let log_ins = vec![(0.25_f64).ln(); 4];
        let log_del = vec![(0.25_f64).ln(); 4];
        (lt, log_sub, log_ins, log_del)
    }

    fn delta(symbols: &[usize], a: usize) -> LogProfile {
        symbols
            .iter()
            .map(|&s| {
                let mut r = vec![NEG_INF; a];
                r[s] = 0.0;
                r
            })
            .collect()
    }

    /// Reproducer for the V2 crash: `smide_forward_banded_wasm` panicked
    /// ("RuntimeError: unreachable") on a long-sequence banded forward
    /// during an MCMC PGA proposal (shard1 rep500, L near the 500 cap).
    /// Sweep long / asymmetric / degenerate banded guides; none may panic.
    #[test]
    fn repro_banded_long_inputs_no_panic() {
        let (lt, log_sub, log_ins, log_del) = ls_fixture();
        let a = 4usize;
        let dims: [(usize, usize); 12] = [
            (450, 450), (500, 500), (450, 50), (50, 450),
            (300, 320), (500, 1), (1, 500), (500, 0),
            (0, 500), (200, 480), (480, 200), (511, 511),
        ];
        for &(lx, ly) in dims.iter() {
            let xs: Vec<usize> = (0..lx).map(|i| i % a).collect();
            let ys: Vec<usize> = (0..ly).map(|j| j % a).collect();
            let x = delta(&xs, a);
            let y = delta(&ys, a);
            for guide_kind in 0..5u32 {
                let (pxs, pys): (Vec<u32>, Vec<u32>) = match guide_kind {
                    0 => {
                        let n = lx.min(ly);
                        ((0..n).map(|k| (k * lx / n.max(1)) as u32).collect(),
                         (0..n).map(|k| (k * ly / n.max(1)) as u32).collect())
                    }
                    1 => (vec![], vec![]),
                    2 => if lx > 0 && ly > 0 { (vec![0], vec![0]) } else { (vec![], vec![]) },
                    3 => {
                        let n = lx.min(ly) / 4;
                        ((0..n).map(|k| k as u32).collect(), (0..n).map(|k| k as u32).collect())
                    }
                    _ => if lx > 0 && ly > 0 { (vec![(lx - 1) as u32], vec![(ly - 1) as u32]) }
                         else { (vec![], vec![]) },
                };
                for &bw in &[2u32, 20u32, 40u32] {
                    let env = crate::envelope::make_alignment_banded_envelope(
                        lx as u32, ly as u32, 5, STATE_D, &pxs, &pys, bw,
                    );
                    let fwd = SmideForwardMatrix::new(
                        lt, &log_sub, &log_ins, &log_del, &x, &y, &env, a,
                    );
                    let lf = fwd.get_log_forward();
                    assert!(lf.is_finite() || lf == NEG_INF,
                        "lx={lx} ly={ly} guide_kind={guide_kind} bw={bw} lf={lf}");
                }
            }
        }
    }

    /// Exact captured input from V2 shard1 rep500 (PGA→AlignNodes banded
    /// forward): lx=172, ly=223, bw=20, irregular guide with steep indel
    /// jumps.  WASM raised "RuntimeError: unreachable" on this input, but it
    /// is logic-SOUND in native Rust (this test passes) — the trap was NOT an
    /// out-of-bounds here, it was WASM linear-memory exhaustion from unfreed
    /// per-proposal matrices (root-caused 2026-06-06; fixed in TS via
    /// SmideForwardLike.free()).  Kept as banded-forward coverage on a real
    /// irregular guide.
    #[test]
    fn banded_forward_irregular_long_guide_is_finite() {
        let (lt, log_sub, log_ins, log_del) = ls_fixture();
        let a = 4usize;
        let lx = 172usize;
        let ly = 223usize;
        let bw = 20u32;
        let pxs: Vec<u32> = vec![0,1,6,7,8,9,11,12,13,14,15,16,18,19,20,23,24,25,26,28,29,30,35,36,37,41,42,43,44,49,61,62,63,64,67,68,69,70,71,74,75,76,77,78,79,80,81,82,83,86,87,89,90,91,92,96,97,98,99,100,101,102,103,105,106,107,108,110,114,115,118,119,123,124,125,129,130,132,133,134,135,136,137,138,139,143,144,145,146,147,148,149,150,151,152,153,154,155,156,162,163,164];
        let pys: Vec<u32> = vec![0,1,2,3,16,21,22,23,24,25,26,31,34,35,36,38,42,43,44,45,46,47,50,51,52,53,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,77,78,82,83,86,94,95,96,98,105,106,107,108,109,110,111,121,122,123,124,127,128,132,136,137,138,145,146,148,149,150,157,158,159,162,163,165,166,167,170,171,172,173,176,177,178,181,185,186,192,194,197,198,199,200,201,205,210,211,212,215];
        let xs: Vec<usize> = (0..lx).map(|i| i % a).collect();
        let ys: Vec<usize> = (0..ly).map(|j| j % a).collect();
        let x = delta(&xs, a);
        let y = delta(&ys, a);
        let env = crate::envelope::make_alignment_banded_envelope(
            lx as u32, ly as u32, 5, STATE_D, &pxs, &pys, bw,
        );
        let fwd = SmideForwardMatrix::new(lt, &log_sub, &log_ins, &log_del, &x, &y, &env, a);
        let lf = fwd.get_log_forward();
        println!("repro_banded_crash_exact: lf = {lf}");
        assert!(lf.is_finite() || lf == NEG_INF);
    }

    /// The sampler must draw π with probability exp(logProb): empirical
    /// frequency ≈ exp(logProb) for well-sampled paths, and Σ exp(logProb) ≤ 1.
    fn check_self_consistent(xs: &[usize], ys: &[usize], budget: f64, seed: u64) {
        use std::collections::HashMap;
        let (lt, log_sub, log_ins, log_del) = ls_fixture();
        let a = 4;
        let x = delta(xs, a);
        let y = delta(ys, a);
        let env = FullEnvelope::new(xs.len() as u32, ys.len() as u32, 5);
        let mut rng = lcg(seed);
        let n = 20000usize;
        let mut counts: HashMap<Vec<u8>, u32> = HashMap::new();
        let mut lps: HashMap<Vec<u8>, f64> = HashMap::new();
        for _ in 0..n {
            let (path, lp) = smide_forward_traceback_linear_space(
                &lt, &log_sub, &log_ins, &log_del, &x, &y, &env, a, budget, &mut rng,
            );
            // every path is a well-formed S … E path
            assert_eq!(path.first(), Some(&STATE_S));
            assert_eq!(path.last(), Some(&STATE_E));
            *counts.entry(path.clone()).or_insert(0) += 1;
            lps.insert(path, lp);
        }
        let total: f64 = lps.values().map(|lp| lp.exp()).sum();
        assert!(total <= 1.0 + 1e-9, "Σ exp(logProb) = {total} > 1");
        assert!(total > 0.9, "Σ exp(logProb) = {total} too small (coverage)");
        for (p, &cnt) in counts.iter() {
            if cnt < 100 {
                continue;
            }
            let prob = lps[p].exp();
            let freq = cnt as f64 / n as f64;
            let se = (prob * (1.0 - prob) / n as f64).sqrt();
            assert!(
                (freq - prob).abs() < 6.0 * se,
                "freq {freq} vs exp(logProb) {prob} (cnt {cnt}, 6se {})",
                6.0 * se
            );
        }
    }

    #[test]
    fn linspace_self_consistent_budget1() {
        check_self_consistent(&[0, 2, 1], &[3, 0, 1], 1.0, 12345);
    }

    #[test]
    fn linspace_self_consistent_budget_inf() {
        check_self_consistent(&[0, 2, 1], &[3, 0, 1], f64::INFINITY, 222);
    }

    #[test]
    fn linspace_self_consistent_transpose_ly_gt_lx() {
        // Ly > Lx ⇒ exercises the transpose-orientation path.
        check_self_consistent(&[0, 2], &[0, 2, 0], 1.0, 999);
    }

    /// logProb is path-determined: budget=1 (full recursion) and budget=∞
    /// (single base case) must assign the SAME logProb to any shared path.
    #[test]
    fn linspace_logprob_budget_invariant() {
        use std::collections::HashMap;
        let (lt, log_sub, log_ins, log_del) = ls_fixture();
        let a = 4;
        let x = delta(&[0, 2, 1], a);
        let y = delta(&[3, 0, 1], a);
        let env = FullEnvelope::new(3, 3, 5);
        let collect = |budget: f64, seed: u64| -> HashMap<Vec<u8>, f64> {
            let mut rng = lcg(seed);
            let mut map = HashMap::new();
            for _ in 0..4000 {
                let (p, lp) = smide_forward_traceback_linear_space(
                    &lt, &log_sub, &log_ins, &log_del, &x, &y, &env, a, budget, &mut rng,
                );
                map.insert(p, lp);
            }
            map
        };
        let m1 = collect(1.0, 1);
        let m_inf = collect(f64::INFINITY, 2);
        let mut shared = 0;
        for (p, &lp1) in m1.iter() {
            if let Some(&lpi) = m_inf.get(p) {
                assert!(
                    (lp1 - lpi).abs() < 1e-9,
                    "budget logProb mismatch for {p:?}: {lp1} vs {lpi}"
                );
                shared += 1;
            }
        }
        assert!(shared > 3, "too few shared paths ({shared})");
    }

    /// #173 Rust-tier distributional parity: the linear-space logProb equals the
    /// analytic full-matrix conditional posterior `pathprob(π)/forward`,
    /// deterministically (1e-9), not just self-consistently.  This is the Rust
    /// counterpart of the TS "matches the full-matrix traceback logProb" check
    /// and the WGSL f32-vs-f64 χ², pinning all three tiers to the SAME posterior.
    #[test]
    fn linspace_logprob_matches_analytic_posterior() {
        let (lt, log_sub, log_ins, log_del) = ls_fixture();
        let a = 4usize;
        let xs = [0usize, 2, 1];
        let ys = [3usize, 0, 1];
        let x = delta(&xs, a);
        let y = delta(&ys, a);
        let env = FullEnvelope::new(xs.len() as u32, ys.len() as u32, 5);
        let fwd = SmideForwardMatrix::new(lt, &log_sub, &log_ins, &log_del, &x, &y, &env, a);
        // internalForward (odds convention) = getLogForward − logDelTotal − logInsTotal.
        let log_del_total: f64 = xs.iter().map(|&xi| log_del[xi]).sum();
        let log_ins_total: f64 = ys.iter().map(|&yj| log_ins[yj]).sum();
        let internal = fwd.get_log_forward() - log_del_total - log_ins_total;
        // Conditional log-posterior of a path: Σ transitions + Σ_M odds(x_i,y_j) − internalForward.
        let analytic = |path: &[u8]| -> f64 {
            let (mut i, mut j) = (0usize, 0usize);
            let mut s = 0.0;
            for w in path.windows(2) {
                s += lt[w[0] as usize][w[1] as usize];
                if w[1] == STATE_M {
                    s += log_sub[xs[i] * a + ys[j]] - log_del[xs[i]] - log_ins[ys[j]];
                    i += 1;
                    j += 1;
                } else if w[1] == STATE_I {
                    j += 1;
                } else if w[1] == STATE_D {
                    i += 1;
                }
            }
            s - internal
        };
        let mut rng = lcg(7);
        for _ in 0..2000 {
            let (path, lp) = smide_forward_traceback_linear_space(
                &lt, &log_sub, &log_ins, &log_del, &x, &y, &env, a, 1.0, &mut rng,
            );
            let got = analytic(&path);
            assert!(
                (lp - got).abs() < 1e-9,
                "logProb {lp} vs analytic posterior {got} for {path:?}"
            );
        }
    }

    /// The rolling-strip Forward LIKELIHOOD equals the full-matrix Forward, in
    /// BOTH the full (`getLogForward`) and the internal-odds (`getLogF(Lx,Ly,E)`)
    /// conventions.  This is the Rust-tier logZ counterpart of the traceback's
    /// analytic-posterior test, and pins `smide_forward_likelihood_linear_space`
    /// (the value the WASM `get_log_forward` / `get_internal_forward` return).
    #[test]
    fn linspace_forward_likelihood_matches_full_matrix() {
        let (lt, log_sub, log_ins, log_del) = ls_fixture();
        let a = 4usize;
        // Cover Lx>=Ly, Lx<Ly (the un-transposed retained-y axis), and empty.
        for (xs, ys) in [
            (vec![0usize, 2, 1], vec![3usize, 0, 1]),
            (vec![0usize, 2], vec![3usize, 0, 1, 2]),
            (vec![1usize, 3, 0, 2, 1], vec![2usize, 0]),
            (vec![], vec![]),
            (vec![0usize, 1], vec![]),
        ] {
            let x = delta(&xs, a);
            let y = delta(&ys, a);
            let env = FullEnvelope::new(xs.len() as u32, ys.len() as u32, 5);
            let fwd = SmideForwardMatrix::new(lt, &log_sub, &log_ins, &log_del, &x, &y, &env, a);
            let full = smide_forward_likelihood_linear_space(
                &lt, &log_sub, &log_ins, &log_del, &x, &y, &env, a, false,
            );
            assert!(
                (full - fwd.get_log_forward()).abs() < 1e-9,
                "full logZ {full} vs matrix {} ({xs:?}×{ys:?})",
                fwd.get_log_forward()
            );
            let internal = smide_forward_likelihood_linear_space(
                &lt, &log_sub, &log_ins, &log_del, &x, &y, &env, a, true,
            );
            let e = fwd.get_log_f(xs.len(), ys.len(), STATE_E);
            assert!(
                (internal - e).abs() < 1e-9,
                "internal {internal} vs getLogF(E) {e} ({xs:?}×{ys:?})"
            );
        }
    }
}
