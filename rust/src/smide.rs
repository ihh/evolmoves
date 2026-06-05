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

use crate::envelope::{Envelope, STATE_D, STATE_E, STATE_I, STATE_M, STATE_S};
use crate::hmm::{LogProfile, LogTrans5};
use crate::math::{log_sum_exp, NEG_INF};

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
    pub fn new<E: Envelope>(
        log_trans: LogTrans5,
        log_sub: &[f64],    // alphabet_size × alphabet_size row-major
        log_ins: &[f64],    // alphabet_size
        log_del: &[f64],    // alphabet_size
        x_log_profile: &LogProfile,
        y_log_profile: &LogProfile,
        envelope: &E,
        alphabet_size: usize,
    ) -> Self {
        let lx = x_log_profile.len();
        let ly = y_log_profile.len();
        assert_eq!(log_sub.len(), alphabet_size * alphabet_size);
        assert_eq!(log_ins.len(), alphabet_size);
        assert_eq!(log_del.len(), alphabet_size);
        for prof in x_log_profile {
            assert_eq!(prof.len(), alphabet_size);
        }
        for prof in y_log_profile {
            assert_eq!(prof.len(), alphabet_size);
        }

        // logOdds[i][j] = logSub[i][j] - logDel[i] - logIns[j]
        let mut log_odds = vec![0.0; alphabet_size * alphabet_size];
        for i in 0..alphabet_size {
            for j in 0..alphabet_size {
                log_odds[i * alphabet_size + j] =
                    log_sub[i * alphabet_size + j] - log_del[i] - log_ins[j];
            }
        }

        // Path-independent totals.
        // logDelTotal = Σ_{position i in x} log Σ_j (x[i][j] + logDel[j])
        let mut log_del_total = 0.0;
        for xi in x_log_profile.iter() {
            let mut buf = vec![0.0; alphabet_size];
            for j in 0..alphabet_size {
                buf[j] = xi[j] + log_del[j];
            }
            log_del_total += log_sum_exp(&buf);
        }
        let mut log_ins_total = 0.0;
        for yi in y_log_profile.iter() {
            let mut buf = vec![0.0; alphabet_size];
            for j in 0..alphabet_size {
                buf[j] = yi[j] + log_ins[j];
            }
            log_ins_total += log_sum_exp(&buf);
        }

        // xOdds[i][j] = log Σ_k (x[i][k] + logOdds[k][j])
        let mut x_odds = vec![NEG_INF; lx * alphabet_size];
        let mut row = vec![NEG_INF; alphabet_size];
        for i in 0..lx {
            for j in 0..alphabet_size {
                for k in 0..alphabet_size {
                    row[k] = x_log_profile[i][k] + log_odds[k * alphabet_size + j];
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
                    let log_match = log_sum_exp(&buf);

                    let log_prev_start = if i == 1 && j == 1 {
                        log_trans[STATE_S as usize][STATE_M as usize]
                    } else {
                        NEG_INF
                    };
                    let log_prev_m = log_f[idx(i - 1, j - 1, 0)]
                        + log_trans[STATE_M as usize][STATE_M as usize];
                    let log_prev_i = log_f[idx(i - 1, j - 1, 1)]
                        + log_trans[STATE_I as usize][STATE_M as usize];
                    let log_prev_d = log_f[idx(i - 1, j - 1, 2)]
                        + log_trans[STATE_D as usize][STATE_M as usize];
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
            let v = log_f[idx(lx, ly, state_minus_one)]
                + log_trans[state as usize][STATE_E as usize];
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envelope::FullEnvelope;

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
}
