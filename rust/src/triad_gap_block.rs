//! Triad gap-block 2D Forward DP.  Mirrors `ts/tkf.ts:TriadGapBlockMatrix`.
//!
//! Same `O(L²)` Pair-HMM Forward shape as `smide.rs`, but specialised to:
//!
//!  - small state set (typically `K ∈ {9, 11}`),
//!  - dummy alphabet (no PSWM lookups; emissions are always 1),
//!  - no M-type emitter (MM is always an anchor in EvolMoves's usage
//!    — see `ts/tkf.ts:1521-1523`).
//!
//! Per-cell update at `(d, s)`:
//!
//!   logF[d][s][k] = log Σ_{kp} logF[d-1][s][kp] + logT[kp][k]
//!     for k a D-type state, d > 0;
//!   logF[d][s][k] = log Σ_{kp} logF[d][s-1][kp] + logT[kp][k]
//!     for k an I-type state, s > 0;
//!   logF[d][s][E] = log Σ_{kp} logF[d][s][kp] + logT[kp][E]
//!     for the silent E^gap collector at the same (d, s).
//!
//! The DP kernel takes the **precomputed** log-form transition matrix
//! + per-state type table.  The `buildTriadGapHMM` step that produces
//! those inputs from a `TriadHMM` is a separate concern and lives in
//! `tkf.rs` (deferred — when the TKF92 transition construction is
//! ported, this kernel becomes its consumer).

use crate::math::{log_sum_exp, NEG_INF};

/// Per-state type, mirroring `PairHMMStateType` in `ts/hmm.ts`.
/// Only `D` and `I` actually emit in the triad-gap block; `S`, `E`,
/// `M`, `N` are passed through without per-cell emission.  We
/// represent the type as a small enum for clarity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GapStateType {
    /// Virtual start `S^gap`.
    Start,
    /// Virtual end `E^gap` (silent collector).
    End,
    /// D-type: consumes one D-emission (advances `d`).
    D,
    /// I-type: consumes one I-emission (advances `s`).
    I,
    /// M-type: shouldn't appear in EvolMoves's anchor sets (kept for
    /// parity; the DP silently skips its update).
    M,
    /// Null / silent gap state.  Eliminated by `TriadElim` unless ID
    /// is itself an anchor; if present, the DP silently skips its
    /// update.
    N,
}

/// 3D log-Forward matrix for the triad gap-block.
///
/// `log_f[d][s][k]` = log Pr(start at `S^gap`, consume `d`
/// D-emissions and `s` I-emissions, end in state `k`).  Read
/// `log_f[d][s][N-1]` for the block probability at size `(d, s)`.
pub struct TriadGapBlockMatrix {
    pub d_max: usize,
    pub s_max: usize,
    pub num_states: usize,
    /// Flat row-major: index `((d * (s_max + 1) + s) * num_states + k)`.
    pub log_f: Vec<f64>,
}

impl TriadGapBlockMatrix {
    /// Fill the 3D matrix for `(d_max, s_max, num_states)` from the
    /// per-state type table and the log-form transition matrix.
    ///
    /// `log_t` is row-major `num_states × num_states`: entry
    /// `[kp * num_states + k]` = `log P(kp → k)`.
    pub fn new(
        log_t: &[f64],
        state_types: &[GapStateType],
        d_max: usize,
        s_max: usize,
    ) -> Self {
        let n = state_types.len();
        assert_eq!(log_t.len(), n * n);
        assert!(n >= 2, "need at least S^gap and E^gap");
        let s_state = 0usize;
        let e_state = n - 1;
        assert_eq!(state_types[s_state], GapStateType::Start, "state 0 must be Start");
        assert_eq!(state_types[e_state], GapStateType::End, "state N-1 must be End");

        let cell_size = n;
        let row_size = (s_max + 1) * cell_size;
        let total = (d_max + 1) * row_size;
        let mut log_f = vec![NEG_INF; total];

        // Initial: S^gap occupied at (0, 0).
        log_f[0 * row_size + 0 * cell_size + s_state] = 0.0;

        // Precompute D-type and I-type state indices.
        let mut d_states: Vec<usize> = Vec::new();
        let mut i_states: Vec<usize> = Vec::new();
        for k in 1..n - 1 {
            match state_types[k] {
                GapStateType::D => d_states.push(k),
                GapStateType::I => i_states.push(k),
                // M and N silently skipped (logF stays at NEG_INF).
                _ => {}
            }
        }

        let mut incoming = vec![NEG_INF; n];

        for d in 0..=d_max {
            for s in 0..=s_max {
                let cell_base = d * row_size + s * cell_size;
                // D-type states: from (d-1, s).
                if d > 0 {
                    let prev_base = (d - 1) * row_size + s * cell_size;
                    for &k in &d_states {
                        for kp in 0..n {
                            incoming[kp] = log_f[prev_base + kp] + log_t[kp * n + k];
                        }
                        log_f[cell_base + k] = log_sum_exp(&incoming);
                    }
                }
                // I-type states: from (d, s-1).
                if s > 0 {
                    let prev_base = d * row_size + (s - 1) * cell_size;
                    for &k in &i_states {
                        for kp in 0..n {
                            incoming[kp] = log_f[prev_base + kp] + log_t[kp * n + k];
                        }
                        log_f[cell_base + k] = log_sum_exp(&incoming);
                    }
                }
                // E^gap: silent collector at same (d, s).
                for kp in 0..n {
                    incoming[kp] = log_f[cell_base + kp] + log_t[kp * n + e_state];
                }
                log_f[cell_base + e_state] = log_sum_exp(&incoming);
            }
        }

        Self {
            d_max,
            s_max,
            num_states: n,
            log_f,
        }
    }

    /// `log Pr(gap block from S^gap to E^gap consumes d D-emissions
    /// and s I-emissions)`.  O(1) lookup after `new(...)`.
    pub fn get_log_prob(&self, d: usize, s: usize) -> f64 {
        assert!(
            d <= self.d_max && s <= self.s_max,
            "block size ({d}, {s}) out of bounds ({}, {})",
            self.d_max,
            self.s_max
        );
        let cell_base = d * (self.s_max + 1) * self.num_states + s * self.num_states;
        self.log_f[cell_base + self.num_states - 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Smallest possible gap block: just `S^gap → E^gap` (no
    /// intermediate states).  `getLogProb(0, 0)` should equal
    /// `log T[S][E]`.
    #[test]
    fn trivial_block() {
        // 2-state HMM: state 0 = S, state 1 = E.
        let log_t = vec![
            // From S:
            NEG_INF, (0.5_f64).ln(), // S→S = 0, S→E = log(0.5)
            // From E:
            NEG_INF, NEG_INF,        // E→S = 0, E→E = 0
        ];
        let types = vec![GapStateType::Start, GapStateType::End];
        let m = TriadGapBlockMatrix::new(&log_t, &types, 0, 0);
        assert!((m.get_log_prob(0, 0) - (0.5_f64).ln()).abs() < 1e-15);
    }

    /// A 3-state block with one D-emitter `s=1`, `d=1`: must consume
    /// exactly one D-emission via the D-emitter then transition to E.
    /// The block prob = T[S][D] · T[D][E].
    #[test]
    fn one_d_emitter() {
        let n = 3;
        let s_state = 0;
        let d_state = 1;
        let e_state = 2;
        let mut log_t = vec![NEG_INF; n * n];
        log_t[s_state * n + d_state] = (0.5_f64).ln();
        log_t[d_state * n + e_state] = (0.25_f64).ln();
        let types = vec![GapStateType::Start, GapStateType::D, GapStateType::End];
        let m = TriadGapBlockMatrix::new(&log_t, &types, 2, 0);
        let lp = m.get_log_prob(1, 0);
        let expected = (0.5_f64 * 0.25_f64).ln();
        assert!(
            (lp - expected).abs() < 1e-12,
            "got {lp}, expected {expected}"
        );
        // At (d, s) = (0, 0) we can ONLY reach E via S→E (which is -∞ here).
        assert_eq!(m.get_log_prob(0, 0), NEG_INF);
        // At (2, 0) we'd need two D-emissions; there's no D→D transition.
        assert_eq!(m.get_log_prob(2, 0), NEG_INF);
    }
}
