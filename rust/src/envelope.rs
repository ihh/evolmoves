//! Alignment envelopes, mirroring `ts/envelope.ts`.
//!
//! The Pair-HMM Forward DP queries `envelope.visits(i, j, state)` per
//! cell.  We provide:
//!
//! - `FullEnvelope`: every cell allowed (used for unbanded DP).
//! - `CoordEnvelope`: per-row `[begin, end)` range, with an extension
//!   beyond `end` that allows D-type states (matches
//!   `ts/envelope.ts:92-103`).
//! - `AlignmentBandedEnvelope::new(...)`: build a `CoordEnvelope` from
//!   a guide pairwise alignment + bandwidth, mirroring
//!   `ts/envelope.ts:137-166`.
//! - `StatePathEnvelope`: membership over `(i, j, state)` cells visited
//!   by a state path.
//! - `LocalAlignmentEnvelope::new(...)`: a shifted CoordEnvelope on a
//!   sub-region with a StatePathEnvelope outside (matches
//!   `ts/envelope.ts:188-199`).
//!
//! For each envelope, `visits()` mirrors the TS reference at f64
//! precision; the Rust port is bit-equivalent.

use crate::sequence::SeqLen;
use std::collections::HashSet;

/// SMIDE state indices, matching `ts/smide.ts:14-21`:
/// `SmideStateS = 0, M = 1, I = 2, D = 3, E = 4`.
pub const STATE_S: u8 = 0;
pub const STATE_M: u8 = 1;
pub const STATE_I: u8 = 2;
pub const STATE_D: u8 = 3;
pub const STATE_E: u8 = 4;

/// Trait for any envelope.  The Forward kernel calls
/// `envelope.visits(i, j, state)` per cell.  Returning `false` means
/// the cell is masked out (treated as `-∞`).
pub trait Envelope: Sync {
    fn visits(&self, i: u32, j: u32, state: u8) -> bool;
    fn lx(&self) -> u32;
    fn ly(&self) -> u32;
}

/// Full envelope: every cell in `[0, Lx] × [0, Ly]` for every state is
/// visited.  Used when the chain wants the unbanded DP.
pub struct FullEnvelope {
    lx: u32,
    ly: u32,
    n_states: u8,
}

impl FullEnvelope {
    pub fn new(lx: SeqLen, ly: SeqLen, n_states: u8) -> Self {
        Self {
            lx,
            ly,
            n_states,
        }
    }
}

impl Envelope for FullEnvelope {
    #[inline]
    fn visits(&self, i: u32, j: u32, state: u8) -> bool {
        i <= self.lx && j <= self.ly && state < self.n_states
    }
    fn lx(&self) -> u32 {
        self.lx
    }
    fn ly(&self) -> u32 {
        self.ly
    }
}

/// Coordinate-based envelope: per `y` row, the cell `(x, y)` is allowed
/// when `params_begin[y] <= x < params_end[y]`.  For `x >= params_end[y]`
/// (beyond the row's range) the cell is still allowed iff `state` is a
/// D-type state and `x <= x_max` — this lets the trailing run of deletes
/// in the original alignment continue past the band.
///
/// Mirrors `ts/envelope.ts:CoordEnvelope` at line 92.
pub struct CoordEnvelope {
    pub lx: u32,
    pub ly: u32,
    pub params_begin: Vec<u32>,   // length ly+1
    pub params_end: Vec<u32>,     // length ly+1
    pub x_max: u32,               // max over params_end (= TS `xMax`)
    pub n_states: u8,
    pub d_state_index: u8,        // which state code corresponds to D (= 3 for SMIDE)
}

impl CoordEnvelope {
    /// Construct from explicit per-row ranges.  The caller is
    /// responsible for the connectivity invariants
    /// (`params_begin[0] = 0`, `params_end[ly] = lx + 1`).
    pub fn new(
        lx: SeqLen,
        ly: SeqLen,
        n_states: u8,
        d_state_index: u8,
        params_begin: Vec<u32>,
        params_end: Vec<u32>,
    ) -> Self {
        assert_eq!(params_begin.len(), (ly as usize) + 1);
        assert_eq!(params_end.len(), (ly as usize) + 1);
        let x_max = *params_end.iter().max().unwrap_or(&0);
        Self {
            lx,
            ly,
            params_begin,
            params_end,
            x_max,
            n_states,
            d_state_index,
        }
    }
}

impl Envelope for CoordEnvelope {
    #[inline]
    fn visits(&self, x: u32, y: u32, state: u8) -> bool {
        if (y as usize) >= self.params_begin.len() || state >= self.n_states {
            return false;
        }
        let begin = self.params_begin[y as usize];
        let end = self.params_end[y as usize];
        if x < end {
            x >= begin
        } else {
            x <= self.x_max && state == self.d_state_index
        }
    }
    fn lx(&self) -> u32 {
        self.lx
    }
    fn ly(&self) -> u32 {
        self.ly
    }
}

/// Build an `AlignmentBandedEnvelope` from a guide alignment + bandwidth.
///
/// `pair_xs`, `pair_ys` are parallel arrays of the matched-pair positions
/// (0-indexed, ascending in both axes).  Mirrors
/// `ts/envelope.ts:AlignmentBandedEnvelope` line 137.
pub fn make_alignment_banded_envelope(
    lx: SeqLen,
    ly: SeqLen,
    n_states: u8,
    d_state_index: u8,
    pair_xs: &[u32],
    pair_ys: &[u32],
    bandwidth: u32,
) -> CoordEnvelope {
    assert_eq!(pair_xs.len(), pair_ys.len());

    // Interpolation function `f` indexed by y; f[0] = 0 to start.
    // Walk every (xPrev, yPrev) -> (xNext, yNext) segment and linearly
    // interpolate y across `[yPrev + 1, yNext]`.
    let mut f: Vec<f64> = vec![0.0];
    let mut x: u32 = 0;
    let mut y: u32 = 0;

    // The TS reference appends `[Lx, Ly]` as the final virtual anchor.
    // We do the same.
    let n_pairs = pair_xs.len();
    for k in 0..=n_pairs {
        let (x_next, y_next) = if k < n_pairs {
            (pair_xs[k], pair_ys[k])
        } else {
            (lx, ly)
        };
        let x_prev = x;
        let y_prev = y;
        x = x_next;
        while y < y_next {
            y += 1;
            let dy = (y - y_prev) as f64;
            let dy_total = (y_next - y_prev) as f64;
            let dx_total = (x_next as i64 - x_prev as i64) as f64;
            let v = (x_prev as f64) + (dy * dx_total) / dy_total;
            f.push(v);
        }
    }

    // Per-y compute [begin, end).
    let half_bw = (bandwidth as f64) / 2.0;
    let mut params_begin = Vec::with_capacity((ly as usize) + 1);
    let mut params_end = Vec::with_capacity((ly as usize) + 1);
    for yy in 0..=ly {
        let fy = f[yy as usize];
        let begin = ((fy - half_bw).ceil()).max(0.0) as u32;
        // Upper: `floor(fy + bw/2) + 1`, clamped to `lx + 1`.
        let upper_f = (fy + half_bw).floor() + 1.0;
        let end = if upper_f > (lx + 1) as f64 {
            lx + 1
        } else if upper_f < 0.0 {
            0
        } else {
            upper_f as u32
        };
        params_begin.push(begin);
        params_end.push(end);
    }

    // Enforce connectivity (see `ts/envelope.ts:163-164`):
    // xbegin(0) = 0 and xend(Ly) = Lx + 1 so the DP can reach (0, 0)
    // and (Lx, Ly) regardless of the guide alignment's shape.
    params_begin[0] = 0;
    params_end[ly as usize] = lx + 1;

    CoordEnvelope::new(lx, ly, n_states, d_state_index, params_begin, params_end)
}

/// Envelope built from a state path: the set of `(i, j, state)` cells
/// the path visits.  Mirrors `ts/envelope.ts:StatePathEnvelope` line 36.
pub struct StatePathEnvelope {
    pub lx: u32,
    pub ly: u32,
    pub n_states: u8,
    pub cells: HashSet<(u32, u32, u8)>,
}

impl StatePathEnvelope {
    /// Build from a state path.  Each step `state` advances `(i, j)`
    /// by `(d_x, d_y)` according to the state type:
    /// - M: `(+1, +1)`
    /// - I: `(0, +1)`
    /// - D: `(+1, 0)`
    /// - others (S, E): `(0, 0)`
    ///
    /// The cell visited at each step is `(i_after, j_after, state)`.
    ///
    /// `state_type_codes[s]` should give the per-state type:
    /// `0 = S/other, 1 = M, 2 = I, 3 = D, 4 = E` (the actual codes
    /// don't need to match SMIDE state ids; only the transitions
    /// (advance vs. not) come out of it).  For the SMIDE case use
    /// `state_path_envelope_smide_with_lengths` for convenience.
    pub fn new(
        lx: SeqLen,
        ly: SeqLen,
        n_states: u8,
        state_path: &[u8],
        state_is_match: &[bool], // per state index
        state_is_insert: &[bool],
        state_is_delete: &[bool],
    ) -> Self {
        let mut cells: HashSet<(u32, u32, u8)> = HashSet::with_capacity(state_path.len());
        let mut i: u32 = 0;
        let mut j: u32 = 0;
        for &s in state_path {
            let idx = s as usize;
            if idx < state_is_match.len() && state_is_match[idx] {
                i += 1;
                j += 1;
            } else if idx < state_is_insert.len() && state_is_insert[idx] {
                j += 1;
            } else if idx < state_is_delete.len() && state_is_delete[idx] {
                i += 1;
            }
            cells.insert((i, j, s));
        }
        Self {
            lx,
            ly,
            n_states,
            cells,
        }
    }
}

impl Envelope for StatePathEnvelope {
    #[inline]
    fn visits(&self, i: u32, j: u32, state: u8) -> bool {
        if i > self.lx || j > self.ly || state >= self.n_states {
            return false;
        }
        self.cells.contains(&(i, j, state))
    }
    fn lx(&self) -> u32 {
        self.lx
    }
    fn ly(&self) -> u32 {
        self.ly
    }
}

/// Local envelope: inside the sub-region `[x1, x2) × [y1, y2)` apply a
/// shifted `CoordEnvelope`; outside, fall back to a `StatePathEnvelope`
/// on the (full-Lx, full-Ly) most-probable-state-path of the guide.
/// Mirrors `ts/envelope.ts:LocalAlignmentEnvelope` line 188.
pub struct LocalAlignmentEnvelope {
    pub lx: u32,
    pub ly: u32,
    pub n_states: u8,
    pub x1: u32,
    pub y1: u32,
    pub x2: u32,
    pub y2: u32,
    pub banded: CoordEnvelope,
    pub state_path: StatePathEnvelope,
}

impl LocalAlignmentEnvelope {
    pub fn new(
        lx: SeqLen,
        ly: SeqLen,
        n_states: u8,
        x1: u32,
        y1: u32,
        x2: u32,
        y2: u32,
        banded: CoordEnvelope,
        state_path: StatePathEnvelope,
    ) -> Self {
        Self {
            lx,
            ly,
            n_states,
            x1,
            y1,
            x2,
            y2,
            banded,
            state_path,
        }
    }
}

impl Envelope for LocalAlignmentEnvelope {
    #[inline]
    fn visits(&self, x: u32, y: u32, state: u8) -> bool {
        if state >= self.n_states {
            return false;
        }
        if x >= self.x1 && x < self.x2 && y >= self.y1 && y < self.y2 {
            self.banded.visits(x - self.x1, y - self.y1, state)
        } else {
            self.state_path.visits(x, y, state)
        }
    }
    fn lx(&self) -> u32 {
        self.lx
    }
    fn ly(&self) -> u32 {
        self.ly
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_envelope_visits_in_range() {
        let env = FullEnvelope::new(10, 8, 5);
        assert!(env.visits(0, 0, STATE_M));
        assert!(env.visits(10, 8, STATE_E));
        assert!(!env.visits(11, 0, STATE_M));
        assert!(!env.visits(0, 9, STATE_M));
    }

    #[test]
    fn coord_envelope_d_state_extension() {
        // ly = 2, params: y=0 → [0, 5), y=1 → [1, 6), y=2 → [2, 11) (= lx+1)
        let env = CoordEnvelope::new(
            10,
            2,
            5,
            STATE_D,
            vec![0, 1, 2],
            vec![5, 6, 11],
        );
        assert!(env.visits(0, 0, STATE_M));
        assert!(env.visits(4, 0, STATE_M));
        assert!(!env.visits(5, 0, STATE_M));   // 5 == end → only D allowed
        assert!(env.visits(5, 0, STATE_D));     // D extension
        assert!(env.visits(10, 0, STATE_D));    // x_max = 11, condition x ≤ x_max
        assert!(env.visits(11, 0, STATE_D));    // 11 ≤ x_max
        assert!(!env.visits(12, 0, STATE_D));   // 12 > x_max
    }

    #[test]
    fn banded_envelope_diagonal_alignment() {
        // Guide: 5x5 diagonal alignment, pairs (0,0), (1,1), (2,2), (3,3), (4,4).
        let xs = vec![0, 1, 2, 3, 4];
        let ys = vec![0, 1, 2, 3, 4];
        let env = make_alignment_banded_envelope(5, 5, 5, STATE_D, &xs, &ys, 2);
        // (0,0), (1,1), ... should be in the band.
        for y in 0..=5u32 {
            // f[y] = y exactly for diagonal anchors with lx == ly.
            // begin = max(0, ceil(y - 1)) = max(0, y - 1)
            // end   = min(lx+1, floor(y + 1) + 1) = min(6, y + 2)
            // Connectivity overrides: params_begin[0] = 0, params_end[5] = 6
            for x in 0..=5u32 {
                let in_band = if y == 0 {
                    x < 2  // begin=0, end=2
                } else if y == 5 {
                    x >= 4 && x < 6  // begin=4, end=6 (connectivity)
                } else {
                    x >= y - 1 && x < y + 2
                };
                assert_eq!(
                    env.visits(x, y, STATE_M),
                    in_band,
                    "x={x}, y={y} M visits mismatch"
                );
            }
        }
    }

    #[test]
    fn state_path_envelope_simple_match_path() {
        // Path: M M M (three matches from (0,0) -> (3,3))
        // SMIDE: M=1, I=2, D=3.
        let path = vec![STATE_M, STATE_M, STATE_M];
        let is_match = vec![false, true, false, false, false];
        let is_insert = vec![false, false, true, false, false];
        let is_delete = vec![false, false, false, true, false];
        let env = StatePathEnvelope::new(3, 3, 5, &path, &is_match, &is_insert, &is_delete);
        // Visited cells: (1,1,M), (2,2,M), (3,3,M).
        assert!(env.visits(1, 1, STATE_M));
        assert!(env.visits(2, 2, STATE_M));
        assert!(env.visits(3, 3, STATE_M));
        assert!(!env.visits(1, 1, STATE_I));
        assert!(!env.visits(0, 0, STATE_M));
    }
}
