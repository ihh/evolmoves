//! Alignment envelopes, mirroring `ts/envelope.ts`.
//!
//! The Pair-HMM Forward DP iterates a COORDINATE BAND directly via
//! `Envelope::coord_band()` where one is available (§X4), and falls back to
//! a per-cell `envelope.visits(i, j, state)` test otherwise.  We provide:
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
    /// §X4: the per-row band, when this envelope IS a coordinate band.  `None` (the default) means
    /// the caller must fall back to per-cell `visits()`.
    ///
    /// ⛔ This is the accessor `ts/envelope.ts`'s `coordBounds` was introduced for — its own comment
    /// says it is exposed "so the `coordBounds` (start,end,reach) is exposed to the band-compact /
    /// accelerated Forward".  No such Forward existed on either tier: every enveloped DP masked the
    /// FULL `(lx+1)×(ly+1)` rectangle with a per-cell virtual `visits()`.  MEASURED on BB12029
    /// `nniAlign`, the band these envelopes describe is **3-17 % occupied**, so ~90 % of that work
    /// was on cells that carry no mass.
    fn coord_band(&self) -> Option<CoordBandRef<'_>> {
        None
    }
}

/// §X4: the per-row (`y`) contiguous `x`-ranges of a COORDINATE band, borrowed from the envelope so
/// the Forward DP can iterate the band DIRECTLY instead of testing every cell.
///
/// The per-lane `x`-ranges this describes reproduce [`CoordEnvelope::visits`] EXACTLY:
///   - `M` / `I`: `[begin[y], end[y])`
///   - `D`      : `[begin[y], max(end[y], reach[y]))` — the §X2 trailing-D staircase.
pub struct CoordBandRef<'a> {
    pub begin: &'a [u32],
    pub end: &'a [u32],
    pub reach: &'a [u32],
    pub d_state_index: u8,
    pub n_states: u8,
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
    // §X2: per-row trailing-D reach (= TS `reach[y]`, ts/envelope.ts:106-129).  For the §X1 banded/full
    // envelope every row is `x_max + 1` (⇒ `x < reach[y]` ⟺ the old `x <= x_max`, byte-identical).  A
    // minimal-pins band caps reach at a feeding row to cut the D→I bypass (a DISCONNECTED band).
    pub reach: Vec<u32>,          // length ly+1
    pub x_max: u32,               // max over params_end (= TS `xMax`)
    pub n_states: u8,
    pub d_state_index: u8,        // which state code corresponds to D (= 3 for SMIDE)
}

impl CoordEnvelope {
    /// Construct from explicit per-row ranges.  The caller is
    /// responsible for the connectivity invariants
    /// (`params_begin[0] = 0`, `params_end[ly] = lx + 1`).  §X1-compatible: every row's trailing-D reach
    /// defaults to `x_max + 1` (`x < reach[y]` ⟺ the pre-§X2 `x <= x_max`).
    pub fn new(
        lx: SeqLen,
        ly: SeqLen,
        n_states: u8,
        d_state_index: u8,
        params_begin: Vec<u32>,
        params_end: Vec<u32>,
    ) -> Self {
        let x_max = *params_end.iter().max().unwrap_or(&0);
        let reach = vec![x_max + 1; (ly as usize) + 1];
        Self::with_reach(lx, ly, n_states, d_state_index, params_begin, params_end, reach)
    }

    /// §X2: construct with an EXPLICIT per-row trailing-D reach (the minimal-pins disconnected band).
    pub fn with_reach(
        lx: SeqLen,
        ly: SeqLen,
        n_states: u8,
        d_state_index: u8,
        params_begin: Vec<u32>,
        params_end: Vec<u32>,
        reach: Vec<u32>,
    ) -> Self {
        assert_eq!(params_begin.len(), (ly as usize) + 1);
        assert_eq!(params_end.len(), (ly as usize) + 1);
        assert_eq!(reach.len(), (ly as usize) + 1);
        let x_max = *params_end.iter().max().unwrap_or(&0);
        Self {
            lx,
            ly,
            params_begin,
            params_end,
            reach,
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
            // §X2: trailing-D staircase gated by the per-row reach (ts/envelope.ts:106-129, strict `<`).
            x < self.reach[y as usize] && state == self.d_state_index
        }
    }
    fn lx(&self) -> u32 {
        self.lx
    }
    fn ly(&self) -> u32 {
        self.ly
    }
    /// §X4: a `CoordEnvelope` IS the band — hand out its per-row ranges.
    fn coord_band(&self) -> Option<CoordBandRef<'_>> {
        Some(CoordBandRef {
            begin: &self.params_begin,
            end: &self.params_end,
            reach: &self.reach,
            d_state_index: self.d_state_index,
            n_states: self.n_states,
        })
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

/// §X2: the F2.10 minimal-realign (minimal-pins) envelope — a DISCONNECTED per-row (begin,end,reach) band
/// that PINS each cross-topology-persistent column to a width-one match cell, with the feeding row capped so
/// the only entry to the pin is the diagonal M (the D→I bypass is cut).  Line-for-line port of
/// `ts/envelope.ts:265-316` onto the Rust `None = full` convention.  `pins` are `[xPos, yPos]` 0-based cells
/// (m on the x-axis = Lx, x on the y-axis = Ly — the §X1 axis orientation).  On empty/invalid pins it FALLS
/// BACK to the §X1 banded (finite `band_width`, via `guide_pairs`) / full (`Infinity` ⇒ `None`) envelope, so
/// an un-pinning frame is byte-identical to §X1.
pub fn make_minimal_realign_band(
    lx: SeqLen,
    ly: SeqLen,
    n_states: u8,
    d_state_index: u8,
    guide_pairs: Option<&[[u32; 2]]>,
    band_width: f64,
    pins: &[[u32; 2]],
) -> Option<CoordEnvelope> {
    // Fallback = exactly what §X1's band_env would produce (banded when finite, full ⇒ None).
    let fallback = || -> Option<CoordEnvelope> {
        if band_width.is_finite() {
            let g = guide_pairs.unwrap_or(&[]);
            let pair_xs: Vec<u32> = g.iter().map(|p| p[0]).collect();
            let pair_ys: Vec<u32> = g.iter().map(|p| p[1]).collect();
            Some(make_alignment_banded_envelope(lx, ly, n_states, d_state_index, &pair_xs, &pair_ys, band_width.round() as u32))
        } else {
            None
        }
    };
    if pins.is_empty() {
        return fallback();
    }
    // VALIDATE (ts:273-277): strictly increasing in BOTH coords + in-range; else demote the whole set.
    let (mut px, mut py): (i64, i64) = (-1, -1);
    for p in pins {
        let (xp, yp) = (p[0] as i64, p[1] as i64);
        if xp <= px || yp <= py || xp >= lx as i64 || yp >= ly as i64 {
            return fallback();
        }
        px = xp;
        py = yp;
    }
    // CENTERLINE f[y], y=0..=ly, interpolated between [...pins, (lx,ly)] — same arithmetic as the banded build.
    let mut f: Vec<f64> = vec![0.0];
    let (mut cx, mut cy): (u32, u32) = (0, 0);
    let n_pins = pins.len();
    for k in 0..=n_pins {
        let (x_next, y_next) = if k < n_pins { (pins[k][0], pins[k][1]) } else { (lx, ly) };
        let (x_prev, y_prev) = (cx, cy);
        cx = x_next;
        while cy < y_next {
            cy += 1;
            let dy = (cy - y_prev) as f64;
            let dy_total = (y_next - y_prev) as f64;
            let dx_total = (x_next as i64 - x_prev as i64) as f64;
            f.push((x_prev as f64) + (dy * dx_total) / dy_total);
        }
    }
    // PASS 1 — free rows (band around the centerline; K=Infinity ⇒ full width).
    let half_bw = band_width / 2.0;
    let mut begin = Vec::with_capacity((ly as usize) + 1);
    let mut end = Vec::with_capacity((ly as usize) + 1);
    let mut reach = Vec::with_capacity((ly as usize) + 1);
    for yy in 0..=ly {
        if !band_width.is_finite() {
            begin.push(0u32);
            end.push(lx + 1);
            reach.push(lx + 1);
        } else {
            let fy = f[yy as usize];
            let b = ((fy - half_bw).ceil()).max(0.0) as u32;
            let upper = (fy + half_bw).floor() + 1.0;
            let mut e = if upper > (lx + 1) as f64 { lx + 1 } else if upper < 0.0 { 0 } else { upper as u32 };
            if e <= b {
                e = b + 1;
            }
            begin.push(b);
            end.push(e);
            reach.push(lx + 1);
        }
    }
    // PASS 2 — pin rows: width-one band at (a,b) = (xPos+1, yPos+1) (the +1 bridges 0-based seqpos → DP cell).
    for p in pins {
        let a = p[0] + 1;
        let b = (p[1] + 1) as usize;
        begin[b] = a;
        end[b] = a + 1;
        reach[b] = lx + 1;
    }
    // PASS 3 — feeding rows (b-1 = yPos): MIN-compose begin≤a-1, end≤a, reach≤a ⇒ cut the D→I bypass so only
    // the diagonal M from (a-1,b-1) enters the pin.
    for p in pins {
        let a = p[0] + 1;
        let fr = p[1] as usize;
        begin[fr] = begin[fr].min(a - 1);
        end[fr] = end[fr].min(a);
        reach[fr] = reach[fr].min(a);
    }
    // CONNECTIVITY (ts:313-314).
    begin[0] = 0;
    reach[ly as usize] = lx + 1;
    Some(CoordEnvelope::with_reach(lx, ly, n_states, d_state_index, begin, end, reach))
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

    /// ★★ **W12 port of `ts/__tests__/envelope.test.ts` — the two CONNECTIVITY regressions.**
    ///
    /// ⛔ The connectivity enforcement exists in this file (`params_begin[0] = 0`,
    /// `params_end[ly] = lx + 1`), with a comment citing the reference lines it came from. ✔ Measured:
    /// **no test asserted it.** The four tests above cover in-band membership on well-behaved guides;
    /// none constructs the shapes those two lines were ADDED for, so deleting them would be caught by
    /// nothing — and the symptom is not a wrong number but a BROKEN TRACEBACK: an unreachable
    /// `(Lx, Ly)` leaves the Forward DP with no path to `E`.
    ///
    /// Both fixtures are the reference's own, and both are real historical bugs rather than invented
    /// edge cases:
    ///
    /// * **a SKEWED trailing region.** When the last guide pair is far from `(Lx, Ly)` and the tail is
    ///   lopsided (1 insert against 23 deletes), the linear-interpolation curve `f(y)` misses the
    ///   endpoint and `xend(Ly) < Lx + 1`. This is the long-SBC AlignSubtree traceback failure.
    /// * **an EMPTY guide with `Ly = 0`.** The `while y < y_next` loop never iterates, so `f` holds
    ///   only its initial entry, the band stays centred at `x = 0`, and the cells near `(Lx, 0)` fall
    ///   outside the envelope. The descendant having zero residues is an ordinary state, not a
    ///   pathological one.
    #[test]
    fn the_banded_envelope_stays_connected_on_a_skewed_tail_and_an_empty_guide() {
        // ── (1) SKEWED TRAILING REGION. Guide [(3,0), (4,1), (5,7)]; Lx=29, Ly=8, bandwidth 20.
        //        From (5,7) to (29,8) the tail is 1 insert and 23 deletes.
        let (lx, ly) = (29u32, 8u32);
        let env = make_alignment_banded_envelope(lx, ly, 5, STATE_D, &[3, 4, 5], &[0, 1, 7], 20);
        assert!(
            (0..5u8).any(|s| env.visits(lx, ly, s)),
            "the alignment endpoint ({lx},{ly}) is unreachable in EVERY state — the Forward DP cannot \
             reach E, which is the long-SBC traceback failure this fixture reproduces"
        );
        // The D-state escape specifically is what walks x to Lx along y = Ly.
        assert!(
            env.visits(lx, ly, STATE_D),
            "the D-state escape must cover ({lx},{ly}) so x can walk out along y=Ly by deletions"
        );

        // ── (2) EMPTY GUIDE, Ly = 0 — the descendant has no residues at all.
        let lx0 = 13u32;
        let env0 = make_alignment_banded_envelope(lx0, 0, 5, STATE_D, &[], &[], 20);
        assert!(
            (0..5u8).any(|s| env0.visits(lx0, 0, s)),
            "the corner ({lx0},0) is unreachable with an empty guide — the band stayed centred at x=0"
        );
        // ⛔ And the whole deletion walk must be inside, not just the corner: reaching (Lx,0) is
        //    useless if the cells leading to it are out of band.
        for x in 1..=lx0 {
            assert!(
                env0.visits(x, 0, STATE_D),
                "x={x} on the y=0 deletion walk falls outside the envelope"
            );
        }

        // ⛔ NON-VACUITY: the envelope must still EXCLUDE something, or "everything is reachable" is
        //    passing because the band degenerated to the full rectangle — which would make the two
        //    assertions above meaningless while silently costing O(Lx*Ly) work.
        let narrow = make_alignment_banded_envelope(20, 20, 5, STATE_D, &[0, 1, 2], &[0, 1, 2], 2);
        assert!(
            !narrow.visits(20, 0, STATE_M),
            "a width-2 band around a diagonal guide must not admit the far off-diagonal corner"
        );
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
    // ========================================================================
    // ★★ W12 port of `ts/__tests__/envelope.test.ts`'s `LocalAlignmentEnvelope` block.
    //
    // ✔ MEASURED 2026-12-01: `LocalAlignmentEnvelope` has **ZERO test callers** anywhere under
    // `rust/src` or `rust/tests`. The module's five existing tests cover `FullEnvelope`,
    // `CoordEnvelope`, the banded builder and `StatePathEnvelope` — every envelope EXCEPT this one.
    //
    // ⛔ It is the envelope that makes a LOCAL realign possible: inside the box it defers to a band,
    // outside it to the carried state path. A boundary error does not crash — it silently changes
    // WHICH alignments the Forward can reach, which changes the proposal's support and therefore the
    // reverse density that is supposed to match it.
    // ========================================================================

    /// A SMIDE state-path envelope over a pure-match path of the given length.
    fn match_path_envelope(n: u32) -> StatePathEnvelope {
        let mut path = vec![STATE_S];
        path.extend(std::iter::repeat(STATE_M).take(n as usize));
        path.push(STATE_E);
        // index: S=0, M=1, I=2, D=3, E=4
        StatePathEnvelope::new(
            n,
            n,
            5,
            &path,
            &[false, true, false, false, false],
            &[false, false, true, false, false],
            &[false, false, false, true, false],
        )
    }

    /// **TS block: "LocalAlignmentEnvelope visits and iterator".**
    ///
    /// ★ The property that actually matters is the DISPATCH: inside the half-open box `[x1,x2)×[y1,y2)`
    /// the answer comes from the BAND (in box-local coordinates), outside it from the state path. The
    /// coordinate SHIFT is the part a port gets wrong — and a test using `x1 = y1 = 0` cannot see it,
    /// because then local and global coordinates coincide.
    #[test]
    fn the_local_envelope_dispatches_to_the_band_inside_the_box_and_the_path_outside() {
        let (lx, ly) = (12u32, 12u32);
        let (x1, y1, x2, y2) = (4u32, 4u32, 9u32, 9u32);

        // A band over the BOX-LOCAL 5×5 region, built from a diagonal guide.
        let guide_x: Vec<u32> = (1..=5).collect();
        let guide_y: Vec<u32> = (1..=5).collect();
        // ⚠ `CoordEnvelope` is not `Clone`, so the reference band is built twice from the same
        //    arguments rather than cloned — the builder is deterministic, which the in-box comparison
        //    below relies on and which the two existing banded tests already establish.
        let band = make_alignment_banded_envelope(5, 5, 5, STATE_D, &guide_x, &guide_y, 3);
        let band_ref = make_alignment_banded_envelope(5, 5, 5, STATE_D, &guide_x, &guide_y, 3);
        let path = match_path_envelope(lx);
        let env = LocalAlignmentEnvelope::new(lx, ly, 5, x1, y1, x2, y2, band, path);

        // ⛔ NON-VACUITY FIRST: the box offset must be NON-ZERO, or local == global and the shift is
        //    untested. ✔ This is why `x1 = y1 = 4` rather than 0.
        assert!(x1 > 0 && y1 > 0, "the box starts at the origin — the coordinate shift is untested");

        // INSIDE the box: the answer must equal the band's answer at the SHIFTED coordinate.
        let mut inside_checked = 0usize;
        for x in x1..x2 {
            for y in y1..y2 {
                for &st in &[STATE_M, STATE_I, STATE_D] {
                    assert_eq!(
                        env.visits(x, y, st),
                        band_ref.visits(x - x1, y - y1, st),
                        "inside the box at ({x},{y},{st}) the local envelope disagrees with the band at \
                         ({},{},{st}) — the box-local coordinate shift is wrong",
                        x - x1,
                        y - y1
                    );
                    inside_checked += 1;
                }
            }
        }
        assert!(inside_checked > 50, "only {inside_checked} in-box cells checked");

        // OUTSIDE the box: the answer must equal the state path's.
        let outside = match_path_envelope(lx);
        let mut outside_checked = 0usize;
        let mut outside_visited = 0usize;
        for x in 0..=lx {
            for y in 0..=ly {
                let in_box = x >= x1 && x < x2 && y >= y1 && y < y2;
                if in_box {
                    continue;
                }
                let got = env.visits(x, y, STATE_M);
                assert_eq!(
                    got,
                    outside.visits(x, y, STATE_M),
                    "outside the box at ({x},{y}) the local envelope disagrees with the state path"
                );
                outside_checked += 1;
                if got {
                    outside_visited += 1;
                }
            }
        }
        assert!(outside_checked > 100, "only {outside_checked} out-of-box cells checked");
        // ⛔ NON-VACUITY: some out-of-box cell must be VISITED, or "it defers to the path" is being
        //    confirmed by a path that visits nothing.
        assert!(outside_visited > 0, "the state path visits NO out-of-box cell");

        // ⛔ And the two halves must genuinely DISAGREE somewhere, or the dispatch is unobservable.
        let differs = (x1..x2)
            .flat_map(|x| (y1..y2).map(move |y| (x, y)))
            .any(|(x, y)| band_ref.visits(x - x1, y - y1, STATE_M) != outside.visits(x, y, STATE_M));
        assert!(
            differs,
            "the band and the state path agree on every in-box cell — the dispatch cannot be observed"
        );

        // An out-of-range state is refused regardless of position.
        assert!(!env.visits(x1, y1, 5), "a state index at n_states was accepted");
        assert_eq!(env.lx(), lx);
        assert_eq!(env.ly(), ly);
    }


    // ========================================================================
    // ★★ W12 port of `ts/__tests__/minimal-envelope-pins.test.ts` — `make_minimal_realign_band`.
    //
    // ⛔ The one envelope whose pins are DB-LOAD-BEARING. The F2.10 minimal-realign envelope confines
    // the forward sampler AND the reverse density, and the support-restriction lemma makes that
    // DB-preserving only because the SAME pin set is applied to both. A pin set that confined
    // asymmetrically would not reject proposals — it would change the stationary law.
    //
    // ✔ The existing module covers `FullEnvelope`, `CoordEnvelope`'s D-extension,
    // `make_alignment_banded_envelope` and `StatePathEnvelope`, and NOTHING for this one.
    // ========================================================================

    /// **A pin forces a WIDTH-ONE row, and the feeding row below it is cut to the diagonal.**
    ///
    /// ⛔ The two passes are a pair and neither alone is the pin. Pass 2 makes the pinned cell the only
    /// one in its row; pass 3 cuts the `D→I` bypass in the row BELOW, so the only way into the pin is
    /// the diagonal `M`. Without pass 3 the sampler could still reach the pinned cell through an
    /// insert-then-delete detour, which is exactly the realignment the pin exists to forbid.
    #[test]
    fn a_pin_forces_a_width_one_row_and_cuts_the_bypass_in_the_row_below() {
        let (lx, ly) = (8u32, 8u32);
        let pins = [[3u32, 3u32]];
        let env = make_minimal_realign_band(lx, ly, 5, 3, None, f64::INFINITY, &pins)
            .expect("a pinned band must be a CoordEnvelope even at an infinite band width");

        // The pin's DP cell is (x+1, y+1) = (4,4): visited, and its row-neighbours are not.
        assert!(env.visits(4, 4, 1), "the pinned cell (4,4) is not visited");
        for x in [0u32, 1, 2, 3, 5, 6, 7, 8] {
            assert!(!env.visits(x, 4, 1), "row 4 also admits x={x} — the pin is not width-one");
        }
        // The FEEDING row y=3 is cut at a-1 = 3: cells beyond that are gone, so no D→I detour reaches
        // the pin from the right.
        assert!(env.visits(3, 3, 1), "the diagonal predecessor (3,3) is not visited");
        for x in [4u32, 5, 6, 7, 8] {
            assert!(!env.visits(x, 3, 1), "feeding row 3 still admits x={x} — the bypass is open");
        }
        // ⛔ NON-VACUITY: an UNPINNED row must still be wide, or the envelope is confined everywhere and
        //    "the pin confines" says nothing.
        let wide = (0..=lx).filter(|&x| env.visits(x, 6, 1)).count();
        assert!(wide > 3, "unpinned row 6 admits only {wide} cells — the whole envelope is confined");
    }

    /// **An INVALID pin set demotes the WHOLE set to the fallback — it is never partially applied.**
    ///
    /// ⛔ All-or-nothing is the DB-relevant property. The pins are resolved per frame on both the
    /// forward and reverse legs; if an out-of-range or non-monotone pin were silently DROPPED, the two
    /// legs could resolve different subsets of the same nominal pin set and the restriction would stop
    /// being symmetric. ⚠ And at an infinite band width the fallback is `None` — the FULL envelope —
    /// so a demotion is observable as "no confinement at all", not as a slightly wider band.
    #[test]
    fn an_invalid_pin_demotes_the_entire_set_rather_than_being_dropped() {
        let (lx, ly) = (8u32, 8u32);
        // Valid: strictly increasing in both coords and in range.
        assert!(make_minimal_realign_band(lx, ly, 5, 3, None, f64::INFINITY, &[[2, 2], [5, 5]]).is_some());
        // Each of these is rejected, and the VALID companion pin goes with it.
        for bad in [
            vec![[5u32, 5u32], [2, 2]],  // not increasing in x or y
            vec![[2u32, 2u32], [5, 2]],  // not increasing in y
            vec![[2u32, 2u32], [2, 5]],  // not increasing in x
            vec![[2u32, 2u32], [8, 5]],  // x out of range (x >= lx)
            vec![[2u32, 2u32], [5, 8]],  // y out of range (y >= ly)
        ] {
            assert!(
                make_minimal_realign_band(lx, ly, 5, 3, None, f64::INFINITY, &bad).is_none(),
                "pin set {bad:?} was accepted"
            );
        }
        // An EMPTY pin set is the fallback by definition, not an error.
        assert!(make_minimal_realign_band(lx, ly, 5, 3, None, f64::INFINITY, &[]).is_none());
    }

    /// **At a FINITE band width the fallback is the ordinary banded envelope, and the pins CONFINE it
    /// further.**
    ///
    /// ⚠ This is what distinguishes the minimal envelope from the §X1 band: it must be a SUBSET. A
    /// pinned envelope that admitted a cell the band alone rejects would widen the support on one leg,
    /// which is the asymmetry the lemma forbids.
    #[test]
    fn the_pinned_envelope_is_a_subset_of_the_band_it_falls_back_to() {
        let (lx, ly) = (10u32, 10u32);
        let guide: Vec<[u32; 2]> = (0..10).map(|i| [i, i]).collect();
        let band = make_minimal_realign_band(lx, ly, 5, 3, Some(&guide), 6.0, &[])
            .expect("a finite band width must give a CoordEnvelope");
        let pinned = make_minimal_realign_band(lx, ly, 5, 3, Some(&guide), 6.0, &[[4, 4]])
            .expect("the pinned build must also be a CoordEnvelope");

        let mut strictly_fewer = 0usize;
        for y in 0..=ly {
            for x in 0..=lx {
                if pinned.visits(x, y, 1) {
                    assert!(band.visits(x, y, 1), "the pinned envelope admits ({x},{y}) that the band rejects");
                } else if band.visits(x, y, 1) {
                    strictly_fewer += 1;
                }
            }
        }
        // ⛔ NON-VACUITY: the pin must actually REMOVE cells, or "subset" is satisfied by equality.
        assert!(strictly_fewer > 0, "the pin removed no cells from the band");
    }
}
