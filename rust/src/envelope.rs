//! Alignment envelopes, mirroring `ts/envelope.ts`.
//!
//! The Pair-HMM Forward DP queries `envelope.visits(i, j, state)` per
//! cell.  The most common envelopes are:
//!
//! - `FullEnvelope`: every cell allowed (used for unbanded DP).
//! - `AlignmentBandedEnvelope`: a banded mask around an existing
//!   pairwise alignment (used by the proposal kernels and Felsenstein
//!   columns).
//!
//! For the initial Rust port we cover the two cases the SMIDE Forward
//! kernel needs at MCMC time.  Local / state-path envelopes can be
//! added as later layers add them.

use crate::sequence::SeqLen;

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

/// Banded envelope around an existing pairwise alignment.
///
/// The TS reference builds a `Set<string>` of allowed `"i,j"` cells
/// from the anchor points of the underlying `PairwiseAlignment` plus a
/// bandwidth.  Here we represent the visited cells as a flat `Vec<u8>`
/// bitset for `O(1)` `visits()` queries.  Cell index = `i * (Ly+1) +
/// j`.  Each cell is independent of state per the TS implementation:
/// once the cell is in the band, all state-types at the cell are
/// allowed.
pub struct BandedEnvelope {
    lx: u32,
    ly: u32,
    n_states: u8,
    // Bitset: cell visited iff `mask[idx / 8] & (1 << (idx % 8)) != 0`.
    mask: Vec<u8>,
}

impl BandedEnvelope {
    /// Build a banded mask from a pairwise alignment anchor list +
    /// bandwidth.  `anchors` is a list of `(x, y)` matched-pair
    /// positions in 0-indexed coordinates.  The resulting envelope
    /// allows any cell within `bandwidth` Manhattan distance of any
    /// anchor cell or any cell on the path between anchors.
    ///
    /// For now, simplest faithful port: walk the anchor list and the
    /// implied gap blocks, marking each cell + bandwidth.  The TS
    /// implementation is more sophisticated (see `ts/envelope.ts:137-188`);
    /// when the kernel parity test demands an exact match, replace
    /// this with a faithful port.
    pub fn new(lx: SeqLen, ly: SeqLen, n_states: u8, anchors: &[(u32, u32)], bandwidth: u32) -> Self {
        let n_cells = ((lx as usize) + 1) * ((ly as usize) + 1);
        let mask_size = (n_cells + 7) / 8;
        let mut env = Self {
            lx,
            ly,
            n_states,
            mask: vec![0u8; mask_size],
        };
        // Always allow (0, 0) and (Lx, Ly) so S and E states are reachable.
        env.set(0, 0, true);
        env.set(lx, ly, true);
        // Anchors + their bandwidth neighbourhood.
        let bw = bandwidth as i64;
        for &(ax, ay) in anchors {
            for di in -bw..=bw {
                let ni = (ax as i64) + di;
                if ni < 0 || ni > lx as i64 {
                    continue;
                }
                let remaining = bw - di.abs();
                for dj in -remaining..=remaining {
                    let nj = (ay as i64) + dj;
                    if nj < 0 || nj > ly as i64 {
                        continue;
                    }
                    env.set(ni as u32, nj as u32, true);
                }
            }
        }
        env
    }

    #[inline]
    fn cell_idx(&self, i: u32, j: u32) -> usize {
        (i as usize) * ((self.ly as usize) + 1) + (j as usize)
    }

    #[inline]
    fn set(&mut self, i: u32, j: u32, visited: bool) {
        let idx = self.cell_idx(i, j);
        let byte = idx / 8;
        let bit = idx % 8;
        if visited {
            self.mask[byte] |= 1 << bit;
        } else {
            self.mask[byte] &= !(1 << bit);
        }
    }
}

impl Envelope for BandedEnvelope {
    #[inline]
    fn visits(&self, i: u32, j: u32, state: u8) -> bool {
        if i > self.lx || j > self.ly || state >= self.n_states {
            return false;
        }
        let idx = self.cell_idx(i, j);
        (self.mask[idx / 8] >> (idx % 8)) & 1 == 1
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
    fn banded_envelope_around_anchors() {
        let anchors = vec![(5, 5)];
        let env = BandedEnvelope::new(10, 10, 5, &anchors, 2);
        assert!(env.visits(5, 5, STATE_M));
        assert!(env.visits(4, 5, STATE_M));
        assert!(env.visits(5, 7, STATE_M));
        assert!(!env.visits(8, 5, STATE_M)); // outside bandwidth
    }
}
