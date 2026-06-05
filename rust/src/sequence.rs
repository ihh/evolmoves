//! Sequence + alphabet types, mirroring `ts/sequence.ts`.
//!
//! `SymIndex` is a `u8` here (the TS uses `Integer` which is `number`);
//! u8 is sufficient for protein (`A = 20`) and the few sense-codon
//! variants (`A ≤ 64`).  If a larger alphabet is needed in the future
//! widen to u32.
//!
//! The TS reference's `AlphabetMapping` exposes name→index and
//! observation lookup; for the kernel ports we only need the
//! index-space form, so this module is minimal.

use crate::math::Real;

/// Alphabet character.  Currently a `String` to allow multi-character
/// stop codons etc. (matching TS `AlphSym = string`); kernels never
/// see this — they take `SymIndex` arrays.
pub type AlphSym = String;
pub type Alphabet = Vec<AlphSym>;

pub type SymIndex = u8;
pub type Sequence = Vec<SymIndex>;
pub type SeqLen = u32;

/// Equivalent of TS `createDummyAlphabetMapping`: every symbol maps to
/// itself; observation function is identity-on-residue → singleton in
/// the alphabet's index space.  Useful when callers operate on
/// pre-indexed sequences and just need alphabet size + (optional) name
/// lookup.
pub struct AlphabetMapping {
    pub alphabet: Alphabet,
}

impl AlphabetMapping {
    pub fn new(alphabet: Alphabet) -> Self {
        Self { alphabet }
    }
    #[inline]
    pub fn size(&self) -> usize {
        self.alphabet.len()
    }
}

/// Convert an `(A * A)` row-major matrix slice into the conditional
/// probability table `P(desc | anc)` -- used by the Felsenstein
/// kernel.  Each row should sum to ~1 in linear space (or to `0` in
/// log space when `log` = true), but we don't enforce it here; the
/// caller is responsible.
#[inline]
pub fn row_major_index(i: usize, j: usize, n_cols: usize) -> usize {
    i * n_cols + j
}

/// Marker: bandWidth ∞ in the TS reference is `Infinity` (JS number).
/// In Rust we use `u32::MAX` for the "no cap" sentinel.
pub const BAND_WIDTH_INFINITY: u32 = u32::MAX;

#[inline]
#[allow(dead_code)]
pub(crate) fn log_real_one() -> Real {
    0.0
}
