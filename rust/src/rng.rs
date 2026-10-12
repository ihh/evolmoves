//! MT19937 Mersenne Twister — BYTE-COMPATIBLE with the npm `mersennetwister`
//! package (`ts/rng.ts` `mersenneTwisterRNG`/`seededRNG`), so the Rust engine
//! draws the IDENTICAL f64 stream as the TS reference for a given integer seed
//! (doc/plans/rust-port.md §6/§10 — one RNG, one call order).
//!
//! Port of `node_modules/mersennetwister/src/MersenneTwister.js`: standard
//! `init_genrand` seeding, the 624-word twist (`M=397`, `MATRIX_A=0x9908b0df`),
//! the standard tempering, and `random() = int32() * (1/2³²)` ([0,1), 32-bit).
//! All state arithmetic is `u32` wrapping, reproducing the JS `>>> 0` / `ToInt32`
//! semantics exactly (each op is mod 2³², a ring homomorphism, so the split
//! 16×16 multiply matches bit-for-bit).

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER_MASK: u32 = 0x8000_0000;
const LOWER_MASK: u32 = 0x7fff_ffff;

/// MT19937 state.  Construct with [`MersenneTwister::new`] (an integer seed).
#[derive(Clone)]
pub struct MersenneTwister {
    mt: [u32; N],
    mti: usize,
}

impl MersenneTwister {
    /// Seed from an unsigned 32-bit integer, matching the npm constructor
    /// (`new MersenneTwister(seed)` → `this.seed(seed)`).
    pub fn new(seed: u32) -> Self {
        let mut m = MersenneTwister { mt: [0u32; N], mti: N + 1 };
        m.set_seed(seed);
        m
    }

    fn set_seed(&mut self, seed: u32) {
        self.mt[0] = seed;
        for i in 1..N {
            let prev = self.mt[i - 1];
            let s = prev ^ (prev >> 30);
            // (((((s & 0xffff0000) >> 16) * 1812433253) << 16) + (s & 0xffff) * 1812433253) + i,
            // all mod 2^32 — the JS 16×16 split multiply (avoids the JS 32-bit float-mult overflow).
            let hi = ((s & 0xffff_0000) >> 16).wrapping_mul(1_812_433_253);
            let lo = (s & 0x0000_ffff).wrapping_mul(1_812_433_253);
            self.mt[i] = (hi << 16).wrapping_add(lo).wrapping_add(i as u32);
        }
        self.mti = N; // after the loop the JS `mti` equals N
    }

    /// §I1 R8 — the exact MT19937 stream position as TS `rng.ts saveState()` captures it: the 624-word
    /// state vector + the `mti` index (`{ mt: number[], mti }`).  Byte-compatible with the npm
    /// `mersennetwister` (the P2 foundation), so after an identical draw sequence this equals TS's
    /// `cp.saveState()` word-for-word — the engine's `result.finalRngState` (the ledger-epoch seedOut +
    /// resume payload; the fs/store resume threading is I3, DEFER-BY-NAME).
    pub fn save_state(&self) -> (Vec<u32>, usize) {
        (self.mt.to_vec(), self.mti)
    }

    /// A random unsigned 32-bit integer (`int()` / `genrand_int32`).
    pub fn next_u32(&mut self) -> u32 {
        let mag01 = [0u32, MATRIX_A];
        if self.mti >= N {
            // (mti === N+1 ⇒ default-seed 5489; unreachable here since new() always seeds ⇒ mti=N.)
            for kk in 0..(N - M) {
                let y = (self.mt[kk] & UPPER_MASK) | (self.mt[kk + 1] & LOWER_MASK);
                self.mt[kk] = self.mt[kk + M] ^ (y >> 1) ^ mag01[(y & 1) as usize];
            }
            for kk in (N - M)..(N - 1) {
                let y = (self.mt[kk] & UPPER_MASK) | (self.mt[kk + 1] & LOWER_MASK);
                // JS mt[kk + (M - N)] with M-N = -227 ⇒ index kk + M - N = kk + 397 - 624.
                self.mt[kk] = self.mt[kk + M - N] ^ (y >> 1) ^ mag01[(y & 1) as usize];
            }
            let y = (self.mt[N - 1] & UPPER_MASK) | (self.mt[0] & LOWER_MASK);
            self.mt[N - 1] = self.mt[M - 1] ^ (y >> 1) ^ mag01[(y & 1) as usize];
            self.mti = 0;
        }
        let mut y = self.mt[self.mti];
        self.mti += 1;
        // Tempering.
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// A random f64 in `[0, 1)` with 32-bit resolution — the npm `.random()` /
    /// `.rnd()` = `int() * (1 / 2³²)`.  This is what `ts/rng.ts seededRNG` returns.
    #[inline]
    pub fn random(&mut self) -> f64 {
        (self.next_u32() as f64) * (1.0 / 4_294_967_296.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Byte-parity oracle: the first f64s from the TS `mersenneTwisterRNG(seed)`
    /// (captured 2026-09-24).  The Rust stream must match to the LAST BIT.
    #[test]
    fn matches_npm_mersennetwister_stream() {
        let cases: &[(u32, &[f64])] = &[
            (1, &[0.41702199843712151, 0.99718480813317001, 0.72032448928803205, 0.93255736120045185, 0.00011438108049333096, 0.12812444777227938]),
            (42, &[0.37454011430963874, 0.79654298420064151, 0.95071431156247854, 0.18343478767201304, 0.73199393833056092, 0.77969099744223058]),
            (20260924, &[0.52955219522118568, 0.20792472362518311, 0.69414865807630122, 0.34291226486675441, 0.85681607457809150, 0.75721334316767752]),
        ];
        for &(seed, expected) in cases {
            let mut rng = MersenneTwister::new(seed);
            for (k, &want) in expected.iter().enumerate() {
                let got = rng.random();
                assert_eq!(got.to_bits(), want.to_bits(), "seed {seed} draw {k}: got {got:.17} want {want:.17}");
            }
        }
    }

    #[test]
    fn seed42_classic_first_value() {
        // The canonical MT19937(42) first random ≈ 0.3745401.
        let mut rng = MersenneTwister::new(42);
        assert!((rng.random() - 0.37454011430963874).abs() < 1e-15);
    }
}
