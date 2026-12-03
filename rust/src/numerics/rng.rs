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

    /// §I3 resume — reconstruct at an exact stream position from a saved `(mt, mti)` state (TS
    /// `checkpointMTRNG(MTState)`, `ts/rng.ts:58-67`): the 624 words ARE the state, `mti` the index.
    /// Byte-compatible resume — the next draw continues the identical f64 stream.  `mt` MUST have length
    /// `N`=624 (the `save_state()`/`from_hex` output); a shorter slice panics (a corrupt snapshot).
    pub fn from_state(mt: &[u32], mti: usize) -> Self {
        assert_eq!(mt.len(), N, "from_state: expected {N} MT words, got {}", mt.len());
        let mut arr = [0u32; N];
        arr.copy_from_slice(mt);
        MersenneTwister { mt: arr, mti }
    }

    /// §I3 resume — the compact hex wire form (port of `ts/rng.ts mtStateToHex`): `mti` as 8 hex chars
    /// FIRST, then the 624 words big-endian (8 hex each), unsigned-canonical — 5000 hex chars total, byte
    /// -identical to TS `mtStateToHex(saveState())`.
    pub fn save_state_hex(&self) -> String {
        let mut s = String::with_capacity(8 + N * 8);
        s.push_str(&format!("{:08x}", self.mti as u32));
        for &w in self.mt.iter() {
            s.push_str(&format!("{:08x}", w));
        }
        s
    }

    /// §I3 resume — parse the hex wire form (port of `ts/rng.ts mtStateFromHex`): `mti` (8 hex) then the
    /// words; errors on a malformed length / word count (a corrupt checkpoint).
    pub fn from_hex(hex: &str) -> Result<Self, String> {
        if hex.len() % 8 != 0 || hex.len() < 8 {
            return Err(format!("invalid MTState hex (length {})", hex.len()));
        }
        let mti = u32::from_str_radix(&hex[0..8], 16).map_err(|e| format!("bad MTState mti hex: {e}"))? as usize;
        let mut words: Vec<u32> = Vec::with_capacity((hex.len() - 8) / 8);
        let mut i = 8;
        while i < hex.len() {
            words.push(u32::from_str_radix(&hex[i..i + 8], 16).map_err(|e| format!("bad MTState word hex: {e}"))?);
            i += 8;
        }
        if words.len() != N {
            return Err(format!("MTState hex has {} words, expected {N}", words.len()));
        }
        Ok(Self::from_state(&words, mti))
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

    /// Fork a deterministic CHILD stream — the port of `ts/rng.ts:160 forkRng`.
    ///
    /// Consumes exactly **ONE** draw from `self` (so the parent's own stream stays deterministic) and
    /// uses it to seed a fresh, independent MT19937.  This is the single derivation of the per-move
    /// child stream; before W12-103 the same three lines were re-spelled at **13** call sites in
    /// `engine/state.rs`, which is this repo's most-repeated defect shape
    /// ([[hand-maintained-list-drift-class]]) applied to the one thing a chain cannot survive getting
    /// wrong — a desynchronised rng stream is a DIFFERENT CHAIN, not a rounding difference.
    ///
    /// ⛔ **The expression is load-bearing and must stay `(random() * 2³²).floor() as u32`**, because
    /// that is what the reference computes (`Math.floor(parent() * 0x100000000) >>> 0`).  ★ It is
    /// also, measured, EXACTLY `next_u32()`: `random()` is `k · 2⁻³²` for an integer `k < 2³²`, both
    /// the scaling and its inverse are exact powers of two, so the round trip recovers `k` with no
    /// rounding and the `floor` is the identity.  That equivalence is PINNED
    /// (`the_fork_seed_is_exactly_the_parents_raw_next_u32`) rather than exploited: writing
    /// `next_u32()` here would be bit-identical today but would stop tracking the reference if
    /// `random()`'s resolution ever changed.
    #[inline]
    pub fn fork(&mut self) -> MersenneTwister {
        let seed = (self.random() * 4_294_967_296.0).floor() as u32;
        MersenneTwister::new(seed)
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

    #[test]
    fn resume_state_roundtrip_continues_identical_stream() {
        // §I3: save mid-stream, reconstruct via (mt,mti) AND via the hex codec, and confirm the resumed
        // stream is BIT-identical to the straight stream's continuation.
        let mut straight = MersenneTwister::new(42);
        for _ in 0..137 {
            straight.random();
        }
        let (mt, mti) = straight.save_state();
        let hex = straight.save_state_hex();
        assert_eq!(hex.len(), 8 + N * 8); // 5000 hex chars (mti + 624 words)
        // from_state resume
        let mut r1 = MersenneTwister::from_state(&mt, mti);
        // from_hex resume
        let mut r2 = MersenneTwister::from_hex(&hex).expect("from_hex");
        for k in 0..200 {
            let want = straight.random();
            assert_eq!(r1.random().to_bits(), want.to_bits(), "from_state draw {k}");
            assert_eq!(r2.random().to_bits(), want.to_bits(), "from_hex draw {k}");
        }
        // Malformed hex errors.
        assert!(MersenneTwister::from_hex("deadbee").is_err()); // not a multiple of 8
        assert!(MersenneTwister::from_hex("00000000").is_err()); // 0 words
    }

    /// ★★ **W12 port of `ts/__tests__/rng-checkpoint.test.ts` — the REFILL BOUNDARY and the
    /// field-level round-trip.**
    ///
    /// ⛔ **The boundary.** `new()` sets `mti = N`, so the first draw triggers a twist and `mti` then
    /// counts up to 624 before the next one. The test above saves after **137** draws — comfortably
    /// mid-block. ✔ The reference deliberately advances **630**, crossing a refill, and no Rust test
    /// did. That is the one place the codec can plausibly be wrong: `mti == N` is simultaneously the
    /// "freshly twisted, nothing consumed" state and the "exhausted, twist before next draw" state,
    /// and a codec that normalised one into the other would resume a *different* stream while every
    /// mid-block test stayed green.
    ///
    /// ⛔ **The field round-trip.** The test above asserts only that the resumed STREAM continues. A
    /// codec that round-tripped to a different-but-stream-equivalent state would pass it. The
    /// reference pins `restored.mti` and `restored.mt` directly, so a state actually restored WRONG
    /// but accidentally equivalent cannot hide.
    #[test]
    fn the_state_codec_round_trips_exactly_including_across_a_refill_boundary() {
        // Advance past 624 draws so a twist has certainly occurred, plus several offsets AROUND the
        // boundary — 623 (one before), 624 (exactly at it) and 625 (one after) are the three states a
        // normalising codec would conflate.
        for advance in [0usize, 623, 624, 625, 630, 1249] {
            let mut straight = MersenneTwister::new(42);
            for _ in 0..advance {
                straight.random();
            }
            let (mt, mti) = straight.save_state();
            let hex = straight.save_state_hex();

            // FIELD-LEVEL: the decoded state must equal the saved one, word for word.
            let restored = MersenneTwister::from_hex(&hex).expect("from_hex");
            let (mt2, mti2) = restored.save_state();
            assert_eq!(mti2, mti, "advance={advance}: mti did not round-trip ({mti} -> {mti2})");
            assert_eq!(mt2, mt, "advance={advance}: the 624-word state did not round-trip");
            assert_eq!(mt.len(), N, "advance={advance}: state length is not {N}");

            // …and the stream still continues identically from BOTH reconstructions.
            let mut r1 = MersenneTwister::from_state(&mt, mti);
            let mut r2 = MersenneTwister::from_hex(&hex).expect("from_hex");
            for k in 0..64 {
                let want = straight.random();
                assert_eq!(r1.random().to_bits(), want.to_bits(), "advance={advance} from_state draw {k}");
                assert_eq!(r2.random().to_bits(), want.to_bits(), "advance={advance} from_hex draw {k}");
            }
        }

        // ⛔ NON-VACUITY: the offsets above must straddle a real refill, i.e. the saved `mti` must
        //    actually take different values across them. If `mti` were constant the loop would be six
        //    copies of one case.
        let mti_at = |advance: usize| {
            let mut r = MersenneTwister::new(42);
            for _ in 0..advance {
                r.random();
            }
            r.save_state().1
        };
        let seen: std::collections::BTreeSet<usize> =
            [0usize, 623, 624, 625, 630, 1249].iter().map(|&a| mti_at(a)).collect();
        assert!(
            seen.len() >= 3,
            "the offsets collapse to {seen:?} distinct mti values — they no longer straddle a refill"
        );
    }
}

/// ★ **W12-103 — the FORK (`ts/__tests__/rng-fork.test.ts`).**
///
/// The per-move child stream.  `engine/state.rs` forks one child per proposal so the move's draws
/// cannot interleave with the chain's; before this increment the three-line idiom was re-spelled at
/// **13** sites, and a desynchronised rng stream is a DIFFERENT CHAIN — not a rounding difference,
/// which is why the routing is pinned by source text as well as by value.
///
/// ⚠ **TWO of the reference suite's six assertions are DECLARED NOT PORTED, with the reason:**
/// `type: ForkedRng ⊆ RandomNumberGenerator` pins a TypeScript BRANDED TYPE whose whole purpose is
/// to make "fork before handing the rng to an async consumer" a compile-time obligation — Rust gets
/// that from `&mut` exclusivity for free, so there is nothing to assert; and
/// `concurrency-safety: per-op forks are order-independent` pins that two `setTimeout` promises
/// drawing forked streams agree regardless of resolution order.  The hazard it guards is
/// **unrepresentable here**: two concurrent consumers cannot hold `&mut` to one `MersenneTwister`,
/// so a shared-stream interleave does not compile.  ⛔ Writing a thread-based analogue would assert
/// a property of `std::thread`, not of this crate.
#[cfg(test)]
mod fork_tests {
    use super::*;

    /// TS `is deterministic: same parent state → identical child stream`.
    #[test]
    fn two_parents_at_the_same_seed_fork_identical_children() {
        let mut p1 = MersenneTwister::new(42);
        let mut p2 = MersenneTwister::new(42);
        let (mut c1, mut c2) = (p1.fork(), p2.fork());
        for i in 0..20 {
            let (a, b) = (c1.random(), c2.random());
            assert_eq!(a.to_bits(), b.to_bits(), "child draw {i} differs: {a} vs {b}");
        }
    }

    /// TS `advances the parent by exactly one draw` — the DRAW-COUNT half.  ⛔ This is the
    /// load-bearing one: a fork that consumed two parent draws would still produce a deterministic,
    /// distinct child and pass every value-level assertion above, while silently re-phasing the
    /// chain stream from the first proposal onward.
    #[test]
    fn forking_costs_the_parent_exactly_one_draw() {
        let mut p = MersenneTwister::new(7);
        let _child = p.fork();
        let after_fork = p.random();

        let mut reference = MersenneTwister::new(7);
        reference.random(); // draw #1 — what the fork consumed
        let draw2 = reference.random();

        assert_eq!(
            after_fork.to_bits(),
            draw2.to_bits(),
            "the parent is at draw #3 (or #1) after forking, not #2 — the fork's stream cost moved"
        );
    }

    /// TS `sibling forks are distinct, independent streams`.
    #[test]
    fn sibling_forks_are_distinct_streams() {
        let mut p = MersenneTwister::new(99);
        let (mut a, mut b) = (p.fork(), p.fork());
        let av: Vec<u64> = (0..10).map(|_| a.random().to_bits()).collect();
        let bv: Vec<u64> = (0..10).map(|_| b.random().to_bits()).collect();
        assert_ne!(av, bv, "consecutive parent draws seeded the SAME child stream");
    }

    /// TS `forkRngN: n deterministic, mutually-distinct children`.  Rust has no `forkRngN` — `n`
    /// forks in a loop IS it (the reference's own body is `Array.from({length:n}, () => forkRng(p))`)
    /// — so what is asserted is the property that function exists for: `n` children, reproducible as
    /// a GROUP and mutually distinct.
    #[test]
    fn n_forks_are_reproducible_as_a_group_and_mutually_distinct() {
        let draw_n = |seed: u32, n: usize| -> Vec<Vec<u64>> {
            let mut p = MersenneTwister::new(seed);
            (0..n)
                .map(|_| {
                    let mut c = p.fork();
                    (0..5).map(|_| c.random().to_bits()).collect()
                })
                .collect()
        };
        assert_eq!(draw_n(5, 3), draw_n(5, 3), "a group of 3 forks is not reproducible");
        let kids = draw_n(5, 3);
        assert_ne!(kids[0], kids[1]);
        assert_ne!(kids[1], kids[2]);
        assert_ne!(kids[0], kids[2]);
    }

    /// ★ The seed expression is EXACTLY the parent's raw `next_u32`, and that is a measured fact
    /// about IEEE-754 rather than a coincidence: `random()` returns `k · 2⁻³²` with `k < 2³²`, and
    /// scaling by a power of two is exact in both directions, so the `floor` is the identity.
    ///
    /// ⛔ The production code deliberately does NOT write `next_u32()` — see `fork`'s doc.  This test
    /// is what makes the two forms' agreement a CHECKED claim, so a future change to `random()`'s
    /// resolution fails here instead of silently re-seeding every child stream in the engine.
    #[test]
    fn the_fork_seed_is_exactly_the_parents_raw_next_u32() {
        for seed in [0u32, 1, 42, 7, 99, 123, 4_294_967_295] {
            let mut via_fork = MersenneTwister::new(seed);
            let child = via_fork.fork();

            let mut via_u32 = MersenneTwister::new(seed);
            let raw = via_u32.next_u32();
            let expected = MersenneTwister::new(raw);

            assert_eq!(
                child.save_state_hex(),
                expected.save_state_hex(),
                "at parent seed {seed} the fork seed is not the raw next_u32 ({raw})"
            );
        }
    }

    /// ⛔ **BYTE-NEUTRALITY of the 13-site routing, as a THEOREM rather than an A/B.**  The inline
    /// form each call site used to spell is reproduced here verbatim and required to give the
    /// bit-identical child.  Without this, "the refactor is byte-neutral by construction" is prose.
    #[test]
    fn fork_reproduces_the_inline_expression_the_call_sites_used_to_spell() {
        for seed in [3u32, 11, 2026, 1_000_003] {
            let mut a = MersenneTwister::new(seed);
            let via_method = a.fork();

            let mut b = MersenneTwister::new(seed);
            #[allow(clippy::unnecessary_cast)]
            let inline_seed = (b.random() * 4294967296.0).floor() as u32;
            let via_inline = MersenneTwister::new(inline_seed);

            assert_eq!(via_method.save_state_hex(), via_inline.save_state_hex());
            // ...and the PARENT is left in the same place by both forms.
            assert_eq!(a.save_state_hex(), b.save_state_hex(), "the two forms cost different parent draws");
        }
    }

    /// ★ **THE ROUTING PIN — source text, because no value test can see a 14th site written the old
    /// way.**  A new proposal arm that re-spells the idiom would be correct today and would drift the
    /// moment `fork` changes; this is the same shape as the `factor_source_guards` and
    /// `neighbours_of` canonicalisation censuses.
    #[test]
    fn no_call_site_re_spells_the_fork_idiom_by_hand() {
        let state = include_str!("../engine/state.rs");
        let forks = state.matches("rng.fork()").count();
        assert!(
            forks >= 13,
            "engine/state.rs forks at only {forks} sites — the routing was partially reverted"
        );
        for (i, line) in state.lines().enumerate() {
            let code = line.split("//").next().unwrap_or("");
            assert!(
                !code.contains("4294967296.0"),
                "engine/state.rs:{} re-spells the fork idiom by hand; call `rng.fork()` instead:\n  {}",
                i + 1,
                line.trim()
            );
        }
    }
}
