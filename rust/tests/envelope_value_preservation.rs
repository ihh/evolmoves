//! ★★ **W12 port of `ts/__tests__/_envelope_reachability_pruning.test.ts`.**
//!
//! # The property, and why it is worth a test
//!
//! The SMIDE Forward sums over state paths. An envelope MASKS cells, which is a restriction of the
//! sum — so restricting it is only safe when the masked cells carry no probability. Cells that lie on
//! NO complete `S → … → E` path carry none, so pruning to the reachable set must leave `logZ`
//! **exactly** unchanged. That is the licence under which every banded/local envelope in this project
//! operates; if it failed, a band would be silently changing the likelihood rather than merely
//! bounding the work.
//!
//! ✔ MEASURED 2026-12-01: **ZERO test callers anywhere assert any value-preservation property under
//! envelope restriction.** `smide.rs`'s own tests all score against one envelope at a time
//! (`FullEnvelope` or a band) and never compare two; `rust/tests/smide_parity.rs` is JSON-fixture
//! parity against TypeScript, also single-envelope. `CoordEnvelope::with_reach` and
//! `make_minimal_realign_band` have zero test callers at all.
//!
//! ⚠ The pruning itself is a TEST INSTRUMENT, not production code — same as the TypeScript, where
//! `pruneToReachable` is local to the suite. There is no production reachability pass on either tier;
//! what is under test is the FORWARD KERNEL's indifference to masking unreachable cells.
//!
//! ⚠ **And the TypeScript's visited/reachable RATIO is reported, never asserted** (its own comment:
//! "not an assertion on the ratio, just visibility"). Not ported as an assertion — a ratio pinned at
//! a measured value would be a brittle restatement of the fixture, not a property. What IS asserted
//! is that the pruning removed something, so the comparison is not against an identical envelope.

use evolmoves::kernels::envelope::{Envelope, FullEnvelope, STATE_D, STATE_E, STATE_I, STATE_M, STATE_S};
use evolmoves::kernels::hmm::LogProfile;
use evolmoves::kernels::smide::SmideForwardMatrix;
use evolmoves::kernels::tkf92::tkf92_joint_log_transition;

/// Deterministic LCG for the random profiles.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn unit(&mut self) -> f64 {
        (self.next() % 1_000_000) as f64 / 1_000_000.0
    }
}

/// An envelope that masks every cell its base masks, PLUS every cell not on some complete
/// `S → … → E` path.
///
/// Reachability is the intersection of two closures over the SMIDE step structure — `M` consumes
/// `(1,1)`, `I` consumes `(0,1)`, `D` consumes `(1,0)`, `S`/`E` consume nothing:
///   * FORWARD-reachable from `(0, 0, S)`;
///   * BACKWARD-reachable to `(Lx, Ly, E)`.
struct Pruned {
    lx: u32,
    ly: u32,
    ok: Vec<bool>, // [(i * (ly+1) + j) * 5 + state]
}

const STATES: [u8; 5] = [STATE_S, STATE_M, STATE_I, STATE_D, STATE_E];

/// `(di, dj)` consumed on ENTERING `state`.
fn consumes(state: u8) -> (u32, u32) {
    match state {
        STATE_M => (1, 1),
        STATE_I => (0, 1),
        STATE_D => (1, 0),
        _ => (0, 0), // S, E
    }
}

/// Can `from` be followed by `to`? S starts, E ends, and the three emitters interconnect freely —
/// the permissive structure, so the pruning can only ever be CONSERVATIVE (it never masks a cell the
/// real transition matrix could reach).
fn may_follow(from: u8, to: u8) -> bool {
    if to == STATE_S || from == STATE_E {
        return false;
    }
    true
}

impl Pruned {
    fn new<E: Envelope>(base: &E) -> (Self, usize, usize) {
        let (lx, ly) = (base.lx(), base.ly());
        let idx = |i: u32, j: u32, s: u8| ((i * (ly + 1) + j) as usize) * 5 + s as usize;
        let n = ((lx + 1) * (ly + 1)) as usize * 5;

        let in_base: Vec<bool> = {
            let mut v = vec![false; n];
            for i in 0..=lx {
                for j in 0..=ly {
                    for &s in &STATES {
                        v[idx(i, j, s)] = base.visits(i, j, s);
                    }
                }
            }
            v
        };

        // FORWARD closure from (0,0,S), in increasing (i, j) order — a cell's predecessors always
        // have smaller-or-equal coordinates, so one sweep suffices for M/I/D; E consumes nothing and
        // is handled in the same cell after them.
        let mut fwd = vec![false; n];
        if in_base[idx(0, 0, STATE_S)] {
            fwd[idx(0, 0, STATE_S)] = true;
        }
        for i in 0..=lx {
            for j in 0..=ly {
                for &s in &[STATE_M, STATE_I, STATE_D, STATE_E] {
                    if !in_base[idx(i, j, s)] {
                        continue;
                    }
                    let (di, dj) = consumes(s);
                    if di > i || dj > j {
                        continue;
                    }
                    let (pi_, pj) = (i - di, j - dj);
                    let any = STATES.iter().any(|&p| {
                        // E is reached from within the SAME cell, so skip the self-pair for S/E only
                        // when nothing was consumed and p == s.
                        if di == 0 && dj == 0 && p == s {
                            return false;
                        }
                        may_follow(p, s) && fwd[idx(pi_, pj, p)]
                    });
                    if any {
                        fwd[idx(i, j, s)] = true;
                    }
                }
            }
        }

        // BACKWARD closure to (Lx, Ly, E), in decreasing order.
        let mut bwd = vec![false; n];
        if in_base[idx(lx, ly, STATE_E)] {
            bwd[idx(lx, ly, STATE_E)] = true;
        }
        for i in (0..=lx).rev() {
            for j in (0..=ly).rev() {
                for &s in &[STATE_E, STATE_D, STATE_I, STATE_M, STATE_S] {
                    if !in_base[idx(i, j, s)] || bwd[idx(i, j, s)] {
                        continue;
                    }
                    let any = STATES.iter().any(|&t| {
                        if !may_follow(s, t) {
                            return false;
                        }
                        let (di, dj) = consumes(t);
                        if di == 0 && dj == 0 && t == s {
                            return false;
                        }
                        let (ni, nj) = (i + di, j + dj);
                        ni <= lx && nj <= ly && bwd[idx(ni, nj, t)]
                    });
                    if any {
                        bwd[idx(i, j, s)] = true;
                    }
                }
            }
        }

        let mut ok = vec![false; n];
        let (mut kept, mut total) = (0usize, 0usize);
        for k in 0..n {
            if in_base[k] {
                total += 1;
                if fwd[k] && bwd[k] {
                    ok[k] = true;
                    kept += 1;
                }
            }
        }
        (Pruned { lx, ly, ok }, kept, total)
    }
}

impl Envelope for Pruned {
    fn visits(&self, i: u32, j: u32, state: u8) -> bool {
        if i > self.lx || j > self.ly || state >= 5 {
            return false;
        }
        self.ok[((i * (self.ly + 1) + j) as usize) * 5 + state as usize]
    }
    fn lx(&self) -> u32 {
        self.lx
    }
    fn ly(&self) -> u32 {
        self.ly
    }
}

/// A random log-profile: `len` positions over a 4-letter alphabet, normalised.
fn profile(len: usize, rng: &mut Lcg) -> LogProfile {
    (0..len)
        .map(|_| {
            let w: Vec<f64> = (0..4).map(|_| 0.05 + rng.unit()).collect();
            let z: f64 = w.iter().sum();
            w.iter().map(|v| (v / z).ln()).collect()
        })
        .collect()
}

/// `logZ` under an arbitrary envelope, with a JC-like 4-letter emission set.
fn log_z<E: Envelope>(x: &LogProfile, y: &LogProfile, env: &E, t: f64) -> f64 {
    let log_trans = tkf92_joint_log_transition(0.03, 0.04, 0.45, t, 1.0);
    let mut log_sub = vec![0.0f64; 16];
    for i in 0..4 {
        for j in 0..4 {
            log_sub[i * 4 + j] = if i == j { (0.7f64).ln() } else { (0.1f64).ln() };
        }
    }
    let bg = vec![(0.25f64).ln(); 4];
    SmideForwardMatrix::new(log_trans, &log_sub, &bg, &bg, x, y, env, 4).get_log_forward()
}

/// **TS block (×8 rows): "pruned Forward == full Forward".**
///
/// ⛔ Compared BITWISE, not within a tolerance. The TypeScript uses `< 1e-9` because its two runs are
/// separate JS evaluations; here the claim is stronger and exactly right — masking cells that
/// contribute nothing must not perturb a single bit of the sum. A tolerance would pass against a
/// pruning that removed a genuinely contributing cell whose weight happened to be small, which is the
/// one failure this test exists to catch.
#[test]
fn pruning_the_envelope_to_reachable_cells_leaves_the_forward_value_bit_identical() {
    // The TypeScript rows, matched: (Lx, Ly, seed).
    let cases: [(usize, usize, u64); 6] = [
        (40, 38, 11),
        (60, 55, 17),
        (50, 50, 19),
        (30, 44, 23),
        (80, 72, 29),
        (150, 150, 31),
    ];

    let mut any_pruned = false;
    for (lx, ly, seed) in cases {
        let mut rng = Lcg(seed);
        let x = profile(lx, &mut rng);
        let y = profile(ly, &mut rng);
        let full = FullEnvelope::new(lx as u32, ly as u32, 5);
        let (pruned, kept, total) = Pruned::new(&full);

        for &t in &[0.1f64, 0.6] {
            let z_full = log_z(&x, &y, &full, t);
            let z_pruned = log_z(&x, &y, &pruned, t);
            assert!(z_full.is_finite(), "Lx={lx} Ly={ly} t={t}: the full Forward is {z_full}");
            assert_eq!(
                z_full.to_bits(),
                z_pruned.to_bits(),
                "Lx={lx} Ly={ly} t={t}: pruned {z_pruned} != full {z_full} (Δ {:e}) — masking \
                 unreachable cells changed the sum, so the envelope mechanism is not value-preserving",
                z_full - z_pruned
            );
        }

        // ⛔ NON-VACUITY: the pruning must have REMOVED something, or this compares an envelope with
        //    itself. ✔ The S/E corners alone guarantee some removal: `S` is reachable only at (0,0)
        //    and `E` only at (Lx,Ly), yet the full envelope admits both everywhere.
        assert!(kept < total, "Lx={lx} Ly={ly}: pruning removed NOTHING ({kept} of {total} cells)");
        assert!(kept > 0, "Lx={lx} Ly={ly}: pruning removed EVERYTHING");
        any_pruned = true;
    }
    assert!(any_pruned, "no case ran");
}

/// The instrument's own correctness, asserted rather than assumed.
///
/// ⛔ A pruning that was too AGGRESSIVE would be caught by the bit-identity test above (the value
/// would move). One that was too TIMID — e.g. returning the base envelope unchanged — would NOT: the
/// values would agree trivially. ⇒ the specific cells the pruning must remove are named here.
#[test]
fn the_pruning_instrument_removes_exactly_the_cells_it_should() {
    let (lx, ly) = (6u32, 5u32);
    let full = FullEnvelope::new(lx, ly, 5);
    let (pruned, kept, total) = Pruned::new(&full);
    assert!(kept < total && kept > 0);

    // `S` is reachable only at the origin; `E` only at the corner.
    for i in 0..=lx {
        for j in 0..=ly {
            assert_eq!(
                pruned.visits(i, j, STATE_S),
                i == 0 && j == 0,
                "S at ({i},{j}) should be reachable iff at the origin"
            );
            assert_eq!(
                pruned.visits(i, j, STATE_E),
                i == lx && j == ly,
                "E at ({i},{j}) should be reachable iff at the corner"
            );
        }
    }
    // `M` consumes (1,1), so it cannot occur on row 0 or column 0.
    for j in 0..=ly {
        assert!(!pruned.visits(0, j, STATE_M), "M at (0,{j}) consumes an x residue that does not exist");
    }
    for i in 0..=lx {
        assert!(!pruned.visits(i, 0, STATE_M), "M at ({i},0) consumes a y residue that does not exist");
    }
    // …and `I` cannot occur at column 0, `D` at row 0.
    for i in 0..=lx {
        assert!(!pruned.visits(i, 0, STATE_I), "I at ({i},0) consumes a y residue that does not exist");
    }
    for j in 0..=ly {
        assert!(!pruned.visits(0, j, STATE_D), "D at (0,{j}) consumes an x residue that does not exist");
    }
    // An interior emitting cell IS kept — otherwise the pruning is removing everything useful.
    assert!(pruned.visits(3, 3, STATE_M), "the interior M at (3,3) was pruned away");
    assert!(pruned.visits(3, 3, STATE_I), "the interior I at (3,3) was pruned away");
    assert!(pruned.visits(3, 3, STATE_D), "the interior D at (3,3) was pruned away");
}
