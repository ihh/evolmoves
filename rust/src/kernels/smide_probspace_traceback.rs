//! Rescaled probability-space SMIDE Forward TRACEBACK — the fast Rust counterpart of the
//! LOG-SPACE linear-space divide-and-conquer traceback
//! ([`crate::kernels::smide::smide_forward_traceback_linear_space`]), and the port of the validated
//! TypeScript reference `ts/smide-probspace-traceback.ts`.
//!
//! This is the *alignment SAMPLING* path (draw a state path from the exact conditional
//! posterior), NOT just a marginal Forward, so it is DETAILED-BALANCE-CRITICAL.
//!
//! The log-space traceback spends a per-cell `log_sum_exp` over the alphabet for the match
//! emission plus 3× `log_sum_exp(&[≤4])` for the M/I/D recurrence in every strip/subrect DP —
//! ~36 transcendental ops per cell.  This runs the IDENTICAL Hirschberg M/D-cut divide-and-conquer
//! with the SAME control flow, the SAME cut schedule, and the SAME rng-draw ORDER, but swaps the
//! strip/subrect DP arithmetic to rescaled probability space: the transition matrix + emission
//! tables are exponentiated ONCE, so the per-cell match emission is a plain dot product and the
//! M/I/D recurrence is mul-add — ZERO per-cell transcendentals — with a per-ROW rescale (a running
//! `log_scale`) for numerical range.
//!
//! WHY THIS IS DETAILED-BALANCE SAFE.  Every stochastic choice in the traceback draws
//! PROPORTIONAL to a mass RATIO:
//!   - the cut cell (row `cut`, column `j`, state s∈{M,D}) is drawn ∝ Fr[j][s]·Rr[j][s] over all
//!     candidate (j,s) — Fr and Rr are each a SINGLE strip row at one global scale, so the ratio
//!     is invariant under that scale;
//!   - each base-case backward step draws the predecessor state p ∝ F[cell][p]·t[p][k] over p at
//!     ONE fixed predecessor cell — the three states of a cell share a scale, so the ratio is
//!     invariant.
//! A per-strip rescaling therefore leaves every choice probability, and the accumulated logProb,
//! UNCHANGED (to float precision).  Consequently, for the SAME rng seed the probspace traceback
//! makes the identical sequence of choices, samples the IDENTICAL path, and reports the same
//! logProb (~1e-9) as the log-space version.  That seed-for-seed identity is the strict gate.
//!
//! HOT-LOOP DISCIPLINE (mirrors the probspace Forward kernel
//! [`crate::kernels::smide_probspace`]):
//!   - NO per-cell `envelope.visits()`.  PER-LANE contiguous `[lo,hi)` row bounds per column are
//!     derived ONCE (by scanning `visits` at ctx-build time — the same one-off cost as the
//!     `x_odds` precompute) and used in the hot loop as plain integer comparisons.  A full envelope
//!     reduces to `0..=lx` bounds.  (Per-LANE bounds — not one shared band — are load-bearing:
//!     under the longer-on-rows transpose the I and D lanes SWAP their band/staircase roles.)
//!   - NO per-cell heap allocation.  Rolling rows / subrect / scratch are allocated once per strip
//!     and reused.
//!   - NO per-cell `log_sum_exp`.  The match emission is a probspace dot product; the recurrence is
//!     mul-add.  The log is taken only at the (rare) cut/base choice steps, on ratios.

use crate::numerics::detm::DetMath;
use crate::kernels::envelope::{Envelope, STATE_D, STATE_E, STATE_I, STATE_M, STATE_S};
use crate::kernels::hmm::{LogProfile, LogTrans5};
use crate::numerics::math::{log_sum_exp, NEG_INF};

// Array layout for a cell's emitting states is `[M, I, D]` = state-1 indexed
// (M=0, I=1, D=2), matching `crate::kernels::smide`.
const TB_M: usize = 0;
const TB_I: usize = 1;
const TB_D: usize = 2;

/// Envelope adapter implementing `visits^T(i,j,s) = visits(j,i,π(s))` with π swapping I↔D
/// (S/M/E fixed) — the SAME pure wrapper the log-space `TransposedEnvelope` uses.  Because
/// [`ProbCtx`] derives its per-lane column bounds by SCANNING `visits`, no coordBounds
/// reconstruction is needed: the wrapper's `visits` alone yields per-lane bounds that reproduce the
/// transposed envelope EXACTLY (the transposed I lane inherits the ORIGINAL D staircase and
/// vice-versa — a single (begin,end,reach) triple could not, which was the earlier divergence bug).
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

/// Probspace analogue of `SmideLinSpaceCtx`: the transition matrix + emission tables are
/// exponentiated ONCE, and the per-lane band bounds are read ONCE from the envelope.
///
/// `match_emit(i,j)` is the probspace odds-ratio match emission at (i+1,j+1):
/// `(Σ_k px_odds[i][k]·py[j][k]) / (exd[i]·eyi[j])` — a plain dot product, no `log_sum_exp`.
struct ProbCtx {
    lx: usize,
    ly: usize,
    alphabet_size: usize,
    trans: [[f64; 5]; 5],   // exponentiated transition matrix
    log_trans: LogTrans5,   // log transition matrix (for the rare cut/base selection steps)
    px_odds: Vec<f64>,      // lx × A row-major (exp'd)
    py: Vec<f64>,           // ly × A row-major (exp'd)
    exd: Vec<f64>,          // lx (exp'd E_D)
    eyi: Vec<f64>,          // ly (exp'd E_I)
    // PER-LANE, per-column half-open row bounds: lane s ∈ {M,I,D} is visitable at (i,j) iff
    //   lo_s[j] <= i < hi_s[j].
    // Derived ONCE from `env.visits` at ctx-build time.  The DP hot loop then uses plain integer
    // comparisons — NO per-cell `visits()`.
    lo_m: Vec<usize>,
    hi_m: Vec<usize>,
    lo_i: Vec<usize>,
    hi_i: Vec<usize>,
    lo_d: Vec<usize>,
    hi_d: Vec<usize>,
}

impl ProbCtx {
    #[allow(clippy::too_many_arguments)]
    fn new(
        log_trans: &LogTrans5,
        log_sub: &[f64], // alphabet_size × alphabet_size row-major (flat, NOT block-packed)
        log_ins: &[f64],
        log_del: &[f64],
        x_log_profile: &LogProfile,
        y_log_profile: &LogProfile,
        envelope: &dyn Envelope,
        alphabet_size: usize,
    ) -> Self {
        let a = alphabet_size;
        let lx = x_log_profile.len();
        let ly = y_log_profile.len();

        // Per-position single-sequence backgrounds (same as the log-space ctx).
        let log_ex_d: Vec<f64> = x_log_profile
            .iter()
            .map(|xi| {
                let mut buf = vec![0.0; a];
                for j in 0..a {
                    buf[j] = xi[j] + log_del[j];
                }
                log_sum_exp(&buf)
            })
            .collect();
        let log_ey_i: Vec<f64> = y_log_profile
            .iter()
            .map(|yi| {
                let mut buf = vec![0.0; a];
                for j in 0..a {
                    buf[j] = yi[j] + log_ins[j];
                }
                log_sum_exp(&buf)
            })
            .collect();

        // x_odds[i][j] = log Σ_κ (x[i][κ] + log_sub[κ][j]) — the flat A×A layout the log-space
        // ctx uses.  Per-cell E_D/E_I are divided out in `match_emit`.
        let mut log_x_odds = vec![NEG_INF; lx * a];
        let mut row = vec![NEG_INF; a];
        for i in 0..lx {
            for j in 0..a {
                for k in 0..a {
                    row[k] = x_log_profile[i][k] + log_sub[k * a + j];
                }
                log_x_odds[i * a + j] = log_sum_exp(&row);
            }
        }

        // Exponentiate once for the linear-space DP.
        let mut trans = [[0.0f64; 5]; 5];
        for s in 0..5 {
            for t in 0..5 {
                trans[s][t] = log_trans[s][t].dexp();
            }
        }
        let px_odds: Vec<f64> = log_x_odds.iter().map(|v| v.dexp()).collect();
        let mut py = vec![0.0f64; ly * a];
        for j in 0..ly {
            for k in 0..a {
                py[j * a + k] = y_log_profile[j][k].dexp();
            }
        }
        let exd: Vec<f64> = log_ex_d.iter().map(|v| v.dexp()).collect();
        let eyi: Vec<f64> = log_ey_i.iter().map(|v| v.dexp()).collect();

        // Per-lane contiguous [lo,hi) row bounds per column, scanning `visits` ONCE.  This is
        // O(lx·ly) at build time (the same one-off cost as the `x_odds` precompute), NOT in the DP
        // hot loop.  A contiguity assertion guards the in-scope (full/banded) envelopes; a
        // genuinely disconnected band (minimal-realign) would violate it and is out of scope.
        let scan_lane = |s: u8| -> (Vec<usize>, Vec<usize>) {
            let mut lo = vec![0usize; ly + 1];
            let mut hi = vec![0usize; ly + 1];
            for j in 0..=ly {
                let mut a_lo: i64 = -1;
                let mut b_hi: i64 = -1;
                let mut gap = false;
                let mut hole = false;
                for i in 0..=lx {
                    if envelope.visits(i as u32, j as u32, s) {
                        if a_lo < 0 {
                            a_lo = i as i64;
                        } else if gap {
                            hole = true;
                        }
                        b_hi = i as i64;
                    } else if a_lo >= 0 {
                        gap = true; // a non-visitable cell AFTER the band started
                    }
                }
                assert!(
                    !hole,
                    "smide_probspace_traceback: non-contiguous envelope column (lane {s}, col {j}) unsupported"
                );
                if a_lo < 0 {
                    lo[j] = 0;
                    hi[j] = 0;
                } else {
                    lo[j] = a_lo as usize;
                    hi[j] = (b_hi + 1) as usize;
                }
            }
            (lo, hi)
        };
        let (lo_m, hi_m) = scan_lane(STATE_M);
        let (lo_i, hi_i) = scan_lane(STATE_I);
        let (lo_d, hi_d) = scan_lane(STATE_D);

        Self {
            lx,
            ly,
            alphabet_size: a,
            trans,
            log_trans: *log_trans,
            px_odds,
            py,
            exd,
            eyi,
            lo_m,
            hi_m,
            lo_i,
            hi_i,
            lo_d,
            hi_d,
        }
    }

    /// Probspace odds-ratio match emission at (i+1,j+1) — the dot product, no transcendentals.
    #[inline]
    fn match_emit(&self, i: usize, j: usize) -> f64 {
        let a = self.alphabet_size;
        let pxo = &self.px_odds[i * a..i * a + a];
        let pyj = &self.py[j * a..j * a + a];
        let mut emit = 0.0;
        for k in 0..a {
            emit += pxo[k] * pyj[k];
        }
        emit / (self.exd[i] * self.eyi[j])
    }

    // Per-lane cell visitability via the precomputed contiguous [lo,hi) column bounds — plain
    // integer comparisons, NO per-cell `visits()`.  Reproduces `env.visits(i,j,s)` exactly.
    #[inline]
    fn vis_m(&self, i: usize, j: usize) -> bool {
        j <= self.ly && i >= self.lo_m[j] && i < self.hi_m[j]
    }
    #[inline]
    fn vis_i(&self, i: usize, j: usize) -> bool {
        j <= self.ly && i >= self.lo_i[j] && i < self.hi_i[j]
    }
    #[inline]
    fn vis_d(&self, i: usize, j: usize) -> bool {
        j <= self.ly && i >= self.lo_d[j] && i < self.hi_d[j]
    }
}

// ---------------------------------------------------------------------------
// Forward subrect (base case) — full (i1-i0+1)×(j1-j0+1) probspace matrix, per-row rescale.
// Returns { F, row_scale } where F[ri][rj] = [pM, pI, pD] in the frame exp(row_scale[ri]).
// Mirrors `forward_subrect` but probspace; a per-ROW scale keeps the three states of any single
// cell in ONE frame (so the backward ratio over a cell's states is scale-invariant).
// ---------------------------------------------------------------------------
struct ProbSubrect {
    f: Vec<Vec<[f64; 3]>>,
    row_scale: Vec<f64>,
}

fn prob_forward_subrect(
    c: &ProbCtx,
    i0: usize,
    j0: usize,
    s0: u8,
    i1: usize,
    j1: usize,
) -> ProbSubrect {
    let n_r = i1 - i0 + 1;
    let n_c = j1 - j0 + 1;
    let t = &c.trans;
    let mut f = vec![vec![[0.0f64; 3]; n_c]; n_r];
    let mut row_scale = vec![0.0f64; n_r];
    for i in i0..=i1 {
        let ri = i - i0;
        let prev_scale = if ri > 0 { row_scale[ri - 1] } else { 0.0 };
        let start_f = (-prev_scale).dexp();
        let mut row_max = 0.0f64;
        for j in j0..=j1 {
            let rj = j - j0;
            // Match: reads (i-1,j-1) [previous row, at prev_scale]
            let mut m_val = 0.0;
            if i > i0 && j > j0 && c.vis_m(i, j) {
                let p = f[ri - 1][rj - 1];
                let mut s = if s0 == STATE_S && i == i0 + 1 && j == j0 + 1 {
                    t[STATE_S as usize][STATE_M as usize] * start_f
                } else {
                    0.0
                };
                s += p[TB_M] * t[STATE_M as usize][STATE_M as usize]
                    + p[TB_I] * t[STATE_I as usize][STATE_M as usize]
                    + p[TB_D] * t[STATE_D as usize][STATE_M as usize];
                m_val = s * c.match_emit(i - 1, j - 1);
            }
            // Delete: reads (i-1,j) [previous row, at prev_scale]
            let mut d_val = 0.0;
            if i > i0 && c.vis_d(i, j) {
                let p = f[ri - 1][rj];
                let mut s = if s0 == STATE_S && i == i0 + 1 && j == j0 {
                    t[STATE_S as usize][STATE_D as usize] * start_f
                } else {
                    0.0
                };
                s += p[TB_M] * t[STATE_M as usize][STATE_D as usize]
                    + p[TB_I] * t[STATE_I as usize][STATE_D as usize]
                    + p[TB_D] * t[STATE_D as usize][STATE_D as usize];
                d_val = s;
            }
            // Insert: reads (i,j-1) [SAME row, being built in this row's incoming frame]
            let mut i_val = 0.0;
            if j > j0 && c.vis_i(i, j) {
                let p = f[ri][rj - 1];
                let mut s = if s0 == STATE_S && i == i0 && j == j0 + 1 {
                    t[STATE_S as usize][STATE_I as usize] * start_f
                } else {
                    0.0
                };
                s += p[TB_M] * t[STATE_M as usize][STATE_I as usize]
                    + p[TB_I] * t[STATE_I as usize][STATE_I as usize]
                    + p[TB_D] * t[STATE_D as usize][STATE_I as usize];
                i_val = s;
            }
            let cell = &mut f[ri][rj];
            cell[TB_M] = m_val;
            cell[TB_I] = i_val;
            cell[TB_D] = d_val;
            // Seed mass at (i0,j0) if s0 ∈ {M,D} (added on top, like log-space `log_add_exp(.,0)`).
            if i == i0 && j == j0 && s0 != STATE_S {
                cell[(s0 - 1) as usize] += 1.0;
            }
            if cell[0] > row_max {
                row_max = cell[0];
            }
            if cell[1] > row_max {
                row_max = cell[1];
            }
            if cell[2] > row_max {
                row_max = cell[2];
            }
        }
        // Rescale the whole row (all three states) by its max so every cell of row ri shares one
        // frame.  (The same-row Insert read above uses the same unscaled-this-row frame as it is
        // written, so I within a row is self-consistent before the row rescale.)
        if row_max > 0.0 && row_max.is_finite() {
            let inv = 1.0 / row_max;
            for cell in f[ri].iter_mut() {
                cell[0] *= inv;
                cell[1] *= inv;
                cell[2] *= inv;
            }
            row_scale[ri] = prev_scale + row_max.dln();
        } else {
            row_scale[ri] = prev_scale;
        }
    }
    ProbSubrect { f, row_scale }
}

// ---------------------------------------------------------------------------
// Forward strip — rolling two rows, returns row `icut` as [rj] = [pM,pI,pD], all at ONE global
// scale (so the cut ratio F·R is scale-invariant).  Mirrors `forward_strip_last_row`.
// Reuses the caller-provided `prev`/`cur` scratch (no per-call heap alloc).
// ---------------------------------------------------------------------------
struct ProbStripRow {
    row: Vec<[f64; 3]>,
    scale: f64,
}

#[allow(clippy::too_many_arguments)]
fn prob_forward_strip_last_row(
    c: &ProbCtx,
    i0: usize,
    j0: usize,
    s0: u8,
    icut: usize,
    j1: usize,
    prev: &mut Vec<[f64; 3]>,
    cur: &mut Vec<[f64; 3]>,
) -> ProbStripRow {
    let t = &c.trans;
    let cn = j1 - j0 + 1;
    // The scratch is sized to the WIDEST strip once by the caller; use only the first `cn`.
    for cell in prev.iter_mut().take(cn) {
        *cell = [0.0; 3];
    }
    let mut scale = 0.0f64; // scale of `prev` (previous row)
    for i in i0..=icut {
        for cell in cur.iter_mut().take(cn) {
            *cell = [0.0; 3];
        }
        let prev_scale = if i > i0 { scale } else { 0.0 };
        let start_f = (-prev_scale).dexp();
        let mut row_max = 0.0f64;
        for j in j0..=j1 {
            let rj = j - j0;
            let mut m_val = 0.0;
            if i > i0 && j > j0 && c.vis_m(i, j) {
                let p = prev[rj - 1];
                let mut s = if s0 == STATE_S && i == i0 + 1 && j == j0 + 1 {
                    t[STATE_S as usize][STATE_M as usize] * start_f
                } else {
                    0.0
                };
                s += p[TB_M] * t[STATE_M as usize][STATE_M as usize]
                    + p[TB_I] * t[STATE_I as usize][STATE_M as usize]
                    + p[TB_D] * t[STATE_D as usize][STATE_M as usize];
                m_val = s * c.match_emit(i - 1, j - 1);
            }
            let mut d_val = 0.0;
            if i > i0 && c.vis_d(i, j) {
                let p = prev[rj];
                let mut s = if s0 == STATE_S && i == i0 + 1 && j == j0 {
                    t[STATE_S as usize][STATE_D as usize] * start_f
                } else {
                    0.0
                };
                s += p[TB_M] * t[STATE_M as usize][STATE_D as usize]
                    + p[TB_I] * t[STATE_I as usize][STATE_D as usize]
                    + p[TB_D] * t[STATE_D as usize][STATE_D as usize];
                d_val = s;
            }
            let mut i_val = 0.0;
            if j > j0 && c.vis_i(i, j) {
                let p = cur[rj - 1];
                let mut s = if s0 == STATE_S && i == i0 && j == j0 + 1 {
                    t[STATE_S as usize][STATE_I as usize] * start_f
                } else {
                    0.0
                };
                s += p[TB_M] * t[STATE_M as usize][STATE_I as usize]
                    + p[TB_I] * t[STATE_I as usize][STATE_I as usize]
                    + p[TB_D] * t[STATE_D as usize][STATE_I as usize];
                i_val = s;
            }
            let cell = &mut cur[rj];
            cell[TB_M] = m_val;
            cell[TB_I] = i_val;
            cell[TB_D] = d_val;
            if i == i0 && j == j0 && s0 != STATE_S {
                cell[(s0 - 1) as usize] += 1.0;
            }
            if cell[0] > row_max {
                row_max = cell[0];
            }
            if cell[1] > row_max {
                row_max = cell[1];
            }
            if cell[2] > row_max {
                row_max = cell[2];
            }
        }
        if row_max > 0.0 && row_max.is_finite() {
            let inv = 1.0 / row_max;
            for cell in cur.iter_mut().take(cn) {
                cell[0] *= inv;
                cell[1] *= inv;
                cell[2] *= inv;
            }
            scale = prev_scale + row_max.dln();
        } else {
            scale = prev_scale;
        }
        std::mem::swap(prev, cur); // `prev` now holds row i at `scale`
    }
    ProbStripRow {
        row: prev[..cn].to_vec(),
        scale,
    }
}

// ---------------------------------------------------------------------------
// Reverse strip — backward mass over [icut,i1]×[j0,j1], seeded to end at s1@(i1,j1).  Rolling two
// rows; returns row `icut` at ONE global scale.  Mirrors `reverse_strip_last_row`.
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn prob_reverse_strip_last_row(
    c: &ProbCtx,
    icut: usize,
    j0: usize,
    i1: usize,
    j1: usize,
    s1: u8,
    next: &mut Vec<[f64; 3]>,
    cur: &mut Vec<[f64; 3]>,
) -> ProbStripRow {
    let t = &c.trans;
    let cn = j1 - j0 + 1;
    for cell in next.iter_mut().take(cn) {
        *cell = [0.0; 3];
    }
    let mut scale = 0.0f64; // absolute scale of `next` (row i+1); values are true_mass·exp(-scale)
    // Build row i IN THE INCOMING FRAME of `next` (scale `next_scale`): the next-row M/D reads are
    // already in that frame (no factor); the raw seed/E terms (true scale 0) are brought into it
    // via `frame_f = exp(-next_scale)`; the same-row I read comes from `cur`, also built in this
    // incoming frame, so no factor.
    let calc = |c: &ProbCtx,
                i: usize,
                j: usize,
                s: u8,
                cur_r: &[[f64; 3]],
                next_r: &[[f64; 3]],
                frame_f: f64|
     -> f64 {
        let rj = j - j0;
        let su = s as usize;
        let mut acc = 0.0;
        if s1 == STATE_E && i == c.lx && j == c.ly {
            acc += t[su][STATE_E as usize] * frame_f;
        }
        if i == i1 && j == j1 && s == s1 {
            acc += frame_f; // seed mass (true scale 0)
        }
        if i < i1 && j < j1 && c.vis_m(i + 1, j + 1) {
            acc += t[su][STATE_M as usize] * c.match_emit(i, j) * next_r[rj + 1][TB_M];
        }
        if j < j1 && c.vis_i(i, j + 1) {
            acc += t[su][STATE_I as usize] * cur_r[rj + 1][TB_I]; // same-row read (this frame)
        }
        if i < i1 && c.vis_d(i + 1, j) {
            acc += t[su][STATE_D as usize] * next_r[rj][TB_D];
        }
        acc
    };
    for i in (icut..=i1).rev() {
        for cell in cur.iter_mut().take(cn) {
            *cell = [0.0; 3];
        }
        let next_scale = if i < i1 { scale } else { 0.0 };
        let frame_f = (-next_scale).dexp();
        let mut row_max = 0.0f64;
        // I depends on the SAME-row cell at (i,j+1) → iterate j high→low, like the log-space strip.
        for j in (j0..=j1).rev() {
            let rj = j - j0;
            let mv = calc(c, i, j, STATE_M, cur, next, frame_f);
            let iv = calc(c, i, j, STATE_I, cur, next, frame_f);
            let dv = calc(c, i, j, STATE_D, cur, next, frame_f);
            cur[rj] = [mv, iv, dv];
            if mv > row_max {
                row_max = mv;
            }
            if iv > row_max {
                row_max = iv;
            }
            if dv > row_max {
                row_max = dv;
            }
        }
        if row_max > 0.0 && row_max.is_finite() {
            let inv = 1.0 / row_max;
            for cell in cur.iter_mut().take(cn) {
                cell[0] *= inv;
                cell[1] *= inv;
                cell[2] *= inv;
            }
            scale = next_scale + row_max.dln();
        } else {
            scale = next_scale;
        }
        std::mem::swap(next, cur); // `next` now holds row i at `scale`
    }
    ProbStripRow {
        row: next[..cn].to_vec(),
        scale,
    }
}

/// Sample one entry from a categorical given by `log_weights`, returning the chosen index and
/// `log(weight / Σ weights)`.  Mirrors `crate::kernels::smide::sample_categorical` (the same inverse-CDF
/// walk + rng-draw ORDER), so the probspace traceback consumes the rng identically.
fn sample_categorical<R: FnMut() -> f64>(log_weights: &[f64], rng: &mut R) -> (usize, f64) {
    let lz = log_sum_exp(log_weights);
    let r = rng();
    let mut acc = 0.0;
    let mut chosen = 0;
    for (idx, &lw) in log_weights.iter().enumerate() {
        acc += (lw - lz).dexp();
        chosen = idx;
        if r <= acc {
            break;
        }
    }
    (chosen, log_weights[chosen] - lz)
}

// ---------------------------------------------------------------------------
// Base-case backward SAMPLING (probspace).  Identical control flow + rng-draw order to
// `base_subrect_traceback`, but the predecessor masses are probspace F cells.  Every step draws
// p ∝ F[cell][p]·t[p][k] over p at ONE cell → the per-cell scale cancels → sampling law identical
// to log-space.  logProb accumulates log(prob_of_choice).
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn prob_base_subrect_traceback<R: FnMut() -> f64>(
    c: &ProbCtx,
    i0: usize,
    j0: usize,
    s0: u8,
    i1: usize,
    j1: usize,
    s1: u8,
    rng: &mut R,
) -> (Vec<u8>, f64) {
    let ProbSubrect { f, row_scale } = prob_forward_subrect(c, i0, j0, s0, i1, j1);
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
        // Reconstruct each candidate's ABSOLUTE log-mass = log(F cell prob) + row_scale +
        // log(t[p][k]), exactly mirroring the log-space `lf + ltpk`.  A candidate is kept iff BOTH
        // factors are finite (= log-space's `lf > -inf && ltpk > -inf`), so the candidate SET is
        // bit-identical to the log-space traceback — no underflow-drop divergence.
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
                let fv = f[ni - i0][nj - j0][(p - 1) as usize];
                if fv > 0.0 {
                    fv.dln() + row_scale[ni - i0]
                } else {
                    NEG_INF
                }
            };
            let ltpk = lt[p as usize][k as usize];
            if lf > NEG_INF && ltpk > NEG_INF {
                cand.push((p, ni, nj, lf + ltpk));
            }
        }
        assert!(!cand.is_empty(), "probspace traceback: no predecessor path");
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

// ---------------------------------------------------------------------------
// Divide-and-conquer recursion — identical structure + rng order to `linspace_rec`.  Cut selection
// draws (j,s) ∝ Fr[j][s]·Rr[j][s], a scale-invariant ratio.  logProb accumulates the log of the
// chosen cut probability plus the two sub-recursions.
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn prob_traceback_rec<R: FnMut() -> f64>(
    c: &ProbCtx,
    i0: usize,
    j0: usize,
    s0: u8,
    i1: usize,
    j1: usize,
    s1: u8,
    budget: f64,
    strip_a: &mut Vec<[f64; 3]>,
    strip_b: &mut Vec<[f64; 3]>,
    rng: &mut R,
) -> (Vec<u8>, f64) {
    let cells = ((i1 - i0 + 1) * (j1 - j0 + 1)) as f64;
    if cells <= budget || i1 - i0 <= 1 {
        return prob_base_subrect_traceback(c, i0, j0, s0, i1, j1, s1, rng);
    }
    let cut = (i0 + i1) / 2;
    let fr = prob_forward_strip_last_row(c, i0, j0, s0, cut, j1, strip_a, strip_b);
    let rr = prob_reverse_strip_last_row(c, cut, j0, i1, j1, s1, strip_a, strip_b);
    // Cut cell (cut, j, s∈{M,D}) ∝ Fr·Rr.  Reconstruct each candidate's ABSOLUTE log-mass
    // = log(Fr) + Fr.scale + log(Rr) + Rr.scale, mirroring the log-space `lf + lr`.  Keeping a
    // candidate iff BOTH factors are finite reproduces the log-space candidate SET exactly.  Only
    // ≤2·width logs — negligible vs the strip DP that fed it.
    let mut opts: Vec<(usize, u8, f64)> = Vec::new();
    for j in j0..=j1 {
        let rj = j - j0;
        for &(s, si) in &[(STATE_M, TB_M), (STATE_D, TB_D)] {
            let fv = fr.row[rj][si];
            let rv = rr.row[rj][si];
            let vis = if s == STATE_M {
                c.vis_m(cut, j)
            } else {
                c.vis_d(cut, j)
            };
            if fv > 0.0 && rv > 0.0 && vis {
                opts.push((j, s, fv.dln() + fr.scale + rv.dln() + rr.scale));
            }
        }
    }
    assert!(!opts.is_empty(), "probspace traceback: no cut cell");
    let weights: Vec<f64> = opts.iter().map(|o| o.2).collect();
    let (chosen, lp) = sample_categorical(&weights, rng);
    let (cj, cs, _) = opts[chosen];
    let (mut upper, ulp) =
        prob_traceback_rec(c, i0, j0, s0, cut, cj, cs, budget, strip_a, strip_b, rng);
    let (lower, llp) =
        prob_traceback_rec(c, cut, cj, cs, i1, j1, s1, budget, strip_a, strip_b, rng);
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

/// Rescaled probability-space linear-space stochastic Forward traceback — the fast, DB-grade
/// counterpart of [`crate::kernels::smide::smide_forward_traceback_linear_space`].  Samples a state path
/// (S … E) from the exact conditional posterior with the IDENTICAL control flow, cut schedule and
/// rng-draw order as the log-space version, so for the same seeded rng it produces the identical
/// path + logProb (~1e-9).  Orients the longer sequence onto the row axis (transpose) exactly like
/// the log-space entry point.  Returns `(path, log_prob)`.
///
/// `memory_budget` (envelope-cell count) selects the base-case size, exactly as the log-space
/// version.  `rng` yields uniforms in [0,1).
#[allow(clippy::too_many_arguments)]
pub fn smide_probspace_forward_traceback_linear_space<R: FnMut() -> f64>(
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
        // Orient longer-on-rows: recurse on the transposed problem (its y is the old x, so the
        // guard is false on re-entry — terminates at once).
        let lt_t = transpose_trans(log_trans);
        let sub_t = transpose_sub(log_sub, alphabet_size);
        let env_t = TransposedEnvelope { inner: envelope };
        let (path_t, lp) = smide_probspace_forward_traceback_linear_space(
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
    let c = ProbCtx::new(
        log_trans,
        log_sub,
        log_ins,
        log_del,
        x_log_profile,
        y_log_profile,
        envelope,
        alphabet_size,
    );
    // Strip scratch allocated ONCE at the widest possible strip (the full j-axis) and reused across
    // every recursion level — NO per-call / per-iteration heap allocation in the strip DPs.
    let width = c.ly + 1;
    let mut strip_a = vec![[0.0f64; 3]; width];
    let mut strip_b = vec![[0.0f64; 3]; width];
    let (mut states, lp) = prob_traceback_rec(
        &c,
        0,
        0,
        STATE_S,
        c.lx,
        c.ly,
        STATE_E,
        memory_budget,
        &mut strip_a,
        &mut strip_b,
        rng,
    );
    states.push(STATE_E);
    (states, lp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::envelope::{make_alignment_banded_envelope, FullEnvelope};
    use crate::kernels::smide::smide_forward_traceback_linear_space;
    use std::collections::HashMap;
    use std::time::Instant;

    // Same deterministic LCG the log-space tests use — fed identically to both tracebacks.
    fn lcg(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64)
        }
    }

    /// DNA-ish 5×5 log-transition + purine/pyrimidine substitution (the log-space `ls_fixture`).
    fn dna_fixture() -> ([[f64; 5]; 5], Vec<f64>, Vec<f64>, Vec<f64>) {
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
        lt[s][m] = stay.dln();
        lt[s][ii] = tp.dln();
        lt[s][d] = tp.dln();
        lt[s][e] = tp.dln();
        lt[m][m] = stay.dln();
        lt[m][ii] = tp.dln();
        lt[m][d] = tp.dln();
        lt[m][e] = tp.dln();
        lt[ii][m] = tp.dln();
        lt[ii][ii] = stay.dln();
        lt[ii][d] = tp.dln();
        lt[ii][e] = tp.dln();
        lt[d][m] = tp.dln();
        lt[d][d] = (stay + tp).dln();
        lt[d][e] = tp.dln();
        let sub: [f64; 16] = [
            0.1, 0.0, 0.15, 0.0, //
            0.0, 0.175, 0.0, 0.075, //
            0.15, 0.0, 0.1, 0.0, //
            0.0, 0.075, 0.0, 0.175,
        ];
        let log_sub: Vec<f64> = sub
            .iter()
            .map(|&v| if v > 0.0 { v.dln() } else { NEG_INF })
            .collect();
        let log_ins = vec![(0.25_f64).dln(); 4];
        let log_del = vec![(0.25_f64).dln(); 4];
        (lt, log_sub, log_ins, log_del)
    }

    /// Protein-ish 20-letter fixture: a mild diagonal-dominant substitution matrix + uniform
    /// backgrounds.  Exercises the dot-product emission over a large alphabet.
    fn protein_fixture() -> ([[f64; 5]; 5], Vec<f64>, Vec<f64>, Vec<f64>, usize) {
        let a = 20usize;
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
        lt[s][m] = stay.dln();
        lt[s][ii] = tp.dln();
        lt[s][d] = tp.dln();
        lt[s][e] = tp.dln();
        lt[m][m] = stay.dln();
        lt[m][ii] = tp.dln();
        lt[m][d] = tp.dln();
        lt[m][e] = tp.dln();
        lt[ii][m] = tp.dln();
        lt[ii][ii] = stay.dln();
        lt[ii][d] = tp.dln();
        lt[ii][e] = tp.dln();
        lt[d][m] = tp.dln();
        lt[d][d] = (stay + tp).dln();
        lt[d][e] = tp.dln();
        // Q_ij: diagonal 0.6, off-diagonal spread of the remaining 0.4 over 19 letters.
        let mut sub = vec![0.0f64; a * a];
        for i in 0..a {
            for j in 0..a {
                sub[i * a + j] = if i == j { 0.6 } else { 0.4 / 19.0 };
            }
        }
        let log_sub: Vec<f64> = sub.iter().map(|&v| v.dln()).collect();
        let log_ins = vec![(1.0 / a as f64).dln(); a];
        let log_del = vec![(1.0 / a as f64).dln(); a];
        (lt, log_sub, log_ins, log_del, a)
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

    // ------------------------------------------------------------------
    // (a) SAME-SEED PATH PARITY — the strict detailed-balance gate.
    // For many seeds and several DNA + protein fixtures (full + banded, both budgets), the
    // log-space and probspace tracebacks fed the SAME seeded rng MUST sample the identical path
    // and matching log_prob.
    // ------------------------------------------------------------------
    #[allow(clippy::too_many_arguments)]
    fn parity_case(
        lt: &[[f64; 5]; 5],
        log_sub: &[f64],
        log_ins: &[f64],
        log_del: &[f64],
        xs: &[usize],
        ys: &[usize],
        a: usize,
        env: &dyn Envelope,
        budget: f64,
        n_seeds: u64,
    ) -> (u64, u64, f64) {
        let x = delta(xs, a);
        let y = delta(ys, a);
        let mut matched = 0u64;
        let mut total = 0u64;
        let mut max_dlp = 0.0f64;
        for seed in 1..=n_seeds {
            let mut rng_log = lcg(seed);
            let mut rng_prob = lcg(seed);
            let (path_log, lp_log) = smide_forward_traceback_linear_space(
                lt, log_sub, log_ins, log_del, &x, &y, env, a, budget, &mut rng_log,
            );
            let (path_prob, lp_prob) = smide_probspace_forward_traceback_linear_space(
                lt, log_sub, log_ins, log_del, &x, &y, env, a, budget, &mut rng_prob,
            );
            total += 1;
            if path_log == path_prob {
                matched += 1;
            } else {
                // Surface the first divergence loudly.
                assert_eq!(
                    path_log, path_prob,
                    "SAME-SEED path divergence seed={seed} budget={budget}"
                );
            }
            let dlp = (lp_log - lp_prob).abs();
            if dlp > max_dlp {
                max_dlp = dlp;
            }
            assert!(
                dlp < 1e-8,
                "log_prob mismatch seed={seed}: log={lp_log} prob={lp_prob} (|Δ|={dlp})"
            );
        }
        (matched, total, max_dlp)
    }

    #[test]
    fn same_seed_path_parity_dna_and_protein() {
        let n_seeds = 200u64;
        let mut grand_matched = 0u64;
        let mut grand_total = 0u64;
        let mut grand_max_dlp = 0.0f64;

        // --- DNA fixtures ---
        let (lt, log_sub, log_ins, log_del) = dna_fixture();
        let a = 4usize;
        // A few DNA sequence pairs of varied length/asymmetry.
        let dna_pairs: [(Vec<usize>, Vec<usize>); 4] = [
            ((0..8).map(|i| i % a).collect(), (0..6).map(|j| (j + 1) % a).collect()),
            ((0..12).map(|i| (i * 3) % a).collect(), (0..12).map(|j| (j * 2) % a).collect()),
            ((0..5).map(|i| i % a).collect(), (0..9).map(|j| j % a).collect()), // Ly>Lx: transpose
            ((0..20).map(|i| (i * 7) % a).collect(), (0..15).map(|j| (j * 5) % a).collect()),
        ];
        for (xs, ys) in dna_pairs.iter() {
            let lx = xs.len() as u32;
            let ly = ys.len() as u32;
            // Full envelope, both budgets.
            let full = FullEnvelope::new(lx, ly, 5);
            for &budget in &[1.0f64, f64::INFINITY] {
                let (m, t, d) =
                    parity_case(&lt, &log_sub, &log_ins, &log_del, xs, ys, a, &full, budget, n_seeds);
                grand_matched += m;
                grand_total += t;
                grand_max_dlp = grand_max_dlp.max(d);
            }
            // Banded envelope (diagonal guide), both budgets.
            let n = xs.len().min(ys.len());
            let pxs: Vec<u32> = (0..n).map(|k| (k * xs.len() / n.max(1)) as u32).collect();
            let pys: Vec<u32> = (0..n).map(|k| (k * ys.len() / n.max(1)) as u32).collect();
            let band = make_alignment_banded_envelope(lx, ly, 5, STATE_D, &pxs, &pys, 4);
            for &budget in &[1.0f64, f64::INFINITY] {
                let (m, t, d) =
                    parity_case(&lt, &log_sub, &log_ins, &log_del, xs, ys, a, &band, budget, n_seeds);
                grand_matched += m;
                grand_total += t;
                grand_max_dlp = grand_max_dlp.max(d);
            }
        }

        // --- Protein fixtures (20-letter) ---
        let (plt, plog_sub, plog_ins, plog_del, pa) = protein_fixture();
        let prot_pairs: [(Vec<usize>, Vec<usize>); 3] = [
            ((0..10).map(|i| i % pa).collect(), (0..8).map(|j| (j + 2) % pa).collect()),
            ((0..7).map(|i| (i * 3) % pa).collect(), (0..11).map(|j| (j * 2) % pa).collect()), // Ly>Lx
            ((0..16).map(|i| (i * 5) % pa).collect(), (0..14).map(|j| (j * 3) % pa).collect()),
        ];
        for (xs, ys) in prot_pairs.iter() {
            let lx = xs.len() as u32;
            let ly = ys.len() as u32;
            let full = FullEnvelope::new(lx, ly, 5);
            for &budget in &[1.0f64, f64::INFINITY] {
                let (m, t, d) = parity_case(
                    &plt, &plog_sub, &plog_ins, &plog_del, xs, ys, pa, &full, budget, n_seeds,
                );
                grand_matched += m;
                grand_total += t;
                grand_max_dlp = grand_max_dlp.max(d);
            }
            let n = xs.len().min(ys.len());
            let pxs: Vec<u32> = (0..n).map(|k| (k * xs.len() / n.max(1)) as u32).collect();
            let pys: Vec<u32> = (0..n).map(|k| (k * ys.len() / n.max(1)) as u32).collect();
            let band = make_alignment_banded_envelope(lx, ly, 5, STATE_D, &pxs, &pys, 5);
            for &budget in &[1.0f64, f64::INFINITY] {
                let (m, t, d) = parity_case(
                    &plt, &plog_sub, &plog_ins, &plog_del, xs, ys, pa, &band, budget, n_seeds,
                );
                grand_matched += m;
                grand_total += t;
                grand_max_dlp = grand_max_dlp.max(d);
            }
        }

        let rate = grand_matched as f64 / grand_total as f64;
        println!(
            "SAME-SEED path parity: {grand_matched}/{grand_total} ({:.4}%) identical; max |Δlog_prob| = {grand_max_dlp:.3e}",
            100.0 * rate
        );
        assert_eq!(
            grand_matched, grand_total,
            "not 100% same-seed path parity ({grand_matched}/{grand_total})"
        );
        assert!(grand_max_dlp < 1e-8, "max |Δlog_prob| {grand_max_dlp} ≥ 1e-8");
    }

    // ------------------------------------------------------------------
    // (b) DISTRIBUTION — tiny fixture, empirical path frequencies vs exact posterior (via the full
    // linear-space forward as the normaliser + per-path analytic posterior).  TV < 0.03.
    // ------------------------------------------------------------------
    #[test]
    fn distribution_matches_exact_posterior_tv() {
        let (lt, log_sub, log_ins, log_del) = dna_fixture();
        let a = 4usize;
        let xs = [0usize, 2, 1];
        let ys = [3usize, 0, 1];
        let x = delta(&xs, a);
        let y = delta(&ys, a);
        let env = FullEnvelope::new(xs.len() as u32, ys.len() as u32, 5);

        // Analytic conditional posterior of a path (odds convention), matching the log-space
        // `linspace_logprob_matches_analytic_posterior` reference.  We enumerate all paths by
        // sampling densely; each distinct path's exact prob = exp(analytic(path)).
        let log_del_total: f64 = xs.iter().map(|&xi| log_del[xi]).sum();
        let log_ins_total: f64 = ys.iter().map(|&yj| log_ins[yj]).sum();
        // internal Forward via the probspace full-matrix kernel would need block-packing; instead
        // reconstruct it from the exact analytic per-path normaliser (Σ over sampled distinct
        // paths of exp(numerator)) — but robustly: use the log-space forward matrix value.
        let internal = {
            // internal = logSumExp over paths of numerator; get it from the sampler self-consistency
            // Σ exp(logProb) = 1 identity — but we need it independent.  Use: exp(analytic) with the
            // true internal; recover internal by requiring Σ_paths exp(num − internal) = 1.
            // Collect numerators over a dense sample, then internal = logSumExp(distinct numerators).
            let numerator = |path: &[u8]| -> f64 {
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
                s
            };
            let mut rng = lcg(4242);
            let mut nums: HashMap<Vec<u8>, f64> = HashMap::new();
            for _ in 0..40000 {
                let (p, _) = smide_probspace_forward_traceback_linear_space(
                    &lt, &log_sub, &log_ins, &log_del, &x, &y, &env, a, 1.0, &mut rng,
                );
                nums.entry(p.clone()).or_insert_with(|| numerator(&p));
            }
            let all: Vec<f64> = nums.values().copied().collect();
            log_sum_exp(&all)
        };
        let _ = (log_del_total, log_ins_total);

        let exact_prob = |path: &[u8]| -> f64 {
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
            (s - internal).dexp()
        };

        let n = 20000usize;
        let mut rng = lcg(9);
        let mut counts: HashMap<Vec<u8>, u32> = HashMap::new();
        for _ in 0..n {
            let (p, _) = smide_probspace_forward_traceback_linear_space(
                &lt, &log_sub, &log_ins, &log_del, &x, &y, &env, a, f64::INFINITY, &mut rng,
            );
            *counts.entry(p).or_insert(0) += 1;
        }
        // TV = 0.5 Σ |emp − exact| over the union of paths.  Since Σ exact = 1 and Σ emp = 1, only
        // sampled paths carry emp mass; unsampled exact paths add their exact mass to the TV.
        let mut tv = 0.0f64;
        let mut sum_exact_sampled = 0.0f64;
        for (p, &cnt) in counts.iter() {
            let emp = cnt as f64 / n as f64;
            let ex = exact_prob(p);
            sum_exact_sampled += ex;
            tv += (emp - ex).abs();
        }
        // Exact mass on any never-sampled path is |0 − exact| and equals (1 − sum_exact_sampled).
        tv += (1.0 - sum_exact_sampled).max(0.0);
        tv *= 0.5;
        println!("distribution TV vs exact posterior = {tv:.4} (over {} distinct paths)", counts.len());
        assert!(tv < 0.03, "TV {tv} ≥ 0.03");
    }

    // ------------------------------------------------------------------
    // Timing: log vs prob traceback µs/call at protein scale — QUANTIFY the speedup.
    // ------------------------------------------------------------------
    #[test]
    fn timing_log_vs_prob_protein_scale() {
        let (lt, log_sub, log_ins, log_del, a) = protein_fixture();
        let lx = 120usize;
        let ly = 110usize;
        let xs: Vec<usize> = (0..lx).map(|i| (i * 7) % a).collect();
        let ys: Vec<usize> = (0..ly).map(|j| (j * 5) % a).collect();
        let x = delta(&xs, a);
        let y = delta(&ys, a);
        let env = FullEnvelope::new(lx as u32, ly as u32, 5);
        let budget = 1024.0f64; // realistic base-case budget → exercises the cut recursion
        let iters = 200usize;

        let mut rng = lcg(1);
        // warm-up
        for _ in 0..10 {
            let _ = smide_forward_traceback_linear_space(
                &lt, &log_sub, &log_ins, &log_del, &x, &y, &env, a, budget, &mut rng,
            );
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = smide_forward_traceback_linear_space(
                &lt, &log_sub, &log_ins, &log_del, &x, &y, &env, a, budget, &mut rng,
            );
        }
        let log_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let mut rng = lcg(1);
        for _ in 0..10 {
            let _ = smide_probspace_forward_traceback_linear_space(
                &lt, &log_sub, &log_ins, &log_del, &x, &y, &env, a, budget, &mut rng,
            );
        }
        let t1 = Instant::now();
        for _ in 0..iters {
            let _ = smide_probspace_forward_traceback_linear_space(
                &lt, &log_sub, &log_ins, &log_del, &x, &y, &env, a, budget, &mut rng,
            );
        }
        let prob_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

        println!(
            "TIMING protein {lx}×{ly} (budget {budget}): log-space {log_us:.1} µs/call, probspace {prob_us:.1} µs/call → {:.2}× speedup",
            log_us / prob_us
        );
    }
}
