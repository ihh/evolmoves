//! Rescaled probability-space SMIDE Forward (result-only) — the fast Rust
//! counterpart of the log-space [`crate::kernels::smide::SmideForwardMatrix`], and the
//! port of the validated TypeScript reference `ts/smide-probspace.ts`
//! (`smideProbspaceLogForward` / `smideProbspaceLogForwardLinear`).
//!
//! The log-space DP spends ~36 transcendental (exp/ln) ops per cell (a per-cell
//! `logSumExp` over the alphabet for the match emission + 3× `logSumExp(&[4])`
//! for the M/I/D recurrence).  This runs the SAME recurrence in LINEAR
//! probability space: the profiles / transitions are exponentiated ONCE, so the
//! per-cell match emission is a plain dot product and the M/I/D recurrence is
//! mul-add — ZERO per-cell transcendentals — with a per-row rescale (a running
//! `log_scale`) for numerical range.  The result matches
//! `SmideForwardMatrix::get_log_forward()` to ~1e-12.
//!
//! The one subtlety (matching the TS `startF`): the Start terms S→{M,I,D} are
//! scale-0 raw probabilities, so they must be brought into the incoming row's
//! frame by multiplying by `exp(-prev_scale)` before entering the recurrence.
//!
//! Input convention matches [`crate::kernels::smide::SmideForwardMatrix::new_blocky`]:
//! log-space transitions, block-packed `log_sub`, `log_ins`/`log_del`, x/y log
//! profiles, `alphabet_size`, `block_size`.  These are the FULL-envelope kernels:
//! the DP loops plain integer bounds (`i>0`, `j>0`) with NO per-cell
//! `envelope.visits()` call.  A genuinely banded envelope goes to
//! `build_probspace_forward_matrix_enveloped`, whose §X4 arm TRANSPOSES the band's per-`j`
//! `[begin, end)` x-ranges into per-`i` lists of live `j` and loops those directly — see the
//! comment on that function for why a per-row hull does not work and for the byte-identity
//! argument.

use crate::numerics::detm::DetMath;
use crate::kernels::envelope::{Envelope, STATE_D, STATE_E, STATE_I, STATE_M, STATE_S};
use crate::kernels::hmm::{LogProfile, LogTrans5};
use crate::numerics::math::{log_sum_exp, NEG_INF};

/// Exponentiated preprocessing shared with the log-space Forward.  Identical
/// math (log-space precompute), exp'd once for the linear-space DP.  Mirrors
/// `ts/smide-probspace.ts:smideProbspacePrep`.
struct ProbspacePrep {
    /// `trans[s][t]` = exp(log_trans[s][t]) — the transition probabilities.
    trans: [[f64; 5]; 5],
    /// `px_odds[i * a + k]` = exp(xOdds[i][k]); shape `lx × A`.
    px_odds: Vec<f64>,
    /// `py[j * a + k]` = exp(y[j][k]); shape `ly × A`.
    py: Vec<f64>,
    /// `exd[i]` = exp(log E_D(i)); length `lx`.
    exd: Vec<f64>,
    /// `eyi[j]` = exp(log E_I(j)); length `ly`.
    eyi: Vec<f64>,
    /// Path-independent del/ins totals added to the internal forward.
    log_del_total: f64,
    log_ins_total: f64,
    alphabet_size: usize,
}

/// Build the exponentiated preprocessing — the log-space precompute of
/// `SmideForwardMatrix::new_blocky` (block-packed `log_sub`), then `exp`'d once.
#[allow(clippy::too_many_arguments)]
fn probspace_prep(
    log_trans: &LogTrans5,
    log_sub: &[f64],   // alphabet_size × block_size row-major (block-packed)
    log_ins: &[f64],   // alphabet_size
    log_del: &[f64],   // alphabet_size
    x_log_profile: &LogProfile,
    y_log_profile: &LogProfile,
    alphabet_size: usize,
    block_size: usize,
) -> ProbspacePrep {
    let a = alphabet_size;
    let bs = block_size;
    let lx = x_log_profile.len();
    let ly = y_log_profile.len();
    assert_eq!(log_sub.len(), a * bs); // block-packed: numBlocks·bs²
    assert_eq!(log_ins.len(), a);
    assert_eq!(log_del.len(), a);
    for prof in x_log_profile {
        assert_eq!(prof.len(), a);
    }
    for prof in y_log_profile {
        assert_eq!(prof.len(), a);
    }

    // Per-position single-sequence backgrounds (same as the log-space kernel).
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
    let log_del_total: f64 = log_ex_d.iter().sum();
    let log_ins_total: f64 = log_ey_i.iter().sum();

    // xOdds[i][j] = log Σ_{κ in j's block} (x[i][κ] + log_sub[κ][j]); confined
    // to j's class block (cross-block log_sub = −∞) — O(C·A²), bit-identical.
    let mut log_x_odds = vec![NEG_INF; lx * a];
    let mut row = vec![NEG_INF; bs];
    for i in 0..lx {
        for j in 0..a {
            let c = j / bs;
            let bbase = c * bs * bs + (j - c * bs); // block-packed offset for child j
            let anc_off = c * bs;
            for kk in 0..bs {
                row[kk] = x_log_profile[i][anc_off + kk] + log_sub[bbase + kk * bs];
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

    ProbspacePrep {
        trans,
        px_odds,
        py,
        exd,
        eyi,
        log_del_total,
        log_ins_total,
        alphabet_size: a,
    }
}

// State indices into the 5×5 transition matrix.
const S: usize = STATE_S as usize;
const M: usize = STATE_M as usize;
const I: usize = STATE_I as usize;
const D: usize = STATE_D as usize;
const E: usize = STATE_E as usize;

/// The retained rescaled-probspace full Forward matrix + its per-row cumulative
/// log-scale — the shared core of the result-only [`probspace_log_forward_full`]
/// and the WASM-exposed [`crate::wasm_api::SmideProbspaceForwardMatrix`] (whose
/// lazy `get_log_f` reads `ln(F[i][j][s]) + cum_scale[i]`, so the TS
/// `smideTraceback` walk over it samples the SAME path the log full-matrix
/// traceback would — DB-safe to ~1e-13).  Mirrors the TS `ProbspaceForwardMatrix`
/// (`ts/smide-probspace.ts:buildProbspaceForwardMatrix`).  FULL-envelope only.
pub struct ProbspaceForwardMatrix {
    /// Flat row-major `F[(i*(ly+1) + j)*3 + s]`: linear-space cell mass, scaled by
    /// `exp(cum_scale[i])`; `s ∈ {M=0, I=1, D=2}`.
    pub f: Vec<f64>,
    pub cum_scale: Vec<f64>,
    /// Odds-convention absorbing Forward (the internal `get_log_f(Lx,Ly,E)` — WITHOUT del/ins totals).
    pub log_forward_internal: f64,
    pub log_del_total: f64,
    pub log_ins_total: f64,
    pub lx: usize,
    pub ly: usize,
}

impl ProbspaceForwardMatrix {
    /// Total log-Forward likelihood (= internal + logDelTotal + logInsTotal) —
    /// matches `SmideForwardMatrix::get_log_forward()` to ~1e-12.
    #[inline]
    pub fn get_log_forward(&self) -> f64 {
        self.log_forward_internal + self.log_del_total + self.log_ins_total
    }

    /// Log forward at `(i, j, state)` — matches `SmideForwardMatrix::get_log_f`
    /// exactly (E → internal; S → origin; M/I/D → `ln(F)+cum_scale`; out-of-bounds
    /// / zero mass → −∞).  The `f` state index is M→0, I→1, D→2.  This is the cell
    /// read that lets `smide_traceback` walk the probspace matrix and sample the
    /// SAME path (+ accumulate the SAME conditional density) TS's probspace
    /// `smideTraceback` does — the DB-safe probspace-vs-log alignment.  (The WASM
    /// wrapper [`crate::wasm_api::SmideProbspaceForwardMatrixWasm`] delegates here.)
    #[inline]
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
            s if s == STATE_E => {
                if i == self.lx && j == self.ly {
                    self.log_forward_internal
                } else {
                    NEG_INF
                }
            }
            // F index: M→0, I→1, D→2 (mirroring the log SmideForwardMatrix::get_log_f).
            s if s == STATE_M || s == STATE_I || s == STATE_D => {
                let off = if s == STATE_M {
                    0
                } else if s == STATE_I {
                    1
                } else {
                    2
                };
                let p = self.f[(i * (self.ly + 1) + j) * 3 + off];
                if p > 0.0 {
                    p.dln() + self.cum_scale[i]
                } else {
                    NEG_INF
                }
            }
            _ => NEG_INF,
        }
    }
}

/// Full-matrix rescaled probability-space log-Forward — matches
/// `SmideForwardMatrix::get_log_forward()` (and the TS
/// `smideProbspaceLogForward`) to ~1e-12.
///
/// Stores the whole `(Lx+1)×(Ly+1)×3` matrix in linear probability space with a
/// per-row cumulative scale (`cum_scale[i]` = cumulative log of the row-max
/// divisors applied through row i).
#[allow(clippy::too_many_arguments)]
pub fn probspace_log_forward_full(
    log_trans: &LogTrans5,
    log_sub: &[f64],
    log_ins: &[f64],
    log_del: &[f64],
    x_log_profile: &LogProfile,
    y_log_profile: &LogProfile,
    alphabet_size: usize,
    block_size: usize,
) -> f64 {
    let m = build_probspace_forward_matrix(
        log_trans, log_sub, log_ins, log_del, x_log_profile, y_log_profile, alphabet_size,
        block_size,
    );
    m.log_forward_internal + m.log_del_total + m.log_ins_total
}

/// Build + retain the rescaled-probspace full Forward matrix (see
/// [`ProbspaceForwardMatrix`]).  The DP body is identical to the result-only
/// forward; it just keeps `f` + `cum_scale` for the WASM traceback backing.
#[allow(clippy::too_many_arguments)]
/// INC-O2f: the SMIDE Forward's per-match-cell emission dot `Σ_k px_odds[k]·py[k]` over the A-alphabet.
/// This is the Forward's dominant per-cell work (O(L²·A)) and the one SIMD-able part — the M/I/D state
/// combines are O(1)/cell with a DP dependency, not vectorizable.  In Throughput (`--fast`) it routes through
/// the shared reassociated `f64x4` FMA dot (the exact O2c primitive the Felsenstein peel already uses); in
/// Audit it runs the scalar loop BIT-IDENTICALLY to the original (same operands, same order) ⇒ the audit
/// tier + engine-logsub-parity stay 0.00e+0.  The profile (2026-10-25 length sweep) shows the Forward grows
/// super-linearly to ~47% of the chain by L=480 — the one remaining hotspot whose share rises with alignment
/// length, hence the asymptotic SIMD target for long protein alignments.
#[inline]
fn emit_match_dot(throughput: bool, px: &[f64], py: &[f64]) -> f64 {
    if throughput {
        crate::kernels::felsenstein_probspace::dot_fast_reassoc(px, py)
    } else {
        let mut s = 0.0f64;
        for k in 0..px.len() {
            s += px[k] * py[k];
        }
        s
    }
}

pub fn build_probspace_forward_matrix(
    log_trans: &LogTrans5,
    log_sub: &[f64],
    log_ins: &[f64],
    log_del: &[f64],
    x_log_profile: &LogProfile,
    y_log_profile: &LogProfile,
    alphabet_size: usize,
    block_size: usize,
) -> ProbspaceForwardMatrix {
    let lx = x_log_profile.len();
    let ly = y_log_profile.len();
    let p = probspace_prep(
        log_trans, log_sub, log_ins, log_del, x_log_profile, y_log_profile, alphabet_size,
        block_size,
    );
    let a = p.alphabet_size;
    let throughput = !crate::numerics::exec_mode::mode().is_audit(); // INC-O2f: --fast SIMD emission dot
    let trans = &p.trans;

    // F[i][j] = [pM, pI, pD] in linear space, scaled by exp(cum_scale[i]).
    // Flat row-major: F[(i*(ly+1) + j)*3 + s].
    let stride = (ly + 1) * 3;
    let mut f = vec![0.0f64; (lx + 1) * stride];
    let mut cum_scale = vec![0.0f64; lx + 1];

    for i in 0..=lx {
        let prev_scale = if i > 0 { cum_scale[i - 1] } else { 0.0 };
        // Start terms S→{M,I,D} are scale-0 raw probs; bring them into the
        // incoming frame `exp(prev_scale)` that M/D read row i-1 at.
        let start_f = (-prev_scale).dexp();
        let mut row_max = 0.0f64;
        for j in 0..=ly {
            let base = (i * (ly + 1) + j) * 3;
            // Match
            if i > 0 && j > 0 {
                let pxo = (i - 1) * a;
                let pyj = (j - 1) * a;
                let emit = emit_match_dot(throughput, &p.px_odds[pxo..pxo + a], &p.py[pyj..pyj + a]);
                let match_emit = emit / (p.exd[i - 1] * p.eyi[j - 1]);
                let pb = ((i - 1) * (ly + 1) + (j - 1)) * 3;
                let mut prev = if i == 1 && j == 1 {
                    trans[S][M] * start_f
                } else {
                    0.0
                };
                prev += f[pb] * trans[M][M] + f[pb + 1] * trans[I][M] + f[pb + 2] * trans[D][M];
                f[base] = prev * match_emit;
            }
            // Insert
            if j > 0 {
                let pb = (i * (ly + 1) + (j - 1)) * 3;
                let mut prev = if i == 0 && j == 1 {
                    trans[S][I] * start_f
                } else {
                    0.0
                };
                prev += f[pb] * trans[M][I] + f[pb + 1] * trans[I][I] + f[pb + 2] * trans[D][I];
                f[base + 1] = prev;
            }
            // Delete
            if i > 0 {
                let pb = ((i - 1) * (ly + 1) + j) * 3;
                let mut prev = if i == 1 && j == 0 {
                    trans[S][D] * start_f
                } else {
                    0.0
                };
                prev += f[pb] * trans[M][D] + f[pb + 1] * trans[I][D] + f[pb + 2] * trans[D][D];
                f[base + 2] = prev;
            }
            if f[base] > row_max {
                row_max = f[base];
            }
            if f[base + 1] > row_max {
                row_max = f[base + 1];
            }
            if f[base + 2] > row_max {
                row_max = f[base + 2];
            }
        }
        // Rescale row i by its max (keeps values O(1)); accumulate the log-scale.
        if row_max > 0.0 && row_max.is_finite() {
            let inv = 1.0 / row_max;
            for j in 0..=ly {
                let base = (i * (ly + 1) + j) * 3;
                f[base] *= inv;
                f[base + 1] *= inv;
                f[base + 2] *= inv;
            }
            cum_scale[i] = prev_scale + row_max.dln();
        } else {
            cum_scale[i] = prev_scale; // empty row
        }
    }

    // Final E: log Σ_s F[Lx][Ly][s]·trans[s][E] + cum_scale[Lx]  (+ empty S→E).
    let end = (lx * (ly + 1) + ly) * 3;
    let mut e_sum = f[end] * trans[M][E] + f[end + 1] * trans[I][E] + f[end + 2] * trans[D][E];
    let log_forward_internal: f64 = if lx == 0 && ly == 0 {
        // cum_scale[0] = 0; the S→E shortcut is unscaled.
        e_sum += trans[S][E];
        e_sum.dln() + cum_scale[lx]
    } else if e_sum > 0.0 {
        e_sum.dln() + cum_scale[lx]
    } else {
        NEG_INF
    };
    ProbspaceForwardMatrix {
        f,
        cum_scale,
        log_forward_internal,
        log_del_total: p.log_del_total,
        log_ins_total: p.log_ins_total,
        lx,
        ly,
    }
}

/// ENVELOPE-AWARE build + retain (the transcendental-free counterpart of the log-space
/// [`crate::kernels::smide::SmideForwardMatrix`] for a NON-FULL envelope — banded / local / minimal-realign).
/// Mirrors `build_probspace_forward_matrix` but gates each state on the CANONICAL
/// `env.visits(i, j, state)` predicate (so it reproduces ANY envelope — including a disconnected
/// minimal-realign band — bit-for-bit vs `SmideForwardMatrix`), retaining `f` + `cum_scale` for the
/// `get_log_f` traceback backing.  Port of `ts/smide-probspace.ts:buildProbspaceForwardMatrixEnveloped`.
#[allow(clippy::too_many_arguments)]
pub fn build_probspace_forward_matrix_enveloped(
    log_trans: &LogTrans5,
    log_sub: &[f64],
    log_ins: &[f64],
    log_del: &[f64],
    x_log_profile: &LogProfile,
    y_log_profile: &LogProfile,
    alphabet_size: usize,
    block_size: usize,
    env: &dyn Envelope,
) -> ProbspaceForwardMatrix {
    let lx = x_log_profile.len();
    let ly = y_log_profile.len();
    let p = probspace_prep(
        log_trans, log_sub, log_ins, log_del, x_log_profile, y_log_profile, alphabet_size,
        block_size,
    );
    let a = p.alphabet_size;
    let throughput = !crate::numerics::exec_mode::mode().is_audit(); // INC-O2f: --fast SIMD emission dot
    let trans = &p.trans;

    let stride = (ly + 1) * 3;
    let mut f = vec![0.0f64; (lx + 1) * stride];
    let mut cum_scale = vec![0.0f64; lx + 1];

    // §X4 BAND-COMPACT ITERATION.  ⛔ The pre-§X4 sweep sized BOTH loops at the full
    // `(lx+1)×(ly+1)` rectangle and masked each cell with THREE calls to the virtual
    // `env.visits(i, j, state)` — then paid a 3-way row-max compare and a 3-way rescale multiply on
    // every one of those cells too.  MEASURED on BB12029 `nniAlign` under the F2.10 minimal-realign
    // envelope, the band is **3–17 % occupied**, so ~90 % of that work was on cells that are never
    // written and carry no mass.  ⚠ And a per-row `[jlo, jhi)` hull does NOT fix it: MEASURED, the
    // hull covers **93–98 %** of the rectangle, because the band is contiguous along `i` PER `j`
    // (that is the axis `CoordEnvelope` stores) and a sparse scatter along `j` per `i` (1000–1500
    // non-contiguous lanes per call).  ⇒ the band must be TRANSPOSED, not hulled.
    //
    // ✔ BYTE-IDENTICAL by construction, not by measurement: a cell outside the band is never
    // written either way, so it keeps its `vec![0.0]` init — it cannot raise `row_max` (the test is
    // a strict `>` from `0.0`) and `0.0 * inv == 0.0` for the finite positive `inv` the guard
    // admits.  Skipping such a cell and masking it produce the same bits.
    match env.coord_band() {
        // A coordinate band (§X1 banded / §X2 minimal-realign): iterate the band itself.
        Some(cb) => {
            let n_j = cb.begin.len().min(ly + 1);
            // Transpose the band into per-`i` lists of live `j` (CSR), ONCE, in O(live) integer
            // work with NO virtual call.  `j` ascends, so each row's list comes out SORTED — which
            // the I lane relies on, since it reads `j-1` of the SAME row.
            //
            // The set `CoordEnvelope::visits` admits in column `j` is `[begin, end)` (M/I) together
            // with the §X2 trailing-D staircase `[end, reach)`, so it is contained in
            // `[min(begin,end), max(end,reach))`.  ⚠ Taking the HULL of the two — rather than
            // assuming `begin ≤ end ≤ reach` — is load-bearing: §X2's PASS 3 MIN-composes a feeding
            // row's `begin` and `end` independently, so `begin` CAN end up above `end`.  A hull is a
            // superset, never a loss; the inlined per-lane predicate below still filters it exactly.
            //
            // ⚠ NO occupancy THRESHOLD, deliberately (this repo's no-invisible-clamps rule).  The
            // CSR costs ~2 integer ops per LIVE cell; the masked sweep costs 3 virtual calls + a
            // 3-way compare + a 3-way multiply per RECTANGLE cell, and `live ≤ rect` always, so the
            // transpose is never the slower of the two — even for a band that happens to be full.
            // Its only cost is `js`, 4 bytes per live cell, bounded by 4·rect (≈1 MB at the sizes
            // measured here, against the 5.7 MB `f` the same call already allocates).
            let span = |j: usize| -> (usize, usize) {
                let b = cb.begin[j] as usize;
                let e = cb.end[j] as usize;
                let r = cb.reach[j] as usize;
                let lo = b.min(e).min(lx + 1);
                let hi = e.max(r).min(lx + 1);
                (lo, hi.max(lo))
            };
            let mut off = vec![0u32; lx + 2];
            for j in 0..n_j {
                let (b, e) = span(j);
                for c in off.iter_mut().take(e + 1).skip(b + 1) {
                    *c += 1;
                }
            }
            for i in 0..=lx {
                off[i + 1] += off[i];
            }
            let mut js = vec![0u32; off[lx + 1] as usize];
            let mut fill = off.clone();
            for j in 0..n_j {
                let (b, e) = span(j);
                for i in b..e {
                    js[fill[i] as usize] = j as u32;
                    fill[i] += 1;
                }
            }

            let (begin, end_, reach) = (cb.begin, cb.end, cb.reach);
            let (d_idx, n_states) = (cb.d_state_index, cb.n_states);
            for i in 0..=lx {
                let prev_scale = if i > 0 { cum_scale[i - 1] } else { 0.0 };
                let start_f = (-prev_scale).dexp();
                let (iu, mut row_max) = (i as u32, 0.0f64);
                let (lo, hi) = (off[i] as usize, off[i + 1] as usize);
                for &jraw in &js[lo..hi] {
                    let j = jraw as usize;
                    let base = (i * (ly + 1) + j) * 3;
                    // `CoordEnvelope::visits` VERBATIM, inlined — plain integer compares.
                    let (b, e) = (begin[j], end_[j]);
                    let in_be = iu >= b && iu < e;
                    let stair = iu >= e && iu < reach[j];
                    let vis_m = STATE_M < n_states && (in_be || (stair && STATE_M == d_idx));
                    let vis_i = STATE_I < n_states && (in_be || (stair && STATE_I == d_idx));
                    let vis_d = STATE_D < n_states && (in_be || (stair && STATE_D == d_idx));
                    // Match
                    if i > 0 && j > 0 && vis_m {
                        let pxo = (i - 1) * a;
                        let pyj = (j - 1) * a;
                        let emit = emit_match_dot(throughput, &p.px_odds[pxo..pxo + a], &p.py[pyj..pyj + a]);
                        let match_emit = emit / (p.exd[i - 1] * p.eyi[j - 1]);
                        let pb = ((i - 1) * (ly + 1) + (j - 1)) * 3;
                        let mut prev = if i == 1 && j == 1 { trans[S][M] * start_f } else { 0.0 };
                        prev += f[pb] * trans[M][M] + f[pb + 1] * trans[I][M] + f[pb + 2] * trans[D][M];
                        f[base] = prev * match_emit;
                    }
                    // Insert
                    if j > 0 && vis_i {
                        let pb = (i * (ly + 1) + (j - 1)) * 3;
                        let mut prev = if i == 0 && j == 1 { trans[S][I] * start_f } else { 0.0 };
                        prev += f[pb] * trans[M][I] + f[pb + 1] * trans[I][I] + f[pb + 2] * trans[D][I];
                        f[base + 1] = prev;
                    }
                    // Delete
                    if i > 0 && vis_d {
                        let pb = ((i - 1) * (ly + 1) + j) * 3;
                        let mut prev = if i == 1 && j == 0 { trans[S][D] * start_f } else { 0.0 };
                        prev += f[pb] * trans[M][D] + f[pb + 1] * trans[I][D] + f[pb + 2] * trans[D][D];
                        f[base + 2] = prev;
                    }
                    if f[base] > row_max { row_max = f[base]; }
                    if f[base + 1] > row_max { row_max = f[base + 1]; }
                    if f[base + 2] > row_max { row_max = f[base + 2]; }
                }
                if row_max > 0.0 && row_max.is_finite() {
                    let inv = 1.0 / row_max;
                    for &jraw in &js[lo..hi] {
                        let base = (i * (ly + 1) + jraw as usize) * 3;
                        f[base] *= inv;
                        f[base + 1] *= inv;
                        f[base + 2] *= inv;
                    }
                    cum_scale[i] = prev_scale + row_max.dln();
                } else {
                    cum_scale[i] = prev_scale;
                }
            }
        }
        // Not a coordinate band (§X3 local = banded inner + MPSP outer, or any future envelope):
        // the pre-§X4 masked full-rectangle sweep, VERBATIM.  Correct, just not accelerated.
        None => {
            for i in 0..=lx {
                let prev_scale = if i > 0 { cum_scale[i - 1] } else { 0.0 };
                let start_f = (-prev_scale).dexp();
                let (iu, mut row_max) = (i as u32, 0.0f64);
                for j in 0..=ly {
                    let base = (i * (ly + 1) + j) * 3;
                    let ju = j as u32;
                    // Match
                    if i > 0 && j > 0 && env.visits(iu, ju, STATE_M) {
                        let pxo = (i - 1) * a;
                        let pyj = (j - 1) * a;
                        let emit = emit_match_dot(throughput, &p.px_odds[pxo..pxo + a], &p.py[pyj..pyj + a]);
                        let match_emit = emit / (p.exd[i - 1] * p.eyi[j - 1]);
                        let pb = ((i - 1) * (ly + 1) + (j - 1)) * 3;
                        let mut prev = if i == 1 && j == 1 { trans[S][M] * start_f } else { 0.0 };
                        prev += f[pb] * trans[M][M] + f[pb + 1] * trans[I][M] + f[pb + 2] * trans[D][M];
                        f[base] = prev * match_emit;
                    }
                    // Insert
                    if j > 0 && env.visits(iu, ju, STATE_I) {
                        let pb = (i * (ly + 1) + (j - 1)) * 3;
                        let mut prev = if i == 0 && j == 1 { trans[S][I] * start_f } else { 0.0 };
                        prev += f[pb] * trans[M][I] + f[pb + 1] * trans[I][I] + f[pb + 2] * trans[D][I];
                        f[base + 1] = prev;
                    }
                    // Delete
                    if i > 0 && env.visits(iu, ju, STATE_D) {
                        let pb = ((i - 1) * (ly + 1) + j) * 3;
                        let mut prev = if i == 1 && j == 0 { trans[S][D] * start_f } else { 0.0 };
                        prev += f[pb] * trans[M][D] + f[pb + 1] * trans[I][D] + f[pb + 2] * trans[D][D];
                        f[base + 2] = prev;
                    }
                    if f[base] > row_max { row_max = f[base]; }
                    if f[base + 1] > row_max { row_max = f[base + 1]; }
                    if f[base + 2] > row_max { row_max = f[base + 2]; }
                }
                if row_max > 0.0 && row_max.is_finite() {
                    let inv = 1.0 / row_max;
                    for j in 0..=ly {
                        let base = (i * (ly + 1) + j) * 3;
                        f[base] *= inv;
                        f[base + 1] *= inv;
                        f[base + 2] *= inv;
                    }
                    cum_scale[i] = prev_scale + row_max.dln();
                } else {
                    cum_scale[i] = prev_scale;
                }
            }
        }
    }

    let end = (lx * (ly + 1) + ly) * 3;
    let mut e_sum = f[end] * trans[M][E] + f[end + 1] * trans[I][E] + f[end + 2] * trans[D][E];
    let log_forward_internal: f64 = if lx == 0 && ly == 0 {
        e_sum += trans[S][E];
        e_sum.dln() + cum_scale[lx]
    } else if e_sum > 0.0 {
        e_sum.dln() + cum_scale[lx]
    } else {
        NEG_INF
    };
    ProbspaceForwardMatrix {
        f,
        cum_scale,
        log_forward_internal,
        log_del_total: p.log_del_total,
        log_ins_total: p.log_ins_total,
        lx,
        ly,
    }
}

/// Linear-space (O(Ly) memory) rescaled-probspace log-Forward — the fast
/// counterpart of `smide_forward_likelihood_linear_space`, matching the TS
/// `smideProbspaceLogForwardLinear`.  Two rolling rows in linear probability
/// space, per-row rescale.  Matches the log-space value to ~machine precision.
#[allow(clippy::too_many_arguments)]
pub fn probspace_log_forward_linear(
    log_trans: &LogTrans5,
    log_sub: &[f64],
    log_ins: &[f64],
    log_del: &[f64],
    x_log_profile: &LogProfile,
    y_log_profile: &LogProfile,
    alphabet_size: usize,
    block_size: usize,
    // `true` ⇒ return the odds-convention INTERNAL forward (without the logDel/logIns
    // totals) — the normaliser the proposal kernels divide by (getLogF(Lx,Ly,E));
    // `false` ⇒ the full log-Forward likelihood (getLogForward()).
    internal: bool,
) -> f64 {
    let lx = x_log_profile.len();
    let ly = y_log_profile.len();
    let p = probspace_prep(
        log_trans, log_sub, log_ins, log_del, x_log_profile, y_log_profile, alphabet_size,
        block_size,
    );
    let a = p.alphabet_size;
    let throughput = !crate::numerics::exec_mode::mode().is_audit(); // INC-O2f: --fast SIMD emission dot
    let trans = &p.trans;

    // Two rolling rows, each `(ly+1)` cells of [pM, pI, pD].
    let mut prev = vec![[0.0f64; 3]; ly + 1];
    let mut cur = vec![[0.0f64; 3]; ly + 1];
    let mut cum_scale = 0.0f64; // scale of `prev` (row i-1)

    for i in 0..=lx {
        for cell in cur.iter_mut() {
            *cell = [0.0; 3];
        }
        let prev_scale = if i > 0 { cum_scale } else { 0.0 };
        let start_f = (-prev_scale).dexp(); // bring scale-0 Start into the incoming frame
        let mut row_max = 0.0f64;
        for j in 0..=ly {
            // Match
            if i > 0 && j > 0 {
                let pxo = (i - 1) * a;
                let pyj = (j - 1) * a;
                let emit = emit_match_dot(throughput, &p.px_odds[pxo..pxo + a], &p.py[pyj..pyj + a]);
                let match_emit = emit / (p.exd[i - 1] * p.eyi[j - 1]);
                let pc = prev[j - 1];
                let mut s = if i == 1 && j == 1 {
                    trans[S][M] * start_f
                } else {
                    0.0
                };
                s += pc[0] * trans[M][M] + pc[1] * trans[I][M] + pc[2] * trans[D][M];
                cur[j][0] = s * match_emit;
            }
            // Delete
            if i > 0 {
                let pc = prev[j];
                let mut s = if i == 1 && j == 0 {
                    trans[S][D] * start_f
                } else {
                    0.0
                };
                s += pc[0] * trans[M][D] + pc[1] * trans[I][D] + pc[2] * trans[D][D];
                cur[j][2] = s;
            }
            // Insert (reads the just-filled cur[j-1])
            if j > 0 {
                let pc = cur[j - 1];
                let mut s = if i == 0 && j == 1 {
                    trans[S][I] * start_f
                } else {
                    0.0
                };
                s += pc[0] * trans[M][I] + pc[1] * trans[I][I] + pc[2] * trans[D][I];
                cur[j][1] = s;
            }
            let c = cur[j];
            if c[0] > row_max {
                row_max = c[0];
            }
            if c[1] > row_max {
                row_max = c[1];
            }
            if c[2] > row_max {
                row_max = c[2];
            }
        }
        if row_max > 0.0 && row_max.is_finite() {
            let inv = 1.0 / row_max;
            for cell in cur.iter_mut() {
                cell[0] *= inv;
                cell[1] *= inv;
                cell[2] *= inv;
            }
            cum_scale = prev_scale + row_max.dln();
        } else {
            cum_scale = prev_scale;
        }
        std::mem::swap(&mut prev, &mut cur); // `prev` now holds row i (scale cum_scale)
    }

    let end = prev[ly];
    let mut e_sum = end[0] * trans[M][E] + end[1] * trans[I][E] + end[2] * trans[D][E];
    let log_forward_internal: f64 = if lx == 0 && ly == 0 {
        e_sum += trans[S][E];
        e_sum.dln() + cum_scale
    } else if e_sum > 0.0 {
        e_sum.dln() + cum_scale
    } else {
        NEG_INF
    };
    if internal {
        log_forward_internal
    } else {
        log_forward_internal + p.log_del_total + p.log_ins_total
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::envelope::{make_alignment_banded_envelope, FullEnvelope};
    use crate::kernels::smide::SmideForwardMatrix;
    use std::time::Instant;

    /// Deterministic LCG (Numerical-Recipes style) so the tests are reproducible
    /// without pulling in an rng dependency.
    struct Lcg(u64);
    impl Lcg {
        fn next_f64(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            // top 53 bits → [0,1)
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
        }
    }

    /// A generic (non-degenerate) log-transition matrix.
    fn rand_trans(rng: &mut Lcg) -> LogTrans5 {
        let mut t = [[NEG_INF; 5]; 5];
        // Rows S, M, I, D each distribute over {M, I, D, E} (never back to S).
        for &from in &[S, M, I, D] {
            let mut w = [0.0f64; 4];
            let mut sum = 0.0;
            for x in w.iter_mut() {
                *x = 0.1 + rng.next_f64();
                sum += *x;
            }
            let to = [M, I, D, E];
            for (k, &tt) in to.iter().enumerate() {
                t[from][tt] = (w[k] / sum).dln();
            }
        }
        t
    }

    /// A random dense single-class substitution log-matrix (block_size = A),
    /// row-stochastic, + uniform ins/del emissions.
    fn rand_sub_ins_del(a: usize, rng: &mut Lcg) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut log_sub = vec![0.0; a * a];
        for i in 0..a {
            let mut w = vec![0.0f64; a];
            let mut sum = 0.0;
            for x in w.iter_mut() {
                *x = 0.05 + rng.next_f64();
                sum += *x;
            }
            for j in 0..a {
                log_sub[i * a + j] = (w[j] / sum).dln();
            }
        }
        // Uniform-ish emission backgrounds (log-space).
        let li = vec![(1.0 / a as f64).dln(); a];
        let ld = vec![(1.0 / a as f64).dln(); a];
        (log_sub, li, ld)
    }

    /// A random (soft) log-profile of length `len` over an `a`-alphabet.
    fn rand_profile(len: usize, a: usize, rng: &mut Lcg) -> LogProfile {
        (0..len)
            .map(|_| {
                let mut w = vec![0.0f64; a];
                let mut sum = 0.0;
                for x in w.iter_mut() {
                    *x = 0.01 + rng.next_f64();
                    sum += *x;
                }
                w.iter().map(|&v| (v / sum).dln()).collect()
            })
            .collect()
    }

    fn parity_case(a: usize, lx: usize, ly: usize, seed: u64) -> (f64, f64, f64) {
        let mut rng = Lcg(seed);
        let trans = rand_trans(&mut rng);
        let (log_sub, log_ins, log_del) = rand_sub_ins_del(a, &mut rng);
        let x = rand_profile(lx, a, &mut rng);
        let y = rand_profile(ly, a, &mut rng);
        let env = FullEnvelope::new(lx as u32, ly as u32, 5);

        let oracle = SmideForwardMatrix::new(trans, &log_sub, &log_ins, &log_del, &x, &y, &env, a);
        let log_ref = oracle.get_log_forward();
        let full = probspace_log_forward_full(
            &trans, &log_sub, &log_ins, &log_del, &x, &y, a, a,
        );
        let lin = probspace_log_forward_linear(
            &trans, &log_sub, &log_ins, &log_del, &x, &y, a, a, false,
        );
        (log_ref, full, lin)
    }

    /// `build_probspace_forward_matrix_enveloped` must reproduce `SmideForwardMatrix`
    /// (canonical visits() convention) on a genuinely BANDED CoordEnvelope, in BOTH the
    /// scalar log-Forward and the internal odds normalizer (`get_log_f(Lx,Ly,E)`).
    #[test]
    fn probspace_enveloped_matches_smide_matrix_banded() {
        let mut max_d = 0.0f64;
        for a in [4usize, 20usize] {
            for (idx, &(lx, ly, bw)) in [
                (20usize, 18usize, 4u32),
                (40, 40, 8),
                (30, 44, 6),
                (60, 50, 12),
            ]
            .iter()
            .enumerate()
            {
                let mut rng = Lcg(0xBAD_0000 + (a as u64) * 97 + idx as u64);
                let trans = rand_trans(&mut rng);
                let (log_sub, log_ins, log_del) = rand_sub_ins_del(a, &mut rng);
                let x = rand_profile(lx, a, &mut rng);
                let y = rand_profile(ly, a, &mut rng);
                // main-diagonal guide → genuinely banded when bw < max(lx,ly).
                let n = lx.min(ly) as u32;
                let pxs: Vec<u32> = (0..n).collect();
                let pys: Vec<u32> = (0..n).collect();
                let env =
                    make_alignment_banded_envelope(lx as u32, ly as u32, 5, STATE_D, &pxs, &pys, bw);

                let oracle =
                    SmideForwardMatrix::new(trans, &log_sub, &log_ins, &log_del, &x, &y, &env, a);
                let ref_fwd = oracle.get_log_forward();
                let ref_int = oracle.get_log_f(lx, ly, STATE_E); // internal odds normalizer

                let m = build_probspace_forward_matrix_enveloped(
                    &trans, &log_sub, &log_ins, &log_del, &x, &y, a, a, &env,
                );
                let ps_fwd = m.log_forward_internal + m.log_del_total + m.log_ins_total;
                let ps_int = m.log_forward_internal;

                let d_fwd = (ref_fwd - ps_fwd).abs();
                let d_int = (ref_int - ps_int).abs();
                assert!(
                    ref_fwd.is_finite() && d_fwd < 1e-9,
                    "banded fwd (a={a},{lx}x{ly},bw={bw}): ref={ref_fwd} ps={ps_fwd} d={d_fwd}"
                );
                assert!(
                    d_int < 1e-9,
                    "banded internal (a={a},{lx}x{ly},bw={bw}): ref={ref_int} ps={ps_int} d={d_int}"
                );
                max_d = max_d.max(d_fwd).max(d_int);
            }
        }
        println!("probspace enveloped (banded) vs SmideForwardMatrix max|Δ|: {max_d:.3e}");
    }

    /// §X4 — the band-compact arm is BIT-IDENTICAL to the per-cell masked sweep.
    ///
    /// ⛔ This is the gate the §X4 byte-identity CLAIM rests on, and it is deliberately NOT a
    /// tolerance against an independent oracle (that is its sibling
    /// `probspace_enveloped_matches_smide_matrix_banded`): it runs the SAME inputs through BOTH arms
    /// of `build_probspace_forward_matrix_enveloped` and compares the WHOLE retained state —
    /// every `f` cell, every `cum_scale` entry and `log_forward_internal` — by `to_bits()`.  A
    /// wrong span, a mis-transcribed lane predicate or a dropped staircase cell all move a bit.
    ///
    /// `MaskOnly` is a transparent wrapper whose ONLY effect is to not expose `coord_band()`, which
    /// is what forces the generic arm.
    #[test]
    fn probspace_band_compact_is_bit_identical_to_the_masked_sweep() {
        use crate::kernels::envelope::make_minimal_realign_band;

        struct MaskOnly<'a>(&'a dyn Envelope);
        impl Envelope for MaskOnly<'_> {
            fn visits(&self, i: u32, j: u32, state: u8) -> bool {
                self.0.visits(i, j, state)
            }
            fn lx(&self) -> u32 {
                self.0.lx()
            }
            fn ly(&self) -> u32 {
                self.0.ly()
            }
            // `coord_band` deliberately left at the default `None`.
        }

        let mut confining_cases = 0usize;
        let mut checked = 0usize;
        for a in [4usize, 20usize] {
            for (idx, &(lx, ly)) in [(20usize, 18usize), (40, 40), (30, 44), (1, 7), (7, 1), (0, 5), (5, 0)]
                .iter()
                .enumerate()
            {
                let n = lx.min(ly) as u32;
                let pxs: Vec<u32> = (0..n).collect();
                let pys: Vec<u32> = (0..n).collect();

                // Four band shapes: a genuine band, a WIDE (effectively full) band, and the §X2
                // minimal-realign band both with and without a finite width.
                let mut envs: Vec<Box<dyn Envelope>> = vec![
                    Box::new(make_alignment_banded_envelope(lx as u32, ly as u32, 5, STATE_D, &pxs, &pys, 4)),
                    Box::new(make_alignment_banded_envelope(lx as u32, ly as u32, 5, STATE_D, &pxs, &pys, 10_000)),
                ];
                let pins: Vec<[u32; 2]> = if lx >= 6 && ly >= 6 {
                    vec![[1, 1], [3, 3], [(lx as u32) - 2, (ly as u32) - 2]]
                } else {
                    Vec::new()
                };
                let guide: Vec<[u32; 2]> = pxs.iter().zip(pys.iter()).map(|(&x, &y)| [x, y]).collect();
                for bw in [f64::INFINITY, 6.0] {
                    if let Some(c) = make_minimal_realign_band(
                        lx as u32, ly as u32, 5, STATE_D, Some(&guide), bw, &pins,
                    ) {
                        envs.push(Box::new(c));
                    }
                }

                for (k, env) in envs.iter().enumerate() {
                    let mut rng = Lcg(0x5F4_0000u64.wrapping_add((a as u64) * 131 + (idx as u64) * 17 + k as u64));
                    let trans = rand_trans(&mut rng);
                    let (log_sub, log_ins, log_del) = rand_sub_ins_del(a, &mut rng);
                    let x = rand_profile(lx, a, &mut rng);
                    let y = rand_profile(ly, a, &mut rng);

                    let band = build_probspace_forward_matrix_enveloped(
                        &trans, &log_sub, &log_ins, &log_del, &x, &y, a, a, env.as_ref(),
                    );
                    let masked_env = MaskOnly(env.as_ref());
                    let masked = build_probspace_forward_matrix_enveloped(
                        &trans, &log_sub, &log_ins, &log_del, &x, &y, a, a, &masked_env,
                    );

                    assert!(env.coord_band().is_some(), "fixture must be a coordinate band");
                    assert!(masked_env.coord_band().is_none(), "MaskOnly must force the generic arm");
                    assert_eq!(band.f.len(), masked.f.len());
                    for (c, (bv, mv)) in band.f.iter().zip(masked.f.iter()).enumerate() {
                        assert_eq!(
                            bv.to_bits(), mv.to_bits(),
                            "f[{c}] differs (a={a} {lx}x{ly} env#{k}): band={bv:?} masked={mv:?}"
                        );
                    }
                    for (i, (bv, mv)) in band.cum_scale.iter().zip(masked.cum_scale.iter()).enumerate() {
                        assert_eq!(bv.to_bits(), mv.to_bits(), "cum_scale[{i}] differs (a={a} {lx}x{ly} env#{k})");
                    }
                    assert_eq!(
                        band.log_forward_internal.to_bits(), masked.log_forward_internal.to_bits(),
                        "log_forward_internal differs (a={a} {lx}x{ly} env#{k})"
                    );
                    checked += 1;

                    // NON-VACUITY: at least some fixtures must genuinely CONFINE, else this test is
                    // comparing two full sweeps and would pass against a band-compact arm that
                    // silently iterated the whole rectangle.
                    let rect = (lx + 1) * (ly + 1) * 3;
                    let mut live = 0usize;
                    for i in 0..=lx {
                        for j in 0..=ly {
                            for st in [STATE_M, STATE_I, STATE_D] {
                                if env.visits(i as u32, j as u32, st) {
                                    live += 1;
                                }
                            }
                        }
                    }
                    if live * 2 < rect {
                        confining_cases += 1;
                    }
                }
            }
        }
        assert!(checked >= 40, "too few cases checked: {checked}");
        assert!(
            confining_cases >= 8,
            "non-vacuity: only {confining_cases} fixtures confined to under half the rectangle"
        );
        println!("§X4 band-compact == masked sweep, bitwise: {checked} cases, {confining_cases} genuinely confining");
    }

    #[test]
    fn probspace_full_and_linear_match_logspace_dna() {
        let a = 4;
        let mut max_full = 0.0f64;
        let mut max_lin = 0.0f64;
        for (idx, &(lx, ly)) in [(3usize, 3usize), (40, 40), (159, 159), (40, 12), (12, 159)]
            .iter()
            .enumerate()
        {
            let (r, full, lin) = parity_case(a, lx, ly, 0x1234_5678 + idx as u64);
            assert!(r.is_finite(), "reference not finite at ({lx},{ly})");
            let df = (r - full).abs();
            let dl = (r - lin).abs();
            assert!(df < 1e-9, "DNA full ({lx},{ly}): ref={r} full={full} d={df}");
            assert!(dl < 1e-9, "DNA linear ({lx},{ly}): ref={r} lin={lin} d={dl}");
            max_full = max_full.max(df);
            max_lin = max_lin.max(dl);
        }
        println!("DNA (A=4) max|Δ|: full={max_full:.3e}  linear={max_lin:.3e}");
    }

    #[test]
    fn probspace_full_and_linear_match_logspace_protein() {
        let a = 20;
        let mut max_full = 0.0f64;
        let mut max_lin = 0.0f64;
        for (idx, &(lx, ly)) in [(3usize, 3usize), (40, 40), (159, 159), (159, 40)]
            .iter()
            .enumerate()
        {
            let (r, full, lin) = parity_case(a, lx, ly, 0xABCD_0001 + idx as u64);
            assert!(r.is_finite(), "reference not finite at ({lx},{ly})");
            let df = (r - full).abs();
            let dl = (r - lin).abs();
            assert!(df < 1e-9, "protein full ({lx},{ly}): ref={r} full={full} d={df}");
            assert!(dl < 1e-9, "protein linear ({lx},{ly}): ref={r} lin={lin} d={dl}");
            max_full = max_full.max(df);
            max_lin = max_lin.max(dl);
        }
        println!("protein (A=20) max|Δ|: full={max_full:.3e}  linear={max_lin:.3e}");
    }

    #[test]
    fn probspace_empty_sequence_corners() {
        let a = 4;
        for (idx, &(lx, ly)) in [(0usize, 0usize), (7, 0), (0, 6)].iter().enumerate() {
            let (r, full, lin) = parity_case(a, lx, ly, 0x5555_0000 + idx as u64);
            let df = (r - full).abs();
            let dl = (r - lin).abs();
            assert!(
                (r.is_finite() == full.is_finite()) && (r.is_finite() == lin.is_finite()),
                "finiteness mismatch ({lx},{ly}): ref={r} full={full} lin={lin}"
            );
            if r.is_finite() {
                assert!(df < 1e-9, "corner full ({lx},{ly}): ref={r} full={full} d={df}");
                assert!(dl < 1e-9, "corner linear ({lx},{ly}): ref={r} lin={lin} d={dl}");
            }
        }
    }

    /// Micro-benchmark: probspace vs log-space ns/call at L=159 protein.
    /// Printed with `cargo test -- --nocapture`.
    #[test]
    fn probspace_speedup_l159_protein() {
        let a = 20;
        let (lx, ly) = (159usize, 159usize);
        let mut rng = Lcg(0xF00D_1234);
        let trans = rand_trans(&mut rng);
        let (log_sub, log_ins, log_del) = rand_sub_ins_del(a, &mut rng);
        let x = rand_profile(lx, a, &mut rng);
        let y = rand_profile(ly, a, &mut rng);
        let env = FullEnvelope::new(lx as u32, ly as u32, 5);

        // Warm up + correctness check.
        let log_ref = SmideForwardMatrix::new(trans, &log_sub, &log_ins, &log_del, &x, &y, &env, a)
            .get_log_forward();
        let ps = probspace_log_forward_full(&trans, &log_sub, &log_ins, &log_del, &x, &y, a, a);
        assert!((log_ref - ps).abs() < 1e-9);

        let reps = 30u32;
        let t0 = Instant::now();
        let mut acc = 0.0f64;
        for _ in 0..reps {
            acc += SmideForwardMatrix::new(trans, &log_sub, &log_ins, &log_del, &x, &y, &env, a)
                .get_log_forward();
        }
        let log_ns = t0.elapsed().as_nanos() as f64 / reps as f64;

        let t1 = Instant::now();
        for _ in 0..reps {
            acc += probspace_log_forward_full(
                &trans, &log_sub, &log_ins, &log_del, &x, &y, a, a,
            );
        }
        let full_ns = t1.elapsed().as_nanos() as f64 / reps as f64;

        let t2 = Instant::now();
        for _ in 0..reps {
            acc += probspace_log_forward_linear(
                &trans, &log_sub, &log_ins, &log_del, &x, &y, a, a, false,
            );
        }
        let lin_ns = t2.elapsed().as_nanos() as f64 / reps as f64;

        std::hint::black_box(acc);
        println!(
            "L=159 protein: log-space={:.0} ns/call  probspace-full={:.0} ns/call ({:.2}×)  \
             probspace-linear={:.0} ns/call ({:.2}×)",
            log_ns,
            full_ns,
            log_ns / full_ns,
            lin_ns,
            log_ns / lin_ns
        );
    }

    // ========================================================================
    // ★★ W12 port of the RESIDUE of `ts/__tests__/smide-probspace.test.ts`: the two things the
    // existing DNA/protein parity cases above do NOT reach — the ODDS-CONVENTION internal form, and
    // the EMPTY-sequence corners.
    // ========================================================================

    /// **The `internal = true` odds normaliser must equal `getLogF(Lx, Ly, E)`, not `getLogForward()`.**
    ///
    /// ⛔ The two differ by `logDelTotal + logInsTotal`, and the proposal kernels DIVIDE by this one —
    /// it is the normaliser in the odds-emission form. Returning the full Forward here instead would
    /// shift every realign Hastings ratio by that constant, which is a WRONG STATIONARY LAW on a value
    /// that still looks like a plausible log-probability. ✔ The existing parity cases pass
    /// `internal: false` on every call, so this branch had no coverage at all.
    #[test]
    fn the_internal_odds_normaliser_matches_get_log_f_not_the_full_forward() {
        let a = 4;
        let mut worst = 0.0f64;
        let mut saw_gap = false;
        for (idx, &(lx, ly)) in [(3usize, 3usize), (12usize, 7usize), (40, 40), (7, 31)].iter().enumerate() {
            let mut rng = Lcg(0x5EED_0001 + idx as u64);
            let trans = rand_trans(&mut rng);
            let (log_sub, log_ins, log_del) = rand_sub_ins_del(a, &mut rng);
            let x = rand_profile(lx, a, &mut rng);
            let y = rand_profile(ly, a, &mut rng);
            let env = FullEnvelope::new(lx as u32, ly as u32, 5);
            let oracle = SmideForwardMatrix::new(trans, &log_sub, &log_ins, &log_del, &x, &y, &env, a);

            let want = oracle.get_log_f(lx, ly, 4); // state 4 = E
            let got = probspace_log_forward_linear(&trans, &log_sub, &log_ins, &log_del, &x, &y, a, a, true);
            assert!(want.is_finite(), "the oracle's internal forward is not finite at ({lx},{ly})");
            let d = (want - got).abs();
            assert!(d < 1e-9, "internal ({lx},{ly}): ref={want} got={got} d={d}");
            worst = worst.max(d);

            // ⛔ NON-VACUITY: the internal form must DIFFER from the full one, or this test is just the
            //    existing parity case under another name.
            let full = probspace_log_forward_linear(&trans, &log_sub, &log_ins, &log_del, &x, &y, a, a, false);
            if (full - want).abs() > 1e-6 {
                saw_gap = true;
            }
        }
        assert!(saw_gap, "the internal and full forwards never differed — the odds convention is unexercised");
        println!("internal odds normaliser max|Δ| = {worst:.3e}");
    }

    /// **The empty-sequence corners: `Lx = 0`, `Ly = 0`, and both.**
    ///
    /// ⛔ These are reachable, not pathological: a realign over a branch whose descendant has lost
    /// every residue produces exactly `Ly = 0`, and an all-insert branch gives `Lx = 0`. The DP's
    /// boundary rows are the only code the generic interior never exercises, and a zero-length profile
    /// is also where a `len − 1` index underflows.
    ///
    /// ⚠ All three must be FINITE — an empty-to-empty alignment is a perfectly ordinary event (the
    /// S→E path) and `−∞` there would make the enclosing Hastings ratio NaN rather than reject.
    #[test]
    fn the_empty_sequence_corners_agree_with_the_log_space_oracle_and_stay_finite() {
        let a = 4;
        for (idx, &(lx, ly)) in [(0usize, 0usize), (0, 5), (5, 0), (0, 1), (1, 0)].iter().enumerate() {
            let mut rng = Lcg(0xE0_0000 + idx as u64);
            let trans = rand_trans(&mut rng);
            let (log_sub, log_ins, log_del) = rand_sub_ins_del(a, &mut rng);
            let x = rand_profile(lx, a, &mut rng);
            let y = rand_profile(ly, a, &mut rng);
            let env = FullEnvelope::new(lx as u32, ly as u32, 5);
            let oracle = SmideForwardMatrix::new(trans, &log_sub, &log_ins, &log_del, &x, &y, &env, a);
            let want = oracle.get_log_forward();
            assert!(want.is_finite(), "the ORACLE is not finite at ({lx},{ly}) — the fixture is degenerate");

            let full = probspace_log_forward_full(&trans, &log_sub, &log_ins, &log_del, &x, &y, a, a);
            let lin = probspace_log_forward_linear(&trans, &log_sub, &log_ins, &log_del, &x, &y, a, a, false);
            assert!(full.is_finite() && lin.is_finite(), "({lx},{ly}): full={full} lin={lin}");
            assert!((want - full).abs() < 1e-9, "empty-corner full ({lx},{ly}): ref={want} got={full}");
            assert!((want - lin).abs() < 1e-9, "empty-corner linear ({lx},{ly}): ref={want} got={lin}");

            // The internal odds form must survive the corners too — it is what the proposal divides by.
            let int_ref = oracle.get_log_f(lx, ly, 4);
            let int_got = probspace_log_forward_linear(&trans, &log_sub, &log_ins, &log_del, &x, &y, a, a, true);
            assert!((int_ref - int_got).abs() < 1e-9, "empty-corner internal ({lx},{ly}): ref={int_ref} got={int_got}");
        }
    }
}
