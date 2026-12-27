//! `#[wasm_bindgen]` wrappers exposing the kernel API to TypeScript.
//!
//! Build with:
//!   wasm-pack build --target web --features wasm
//! Or for Node:
//!   wasm-pack build --target nodejs --features wasm
//!
//! TS callers receive a `Float64Array`-of-results / accept
//! `Float64Array`-of-inputs through `wasm-bindgen`'s standard
//! marshalling.  Per `doc/plans/rust-port.md` §9, this is a thin layer
//! over the per-kernel free functions; the stateful structs (e.g.
//! reusable Forward matrices) are added in a follow-on as the TS
//! shim's caller API requires.

use crate::numerics::detm::DetMath;
use wasm_bindgen::prelude::*;

use crate::kernels::envelope::{
    make_alignment_banded_envelope, CoordEnvelope, Envelope, FullEnvelope, LocalAlignmentEnvelope,
    StatePathEnvelope, STATE_D, STATE_E, STATE_I, STATE_M, STATE_S,
};
use crate::kernels::felsenstein::FelsensteinParams;
// Rescaled probability-space column pruning — the production CPU kernel for ALL Felsenstein
// batch/single column WASM exports (log→prob consolidation, doc/findings/probspace-conversion-2026-07-13.md).
// Matches the log-space `column_log_prob` / `column_log_profile_into` to ~1e-12; the per-column
// log-profile PSWM readout (`column_log_profile_probspace_into`) is now probability space too.
use crate::kernels::felsenstein_probspace::{
    column_log_prob_probspace, column_log_profile_probspace_into, updown_column_probspace_prob_into,
    FelsensteinProbspaceScratch, FelsensteinUpDownScratch, ProbspaceBranchMatrices,
};
use crate::kernels::felsenstein_paired::pair_column_log_prob;
use crate::fsa::amap::{sequence_annealing, AnnealingArgs, PairPosterior as FsaPairPost};
use crate::fsa::bionj::bionj;
use crate::fsa::distance::distances_from_msa;
use crate::fsa::fitch::fitch_presence;
use crate::fsa::newton::newton_on_log_tau;
use crate::fsa::pair_fb::{
    build_pair_hmm_params, forward_backward,
    forward_backward_linear_space, ForwardBackwardLinearSpaceOpts, PairHMMParams,
};
use crate::fsa::pair_posteriors::pair_posteriors;
use crate::fsa::viterbi::{pair_viterbi, pair_viterbi_linear_space};
use crate::kernels::hmm::{LogProfile, LogTrans5};
use crate::numerics::math::NEG_INF;
use crate::numerics::matexp::ReversibleExp;
use crate::kernels::smide::{
    smide_forward_likelihood_linear_space, smide_forward_traceback_linear_space, SmideForwardMatrix,
};
use crate::kernels::smide_probspace::{
    build_probspace_forward_matrix, build_probspace_forward_matrix_enveloped,
    probspace_log_forward_linear, ProbspaceForwardMatrix,
};
use crate::kernels::smide_probspace_traceback::smide_probspace_forward_traceback_linear_space;
use crate::tree::{parse_branch, Tree, make_branch_key};
use rustc_hash::FxHashMap;

// -----------------------------------------------------------------------------
// Deterministic scalar transcendentals — the WASM-everywhere det-math substrate (M2a).
//
// The sole cross-engine bit-identicality leak is the `Math.*` transcendentals: each
// JS engine's libm differs in the last ULP (IEEE-754 does not mandate correct rounding
// for exp/log/pow/…).  These expose Rust's `f64` transcendentals — the pure-software
// `libm` compiled into this wasm binary — which are IDENTICAL across every wasm runtime
// AND identical to the same calls inside the Rust kernel ports (ONE libm everywhere, so
// a `detmath.log` in a JS prior matches an `f64::ln` in a Rust port bit-for-bit).
// `ts/detmath.ts` calls these; a raw-`Math.*` lint keeps chain-affecting code off the
// nondeterministic engine libm.  Basic arithmetic (+ − × ÷ √) is already IEEE-754
// bit-identical across engines and needs no such wrapper.
// -----------------------------------------------------------------------------
// #132/#133 — the detgemm cross-target fingerprint: the WASM-side value for the deterministic matmul on
// the canonical n×n input, to diff against the native cargo test (`detgemm::fingerprint`).  Equal ⇒ `wide`
// f64x4 is bit-identical native⇔wasm (the make-or-break for routing ReversibleExp through detgemm).
#[wasm_bindgen]
pub fn detgemm_fingerprint(n: usize) -> String {
    crate::numerics::detgemm::fingerprint(n).to_string()
}

#[wasm_bindgen]
pub fn det_exp(x: f64) -> f64 { x.dexp() }
#[wasm_bindgen]
pub fn det_ln(x: f64) -> f64 { x.dln() }
#[wasm_bindgen]
pub fn det_ln_1p(x: f64) -> f64 { x.dln_1p() }
#[wasm_bindgen]
pub fn det_exp_m1(x: f64) -> f64 { x.dexp_m1() }
#[wasm_bindgen]
pub fn det_powf(x: f64, y: f64) -> f64 { x.dpowf(y) }
// The remaining non-deterministic transcendentals — so the Util.* seam covers the FULL set (Box-Muller cos,
// log2/log10, inverse/hyperbolic trig, hypot, cbrt) and every chain module can route through it.
#[wasm_bindgen]
pub fn det_log2(x: f64) -> f64 { x.dlog2() }
#[wasm_bindgen]
pub fn det_log10(x: f64) -> f64 { x.dlog10() }
#[wasm_bindgen]
pub fn det_sin(x: f64) -> f64 { x.dsin() }
#[wasm_bindgen]
pub fn det_cos(x: f64) -> f64 { x.dcos() }
#[wasm_bindgen]
pub fn det_tan(x: f64) -> f64 { x.dtan() }
#[wasm_bindgen]
pub fn det_asin(x: f64) -> f64 { x.dasin() }
#[wasm_bindgen]
pub fn det_acos(x: f64) -> f64 { x.dacos() }
#[wasm_bindgen]
pub fn det_atan(x: f64) -> f64 { x.datan() }
#[wasm_bindgen]
pub fn det_atan2(y: f64, x: f64) -> f64 { y.atan2(x) }
#[wasm_bindgen]
pub fn det_sinh(x: f64) -> f64 { x.dsinh() }
#[wasm_bindgen]
pub fn det_cosh(x: f64) -> f64 { x.dcosh() }
#[wasm_bindgen]
pub fn det_tanh(x: f64) -> f64 { x.dtanh() }
#[wasm_bindgen]
pub fn det_asinh(x: f64) -> f64 { crate::numerics::detm::DetMath::dasinh(x) }
#[wasm_bindgen]
pub fn det_acosh(x: f64) -> f64 { crate::numerics::detm::DetMath::dacosh(x) }
#[wasm_bindgen]
pub fn det_atanh(x: f64) -> f64 { crate::numerics::detm::DetMath::datanh(x) }
#[wasm_bindgen]
pub fn det_cbrt(x: f64) -> f64 { x.dcbrt() }
#[wasm_bindgen]
pub fn det_hypot(x: f64, y: f64) -> f64 { x.dhypot(y) }

/// SMIDE log-Forward likelihood over a full (unbanded) envelope.
///
/// Inputs (all row-major where 2D):
/// - `log_trans`: flat 5×5 SMIDE log-transition matrix.
/// - `log_sub`:   flat A×A log-emission for match states.
/// - `log_ins`:   length-A log-emission for insert states.
/// - `log_del`:   length-A log-emission for delete states.
/// - `x_log_profile`: flat Lx×A log-profile of ancestor sequence.
/// - `y_log_profile`: flat Ly×A log-profile of descendant sequence.
/// - `alphabet_size`, `lx`, `ly`: shape metadata (must match input
///   buffer lengths exactly).
///
/// Returns `getLogForward()` (= internal + logDelTotal + logInsTotal).
#[wasm_bindgen]
pub fn smide_log_forward_full(
    log_trans: &[f64],
    log_sub: &[f64],
    log_ins: &[f64],
    log_del: &[f64],
    x_log_profile: &[f64],
    y_log_profile: &[f64],
    alphabet_size: usize,
    lx: usize,
    ly: usize,
) -> f64 {
    if log_trans.len() != 25 {
        return f64::NAN;
    }
    let mut t: LogTrans5 = [[NEG_INF; 5]; 5];
    for i in 0..5 {
        for j in 0..5 {
            t[i][j] = log_trans[i * 5 + j];
        }
    }
    let x: LogProfile = (0..lx)
        .map(|i| {
            x_log_profile[i * alphabet_size..(i + 1) * alphabet_size].to_vec()
        })
        .collect();
    let y: LogProfile = (0..ly)
        .map(|i| {
            y_log_profile[i * alphabet_size..(i + 1) * alphabet_size].to_vec()
        })
        .collect();
    let env = FullEnvelope::new(lx as u32, ly as u32, 5);
    let fwd = SmideForwardMatrix::new(t, log_sub, log_ins, log_del, &x, &y, &env, alphabet_size);
    fwd.get_log_forward()
}

/// `SmideForwardMatrix` exposed across the WASM boundary.  Owns the
/// fully-computed Forward DP; TS callers read `get_log_forward()` and
/// per-cell `get_log_f(i, j, state)` (for stochastic traceback) without
/// re-marshalling the DP buffer.  Construction is via the
/// envelope-specific factory functions (`smide_forward_full_wasm`,
/// `smide_forward_local_wasm`).
/// Backing for `SmideForwardMatrixWasm`: the materialize-everything log-space
/// `SmideForwardMatrix` (full / local envelopes — the definitive reference tier;
/// production runs the probspace `SmideProbspaceForwardMatrixWasm`).  The
/// band-compact analytic-delete variant was retired with the band swap.
enum SmideFwdInner {
    Full(SmideForwardMatrix),
}

#[wasm_bindgen]
pub struct SmideForwardMatrixWasm {
    inner: SmideFwdInner,
}

#[wasm_bindgen]
impl SmideForwardMatrixWasm {
    /// Total log-Forward likelihood (= internal + logDelTotal + logInsTotal).
    pub fn get_log_forward(&self) -> f64 {
        let SmideFwdInner::Full(m) = &self.inner;
        m.get_log_forward()
    }

    /// Log forward at `(i, j, state)` — bridge to TS `getLogF`.
    pub fn get_log_f(&self, i: u32, j: u32, state: u8) -> f64 {
        let SmideFwdInner::Full(m) = &self.inner;
        m.get_log_f(i as usize, j as usize, state)
    }

    pub fn lx(&self) -> u32 {
        let SmideFwdInner::Full(m) = &self.inner;
        m.lx as u32
    }
    pub fn ly(&self) -> u32 {
        let SmideFwdInner::Full(m) = &self.inner;
        m.ly as u32
    }
}

/// Rescaled probability-space FULL-envelope `SmideForwardMatrix` exposed across
/// the WASM boundary (log→prob consolidation, Window 3;
/// doc/findings/probspace-conversion-2026-07-13.md).  The transcendental-free
/// counterpart of [`SmideForwardMatrixWasm`]'s `Full` variant: the DP runs in
/// linear probability space (per-row rescale), and the SAME TS callers read
/// `get_log_forward()` + per-cell `get_log_f(i,j,state)` (for the TS
/// `smideTraceback` walk) with an IDENTICAL interface.  `get_log_f` computes
/// `ln(F)+cum_scale` lazily per query — only the O(path) cells the traceback
/// visits pay a log, so the forward stays transcendental-free.  Value-consistent
/// with the log matrix to ~1e-12, so the sampled path + its normalizer are
/// DB-safe to ~1e-13.  FULL-envelope only.
#[wasm_bindgen]
pub struct SmideProbspaceForwardMatrixWasm {
    inner: ProbspaceForwardMatrix,
}

#[wasm_bindgen]
impl SmideProbspaceForwardMatrixWasm {
    /// Total log-Forward likelihood (= internal + logDelTotal + logInsTotal).
    /// Delegates to the shared [`ProbspaceForwardMatrix::get_log_forward`].
    pub fn get_log_forward(&self) -> f64 {
        self.inner.get_log_forward()
    }

    /// Log forward at `(i, j, state)` — bridge to TS `getLogF`, matching
    /// `SmideForwardMatrix::get_log_f` exactly (E → internal; S → origin; M/I/D →
    /// `ln(F)+cum_scale`; out-of-bounds / zero-mass → −∞).  Delegates to the shared
    /// [`ProbspaceForwardMatrix::get_log_f`] (also used by the engine's
    /// `smide_traceback` probspace walk — one source of truth).
    pub fn get_log_f(&self, i: u32, j: u32, state: u8) -> f64 {
        self.inner.get_log_f(i as usize, j as usize, state)
    }

    pub fn lx(&self) -> u32 {
        self.inner.lx as u32
    }
    pub fn ly(&self) -> u32 {
        self.inner.ly as u32
    }
}

/// Deterministic reversible matrix exponential `exp(Q·t)` exposed across the
/// WASM boundary — the keystone of the bit-identical-ledger program
/// (`doc/plans/wasm-everywhere.md` M1).  Owns the ONE-time symmetric
/// eigendecomposition of a reversible `Q` (via `crate::numerics::matexp::ReversibleExp`);
/// TS callers then request `exp_at(t)` for MANY branch lengths, each a cheap
/// per-`t` recombination.  Follows the stateful `SmideForwardMatrixWasm`
/// pattern: precomputed state, cheap per-call method.  Constructed via
/// `dense_reversible_exp_wasm`.
#[wasm_bindgen]
pub struct DenseReversibleExpWasm {
    inner: ReversibleExp,
}

#[wasm_bindgen]
impl DenseReversibleExpWasm {
    /// `exp(Q·t)` as a row-major `n×n` `Float64Array`.  Deterministic (pure Rust
    /// `symmetric_eigen` + Rust `exp`), so repeated calls return byte-identical
    /// output.
    pub fn exp_at(&self, t: f64) -> Vec<f64> {
        let n = self.inner.size();
        let p = self.inner.exp_at(t);
        let mut out = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                out[i * n + j] = p[(i, j)];
            }
        }
        out
    }

    /// `ln(max(exp(Q·t)_ij, 0))` as a row-major `n×n` `Float64Array` — the
    /// Felsenstein log-transition matrix, computed in Rust so the TS caller
    /// (`precomputeFelsensteinParams`) skips the per-cell `Util.log` boundary
    /// crossings AND the mathjs `math.map` allocation.  Bit-identical to logging
    /// `exp_at(t)` on the TS side (same `exp` bytes, same wasm `libm` `ln`); the
    /// `max(·, 0)` clamp matches `Util.dlog(Math.max(v, 0))`.
    pub fn log_exp_at(&self, t: f64) -> Vec<f64> {
        let n = self.inner.size();
        let p = self.inner.log_exp_at(t);
        let mut out = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                out[i * n + j] = p[(i, j)];
            }
        }
        out
    }

    /// Matrix dimension (number of states).
    pub fn n(&self) -> usize {
        self.inner.size()
    }
}

/// Build a `DenseReversibleExpWasm` from a row-major `n×n` reversible rate
/// matrix `matrix` and its equilibrium `pi`.  Returns `None` (→ JS `undefined`)
/// if the buffer shapes are wrong or any `pi[i] <= 0` / non-finite — mirroring
/// the TS `DenseRateMatrix.ensureEig` guard (`D^{±½}` undefined for
/// non-positive `π`), so the TS wrapper can fall back to the mathjs path.
#[wasm_bindgen]
pub fn dense_reversible_exp_wasm(matrix: &[f64], n: usize, pi: &[f64]) -> Option<DenseReversibleExpWasm> {
    if n == 0 || matrix.len() != n * n || pi.len() != n {
        return None;
    }
    for &p in pi {
        if !(p > 0.0) || !p.is_finite() {
            return None;
        }
    }
    // `from_row_slice` reshapes the row-major TS buffer into nalgebra's storage.
    let q = nalgebra::DMatrix::<f64>::from_row_slice(n, n, matrix);
    Some(DenseReversibleExpWasm { inner: ReversibleExp::new(&q, pi) })
}

/// Helper: unpack a 5x5 flat `log_trans` row-major into the `LogTrans5`
/// array layout used by `SmideForwardMatrix`.  Returns `None` if the
/// length is wrong.
fn unpack_log_trans(log_trans: &[f64]) -> Option<LogTrans5> {
    if log_trans.len() != 25 {
        return None;
    }
    let mut t: LogTrans5 = [[NEG_INF; 5]; 5];
    for i in 0..5 {
        for j in 0..5 {
            t[i][j] = log_trans[i * 5 + j];
        }
    }
    Some(t)
}

/// Helper: unpack a flat (length, A) profile to `LogProfile`.
fn unpack_log_profile(buf: &[f64], length: usize, alphabet_size: usize) -> Option<LogProfile> {
    if buf.len() != length * alphabet_size {
        return None;
    }
    Some(
        (0..length)
            .map(|i| buf[i * alphabet_size..(i + 1) * alphabet_size].to_vec())
            .collect(),
    )
}

/// Build a `SmideForwardMatrixWasm` over a `FullEnvelope`.  Equivalent
/// to `smide_log_forward_full` but returns the matrix object (so the
/// caller can also stochastic-traceback via `get_log_f`).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn smide_forward_full_wasm(
    log_trans: &[f64],
    log_sub: &[f64],
    log_ins: &[f64],
    log_del: &[f64],
    x_log_profile: &[f64],
    y_log_profile: &[f64],
    alphabet_size: usize,
    block_size: usize,
    lx: usize,
    ly: usize,
) -> Option<SmideForwardMatrixWasm> {
    let t = unpack_log_trans(log_trans)?;
    let x = unpack_log_profile(x_log_profile, lx, alphabet_size)?;
    let y = unpack_log_profile(y_log_profile, ly, alphabet_size)?;
    let env = FullEnvelope::new(lx as u32, ly as u32, 5);
    let inner = SmideFwdInner::Full(SmideForwardMatrix::new_blocky(
        t, log_sub, log_ins, log_del, &x, &y, &env, alphabet_size, block_size,
    ));
    Some(SmideForwardMatrixWasm { inner })
}

/// Build a `SmideProbspaceForwardMatrixWasm` over a `FullEnvelope` — the
/// transcendental-free rescaled-probability-space analog of
/// `smide_forward_full_wasm` (log→prob consolidation, Window 3).  Returns the
/// retained probspace matrix so the TS caller reads `get_log_forward()` +
/// `get_log_f(i,j,state)` (for the `smideTraceback` walk) with the identical
/// interface.  FULL-envelope only (the `FullEnvelope` is implicit in the DP —
/// no `visits()` per cell).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn smide_probspace_forward_full_wasm(
    log_trans: &[f64],
    log_sub: &[f64],
    log_ins: &[f64],
    log_del: &[f64],
    x_log_profile: &[f64],
    y_log_profile: &[f64],
    alphabet_size: usize,
    block_size: usize,
    lx: usize,
    ly: usize,
) -> Option<SmideProbspaceForwardMatrixWasm> {
    let t = unpack_log_trans(log_trans)?;
    let x = unpack_log_profile(x_log_profile, lx, alphabet_size)?;
    let y = unpack_log_profile(y_log_profile, ly, alphabet_size)?;
    let inner = build_probspace_forward_matrix(
        &t, log_sub, log_ins, log_del, &x, &y, alphabet_size, block_size,
    );
    Some(SmideProbspaceForwardMatrixWasm { inner })
}

/// Build a `SmideForwardMatrixWasm` over a `LocalAlignmentEnvelope`:
/// inside `[x1, x2) × [y1, y2)`, a shifted `AlignmentBandedEnvelope`
/// (with the LOCAL pairs); outside, a `StatePathEnvelope` over the
/// supplied `outside_state_path`.  `outside_state_path` is the most-
/// probable-state-path over the FULL guide alignment (the TS code
/// computes `MostProbableStatePath(A, Lx, Ly)`).
///
/// SMIDE state codes: M=1, I=2, D=3.  Other state types are treated as
/// no-advance (S, E).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn smide_forward_local_wasm(
    log_trans: &[f64],
    log_sub: &[f64],
    log_ins: &[f64],
    log_del: &[f64],
    x_log_profile: &[f64],
    y_log_profile: &[f64],
    alphabet_size: usize,
    block_size: usize,
    lx: usize,
    ly: usize,
    x1: u32,
    y1: u32,
    x2: u32,
    y2: u32,
    inside_pair_xs: &[u32], // matched-pair xs for the sub-region (0-indexed within sub-region)
    inside_pair_ys: &[u32],
    bandwidth: u32,
    outside_state_path: &[u8], // most-probable-state-path over the FULL guide
) -> Option<SmideForwardMatrixWasm> {
    let t = unpack_log_trans(log_trans)?;
    let x = unpack_log_profile(x_log_profile, lx, alphabet_size)?;
    let y = unpack_log_profile(y_log_profile, ly, alphabet_size)?;
    if inside_pair_xs.len() != inside_pair_ys.len() {
        return None;
    }
    if x2 < x1 || y2 < y1 || x2 > lx as u32 || y2 > ly as u32 {
        return None;
    }
    let banded = make_alignment_banded_envelope(
        x2 - x1,
        y2 - y1,
        5,
        STATE_D,
        inside_pair_xs,
        inside_pair_ys,
        bandwidth,
    );
    // SMIDE state-type bool tables: M=1 is match, I=2 is insert, D=3 is delete.
    let is_match = [false, true, false, false, false];
    let is_insert = [false, false, true, false, false];
    let is_delete = [false, false, false, true, false];
    let state_path_env = StatePathEnvelope::new(
        lx as u32,
        ly as u32,
        5,
        outside_state_path,
        &is_match,
        &is_insert,
        &is_delete,
    );
    let env = LocalAlignmentEnvelope::new(
        lx as u32,
        ly as u32,
        5,
        x1,
        y1,
        x2,
        y2,
        banded,
        state_path_env,
    );
    let inner = SmideFwdInner::Full(SmideForwardMatrix::new_blocky(
        t, log_sub, log_ins, log_del, &x, &y, &env, alphabet_size, block_size,
    ));
    Some(SmideForwardMatrixWasm { inner })
}

/// Rescaled-probspace BANDED Forward (log→prob consolidation, Window 3 band swap): the
/// transcendental-free banded Forward (the log `smide_forward_banded_wasm` /
/// `SmideForwardBandCompact` factory was retired with the band swap).  Builds the
/// `AlignmentBandedEnvelope` (canonical `visits()` convention) and runs
/// `build_probspace_forward_matrix_enveloped`, wrapping the retained matrix in
/// [`SmideProbspaceForwardMatrixWasm`] (same TS surface: get_log_forward/get_log_f/lx/ly →
/// the TS `smideTraceback` walk).  Value-consistent with the log kernel to ~1e-12 ⇒ DB-safe.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn smide_probspace_forward_banded_wasm(
    log_trans: &[f64],
    log_sub: &[f64],
    log_ins: &[f64],
    log_del: &[f64],
    x_log_profile: &[f64],
    y_log_profile: &[f64],
    alphabet_size: usize,
    block_size: usize,
    lx: usize,
    ly: usize,
    pair_xs: &[u32],
    pair_ys: &[u32],
    bandwidth: u32,
) -> Option<SmideProbspaceForwardMatrixWasm> {
    let t = unpack_log_trans(log_trans)?;
    let x = unpack_log_profile(x_log_profile, lx, alphabet_size)?;
    let y = unpack_log_profile(y_log_profile, ly, alphabet_size)?;
    if pair_xs.len() != pair_ys.len() {
        return None;
    }
    let env = make_alignment_banded_envelope(
        lx as u32, ly as u32, 5, STATE_D, pair_xs, pair_ys, bandwidth,
    );
    let inner = build_probspace_forward_matrix_enveloped(
        &t, log_sub, log_ins, log_del, &x, &y, alphabet_size, block_size, &env,
    );
    Some(SmideProbspaceForwardMatrixWasm { inner })
}

/// Rescaled-probspace LOCAL Forward (Window 3 band swap): the transcendental-free counterpart of
/// [`smide_forward_local_wasm`].  Builds the SAME `LocalAlignmentEnvelope` (inside box +
/// `StatePathEnvelope` outside) but runs `build_probspace_forward_matrix_enveloped`, wrapping in
/// [`SmideProbspaceForwardMatrixWasm`].  Value-consistent with the log kernel to ~1e-12 ⇒ DB-safe.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn smide_probspace_forward_local_wasm(
    log_trans: &[f64],
    log_sub: &[f64],
    log_ins: &[f64],
    log_del: &[f64],
    x_log_profile: &[f64],
    y_log_profile: &[f64],
    alphabet_size: usize,
    block_size: usize,
    lx: usize,
    ly: usize,
    x1: u32,
    y1: u32,
    x2: u32,
    y2: u32,
    inside_pair_xs: &[u32],
    inside_pair_ys: &[u32],
    bandwidth: u32,
    outside_state_path: &[u8],
) -> Option<SmideProbspaceForwardMatrixWasm> {
    let t = unpack_log_trans(log_trans)?;
    let x = unpack_log_profile(x_log_profile, lx, alphabet_size)?;
    let y = unpack_log_profile(y_log_profile, ly, alphabet_size)?;
    if inside_pair_xs.len() != inside_pair_ys.len() {
        return None;
    }
    if x2 < x1 || y2 < y1 || x2 > lx as u32 || y2 > ly as u32 {
        return None;
    }
    let banded = make_alignment_banded_envelope(
        x2 - x1, y2 - y1, 5, STATE_D, inside_pair_xs, inside_pair_ys, bandwidth,
    );
    let is_match = [false, true, false, false, false];
    let is_insert = [false, false, true, false, false];
    let is_delete = [false, false, false, true, false];
    let state_path_env = StatePathEnvelope::new(
        lx as u32, ly as u32, 5, outside_state_path, &is_match, &is_insert, &is_delete,
    );
    let env = LocalAlignmentEnvelope::new(
        lx as u32, ly as u32, 5, x1, y1, x2, y2, banded, state_path_env,
    );
    let inner = build_probspace_forward_matrix_enveloped(
        &t, log_sub, log_ins, log_del, &x, &y, alphabet_size, block_size, &env,
    );
    Some(SmideProbspaceForwardMatrixWasm { inner })
}

// Suppress unused-import warning for CoordEnvelope when the helpers are
// the only direct consumers (compiler reports it incorrectly with
// re-exports in some configurations).
#[allow(dead_code)]
fn _coord_envelope_used(_: &CoordEnvelope) {}

// ============================================================================
// SMIDE linear-space (rolling-strip) Forward — WASM bindings
// ============================================================================
//
// The linear-space tier NEVER materializes the O(Lx·Ly) matrix.  It exposes
// only what the proposal kernels need under a finite forward-memory budget:
//  - the log-Forward normaliser (full + odds-convention internal), via the
//    rolling-strip `smide_forward_likelihood_linear_space`;
//  - a stochastic path sample, via `smide_forward_traceback_linear_space`.
// Interior (M/I/D) cell reads are deliberately NOT offered — they would defeat
// the linear-memory guarantee (the TS shim's LinearSpaceBackedForward.getLogF
// throws for them too).
//
// The traceback's RNG stays authoritative in TS: `traceback(rng)` takes the
// caller's JS `() => number` and invokes it once per categorical decision, so
// the WASM sampler draws the SAME stream the TS reference would.  Only the DENSE
// single-site-class emission is supported (log_sub of length A²); a block-packed
// multi-class emission returns `None`, and the TS shim keeps those on the TS
// reference (which handles the block structure).

/// Result of `SmideLinSpaceForwardWasm::traceback` — the sampled S…E state path
/// (SMIDE codes S=0,M=1,I=2,D=3,E=4) and its proposal log-probability.
#[wasm_bindgen]
pub struct SmideLinSpaceTracebackWasm {
    path: Vec<u8>,
    log_prob: f64,
}

#[wasm_bindgen]
impl SmideLinSpaceTracebackWasm {
    /// The sampled state path, S…E inclusive (one byte per state).
    pub fn path(&self) -> Vec<u8> {
        self.path.clone()
    }
    /// The path's proposal log-probability (odds-convention conditional posterior).
    pub fn log_prob(&self) -> f64 {
        self.log_prob
    }
}

/// Linear-space SMIDE Forward, exposed across the WASM boundary.  Owns the packed
/// emissions + the (boxed) envelope; TS reads `get_log_forward()` /
/// `get_internal_forward()` and samples a path with `traceback(rng)`.  Built via
/// the envelope-specific factories (`smide_linspace_forward_{full,banded,local}_wasm`).
#[wasm_bindgen]
pub struct SmideLinSpaceForwardWasm {
    log_trans: LogTrans5,
    log_sub: Vec<f64>,
    log_ins: Vec<f64>,
    log_del: Vec<f64>,
    x: LogProfile,
    y: LogProfile,
    alphabet_size: usize,
    budget: f64,
    env: Box<dyn Envelope>,
}

impl SmideLinSpaceForwardWasm {
    /// Shared constructor: validate + pack, given an already-built envelope.
    /// Returns `None` on any shape mismatch, or on a block-packed (multi-class)
    /// emission (`log_sub.len() != A²`) — the rolling-strip ctx is dense-only.
    #[allow(clippy::too_many_arguments)]
    fn build(
        log_trans: &[f64],
        log_sub: &[f64],
        log_ins: &[f64],
        log_del: &[f64],
        x_log_profile: &[f64],
        y_log_profile: &[f64],
        alphabet_size: usize,
        lx: usize,
        ly: usize,
        budget: f64,
        env: Box<dyn Envelope>,
    ) -> Option<SmideLinSpaceForwardWasm> {
        let t = unpack_log_trans(log_trans)?;
        if log_sub.len() != alphabet_size * alphabet_size {
            return None;
        }
        if log_ins.len() != alphabet_size || log_del.len() != alphabet_size {
            return None;
        }
        let x = unpack_log_profile(x_log_profile, lx, alphabet_size)?;
        let y = unpack_log_profile(y_log_profile, ly, alphabet_size)?;
        Some(SmideLinSpaceForwardWasm {
            log_trans: t,
            log_sub: log_sub.to_vec(),
            log_ins: log_ins.to_vec(),
            log_del: log_del.to_vec(),
            x,
            y,
            alphabet_size,
            budget,
            env,
        })
    }
}

#[wasm_bindgen]
impl SmideLinSpaceForwardWasm {
    /// Full log-Forward likelihood (= internal + logDelTotal + logInsTotal);
    /// bridges to TS `forwardLikelihoodLinearSpace(...)` / `getLogForward()`.
    pub fn get_log_forward(&self) -> f64 {
        smide_forward_likelihood_linear_space(
            &self.log_trans,
            &self.log_sub,
            &self.log_ins,
            &self.log_del,
            &self.x,
            &self.y,
            &*self.env,
            self.alphabet_size,
            false,
        )
    }

    /// Odds-convention internal Forward (= `forwardLikelihoodLinearSpace(...,
    /// {internal:true})` / `getLogF(Lx,Ly,E)`); the normaliser the proposal
    /// kernels divide by.
    pub fn get_internal_forward(&self) -> f64 {
        smide_forward_likelihood_linear_space(
            &self.log_trans,
            &self.log_sub,
            &self.log_ins,
            &self.log_del,
            &self.x,
            &self.y,
            &*self.env,
            self.alphabet_size,
            true,
        )
    }

    /// Stochastic linear-space traceback.  `rng` is a JS `() => number` returning
    /// a draw in `[0, 1)`; it is invoked once per categorical decision (cut-cell
    /// choice + base-case backward step), exactly as the TS reference draws from
    /// its `RandomNumberGenerator`, so the RNG stays authoritative in TS.
    pub fn traceback(&self, rng: &js_sys::Function) -> SmideLinSpaceTracebackWasm {
        let mut draw = || {
            rng.call0(&JsValue::NULL)
                .ok()
                .and_then(|v| v.as_f64())
                .expect("SmideLinSpaceForwardWasm.traceback: rng() must return a JS number")
        };
        let (path, log_prob) = smide_forward_traceback_linear_space(
            &self.log_trans,
            &self.log_sub,
            &self.log_ins,
            &self.log_del,
            &self.x,
            &self.y,
            &*self.env,
            self.alphabet_size,
            self.budget,
            &mut draw,
        );
        SmideLinSpaceTracebackWasm { path, log_prob }
    }
}

/// Build a linear-space SMIDE Forward over a `FullEnvelope`.  `budget` is the
/// base-case envelope-cell count (`f64::INFINITY` ⇒ a single base case).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn smide_linspace_forward_full_wasm(
    log_trans: &[f64],
    log_sub: &[f64],
    log_ins: &[f64],
    log_del: &[f64],
    x_log_profile: &[f64],
    y_log_profile: &[f64],
    alphabet_size: usize,
    lx: usize,
    ly: usize,
    budget: f64,
) -> Option<SmideLinSpaceForwardWasm> {
    let env: Box<dyn Envelope> = Box::new(FullEnvelope::new(lx as u32, ly as u32, 5));
    SmideLinSpaceForwardWasm::build(
        log_trans, log_sub, log_ins, log_del, x_log_profile, y_log_profile, alphabet_size, lx, ly,
        budget, env,
    )
}

/// FULL-envelope linear-space SMIDE Forward in rescaled PROBABILITY space — the
/// transcendental-free sibling of {@link SmideLinSpaceForwardWasm} for the default
/// (unbanded) envelope.  `get_log_forward()` / `get_internal_forward()` run the
/// probspace rolling-strip forward (`probspace_log_forward_linear`, parity ~1e-12
/// vs the log kernel); `traceback(rng)` samples via the probspace divide-and-conquer
/// recursion (`smide_probspace_forward_traceback_linear_space`) over a FullEnvelope,
/// drawing the SAME RNG stream as the TS reference.  Banded/local linear-space stay
/// on the log struct until the band-compact conversion window.
#[wasm_bindgen]
pub struct SmideLinSpaceProbspaceForwardWasm {
    log_trans: LogTrans5,
    log_sub: Vec<f64>,
    log_ins: Vec<f64>,
    log_del: Vec<f64>,
    x: LogProfile,
    y: LogProfile,
    alphabet_size: usize,
    budget: f64,
}

impl SmideLinSpaceProbspaceForwardWasm {
    /// Validate + pack (dense single-class emission only, `log_sub.len() == A²`).
    #[allow(clippy::too_many_arguments)]
    fn build(
        log_trans: &[f64],
        log_sub: &[f64],
        log_ins: &[f64],
        log_del: &[f64],
        x_log_profile: &[f64],
        y_log_profile: &[f64],
        alphabet_size: usize,
        lx: usize,
        ly: usize,
        budget: f64,
    ) -> Option<SmideLinSpaceProbspaceForwardWasm> {
        let t = unpack_log_trans(log_trans)?;
        if log_sub.len() != alphabet_size * alphabet_size {
            return None;
        }
        if log_ins.len() != alphabet_size || log_del.len() != alphabet_size {
            return None;
        }
        let x = unpack_log_profile(x_log_profile, lx, alphabet_size)?;
        let y = unpack_log_profile(y_log_profile, ly, alphabet_size)?;
        Some(SmideLinSpaceProbspaceForwardWasm {
            log_trans: t,
            log_sub: log_sub.to_vec(),
            log_ins: log_ins.to_vec(),
            log_del: log_del.to_vec(),
            x,
            y,
            alphabet_size,
            budget,
        })
    }
}

#[wasm_bindgen]
impl SmideLinSpaceProbspaceForwardWasm {
    /// Full log-Forward likelihood (= internal + logDelTotal + logInsTotal); bridges
    /// to TS `getLogForward()`.  Dense emission ⇒ block_size == alphabet_size.
    pub fn get_log_forward(&self) -> f64 {
        probspace_log_forward_linear(
            &self.log_trans, &self.log_sub, &self.log_ins, &self.log_del, &self.x, &self.y,
            self.alphabet_size, self.alphabet_size, false,
        )
    }

    /// Odds-convention internal Forward (= `getLogF(Lx,Ly,E)`); the normaliser the
    /// proposal kernels divide by.
    pub fn get_internal_forward(&self) -> f64 {
        probspace_log_forward_linear(
            &self.log_trans, &self.log_sub, &self.log_ins, &self.log_del, &self.x, &self.y,
            self.alphabet_size, self.alphabet_size, true,
        )
    }

    /// Stochastic probspace linear-space traceback over the FullEnvelope.  `rng` is a
    /// JS `() => number` in `[0,1)`, invoked once per categorical decision, so the
    /// sampler draws the same stream as the TS `smideProbspaceForwardTraceback`.
    pub fn traceback(&self, rng: &js_sys::Function) -> SmideLinSpaceTracebackWasm {
        let mut draw = || {
            rng.call0(&JsValue::NULL)
                .ok()
                .and_then(|v| v.as_f64())
                .expect("SmideLinSpaceProbspaceForwardWasm.traceback: rng() must return a JS number")
        };
        let lx = self.x.len();
        let ly = self.y.len();
        let env = FullEnvelope::new(lx as u32, ly as u32, 5);
        let (path, log_prob) = smide_probspace_forward_traceback_linear_space(
            &self.log_trans, &self.log_sub, &self.log_ins, &self.log_del, &self.x, &self.y,
            &env, self.alphabet_size, self.budget, &mut draw,
        );
        SmideLinSpaceTracebackWasm { path, log_prob }
    }
}

/// Build a FULL-envelope probspace linear-space SMIDE Forward.  `budget` is the
/// base-case envelope-cell count (`f64::INFINITY` ⇒ a single base case).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn smide_probspace_linspace_forward_full_wasm(
    log_trans: &[f64],
    log_sub: &[f64],
    log_ins: &[f64],
    log_del: &[f64],
    x_log_profile: &[f64],
    y_log_profile: &[f64],
    alphabet_size: usize,
    lx: usize,
    ly: usize,
    budget: f64,
) -> Option<SmideLinSpaceProbspaceForwardWasm> {
    SmideLinSpaceProbspaceForwardWasm::build(
        log_trans, log_sub, log_ins, log_del, x_log_profile, y_log_profile, alphabet_size, lx, ly,
        budget,
    )
}

/// Build a linear-space SMIDE Forward over an `AlignmentBandedEnvelope`
/// (matched-pair `pair_xs`/`pair_ys`, guide bandwidth).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn smide_linspace_forward_banded_wasm(
    log_trans: &[f64],
    log_sub: &[f64],
    log_ins: &[f64],
    log_del: &[f64],
    x_log_profile: &[f64],
    y_log_profile: &[f64],
    alphabet_size: usize,
    lx: usize,
    ly: usize,
    pair_xs: &[u32],
    pair_ys: &[u32],
    bandwidth: u32,
    budget: f64,
) -> Option<SmideLinSpaceForwardWasm> {
    if pair_xs.len() != pair_ys.len() {
        return None;
    }
    let env: Box<dyn Envelope> = Box::new(make_alignment_banded_envelope(
        lx as u32, ly as u32, 5, STATE_D, pair_xs, pair_ys, bandwidth,
    ));
    SmideLinSpaceForwardWasm::build(
        log_trans, log_sub, log_ins, log_del, x_log_profile, y_log_profile, alphabet_size, lx, ly,
        budget, env,
    )
}

/// Build a linear-space SMIDE Forward over a `LocalAlignmentEnvelope`
/// (mirrors `smide_forward_local_wasm`: shifted band inside `[x1,x2)×[y1,y2)`,
/// a `StatePathEnvelope` over `outside_state_path` elsewhere).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn smide_linspace_forward_local_wasm(
    log_trans: &[f64],
    log_sub: &[f64],
    log_ins: &[f64],
    log_del: &[f64],
    x_log_profile: &[f64],
    y_log_profile: &[f64],
    alphabet_size: usize,
    lx: usize,
    ly: usize,
    x1: u32,
    y1: u32,
    x2: u32,
    y2: u32,
    inside_pair_xs: &[u32],
    inside_pair_ys: &[u32],
    bandwidth: u32,
    outside_state_path: &[u8],
    budget: f64,
) -> Option<SmideLinSpaceForwardWasm> {
    if inside_pair_xs.len() != inside_pair_ys.len() {
        return None;
    }
    if x2 < x1 || y2 < y1 || x2 > lx as u32 || y2 > ly as u32 {
        return None;
    }
    let banded = make_alignment_banded_envelope(
        x2 - x1,
        y2 - y1,
        5,
        STATE_D,
        inside_pair_xs,
        inside_pair_ys,
        bandwidth,
    );
    let is_match = [false, true, false, false, false];
    let is_insert = [false, false, true, false, false];
    let is_delete = [false, false, false, true, false];
    let state_path_env = StatePathEnvelope::new(
        lx as u32,
        ly as u32,
        5,
        outside_state_path,
        &is_match,
        &is_insert,
        &is_delete,
    );
    let env: Box<dyn Envelope> = Box::new(LocalAlignmentEnvelope::new(
        lx as u32,
        ly as u32,
        5,
        x1,
        y1,
        x2,
        y2,
        banded,
        state_path_env,
    ));
    SmideLinSpaceForwardWasm::build(
        log_trans, log_sub, log_ins, log_del, x_log_profile, y_log_profile, alphabet_size, lx, ly,
        budget, env,
    )
}

/// Slice a flat per-node branch-matrix buffer into per-child Vecs.  `per_node`
/// is the stride: `alphabet_size²` for a single dense block, or the block-packed
/// `alphabet_size * block_size` (= numBlocks · block_size²) for a site-class
/// mixture — the block-DIAGONAL of the augmented matrix, never the dense
/// `(C·A)²`.  The upward pass indexes within each block accordingly.
fn slice_branch_per_child(log_branch_matrices: &[f64], n_nodes: usize, per_node: usize) -> Vec<Vec<f64>> {
    (0..n_nodes)
        .map(|c| log_branch_matrices[c * per_node..(c + 1) * per_node].to_vec())
        .collect()
}

/// Felsenstein column log-prob.
///
/// Inputs:
/// - `log_pi`: length-A equilibrium log-prior.
/// - `log_branch_matrices`: flat `n_nodes × A × A` row-major.  Entry
///   `[c * A * A + s * A + t]` = log P(child=c at symbol t | parent=s, branch).
///   Root entry (no parent) is ignored.
/// - `postorder`: length-`n_nodes` array of node ids (u32).
/// - `n_children`: length-`n_nodes` array; `n_children[n]` is the
///   number of children of node n.
/// - `children_flat`: concatenation of `children_of[n]` lists in
///   node-id order; length = Σ n_children[n].
/// - `column_nodes`: nodes present in this MSA column.
/// - `leaf_residue_nodes`, `leaf_residue_obs`: parallel arrays giving
///   the per-leaf observation symbols.
/// - `root`, `alphabet_size`, `n_nodes`: shape metadata.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn felsenstein_column_log_prob(
    log_pi: &[f64],
    log_branch_matrices: &[f64],
    postorder: &[u32],
    n_children: &[u32],
    children_flat: &[u32],
    column_nodes: &[u32],
    leaf_residue_nodes: &[u32],
    leaf_residue_obs: &[u8],
    root: u32,
    alphabet_size: usize,
    n_nodes: usize,
) -> f64 {
    if log_pi.len() != alphabet_size {
        return f64::NAN;
    }
    if log_branch_matrices.len() != n_nodes * alphabet_size * alphabet_size {
        return f64::NAN;
    }
    if n_children.len() != n_nodes || postorder.len() > n_nodes {
        return f64::NAN;
    }
    if leaf_residue_nodes.len() != leaf_residue_obs.len() {
        return f64::NAN;
    }
    let mut children_of: Vec<Vec<u32>> = Vec::with_capacity(n_nodes);
    let mut cur = 0usize;
    for n in 0..n_nodes {
        let cnt = n_children[n] as usize;
        children_of.push(children_flat[cur..cur + cnt].to_vec());
        cur += cnt;
    }
    let log_branch_matrix_per_child =
        slice_branch_per_child(log_branch_matrices, n_nodes, alphabet_size * alphabet_size);
    let params = FelsensteinParams {
        alphabet_size,
        block_size: alphabet_size, // single-column entry: single-class (one block)
        postorder: postorder.to_vec(),
        children_of,
        log_branch_matrix_per_child,
        log_pi: log_pi.to_vec(),
        n_nodes,
        obs_to_aug_offsets: vec![],     // single-column fixture path: legacy (no degenerate input)
        obs_to_aug_flat: vec![],
    };
    let leaf_residues: Vec<(u32, u8)> = leaf_residue_nodes
        .iter()
        .zip(leaf_residue_obs.iter())
        .map(|(&n, &s)| (n, s))
        .collect();
    let branch = ProbspaceBranchMatrices::from_params(&params);
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, alphabet_size);
    column_log_prob_probspace(&params, &branch, column_nodes, &leaf_residues, root, &mut scratch)
}

/// Paired-column Felsenstein log-prob `P_pair` for the cap-2 TKF-DP
/// coevolution model (mirrors `ts/felsenstein-paired.ts`).  Builds the
/// `k²×k²` pair generator from two per-class single-site rate matrices +
/// the Potts matrix `H`, takes the per-branch matrix exponential, and
/// prunes the joint column over the tree.
///
/// Inputs (all flat, row-major where 2D):
/// - `q1`: `k·k` rate matrix `M₁` (full; off-diagonal entries are read).
/// - `pi1`: length-`k` equilibrium of `Q₁`.
/// - `q2`, `pi2`: likewise for `Q₂`.
/// - `h`: `k·k` symmetric Potts matrix.
/// - `postorder`: length-`n_nodes` node ids (u32), leaves first.
/// - `n_children`: length-`n_nodes`; `n_children[n]` = #children of node n.
/// - `children_flat`: concatenation of `children_of[n]` lists in node-id
///   order; length = Σ n_children[n].
/// - `branch_lengths`: length-`n_nodes`; `branch_lengths[n]` is the length
///   on the edge from node `n` to its parent (root entry ignored).
/// - `column_nodes`: nodes present in this column.
/// - `leaf_residue_nodes`: leaf node ids (u32).
/// - `leaf_joint_states`: parallel to `leaf_residue_nodes`; the JOINT
///   residue `res_i·k + res_j` in `0..k²` (u32 — `k²` exceeds u8 for k ≥ 16).
/// - `root`, `k`, `n_nodes`: shape metadata.
///
/// Returns the joint column log-probability (`f64`), or `NaN` on a shape
/// mismatch.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn pair_column_log_prob_wasm(
    q1: &[f64],
    pi1: &[f64],
    q2: &[f64],
    pi2: &[f64],
    h: &[f64],
    postorder: &[u32],
    n_children: &[u32],
    children_flat: &[u32],
    branch_lengths: &[f64],
    column_nodes: &[u32],
    leaf_residue_nodes: &[u32],
    leaf_joint_states: &[u32],
    root: u32,
    k: usize,
    n_nodes: usize,
) -> f64 {
    let k2 = k * k;
    if q1.len() != k * k
        || q2.len() != k * k
        || h.len() != k * k
        || pi1.len() != k
        || pi2.len() != k
    {
        return f64::NAN;
    }
    if n_children.len() != n_nodes
        || postorder.len() > n_nodes
        || branch_lengths.len() != n_nodes
    {
        return f64::NAN;
    }
    if leaf_residue_nodes.len() != leaf_joint_states.len() {
        return f64::NAN;
    }
    if leaf_joint_states.iter().any(|&s| (s as usize) >= k2) {
        return f64::NAN;
    }
    let mut children_of: Vec<Vec<u32>> = Vec::with_capacity(n_nodes);
    let mut cur = 0usize;
    for n in 0..n_nodes {
        let cnt = n_children[n] as usize;
        if cur + cnt > children_flat.len() {
            return f64::NAN;
        }
        children_of.push(children_flat[cur..cur + cnt].to_vec());
        cur += cnt;
    }
    let leaf_joint_obs: Vec<(u32, usize)> = leaf_residue_nodes
        .iter()
        .zip(leaf_joint_states.iter())
        .map(|(&n, &s)| (n, s as usize))
        .collect();
    pair_column_log_prob(
        q1,
        pi1,
        q2,
        pi2,
        h,
        k,
        n_nodes,
        postorder,
        &children_of,
        branch_lengths,
        column_nodes,
        &leaf_joint_obs,
        root,
    )
}

/// Batched Felsenstein column log-prob across all MSA columns for one
/// `(tree, branch_lengths, rate_matrix)` set.  Replaces the per-call
/// marshalling overhead of `felsenstein_column_log_prob` for the common
/// hot path in `makeTKFLogLikelihood`: build the precomputed params
/// once (TS side), pass them ONCE, and get back a `Float64Array` of
/// `n_columns` log-probs.
///
/// Inputs:
/// - `log_pi`: length-A equilibrium prior.
/// - `log_branch_matrices`: flat `n_nodes × A × A` row-major.
/// - `postorder`, `n_children`, `children_flat`: tree-shape arrays
///   (same as `felsenstein_column_log_prob`).
/// - `column_offsets`: length `n_columns + 1`; `column_offsets[c]` is
///   the start index in `column_nodes_flat` / `column_leaf_obs_flat`
///   for column `c`'s nodes.
/// - `column_nodes_flat`: concatenation of per-column node-id lists.
/// - `column_leaf_obs_offsets`: length `n_columns + 1`; `[c]` is the
///   start index in `column_leaf_residue_nodes_flat` /
///   `column_leaf_residue_obs_flat` for column `c`'s leaf residues.
/// - `column_leaf_residue_nodes_flat`, `column_leaf_residue_obs_flat`:
///   concatenations of per-column `(leaf_node, observed_sym)` pairs.
/// - `root`, `alphabet_size`, `n_nodes`, `n_columns`: shape metadata.
///
/// Returns `Float64Array` of length `n_columns`.  Per-column ordering
/// matches the input column indexing.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn felsenstein_batch_columns_log_prob(
    log_pi: &[f64],
    log_branch_matrices: &[f64],
    postorder: &[u32],
    n_children: &[u32],
    children_flat: &[u32],
    column_offsets: &[u32],
    column_nodes_flat: &[u32],
    column_leaf_obs_offsets: &[u32],
    column_leaf_residue_nodes_flat: &[u32],
    column_leaf_residue_obs_flat: &[u8],
    // Per-column "subtree root": the node at which to read the final
    // per-symbol log profile (TS reference's
    // `SubtreeRoot(ColumnNodes(col), root, tree)`).  Required because
    // the chain's nominal root may not be in every column.
    column_subtree_roots: &[u32],
    // IUPAC observation-expansion table (CSR), shared with the TS reference
    // (`buildObservationMap`): for observed symbol `o`, the leaf lights up
    // `obs_to_aug_flat[obs_to_aug_offsets[o]..offsets[o+1]]`.  Empty ⇒ legacy
    // `{obs, obs+block_size, …}` block replication.
    obs_to_aug_offsets: &[u32],
    obs_to_aug_flat: &[u32],
    alphabet_size: usize,
    block_size: usize,
    n_nodes: usize,
    n_columns: usize,
) -> Vec<f64> {
    // Postorder may be shorter than n_nodes (sparse trees with
    // gaps in node-id space — happens when histories are derived from
    // larger histories via SplitBranch/MergeBranches).  The algorithm
    // visits only the nodes in `postorder`; absent nodes contribute
    // nothing.  Only the per-node arrays sized by `n_nodes` need to
    // match exactly.
    if log_pi.len() != alphabet_size
        || log_branch_matrices.len() != n_nodes * alphabet_size * block_size
        || n_children.len() != n_nodes
        || postorder.len() > n_nodes
        || column_offsets.len() != n_columns + 1
        || column_leaf_obs_offsets.len() != n_columns + 1
        || column_subtree_roots.len() != n_columns
    {
        return vec![f64::NAN; n_columns];
    }
    let mut children_of: Vec<Vec<u32>> = Vec::with_capacity(n_nodes);
    let mut cur = 0usize;
    for n in 0..n_nodes {
        let cnt = n_children[n] as usize;
        children_of.push(children_flat[cur..cur + cnt].to_vec());
        cur += cnt;
    }
    // Block-packed: per child, `numBlocks · block_size²` (= alphabet_size ·
    // block_size) entries — the block diagonal only.  Single-class ⇒ block_size
    // == alphabet_size ⇒ alphabet_size², byte-identical to the old dense layout.
    let log_branch_matrix_per_child =
        slice_branch_per_child(log_branch_matrices, n_nodes, alphabet_size * block_size);
    let params = FelsensteinParams {
        alphabet_size,
        block_size,
        postorder: postorder.to_vec(),
        children_of,
        log_branch_matrix_per_child,
        log_pi: log_pi.to_vec(),
        n_nodes,
        obs_to_aug_offsets: obs_to_aug_offsets.to_vec(),
        obs_to_aug_flat: obs_to_aug_flat.to_vec(),
    };
    // Rescaled probability-space pruning: exponentiate the per-branch log-matrices + π ONCE, then
    // every column is a mul-add block reduction with a per-node rescale (zero per-cell transcendentals).
    let branch = ProbspaceBranchMatrices::from_params(&params);
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, alphabet_size);
    let mut out = Vec::with_capacity(n_columns);
    for c in 0..n_columns {
        let n_start = column_offsets[c] as usize;
        let n_end = column_offsets[c + 1] as usize;
        let l_start = column_leaf_obs_offsets[c] as usize;
        let l_end = column_leaf_obs_offsets[c + 1] as usize;
        let column_nodes: Vec<u32> = column_nodes_flat[n_start..n_end].to_vec();
        let leaf_residues: Vec<(u32, u8)> = column_leaf_residue_nodes_flat[l_start..l_end]
            .iter()
            .zip(column_leaf_residue_obs_flat[l_start..l_end].iter())
            .map(|(&n, &s)| (n, s))
            .collect();
        let subtree_root = column_subtree_roots[c];
        out.push(column_log_prob_probspace(
            &params,
            &branch,
            &column_nodes,
            &leaf_residues,
            subtree_root,
            &mut scratch,
        ));
    }
    out
}

/// Batched Felsenstein per-column root-node log-profile.  Returns a
/// flat `n_columns × alphabet_size` row-major buffer of per-symbol log
/// probabilities at the column's subtree root.  Replaces the per-call
/// marshalling cost of running `column_log_profile_into` once per
/// column from the TS side — the hot path of `logHistoryRootPSWM`.
///
/// Inputs match `felsenstein_batch_columns_log_prob`.  Differs only in
/// the output: instead of a `Float64Array` of `n_columns` scalars,
/// returns `Float64Array` of `n_columns * alphabet_size` values, in
/// `[col * A + sym]` row-major order.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn felsenstein_batch_columns_log_profile(
    log_pi: &[f64],
    log_branch_matrices: &[f64],
    postorder: &[u32],
    n_children: &[u32],
    children_flat: &[u32],
    column_offsets: &[u32],
    column_nodes_flat: &[u32],
    column_leaf_obs_offsets: &[u32],
    column_leaf_residue_nodes_flat: &[u32],
    column_leaf_residue_obs_flat: &[u8],
    column_subtree_roots: &[u32],
    // IUPAC observation-expansion table (CSR), shared with the TS reference
    // (`buildObservationMap`): for observed symbol `o`, the leaf lights up
    // `obs_to_aug_flat[obs_to_aug_offsets[o]..offsets[o+1]]`.  Empty ⇒ legacy
    // `{obs, obs+block_size, …}` block replication.
    obs_to_aug_offsets: &[u32],
    obs_to_aug_flat: &[u32],
    alphabet_size: usize,
    block_size: usize,
    n_nodes: usize,
    n_columns: usize,
) -> Vec<f64> {
    if log_pi.len() != alphabet_size
        || log_branch_matrices.len() != n_nodes * alphabet_size * block_size
        || n_children.len() != n_nodes
        || postorder.len() > n_nodes
        || column_offsets.len() != n_columns + 1
        || column_leaf_obs_offsets.len() != n_columns + 1
        || column_subtree_roots.len() != n_columns
    {
        return vec![f64::NAN; n_columns * alphabet_size];
    }
    let mut children_of: Vec<Vec<u32>> = Vec::with_capacity(n_nodes);
    let mut cur = 0usize;
    for n in 0..n_nodes {
        let cnt = n_children[n] as usize;
        children_of.push(children_flat[cur..cur + cnt].to_vec());
        cur += cnt;
    }
    // Block-packed: per child, `numBlocks · block_size²` (= alphabet_size ·
    // block_size) entries — the block diagonal only.  Single-class ⇒ block_size
    // == alphabet_size ⇒ alphabet_size², byte-identical to the old dense layout.
    let log_branch_matrix_per_child =
        slice_branch_per_child(log_branch_matrices, n_nodes, alphabet_size * block_size);
    let params = FelsensteinParams {
        alphabet_size,
        block_size,
        postorder: postorder.to_vec(),
        children_of,
        log_branch_matrix_per_child,
        log_pi: log_pi.to_vec(),
        n_nodes,
        obs_to_aug_offsets: obs_to_aug_offsets.to_vec(),
        obs_to_aug_flat: obs_to_aug_flat.to_vec(),
    };
    // Rescaled probability-space pruning: exponentiate the per-branch log-matrices + π ONCE, then
    // every column is a mul-add block reduction with a per-node rescale (zero per-cell transcendentals);
    // the per-symbol PSWM read-out is `ln(clv_root) + log_scale_root`.  Matches the log-space
    // `column_log_profile_into` + `node_profile` to ~1e-12 (same tolerance the scalar path ships).
    let branch = ProbspaceBranchMatrices::from_params(&params);
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, alphabet_size);
    let mut out = vec![0.0; n_columns * alphabet_size];
    for c in 0..n_columns {
        let n_start = column_offsets[c] as usize;
        let n_end = column_offsets[c + 1] as usize;
        let l_start = column_leaf_obs_offsets[c] as usize;
        let l_end = column_leaf_obs_offsets[c + 1] as usize;
        let column_nodes: Vec<u32> = column_nodes_flat[n_start..n_end].to_vec();
        let leaf_residues: Vec<(u32, u8)> = column_leaf_residue_nodes_flat[l_start..l_end]
            .iter()
            .zip(column_leaf_residue_obs_flat[l_start..l_end].iter())
            .map(|(&n, &s)| (n, s))
            .collect();
        let subtree_root = column_subtree_roots[c];
        column_log_profile_probspace_into(
            &params,
            &branch,
            &column_nodes,
            &leaf_residues,
            subtree_root,
            &mut scratch,
            &mut out[c * alphabet_size..(c + 1) * alphabet_size],
        );
    }
    out
}

/// Batched Felsenstein inside+OUTSIDE (up-down) sweep — the Rust port of the TS
/// `reattach-peel-probspace.ts` sweep (`insideProbspace` + `outsideProbspaceRestAtP`),
/// the ~25% "regraft peel" hot spot (doc/plans/rust-port.md §5 P1 /
/// incremental-subst-clv.md §8b Phase 0b).  ONE sweep per column, rooted at a
/// single `root` (the `contentKeyedWholeTreePeel` convention: max-id root,
/// all-ones root mask), returns per-column per-node BOTH directional messages in
/// LOG space:
///   - `down_log[c][v][s]`    = the inside CLV at v  (= TS `scaledVecToLog(down[v])`)
///   - `restatp_log[c][v][s]` = the outside restAtP at v (= TS `scaledVecToLog(restAtP[v])`;
///        the root's is neutral — never read, as the max-id root is never an edge child)
///
/// Output layout: a single `2 · n_columns · n_nodes · alphabet_size` buffer —
/// the `down` block first (`out[c·n_nodes·A + v·A + s]`), then the `restatp`
/// block at offset `n_columns·n_nodes·A`.  Inputs match
/// `felsenstein_batch_columns_log_prob` except a single `root` replaces the
/// per-column subtree roots.  Bit-parity ~1e-12 with the TS sweep (same exp'd
/// transitions, same left-to-right rescale order).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn felsenstein_batch_updown(
    log_pi: &[f64],
    log_branch_matrices: &[f64],
    postorder: &[u32],
    n_children: &[u32],
    children_flat: &[u32],
    column_offsets: &[u32],
    column_nodes_flat: &[u32],
    column_leaf_obs_offsets: &[u32],
    column_leaf_residue_nodes_flat: &[u32],
    column_leaf_residue_obs_flat: &[u8],
    obs_to_aug_offsets: &[u32],
    obs_to_aug_flat: &[u32],
    alphabet_size: usize,
    block_size: usize,
    n_nodes: usize,
    n_columns: usize,
    root: usize,
) -> Vec<f64> {
    let per_col = n_nodes * alphabet_size;
    // INC-O3b-2: emit RESCALED PROB + per-node SCALE (not ln(prob)+scale), so the TS consumer
    // (`pullUpScaledVec`) takes prob as vecProb and scale as vmax directly — no log read-out / re-exp.
    // Layout = [down_prob (n_cols·per_col), restatp_prob (n_cols·per_col),
    //           down_scale (n_cols·n_nodes), restatp_scale (n_cols·n_nodes)].
    let prob_total = 2 * n_columns * per_col;
    let scale_total = 2 * n_columns * n_nodes;
    let total = prob_total + scale_total;
    if log_pi.len() != alphabet_size
        || log_branch_matrices.len() != n_nodes * alphabet_size * block_size
        || n_children.len() != n_nodes
        || postorder.len() > n_nodes
        || column_offsets.len() != n_columns + 1
        || column_leaf_obs_offsets.len() != n_columns + 1
        || root >= n_nodes
    {
        return vec![f64::NAN; total.max(1)];
    }
    let mut children_of: Vec<Vec<u32>> = Vec::with_capacity(n_nodes);
    let mut cur = 0usize;
    for n in 0..n_nodes {
        let cnt = n_children[n] as usize;
        children_of.push(children_flat[cur..cur + cnt].to_vec());
        cur += cnt;
    }
    let log_branch_matrix_per_child =
        slice_branch_per_child(log_branch_matrices, n_nodes, alphabet_size * block_size);
    let params = FelsensteinParams {
        alphabet_size,
        block_size,
        postorder: postorder.to_vec(),
        children_of,
        log_branch_matrix_per_child,
        log_pi: log_pi.to_vec(),
        n_nodes,
        obs_to_aug_offsets: obs_to_aug_offsets.to_vec(),
        obs_to_aug_flat: obs_to_aug_flat.to_vec(),
    };
    let branch = ProbspaceBranchMatrices::from_params(&params);
    let mut scratch = FelsensteinUpDownScratch::new(n_nodes, alphabet_size);
    let mut out = vec![0.0; total];
    let (prob_part, scale_part) = out.split_at_mut(prob_total);
    let (down_prob, restatp_prob) = prob_part.split_at_mut(n_columns * per_col);
    let (down_scale, restatp_scale) = scale_part.split_at_mut(n_columns * n_nodes);
    for c in 0..n_columns {
        let n_start = column_offsets[c] as usize;
        let n_end = column_offsets[c + 1] as usize;
        let l_start = column_leaf_obs_offsets[c] as usize;
        let l_end = column_leaf_obs_offsets[c + 1] as usize;
        let column_nodes: Vec<u32> = column_nodes_flat[n_start..n_end].to_vec();
        let leaf_residues: Vec<(u32, u8)> = column_leaf_residue_nodes_flat[l_start..l_end]
            .iter()
            .zip(column_leaf_residue_obs_flat[l_start..l_end].iter())
            .map(|(&n, &s)| (n, s))
            .collect();
        updown_column_probspace_prob_into(
            &params,
            &branch,
            &column_nodes,
            &leaf_residues,
            root as u32,
            &mut scratch,
            &mut down_prob[c * per_col..(c + 1) * per_col],
            &mut down_scale[c * n_nodes..(c + 1) * n_nodes],
            &mut restatp_prob[c * per_col..(c + 1) * per_col],
            &mut restatp_scale[c * n_nodes..(c + 1) * n_nodes],
            None,
        );
    }
    out
}

/// P2 engine (doc/plans/rust-port.md §5) — the substitution log-likelihood
/// `logSub` of a WHOLE History, computed in Rust (`BuildMSA` + rescaled
/// probability-space Felsenstein), the Rust port of `ts/mcmc.ts computeLogSub`.
/// `history_json` is the serialized `engine::HistoryData`; `q_row_major` + `pi`
/// are the single-class reversible rate matrix + equilibrium.  Returns `NaN` on a
/// malformed payload.  This is the first step of moving the ENGINE (not just the
/// leaf kernels) into Rust so a whole likelihood/move crosses the boundary once.
#[wasm_bindgen]
pub fn engine_log_sub(history_json: &str, q_row_major: &[f64], pi: &[f64], obs_offsets: &[u32], obs_flat: &[u32]) -> f64 {
    let table = crate::engine::ObsTable::supplied(obs_offsets.to_vec(), obs_flat.to_vec());
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::engine_log_sub(&d, q_row_major, pi, &table),
        Err(_) => f64::NAN,
    }
}

/// §A5 diagnostic VALUE export: the trait-CTMC Felsenstein log-likelihood of a history under a trait
/// config — parity vs TS `traitLogLikelihood`, incl. on EVOLVED (spliced-topology) histories. `NaN` on
/// a malformed payload / empty trait config.
#[wasm_bindgen]
pub fn engine_trait_loglik(history_json: &str, trait_json: &str) -> f64 {
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::engine_trait_loglik_impl(&d, trait_json),
        Err(_) => f64::NAN,
    }
}

/// N1 (native-CLI foundation, I5): parse a Newick tree + aligned sequence rows into the engine's
/// `HistoryData` JSON (`crate::io::parse_tree_and_msa`) — so the native path and the TS CLI build the
/// SAME engine input.  `rows_json` = JSON `[[name,row],...]` in input order; `alphabet_json` = JSON
/// `[tok,...]` (single-char tokens, case-insensitive residue match); `gap` = the gap character.
/// Returns the serialized `HistoryData` (deterministic canonical orders; the engine deserializes it
/// order-independently) or `{"err":"..."}` on a malformed payload / parse error.
#[wasm_bindgen]
pub fn engine_parse_tree_and_msa(newick: &str, rows_json: &str, alphabet_json: &str, gap: &str) -> String {
    let rows: Vec<(String, String)> = match serde_json::from_str(rows_json) {
        Ok(r) => r,
        Err(e) => return format!("{{\"err\":\"rows_json: {e}\"}}"),
    };
    let alphabet: Vec<String> = match serde_json::from_str(alphabet_json) {
        Ok(a) => a,
        Err(e) => return format!("{{\"err\":\"alphabet_json: {e}\"}}"),
    };
    let gap_char = gap.chars().next().unwrap_or('-');
    match crate::io::parse_tree_and_msa(newick, &rows, &alphabet, gap_char) {
        Ok(parsed) => serde_json::to_string(&parsed.history)
            .unwrap_or_else(|e| format!("{{\"err\":\"serialize: {e}\"}}")),
        Err(e) => format!("{{\"err\":\"{}\"}}", e.replace('"', "'")),
    }
}

/// CLI ingest step (TS `build-run.ts assembleInitialHistory` → `suppressDegree2Nodes`, Mode-1 only):
/// collapse every degree-2 node (the rooted-binary root) by merging its two incident branches, yielding
/// the unrooted degree-3 topology the sampler runs on.  Exposed so a parity test can mirror the native
/// binary's exact parse→suppress→run pipeline on the reference side.  `history_json` = a serialized
/// `HistoryData`; returns the suppressed `HistoryData` (canonical-sorted) or `{"err":…}`.
#[wasm_bindgen]
pub fn engine_suppress_degree2_nodes(history_json: &str) -> String {
    let hd: crate::engine::HistoryData = match serde_json::from_str(history_json) {
        Ok(h) => h,
        Err(e) => return format!("{{\"err\":\"history_json: {e}\"}}"),
    };
    let out = crate::engine::suppress_degree2_nodes(&hd);
    serde_json::to_string(&out).unwrap_or_else(|e| format!("{{\"err\":\"serialize: {e}\"}}"))
}

/// §I7 forward TKF92 simulator (`crate::analysis::simulator::simulate_history`, port of `ts/simulator.ts`
/// `SimulateHistory`) — draws a random history under the TKF92 prior, bit-identical to TS on the SAME
/// MT19937 seed.  `edges_json` = `[[lo,hi],…]` in the TS `tree` Set iteration order (so the BFS branch
/// visit order — hence the rng draw order — matches TS); `bl_json` = `[[lo,hi,len],…]`; `q`/`pi` the
/// (reversible, single-class) substitution generator row-major + its stationary.  Returns a serialized
/// `HistoryData` (canonical-sorted) or `{"err":…}`.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn engine_simulate_history(
    edges_json: &str,
    bl_json: &str,
    root: u32,
    lambda: f64,
    mu: f64,
    r: f64,
    q: &[f64],
    pi: &[f64],
    seed: u32,
) -> String {
    let edges: Vec<[crate::tree::Node; 2]> = match serde_json::from_str(edges_json) {
        Ok(e) => e,
        Err(e) => return format!("{{\"err\":\"edges_json: {e}\"}}"),
    };
    let bl_vec: Vec<(crate::tree::Node, crate::tree::Node, f64)> = match serde_json::from_str(bl_json) {
        Ok(b) => b,
        Err(e) => return format!("{{\"err\":\"bl_json: {e}\"}}"),
    };
    let mut bl: rustc_hash::FxHashMap<crate::tree::BranchKey, f64> = rustc_hash::FxHashMap::default();
    for (a, b, l) in &bl_vec {
        bl.insert(crate::tree::make_branch_key(*a, *b), *l);
    }
    let mut rng = crate::numerics::rng::MersenneTwister::new(seed);
    let hd = crate::analysis::simulator::simulate_history(&mut rng, &edges, &bl, root as crate::tree::Node, lambda, mu, r, q, pi);
    serde_json::to_string(&hd).unwrap_or_else(|e| format!("{{\"err\":\"serialize: {e}\"}}"))
}

/// N2 (native-CLI output): a `HistoryData` + id→name table → a Stockholm string
/// (`crate::engine::history_to_stockholm`, port of `historyToStockholm`) — the native binary's output
/// writer.  `names_json` = JSON `[name,...]` indexed by node id (empty string ⇒ `Node{i}`); `gap`/`wild`
/// are the gap/wildcard chars.  No `#=GF` extras / annotations in this base path.  `{"err":...}` on a
/// malformed `history_json`.
#[wasm_bindgen]
pub fn engine_history_to_stockholm(
    history_json: &str, alphabet_json: &str, names_json: &str, gap: &str, wild: &str,
) -> String {
    let d = match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => d,
        Err(e) => return format!("{{\"err\":\"history_json: {e}\"}}"),
    };
    let alphabet: Vec<String> = match serde_json::from_str(alphabet_json) {
        Ok(a) => a,
        Err(e) => return format!("{{\"err\":\"alphabet_json: {e}\"}}"),
    };
    let names: Vec<String> = match serde_json::from_str(names_json) {
        Ok(n) => n,
        Err(e) => return format!("{{\"err\":\"names_json: {e}\"}}"),
    };
    let gap_char = gap.chars().next().unwrap_or('-');
    let wild_char = wild.chars().next().unwrap_or('*');
    crate::engine::history_to_stockholm(&d, &alphabet, &names, gap_char, wild_char, &[])
}

/// N3 (native-CLI, M0): run the minimal base-TKF92 / Mode-1 / single-class chain via the SAME
/// `engine::run_mcmc_minimal` the native binary calls, and return the serialized `MoveChainOut` (incl.
/// `final_history`).  Lets the N3 gate drive the exact native pipeline from TS with no hand-matching of
/// `engine_move_chain`'s 60-arg default list.  `NaN`-free; `{"err":...}` on a malformed `history_json`.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
pub fn engine_run_mcmc_minimal(
    history_json: &str, q_row_major: &[f64], pi: &[f64], lambda: f64, mu: f64, r: f64, seed: u32, n: usize,
    w_tree_scale: f64, w_branch_slide: f64, w_align_branch: f64, w_align_node: f64,
    w_align_subtree: f64, w_prune_graft: f64, w_reattach_mtm: f64,
    indel_prior_h: f64, w_indel_kappa: f64, w_indel_rate: f64, w_indel_r: f64, bl_prior_rate: f64,
) -> String {
    let d = match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => d,
        Err(e) => return format!("{{\"err\":\"history_json: {e}\"}}"),
    };
    let out = crate::engine::run_mcmc_minimal(
        &d, q_row_major, pi, lambda, mu, r, seed, n,
        w_tree_scale, w_branch_slide, w_align_branch, w_align_node, w_align_subtree, w_prune_graft, w_reattach_mtm,
        indel_prior_h, w_indel_kappa, w_indel_rate, w_indel_r, bl_prior_rate,
    );
    serde_json::to_string(&out).unwrap_or_else(|e| format!("{{\"err\":\"serialize: {e}\"}}"))
}

/// N7 (native-CLI, `--gamma K`): the `engine_run_mcmc_minimal` sibling that adds a discretised-Γ rate
/// mixture whose shape α is DRAWN in a `sampleInitial` phase (reproducing TS `runMCMC`'s single
/// `gammaIidRateMixture.sampleInitial` α draw on the chain rng) before the move loop — so the native
/// `--gamma` run is bit-identical to a REAL `runMCMC {priorTerms:[gammaIidRateMixture({K})]}` with NO
/// `resumeExtra`.  `gamma_k` ≥ 2; `w_gamma_alpha`/`gamma_alpha_sigma`/`gamma_alpha_prior_rate` are the
/// alphaSlide selection weight / σ (TS 0.3) / Exp α-prior rate (TS 1.0).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn engine_run_mcmc_minimal_gamma(
    history_json: &str, q_row_major: &[f64], pi: &[f64], lambda: f64, mu: f64, r: f64, seed: u32, n: usize,
    w_tree_scale: f64, w_branch_slide: f64, w_align_branch: f64, w_align_node: f64,
    w_align_subtree: f64, w_prune_graft: f64, w_reattach_mtm: f64,
    indel_prior_h: f64, w_indel_kappa: f64, w_indel_rate: f64, w_indel_r: f64, bl_prior_rate: f64,
    gamma_k: usize, w_gamma_alpha: f64, gamma_alpha_sigma: f64, gamma_alpha_prior_rate: f64,
) -> String {
    let d = match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => d,
        Err(e) => return format!("{{\"err\":\"history_json: {e}\"}}"),
    };
    let out = crate::engine::run_mcmc_minimal_gamma(
        &d, q_row_major, pi, lambda, mu, r, seed, n,
        w_tree_scale, w_branch_slide, w_align_branch, w_align_node, w_align_subtree, w_prune_graft, w_reattach_mtm,
        indel_prior_h, w_indel_kappa, w_indel_rate, w_indel_r, bl_prior_rate,
        gamma_k, w_gamma_alpha, gamma_alpha_sigma, gamma_alpha_prior_rate,
    );
    serde_json::to_string(&out).unwrap_or_else(|e| format!("{{\"err\":\"serialize: {e}\"}}"))
}

/// N7 (native-CLI, folded rate MIXTURE): the general `--gamma` and/or `--invariable` entry.  α (if
/// `has_gamma`) and/or p_inv (if `has_invariable`) are DRAWN in a `sampleInitial` phase, in CLI registration
/// order (gamma BEFORE invariable), on the chain rng — so the native +Γ / +I / +Γ+I run is bit-identical to a
/// REAL `runMCMC {priorTerms:[gammaIidRateMixture, invariableSitesPrior]}` with NO `resumeExtra`.  p_inv's
/// draw is `sampleBeta(beta_a, beta_b)`; `p_inv_sigma`/`w_pinv` are the pInvSlide σ (TS 0.5) / selection weight.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn engine_run_mcmc_minimal_mix(
    history_json: &str, q_row_major: &[f64], pi: &[f64], lambda: f64, mu: f64, r: f64, seed: u32, n: usize,
    w_tree_scale: f64, w_branch_slide: f64, w_align_branch: f64, w_align_node: f64,
    w_align_subtree: f64, w_prune_graft: f64, w_reattach_mtm: f64,
    indel_prior_h: f64, w_indel_kappa: f64, w_indel_rate: f64, w_indel_r: f64, bl_prior_rate: f64,
    has_gamma: bool, gamma_k: usize, w_gamma_alpha: f64, gamma_alpha_sigma: f64, gamma_alpha_prior_rate: f64,
    has_invariable: bool, w_pinv: f64, p_inv_sigma: f64, beta_a: f64, beta_b: f64,
) -> String {
    let d = match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => d,
        Err(e) => return format!("{{\"err\":\"history_json: {e}\"}}"),
    };
    let out = crate::engine::run_mcmc_minimal_mix(
        &d, q_row_major, pi, lambda, mu, r, seed, n,
        w_tree_scale, w_branch_slide, w_align_branch, w_align_node, w_align_subtree, w_prune_graft, w_reattach_mtm,
        indel_prior_h, w_indel_kappa, w_indel_rate, w_indel_r, bl_prior_rate,
        has_gamma, gamma_k, w_gamma_alpha, gamma_alpha_sigma, gamma_alpha_prior_rate,
        has_invariable, w_pinv, p_inv_sigma, beta_a, beta_b,
    );
    serde_json::to_string(&out).unwrap_or_else(|e| format!("{{\"err\":\"serialize: {e}\"}}"))
}

/// N7 (native-CLI config-struct): the general native entry — ONE `config_json` (a `NativeRunConfig`:
/// base + moves + indel + bl-prior + folded +Γ/+I mixture + optional `gtr`) → `MoveChainOut`.  Subsumes
/// `engine_run_mcmc_minimal{,_gamma,_mix}` and adds GTR (`--gtr`, the first substitution OWNER through this
/// path).  Bit-identical to a REAL `runMCMC` (no resumeExtra) for the carried families.  `{"err":...}` on a
/// malformed `history_json` / `config_json`.
#[wasm_bindgen]
pub fn engine_run_mcmc_native(history_json: &str, q_row_major: &[f64], pi: &[f64], config_json: &str) -> String {
    let d = match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => d,
        Err(e) => return format!("{{\"err\":\"history_json: {e}\"}}"),
    };
    let cfg = match serde_json::from_str::<crate::engine::NativeRunConfig>(config_json) {
        Ok(c) => c,
        Err(e) => return format!("{{\"err\":\"config_json: {e}\"}}"),
    };
    let out = crate::engine::run_mcmc_native(&d, q_row_major, pi, cfg);
    serde_json::to_string(&out).unwrap_or_else(|e| format!("{{\"err\":\"serialize: {e}\"}}"))
}

/// INC-O0b cross-engine trajectory-hash gate: the `engine_run_mcmc_native` sibling that returns the
/// deterministic per-move trajectory DIGEST (`trajectory_fnv1a`) instead of the full MoveChainOut JSON.
/// Driven with the SAME (history_json, q, pi, config_json) the native binary's `--trajectory-hash` run
/// used (native-cli-parity already proves that config match via byte-equal final Stockholm), its hex must
/// equal the binary's — the shared `trajectory_fnv1a` is compiled to both targets, so a mismatch is a REAL
/// native≠wasm per-move divergence, never a formatting artifact.
#[wasm_bindgen]
pub fn engine_run_mcmc_native_trajectory_hash(history_json: &str, q_row_major: &[f64], pi: &[f64], config_json: &str) -> String {
    let d = match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => d,
        Err(e) => return format!("{{\"err\":\"history_json: {e}\"}}"),
    };
    let cfg = match serde_json::from_str::<crate::engine::NativeRunConfig>(config_json) {
        Ok(c) => c,
        Err(e) => return format!("{{\"err\":\"config_json: {e}\"}}"),
    };
    let out = crate::engine::run_mcmc_native(&d, q_row_major, pi, cfg);
    crate::engine::trajectory_fnv1a(&out)
}

/// N7 (native-CLI, Mode-2): the warm-start Mode2Wire DERIVATION — build the Mode2Wire JSON from a warm-start
/// `history_json` (HistoryData) + optional per-leaf decimal-year dates (`dates_json` = `[[node,date],…]`, "" ⇒
/// contemporaneous).  `clock_mean`/`clock_sd`/`coalescent_ne` NaN ⇒ auto-fit (the TS `undefined` overrides).
/// Shared by the native binary (which calls `derive_mode2_wire_from_data` directly) + the §N7-Mode2-derive gate
/// so both produce byte-identical wires; the gate pins it against the TS run-analysis derivation.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn engine_derive_mode2_wire(
    history_json: &str,
    dates_json: &str,
    strict: bool,
    clock_mean: f64,
    clock_sd: f64,
    coalescent_ne: f64,
    scale_bound: f64,
    tree_prior: &str,
    tree_prior_params_json: &str,
) -> String {
    let d = match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => d,
        Err(e) => return format!("{{\"err\":\"history_json: {e}\"}}"),
    };
    let leaf_dates: Vec<(crate::tree::Node, f64)> = if dates_json.is_empty() {
        Vec::new()
    } else {
        match serde_json::from_str(dates_json) {
            Ok(v) => v,
            Err(e) => return format!("{{\"err\":\"dates_json: {e}\"}}"),
        }
    };
    // The tree-prior CLI params (all `--yule-*`/`--bd-*`/… flag values) ride as ONE JSON object (fixed wasm
    // signature as the family grows); "" ⇒ all-default (coalescent uses none).
    let params: crate::engine::TreePriorCliParams = if tree_prior_params_json.is_empty() {
        crate::engine::TreePriorCliParams::default()
    } else {
        match serde_json::from_str(tree_prior_params_json) {
            Ok(p) => p,
            Err(e) => return format!("{{\"err\":\"tree_prior_params_json: {e}\"}}"),
        }
    };
    let opt = |x: f64| if x.is_nan() { None } else { Some(x) };
    // Build the tree-prior overlay via the SAME engine helper the native binary uses ⇒ the N9 reference wire
    // is byte-identical to the binary's derived wire ("" / "coalescent" ⇒ the default fixed-Ne coalescent).
    let overlay = crate::engine::tree_prior_overlay(tree_prior, &params);
    match crate::engine::derive_mode2_wire_from_data(&d, &leaf_dates, strict, opt(clock_mean), opt(clock_sd), opt(coalescent_ne), scale_bound, overlay) {
        Ok(s) => s,
        Err(e) => format!("{{\"err\":\"{e}\"}}"),
    }
}

/// N8 (native-CLI, I5): a built-in empirical protein rate matrix → JSON `[q_row_major[400], pi[20]]` in
/// PAML amino-acid order, for a byte-identity check vs TS `buildBuiltInMatrix(name)` →
/// `denseRateMatrixFromJSON` → `getMatrix()`/`getEqmProbs()`.  `{"err":...}` on an unknown / not-yet-ported model.
#[wasm_bindgen]
pub fn engine_builtin_protein_matrix(name: &str) -> String {
    match crate::models::protein_matrices::built_in_matrix(name) {
        Ok((q, pi)) => serde_json::to_string(&(q, pi)).unwrap_or_default(),
        Err(e) => format!("{{\"err\":\"{}\"}}", e.replace('"', "'")),
    }
}

/// loadModel parity export: the DENSE-model-JSON loader (`io::load_model_dense_json`, the port of TS
/// `loadModel` + `denseRateMatrixFromJSON` + the #163 unit-rate rescale + the λ/μ/r defaults + λ<μ adjust) →
/// JSON `{"alphabet":[…],"q":[row-major, negative diagonal],"pi":[…],"lambda":…,"mu":…,"r":…}`, for a
/// byte/ULP-identity check vs TS `loadModel(json)` → `{sub.getMatrix(), sub.getEqmProbs(), indel.{λ,μ,r}}`.
/// `{"err":...}` on a malformed / mixture / missing-rootprob model.
#[wasm_bindgen]
pub fn engine_load_model_dense(json_text: &str) -> String {
    match crate::io::load_model_dense_json(json_text) {
        Ok((alphabet, q, pi, lambda, mu, r)) => serde_json::json!({
            "alphabet": alphabet, "q": q, "pi": pi, "lambda": lambda, "mu": mu, "r": r,
        })
        .to_string(),
        Err(e) => format!("{{\"err\":\"{}\"}}", e.replace('"', "'")),
    }
}

/// parse_newick tree-Set INSERTION-ORDER parity export: `parse_newick(newick).ordered_edges` decoded to
/// `[[lo,hi], …]` — the NODE-ID order TS `parseNewick`'s JS `Set` preserves and the SimulateHistory BFS
/// draws rng in.  Compared to TS `[...parseNewick(newick).tree].map(parseBranch)` for the #12-class
/// ledger-reproducibility gate (native order == TS tree-Set iteration order), unblocking posterior-predictive
/// (which parses each posterior sample natively and must feed simulate the SAME branch order as TS).
#[wasm_bindgen]
pub fn engine_newick_ordered_edges(newick: &str) -> String {
    let p = crate::io::newick::parse_newick(newick);
    let pairs: Vec<[crate::tree::Node; 2]> =
        p.ordered_edges.iter().map(|&bk| { let (lo, hi) = crate::tree::parse_branch(bk); [lo, hi] }).collect();
    serde_json::to_string(&pairs).unwrap_or_default()
}

/// §A2 INC-3 diagnostic VALUE export: the branch-site-ω moving-alignment born-only column repair's
/// Hastings correction + repaired z-patch on a GIVEN (old,new) history pair — the direct value gate vs
/// TS `branchSiteColumnChangingRepair` (the live chain gate is blocked by the TS gapped-codon rewind
/// crash).  Returns `{"log_hr": <f64>, "z_patch": [[coordKey, "class"], ...]}` (or `{"err":...}`).
#[wasm_bindgen]
pub fn engine_branch_site_repair_probe(
    old_json: &str, new_json: &str, bs_wire_json: &str, base_q: &[f64], base_pi: &[f64], seed: u32,
) -> String {
    let old = match serde_json::from_str::<crate::engine::HistoryData>(old_json) {
        Ok(d) => d,
        Err(_) => return "{\"err\":\"bad old\"}".to_string(),
    };
    let newd = match serde_json::from_str::<crate::engine::HistoryData>(new_json) {
        Ok(d) => d,
        Err(_) => return "{\"err\":\"bad new\"}".to_string(),
    };
    crate::engine::engine_branch_site_repair_probe_impl(&old, &newd, bs_wire_json, base_q, base_pi, seed)
}

/// P2 (+I) — `logSub` under the invariable-sites 2-class mixture at a FIXED `p_inv`
/// (`[Invariant(p_inv), Scaled(1/(1−p_inv), 1−p_inv)]`, the augmented-alphabet Felsenstein).  The
/// first step of the rate-mixture likelihood extension (+Γ/+I lift `build_felsenstein_params` to C
/// blocks).  Parity target: TS `computeLogSub` on the `tkf92ParamsFromState` blocky matrix with
/// `rates.invariantFraction = p_inv`.  Returns `NaN` on a malformed payload.
#[wasm_bindgen]
pub fn engine_log_sub_invariable(history_json: &str, q_row_major: &[f64], pi: &[f64], p_inv: f64, obs_offsets: &[u32], obs_flat: &[u32]) -> f64 {
    let table = crate::engine::ObsTable::supplied(obs_offsets.to_vec(), obs_flat.to_vec());
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::engine_log_sub_invariable(&d, q_row_major, pi, p_inv, &table),
        Err(_) => f64::NAN,
    }
}

/// P2 (+Γ / +I+G) — `logSub` under the discretised-Γ rate mixture (K Yang-median classes, α), optionally
/// with a +I invariant class (`p_inv>0`).  `K==1 && p_inv≤0` ⇒ single-class.  Parity target: TS
/// `computeLogSub` on the `tkf92ParamsFromState` +Γ (/+I+G) BlockyRateMatrix.  Returns `NaN` on a
/// malformed payload.
#[wasm_bindgen]
pub fn engine_log_sub_gamma(history_json: &str, q_row_major: &[f64], pi: &[f64], alpha: f64, k: usize, p_inv: f64, obs_offsets: &[u32], obs_flat: &[u32]) -> f64 {
    let table = crate::engine::ObsTable::supplied(obs_offsets.to_vec(), obs_flat.to_vec());
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::engine_log_sub_gamma(&d, q_row_major, pi, alpha, k, p_inv, &table),
        Err(_) => f64::NAN,
    }
}

/// Native I/O layer (rust-port §I5 / #71): parse a Newick string and return the parsed tree as JSON
/// `{"branches":[[lo,hi,len|null],...],"names":[...]}` (branches sorted by (lo,hi)) — for the
/// parse-parity gate vs TS `parseNewick`.  Port in `crate::io::newick::parse_newick`.
#[wasm_bindgen]
pub fn engine_parse_newick(newick: &str) -> String {
    let p = crate::io::newick::parse_newick(newick);
    let mut branches: Vec<(u32, u32, Option<f64>)> = p
        .tree
        .iter()
        .map(|&b| {
            let (lo, hi) = crate::tree::parse_branch(b);
            (lo, hi, p.branch_lengths.get(&b).copied())
        })
        .collect();
    branches.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
    let branches_json: Vec<serde_json::Value> = branches
        .iter()
        .map(|&(lo, hi, len)| {
            serde_json::json!([lo, hi, len.map(serde_json::Value::from).unwrap_or(serde_json::Value::Null)])
        })
        .collect();
    serde_json::json!({ "branches": branches_json, "names": p.node_names }).to_string()
}

/// Native I/O layer (§I5 / #71): Newick round-trip — parse `newick` then re-serialise via
/// `tree_to_newick`, rooted at the canonical (max-id) node, for the writer parity gate vs TS
/// `treeToNewick(parseNewick(nwk), maxNode)`.  Isolates the WRITER (the parser is separately gated).
#[wasm_bindgen]
pub fn engine_newick_roundtrip(newick: &str) -> String {
    let p = crate::io::newick::parse_newick(newick);
    if p.tree.is_empty() {
        return ";".to_string();
    }
    let root = crate::tree::canonical_root(&p.tree);
    crate::io::newick::tree_to_newick(&p.tree, &p.branch_lengths, &p.node_names, root)
}

/// Native I/O layer (§I5 / #71): parse a tip-date field (`parse_sampling_date`) → JSON
/// `{"value":n}` or `{"error":msg}`, for the parity gate vs TS `parseSamplingDate`.
#[wasm_bindgen]
pub fn engine_parse_sampling_date(raw: &str) -> String {
    match crate::io::decimal_year::parse_sampling_date(raw) {
        Ok(v) => serde_json::json!({ "value": v }).to_string(),
        Err(e) => serde_json::json!({ "error": e }).to_string(),
    }
}

/// Native I/O layer (§I5 / #71): decode Stockholm `#=GF`/`#=GC`/`#=GS`/`#=GR` annotations → JSON
/// `{gf,gc,gs,gr}` (each grain OMITTED when empty, matching TS's `??=`-created maps), for the parity
/// gate vs TS `decodeStockholmAnnotations`.
#[wasm_bindgen]
pub fn engine_decode_stockholm_annotations(text: &str) -> String {
    use serde_json::{Map, Value};
    let ann = crate::io::stockholm_annotations::decode_stockholm_annotations(text);
    let flat = |m: &rustc_hash::FxHashMap<String, String>| -> Value {
        let mut o = Map::new();
        for (k, v) in m {
            o.insert(k.clone(), Value::String(v.clone()));
        }
        Value::Object(o)
    };
    let nested = |m: &rustc_hash::FxHashMap<String, rustc_hash::FxHashMap<String, String>>| -> Value {
        let mut o = Map::new();
        for (k, inner) in m {
            o.insert(k.clone(), flat(inner));
        }
        Value::Object(o)
    };
    let mut obj = Map::new();
    if !ann.gf.is_empty() {
        obj.insert("gf".to_string(), flat(&ann.gf));
    }
    if !ann.gc.is_empty() {
        obj.insert("gc".to_string(), flat(&ann.gc));
    }
    if !ann.gs.is_empty() {
        obj.insert("gs".to_string(), nested(&ann.gs));
    }
    if !ann.gr.is_empty() {
        obj.insert("gr".to_string(), nested(&ann.gr));
    }
    Value::Object(obj).to_string()
}

/// DIAGNOSTIC (task #36): dump build_felsenstein_params (postorder/children/log-branch) for TS comparison.
#[wasm_bindgen]
pub fn engine_felsenstein_params_dbg(history_json: &str, root: u32, q_row_major: &[f64], pi: &[f64]) -> String {
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::engine_felsenstein_params_dbg(&d, root, q_row_major, pi),
        Err(_) => "{\"error\":\"parse\"}".to_string(),
    }
}

/// DIAGNOSTIC (Inc 19): shared Padé-13 expm — JSON n×n matrix in, JSON n×n matrix out.
/// Used by the TS cross-validation test to prove `expmPade13` (ts/timetree/expm.ts) is BIT-IDENTICAL
/// to `matexp_pade::expm_pade13` (the MASCO structured-coalescent generator exponential).
#[wasm_bindgen]
pub fn expm_pade13_json(matrix_json: &str) -> String {
    match serde_json::from_str::<Vec<Vec<f64>>>(matrix_json) {
        Ok(m) => {
            let e = crate::numerics::matexp_pade::expm_pade13(&m);
            serde_json::to_string(&e).unwrap_or_else(|_| "{\"error\":\"serialize\"}".to_string())
        }
        Err(_) => "{\"error\":\"parse\"}".to_string(),
    }
}

/// DIAGNOSTIC (task #36): node-profile peel JSON with -inf→null (serde-safe) for cell-by-cell TS parity.
#[wasm_bindgen]
pub fn engine_log_history_root_pswm_dbg(history_json: &str, root: u32, q_row_major: &[f64], pi: &[f64]) -> String {
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::engine_log_history_root_pswm_dbg(&d, root, q_row_major, pi),
        Err(_) => "{\"error\":\"parse\"}".to_string(),
    }
}

/// P2 (GTR) — the GTR generator (row-major A·A) from exchangeabilities (upper-tri i<j lex) +
/// frequencies.  Parity target: TS `buildGtrRateMatrix(exch, freq, base, normalize).getMatrix()`.
#[wasm_bindgen]
pub fn engine_build_gtr_q(exch: &[f64], freq: &[f64], normalize: bool) -> Vec<f64> {
    crate::kernels::block_gibbs::build_gtr_q(exch, freq, normalize)
}

/// P2 (GTR) — ONE `Dirichlet(alpha)` draw from a fresh MT19937(seed) — the sampler the frequency
/// block move draws through.  Parity target: TS `sampleDirichlet(alpha, mersenneTwisterRNG(seed))`.
#[wasm_bindgen]
pub fn engine_sample_dirichlet(alpha: &[f64], seed: u32) -> Vec<f64> {
    let mut rng = crate::numerics::rng::MersenneTwister::new(seed);
    crate::kernels::block_gibbs::sample_dirichlet(alpha, &mut rng)
}

/// P2 (GTR) — `n` consecutive `Gamma(shape, rate)` draws from a fresh MT19937(seed) via the UNCLAMPED
/// Marsaglia-Tsang sampler the EXCHANGEABILITY block move draws through.  Parity target: TS
/// `sampleGamma(shape, rate, mersenneTwisterRNG(seed))` (ts/substmodels/block-gibbs.ts), n times.
#[wasm_bindgen]
pub fn engine_sample_gamma_block(shape: f64, rate: f64, seed: u32, n: usize) -> Vec<f64> {
    let mut rng = crate::numerics::rng::MersenneTwister::new(seed);
    (0..n).map(|_| crate::kernels::block_gibbs::sample_gamma_block(shape, rate, &mut rng)).collect()
}

/// P2 (mixture×align debug) — the C·A augmented per-position PSWM at `root` under a +Γ/+I mixture.
/// Parity target: TS `logHistoryRootPSWM(h, root, tkf92ParamsFromState({gamma},base).sub)`.  JSON `[[f64]]`.
#[wasm_bindgen]
pub fn engine_log_history_root_pswm_mix(history_json: &str, root: u32, q_row_major: &[f64], pi: &[f64], alpha: f64, k: usize, p_inv: f64) -> String {
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => serde_json::to_string(&crate::engine::engine_log_history_root_pswm_mix(&d, root, q_row_major, pi, alpha, k, p_inv)).unwrap_or_default(),
        Err(_) => String::new(),
    }
}

/// P2 (GTR) — the engine-side Holmes-Rubin E-step from a serialized History + generator, flat
/// `[Ti(A) ‖ rootOcc(A) ‖ Nij(A·A row-major)]`.  Parity target: TS `holmesRubinEStepAuto`.  Empty on
/// a malformed payload.
#[wasm_bindgen]
pub fn engine_holmes_rubin_estep_flat(history_json: &str, q_row_major: &[f64], pi: &[f64]) -> Vec<f64> {
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::engine_holmes_rubin_estep_flat(&d, q_row_major, pi),
        Err(_) => vec![],
    }
}

/// P2 (GTR × +Γ/+I mixture) — the engine-side POOLED Holmes-Rubin E-step from a serialized History + BASE
/// generator + mixture params, flat `[Ti(A) ‖ rootOcc(A) ‖ Nij(A·A row-major)]` (length `A·(A+2)`) — the
/// mixture analogue of [`engine_holmes_rubin_estep_flat`].  TS `gtr-blockgibbs.ts foldedStats` routes the
/// MIXTURE E-step here (instead of the TS-JS `holmesRubinGtrMixtureEStep`) so the freqBlockGibbs proposal
/// is bit-identical to the engine — the TS-JS orchestration (columnEigContribs peel + pooling) differs by
/// f64 round-off (~1e-14) from the Rust one even with an identical eigenbasis (task #42 Class C).  The
/// single-class E-step already runs entirely in the WASM kernel; this closes the mixture gap.
#[wasm_bindgen]
pub fn engine_holmes_rubin_estep_gtrmix(history_json: &str, q_row_major: &[f64], pi: &[f64], alpha: f64, k: usize, p_inv: f64) -> Vec<f64> {
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::engine_holmes_rubin_estep_gtrmix_flat(&d, q_row_major, pi, alpha, k, p_inv),
        Err(_) => vec![],
    }
}

/// P2 engine (D3) — the carried-CLV attachment SCORE for pruning `(j,x)` and regrafting
/// onto edge `(l,n)`: `scoreEdge(l,n)` (β-less carried-homology substitution logSub).  The
/// Rust port of `ts/carried-clv.ts makeCarriedCLVScorer(base,j,x,params).scoreEdge(l,n)`
/// — the selection score `likelihoodWeightedAttachmentProposal` uses under
/// `--reattach-attach likelihood`.  Returns `NaN` on a malformed payload.
#[wasm_bindgen]
pub fn engine_carried_clv_score_edge(
    history_json: &str, j: u32, x: u32, l: u32, n: u32, q_row_major: &[f64], pi: &[f64],
) -> f64 {
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::engine_carried_clv_score_edge(&d, j, x, l, n, q_row_major, pi),
        Err(_) => f64::NAN,
    }
}

/// P2 engine (D3 × mixture) — the carried-CLV `scoreEdge(l,n)` under a +Γ/+I rate MIXTURE.
/// Parity target: TS `makeCarriedCLVScorer(base,j,x,params).scoreEdge(l,n)` with `params.sub` the
/// BlockyRateMatrix that `tkf92ParamsFromState` folds `rates.gammaAlpha`/`gammaK`/`invariantFraction`
/// into.  `p_inv≤0 ∧ gamma_k≤1` ⇒ trivial ⇒ byte-identical to `engine_carried_clv_score_edge`.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn engine_carried_clv_score_edge_mix(
    history_json: &str, j: u32, x: u32, l: u32, n: u32, q_row_major: &[f64], pi: &[f64],
    p_inv: f64, gamma_alpha: f64, gamma_k: usize,
) -> f64 {
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::engine_carried_clv_score_edge_mix(&d, j, x, l, n, q_row_major, pi, p_inv, gamma_alpha, gamma_k),
        Err(_) => f64::NAN,
    }
}

/// P2 engine — the INDEL half `logIndel` of a whole History (base TKF92,
/// `T_indel = 1`), the Rust port of `ts/mcmc.ts computeLogIndel`.  `lambda`/`mu`/`r`
/// are the TKF92 indel parameters.  Returns `NaN` on a malformed payload.
#[wasm_bindgen]
pub fn engine_log_indel(history_json: &str, lambda: f64, mu: f64, r: f64) -> f64 {
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::engine_log_indel(&d, lambda, mu, r),
        Err(_) => f64::NAN,
    }
}

/// Validation entry (issue #48 / PR #61): `log_gap_prob` on a flat row-major 5×5 log-transition matrix,
/// for a TS↔Rust bit-check in the underflow regime.  `logt_flat` = 25 f64 (S,M,I,D,E × S,M,I,D,E).
#[wasm_bindgen]
pub fn engine_log_gap_prob(
    logt_flat: &[f64], xs: usize, ys: usize, i_st: usize, d_st: usize, i: usize, j: usize,
) -> f64 {
    crate::engine::engine_log_gap_prob(logt_flat, xs, ys, i_st, d_st, i, j)
}

/// P2 slice 1b — run an N-iteration branch-length-slide chain ENTIRELY in the Rust
/// engine (MT19937 + the move + the full target logL + the accept), the whole chain
/// crossing the WASM boundary ONCE.  Returns the per-move `{log_hr, accepted}` trace
/// + final branch lengths as JSON (empty string on a malformed payload).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn engine_branch_slide_chain(
    history_json: &str,
    q_row_major: &[f64],
    pi: &[f64],
    lambda: f64,
    mu: f64,
    r: f64,
    seed: u32,
    n: usize,
) -> String {
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => {
            let out = crate::engine::engine_branch_slide_chain(&d, q_row_major, pi, lambda, mu, r, seed, n);
            serde_json::to_string(&out).unwrap_or_default()
        }
        Err(_) => String::new(),
    }
}

/// P2 slice 2 — a REAL multi-move chain (treeScale + branchSlide) run entirely in
/// the Rust engine, reproducing the ts runner's per-iteration rng flow (move
/// selection + move + accept).  Returns the per-move `{move_type, log_hr, accepted}`
/// trace + final branch lengths as JSON.  `w_tree_scale`/`w_branch_slide` are the
/// two move weights; `log_scale_bound` the TreeScaling bound (runner default 0.1).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn engine_move_chain(
    history_json: &str,
    q_row_major: &[f64],
    pi: &[f64],
    lambda: f64,
    mu: f64,
    r: f64,
    seed: u32,
    n: usize,
    w_tree_scale: f64,
    w_branch_slide: f64,
    log_scale_bound: f64,
    // iid Exp(rate) per-branch length prior (`--bl-prior-rate`); `<= 0` => absent.
    bl_prior_rate: f64,
    // TKF92 indel-rate resampling (`--sample-indel`): the lambda-prior rate h (`<= 0` =>
    // the whole indel move is absent) + the three per-axis selection weights (kappa/rate/r).
    indel_prior_h: f64,
    w_kappa: f64,
    w_rate: f64,
    w_r: f64,
    // alignBranch (single-branch Holmes-Bruno realign) selection weight; 0 => absent.
    w_align_branch: f64,
    // alignNode (Redelings-Suchard 3-star realign) selection weight; 0 => absent.
    w_align_node: f64,
    // alignSubtree (random-subtree realign) selection weight (0 => absent) + expansion prob.
    w_align_subtree: f64,
    subtree_expansion_prob: f64,
    // pruneGraft (non-realigning SPR) selection weight; 0 => absent.
    w_prune_graft: f64,
    // Proposal-length caps (runner's maxInternalSeqLenRatio / maxSeqLength / maxBranchLength):
    // ratio defaults to 2 in the runner; pass +Infinity for maxSeqLength/maxBranchLength to disable.
    max_internal_seq_len_ratio: f64,
    max_seq_length: f64,
    max_branch_length: f64,
    // reattachMtm (the default topology mover): selection weight; K (pendantTries, runner default 4);
    // logNormal-multiplier pendant σ (runner default 1).  0 weight => absent.
    w_reattach_mtm: f64,
    reattach_k: usize,
    pendant_sigma: f64,
    // Attachment policy for reattachMtm + pruneGraft (D3): ≤0 ⇒ uniform (config default); >0 ⇒
    // likelihood-weighted ∝exp(β·carried-logSub), β = attach_beta (the CLI default is 0.1).
    attach_beta: f64,
    // NNI (non-realigning) + NNIA (realigning) selection weights (attach:'nn'); 0 ⇒ absent.
    w_nni: f64,
    w_nnia: f64,
    // NNIA F2.10 Part-1 realignOnlyWhenNecessary (CLI default true): downgrade NNIA→NNI when the pendant
    // homology is fully cross-topology-persistent.
    realign_only_when_necessary: bool,
    // Substitution model (P2 1b/2b): the +I/+Γ rate-mixture STATE + the pInvSlide/alphaSlide move config,
    // as a JSON `SubModelWire`.  `""` ⇒ single-class Q, no param moves (byte-identical to the pre-1b engine).
    sub_model_json: &str,
    // GTR block-Gibbs (`--gtr`): the sampled generator (exch/freq) + freqBlockGibbs/exchBlockGibbs move
    // config, as a JSON `GtrModelWire`.  `""` ⇒ the generator is the fixed input q/pi (no GTR sampler).
    gtr_model_json: &str,
    // GY94 codon sampler (`--sample-gy-omega`): ω/κ + codon_freqs + omegaSlide/kappaSlide config, as a
    // JSON `Gy94ModelWire`.  `""` ⇒ no GY94 sampler.  Mutually exclusive with a non-empty gtr_model_json.
    gy94_model_json: &str,
    // §27 IUPAC observed→augmented CSR (`obsExpansionTableCSR`): a degenerate leaf symbol lights up the
    // SET of its constituent augmented states in every peel the moves run.  EMPTY ⇒ the legacy per-block
    // broadcast (canonical residues) ⇒ byte-identical to the pre-IUPAC engine.
    obs_offsets: &[u32],
    obs_flat: &[u32],
    // Mode-2 (dated time-tree) config + initial state as a JSON `Mode2Wire` (node ages, per-edge clock
    // rates, root, coalescent Ne + strict-clock M/σ + the dated-move weights).  EMPTY ⇒ Mode-1
    // (byte-identical).  Future Mode-2 increments (other tree priors, UCLN, tip-dating) EXTEND this JSON.
    mode2_json: &str,
    // Electric Monk (`--electric-monk`): true ⇒ the indel model is OFF (logIndel ≡ 0, the resident
    // IndelFactor is ConstantZero).  false ⇒ ordinary TKF92 indel (byte-identical to the pre-EM engine).
    indel_off: bool,
    // MixFrag (`--mixfrag`): the fragment mixture as JSON `{"exts":[…],"weights":[…]}`; empty ⇒ absent
    // (base TKF92 / Electric Monk).  Sets the resident IndelFactor to Override.
    mixfrag_json: &str,
    // RASER covarion (`--sample-raser`): the base generator + m rate classes + ν/α + slide config as
    // JSON `RaserModelWire`.  Empty ⇒ absent (byte-identical).  Sets the resident sub to the m·A compound.
    raser_json: &str,
    // MutSel codon (`--sample-mutsel`): fitness vector + free indices + κ + nuc_freqs + slide config as
    // JSON `MutSelModelWire`.  Empty ⇒ absent (byte-identical).  Resident q/pi derived from fitness/κ.
    mutsel_json: &str,
    // codon-site-ω FUBAR mixture (`--sample-site-omega`): grid ω-classes + κ + codon-freqs + z-map
    // (coord-key → class) + weights + Gibbs slide config as JSON `SiteOmegaWire`.  Empty ⇒ absent
    // (byte-identical).  Owns the substitution factor (per-column GY94 grid dispatch).
    site_omega_json: &str,
    // branch-ω PAML two-ratio branch model (`--branch-omega`): per-class ω's + κ + codon-freqs + foreground
    // branch set + Gamma prior + slide config as JSON `BranchOmegaWire`.  Empty ⇒ absent (byte-identical).
    // Owns the substitution factor (per-branch GY94 class dispatch).
    branch_omega_json: &str,
    // branch-site-ω (Yang-Nielsen model A, `--branch-site-omega`): the 4-class × per-branch config as JSON
    // `BranchSiteOmegaWire` (κ + codon-freqs + fg-set + ω0/ω2 + z-map + weights + Gamma priors + slide/Gibbs
    // config).  Empty ⇒ absent (byte-identical).  Owns the substitution factor.
    branch_site_omega_json: &str,
    // MutSel-sites (fixed-K MutSel-CAT, `--sample-mutsel-sites`): the per-column K-class SAMPLED-fitness-profile
    // mixture config as JSON `MutSelSitesWire` (K×20 profiles + free indices + κ + nuc-freqs + z-map + weights +
    // Dirichlet/fitness-prior + slide/Gibbs config).  Empty ⇒ absent (byte-identical).  Owns the substitution factor.
    mutsel_sites_json: &str,
    // CAT (PhyloBayes DP site-profile mixture, `--sample-cat`): the per-column growable-K DP config as JSON
    // `CatWire` (z-map + K×A profiles + α + ρ-or-empty + base_eqm + priors + Neal-Alg-8/slice/slide config).
    // Empty ⇒ absent (byte-identical).  Owns the substitution factor.
    cat_json: &str,
    // Partitions (F2.6 given-label per-column category, `--partition`): the config as JSON `PartitionWire`
    // (labels + p + rate-mass q + unlinked flag + base_q/base_pi + per-cat freqs/exch + priors/kappas/weights).
    // Empty ⇒ absent (byte-identical).  Owns the substitution factor.
    partition_json: &str,
    // C-mixture (immutable site-class PROFILE mixture, `--sample-cmixture`): the config as JSON `CMixtureWire`
    // (weights + C×A frequencies + shared exchangeabilities + normalize + priors + block-move config).  Empty ⇒
    // absent (byte-identical).  Owns the substitution factor.
    cmixture_json: &str,
    // MixDom (generalised Phylo-HMM, `--sample-mixdom`, slice 2b): the config as JSON `MixDomTermWire`
    // (kappa_main + dom_dist + per-domain {ins/del/exch/freq/ext/frag} + leaf_names [[node,name]] + the
    // resampleOrdering weight w_resample).  Empty ⇒ absent (byte-identical).  OWNS both likelihood factors;
    // the resident q/pi/λ/μ/r are the DECOUPLED base.  FIXED-TOPOLOGY v1 (align + branch-length moves).
    mixdom_json: &str,
    band_width: f64, // §X1 bandWidth (Infinity ⇒ full ⇒ byte-identical)
    minimal_realign_envelope: bool, // §X2 minimalRealignEnvelope (false ⇒ byte-identical) — LAST args
    minimal_env_flank_erode: usize,
    local_envelope: bool, // §X3 --local-envelope (false ⇒ byte-identical)
    adapt_json: &str, // §X4a --adapt-weights (empty ⇒ byte-identical)
    x5_json: &str, // §X5 SPRA/slideNode/slideNodeAlign/sliceBranch config (empty ⇒ byte-identical)
    trait_json: &str, // §A5 trait-CTMC phylogeography config (empty ⇒ byte-identical)
    site_nu_json: &str, // RASER per-site ν config (empty ⇒ byte-identical) — LAST arg
) -> String {
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => {
            let blp = if bl_prior_rate > 0.0 { Some(bl_prior_rate) } else { None };
            let indel = if indel_prior_h > 0.0 {
                Some(crate::engine::IndelMoveCfg { h: indel_prior_h, kappa_max: 1.0, w_kappa, w_rate, w_r })
            } else {
                None
            };
            let attach_likelihood = if attach_beta > 0.0 { Some(attach_beta) } else { None };
            let sub = crate::engine::parse_sub_model_json(sub_model_json);
            let gtr = crate::engine::parse_gtr_model_json(gtr_model_json);
            let gy94 = crate::engine::parse_gy94_model_json(gy94_model_json);
            let obs_table = crate::engine::ObsTable::supplied(obs_offsets.to_vec(), obs_flat.to_vec());
            let mode2 = crate::engine::parse_mode2_json(mode2_json);
            let (mixfrag, mixfrag_sample) = match crate::engine::parse_mixfrag_json(mixfrag_json) { Some((m, s)) => (Some(m), s), None => (None, None) };
            let raser = crate::engine::parse_raser_model_json(raser_json);
            let mutsel = crate::engine::parse_mutsel_model_json(mutsel_json);
            let site_omega = crate::engine::parse_site_omega_json(site_omega_json);
            let branch_omega = crate::engine::parse_branch_omega_json(branch_omega_json);
            let branch_site_omega = crate::engine::parse_branch_site_omega_json(branch_site_omega_json);
            let mutsel_sites = crate::engine::parse_mutsel_sites_json(mutsel_sites_json);
            let cat = crate::engine::parse_cat_json(cat_json);
            let partition = crate::engine::parse_partition_json(partition_json);
            let cmixture = crate::engine::parse_cmixture_json(cmixture_json);
            let mixdom_term = crate::engine::parse_mixdom_resident_json(mixdom_json);
            let site_nu = crate::engine::parse_site_nu_json(site_nu_json);
            let out = crate::engine::engine_move_chain(
                &d, q_row_major, pi, lambda, mu, r, seed, n, w_tree_scale, w_branch_slide, log_scale_bound, blp, indel, w_align_branch, w_align_node, w_align_subtree, subtree_expansion_prob, w_prune_graft, max_internal_seq_len_ratio, max_seq_length, max_branch_length, w_reattach_mtm, reattach_k, pendant_sigma, attach_likelihood, w_nni, w_nnia, realign_only_when_necessary, band_width, minimal_realign_envelope, minimal_env_flank_erode, local_envelope, adapt_json, x5_json, trait_json, sub, gtr, gy94, obs_table, mode2, indel_off, mixfrag, mixfrag_sample, raser, mutsel, site_omega, branch_omega, branch_site_omega, mutsel_sites, cat, partition, cmixture, mixdom_term, site_nu,
            );
            serde_json::to_string(&out).unwrap_or_default()
        }
        Err(_) => String::new(),
    }
}

/// §18.1 (GY94 codon matrix) — build the Goldman-Yang codon rate matrix from ω/κ/codon-freqs and
/// return it as JSON `[q_row_major:[f64;61*61], pi:[f64;61]]` for a direct bit-identity check vs the
/// TS `buildGY94RateMatrix(...).getMatrix()/getEqmProbs()`.  Empty string on a bad config (matches the
/// TS throw path).  This isolates the matrix build from the chain (the chain gate validates it too,
/// transitively, but this pins it independently).
#[wasm_bindgen]
pub fn engine_build_gy94_q(omega: f64, kappa: f64, codon_freqs: &[f64], normalize: bool) -> String {
    match crate::models::codon::build_gy94_rate_matrix(omega, kappa, codon_freqs, normalize) {
        Ok((q, pi)) => serde_json::to_string(&(q, pi)).unwrap_or_default(),
        Err(_) => String::new(),
    }
}

/// §I1-runner R5a value gate: the logL-metric `traceStopESS` (lugsail ESS + Vats-Knudson R̂ over the
/// auto-burn-in suffix) on a thinned logL series, for a direct bit-identity check vs the TS
/// `traceStopESS(logl, undefined, 'logL')`.  Returns JSON `[essLL, rHatLL, burnIn, postBurnIn]` (rHatLL
/// serializes `NaN`→`null`).  Pure f64 + IEEE sqrt ⇒ no DetMath seam.
#[wasm_bindgen]
pub fn engine_trace_stop_ess_logl(logl: &[f64]) -> String {
    let (ess_ll, r_hat_ll, burn_in, post_burn_in) = crate::analysis::trace_diag::trace_stop_ess_logl(logl);
    serde_json::to_string(&(ess_ll, r_hat_ll, burn_in, post_burn_in)).unwrap_or_else(|_| "null".to_string())
}

/// F4.4 stepping-stone — the β ladder `betaLadder(K, α)` as a JSON array (`crate::analysis::stepping_stone::beta_ladder`),
/// for a bit-identity check vs TS `betaLadder`.
#[wasm_bindgen]
pub fn stepping_stone_ladder(k: usize, alpha: f64) -> String {
    serde_json::to_string(&crate::analysis::stepping_stone::beta_ladder(k, alpha)).unwrap_or_default()
}

/// F4.4 stepping-stone — the pure estimator over per-rung UNTEMPERED logL samples
/// (`crate::analysis::stepping_stone::stepping_stone_estimator` + `_bootstrap_se`).  `per_rung_flat` is the rungs
/// concatenated; `rung_lens[k]` = rung k's sample count (Σ = per_rung_flat.len()); `betas` the ladder.
/// `boot_reps < 2` ⇒ `log_se = NaN` (skip bootstrap).  Returns JSON `{logMarginalLikelihood, logSE,
/// logIncrements}`, for a bit-identity check vs TS `steppingStoneEstimator`/`steppingStoneBootstrapSE`.
#[wasm_bindgen]
pub fn stepping_stone_estimate(per_rung_flat: &[f64], rung_lens: &[u32], betas: &[f64], boot_reps: usize, boot_seed: u32) -> String {
    let mut per_rung: Vec<Vec<f64>> = Vec::with_capacity(rung_lens.len());
    let mut off = 0usize;
    for &len in rung_lens {
        let len = len as usize;
        per_rung.push(per_rung_flat[off..off + len].to_vec());
        off += len;
    }
    let (log_ml, log_increments) = crate::analysis::stepping_stone::stepping_stone_estimator(&per_rung, betas);
    let log_se = if boot_reps >= 2 {
        crate::analysis::stepping_stone::stepping_stone_bootstrap_se(&per_rung, betas, boot_reps, boot_seed)
    } else {
        f64::NAN
    };
    serde_json::to_string(&serde_json::json!({
        "logMarginalLikelihood": log_ml,
        "logSE": log_se,
        "logIncrements": log_increments,
    })).unwrap_or_default()
}

/// §A0 Seam-1b Inc 2a value gate: the MixFrag indel score (`--mixfrag` `IndelOverride`) from a
/// serialized HistoryData + λ/μ + the fragment mixture (`exts`/`weights`), for a direct bit-identity
/// check vs the TS `mixfragIndelScore`.  UNTEMPERED (the framework applies 1/T_indel result-level).
/// `NaN` on a malformed history (the parse-fail path).
#[wasm_bindgen]
pub fn engine_mixfrag_indel_score(history_json: &str, lambda: f64, mu: f64, exts: &[f64], weights: &[f64]) -> f64 {
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::mixfrag_indel_score_from_data(&d, lambda, mu, exts, weights),
        Err(_) => f64::NAN,
    }
}

/// §A0 Seam-1b Inc 3a value gate: the RASER-global-ν substitution-override score (the --sample-raser
/// covarion/SSRV factorOverride) from a serialized HistoryData + the base generator (base_q A², base_pi
/// A) + m Γ-classes + ν + α — the per-column Felsenstein over the dense m·A compound generator, for a
/// direct bit-identity check vs the TS `raser` `subOverride`.  NaN on a malformed history.
#[wasm_bindgen]
pub fn engine_raser_logsub(history_json: &str, base_q: &[f64], base_pi: &[f64], m: usize, nu: f64, alpha: f64) -> f64 {
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::raser_logsub_from_data(&d, base_q, base_pi, m, nu, alpha),
        Err(_) => f64::NAN,
    }
}

/// CO-3 (--summed-out-msa) Inc-1 VALUE gate: `ell(full) = seqLogLik(full) + logServiceA(full,'tkf92')` for a
/// FULL-residue History (every node carries explicit residues), bit-identical to TS `ts/ancestral-target.ts`
/// `ell`.  `model` 0 = fixed-pairhmm (`makeFixedPairHMM` defaults; `pi` = the base eqm), 1 = tkf92-identity.
/// `q`/`pi` = the base TKF92 substitution generator + eqm; `lambda`/`mu`/`r` = the base indel params.
#[wasm_bindgen]
pub fn engine_summed_out_ell(history_json: &str, model: u8, q: &[f64], pi: &[f64], lambda: f64, mu: f64, r: f64) -> f64 {
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::summed_out_ell_from_data(&d, model, q, pi, lambda, mu, r),
        Err(_) => f64::NAN,
    }
}

/// CO-3 Inc-2a VALUE gate: `logAncestralSequencesProb(anc | H)` = `Σ_col[ColumnLogProb(internals-pinned) −
/// ColumnLogProb(leaves-only)]`, bit-identical to TS `ts/ancestral.ts logAncestralSequencesProb`.  `history_json`
/// = the BASE (leaves-only) history; `full_history_json` = the FULL history (leaves+internals); the engine
/// reconstructs `anc` by seq-map membership diff.  `q`/`pi` = the base substitution generator + eqm.
#[wasm_bindgen]
pub fn engine_log_ancestral_seqs_prob(history_json: &str, full_history_json: &str, q: &[f64], pi: &[f64]) -> f64 {
    match (
        serde_json::from_str::<crate::engine::HistoryData>(history_json),
        serde_json::from_str::<crate::engine::HistoryData>(full_history_json),
    ) {
        (Ok(base), Ok(full)) => crate::engine::log_ancestral_seqs_prob_from_data(&base, &full, q, pi),
        _ => f64::NAN,
    }
}

/// MutSel Inc-a value gate: the MutSel substitution-override score (the --sample-mutsel factorOverride)
/// from a serialized codon HistoryData + the length-20 AA fitness vector + κ + nucleotide freqs (ACGT),
/// for a direct bit-identity check vs the TS `mutSelPrior` `subOverride`.  NaN on a bad history/build.
#[wasm_bindgen]
pub fn engine_mutsel_logsub(history_json: &str, fitness: &[f64], kappa: f64, nuc_freqs: &[f64], normalize: bool, codon_mode: bool) -> f64 {
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::mutsel_logsub_from_data(&d, fitness, kappa, nuc_freqs, normalize, codon_mode),
        Err(_) => f64::NAN,
    }
}

/// TKF-DP cap-2 (§A1 Inc 1) VALUE gate: the cluster-aware substitution log-likelihood (== TS
/// `clusterAwareSubstitutionLogL`) for a serialized HistoryData + a C-mixture base (`cmixture_json`, a
/// `CMixtureWire`; C≥1) + the TKF-DP partition/Potts wire (`tkfdp_json`, a `TkfDpWire`).  NaN on bad input.
#[wasm_bindgen]
pub fn engine_tkfdp_sub_logl(history_json: &str, cmixture_json: &str, tkfdp_json: &str) -> f64 {
    let d = match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => d,
        Err(_) => return f64::NAN,
    };
    let cmix = match crate::engine::parse_cmixture_json(cmixture_json) {
        Some(c) => c,
        None => return f64::NAN,
    };
    let w = match serde_json::from_str::<crate::engine::TkfDpWire>(tkfdp_json) {
        Ok(w) => w,
        Err(_) => return f64::NAN,
    };
    crate::engine::tkfdp_sub_logl_from_data(&d, &cmix, &w)
}

/// TKF-DP cap-2 (§A1 Inc 1) VALUE gate: the cap-2 CRP + Potts + α_z prior (== TS
/// `columnCRPCap2Prior.logProb`) for a serialized HistoryData + the `tkfdp_json` wire.  NaN on bad input.
#[wasm_bindgen]
pub fn engine_tkfdp_log_prior(history_json: &str, tkfdp_json: &str) -> f64 {
    let d = match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => d,
        Err(_) => return f64::NAN,
    };
    let w = match serde_json::from_str::<crate::engine::TkfDpWire>(tkfdp_json) {
        Ok(w) => w,
        Err(_) => return f64::NAN,
    };
    crate::engine::tkfdp_log_prior_from_data(&d, &w)
}

/// Rate4Site (`--rate4site`) VALUE gate: the per-site posterior readout from a serialized single-class
/// HistoryData + base generator (`q` row-major, `pi`) + `(gamma_k, gamma_alpha)`.  Returns a JSON array
/// of `[mean, lo, hi]` triples, one per MSA column IN `build_msa` ORDER, for a direct bit-identity check
/// vs TS `rate4SitePosterior` (column-matched by index).  `obs_offsets`/`obs_flat` = the §27 CSR IUPAC
/// observation table (empty ⇒ canonical residues).  `"null"` on a bad history.
#[wasm_bindgen]
pub fn engine_rate4site(history_json: &str, q_row_major: &[f64], pi: &[f64], gamma_k: usize, gamma_alpha: f64, obs_offsets: &[u32], obs_flat: &[u32]) -> String {
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => {
            let table = crate::engine::ObsTable::supplied(obs_offsets.to_vec(), obs_flat.to_vec());
            let out = crate::engine::engine_rate4site(&d, q_row_major, pi, gamma_k, gamma_alpha, &table);
            let triples: Vec<[f64; 3]> = out.into_iter().map(|(m, lo, hi)| [m, lo, hi]).collect();
            serde_json::to_string(&triples).unwrap_or_else(|_| "null".to_string())
        }
        Err(_) => "null".to_string(),
    }
}

/// MutSel-sites value gate: the per-column K-class profile-mixture substitution score (`Σ_col ColumnLogProb(col
/// | Q(F^{(z_col)}))`) for a serialized codon HistoryData + the K fitness profiles (`profiles_flat` = the K×20
/// AA fitnesses row-major, `num_classes` = K) + the per-column class z (build_msa order), vs the TS
/// `mutSelSitesPrior` subOverride.  All-class-0 reduces to the global MutSel over profile 0.  NaN on a bad build.
#[wasm_bindgen]
pub fn engine_mutsel_sites_logsub(history_json: &str, profiles_flat: &[f64], num_classes: usize, kappa: f64, nuc_freqs: &[f64], normalize: bool, z_classes: &[u32]) -> f64 {
    let a = if num_classes > 0 { profiles_flat.len() / num_classes } else { 0 };
    let profiles: Vec<Vec<f64>> = (0..num_classes).map(|k| profiles_flat[k * a..(k + 1) * a].to_vec()).collect();
    let z: Vec<usize> = z_classes.iter().map(|&z| z as usize).collect();
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::mutsel_sites_logsub_from_data(&d, &profiles, kappa, nuc_freqs, normalize, &z),
        Err(_) => f64::NAN,
    }
}

/// CAT value gate: the per-column growable-K DP profile-mixture substitution score (`Σ_col ColumnLogProb(col |
/// Q^(z_col))`) for a serialized HistoryData + the K class profiles (`profiles_flat` = K×A row-major,
/// `num_classes`=K) + the base equilibrium (`base_eqm`, the class-0 fallback + the alphabet size A) + the
/// per-column class z (build_msa order) + (optional) the shared CAT-GTR exchangeabilities `rho` (empty ⇒
/// CAT-Poisson).  K=1 with profile 0 = base_eqm reduces to the base F81 computeLogSub.  NaN on a bad build.
#[wasm_bindgen]
pub fn engine_cat_logsub(history_json: &str, profiles_flat: &[f64], num_classes: usize, base_eqm: &[f64], normalize: bool, z_classes: &[u32], rho: &[f64]) -> f64 {
    let a = base_eqm.len();
    let profiles: Vec<Vec<f64>> = (0..num_classes).map(|k| profiles_flat[k * a..(k + 1) * a].to_vec()).collect();
    let z: Vec<usize> = z_classes.iter().map(|&z| z as usize).collect();
    let rho_opt = if rho.is_empty() { None } else { Some(rho) };
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::cat_logsub_from_data(&d, &profiles, base_eqm, rho_opt, normalize, &z),
        Err(_) => f64::NAN,
    }
}

/// Partitions value gate: the partitioned per-column log-sub for a serialized HistoryData + the partition
/// config as JSON `PartitionWire` (labels/p/q/unlinked/base_q/base_pi/freqs/exch/…).  linked q=p ⇒ r=1 ⇒
/// == the base single-Q computeLogSub.  NaN on a bad history or malformed config.
#[wasm_bindgen]
pub fn engine_partition_logsub(history_json: &str, partition_json: &str) -> f64 {
    match (serde_json::from_str::<crate::engine::HistoryData>(history_json), crate::engine::parse_partition_json(partition_json)) {
        (Ok(d), Some(rs)) => crate::engine::partition_logsub_from_data(&d, &rs),
        _ => f64::NAN,
    }
}

/// C-mixture value gate: the profile-mixture log-sub for a serialized HistoryData + the C-mixture config as
/// JSON `CMixtureWire` (weights/frequencies/exchangeabilities/normalize/…).  C=1 ⇒ a single GTR(ρ,π^0) ⇒ ==
/// the base computeLogSub; == TS `computeLogSub(mixtureRateMatrixFromSlots(...))` generally.  NaN on bad input.
/// MixDom value gate: the partition Forward `log P(MSA|tree,params)` for a serialized HistoryData + a
/// MixDom model JSON — vs TS `mixdomForwardLogZ` (bit-identical f64).  `""`/malformed ⇒ NaN.
#[wasm_bindgen]
pub fn engine_mixdom_forward_logz(history_json: &str, mixdom_json: &str) -> f64 {
    match (serde_json::from_str::<crate::engine::HistoryData>(history_json), crate::engine::parse_mixdom_json(mixdom_json)) {
        (Ok(d), Some(p)) => crate::engine::mixdom_forward_logz_from_data(&d, &p),
        _ => f64::NAN,
    }
}

/// MixDom ψ-ORDERED value gate: the partition Forward over the ψ-ordered column structure (not BuildMSA
/// order).  `psi_json` = `[[lo, hi, [states...]], ...]` (canonical lo→hi per branch); `leaf_names_json` =
/// `[[node, "name"], ...]`.  Vs TS `mixdomForwardLogZForOrdering` (bit-identical f64).  Bad input ⇒ NaN.
#[wasm_bindgen]
pub fn engine_mixdom_forward_logz_ordered(
    history_json: &str,
    mixdom_json: &str,
    psi_json: &str,
    leaf_names_json: &str,
) -> f64 {
    let d = match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => d,
        Err(_) => return f64::NAN,
    };
    let p = match crate::engine::parse_mixdom_json(mixdom_json) {
        Some(p) => p,
        None => return f64::NAN,
    };
    let psi_raw: Vec<(i64, i64, Vec<u8>)> = match serde_json::from_str(psi_json) {
        Ok(v) => v,
        Err(_) => return f64::NAN,
    };
    let names_raw: Vec<(i64, String)> = match serde_json::from_str(leaf_names_json) {
        Ok(v) => v,
        Err(_) => return f64::NAN,
    };
    let psi_rows: Vec<(crate::tree::Node, crate::tree::Node, Vec<u8>)> =
        psi_raw.into_iter().map(|(lo, hi, s)| (lo as crate::tree::Node, hi as crate::tree::Node, s)).collect();
    let leaf_names: Vec<(crate::tree::Node, String)> =
        names_raw.into_iter().map(|(n, name)| (n as crate::tree::Node, name)).collect();
    crate::engine::mixdom_forward_logz_ordered_from_data(&d, &p, &psi_rows, &leaf_names)
}

/// MixDom segmentation forward-backward (slice 3) over the ψ-ORDERED columns — returns JSON
/// `{gamma:[L·ndom], e_d, en_dom:[ndom], log_z}` (gamma flat, index `j*ndom+d`) vs TS
/// `mixdomSegmentPosteriors(mixdomPrecompute(mixdomColumnOrder(h,ψ), h, params))`.  Bad input ⇒ `""`.
#[wasm_bindgen]
pub fn engine_mixdom_segment_posteriors_ordered(
    history_json: &str,
    mixdom_json: &str,
    psi_json: &str,
    leaf_names_json: &str,
) -> String {
    let d = match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => d,
        Err(_) => return String::new(),
    };
    let p = match crate::engine::parse_mixdom_json(mixdom_json) {
        Some(p) => p,
        None => return String::new(),
    };
    let psi_raw: Vec<(i64, i64, Vec<u8>)> = match serde_json::from_str(psi_json) {
        Ok(v) => v,
        Err(_) => return String::new(),
    };
    let names_raw: Vec<(i64, String)> = match serde_json::from_str(leaf_names_json) {
        Ok(v) => v,
        Err(_) => return String::new(),
    };
    let psi_rows: Vec<(crate::tree::Node, crate::tree::Node, Vec<u8>)> =
        psi_raw.into_iter().map(|(lo, hi, s)| (lo as crate::tree::Node, hi as crate::tree::Node, s)).collect();
    let leaf_names: Vec<(crate::tree::Node, String)> =
        names_raw.into_iter().map(|(n, name)| (n as crate::tree::Node, name)).collect();
    let sp = crate::engine::mixdom_segment_posteriors_ordered_from_data(&d, &p, &psi_rows, &leaf_names);
    serde_json::to_string(&sp).unwrap_or_default()
}

/// Value-gate: the MixDom parameter prior (slice 4) at a resident model — vs TS `mixdomTrainTarget(...).
/// logProb({history,extra})` (= paramPrior; base.logProb is 0).  `NaN` on bad input.
#[wasm_bindgen]
pub fn engine_mixdom_param_prior(mixdom_json: &str) -> f64 {
    match crate::engine::parse_mixdom_resident_json(mixdom_json) {
        Some(md) => crate::engine::mixdom_param_prior_pub(&md),
        None => f64::NAN,
    }
}

/// MixDom training E-step (slice 3 part 2) over the ψ-ORDERED columns — returns JSON
/// `{per_domain:[{nij:[A·A], ti:[A], root_occ:[A]}], domain_mass:[ndom]}` vs TS `holmesRubinMixDomEStep`.
/// `psi_json` / `leaf_names_json` as in `engine_mixdom_forward_logz_ordered`.  Bad input ⇒ `""`.
#[wasm_bindgen]
pub fn engine_mixdom_estep_ordered(
    history_json: &str,
    mixdom_json: &str,
    psi_json: &str,
    leaf_names_json: &str,
) -> String {
    let d = match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => d,
        Err(_) => return String::new(),
    };
    let p = match crate::engine::parse_mixdom_json(mixdom_json) {
        Some(p) => p,
        None => return String::new(),
    };
    let psi_raw: Vec<(i64, i64, Vec<u8>)> = match serde_json::from_str(psi_json) {
        Ok(v) => v,
        Err(_) => return String::new(),
    };
    let names_raw: Vec<(i64, String)> = match serde_json::from_str(leaf_names_json) {
        Ok(v) => v,
        Err(_) => return String::new(),
    };
    let psi_rows: Vec<(crate::tree::Node, crate::tree::Node, Vec<u8>)> =
        psi_raw.into_iter().map(|(lo, hi, s)| (lo as crate::tree::Node, hi as crate::tree::Node, s)).collect();
    let leaf_names: Vec<(crate::tree::Node, String)> =
        names_raw.into_iter().map(|(n, name)| (n as crate::tree::Node, name)).collect();
    let (per_domain, domain_mass) = crate::engine::mixdom_estep_ordered_from_data(&d, &p, &psi_rows, &leaf_names);
    // Serialize HrResult fields (not Serialize) as {nij, ti, root_occ} per domain.
    let pd: Vec<serde_json::Value> = per_domain
        .iter()
        .map(|r| serde_json::json!({ "nij": r.nij, "ti": r.ti, "root_occ": r.root_occ }))
        .collect();
    serde_json::to_string(&serde_json::json!({ "per_domain": pd, "domain_mass": domain_mass })).unwrap_or_default()
}

#[wasm_bindgen]
pub fn engine_cmixture_logsub(history_json: &str, cmixture_json: &str) -> f64 {
    match (serde_json::from_str::<crate::engine::HistoryData>(history_json), crate::engine::parse_cmixture_json(cmixture_json)) {
        (Ok(d), Some(rs)) => crate::engine::cmixture_logsub_from_data(&d, &rs),
        _ => f64::NAN,
    }
}

/// The engine's symmetric-reversible eigensolve (`nalgebra::SymmetricEigen`) of the symmetrised reversible
/// generator `S = D^½ Q D^-½` built from `Q` (row-major `a·a`) + equilibrium `pi` — the EXACT decomposition
/// `holmes_rubin::sym_eig` uses for the Holmes-Rubin E-step.  Returns a flat `[lam (a), u (a·a, row-major
/// u[i·a+k] = the i-th component of the k-th eigenvector)]` in nalgebra's native (unsorted) order.  TS routes
/// its `symEig` through this (via `ts/wasm/symeig-wasm.ts`) so the E-step eigensolve is BIT-IDENTICAL and
/// cross-runtime DETERMINISTIC (nalgebra QL), replacing the cross-engine-nondeterministic mathjs `math.eigs`
/// — the same "WASM-everywhere" fix the reversible `exp(Q·t)` already applies to the likelihood.
#[wasm_bindgen]
pub fn engine_sym_eig_full(q: &[f64], pi: &[f64], a: usize) -> Vec<f64> {
    let (lam, u, _sq) = crate::kernels::holmes_rubin::sym_eig(q, pi, a);
    let mut out = Vec::with_capacity(a + a * a);
    out.extend_from_slice(&lam);
    out.extend_from_slice(&u);
    out
}

/// Diagnostic: the C-mixture E-step's per-class `ti` (flattened `C·A`) ++ `class_mass`, as a JSON
/// `{"ti":[...],"classMass":[...]}`, for a bit-identity check of the per-class-π Holmes–Rubin E-step
/// vs TS `holmesRubinMixtureEStep`.  `""`/malformed ⇒ `"null"`.
#[wasm_bindgen]
pub fn engine_cmixture_estep_diag(history_json: &str, cmixture_json: &str) -> String {
    match (serde_json::from_str::<crate::engine::HistoryData>(history_json), crate::engine::parse_cmixture_json(cmixture_json)) {
        (Ok(d), Some(rs)) => {
            let (ti, class_mass) = crate::engine::cmixture_estep_diag_from_data(&d, &rs);
            serde_json::json!({ "ti": ti, "classMass": class_mass }).to_string()
        }
        _ => "null".to_string(),
    }
}

/// codon-site-ω Inc-A value gate: the per-column coord keys (in build_msa order) for a serialized
/// HistoryData, for a byte-match check vs TS `buildClusterContext` (`columnCoordsKey` over `BuildMSA`).
/// `leaf_names_json` is a JSON `[[node_id, name], …]` (empty `""`/`[]` ⇒ node-id leaf order).  Returns a
/// JSON array of key strings (empty array on a malformed history).
/// codon-site-ω Inc-A value gate: the per-column ω-mixture substitution score (`Σ_col ColumnLogProb(col |
/// Q^(z_col))` over the GY94 ω-grid) for a serialized codon HistoryData, vs the TS `codonSiteOmegaPrior`
/// subOverride.  `z_classes` = the per-column grid-cell in build_msa order (u32).  NaN on a bad build.
#[wasm_bindgen]
pub fn engine_site_omega_logsub(history_json: &str, grid_omegas: &[f64], kappa: f64, codon_freqs: &[f64], normalize: bool, z_classes: &[u32]) -> f64 {
    let z: Vec<usize> = z_classes.iter().map(|&z| z as usize).collect();
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::site_omega_logsub_from_data(&d, grid_omegas, kappa, codon_freqs, normalize, &z),
        Err(_) => f64::NAN,
    }
}

/// RASER per-site ν value gate: the per-column ν-mixture log-sub (`Σ_col ColumnLogProb(col | compound
/// Q^(z_col))` over the m·A leaf-broadcast obs_table) for a serialized HistoryData + the BASE q/π + m/α +
/// ν-grid + a z-ARRAY (build_msa order), vs the TS `raserPerSitePrior` subOverride.  NaN on a bad build.
#[wasm_bindgen]
pub fn engine_site_nu_logsub(history_json: &str, base_q: &[f64], base_pi: &[f64], m: usize, alpha: f64, nu_grid: &[f64], z_classes: &[u32]) -> f64 {
    let z: Vec<usize> = z_classes.iter().map(|&z| z as usize).collect();
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::site_nu_logsub_from_data(&d, base_q, base_pi, m, alpha, nu_grid, &z),
        Err(_) => f64::NAN,
    }
}

/// branch-ω value gate: the per-branch masked ω-model log-sub (`computeLogSubBranchwise`) for a serialized
/// codon HistoryData + a hand ω vector + foreground branch set, vs the TS `branchOmegaPrior` subOverride.
/// `fg_pairs` = a flat `[lo0, hi0, lo1, hi1, …]` of the foreground BranchKey node pairs.  NaN on a bad build.
#[wasm_bindgen]
pub fn engine_branch_omega_logsub(history_json: &str, grid_omegas: &[f64], kappa: f64, codon_freqs: &[f64], normalize: bool, fg_pairs_flat: &[i32]) -> f64 {
    let fg: Vec<(crate::tree::Node, crate::tree::Node)> = fg_pairs_flat.chunks_exact(2).map(|c| (c[0] as crate::tree::Node, c[1] as crate::tree::Node)).collect();
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::branch_omega_logsub_from_data(&d, grid_omegas, kappa, codon_freqs, normalize, &fg),
        Err(_) => f64::NAN,
    }
}

/// branch-site-ω value gate: the per-column assigned-class masked log-sub vs the TS `branchSiteOmegaPrior`
/// subOverride.  `fg_pairs_flat` = flat `[lo0,hi0,…]`; `z_classes` = per-column site-class (0..3) in build_msa
/// order.  All-class-0 reduces to GY94(ω0), all-class-1 to GY94(1).  NaN on a bad build.
#[wasm_bindgen]
pub fn engine_branch_site_omega_logsub(history_json: &str, kappa: f64, codon_freqs: &[f64], normalize: bool, fg_pairs_flat: &[i32], omega0: f64, omega2: f64, z_classes: &[u32]) -> f64 {
    let fg: Vec<(crate::tree::Node, crate::tree::Node)> = fg_pairs_flat.chunks_exact(2).map(|c| (c[0] as crate::tree::Node, c[1] as crate::tree::Node)).collect();
    let z: Vec<usize> = z_classes.iter().map(|&z| z as usize).collect();
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::branch_site_omega_logsub_from_data(&d, kappa, codon_freqs, normalize, &fg, omega0, omega2, &z),
        Err(_) => f64::NAN,
    }
}

/// codon-site-ω Inc-B value gate: the ω-mixture log-sub reading a coord-key→cell z-MAP (the RESIDENT chain
/// path), for a bit-identity check that the map path == the z-array path == TS subOverride.  `z_map_json` is
/// a JSON `[[coordKey, cell], …]`; `leaf_names_json` a JSON `[[node_id, name], …]` (empty ⇒ id-order).
#[wasm_bindgen]
pub fn engine_site_omega_logsub_map(history_json: &str, grid_omegas: &[f64], kappa: f64, codon_freqs: &[f64], normalize: bool, z_map_json: &str, leaf_names_json: &str) -> f64 {
    let z_map: rustc_hash::FxHashMap<String, usize> = serde_json::from_str::<Vec<(String, usize)>>(z_map_json).map(|v| v.into_iter().collect()).unwrap_or_default();
    let leaf_names: Option<rustc_hash::FxHashMap<u32, String>> = if leaf_names_json.trim().is_empty() {
        None
    } else {
        serde_json::from_str::<Vec<(u32, String)>>(leaf_names_json).ok().map(|v| v.into_iter().collect())
    };
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::site_omega_logsub_map_from_data(&d, grid_omegas, kappa, codon_freqs, normalize, &z_map, leaf_names.as_ref()),
        Err(_) => f64::NAN,
    }
}

#[wasm_bindgen]
pub fn engine_column_coords_keys(history_json: &str, leaf_names_json: &str) -> String {
    let leaf_names: Option<rustc_hash::FxHashMap<u32, String>> = if leaf_names_json.trim().is_empty() {
        None
    } else {
        serde_json::from_str::<Vec<(u32, String)>>(leaf_names_json).ok().map(|v| v.into_iter().collect())
    };
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => serde_json::to_string(&crate::engine::column_coords_keys_from_data(&d, leaf_names.as_ref())).unwrap_or_else(|_| "[]".to_string()),
        Err(_) => "[]".to_string(),
    }
}

/// P2 (align-move groundwork) — the per-position log-profile (PSWM) at `root` for a
/// serialized History, JSON `[[f64; A]; L]` (row per `root` sequence position).  Port of
/// `ts/felsenstein.ts logHistoryRootPSWM` (the `AlignNodes`/`SplitAndAlign` emission
/// profile `seqm`/`seqx`).  Empty string on a malformed payload.
#[wasm_bindgen]
pub fn engine_log_history_root_pswm(
    history_json: &str,
    root: u32,
    q_row_major: &[f64],
    pi: &[f64],
) -> String {
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => {
            let prof = crate::engine::engine_log_history_root_pswm(&d, root, q_row_major, pi);
            serde_json::to_string(&prof).unwrap_or_default()
        }
        Err(_) => String::new(),
    }
}

/// P2 (align-move) — the `AlignNodes` SMIDE Forward + stochastic traceback atom.  Given two
/// serialized sub-histories (`hm` rooted at `m`, `hx` rooted at `x`), a new branch length
/// `ell`, the single-class reversible Q + π and the TKF92 indel params, plus an MT19937 seed,
/// samples a new m–x state path.  Returns JSON `{path:[u8], logProb, logFwdMarginal}` (empty
/// on a malformed payload).  Port of `ts/mcmc.ts AlignNodes` (CPU/WASM full-matrix tier).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn engine_align_nodes(
    hm_json: &str,
    m: u32,
    hx_json: &str,
    x: u32,
    ell: f64,
    q_row_major: &[f64],
    pi: &[f64],
    lambda: f64,
    mu: f64,
    r_frag: f64,
    seed: u32,
) -> String {
    crate::engine::engine_align_nodes(hm_json, m, hx_json, x, ell, q_row_major, pi, lambda, mu, r_frag, seed)
}

/// P2 (triad kernel) — the ELIMINATED 13×13 triad log-transition (flat row-major, length 169,
/// `−∞` preserved as -Infinity) at branch lengths (ell_y, ell_z) — vs TS `TriadElim(new TriadHMM)`.
#[wasm_bindgen]
pub fn engine_triad_elim(lambda: f64, mu: f64, r: f64, ell_y: f64, ell_z: f64) -> Vec<f64> {
    crate::engine::engine_triad_elim(lambda, mu, r, ell_y, ell_z)
}

/// P2 (triad kernel) — `triad_forward` + `triad_traceback` over a mid-symbol output (SMIDE codes
/// M=1/I=2/D=3) with an MT19937 seed.  JSON `{path:[u8], logProb}`.
#[wasm_bindgen]
pub fn engine_triad_forward_traceback(
    lambda: f64, mu: f64, r: f64, ell_y: f64, ell_z: f64, output: &[u8], seed: u32,
) -> String {
    let (path, log_prob) = crate::engine::engine_triad_forward_traceback(lambda, mu, r, ell_y, ell_z, output, seed);
    #[derive(serde::Serialize)]
    struct Out { path: Vec<u8>, #[serde(rename = "logProb")] log_prob: f64 }
    serde_json::to_string(&Out { path, log_prob }).unwrap_or_default()
}

/// P2 (triad kernel) — `triad_restore_null_state` over a reduced triad path with an MT19937 seed.
/// JSON `{path:[u8], logProb}`.
#[wasm_bindgen]
pub fn engine_triad_restore(
    lambda: f64, mu: f64, r: f64, ell_y: f64, ell_z: f64, reduced: &[u8], seed: u32,
) -> String {
    let (path, log_prob) = crate::engine::engine_triad_restore(lambda, mu, r, ell_y, ell_z, reduced, seed);
    #[derive(serde::Serialize)]
    struct Out { path: Vec<u8>, #[serde(rename = "logProb")] log_prob: f64 }
    serde_json::to_string(&Out { path, log_prob }).unwrap_or_default()
}

/// P2 (triad kernel) — `SampleMidpoint` stochastic core (split a branch's path at a new midpoint)
/// with an MT19937 seed.  JSON `{phiLm:[u8], phiMn:[u8], seqLenM, logProb}` — vs TS `SampleMidpoint`.
#[wasm_bindgen]
pub fn engine_sample_midpoint(
    lambda: f64, mu: f64, r_frag: f64, t_ln: f64, t_lm: f64, phi_ln: &[u8], seed: u32,
) -> String {
    let (phi_lm, phi_mn, seq_len_m, log_prob) = crate::engine::engine_sample_midpoint(lambda, mu, r_frag, t_ln, t_lm, phi_ln, seed);
    #[derive(serde::Serialize)]
    struct Out {
        #[serde(rename = "phiLm")]
        phi_lm: Vec<u8>,
        #[serde(rename = "phiMn")]
        phi_mn: Vec<u8>,
        #[serde(rename = "seqLenM")]
        seq_len_m: usize,
        #[serde(rename = "logProb")]
        log_prob: f64,
    }
    serde_json::to_string(&Out { phi_lm, phi_mn, seq_len_m, log_prob }).unwrap_or_default()
}

/// P2 (triad kernel) — `logSampledMidpointPathProb` reverse density (deterministic) — vs TS.
#[wasm_bindgen]
pub fn engine_log_sampled_midpoint_path_prob(
    lambda: f64, mu: f64, r_frag: f64, t_lm: f64, t_mn: f64, phi_lm: &[u8], phi_mn: &[u8],
) -> f64 {
    crate::engine::engine_log_sampled_midpoint_path_prob(lambda, mu, r_frag, t_lm, t_mn, phi_lm, phi_mn)
}

/// P2 (align-move) — `SampleSubtree` (random connected subtree) with an MT19937 seed.  JSON
/// `{subtree:[[lo,hi]], root, leaves:[...]}` — vs TS `SampleSubtree`.
#[wasm_bindgen]
pub fn engine_sample_subtree(history_json: &str, p: f64, seed: u32) -> String {
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => {
            let (pairs, root, leaves) = crate::engine::engine_sample_subtree(&d, p, seed);
            #[derive(serde::Serialize)]
            struct Out { subtree: Vec<[u32; 2]>, root: u32, leaves: Vec<u32> }
            let subtree: Vec<[u32; 2]> = pairs.iter().map(|&(a, b)| [a, b]).collect();
            serde_json::to_string(&Out { subtree, root, leaves }).unwrap_or_default()
        }
        Err(_) => String::new(),
    }
}

/// P2 (reattachMTM pendant) — the logNormal-multiplier pendant sample (fresh MT19937 `seed`) + its
/// reverse log-density, JSON `{sampled, density}`, for a bit-check vs TS.
#[wasm_bindgen]
pub fn engine_log_normal_multiplier(source: f64, sigma: f64, target: f64, seed: u32) -> String {
    crate::engine::engine_log_normal_multiplier(source, sigma, target, seed)
}

/// P2 (topology-move) — `proposeAttachmentPoint` (uniform policy) with a fresh MT19937.  JSON of
/// the AttachmentPoint `{j,x,i,k,l,n,targetBranch}`, or `"null"` for a degenerate tree.
#[wasm_bindgen]
pub fn engine_propose_attachment_point(history_json: &str, seed: u32) -> String {
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::engine_propose_attachment_point(&d, seed),
        Err(_) => "null".to_string(),
    }
}

/// P2 (topology-move) — `pruneGraftForward` (non-realigning SPR) for a supplied attachment
/// `(i,j,x,l,n)` + offsets `(l_lm,l_mx)`, fresh MT19937 `seed`.  JSON breakdown (log-fields +
/// h′ branch set + canonical pairwise) for a bit-check vs TS.
// history_json = serialized engine::HistoryData; q_row_major + pi = the rate matrix.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn engine_prune_graft_forward(
    history_json: &str, i: u32, j: u32, x: u32, l: u32, n: u32, l_lm: f64, l_mx: f64,
    q_row_major: &[f64], pi: &[f64], lambda: f64, mu: f64, r_frag: f64, seed: u32,
) -> String {
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::engine_prune_graft_forward(
            &d, i, j, x, l, n, l_lm, l_mx, q_row_major, pi, lambda, mu, r_frag, seed,
        ),
        Err(_) => String::new(),
    }
}

/// P2 (topology-move) — `pruneGraftAlignForward` (REALIGNING SPR) for a supplied attachment
/// `(i,j,x,l,n)` + offsets, fresh MT19937.  JSON breakdown (incl. w_z align/lift fields) for a
/// bit-check vs TS.
// history_json = serialized engine::HistoryData; q_row_major + pi = the rate matrix.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn engine_prune_graft_align_forward(
    history_json: &str, i: u32, j: u32, x: u32, l: u32, n: u32, l_lm: f64, l_mx: f64,
    q_row_major: &[f64], pi: &[f64], lambda: f64, mu: f64, r_frag: f64, seed: u32,
) -> String {
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::engine_prune_graft_align_forward(
            &d, i, j, x, l, n, l_lm, l_mx, q_row_major, pi, lambda, mu, r_frag, seed,
        ),
        Err(_) => String::new(),
    }
}

/// P2 (align-move) — `SamplePaths` over the whole tree (canonical order), MT19937 seed.
/// Re-samples each branch's fixed-alignment I/D interleaving.  JSON `{paths:[{lo,hi,path}], logProb}`.
#[wasm_bindgen]
pub fn engine_sample_paths(history_json: &str, root: u32, lambda: f64, mu: f64, r_frag: f64, seed: u32) -> String {
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::engine_sample_paths(&d, root, lambda, mu, r_frag, seed),
        Err(_) => String::new(),
    }
}

/// P2 (align-move) — `logSampledPathsProb` reverse density for a given path set (JSON
/// `[{lo,hi,path}]`).  Returns the total log-density (NaN on a malformed payload).
#[wasm_bindgen]
pub fn engine_log_sampled_paths_prob(history_json: &str, root: u32, paths_json: &str, lambda: f64, mu: f64, r_frag: f64) -> f64 {
    match serde_json::from_str::<crate::engine::HistoryData>(history_json) {
        Ok(d) => crate::engine::engine_log_sampled_paths_prob(&d, root, paths_json, lambda, mu, r_frag),
        Err(_) => f64::NAN,
    }
}

/// P2 (align-move) — the `logAlignNodesProb` reverse-density scorer (pairs bit-for-bit with
/// `engine_align_nodes`; the DB firewall).  Scores a given m–x path (`phi_mx`, SMIDE codes)
/// under the same profiles + Forward.  Returns the log-density (NaN on a malformed payload).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn engine_log_align_nodes_prob(
    hm_json: &str,
    m: u32,
    hx_json: &str,
    x: u32,
    ell: f64,
    phi_mx: &[u8],
    q_row_major: &[f64],
    pi: &[f64],
    lambda: f64,
    mu: f64,
    r_frag: f64,
) -> f64 {
    crate::engine::engine_log_align_nodes_prob(hm_json, m, hx_json, x, ell, phi_mx, q_row_major, pi, lambda, mu, r_frag)
}

/// P2 handle — a RESIDENT engine (History + RNG + model params + current logL) kept in
/// Rust across calls, so TS drives the chain move-by-move without ever re-serializing
/// the History (the plan's `move(handle, rng)` API).  Construct with
/// [`engine_handle_new`].  Wraps [`crate::engine::EngineState`], so it is
/// trajectory-identical to `engine_move_chain`.
#[wasm_bindgen]
pub struct EngineHandle {
    state: crate::engine::EngineState,
}

#[wasm_bindgen]
impl EngineHandle {
    /// The current resident state's target log-likelihood (updated on accept).
    pub fn current_log_target(&self) -> f64 {
        self.state.current_log_target()
    }

    /// Advance the resident chain by ONE move (one boundary crossing).  Returns
    /// `[move_type, log_hr, accepted (0/1)]` (move_type: 0=treeScale, 1=branchSlide,
    /// 2=indelKappaSlide, 3=indelRateScale, 4=indelRSlide).
    pub fn step(&mut self) -> Vec<f64> {
        let (mt, hr, acc) = self.state.step();
        vec![mt as f64, hr, if acc { 1.0 } else { 0.0 }]
    }

    /// The resident branch lengths, sorted by branch key, as JSON `[[lo, hi, len], …]`.
    pub fn branch_lengths_json(&self) -> String {
        serde_json::to_string(&self.state.branch_lengths_sorted()).unwrap_or_default()
    }

    /// The resident TKF92 indel params `[λ, μ, r]` (mutated by the indel-rate slides).
    pub fn indel_rates(&self) -> Vec<f64> {
        self.state.current_indel_rates().to_vec()
    }
}

/// Construct a resident [`EngineHandle`] from a serialized History + the single-class
/// reversible rate matrix + TKF92 indel params + seed + move weights.  Returns
/// `undefined` (JS) on a malformed payload.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn engine_handle_new(
    history_json: &str,
    q_row_major: &[f64],
    pi: &[f64],
    lambda: f64,
    mu: f64,
    r: f64,
    seed: u32,
    log_scale_bound: f64,
    w_tree_scale: f64,
    w_branch_slide: f64,
    // iid Exp(rate) per-branch length prior (`--bl-prior-rate`); `<= 0` => absent.
    bl_prior_rate: f64,
    // TKF92 indel-rate resampling (`--sample-indel`): lambda-prior rate h (`<= 0` => absent)
    // + the three per-axis selection weights.
    indel_prior_h: f64,
    w_kappa: f64,
    w_rate: f64,
    w_r: f64,
    // alignBranch (single-branch Holmes-Bruno realign) selection weight; 0 => absent.
    w_align_branch: f64,
    // alignNode (Redelings-Suchard 3-star realign) selection weight; 0 => absent.
    w_align_node: f64,
    // alignSubtree (random-subtree realign) selection weight (0 => absent) + expansion prob.
    w_align_subtree: f64,
    subtree_expansion_prob: f64,
    // pruneGraft (non-realigning SPR) selection weight; 0 => absent.
    w_prune_graft: f64,
    // Proposal-length caps (runner's maxInternalSeqLenRatio / maxSeqLength / maxBranchLength):
    // ratio defaults to 2 in the runner; pass +Infinity for maxSeqLength/maxBranchLength to disable.
    max_internal_seq_len_ratio: f64,
    max_seq_length: f64,
    max_branch_length: f64,
    // reattachMtm: selection weight; K (pendantTries, default 4); logNormal pendant σ (default 1).
    w_reattach_mtm: f64,
    reattach_k: usize,
    pendant_sigma: f64,
    // Attachment policy for reattachMtm + pruneGraft (D3): ≤0 ⇒ uniform; >0 ⇒ likelihood β=attach_beta.
    attach_beta: f64,
    // NNI + NNIA (attach:'nn') selection weights; 0 ⇒ absent.
    w_nni: f64,
    w_nnia: f64,
    // NNIA F2.10 Part-1 realignOnlyWhenNecessary (CLI default true).
    realign_only_when_necessary: bool,
    // Substitution model (P2 1b/2b): +I/+Γ rate-mixture STATE + pInvSlide/alphaSlide move config, as a
    // JSON `SubModelWire`.  `""` ⇒ single-class Q, no param moves (byte-identical to the pre-1b engine).
    sub_model_json: &str,
    // GTR block-Gibbs (`--gtr`): sampled generator + freqBlockGibbs/exchBlockGibbs config, JSON
    // `GtrModelWire`.  `""` ⇒ the generator is the fixed input q/pi (no GTR sampler).
    gtr_model_json: &str,
    // GY94 codon sampler (`--sample-gy-omega`): ω/κ + codon_freqs + omegaSlide/kappaSlide config, as a
    // JSON `Gy94ModelWire`.  `""` ⇒ no GY94 sampler.  Mutually exclusive with a non-empty gtr_model_json.
    gy94_model_json: &str,
    // §27 IUPAC observed→augmented CSR (`obsExpansionTableCSR`); EMPTY ⇒ legacy per-block broadcast.
    obs_offsets: &[u32],
    obs_flat: &[u32],
    // Mode-2 (dated time-tree) config + initial state as a JSON `Mode2Wire`; EMPTY ⇒ Mode-1.
    mode2_json: &str,
    // Electric Monk (`--electric-monk`): true ⇒ indel model OFF (resident IndelFactor = ConstantZero).
    indel_off: bool,
    // MixFrag (`--mixfrag`): the fragment mixture as JSON `{"exts":[…],"weights":[…]}`; empty ⇒ absent.
    mixfrag_json: &str,
    // RASER covarion (`--sample-raser`): base + m + ν/α + slides as JSON `RaserModelWire`; empty ⇒ absent.
    raser_json: &str,
    // MutSel codon (`--sample-mutsel`): fitness + free indices + κ + nuc_freqs + slides as JSON `MutSelModelWire`; empty ⇒ absent.
    mutsel_json: &str,
    // codon-site-ω FUBAR (`--sample-site-omega`): grid + κ + codon-freqs + z-map + weights + Gibbs config as JSON `SiteOmegaWire`; empty ⇒ absent.
    site_omega_json: &str,
    // branch-ω (`--branch-omega`): per-class ω's + κ + codon-freqs + fg-set + Gamma prior + slide config as JSON `BranchOmegaWire`; empty ⇒ absent.
    branch_omega_json: &str,
    // branch-site-ω (`--branch-site-omega`): the 4-class × per-branch config as JSON `BranchSiteOmegaWire`; empty ⇒ absent.
    branch_site_omega_json: &str,
    // MutSel-sites (`--sample-mutsel-sites`): the per-column K-class profile mixture config as JSON `MutSelSitesWire`; empty ⇒ absent.
    mutsel_sites_json: &str,
    // CAT (`--sample-cat`): the per-column growable-K DP site-profile mixture config as JSON `CatWire`; empty ⇒ absent.
    cat_json: &str,
    // Partitions (`--partition`): the given-label per-column category config as JSON `PartitionWire`; empty ⇒ absent.
    partition_json: &str,
    // C-mixture (`--sample-cmixture`): the profile-mixture config as JSON `CMixtureWire`; empty ⇒ absent.
    cmixture_json: &str,
    // MixDom (`--sample-mixdom`, slice 2b): the `MixDomTermWire` config (domains + leaf_names + w_resample); empty ⇒ absent.
    mixdom_json: &str,
    band_width: f64, // §X1 bandWidth (Infinity ⇒ full ⇒ byte-identical)
    minimal_realign_envelope: bool, // §X2 minimalRealignEnvelope (false ⇒ byte-identical) — LAST args
    minimal_env_flank_erode: usize,
    local_envelope: bool, // §X3 --local-envelope (false ⇒ byte-identical)
    adapt_json: &str, // §X4a --adapt-weights (empty ⇒ byte-identical)
    x5_json: &str, // §X5 SPRA/slideNode/slideNodeAlign/sliceBranch config (empty ⇒ byte-identical)
    trait_json: &str, // §A5 trait-CTMC phylogeography config (empty ⇒ byte-identical)
    site_nu_json: &str, // RASER per-site ν config (empty ⇒ byte-identical) — LAST arg
) -> Option<EngineHandle> {
    let blp = if bl_prior_rate > 0.0 { Some(bl_prior_rate) } else { None };
    let indel = if indel_prior_h > 0.0 {
        Some(crate::engine::IndelMoveCfg { h: indel_prior_h, kappa_max: 1.0, w_kappa, w_rate, w_r })
    } else {
        None
    };
    let attach_likelihood = if attach_beta > 0.0 { Some(attach_beta) } else { None };
    let sub = crate::engine::parse_sub_model_json(sub_model_json);
    let gtr = crate::engine::parse_gtr_model_json(gtr_model_json);
    let gy94 = crate::engine::parse_gy94_model_json(gy94_model_json);
    let obs_table = crate::engine::ObsTable::supplied(obs_offsets.to_vec(), obs_flat.to_vec());
    let mode2 = crate::engine::parse_mode2_json(mode2_json);
    let (mixfrag, mixfrag_sample) = match crate::engine::parse_mixfrag_json(mixfrag_json) { Some((m, s)) => (Some(m), s), None => (None, None) };
    let raser = crate::engine::parse_raser_model_json(raser_json);
    let mutsel = crate::engine::parse_mutsel_model_json(mutsel_json);
    let site_omega = crate::engine::parse_site_omega_json(site_omega_json);
    let branch_omega = crate::engine::parse_branch_omega_json(branch_omega_json);
    let branch_site_omega = crate::engine::parse_branch_site_omega_json(branch_site_omega_json);
    let mutsel_sites = crate::engine::parse_mutsel_sites_json(mutsel_sites_json);
    let cat = crate::engine::parse_cat_json(cat_json);
    let partition = crate::engine::parse_partition_json(partition_json);
    let cmixture = crate::engine::parse_cmixture_json(cmixture_json);
    let mixdom_term = crate::engine::parse_mixdom_resident_json(mixdom_json);
    let site_nu = crate::engine::parse_site_nu_json(site_nu_json);
    serde_json::from_str::<crate::engine::HistoryData>(history_json)
        .ok()
        .map(|d| EngineHandle {
            state: crate::engine::EngineState::new(
                &d, q_row_major, pi, lambda, mu, r, seed, log_scale_bound, w_tree_scale, w_branch_slide, blp, indel, w_align_branch, w_align_node, w_align_subtree, subtree_expansion_prob, w_prune_graft, max_internal_seq_len_ratio, max_seq_length, max_branch_length, w_reattach_mtm, reattach_k, pendant_sigma, attach_likelihood, w_nni, w_nnia, realign_only_when_necessary, band_width, minimal_realign_envelope, minimal_env_flank_erode, local_envelope, adapt_json, x5_json, trait_json, sub, gtr, gy94, obs_table, mode2, indel_off, mixfrag, mixfrag_sample, raser, mutsel, site_omega, branch_omega, branch_site_omega, mutsel_sites, cat, partition, cmixture, mixdom_term, site_nu,
                // ★ The wasm handle has no resume channel ⇒ the construction draw runs, exactly as before.
                None,
            ),
        })
}

// ============================================================================
// FSA initial-alignment pipeline — WASM bindings
// ============================================================================
//
// The TS shim is in `ts/wasm/fsa-wasm.ts` (TS↔WASM-↔TS-fallback dispatcher).
// Marshalling convention for the FSA bindings:
//
// - 2D `f64` matrices cross the boundary row-major (length = nrows * ncols).
// - 5×5 transition-count matrices are flat length-25 row-major (state order
//   S, M, I, D, E).
// - Sequence/column lists cross as parallel `Uint32Array` flat buffer +
//   `Uint32Array` of CSR-style offsets (one entry per sequence/column + a
//   sentinel at `length` for the total).
// - Sparse match posteriors are returned as 3 parallel arrays: `Uint32Array`
//   of i-positions, `Uint32Array` of j-positions, `Float64Array` of probs.
// - Tree topologies are returned as 2 parallel arrays: `Uint32Array` of
//   branch endpoints (length = 2 * n_branches, [lo0,hi0,lo1,hi1,…]) +
//   `Float64Array` of branch lengths (length = n_branches).
//
// Memory budget: the FSA hot path does FB → NR → FB.  The temporary
// scratch is allocated on the Rust heap; we don't expose stateful structs
// since the pipeline is one-shot per call.

fn unpack_2d_row_major(buf: &[f64], nrows: usize, ncols: usize) -> Option<Vec<Vec<f64>>> {
    if buf.len() != nrows * ncols { return None; }
    Some((0..nrows).map(|i| buf[i * ncols..(i + 1) * ncols].to_vec()).collect())
}

/// Result of `fsa_pair_posteriors_wasm` — opaque WASM struct.  TS callers
/// read scalars via getters and the sparse match posterior via the three
/// `match_post_*` accessors (which return `Float64Array` / `Uint32Array`).
#[wasm_bindgen]
pub struct FsaPairPosteriorsResultWasm {
    tau_star: f64,
    log_z: f64,
    log_z_init: f64,
    is: Vec<u32>,
    js: Vec<u32>,
    ps: Vec<f64>,
}

#[wasm_bindgen]
impl FsaPairPosteriorsResultWasm {
    pub fn tau_star(&self) -> f64 { self.tau_star }
    pub fn log_z(&self) -> f64 { self.log_z }
    pub fn log_z_init(&self) -> f64 { self.log_z_init }
    /// Sorted-ascending i-indices of the sparse posterior entries (1-indexed
    /// residue position in X).
    pub fn match_post_is(&self) -> Vec<u32> { self.is.clone() }
    pub fn match_post_js(&self) -> Vec<u32> { self.js.clone() }
    pub fn match_post_ps(&self) -> Vec<f64> { self.ps.clone() }
    pub fn n_match_post(&self) -> u32 { self.is.len() as u32 }
}

/// FSA pair posteriors: FB → NR on log(τ) → FB.
///
/// Inputs:
/// - `x`, `y`: alphabet-indexed sequences (length `lx`, `ly`).
/// - `lambda`, `mu`, `r`: TKF92 parameters.
/// - `qsub_flat`: row-major A×A rate matrix.
/// - `pi`: equilibrium distribution of length `a_size`.
/// - `tau_init`, `threshold`, `n_newton_iters`: FSA controls.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn fsa_pair_posteriors_wasm(
    x: &[u32],
    y: &[u32],
    lambda: f64,
    mu: f64,
    r: f64,
    qsub_flat: &[f64],
    pi: &[f64],
    a_size: usize,
    tau_init: f64,
    threshold: f64,
    n_newton_iters: usize,
    top_k_factor: f64,
) -> Option<FsaPairPosteriorsResultWasm> {
    let qsub = unpack_2d_row_major(qsub_flat, a_size, a_size)?;
    if pi.len() != a_size { return None; }
    // top_k_factor <= 0 means "unset" (fixed-threshold sparsification).
    let top_k_factor_opt = if top_k_factor > 0.0 { Some(top_k_factor) } else { None };
    let res = pair_posteriors(
        x, y, lambda, mu, r, &qsub, pi, tau_init, threshold, n_newton_iters, top_k_factor_opt,
    );
    // Sort sparse posterior by (i, j) for deterministic output.
    let mut entries: Vec<(u32, u32, f64)> = res.match_post.iter()
        .map(|(&(i, j), &p)| (i as u32, j as u32, p))
        .collect();
    entries.sort_by_key(|&(i, j, _)| (i, j));
    let is: Vec<u32> = entries.iter().map(|&(i, _, _)| i).collect();
    let js: Vec<u32> = entries.iter().map(|&(_, j, _)| j).collect();
    let ps: Vec<f64> = entries.iter().map(|&(_, _, p)| p).collect();
    Some(FsaPairPosteriorsResultWasm {
        tau_star: res.tau_star,
        log_z: res.log_z,
        log_z_init: res.log_z_init,
        is, js, ps,
    })
}

/// One Forward-Backward pass at given τ — used by callers that already have
/// a τ they want to score under.  Returns logZ as a scalar.  N + W matrices
/// would require an additional struct (deferred).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn fsa_pair_fb_logz_wasm(
    x: &[u32],
    y: &[u32],
    lambda: f64,
    mu: f64,
    r: f64,
    tau: f64,
    qsub_flat: &[f64],
    pi: &[f64],
    a_size: usize,
    threshold: f64,
) -> f64 {
    let qsub = match unpack_2d_row_major(qsub_flat, a_size, a_size) {
        Some(q) => q,
        None => return f64::NAN,
    };
    if pi.len() != a_size { return f64::NAN; }
    let params = build_pair_hmm_params(lambda, mu, r, tau, &qsub, pi);
    forward_backward(x, y, &params, threshold, None).log_z
}

/// Full Forward-Backward result for the linear-space FB WASM binding.
/// Returns logZ, the 5×5 transition counts (row-major), the A×A match
/// counts (row-major), and three parallel arrays for the sparse residue
/// posteriors.
#[wasm_bindgen]
pub struct FsaPairFbResultWasm {
    log_z: f64,
    n_flat: Vec<f64>,   // 25 entries: row-major 5×5
    w_flat: Vec<f64>,   // a_size² entries: row-major A×A
    is: Vec<u32>,
    js: Vec<u32>,
    ps: Vec<f64>,
}

#[wasm_bindgen]
impl FsaPairFbResultWasm {
    pub fn log_z(&self) -> f64 { self.log_z }
    /// Row-major 5×5 transition counts.  Length always 25.
    pub fn n_flat(&self) -> Vec<f64> { self.n_flat.clone() }
    /// Row-major A×A match counts.  Length `a_size²`.
    pub fn w_flat(&self) -> Vec<f64> { self.w_flat.clone() }
    /// 1-indexed i-positions of sparse residue posteriors (sorted ascending).
    pub fn match_post_is(&self) -> Vec<u32> { self.is.clone() }
    pub fn match_post_js(&self) -> Vec<u32> { self.js.clone() }
    pub fn match_post_ps(&self) -> Vec<f64> { self.ps.clone() }
    pub fn n_match_post(&self) -> u32 { self.is.len() as u32 }
}

/// Linear-space Forward-Backward (Meyer & Miklós 2005).  Same outputs as a
/// dense FB at f64 precision, peak memory O((Ly+1)·5·log Lx) instead of
/// O(Lx·Ly·5).  Returns `None` on argument-shape errors.
///
/// `budget_cells = 0` means "library default" (`max(256, 8·(Ly+1))`); use
/// `u32::MAX` to force a single base case (equivalent to dense FB).
/// `no_transpose = true` skips the Ly > Lx orientation transposition (set
/// only when Q is non-reversible).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn fsa_pair_fb_linear_space_wasm(
    x: &[u32],
    y: &[u32],
    lambda: f64,
    mu: f64,
    r: f64,
    tau: f64,
    qsub_flat: &[f64],
    pi: &[f64],
    a_size: usize,
    threshold: f64,
    budget_cells: u32,
    no_transpose: bool,
) -> Option<FsaPairFbResultWasm> {
    let qsub = unpack_2d_row_major(qsub_flat, a_size, a_size)?;
    if pi.len() != a_size { return None; }
    let params = build_pair_hmm_params(lambda, mu, r, tau, &qsub, pi);
    let opts = ForwardBackwardLinearSpaceOpts {
        budget_cells: if budget_cells == 0 { None } else { Some(budget_cells as usize) },
        no_transpose,
    };
    let res = forward_backward_linear_space(x, y, &params, threshold, opts);

    // Flatten N (5×5) row-major.
    let mut n_flat: Vec<f64> = Vec::with_capacity(25);
    for s in 0..5 { for t in 0..5 { n_flat.push(res.n[s][t]); } }
    // Flatten W (a×a) row-major.
    let mut w_flat: Vec<f64> = Vec::with_capacity(a_size * a_size);
    for a in 0..a_size { for b in 0..a_size { w_flat.push(res.w[a][b]); } }
    // Sort sparse posteriors by (i, j) for deterministic output.
    let mut entries: Vec<(u32, u32, f64)> = res.match_post.iter()
        .map(|(&(i, j), &p)| (i as u32, j as u32, p))
        .collect();
    entries.sort_by_key(|&(i, j, _)| (i, j));
    let is: Vec<u32> = entries.iter().map(|&(i, _, _)| i).collect();
    let js: Vec<u32> = entries.iter().map(|&(_, j, _)| j).collect();
    let ps: Vec<f64> = entries.iter().map(|&(_, _, p)| p).collect();

    Some(FsaPairFbResultWasm { log_z: res.log_z, n_flat, w_flat, is, js, ps })
}

/// Pairwise Viterbi result for the WASM bindings.  `kinds` is the per-column
/// alignment kind: 1 = match (X~Y), 2 = insert (Y), 3 = delete (X).
#[wasm_bindgen]
pub struct FsaPairViterbiResultWasm {
    log_joint: f64,
    kinds: Vec<u8>,
}

#[wasm_bindgen]
impl FsaPairViterbiResultWasm {
    pub fn log_joint(&self) -> f64 { self.log_joint }
    /// Per-column kinds (1 = M, 2 = I, 3 = D), in alignment (left-to-right) order.
    pub fn kinds(&self) -> Vec<u8> { self.kinds.clone() }
    pub fn n_cols(&self) -> u32 { self.kinds.len() as u32 }
}

/// Reconstruct a `PairHMMParams` from the pre-built (χ, P, π) the caller
/// already computed in TS — no τ re-derivation, so the alignment is a pure
/// function of the supplied tableaux (exact TS↔WASM parity).  `None` on shape
/// errors.
fn viterbi_params_from_flat(chi_flat: &[f64], p_flat: &[f64], pi: &[f64], a_size: usize) -> Option<PairHMMParams> {
    if chi_flat.len() != 25 || pi.len() != a_size || p_flat.len() != a_size * a_size { return None; }
    let mut chi = [[0.0f64; 5]; 5];
    for s in 0..5 { for t in 0..5 { chi[s][t] = chi_flat[s * 5 + t]; } }
    let p = nalgebra::DMatrix::from_row_slice(a_size, a_size, p_flat);
    Some(PairHMMParams { chi, p, pi: pi.to_vec() })
}

/// Full-matrix pairwise Viterbi from pre-built (χ, P, π).  `chi_flat` is the
/// 5×5 row-major TKF92 transition matrix; `p_flat` the A×A row-major
/// substitution matrix P(τ); `pi` the equilibrium vector.  Returns the
/// most-probable alignment.  `None` on argument-shape errors.
#[wasm_bindgen]
pub fn fsa_pair_viterbi_wasm(
    x: &[u32],
    y: &[u32],
    chi_flat: &[f64],
    p_flat: &[f64],
    pi: &[f64],
    a_size: usize,
) -> Option<FsaPairViterbiResultWasm> {
    let params = viterbi_params_from_flat(chi_flat, p_flat, pi, a_size)?;
    let res = pair_viterbi(x, y, &params);
    Some(FsaPairViterbiResultWasm { log_joint: res.log_joint, kinds: res.kinds })
}

/// Linear-space (Hirschberg) pairwise Viterbi from pre-built (χ, P, π).  Same
/// alignment as `fsa_pair_viterbi_wasm` in O((Ly+1)·log Lx) working memory.
/// `budget_cells = 0` ⇒ library default `max(256, 8·(Ly+1))`; `u32::MAX` ⇒
/// single base case (dense).  `None` on argument-shape errors.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn fsa_pair_viterbi_linear_space_wasm(
    x: &[u32],
    y: &[u32],
    chi_flat: &[f64],
    p_flat: &[f64],
    pi: &[f64],
    a_size: usize,
    budget_cells: u32,
) -> Option<FsaPairViterbiResultWasm> {
    let params = viterbi_params_from_flat(chi_flat, p_flat, pi, a_size)?;
    let budget = if budget_cells == 0 { 0 } else { budget_cells as usize };
    let res = pair_viterbi_linear_space(x, y, &params, budget);
    Some(FsaPairViterbiResultWasm { log_joint: res.log_joint, kinds: res.kinds })
}

/// Newton-Raphson on log(τ) standalone (no FB).  Caller supplies N and W.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn fsa_newton_log_tau_wasm(
    lambda: f64,
    mu: f64,
    r: f64,
    tau_init: f64,
    qsub_flat: &[f64],
    n_flat: &[f64],     // 5×5 row-major
    w_flat: &[f64],     // A×A row-major
    a_size: usize,
    n_iters: usize,
) -> f64 {
    let qsub = match unpack_2d_row_major(qsub_flat, a_size, a_size) {
        Some(q) => q,
        None => return f64::NAN,
    };
    if n_flat.len() != 25 { return f64::NAN; }
    let mut n: [[f64; 5]; 5] = [[0.0; 5]; 5];
    for i in 0..5 { for j in 0..5 { n[i][j] = n_flat[i * 5 + j]; } }
    let w = match unpack_2d_row_major(w_flat, a_size, a_size) {
        Some(w) => w,
        None => return f64::NAN,
    };
    newton_on_log_tau(lambda, mu, r, tau_init, &qsub, &n, &w, n_iters, true).tau
}

/// Distances from MSA: returns a flat `Float64Array` of length `n_seqs²`,
/// row-major (`d[i][j] = out[i * n_seqs + j]`).  Symmetric, zero diagonal.
///
/// Inputs:
/// - `sequences_flat`, `seq_offsets`: CSR-flattened input sequences.
/// - `col_assignments_flat`, `col_offsets`: CSR-flattened column assignments.
/// - `n_cols`: total number of MSA columns.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn fsa_distances_from_msa_wasm(
    sequences_flat: &[u32],
    seq_offsets: &[u32],
    col_assignments_flat: &[u32],
    col_offsets: &[u32],
    n_cols: u32,
    lambda: f64,
    mu: f64,
    r: f64,
    qsub_flat: &[f64],
    pi: &[f64],
    a_size: usize,
    tau_init: f64,
    n_newton_iters: usize,
) -> Vec<f64> {
    let n_seqs = seq_offsets.len().saturating_sub(1);
    if col_offsets.len() != seq_offsets.len() { return vec![]; }
    if n_seqs == 0 { return vec![]; }
    let qsub = match unpack_2d_row_major(qsub_flat, a_size, a_size) {
        Some(q) => q,
        None => return vec![f64::NAN; n_seqs * n_seqs],
    };
    if pi.len() != a_size { return vec![f64::NAN; n_seqs * n_seqs]; }
    let mut sequences: Vec<Vec<u32>> = Vec::with_capacity(n_seqs);
    let mut col_assignments: Vec<Vec<u32>> = Vec::with_capacity(n_seqs);
    for i in 0..n_seqs {
        let s0 = seq_offsets[i] as usize;
        let s1 = seq_offsets[i + 1] as usize;
        sequences.push(sequences_flat[s0..s1].to_vec());
        let c0 = col_offsets[i] as usize;
        let c1 = col_offsets[i + 1] as usize;
        col_assignments.push(col_assignments_flat[c0..c1].to_vec());
    }
    let res = distances_from_msa(
        &sequences, &col_assignments, n_cols,
        lambda, mu, r, &qsub, pi, tau_init, n_newton_iters,
        // Joint (indel+subst) kernel, NO sparse-overlap fallback — the warm-start wasm path applies the
        // matched-count fallback TS-side (fsa-wasm.ts); byte-identical to the pre-use_indels behavior.
        true, 0, 0.0,
    );
    let mut out = vec![0.0_f64; n_seqs * n_seqs];
    for i in 0..n_seqs {
        for j in 0..n_seqs {
            out[i * n_seqs + j] = res.d[i][j];
        }
    }
    out
}

/// Result of `fsa_bionj_wasm` — opaque WASM struct.  Branches are flattened
/// as `[lo0, hi0, lo1, hi1, …]`; branch lengths in same order.  Node names
/// are returned via `node_names_flat` (concatenated null-terminated strings)
/// and `node_name_offsets` (one entry per node + a sentinel at `length`).
#[wasm_bindgen]
pub struct FsaBionjResultWasm {
    branch_endpoints: Vec<u32>,
    branch_lengths: Vec<f64>,
    // Node names returned as a single newline-separated string the TS shim
    // splits — strings as a `Vec<String>` aren't directly supported by
    // wasm-bindgen.  Index = node id.  Missing slots are empty lines.
    node_names_joined: String,
}

#[wasm_bindgen]
impl FsaBionjResultWasm {
    pub fn branch_endpoints(&self) -> Vec<u32> { self.branch_endpoints.clone() }
    pub fn branch_lengths(&self) -> Vec<f64> { self.branch_lengths.clone() }
    pub fn node_names_joined(&self) -> String { self.node_names_joined.clone() }
    pub fn n_branches(&self) -> u32 { self.branch_lengths.len() as u32 }
}

/// BioNJ: `distances_flat` is row-major `n × n`; `taxon_names_joined` is a
/// newline-separated string of taxon labels (one per leaf, in input order).
#[wasm_bindgen]
pub fn fsa_bionj_wasm(
    distances_flat: &[f64],
    n: usize,
    taxon_names_joined: &str,
) -> Option<FsaBionjResultWasm> {
    if distances_flat.len() != n * n { return None; }
    let distances = unpack_2d_row_major(distances_flat, n, n)?;
    let taxon_names: Vec<String> = taxon_names_joined.split('\n').map(|s| s.to_string()).collect();
    if taxon_names.len() != n { return None; }
    let res = bionj(&distances, &taxon_names);
    // Branches as (lo, hi) sorted; branch lengths in same order.
    let mut pairs: Vec<(u32, u32, f64)> = res.tree.iter().map(|&b| {
        let (lo, hi) = parse_branch(b);
        let bl = *res.branch_lengths.get(&b).unwrap();
        (lo, hi, bl)
    }).collect();
    pairs.sort_by_key(|&(lo, hi, _)| (lo, hi));
    let mut branch_endpoints = Vec::with_capacity(pairs.len() * 2);
    let mut branch_lengths = Vec::with_capacity(pairs.len());
    for (lo, hi, bl) in &pairs {
        branch_endpoints.push(*lo);
        branch_endpoints.push(*hi);
        branch_lengths.push(*bl);
    }
    // Node names: by node id, ascending, joined with '\n'.  Missing ids are
    // empty.
    let max_id: u32 = res.node_names.node_to_name.keys().copied().max().unwrap_or(0);
    let mut name_lines: Vec<String> = Vec::with_capacity((max_id + 1) as usize);
    for i in 0..=max_id {
        match res.node_names.node_to_name.get(&i) {
            Some(name) => name_lines.push(name.clone()),
            None => name_lines.push(String::new()),
        }
    }
    Some(FsaBionjResultWasm {
        branch_endpoints,
        branch_lengths,
        node_names_joined: name_lines.join("\n"),
    })
}

/// Fitch parsimony: returns flat `Uint8Array` of length `n_cols * n_nodes`,
/// row-major, where `1` = present, `0` = absent at that (column, node).
///
/// `tree_endpoints_flat` is `[lo0, hi0, lo1, hi1, …]`; `leaf_presence_flat`
/// is `n_cols × n_leaves` row-major (1=present, 0=absent); `n_nodes` =
/// `max(node_id) + 1`.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn fsa_fitch_presence_wasm(
    tree_endpoints_flat: &[u32],
    leaf_nodes: &[u32],
    internal_postorder: &[u32],
    root: u32,
    leaf_presence_flat: &[u8],
    n_cols: usize,
    n_leaves: usize,
    n_nodes: usize,
) -> Vec<u8> {
    if tree_endpoints_flat.len() % 2 != 0 {
        return vec![0; n_cols * n_nodes];
    }
    if leaf_presence_flat.len() != n_cols * n_leaves {
        return vec![0; n_cols * n_nodes];
    }
    if leaf_nodes.len() != n_leaves {
        return vec![0; n_cols * n_nodes];
    }
    let mut tree = Tree::default();
    for chunk in tree_endpoints_flat.chunks(2) {
        tree.insert(make_branch_key(chunk[0], chunk[1]));
    }
    let leaf_presence: Vec<Vec<bool>> = (0..n_cols).map(|c| {
        (0..n_leaves).map(|li| leaf_presence_flat[c * n_leaves + li] != 0).collect()
    }).collect();
    let leaf_nodes_vec: Vec<u32> = leaf_nodes.to_vec();
    let internal_vec: Vec<u32> = internal_postorder.to_vec();
    let res = fitch_presence(&leaf_presence, &leaf_nodes_vec, &internal_vec, &tree, root);
    let mut out = vec![0u8; n_cols * n_nodes];
    for col in 0..n_cols {
        // res.presence is sized by max node id + 1; copy that prefix.
        let width = res.presence[col].len().min(n_nodes);
        for n_ in 0..width {
            if res.presence[col][n_] { out[col * n_nodes + n_] = 1; }
        }
    }
    out
}

/// Result of `fsa_amap_wasm` — opaque WASM struct.  Column assignments are
/// returned via the same CSR-style packing the input uses (concatenated
/// per-sequence column indices + offsets).  `n_cols` is the total number
/// of columns in the produced MSA.
#[wasm_bindgen]
pub struct FsaAmapResultWasm {
    col_assignments_flat: Vec<u32>,
    col_offsets: Vec<u32>,
    n_cols: u32,
}

#[wasm_bindgen]
impl FsaAmapResultWasm {
    pub fn col_assignments_flat(&self) -> Vec<u32> { self.col_assignments_flat.clone() }
    pub fn col_offsets(&self) -> Vec<u32> { self.col_offsets.clone() }
    pub fn n_cols(&self) -> u32 { self.n_cols }
}

/// AMAP sequence annealing.  The pair-posteriors input is in CSR form:
/// `posterior_keys_flat` is `[i0, j0, i1, j1, …]` of sequence-pair keys,
/// `posterior_lengths` is the parallel `(li, lj)` array,
/// `match_keys_offsets` gives the start index in `match_keys_flat` /
/// `match_probs_flat` for each pair (one entry per pair + a sentinel at
/// `n_pairs`), and `match_keys_flat` is `[a0, b0, a1, b1, …]` of 1-indexed
/// residue positions.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn fsa_amap_wasm(
    seq_lengths: &[u32],
    posterior_keys_flat: &[u32],    // [(i, j), ...] = pair sequence indices, lo<hi
    posterior_li_lj_flat: &[u32],   // [(li, lj), ...] = per-pair sequence lengths
    match_offsets: &[u32],          // length n_pairs + 1
    match_keys_flat: &[u32],        // [(a, b), ...] = 1-indexed pair positions
    match_probs_flat: &[f64],       // parallel array of probabilities
    gap_factor: f64,
    edge_weight_threshold: f64,
    match_prob_threshold: f64,
) -> Option<FsaAmapResultWasm> {
    let n_pairs = posterior_keys_flat.len() / 2;
    if posterior_keys_flat.len() != n_pairs * 2 { return None; }
    if posterior_li_lj_flat.len() != n_pairs * 2 { return None; }
    if match_offsets.len() != n_pairs + 1 { return None; }
    if match_keys_flat.len() != match_probs_flat.len() * 2 { return None; }
    let seq_lengths_usize: Vec<usize> = seq_lengths.iter().map(|&v| v as usize).collect();
    let mut pp: FxHashMap<(u32, u32), FsaPairPost> = FxHashMap::default();
    for p in 0..n_pairs {
        let i = posterior_keys_flat[p * 2];
        let j = posterior_keys_flat[p * 2 + 1];
        let li = posterior_li_lj_flat[p * 2] as usize;
        let lj = posterior_li_lj_flat[p * 2 + 1] as usize;
        let m0 = match_offsets[p] as usize;
        let m1 = match_offsets[p + 1] as usize;
        let mut matches: FxHashMap<(usize, usize), f64> = FxHashMap::default();
        for k in m0..m1 {
            let a = match_keys_flat[k * 2] as usize;
            let b = match_keys_flat[k * 2 + 1] as usize;
            matches.insert((a, b), match_probs_flat[k]);
        }
        pp.insert((i, j), FsaPairPost { li, lj, matches });
    }
    let res = sequence_annealing(AnnealingArgs {
        seq_lengths: &seq_lengths_usize,
        pair_posteriors: &pp,
        gap_factor,
        edge_weight_threshold,
        match_prob_threshold,
    });
    // Flatten output CSR
    let mut col_assignments_flat: Vec<u32> = Vec::new();
    let mut col_offsets: Vec<u32> = Vec::with_capacity(seq_lengths.len() + 1);
    col_offsets.push(0);
    for row in &res.col_assignments {
        col_assignments_flat.extend_from_slice(row);
        col_offsets.push(col_assignments_flat.len() as u32);
    }
    Some(FsaAmapResultWasm {
        col_assignments_flat,
        col_offsets,
        n_cols: res.n_cols,
    })
}

/// Holmes-Rubin expectation E-step (`crate::kernels::holmes_rubin`): posterior-expected
/// substitution counts / dwell times for the data-informed block-Gibbs GTR move
/// (`\secref{subparamgibbs}`).  Rust f64 port of `ts/substmodels/holmes-rubin.ts`.
///
/// Inputs (per the TS `holmesRubinEStep`; all node ids index `0..n_nodes`):
/// - `q`: `A×A` row-major rate matrix; `pi`: length-A equilibrium.
/// - `parent_of`: length `n_nodes`; `< 0` ⇒ no parent (chain root / absent id).
/// - `branch_len`: length `n_nodes`; branch `parent_of[c] → c` length.
/// - `col_offsets` (len `n_columns+1`) + `col_nodes_flat`: present nodes per column.
/// - `col_res_offsets` (len `n_columns+1`) + `col_res_nodes_flat` / `col_res_obs_flat`:
///   per-column `(leaf_node, observed_residue)` pairs; obs `< 0` or `>= A` ⇒ unobserved.
///
/// Returns a flat `Float64Array` of length `1 + A + A + A*A`:
/// `[logL, Ti(A), rootOcc(A), Nij(A*A row-major)]`.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn holmes_rubin_estep(
    q: &[f64],
    pi: &[f64],
    parent_of: &[i32],
    branch_len: &[f64],
    col_offsets: &[u32],
    col_nodes_flat: &[u32],
    col_res_offsets: &[u32],
    col_res_nodes_flat: &[u32],
    col_res_obs_flat: &[i32],
    alphabet_size: usize,
    n_nodes: usize,
    n_columns: usize,
) -> Vec<f64> {
    let r = crate::kernels::holmes_rubin::holmes_rubin_estep(
        alphabet_size,
        q,
        pi,
        n_nodes,
        parent_of,
        branch_len,
        col_offsets,
        col_nodes_flat,
        col_res_offsets,
        col_res_nodes_flat,
        col_res_obs_flat,
        n_columns,
    );
    let a = alphabet_size;
    let mut out = Vec::with_capacity(1 + a + a + a * a);
    out.push(r.log_l);
    out.extend_from_slice(&r.ti);
    out.extend_from_slice(&r.root_occ);
    out.extend_from_slice(&r.nij);
    out
}

/// MixDom generalised Phylo-HMM O(L^2) partition Forward (#239); thin wrapper over
/// [`crate::models::mixdom::mixdom_forward_log_z`].  All multi-dim inputs are flat row-major (see that fn's
/// docs for the layouts); `f_frag` is the UNIFORM per-domain fragtype count (the TS wrapper asserts
/// uniformity before calling).  Returns `log P(MSA | tree, params)` in nats.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn mixdom_forward_log_z_wasm(
    l_cols: usize,
    ndom: usize,
    nb: usize,
    f_frag: usize,
    log_u: &[f64],
    log_breal: &[f64],
    log_broot: &[f64],
    log_ext: &[f64],
    log_notext: &[f64],
    log_frag: &[f64],
    type_real: &[i32],
    type_root: &[i32],
    profile_id: &[i32],
    log_v: &[f64],
    log_kappa: f64,
    log_1m_kappa: f64,
) -> f64 {
    crate::models::mixdom::mixdom_forward_log_z(
        l_cols, ndom, nb, f_frag, log_u, log_breal, log_broot, log_ext, log_notext, log_frag,
        type_real, type_root, profile_id, log_v, log_kappa, log_1m_kappa,
    )
}

/// Dynfield moment-matching field-pruning block log-likelihood (LF-6 perf tier;
/// `\secref{tkfdp-dynfield}`); thin wrapper over [`crate::models::dynfield::dynfield_mm_kernel`].  The
/// per-(class,field) matrix exponentials `branch_p` are precomputed host-side (TS mathjs `expm`);
/// this kernel is pure arithmetic over the flat tables.  All multi-dim inputs are flat row-major (see
/// `dynfield-kernel.ts:DynfieldKernelInputs` / `crate::models::dynfield::DynfieldInputs` for layouts).
/// Returns the block `log P(block)` in nats.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn dynfield_mm_block_log_lik_wasm(
    l: usize,
    a: usize,
    m: usize,
    n_nodes: usize,
    root_node: usize,
    is_leaf: &[u8],
    residue: &[i32],
    child_offsets: &[i32],
    child_count: &[i32],
    child_ids: &[i32],
    child_edge: &[i32],
    branch_p: &[f64],
    beta: &[f64],
    pf_row: &[f64],
    rho: &[f64],
    pi_field: &[f64],
    classes: &[i32],
) -> f64 {
    // Shape guards: a malformed call returns NaN rather than panicking across the FFI boundary.
    // `n_edges` is implicit (= sum of child_count = child_edge.len()); a single-node prune (a column
    // present at exactly one node) has ZERO edges, so beta/pf_row/branch_p are legitimately empty —
    // guard on edge-count CONSISTENCY, not on non-emptiness (the old `beta.len()==0` reject NaN'd that
    // valid case, where the reference `mmMassOne(leafClv)` is finite).
    let n_edges = child_edge.len();
    if is_leaf.len() != n_nodes
        || residue.len() != n_nodes * m
        || child_offsets.len() != n_nodes
        || child_count.len() != n_nodes
        || child_ids.len() != n_edges
        || beta.len() != n_edges * l
        || pf_row.len() != n_edges * l * l
        || branch_p.len() != n_edges * m * l * a * a
        || rho.len() != l
        || classes.len() != m
        || root_node >= n_nodes
    {
        return f64::NAN;
    }
    let inp = crate::models::dynfield::DynfieldInputs {
        l,
        a,
        m,
        n_nodes,
        root_node,
        is_leaf,
        residue,
        child_offsets,
        child_count,
        child_ids,
        child_edge,
        branch_p,
        beta,
        pf_row,
        rho,
        pi_field,
        classes,
    };
    crate::models::dynfield::dynfield_mm_kernel(&inp)
}
