//! Data-informed block-Gibbs primitives for the GTR Holmes-Rubin substitution sampler
//! (`\secref{subparamgibbs}`) — bit-faithful ports of `ts/substmodels/gtr.ts` +
//! `ts/substmodels/block-gibbs.ts` + the `buildGtrRateMatrix` fold of `ts/tkf.ts`.
//!
//! ⚠ TWO distinct `sampleGamma` rng conventions live here, and the freq vs exch moves use
//! DIFFERENT ones — conflating them desyncs the rng stream:
//! - [`sample_gamma_dirichlet`] (gtr.ts, scale=1, `u1`/`shape<1` CLAMPED to `max(1e-300, rng())`)
//!   — used by [`sample_dirichlet`], which the FREQUENCY block move draws through.
//! - [`sample_gamma_block`] (block-gibbs.ts, rate param, UNCLAMPED `rng()`) — used by the
//!   EXCHANGEABILITY block move.
//! All transcendentals (`ln`/`exp`/`cos`/`sin`) are the same wasm `libm` `detmath` binds ⇒ the
//! draws are byte-identical to the TS reference under WASM.

use crate::numerics::detm::DetMath;
use crate::numerics::gamma::log_gamma;
use crate::numerics::rng::MersenneTwister;
use std::f64::consts::PI;

/// Marsaglia-Tsang `Gamma(shape, scale=1)` — port of `ts/substmodels/gtr.ts sampleGamma`
/// (the CLAMPED Box-Muller: `u1 = max(1e-300, rng())`, `shape<1` boost `u = max(1e-300, rng())`).
/// The frequency move's `sample_dirichlet` draws through this.
pub fn sample_gamma_dirichlet(shape: f64, rng: &mut MersenneTwister) -> f64 {
    if shape < 1.0 {
        let u = rng.random().max(1e-300);
        return sample_gamma_dirichlet(shape + 1.0, rng) * u.dpowf(1.0 / shape);
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let mut x;
        let mut v;
        loop {
            let u1 = rng.random().max(1e-300);
            let u2 = rng.random();
            x = (-2.0 * u1.dln()).sqrt() * (2.0 * PI * u2).dcos();
            v = 1.0 + c * x;
            if v > 0.0 {
                break;
            }
        }
        v = v * v * v;
        let u = rng.random();
        if u < 1.0 - 0.0331 * x * x * x * x {
            return d * v;
        }
        if u.dln() < 0.5 * x * x + d * (1.0 - v + v.dln()) {
            return d * v;
        }
    }
}

/// Marsaglia-Tsang `Gamma(shape, rate)` — port of `ts/substmodels/block-gibbs.ts sampleGamma`
/// (UNCLAMPED `rng()`, divides by `rate`).  The exchangeability block move draws through this.
pub fn sample_gamma_block(shape: f64, rate: f64, rng: &mut MersenneTwister) -> f64 {
    if shape < 1.0 {
        return sample_gamma_block(shape + 1.0, rate, rng) * rng.random().dpowf(1.0 / shape);
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let mut x;
        let mut v;
        loop {
            let u1 = rng.random();
            let u2 = rng.random();
            x = (-2.0 * u1.dln()).sqrt() * (2.0 * PI * u2).dcos();
            v = 1.0 + c * x;
            if v > 0.0 {
                break;
            }
        }
        v = v * v * v;
        let u = rng.random();
        if u < 1.0 - 0.0331 * x * x * x * x {
            return d * v / rate;
        }
        if u.dln() < 0.5 * x * x + d * (1.0 - v + v.dln()) {
            return d * v / rate;
        }
    }
}

/// `Dirichlet(alpha)` on the length-k simplex — port of `ts/substmodels/gtr.ts sampleDirichlet`
/// (k `sample_gamma_dirichlet(a_i)` draws / their sum).
pub fn sample_dirichlet(alpha: &[f64], rng: &mut MersenneTwister) -> Vec<f64> {
    let draws: Vec<f64> = alpha.iter().map(|&a| sample_gamma_dirichlet(a, rng)).collect();
    let s: f64 = draws.iter().sum();
    draws.iter().map(|&v| v / s).collect()
}

/// `log Dirichlet(x | alpha)` — port of `ts/substmodels/gtr.ts logDirichletDensity` (the α<1
/// `max(x, 1e-12)` clamp on the integrable boundary singularity; `x_i ≤ 0` ⇒ −∞).
pub fn log_dirichlet_density(x: &[f64], alpha: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), alpha.len());
    let sum_alpha: f64 = alpha.iter().sum();
    let mut log_b = -log_gamma(sum_alpha);
    for &a in alpha {
        log_b += log_gamma(a);
    }
    let mut s = -log_b;
    for i in 0..x.len() {
        if x[i] <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let xi = if alpha[i] < 1.0 { x[i].max(1e-12) } else { x[i] };
        s += (alpha[i] - 1.0) * xi.dln();
    }
    s
}

/// `log Gamma(x | shape, rate)` (rate parameterisation) — port of `ts/substmodels/block-gibbs.ts logGammaPdf`.
///
/// ⛔ **UNGUARDED at `x ≤ 0`, FAITHFULLY so — see [`log_gamma_density`] for the guarded sibling and do
/// NOT merge them.** The reference has TWO copies of this density that disagree exactly there, and each
/// Rust call site must route to the copy ITS TypeScript counterpart uses.
pub fn log_gamma_pdf(x: f64, sh: f64, rt: f64) -> f64 {
    sh * rt.dln() - log_gamma(sh) + (sh - 1.0) * x.dln() - rt * x
}

/// `log Gamma(x | shape, rate)` with the **non-positive-support guard** — port of
/// `ts/substmodels/goldman-yang.ts logGammaDensity`, whose body opens `if (x <= 0) return -Infinity;`.
///
/// # ⛔ Why this exists rather than a guard added to [`log_gamma_pdf`]
///
/// ✔ MEASURED 2026-11-30: **the reference carries two copies of this density and they disagree on the
/// `x ≤ 0` branch.** `block-gibbs.ts logGammaPdf` has no guard; `goldman-yang.ts logGammaDensity` does.
/// The split is clean and deliberate-looking on the TS side — **nine** call sites take the guarded copy
/// (goldman-yang ω and κ, branch-omega, nucleotide κ, branch-site ω₀ and ω₂, mutsel, raser ν, cat α_Z)
/// and eleven take the unguarded one (gtr-blockgibbs, cmixture, mixdom-train, dynfield ×5, column-crp,
/// trait-ctmc, block-gibbs' own vector sum).
///
/// Rust had routed **all twenty** through the unguarded form, so those nine were divergent. Adding a
/// guard to `log_gamma_pdf` instead would have fixed those nine by breaking the other eleven — each of
/// which is currently faithful to its own reference. Two spellings, two call-site sets; merging them is
/// a re-baseline of one half whichever way it is done.
///
/// # What actually differed, and how reachable it is
///
/// ✔ MEASURED at `rate = 1`, against the reference's `-inf` in every cell:
///
/// | shape | `x = 0`  | `x < 0` |
/// |-------|----------|---------|
/// | 0.5   | **+inf** | NaN     |
/// | 1.0   | NaN      | NaN     |
/// | 2.0   | -inf ✔   | NaN     |
///
/// ⛔ The `shape < 1, x = 0` cell is the one that matters: **a log-prior of `+∞` accepts any proposal
/// with probability 1**, which is a wrong stationary law rather than a crash. `(sh-1)·ln(0)` is
/// `negative × −∞ = +∞`; at `sh == 1` the `0 × −∞` gives NaN instead.
///
/// ⚠ **Reachability stated honestly: not demonstrated live.** All nine quantities are strictly positive
/// by construction (multiplicative log-slides — products of positives — and config-supplied
/// concentrations). The reachable path is an UNDERFLOW of such a product to exactly `0.0`, which needs
/// ~745 nats of accumulated drift; no chain here has been shown to get there. This is fixed because the
/// reference guards it and the port did not, which is a faithfulness defect whether or not a chain
/// reaches it — not on a claim that it bites today.
///
/// ⚠ **BYTE-NEUTRAL by construction** for every run: the two bodies are identical for `x > 0`, and the
/// nine re-pointed sites only ever see `x > 0` today.
pub fn log_gamma_density(x: f64, sh: f64, rt: f64) -> f64 {
    if x <= 0.0 {
        return f64::NEG_INFINITY;
    }
    log_gamma_pdf(x, sh, rt)
}

/// `Beta(a, b)` via two UNCLAMPED Gammas (`G(a,1)/(G(a,1)+G(b,1))`) — port of `ts/substmodels/mixdom-train.ts
/// sampleBeta` (imports the block-gibbs `sampleGamma` ⇒ the `sample_gamma_block` variant, NOT the clamped
/// `sample_gamma_dirichlet`).  Returns 0.5 if both draws underflow to 0.  Consumes two `sample_gamma_block` draws.
pub fn sample_beta(a: f64, b: f64, rng: &mut MersenneTwister) -> f64 {
    let x = sample_gamma_block(a, 1.0, rng);
    let y = sample_gamma_block(b, 1.0, rng);
    let s = x + y;
    if s > 0.0 {
        x / s
    } else {
        0.5
    }
}

/// `log Beta(x | a, b)` density — port of `ts/substmodels/mixdom-train.ts logBetaPdf`.
pub fn log_beta_pdf(x: f64, a: f64, b: f64) -> f64 {
    if !(x > 0.0 && x < 1.0) {
        return f64::NEG_INFINITY;
    }
    log_gamma(a + b) - log_gamma(a) - log_gamma(b) + (a - 1.0) * x.dln() + (b - 1.0) * (1.0 - x).dln()
}

/// Upper-triangular (i<j lexicographic) exchangeability pairs — matches the GTR slot order.
pub fn exch_pairs(a: usize) -> Vec<(usize, usize)> {
    let mut p = Vec::with_capacity(a * (a - 1) / 2);
    for i in 0..a {
        for j in (i + 1)..a {
            p.push((i, j));
        }
    }
    p
}

/// Sample each block element from its forward `Gamma(shape, rate)` conditional (one
/// `sample_gamma_block` per element, in `blk` order) — port of `sampleGammaBlockInto`.  The EXCH
/// move draws through this (the UNCLAMPED sampler).
pub fn sample_gamma_block_into(
    target: &mut [f64],
    blk: &[usize],
    cond_fwd: impl Fn(usize) -> (f64, f64),
    rng: &mut MersenneTwister,
) {
    for &e in blk {
        let (sh, rt) = cond_fwd(e);
        target[e] = sample_gamma_block(sh, rt, rng);
    }
}

/// `Σ_{e∈blk} log Gamma(values[e] | cond(e))` — the forward/reverse Gamma-block proposal density,
/// port of `gammaBlockLogQ`.
pub fn gamma_block_log_q(blk: &[usize], values: &[f64], cond: impl Fn(usize) -> (f64, f64)) -> f64 {
    let mut s = 0.0f64;
    for &e in blk {
        let (sh, rt) = cond(e);
        s += log_gamma_pdf(values[e], sh, rt);
    }
    s
}

/// Pick `K` distinct indices in `[0, n)` by a partial Fisher-Yates shuffle — port of
/// `ts/substmodels/block-gibbs.ts pickBlock`.  Consumes EXACTLY `K` `rng()` draws (the sequence
/// the TS operators relied on), so the rng stream stays synced.
pub fn pick_block(n: usize, k: usize, rng: &mut MersenneTwister) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..n).collect();
    for s in 0..k {
        let r = s + (rng.random() * (n - s) as f64).floor() as usize;
        idx.swap(s, r);
    }
    idx[..k].to_vec()
}

/// Uniformization pseudocounts `α_x = a_π + rootOcc_x + N_·x + π_x(M − G_x)`, with `ρ_ij = Q_ij/π_j`,
/// `G_x = Σ_i T_i ρ_ix`, `M = Σ_i T_i Σ_j ρ_ij` — port of `ts/substmodels/block-gibbs.ts
/// uniformizationAlpha`.  `π_j` floored to `1e-300` in the ρ-division ONLY (DB-safe: forward AND
/// reverse use the floored ρ).  `q_get(i,j)` = `Q_ij` (row-major); `nij` is the flat `A·A` E-step count.
pub fn uniformization_alpha(
    a: usize,
    a_pi: f64,
    ti: &[f64],
    root_occ: &[f64],
    nij: &[f64],
    q: &[f64],
    pi: &[f64],
) -> Vec<f64> {
    let mut g = vec![0.0f64; a];
    let mut m = 0.0f64;
    for i in 0..a {
        for j in 0..a {
            if j != i {
                let rho = q[i * a + j] / pi[j].max(1e-300);
                g[j] += ti[i] * rho;
                m += ti[i] * rho;
            }
        }
    }
    let mut al = vec![0.0f64; a];
    for x in 0..a {
        let mut nd = 0.0f64;
        for i in 0..a {
            nd += nij[i * a + x];
        }
        al[x] = a_pi + root_occ[x] + nd + pi[x] * (m - g[x]);
    }
    al
}

/// Block restriction of `full` over `b`, renormalised to unit sum and scaled by `S` — port of
/// `subSimplexBlockAlpha` (each effective concentration floored at `1e-300`, applied IDENTICALLY
/// forward + reverse ⇒ DB-preserving).
pub fn sub_simplex_block_alpha(full: &[f64], b: &[usize], s: f64) -> Vec<f64> {
    const EPS: f64 = 1e-300;
    let mut z = 0.0f64;
    for &x in b {
        z += full[x].max(EPS);
    }
    b.iter().map(|&x| (s * full[x].max(EPS)) / z).collect()
}

/// Propose a sub-simplex frequency block — port of `proposeFreqSubSimplex`.  Resamples the
/// within-block proportions `q ~ Dirichlet(S·α̂_B)` and rebuilds the full vector preserving the
/// block total (so the `s^{K−1}` Jacobians cancel).  Consumes exactly ONE `sample_dirichlet` draw.
/// Returns `(pi_new, q_cur, q_new)`.
pub fn propose_freq_sub_simplex(
    pi_cur: &[f64],
    b: &[usize],
    s: f64,
    alpha_full: &[f64],
    rng: &mut MersenneTwister,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let s_mass: f64 = b.iter().map(|&x| pi_cur[x]).sum();
    let q_cur: Vec<f64> = b.iter().map(|&x| pi_cur[x] / s_mass).collect();
    let a_f = sub_simplex_block_alpha(alpha_full, b, s);
    let q_new = sample_dirichlet(&a_f, rng);
    let mut pi_new = pi_cur.to_vec();
    for (k, &x) in b.iter().enumerate() {
        pi_new[x] = s_mass * q_new[k];
    }
    (pi_new, q_cur, q_new)
}

/// `log Dirichlet(q | S·α̂_B(alpha_full))` — port of `freqSubSimplexLogQ`.
pub fn freq_sub_simplex_log_q(q: &[f64], b: &[usize], s: f64, alpha_full: &[f64]) -> f64 {
    log_dirichlet_density(q, &sub_simplex_block_alpha(alpha_full, b, s))
}

/// Inverse of [`build_gtr_q`] — the GTR fixed-INIT seed.  Recover upper-triangular exchangeabilities
/// (i<j lexicographic) + frequencies from a reversible dense generator (row-major `A·A`) + its
/// equilibrium π.  Port of `ts/substmodels/gtr.ts gtrParamsFromRateMatrix` (the dense case;
/// `getRepresentativeDense` is identity for a plain dense Q): `S_ij = 0.5·(Q_ij/π_j + Q_ji/π_i)`
/// (symmetrised — exact for reversible Q, robust to a slightly non-reversible input), then
/// Σ-normalised so `Σexch=1` (the absolute scale is irrelevant under unit-rate `build_gtr_q`);
/// `freq = π`.  Pure `+,*,/` (no transcendental ⇒ IEEE-identical to TS, no detm needed).  Panics on
/// a non-positive exchangeability sum (degenerate Q), matching the TS throw.  The native-CLI `--gtr`
/// seed: `gtrParamsFromRateMatrix(params.sub)` at `run-analysis.ts:583`.
pub fn gtr_params_from_rate_matrix(q_row_major: &[f64], pi: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let a = pi.len();
    let mut exch = Vec::with_capacity(a * a.saturating_sub(1) / 2);
    for i in 0..a {
        for j in (i + 1)..a {
            let sij = q_row_major[i * a + j] / pi[j];
            let sji = q_row_major[j * a + i] / pi[i];
            exch.push(0.5 * (sij + sji));
        }
    }
    let z: f64 = exch.iter().sum(); // left-fold, matches TS reduce((a,b)=>a+b,0) over the same i<j order
    assert!(z > 0.0, "gtr_params_from_rate_matrix: non-positive exchangeability sum (degenerate rate matrix)");
    for e in exch.iter_mut() {
        *e /= z;
    }
    (exch, pi.to_vec())
}

/// Build the GTR generator (row-major `A·A`) from exchangeabilities (upper-tri i<j lex order) +
/// frequencies — port of `ts/tkf.ts buildGtrRateMatrix`.  `Q[i][j]=exch·π_j`, `Q[j][i]=exch·π_i`
/// (i<j); if `normalize`, divide the off-diagonals by `meanRate = 2·Σ_{i<j} exch·π_i·π_j` (unit
/// expected rate, MrBayes/BAli-Phy convention); then `Q[i][i] = −Σ_{j≠i} Q[i][j]`.  π = frequencies.
pub fn build_gtr_q(exch: &[f64], freq: &[f64], normalize: bool) -> Vec<f64> {
    let k = freq.len();
    let mut q = vec![0.0f64; k * k];
    let mut idx = 0usize;
    let mut mean_rate = 0.0f64;
    for i in 0..k {
        for j in (i + 1)..k {
            let e = exch[idx];
            idx += 1;
            q[i * k + j] = e * freq[j];
            q[j * k + i] = e * freq[i];
            mean_rate += e * freq[i] * freq[j];
        }
    }
    mean_rate *= 2.0;
    if normalize && mean_rate > 0.0 {
        let inv = 1.0 / mean_rate;
        idx = 0;
        for i in 0..k {
            for j in (i + 1)..k {
                let e = exch[idx];
                idx += 1;
                q[i * k + j] = e * freq[j] * inv;
                q[j * k + i] = e * freq[i] * inv;
            }
        }
    }
    // setNegativeDiagonal: Q[i][i] = −Σ_{j≠i} Q[i][j] (j ascending, matching TS DenseRateMatrix).
    for i in 0..k {
        let mut diag = 0.0f64;
        for j in 0..k {
            if j != i {
                diag -= q[i * k + j];
            }
        }
        q[i * k + i] = diag;
    }
    q
}

// ============================================================================
// ★★ W12 port of the Gamma-prior blocks of `ts/__tests__/goldman-yang.test.ts`.
//
// Three TS blocks ("Exponential(1) = Gamma(1,1): log p(x) = -x", "integrates to 1 over a fine grid",
// "returns -Infinity at non-positive support") plus the pin for the two-copy split those blocks
// exposed.  ✔ MEASURED before writing: `log_gamma_pdf` had ZERO test callers repo-wide, and the third
// block is the one that found a live faithfulness divergence (see `log_gamma_density`'s doc).
// ============================================================================
#[cfg(test)]
mod gamma_density_tests {
    use super::*;

    /// **TS block: `Exponential(1) = Gamma(1,1)` ⇒ `log p(x) = -x`.**
    ///
    /// A closed-form anchor that needs no reference implementation: at `shape = rate = 1` the
    /// normaliser is exactly 1, so the density collapses to `e^{-x}`. ⚠ It also pins `log_gamma(1) == 0`
    /// — a Lanczos series evaluated at an integer, which is where that approximation is weakest.
    #[test]
    fn gamma_one_one_is_the_unit_exponential() {
        for &x in &[0.25f64, 1.0, 2.5, 7.0] {
            for f in [log_gamma_pdf, log_gamma_density] {
                let v = f(x, 1.0, 1.0);
                assert!((v + x).abs() < 1e-12, "log Gamma({x}|1,1) = {v}, want {}", -x);
            }
        }
    }

    /// **TS block: "integrates to 1 over a fine grid (proper normalisation)".**
    ///
    /// ⛔ The normaliser is the half nobody checks — a prior missing `shape·ln(rate) − lnΓ(shape)` still
    /// gives a *correct sampler* (the constant cancels in every accept ratio) and a *wrong* marginal
    /// likelihood. This is the only assertion here that can see it.
    #[test]
    fn the_gamma_density_integrates_to_one() {
        for &(sh, rt) in &[(1.0f64, 1.0f64), (2.0, 1.0), (0.5, 2.0), (5.0, 3.0)] {
            // ⚠ Integrated in `x = e^t`, NOT on a uniform x-grid. For `shape < 1` the density has an
            //    integrable `x^{shape-1}` singularity at 0, and a uniform midpoint rule resolves it so
            //    poorly that it reports ∫ = 0.992 for Gamma(0.5, 2) against correct code — a quadrature
            //    artefact that reads exactly like a wrong normaliser. In t-space the integrand carries a
            //    factor `e^{shape·t}` and decays smoothly to 0 at both ends.
            let (lo, hi, n) = (-80.0f64, 5.0f64, 200_000usize);
            let dt = (hi - lo) / n as f64;
            let mut acc = 0.0f64;
            for k in 0..n {
                let t = lo + (k as f64 + 0.5) * dt;
                let x = t.dexp();
                acc += log_gamma_density(x, sh, rt).dexp() * x * dt;
            }
            assert!(
                (acc - 1.0).abs() < 2e-4,
                "∫ Gamma(x|{sh},{rt}) dx = {acc}, want 1 — the normaliser is wrong"
            );
        }
    }

    /// **TS block: "returns -Infinity at non-positive support" — and the divergence it found.**
    ///
    /// ⛔ This is the assertion that must NOT be written as "both functions return -inf": ✔ measured,
    /// `log_gamma_pdf` returns **+inf** at `shape < 1, x = 0` and NaN at `shape == 1`, faithfully
    /// mirroring the reference's own unguarded copy. The two behaviours are pinned SEPARATELY so a
    /// future tidy that "unifies" them fails here rather than silently re-baselining one call-site set.
    #[test]
    fn only_the_guarded_density_refuses_non_positive_support() {
        for &sh in &[0.5f64, 1.0, 2.0] {
            for &x in &[0.0f64, -1.0, -1e-300] {
                assert_eq!(
                    log_gamma_density(x, sh, 1.0),
                    f64::NEG_INFINITY,
                    "log_gamma_density({x}|{sh},1) must be -inf (TS logGammaDensity guards x <= 0)"
                );
            }
        }
        // ⛔ NON-VACUITY, and the do-not-merge pin: the UNGUARDED copy must keep its measured, faithful
        //    behaviour. If this ever starts agreeing with the guarded one, the split has been collapsed
        //    and eleven call sites have been re-baselined against their own reference.
        assert!(
            log_gamma_pdf(0.0, 0.5, 1.0).is_infinite() && log_gamma_pdf(0.0, 0.5, 1.0) > 0.0,
            "log_gamma_pdf(0 | shape<1) is no longer +inf — the unguarded copy has been changed, which \
             re-baselines every call site whose TypeScript counterpart is `block-gibbs.ts logGammaPdf`"
        );
        assert!(log_gamma_pdf(0.0, 1.0, 1.0).is_nan(), "log_gamma_pdf(0 | shape==1) is no longer NaN");
        assert!(log_gamma_pdf(-1.0, 2.0, 1.0).is_nan(), "log_gamma_pdf(x<0) is no longer NaN");
    }

    /// The two spellings agree EXACTLY on the whole support they share, so re-pointing the nine
    /// divergent call sites is byte-neutral for every run — asserted rather than argued.
    #[test]
    fn the_two_spellings_are_bit_identical_on_positive_support() {
        for &sh in &[0.25f64, 1.0, 3.0, 11.5] {
            for &rt in &[0.1f64, 1.0, 4.0] {
                for &x in &[1e-9f64, 0.3, 1.0, 9.0, 1e6] {
                    assert_eq!(
                        log_gamma_pdf(x, sh, rt).to_bits(),
                        log_gamma_density(x, sh, rt).to_bits(),
                        "spellings differ at x={x} sh={sh} rt={rt}"
                    );
                }
            }
        }
    }

    // ========================================================================
    // ★★ W12 port of the rest of `ts/__tests__/substmodels-block-gibbs-engine.test.ts`: the CONDITIONAL
    // FAMILIES of `\secref{subparamgibbs}`.  The gamma-density pair above landed at W12-15 (with a live
    // `+inf` defect); these are the four functions that build the conditionals themselves.
    // ========================================================================

    /// **`exch_pairs` is the canonical upper-triangle order, and it IS the exchangeability indexing.**
    ///
    /// ⛔ Not a formatting detail: `build_gtr_q` and `gtr_params_from_rate_matrix` both walk this order
    /// implicitly, so a permutation here silently re-labels every GTR exchangeability — a `--gtr` run
    /// would sample a DIFFERENT model while every number stayed finite and plausible.
    #[test]
    fn the_exchangeability_pairs_are_the_canonical_upper_triangle() {
        assert_eq!(exch_pairs(4), vec![(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]);
        for a in [2usize, 4, 20, 61] {
            let p = exch_pairs(a);
            assert_eq!(p.len(), a * (a - 1) / 2, "A={a}: {} pairs", p.len());
            assert!(p.iter().all(|&(i, j)| i < j), "A={a}: a pair is not strictly upper-triangular");
            // Strictly ascending lexicographic ⇒ the order is fully determined.
            assert!(p.windows(2).all(|w| w[0] < w[1]), "A={a}: not lexicographically ascending");
        }
    }

    /// **`build_gtr_q` ⟷ `gtr_params_from_rate_matrix` ROUND-TRIP, and reversibility.**
    ///
    /// ⛔ The round-trip is what the GTR block-Gibbs rests on: it proposes in `(exch, freq)` space and
    /// scores through `Q`, so the two must be inverse. ⚠ Only up to the UNIT-RATE normalisation — the
    /// builder rescales, so the recovered exchangeabilities are proportional, not equal. Asserting
    /// equality would be asserting that the normalisation does not happen.
    #[test]
    fn the_gtr_builder_and_extractor_round_trip_up_to_the_unit_rate_scale() {
        let pi = vec![0.3, 0.2, 0.25, 0.25];
        let exch = vec![1.0, 2.0, 0.8, 1.3, 0.9, 1.7];
        let q = build_gtr_q(&exch, &pi, true);
        let (got_exch, got_pi) = gtr_params_from_rate_matrix(&q, &pi);

        // π passes straight through.
        for (a, b) in got_pi.iter().zip(pi.iter()) {
            assert!((a - b).abs() < 1e-12, "π moved: {got_pi:?} vs {pi:?}");
        }
        // The exchangeabilities are recovered up to ONE shared scale.
        let scale = got_exch[0] / exch[0];
        for (k, (g, e)) in got_exch.iter().zip(exch.iter()).enumerate() {
            assert!((g - e * scale).abs() < 1e-9, "exch[{k}] = {g} != {e}·{scale}");
        }
        // ⛔ NON-VACUITY: the scale must NOT be 1, or the round-trip is untested against the
        //    normalisation that is the whole reason it is only proportional.
        assert!((scale - 1.0).abs() > 1e-6, "the unit-rate rescale was inert (scale {scale})");

        // Reversibility `π_i Q_ij == π_j Q_ji`, which is what makes the eigensolve path legal at all.
        for i in 0..4 {
            for j in 0..4 {
                let l = pi[i] * q[i * 4 + j];
                let r = pi[j] * q[j * 4 + i];
                assert!((l - r).abs() < 1e-12, "not reversible at ({i},{j}): {l} vs {r}");
            }
        }
        // Rows sum to zero, and the unit-rate normalisation holds: `−Σ π_i Q_ii == 1`.
        for i in 0..4 {
            let rs: f64 = (0..4).map(|j| q[i * 4 + j]).sum();
            assert!(rs.abs() < 1e-12, "row {i} sums to {rs}");
        }
        let rate: f64 = -(0..4).map(|i| pi[i] * q[i * 4 + i]).sum::<f64>();
        assert!((rate - 1.0).abs() < 1e-12, "unit rate is {rate}");
    }

    /// **`sub_simplex_block_alpha`: renormalise the block to unit sum, then scale by `S`.**
    ///
    /// ⛔ The sum MUST come out as `S` exactly — it is the Dirichlet concentration the block proposal
    /// draws from, so a drift there is a different proposal (and therefore a different acceptance
    /// ratio) rather than a rounding detail. ⚠ And the `1e-300` floor is applied IDENTICALLY forward
    /// and reverse, which is what keeps the clamp DB-preserving; it exists because a sparse model can
    /// legitimately carry an exactly-zero frequency, where an unfloored `0/0` would be NaN.
    #[test]
    fn the_sub_simplex_block_alpha_renormalises_to_the_requested_concentration() {
        let full = vec![0.4, 0.1, 0.3, 0.2];
        for &s in &[1.0f64, 8.0, 80.0] {
            for b in [vec![0usize, 1], vec![1, 2, 3], vec![0, 3]] {
                let a = sub_simplex_block_alpha(&full, &b, s);
                let sum: f64 = a.iter().sum();
                assert!((sum - s).abs() < 1e-12, "S={s} block {b:?}: Σα = {sum}");
                // Proportions within the block are preserved.
                let z: f64 = b.iter().map(|&x| full[x]).sum();
                for (k, &x) in b.iter().enumerate() {
                    assert!((a[k] - s * full[x] / z).abs() < 1e-12, "α[{k}] = {}", a[k]);
                }
            }
        }
        // ⛔ A block of EXACT ZEROS must not produce NaN — the floor's whole purpose.
        let sparse = vec![0.0, 0.0, 0.5, 0.5];
        let a = sub_simplex_block_alpha(&sparse, &[0, 1], 8.0);
        assert!(a.iter().all(|x| x.is_finite()), "an all-zero block gave {a:?}");
        assert!((a.iter().sum::<f64>() - 8.0).abs() < 1e-9, "an all-zero block did not renorm to S");
        // ⚠ And it degenerates to the UNIFORM split, which is the only defensible answer when the
        //   block carries no information at all.
        assert!((a[0] - a[1]).abs() < 1e-12, "an all-zero block is not split uniformly: {a:?}");
    }

    /// **`uniformization_alpha`: the `π_x·(M − G_x)` virtual-jump term is what makes it a CONDITIONAL.**
    ///
    /// ⛔ Without it the "conditional" would be the plain count posterior `α + rootOcc + Σ_i N_ix`, and
    /// the GTR frequency Gibbs would stop being a Gibbs step. ⚠ The term is also what makes the
    /// function read `Q` and `π` at all — with zero dwell times every rate drops out and the result
    /// collapses to exactly the count posterior, which is the reduction pinned here.
    #[test]
    fn the_uniformization_alpha_reduces_to_the_count_posterior_at_zero_dwell_time() {
        let pi = vec![0.3, 0.2, 0.25, 0.25];
        let exch = vec![1.0, 2.0, 0.8, 1.3, 0.9, 1.7];
        let q = build_gtr_q(&exch, &pi, true);
        let root_occ = vec![1.0, 2.0, 0.5, 0.5];
        let nij = vec![
            0.0, 1.0, 2.0, 0.5,
            0.5, 0.0, 1.5, 1.0,
            1.0, 0.5, 0.0, 2.0,
            0.25, 1.0, 0.5, 0.0,
        ];
        let a_pi = 1.0;

        // T ≡ 0 ⇒ M = G = 0 ⇒ the virtual-jump term vanishes.
        let zero = vec![0.0f64; 4];
        let al0 = uniformization_alpha(4, a_pi, &zero, &root_occ, &nij, &q, &pi);
        for x in 0..4 {
            let nd: f64 = (0..4).map(|i| nij[i * 4 + x]).sum();
            let want = a_pi + root_occ[x] + nd;
            assert!((al0[x] - want).abs() < 1e-12, "α[{x}] = {} != {want}", al0[x]);
        }

        // With real dwell times the term BITES — and every concentration stays positive, which the
        // Dirichlet draw requires.
        let ti = vec![0.4, 0.3, 0.2, 0.1];
        let al = uniformization_alpha(4, a_pi, &ti, &root_occ, &nij, &q, &pi);
        assert!(al.iter().all(|&x| x > 0.0), "a non-positive concentration: {al:?}");
        let moved = (0..4).filter(|&x| (al[x] - al0[x]).abs() > 1e-9).count();
        assert_eq!(moved, 4, "the virtual-jump term moved only {moved} of 4 concentrations");
    }

    /// **`gamma_block_log_q` is the SUM of per-element gamma log-densities over the block.**
    ///
    /// ⚠ It is the proposal density the exchangeability block-Gibbs divides by, so it has to be a
    /// density in the block — a product over elements, i.e. a SUM of logs. Pinned against an explicit
    /// two-element reconstruction, and against the empty block being exactly `0.0` (the empty product).
    #[test]
    fn the_gamma_block_log_q_is_the_sum_over_the_block() {
        let values = vec![0.5, 1.5, 2.5, 3.5];
        let cond = |e: usize| (1.0 + e as f64, 2.0);
        for blk in [vec![0usize], vec![0usize, 2], vec![0usize, 1, 2, 3]] {
            let want: f64 = blk.iter().map(|&e| {
                let (sh, rt) = cond(e);
                log_gamma_pdf(values[e], sh, rt)
            }).sum();
            let got = gamma_block_log_q(&blk, &values, cond);
            assert!((got - want).abs() < 1e-12, "block {blk:?}: {got} != {want}");
        }
        assert_eq!(gamma_block_log_q(&[], &values, cond).to_bits(), 0.0f64.to_bits(), "the empty block is not +0.0");
        // ⛔ NON-VACUITY: the per-element conditionals must DIFFER, or "sum over the block" cannot be
        //    told from "the first element, times the length".
        assert!((cond(0).0 - cond(3).0).abs() > 0.5, "the fixture's conditionals do not vary");
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/priors-sampled-params.test.ts` — the GTR FOLD's ARITY contract.
//
// `build_gtr_q(exch, freq, normalize)` is the canonical slot→generator fold: the `(exch, freq)` pair
// is rebuilt into a `Q` on every accepted substitution-parameter move, and the unit-rate
// `normalize` convention is the DEFAULT (TypeScript's `gtr.normalize` absent ⇒ normalise).
//
// ⚠ `build_gtr_q` is CALLED by many existing tests as a fixture builder — but a test that merely
// calls it is not coverage of its CONTRACT.  ✔ Nothing asserted what it does when the
// exchangeability vector does not match the frequency vector.
// ============================================================================
#[cfg(test)]
mod gtr_fold_arity_tests {
    use super::*;

    fn pi4() -> Vec<f64> {
        vec![0.4, 0.3, 0.2, 0.1]
    }

    /// **The arity contract is ASYMMETRIC, and that is the measured fact worth pinning: TOO FEW
    /// exchangeabilities PANICS, TOO MANY is SILENTLY TRUNCATED.**
    ///
    /// ✔ MEASURED 2026-12-02.  `A = 4` needs `A(A−1)/2 = 6`.  With 3 the builder indexes past the
    /// end and panics; with 8 it consumes the first 6 and returns a `Q` BIT-IDENTICAL to the
    /// 6-element call.
    ///
    /// ⛔ The silent direction is the dangerous one and is why this is pinned rather than left
    /// implicit: a 20-state exchangeability vector (190 entries) handed to a 4-state π would quietly
    /// use the first 6 and produce a perfectly well-formed, reversible, unit-rate generator for
    /// the wrong model.  ⚠ The test asserts the CURRENT behaviour, not a preference — if the
    /// builder ever starts refusing a long vector, this test must be re-derived, not deleted, and
    /// the refusal pinned on its message.
    #[test]
    fn too_few_exchangeabilities_panic_and_too_many_are_silently_truncated() {
        let pi = pi4();
        let exact = vec![1.0, 2.0, 0.8, 1.3, 0.9, 1.7];
        assert_eq!(exact.len(), pi.len() * (pi.len() - 1) / 2, "the exact fixture is not A(A−1)/2");
        let q = build_gtr_q(&exact, &pi, true);

        // TOO FEW ⇒ panic (loud).
        let short = std::panic::catch_unwind(|| build_gtr_q(&[1.0, 2.0, 0.8], &pi4(), true));
        assert!(short.is_err(), "a 3-element exchangeability vector did NOT panic on a 4-state π");

        // TOO MANY ⇒ silently truncated, BIT-IDENTICALLY to the exact call.
        let mut long = exact.clone();
        long.extend_from_slice(&[5.0, 6.0]);
        let q_long = build_gtr_q(&long, &pi, true);
        assert_eq!(q_long.len(), q.len(), "the oversized call changed the matrix SIZE");
        for k in 0..q.len() {
            assert_eq!(
                q_long[k].to_bits(), q[k].to_bits(),
                "entry {k} differs between the exact and oversized calls — the extra entries were READ"
            );
        }
        // ⛔ NON-VACUITY: the extra entries must be values the builder COULD have used — if they
        //    were duplicates of entries it already has, "they were ignored" says nothing.
        assert!(!exact.contains(&5.0) && !exact.contains(&6.0), "the padding duplicates an existing exchangeability");
    }

    /// **`normalize = true` gives a UNIT EXPECTED RATE; `false` leaves the raw scale — and the two
    /// differ by exactly that factor.**
    ///
    /// ★ The rate is assembled from the OFF-DIAGONALS (`Σ_i π_i Σ_{j≠i} Q_ij`), not from `−Q_ii`:
    /// production DEFINES the diagonal as the negated off-diagonal row sum, so reading it back would
    /// make "rows sum to zero" and "unit rate" the same identity twice.
    ///
    /// ⚠ And the un-normalised rate must NOT be 1 by accident, or the two branches are
    /// indistinguishable on this fixture — asserted.
    #[test]
    fn the_normalize_flag_scales_the_generator_to_a_unit_expected_rate() {
        let pi = pi4();
        let a = pi.len();
        // ⚠ Scaled 5× from the sibling fixture: ✔ at the plain values the RAW expected rate is
        //   0.902, within 10 % of 1, so the two flags were nearly indistinguishable and the
        //   non-vacuity floor correctly refused the fixture.
        let exch = vec![5.0, 10.0, 4.0, 6.5, 4.5, 8.5];
        let rate_of = |q: &[f64]| -> f64 {
            (0..a).map(|i| pi[i] * (0..a).filter(|&j| j != i).map(|j| q[i * a + j]).sum::<f64>()).sum()
        };
        let qn = build_gtr_q(&exch, &pi, true);
        let qr = build_gtr_q(&exch, &pi, false);
        let (rn, rr) = (rate_of(&qn), rate_of(&qr));
        assert!((rn - 1.0).abs() < 1e-12, "the normalised expected rate is {rn}");
        assert!((rr - 1.0).abs() > 0.1, "the RAW rate is {rr} — too close to 1 for the flag to be observable");

        // The two differ by exactly the raw rate, entry by entry.
        for i in 0..a {
            for j in 0..a {
                if i != j {
                    assert!(
                        (qn[i * a + j] * rr - qr[i * a + j]).abs() < 1e-12 * qr[i * a + j],
                        "entry ({i},{j}) is not a pure rescale between the two flags"
                    );
                }
            }
            let (sn, sr): (f64, f64) = ((0..a).map(|j| qn[i * a + j]).sum(), (0..a).map(|j| qr[i * a + j]).sum());
            assert!(sn.abs() < 1e-12 && sr.abs() < 1e-12, "row {i} sums to {sn} / {sr}, not 0");
        }
    }

    /// **A ZERO equilibrium entry zeroes the INBOUND column while leaving the generator reversible,
    /// rows-sum-zero and unit-rate.**
    ///
    /// ⛔ `Q_ij = S_ij·π_j`, so `π_j = 0` kills every rate INTO `j` while leaving the rates OUT of
    /// `j` (`Q_ji = S_ji·π_i`) alive — an absorbing-source state, not an isolated one.  ⚠ Reachable:
    /// a sampled Dirichlet frequency can underflow to exactly 0.
    ///
    /// ⚠⚠ The loop must SKIP THE DIAGONAL.  ✔ A parallel draft of this test asserted
    /// `q[i*4 + 0] == 0` for every `i`, which includes `Q[0][0]` — the negated row sum, which is
    /// NON-zero — and the test failed against the shipped code while its own comment quoted a
    /// measurement that contradicted it.
    #[test]
    fn a_zero_equilibrium_entry_zeroes_the_inbound_column_only() {
        let pi = vec![0.0, 0.4, 0.35, 0.25];
        let a = pi.len();
        let exch = vec![1.0, 2.0, 0.8, 1.3, 0.9, 1.7];
        let q = build_gtr_q(&exch, &pi, true);
        for i in 0..a {
            if i != 0 {
                assert_eq!(q[i * a].to_bits(), 0.0_f64.to_bits(), "Q[{i}][0] = {} is not zero", q[i * a]);
            }
            let row: f64 = (0..a).map(|j| q[i * a + j]).sum();
            assert!(row.abs() < 1e-12, "row {i} sums to {row}");
        }
        // ⛔ The OUTBOUND rates from state 0 are ALIVE — the asymmetry is the content.
        let out: f64 = (1..a).map(|j| q[j]).sum();
        assert!(out > 0.0, "the outbound rates from the zero-frequency state are {out} — it is isolated, not absorbing-source");
        // Reversibility holds trivially on the dead column (0 == 0) and substantively elsewhere.
        for i in 0..a {
            for j in 0..a {
                if i != j {
                    let (l, r) = (pi[i] * q[i * a + j], pi[j] * q[j * a + i]);
                    assert!((l - r).abs() < 1e-12 * l.max(1e-300), "detailed balance fails at ({i},{j})");
                }
            }
        }
        let rate: f64 = (0..a).map(|i| pi[i] * (0..a).filter(|&j| j != i).map(|j| q[i * a + j]).sum::<f64>()).sum();
        assert!((rate - 1.0).abs() < 1e-12, "the expected rate with a dead state is {rate}");
    }
}

/// ★★ **W5-30 — `_stat_hr_blockgibbs_db` + `_stat_hr_freqblock_db`: the two Holmes-Rubin
/// block-Gibbs moves against INDEPENDENT random-walk chains on the same target.**
///
/// # Why a second sampler rather than a grid
///
/// Both moves are DATA-INFORMED — they propose from an E-step over the current history — so their
/// correctness rests entirely on the REVERSE-E-STEP FIREWALL, not on the proposal being good.  A
/// quadrature reference is available in principle but useless in practice here: the target is a
/// 6-dimensional (exchangeabilities) or 4-dimensional (frequencies) density whose mass sits on a
/// ridge, and this repo has already MEASURED that a uniform Riemann grid mis-integrates exactly
/// that shape (`_stat_cluster_moves`' header: resolution-unstable means, while two independent
/// MCMC samplers agree to ~0.01).  ⇒ the reference is a SECOND MH chain with a completely
/// different proposal — a plain multiplicative log random walk, no E-step anywhere in it.  If the
/// firewall were wrong, the informed chain would sit somewhere the blind one does not.
///
/// # ⚠ Two things stated rather than inherited from the reference suite
///
/// **(1) The FIXTURE is hand-written, not simulated.**  The reference generates its 4-taxon data
/// with a 60-step forward-EULER matrix exponential, so reproducing its committed numbers would
/// mean reproducing the Euler loop — and using Rust's exact eigensolve instead changes the DATA and
/// hence the posterior.  The verdict here is *two samplers agree*, which is a property of the
/// target and not of which target, so the fixture is written down directly and the committed
/// numbers are this cell's own.
///
/// **(2) The comparison is on the NORMALISED exchangeability vector.**  The move samples the raw
/// scale and the Gamma prior lives there, but the overall scale of `exch` is confounded with branch
/// length, so the raw means of two chains need not agree even when both are correct.  Dirichlet-
/// normalising removes exactly that nuisance direction — which is what the reference compares too.
///
/// # ⛔⛔ WHAT THESE CELLS MEASURABLY DO *NOT* DETECT
///
/// Both bounds are set from MEASURED perturbations rather than copied, and the measurement also
/// says where the power runs out.  ✔ Dropping each move's Hastings ENTIRELY is caught — exch
/// `0.0099 → 0.0244`, freq `0.0018 → 0.0084`, against bounds of 0.015 and 0.006.
///
/// ⚠ But substituting the FORWARD stats for the reverse ones — i.e. deleting the firewall's actual
/// correction while keeping a Hastings term — is **NOT** caught: exch reads `0.0071` against a
/// baseline of `0.0099`, which is *better* than the unperturbed chain.  The reason is a property
/// of the fixture, not of the gate: moving ONE exchangeability over 24 columns barely moves the
/// E-step sufficient statistics, so `stats'` ≈ `stats` and the correction those cells would have
/// to see is itself near zero.
///
/// ⛔ And the obvious fix does not work — ✔ MEASURED: quadrupling every branch length (so a
/// generator change bites harder on the expected dwell times) degrades the BASELINE faster than it
/// sharpens the signal (baseline exch `0.0202`, perturbed `0.0143` — the comparison inverts).  So
/// the honest statement is that these cells gate the PRESENCE of a Hastings term and the gross
/// correctness of the conditional, and that the firewall's fine structure is unasserted here.
/// Closing that needs a fixture on which one exchangeability materially moves the E-step, which is
/// a different cell, not a tuning of this one.
#[cfg(test)]
mod hr_block_gibbs_db_tests {
    use crate::engine::{
        run_mcmc_native, GtrModelWire, HistoryData, NativeRunConfig, PairwiseData,
    };
    use crate::numerics::rng::MersenneTwister;

    const A: usize = 4;
    const NPAIR: usize = 6;
    const ITERS: usize = 60_000;

    /// 4 taxa × 24 DNA columns on a fixed binary tree.
    ///
    /// ⛔ The columns are deliberately NOT uniform across the alphabet: a flat column set makes
    /// every exchangeability equally supported, the posterior collapses onto the prior, and two
    /// samplers would agree for a reason that has nothing to do with either move.
    fn data() -> HistoryData {
        // ⚠ The base COMPOSITION is skewed (measured `[0.125, 0.302, 0.344, 0.229]`) to match
        //   `TRUE_FREQ`, and that is load-bearing for the FREQUENCY cell: an even composition
        //   drives the π posterior to near-uniform, where two samplers agree for a reason that has
        //   nothing to do with either move.  ✔ My first fixture was even, and the non-degeneracy
        //   floor caught it at a spread of 0.031 against a 0.03 bound — passing, but only just.
        //   Column variability is kept healthy (5 constant, 11 two-state, 7 three-state, 1
        //   four-state) so the EXCHANGEABILITIES still have signal.
        let cols: [[u32; 24]; 4] = [
            [2, 2, 0, 2, 2, 2, 3, 2, 1, 2, 1, 2, 3, 3, 2, 3, 3, 1, 3, 2, 3, 1, 2, 2],
            [2, 2, 0, 0, 1, 2, 3, 2, 3, 1, 0, 2, 3, 1, 2, 3, 1, 1, 2, 1, 0, 1, 2, 2],
            [2, 2, 3, 2, 1, 2, 1, 2, 3, 0, 2, 1, 1, 2, 0, 3, 3, 1, 3, 1, 1, 1, 0, 2],
            [2, 1, 0, 1, 1, 3, 0, 2, 3, 3, 2, 1, 3, 1, 0, 1, 3, 1, 0, 1, 1, 1, 3, 2],
        ];
        let m: Vec<[usize; 2]> = (0..24).map(|i| [i, i]).collect();
        HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![
                (0, 4, 0.20), (1, 4, 0.25), (2, 5, 0.18), (3, 5, 0.30), (4, 6, 0.15), (5, 6, 0.22),
            ],
            seq_len: (0..7).map(|k| (k, 24)).collect(),
            seqs: (0..4).map(|i| (i as u32, cols[i as usize].to_vec())).collect(),
            pairwise: vec![
                PairwiseData { lo: 0, hi: 4, pairs: m.clone() },
                PairwiseData { lo: 1, hi: 4, pairs: m.clone() },
                PairwiseData { lo: 2, hi: 5, pairs: m.clone() },
                PairwiseData { lo: 3, hi: 5, pairs: m.clone() },
                PairwiseData { lo: 4, hi: 6, pairs: m.clone() },
                PairwiseData { lo: 5, hi: 6, pairs: m },
            ],
        }
    }

    const TRUE_EXCH: [f64; NPAIR] = [1.0, 2.0, 0.8, 0.9, 2.2, 1.1];
    const TRUE_FREQ: [f64; A] = [0.15, 0.30, 0.35, 0.20];
    /// Gamma(1,1) on each raw exchangeability, Dirichlet(1) on the frequencies — the reference's.
    const A_RHO: f64 = 1.0;
    const B_RHO: f64 = 1.0;
    const A_PI: f64 = 1.0;

    /// `log P(data | exch, freq) + log prior` — the target BOTH chains score.
    fn log_target(exch: &[f64], freq: &[f64]) -> f64 {
        if exch.iter().any(|&x| !(x > 0.0)) || freq.iter().any(|&x| !(x > 0.0)) {
            return f64::NEG_INFINITY;
        }
        // ⛔ `normalize: false` — the raw scale is the sampled one, and normalising inside the
        //    target would make the Gamma prior act on a quantity the move does not move.
        let q = super::build_gtr_q(exch, freq, false);
        let d = data();
        let h = crate::engine::History::from_data(&d);
        let ll = crate::engine::log_sub_history_mix(
            &h,
            &q,
            freq,
            crate::engine::MixtureCfg::trivial(),
            &crate::engine::ObsTable::default(),
        );
        let lp: f64 = exch.iter().map(|&x| super::log_gamma_pdf(x, A_RHO, B_RHO)).sum::<f64>()
            + super::log_dirichlet_density(freq, &vec![A_PI; A]);
        ll + lp
    }

    /// `standard_normal` takes a `FnMut() -> f64`, so the RNG is adapted here rather than at each
    /// call site — borrowing it inside the closure for the duration of one draw only.
    fn normal(rng: &mut MersenneTwister) -> f64 {
        crate::engine::standard_normal(&mut || rng.random())
    }

    /// Dirichlet-normalise, so the confounded overall scale drops out.
    fn normalised(v: &[f64]) -> Vec<f64> {
        let s: f64 = v.iter().sum();
        v.iter().map(|x| x / s).collect()
    }

    fn base_cfg(seed: u32) -> NativeRunConfig {
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.01;
        c.mu = 0.011;
        c.r = 0.5;
        c.seed = seed;
        c.n = ITERS;
        c.thinning = 6;
        c.scale_bound = 0.1;
        c.max_internal_seq_len_ratio = 2.0;
        c.band_width = f64::INFINITY;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0;
        c.temperature_sub = 1.0;
        c.temperature_indel = 1.0;
        c.subtree_expansion_prob = 0.5;
        c.reattach_attach_beta = 0.1;
        c.record_trace = true;
        c
    }

    /// Mean of the named traced scalars over the production chain.
    fn production_mean(cfg: NativeRunConfig, prefix: &str, n: usize) -> (Vec<f64>, usize) {
        let d = data();
        let q = super::build_gtr_q(&TRUE_EXCH, &TRUE_FREQ, false);
        let out = run_mcmc_native(&d, &q, &TRUE_FREQ.to_vec(), cfg);
        let idx: Vec<usize> = (0..n)
            .map(|i| {
                let name = format!("{prefix}{i}");
                out.scalar_param_names
                    .iter()
                    .position(|s| *s == name)
                    .unwrap_or_else(|| panic!("the trace has no `{name}` — the W5-30 channel is missing"))
            })
            .collect();
        let rows = &out.sampled_scalar_params;
        assert!(!rows.is_empty(), "the chain traced no scalar rows");
        let mut mean = vec![0.0f64; n];
        for r in rows {
            for (k, &i) in idx.iter().enumerate() {
                mean[k] += r[i];
            }
        }
        for m in mean.iter_mut() {
            *m /= rows.len() as f64;
        }
        let accepted = out.trace.iter().filter(|r| r.accepted).count();
        (mean, accepted)
    }

    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_exch_block_gibbs_and_a_blind_random_walk_agree() {
        let mut cfg = base_cfg(20_270_301);
        cfg.gtr = Some(GtrModelWire {
            exch: TRUE_EXCH.to_vec(),
            freq: TRUE_FREQ.to_vec(),
            normalize: false,
            w_freq: 0.0,
            freq_k: 2,
            freq_s: 2.0,
            a_pi: A_PI,
            // ⚠ `exch_k = 1` ISOLATES the per-component conditional and its Hastings ratio, which
            //   is the whole point of the reference suite's `blockSize: 1`.
            w_exch: 1.0,
            exch_k: 1,
            a_rho: A_RHO,
            b_rho: B_RHO,
        });
        let (prod_raw, accepted) = production_mean(cfg, "gtr.exch", NPAIR);
        assert!(accepted > 500, "only {accepted} accepts — the block-Gibbs move is not moving");
        let prod = normalised(&prod_raw);

        // ── The INDEPENDENT reference: a blind multiplicative log random walk, no E-step. ──
        let mut rng = MersenneTwister::new(987_654);
        let mut x = TRUE_EXCH.to_vec();
        let mut cur = log_target(&x, &TRUE_FREQ);
        let mut sum = vec![0.0f64; NPAIR];
        let (mut kept, mut rw_acc) = (0usize, 0usize);
        for it in 0..100_000usize {
            let i = (rng.random() * NPAIR as f64) as usize % NPAIR;
            let z = normal(&mut rng);
            let s = 0.4 * z;
            let mut y = x.clone();
            y[i] = x[i] * s.exp();
            let new = log_target(&y, &TRUE_FREQ);
            // Hastings for a multiplicative walk: `ln(x') − ln(x)` = `s`.
            if rng.random().ln() < (new - cur) + s {
                x = y;
                cur = new;
                rw_acc += 1;
            }
            if it >= 20_000 && it % 6 == 0 {
                let nx = normalised(&x);
                for k in 0..NPAIR {
                    sum[k] += nx[k];
                }
                kept += 1;
            }
        }
        assert!(kept > 0, "the reference chain kept no draws");
        assert!(
            rw_acc > 5_000,
            "the reference random walk accepted only {rw_acc} of 100000 — it is not exploring, so \
             agreement with it would prove nothing"
        );
        let rw: Vec<f64> = sum.iter().map(|s| s / kept as f64).collect();

        let worst = (0..NPAIR).map(|k| (prod[k] - rw[k]).abs()).fold(0.0f64, f64::max);
        println!("HR exch: informed {prod:?}\n         blind    {rw:?}\n         worst {worst:.4} ({accepted} / {rw_acc} accepts)");
        // ⛔ NON-DEGENERACY: if the posterior had collapsed onto the uniform 1/6 the comparison
        //    would be satisfied by any sampler that ignored the data.
        let spread = rw.iter().map(|x| (x - 1.0 / NPAIR as f64).abs()).fold(0.0f64, f64::max);
        assert!(
            spread > 0.03,
            "the reference posterior is nearly UNIFORM ({rw:?}) — the fixture carries no signal, \
             so two samplers agreeing says nothing about either"
        );
        // ⛔ 0.015, not the reference's 0.02, and the number is MEASURED on both sides rather than
        //    inherited: baseline across three seeds reads 0.0099 / 0.0096 / 0.0052, and DROPPING
        //    the move's Hastings entirely reads 0.0244.  A 0.02 bound would have passed that break.
        assert!(
            worst < 0.015,
            "the informed block-Gibbs and the blind random walk disagree by {worst:.4} on the \
             normalised exchangeabilities — the reverse-E-step firewall is not holding"
        );
    }

    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_freq_block_gibbs_and_a_blind_simplex_walk_agree() {
        let mut cfg = base_cfg(20_270_302);
        cfg.gtr = Some(GtrModelWire {
            exch: TRUE_EXCH.to_vec(),
            freq: TRUE_FREQ.to_vec(),
            normalize: false,
            w_freq: 1.0,
            // ⚠ `freq_k = 2` exercises the SUB-SIMPLEX path (K < A): the within-block proportions
            //   are resampled while the block total and its complement are preserved.  At K = A it
            //   would be an ordinary full-simplex draw and the sub-simplex algebra — the part with
            //   a Jacobian to get wrong — would never run.
            freq_k: 2,
            freq_s: 2.0,
            a_pi: A_PI,
            w_exch: 0.0,
            exch_k: 1,
            a_rho: A_RHO,
            b_rho: B_RHO,
        });
        let (prod, accepted) = production_mean(cfg, "gtr.freq", A);
        assert!(accepted > 500, "only {accepted} accepts — the freq block-Gibbs move is not moving");

        // ── The INDEPENDENT reference: a blind single-component simplex log walk. ──
        let mut rng = MersenneTwister::new(123_456);
        let mut x = TRUE_FREQ.to_vec();
        let mut cur = log_target(&TRUE_EXCH, &x);
        let mut sum = vec![0.0f64; A];
        let (mut kept, mut rw_acc) = (0usize, 0usize);
        for it in 0..100_000usize {
            let i = (rng.random() * A as f64) as usize % A;
            let z = normal(&mut rng);
            let s = 0.3 * z;
            let xi = x[i] * s.exp();
            if xi >= 1.0 {
                continue; // self-reject: the complement would be non-positive
            }
            let scale = (1.0 - xi) / (1.0 - x[i]);
            let mut y: Vec<f64> = x.iter().map(|v| v * scale).collect();
            y[i] = xi;
            let new = log_target(&TRUE_EXCH, &y);
            // Hastings for this move: `s + (A−2)(ln(1−x_i') − ln(1−x_i))`.
            let hr = s + (A as f64 - 2.0) * ((1.0 - xi).ln() - (1.0 - x[i]).ln());
            if rng.random().ln() < (new - cur) + hr {
                x = y;
                cur = new;
                rw_acc += 1;
            }
            if it >= 20_000 && it % 6 == 0 {
                for k in 0..A {
                    sum[k] += x[k];
                }
                kept += 1;
            }
        }
        assert!(kept > 0, "the reference chain kept no draws");
        assert!(
            rw_acc > 5_000,
            "the reference simplex walk accepted only {rw_acc} of 100000 — it is not exploring"
        );
        let rw: Vec<f64> = sum.iter().map(|s| s / kept as f64).collect();

        let worst = (0..A).map(|k| (prod[k] - rw[k]).abs()).fold(0.0f64, f64::max);
        println!("HR freq: informed {prod:?}\n         blind    {rw:?}\n         worst {worst:.4} ({accepted} / {rw_acc} accepts)");
        let spread = rw.iter().map(|x| (x - 0.25).abs()).fold(0.0f64, f64::max);
        assert!(
            spread > 0.03,
            "the reference posterior π is nearly UNIFORM ({rw:?}) — the fixture carries no signal"
        );
        // ⛔ 0.006, not the reference's 0.02.  Baseline across three seeds reads 0.0010 / 0.0035 /
        //    0.0027; dropping the Hastings reads 0.0084.  At 0.02 this cell could not tell the two
        //    apart at all — it would have been a cell that cannot fail.
        assert!(
            worst < 0.006,
            "the informed freq block-Gibbs and the blind simplex walk disagree by {worst:.4} — the \
             reverse-E-step firewall is not holding"
        );
    }
}
