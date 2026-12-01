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
}
