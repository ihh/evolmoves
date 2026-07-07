/**
 * F2.1 — General Time-Reversible (GTR) substitution-model parameterisation:
 * Dirichlet sampling/density helpers and the model→slot decomposition used to
 * SEED a GTR chain.  The GTR resampling MOVES themselves are the data-informed
 * Holmes-Rubin block-Gibbs operators in `./gtr-blockgibbs.ts`
 * (`\secref{subparamgibbs}`) — the single-component log-Gaussian simplex moves
 * that used to live here were retired once the block-Gibbs moves proved
 * strictly more efficient (ts/experiments/diag-hr-essbench.ts).
 *
 * GTR (Tavaré 1986, Yang 1994) parameterises the rate matrix `Q` for a k-letter
 * alphabet as
 *
 *     Q[i][j] = exchangeabilities[(i,j)] · frequencies[j]    (i ≠ j)
 *
 * where `exchangeabilities` is a symmetric length-`k(k-1)/2` vector
 * (upper-triangular flattened in (i, j) lexicographic order) and `frequencies`
 * is a length-`k` simplex; the diagonal follows the row-sum-to-zero convention.
 * Q is time-reversible (π_i Q[i][j] = π_j Q[j][i]) — the property that
 * distinguishes GTR from arbitrary Markov substitution models.  The canonical
 * slots `'gtr.exchangeabilities'` / `'gtr.frequencies'` are read by
 * `tkf92ParamsFromState` (in `ts/tkf.ts`), which assembles a fresh
 * `DenseRateMatrix` Q via the formula above.
 *
 * Note (DNA / k=4): the standard 6-parameter GTR convention numbers
 * exchangeabilities in lexicographic (i, j) order with i < j: AC, AG, AT, CG,
 * CT, GT — i.e. `exch[0] = r(A,C)`, `exch[1] = r(A,G)`, …, `exch[5] = r(G,T)`.
 * The order is determined by the natural iteration `for i: for j > i`, which is
 * what `tkf92ParamsFromState`'s GTR fold uses.  Other k follow the same convention.
 */
import { Real , Util } from '../mathutil';
import { RateMatrix } from '../submat';
import { logGamma } from './gamma';

// ============================================================================
// Dirichlet sampling + density helpers (used by the block-Gibbs GTR moves)
// ============================================================================

/** Sample from `Γ(shape, scale=1)` via Marsaglia-Tsang (2000).  For
 *  `shape < 1`, uses the boosting trick `X = Y · U^(1/α)` where `Y ~ Γ(α+1, 1)`. */
function sampleGamma(shape: Real, rng: () => number): Real {
    if (!(shape > 0)) throw new Error(`sampleGamma: shape must be positive, got ${shape}`);
    if (shape < 1) {
        const u = Math.max(1e-300, rng());
        return sampleGamma(shape + 1, rng) * Util.pow(u, 1 / shape);
    }
    // Marsaglia-Tsang for shape ≥ 1.
    const d = shape - 1 / 3;
    const c = 1 / Math.sqrt(9 * d);
    // Most iterations exit on the first test; the loop is bounded in
    // expectation by ~2 trials independent of shape.
    while (true) {
        let x: Real;
        let v: Real;
        do {
            const u1 = Math.max(1e-300, rng());
            const u2 = rng();
            x = Math.sqrt(-2 * Util.log(u1)) * Util.cos(2 * Math.PI * u2);  // N(0, 1)
            v = 1 + c * x;
        } while (v <= 0);
        v = v * v * v;
        const u = rng();
        if (u < 1 - 0.0331 * x * x * x * x) return d * v;
        if (Util.log(u) < 0.5 * x * x + d * (1 - v + Util.log(v))) return d * v;
    }
}

/** Sample from `Dirichlet(alpha)` (length-k simplex).  Standard
 *  Γ-divide-by-sum construction. */
export function sampleDirichlet(alpha: Real[], rng: () => number): Real[] {
    const draws = alpha.map(a => sampleGamma(a, rng));
    const s = draws.reduce((acc, v) => acc + v, 0);
    return draws.map(v => v / s);
}

/** Log density of `Dirichlet(alpha)` at `x`.  Returns `-Infinity` for
 *  invalid `x` (negative entry or zero entry against `alpha_i > 1`). */
export function logDirichletDensity(x: Real[], alpha: Real[]): Real {
    if (x.length !== alpha.length) {
        throw new Error(`logDirichletDensity: length mismatch (x=${x.length}, alpha=${alpha.length})`);
    }
    let sumAlpha = 0;
    for (const a of alpha) sumAlpha += a;
    // ln B(α) = Σ ln Γ(α_i) − ln Γ(Σ α_i)
    let logB = -logGamma(sumAlpha);
    for (const a of alpha) logB += logGamma(a);
    let s = -logB;
    for (let i = 0; i < x.length; i++) {
        if (x[i] <= 0) {
            // Boundary: the density is degenerate.  `Dirichlet(α_i > 1)`
            // has zero density at 0; `α_i ≤ 1` may have an integrable
            // singularity, but our log-Dirichlet walk never produces
            // exact zeros, so the safe answer here is -Infinity.
            return -Infinity;
        }
        // For a sub-1 pseudocount (α_i < 1) the (α_i−1)·log(x) term diverges to +∞ as x→0⁺ (the
        // integrable boundary singularity); clamp x to a small floor so a near-degenerate proposed
        // point can't spuriously spike the density (α_i ≥ 1 unaffected).  See the Dirichlet audit.
        const xi = alpha[i] < 1 ? Math.max(x[i], 1e-12) : x[i];
        s += (alpha[i] - 1) * Util.log(xi);
    }
    return s;
}

/**
 * Decompose a (reversible) rate matrix into the GTR slot form for SEEDING a GTR
 * chain (so a `--gtr` chain starts at the supplied model, e.g. LG, not a uniform
 * Dirichlet draw — substitution rates seeded from sensible values like every other
 * piece of chain state).  Returns `exchangeabilities` (the symmetric
 * `S_ij = Q_ij / π_j`, flattened upper-triangle in lexicographic order, RENORMALISED
 * to a simplex — the spec's exchangeability convention) and `frequencies` (= π).
 *
 * The overall scale dropped by the simplex normalisation (the sum Σ_{i<j} S_ij,
 * ≈ 194 for LG) is absorbed by the unit-rate Q-fold + branch lengths — the RELATIVE
 * rates are preserved EXACTLY (verified: a GTR Q rebuilt from this matches LG to
 * machine precision up to the single scale), so the GTR parameterisation reaches LG;
 * this is purely the starting point, not a reachability constraint.  For a mixture
 * rate matrix the class-weighted representative dense Q (`getRepresentativeDense`)
 * is decomposed.
 */
export function gtrParamsFromRateMatrix(sub: RateMatrix): { exchangeabilities: Real[]; frequencies: Real[] } {
    const dense = sub.getRepresentativeDense();
    const k = dense.getSize();
    const M = dense.getMatrix();
    const pi = dense.getEqmProbs();
    const exch: Real[] = [];
    for (let i = 0; i < k; i++) {
        for (let j = i + 1; j < k; j++) {
            // S_ij = Q_ij/π_j (= Q_ji/π_i for a reversible Q); symmetrise to be
            // robust to a slightly non-reversible input (exact for reversible).
            const sij = (M.get([i, j]) as Real) / pi[j];
            const sji = (M.get([j, i]) as Real) / pi[i];
            exch.push(0.5 * (sij + sji));
        }
    }
    const Z = exch.reduce((a, b) => a + b, 0);
    if (!(Z > 0)) {
        throw new Error('gtrParamsFromRateMatrix: non-positive exchangeability sum (degenerate rate matrix)');
    }
    return { exchangeabilities: exch.map((e) => e / Z), frequencies: pi.map((p) => p) };
}
