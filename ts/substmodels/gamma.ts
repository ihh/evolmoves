/**
 * IID discretized-Γ rate mixture term (Yang 1994, *Mol Biol Evol*
 * 11(5): 728-744 — "Maximum likelihood phylogenetic estimation from
 * DNA sequences with variable rates over sites").
 *
 * Each MSA column carries a hidden rate multiplier `r_c` drawn iid
 * from a discretized Γ(α, 1/α) distribution with K equal-area bins
 * (mean = 1 by construction).  Encoded structurally as a
 * `BlockyRateMatrix` of K blocks on an augmented alphabet `K × |A|`,
 * each block being `Q · r_k`; the Felsenstein column DP automatically
 * sums over the K rate categories via the per-column partial
 * observation map (`invertObservedSym`) and the block-aware inner
 * loop (`O(K · |A|²)` per branch per column).  No bespoke
 * "rate-mixture mode" in the likelihood factory — the registry-based
 * `tkf92ParamsFromState` reader (see `ts/tkf.ts`) detects the
 * `rates.gammaAlpha` + `rates.gammaK` slot pair and assembles the
 * blocky Q from the user's `baseParams.sub`.
 *
 * Note on MSA-sampling structural benefit: highly conserved columns
 * (low inter-leaf diversity) accumulate posterior mass on the
 * low-rate categories of the mixture, raising their per-column
 * likelihood contribution.  This makes them effective "pins" for
 * alignment-sampling moves — reshape proposals that disrupt the
 * column-leaf assignment at a conserved column pay a high
 * likelihood penalty, so MCMC naturally treats them as anchors
 * without any heuristic annotation.
 */
import { Integer, Real , Util } from '../mathutil';
import { LogTargetTerm, ChainState, StateSlot, EffectClass } from '../priors';
import { type Move } from '../moves/move';
import { paramSlideDescriptor, type MoveDescriptor } from '../moves/move-descriptor';

// ============================================================================
// Γ function and regularized lower incomplete Γ (Numerical Recipes §6.2)
// ============================================================================

/** Stirling-Lanczos approximation to ln Γ(z) for z > 0.  Accurate to
 *  ~1e-14 over the range relevant to phylogenetic α (~0.05 to 50).
 *  Exported for reuse by other substitution-model terms (e.g.
 *  `ts/substmodels/gtr.ts` needs it for log-Dirichlet densities). */
export function logGamma(z: Real): Real {
    const p = [
        0.99999999999980993, 676.5203681218851, -1259.1392167224028,
        771.32342877765313, -176.61502916214059, 12.507343278686905,
        -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
    ];
    const g = 7;
    if (z < 0.5) {
        // Reflection: Γ(z) Γ(1-z) = π / sin(πz)
        return Util.log(Math.PI / Util.sin(Math.PI * z)) - logGamma(1 - z);
    }
    z -= 1;
    let x = p[0];
    for (let i = 1; i < g + 2; i++) x += p[i] / (z + i);
    const t = z + g + 0.5;
    return 0.5 * Util.log(2 * Math.PI) + (z + 0.5) * Util.log(t) - t + Util.log(x);
}

/** Regularized lower incomplete Γ function `P(a, x) = γ(a, x) / Γ(a)`,
 *  computed via series expansion for `x < a + 1` and continued
 *  fraction for `x ≥ a + 1` (Numerical Recipes §6.2 `gammp`). */
export function regularizedLowerIncompleteGamma(a: Real, x: Real): Real {
    if (a <= 0 || x < 0) {
        throw new Error(`regularizedLowerIncompleteGamma: need a > 0 and x ≥ 0, got a=${a} x=${x}`);
    }
    if (x === 0) return 0;
    const gln = logGamma(a);
    if (x < a + 1) {
        // Series.
        let ap = a;
        let sum = 1 / a;
        let term = sum;
        for (let n = 1; n <= 200; n++) {
            ap += 1;
            term *= x / ap;
            sum += term;
            if (Math.abs(term) < Math.abs(sum) * 1e-15) {
                return sum * Util.exp(-x + a * Util.log(x) - gln);
            }
        }
        return sum * Util.exp(-x + a * Util.log(x) - gln);
    } else {
        // Continued fraction (Lentz's method).
        const FPMIN = 1e-300;
        let b = x + 1 - a;
        let c = 1 / FPMIN;
        let d = 1 / b;
        let h = d;
        for (let i = 1; i <= 200; i++) {
            const an = -i * (i - a);
            b += 2;
            d = an * d + b;
            if (Math.abs(d) < FPMIN) d = FPMIN;
            c = b + an / c;
            if (Math.abs(c) < FPMIN) c = FPMIN;
            d = 1 / d;
            const delta = d * c;
            h *= delta;
            if (Math.abs(delta - 1) < 1e-15) break;
        }
        return 1 - h * Util.exp(-x + a * Util.log(x) - gln);
    }
}

/** Inverse of `regularizedLowerIncompleteGamma(a, ·)` — finds `x ≥ 0`
 *  such that `P(a, x) = p`, by a GEOMETRIC bracket (double up, then halve
 *  down) and a RELATIVE stop condition.  Mirrored operation-for-operation
 *  by `rust/src/numerics/gamma.rs inv_reg_lower_inc_gamma`.
 *
 *  The stop condition is relative — `hi − lo < 1e-14·lo` — and the bracket
 *  geometric, because the root behaves like `(p·a·Γ(a))^(1/a)` and so spans
 *  the whole exponent range as `a → 0`: at `a = 0.02, p = 0.0625` it is
 *  `1.2e-58`.  The previous ABSOLUTE condition `hi − lo < 1e-14·(1+|mid|)`
 *  was satisfied as soon as the bracket was narrower than ~1e-14 in
 *  absolute terms, so for any root far below that it returned the bracket
 *  MIDPOINT — and since `lo` started at 0, the first few `p` values of a
 *  `yangGammaRates` grid all returned the SAME number (`yangGammaRates(8,
 *  0.02)` gave FOUR bit-identical rates where the true values span
 *  `1.2e-58 … 2.2e-16`).  The 80-iteration cap was equally binding:
 *  arithmetic bisection of `[0,1]` bottoms out at `2⁻⁸⁰ ≈ 8e-25`, so no
 *  iteration count could have reached `1e-58`.
 *
 *  Halving `hi` until `P(a,lo) < p` makes the initial bracket ratio exactly
 *  2, after which arithmetic bisection is already relative (each step
 *  halves `(hi−lo)/lo`), so ~47 of the 80 iterations suffice at any `a`.
 *  Measured ≤ 4.8e-14 relative for every `(α,K)` with `α ∈ [0.01, 5]`
 *  against 60-digit mpmath; see
 *  doc/findings/tkf91-gamma-reformulation-2026-11-20.md. */
export function inverseRegularizedLowerIncompleteGamma(a: Real, p: Real): Real {
    if (p <= 0) return 0;
    if (p >= 1) return Infinity;
    // Bracket geometrically: grow `hi` above the root, then shrink `lo` below it.
    let hi = Math.max(1, 2 * a);
    while (regularizedLowerIncompleteGamma(a, hi) < p) hi *= 2;
    let lo = hi;
    while (regularizedLowerIncompleteGamma(a, lo) >= p) {
        hi = lo;
        lo *= 0.5;
    }
    // Now `P(a,lo) < p ≤ P(a,hi)` with `hi === 2*lo`.
    for (let iter = 0; iter < 80; iter++) {
        if (hi - lo < 1e-14 * lo) break;
        const mid = 0.5 * (lo + hi);
        if (regularizedLowerIncompleteGamma(a, mid) < p) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

// ============================================================================
// Yang 1994 discretized Γ rates
// ============================================================================

/**
 * Yang 1994 median-method discretized-Γ rate categories.  Returns K
 * positive rates with mean exactly 1 (post-discretization
 * renormalisation).  K=1 ⇒ `[1.0]` (degenerate single-rate case).
 *
 * Method: split the Γ(α, 1/α) distribution (mean = 1) into K equal-
 * area bins; for each bin `k` (0-indexed), the representative rate is
 * the (`(k + 0.5)/K`)-quantile of the underlying Γ.  Post-rescale by
 * the sample mean so the K rates have arithmetic mean exactly 1.
 */
export function yangGammaRates(K: Integer, alpha: Real): Real[] {
    if (!(K >= 1) || !Number.isInteger(K)) {
        throw new Error(`yangGammaRates: K must be an integer ≥ 1, got ${K}`);
    }
    if (!(alpha > 0) || !Number.isFinite(alpha)) {
        throw new Error(`yangGammaRates: alpha must be positive finite, got ${alpha}`);
    }
    if (K === 1) return [1.0];
    // Γ(α, β=1/α) has mean αβ = 1 and rate parameter 1/β = α.  If
    // X ~ Γ(α, β=1/α) then α·X ~ Γ(α, β=1) (standard Γ with rate 1),
    // so the p-quantile of X is `Γ⁻¹_std(p) / α`.
    const rates: Real[] = new Array(K);
    for (let k = 0; k < K; k++) {
        const p = (k + 0.5) / K;
        const stdQuantile = inverseRegularizedLowerIncompleteGamma(alpha, p);
        rates[k] = stdQuantile / alpha;
    }
    // Renormalise to mean exactly 1.  The median method has small bias
    // that the rescale removes (Yang 1994 §3.1 footnote).
    const meanRate = rates.reduce((s, r) => s + r, 0) / K;
    return rates.map(r => r / meanRate);
}

/**
 * Yang 1994 **mean-method** discretized-Γ rate categories (the quantile-MEANS,
 * NOT the median-method {@link yangGammaRates}).  Returns K positive rates with
 * mean exactly 1; `K = 1 ⇒ [1.0]` EXACTLY (the degenerate single-rate case, so
 * every dynfield Γ+I rate axis reduces bit-identically at K=1).
 *
 * Method (Yang 1995 §"mean of each category"): split Γ(α, β=1/α) (mean 1) into K
 * equal-mass bins, and take the bin *conditional mean* `E[X | bin_k]` as the
 * representative rate — not the bin *median* (the `(k+0.5)/K` quantile) that
 * {@link yangGammaRates} uses.  The mean method removes the median method's tail
 * under-representation, so the two axes B/C see the correct rate spread.
 *
 * Closed form: with X ~ Γ(α, r=α), `∫_a^b x·f(x) dx = (α/r)·[P(α+1, r·b) − P(α+1,
 * r·a)]`; at r=α the `α/r` factor is 1, so
 *   `E[X | bin_k] = K·[P(α+1, x_k) − P(α+1, x_{k−1})]`,
 * where `x_k = Γ⁻¹_std(α, k/K)` are the equal-mass cut-points (α·c_k on the X-scale).
 * The K bin-means already average to 1 (`Σ_k E[X|bin_k]·(1/K) = E[X] = 1`); a final
 * mean-1 rescale is a machine-precision no-op guard.
 */
export function yangGammaBinMeans(K: Integer, alpha: Real): Real[] {
    if (!(K >= 1) || !Number.isInteger(K)) {
        throw new Error(`yangGammaBinMeans: K must be an integer ≥ 1, got ${K}`);
    }
    if (!(alpha > 0) || !Number.isFinite(alpha)) {
        throw new Error(`yangGammaBinMeans: alpha must be positive finite, got ${alpha}`);
    }
    if (K === 1) return [1.0];
    // Equal-mass cut-points on the std-Γ(α,1) scale: x_k = Γ⁻¹_std(α, k/K) = α·c_k.
    // x_0 = 0, x_K = +∞ (P(α+1, +∞) = 1); represent the tail bin analytically.
    const cut: Real[] = new Array(K + 1);
    cut[0] = 0;
    for (let k = 1; k < K; k++) cut[k] = inverseRegularizedLowerIncompleteGamma(alpha, k / K);
    // P(α+1, x_k) at each finite cut-point; the K-th (∞) is exactly 1.
    const Pcum: Real[] = new Array(K + 1);
    Pcum[0] = 0;
    for (let k = 1; k < K; k++) Pcum[k] = regularizedLowerIncompleteGamma(alpha + 1, cut[k]);
    Pcum[K] = 1;
    const rates: Real[] = new Array(K);
    for (let k = 0; k < K; k++) rates[k] = K * (Pcum[k + 1] - Pcum[k]);
    // Mean-1 rescale (analytic mean is 1; this only sweeps up incomplete-Γ round-off).
    const meanRate = rates.reduce((s, r) => s + r, 0) / K;
    return rates.map((r) => r / meanRate);
}

// ============================================================================
// `gammaIidRateMixture` LogTargetTerm
// ============================================================================

/** Prior on the Γ shape `α`.  `exp` is the typical informative default
 *  (concentrated at 0 with mean 1); `lognormal` is broader and more
 *  symmetric in log-space, often preferred for non-informative settings. */
export type GammaAlphaPrior =
    | { kind: 'exp'; rate: Real }
    | { kind: 'lognormal'; mu: Real; sigma: Real };

export interface GammaIidRateMixtureOpts {
    /** Number of rate categories.  Fixed for the chain's lifetime.  4 is
     *  the standard choice for phylogenetic ML/Bayesian work; 8 gives
     *  modestly tighter posterior on α but at K× the per-column DP cost. */
    K: Integer;
    /** Prior on α.  Defaults to Exp(1) (mean α = 1 ⇒ approximately uniform
     *  per-category rate, no informative concentration). */
    alphaPrior?: GammaAlphaPrior;
    /** Std-dev (in log-scale) of the symmetric Gaussian random walk on
     *  log α used by the `alphaSlide` operator.  0.3 is a reasonable
     *  starting point; tune via acceptance rate. */
    alphaSlideSigma?: Real;
    /** Selection weight of the `alphaSlide` operator in the runner's move
     *  pool (default 1). */
    alphaOpWeight?: Real;
}

/** Standard-normal random variate via Box-Muller from two uniforms. */
function sampleNormal(rng: () => number): Real {
    const u1 = Math.max(1e-300, rng());
    const u2 = rng();
    return Math.sqrt(-2 * Util.log(u1)) * Util.cos(2 * Math.PI * u2);
}

/** Log-density of `α` under the prior. */
function logAlphaPrior(alpha: Real, prior: GammaAlphaPrior): Real {
    if (!(alpha > 0)) return -Infinity;
    switch (prior.kind) {
        case 'exp':
            return Util.log(prior.rate) - prior.rate * alpha;
        case 'lognormal': {
            const la = Util.log(alpha);
            return -la - Util.log(prior.sigma) - 0.5 * Util.log(2 * Math.PI)
                 - ((la - prior.mu) ** 2) / (2 * prior.sigma ** 2);
        }
    }
}

/** Initial α draw from the prior (used by `sampleInitial`). */
function sampleAlpha(rng: () => number, prior: GammaAlphaPrior): Real {
    switch (prior.kind) {
        case 'exp': {
            const u = Math.max(1e-300, rng());
            return -Util.log(u) / prior.rate;
        }
        case 'lognormal':
            return Util.exp(prior.mu + prior.sigma * sampleNormal(rng));
    }
}

const GAMMA_ALPHA_SLOT = 'rates.gammaAlpha';

/** Log-scale Gaussian random-walk Metropolis slide on the Γ shape `α`.  A `Move`
 *  (not a factory closure) so the captured slide width `sigma` is an inspectable
 *  `readonly` field, not opaque closure state.  Non-adapting (fixed `sigma`), so it
 *  carries no serializeState.  `propose` is byte-identical to the prior closure form
 *  (one `sampleNormal(rng)` draw; log-transform Jacobian `log(α'/α)`). */
class GammaAlphaSlideOperator implements Move {
    readonly name = 'alphaSlide';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly kind = 'mh' as const;
    readonly descriptor: MoveDescriptor;
    constructor(private readonly sigma: Real, readonly weight: Real) {
        this.descriptor = paramSlideDescriptor({
            name: this.name, cliFlag: '--weight-gamma-alpha', weightKey: 'weightGammaAlpha', label: 'Γ shape α',
            summary: 'Log-scale Gaussian random-walk Metropolis slide on the discretized-Γ rate-mixture shape α.',
            owner: 'gamma', db: 'sbc-validated', adapts: false,
        });
    }
    propose(state: ChainState, rng: () => number): { proposed: ChainState; logHR: Real } {
        const slot = state.extra.get(GAMMA_ALPHA_SLOT);
        if (!slot) {
            throw new Error(
                'gammaIidRateMixture.alphaSlide: rates.gammaAlpha slot not in state.extra',
            );
        }
        const curAlpha = (slot.value as Real[])[0];
        // Log-scale Gaussian random walk: log α' = log α + σ · z.
        const newAlpha = curAlpha * Util.exp(this.sigma * sampleNormal(rng));
        const patched = new Map(state.extra);
        patched.set(GAMMA_ALPHA_SLOT, { kind: 'RealArray', value: [newAlpha] });
        return {
            proposed: { history: state.history, extra: patched },
            // Jacobian of the log transform: q(α|α')/q(α'|α) = α'/α
            // because q is symmetric in log-space and dα'/dα = α'/α.
            logHR: Util.log(newAlpha / curAlpha),
        };
    }
}

/**
 * Build a `LogTargetTerm` that adds an IID discretized-Γ rate mixture
 * to a TKF92 chain.  Owns canonical slots `rates.gammaAlpha` (shape α,
 * sampled) and `rates.gammaK` (number of categories, fixed).  The
 * `tkf92ParamsFromState` reader (in `ts/tkf.ts`) detects the pair and
 * assembles a `BlockyRateMatrix` of K rate-scaled copies of
 * `baseParams.sub`; the Felsenstein column DP marginalises the
 * rate category via the partial-observation map (`A` at a tip
 * broadcasts to `(A, 0), (A, 1), …, (A, K-1)`).
 */
export function gammaIidRateMixture(opts: GammaIidRateMixtureOpts): LogTargetTerm {
    const K = opts.K;
    if (!(K >= 1) || !Number.isInteger(K)) {
        throw new Error(`gammaIidRateMixture: K must be an integer ≥ 1, got ${K}`);
    }
    const alphaPrior = opts.alphaPrior ?? { kind: 'exp', rate: 1 };
    const sigma = opts.alphaSlideSigma ?? 0.3;
    const opWeight = opts.alphaOpWeight ?? 1;
    return {
        name: 'gammaIidRateMixture',
        stateSchema: [
            { slotName: 'rates.gammaAlpha', kind: 'RealArray' },
            { slotName: 'rates.gammaK', kind: 'RealArray' },
        ],
        requiredConstraints: {},
        sampleInitial: (rng) => {
            const alpha = sampleAlpha(rng, alphaPrior);
            const m = new Map<string, StateSlot>();
            m.set('rates.gammaAlpha', { kind: 'RealArray', value: [alpha] });
            m.set('rates.gammaK', { kind: 'RealArray', value: [K] });
            return m;
        },
        logProb: (state: ChainState) => {
            const slot = state.extra.get('rates.gammaAlpha');
            if (!slot) return 0;
            return logAlphaPrior((slot.value as Real[])[0], alphaPrior);
        },
        operators: [new GammaAlphaSlideOperator(sigma, opWeight)],
    };
}
