/**
 * F2.1 — General Time-Reversible (GTR) substitution-model prior +
 * single-component log-Gaussian moves on exchangeabilities and frequencies.
 *
 * GTR (Tavaré 1986, Yang 1994, etc.) parameterises the substitution
 * rate matrix `Q` for a k-letter alphabet as
 *
 *     Q[i][j] = exchangeabilities[(i,j)] · frequencies[j]    (i ≠ j)
 *
 * where `exchangeabilities` is a symmetric length-`k(k-1)/2` vector
 * (upper-triangular flattened in (i, j) lexicographic order) and
 * `frequencies` is a length-`k` simplex.  The diagonal is set by the
 * usual row-sum-to-zero convention.  Q is time-reversible
 * (π_i Q[i][j] = π_j Q[j][i]) — the property that distinguishes GTR
 * from arbitrary Markov substitution models.
 *
 * Both vectors are simplex-valued (positive, sum to 1).  The prior is symmetric
 * Dirichlet(1) (uniform).  The proposal is a SINGLE-COMPONENT log-Gaussian
 * multiplier (LaTeX \secref{subparam}): perturb one component multiplicatively and
 * rescale the rest to keep the unit sum.  This is local, relative (centred on the
 * current value), scale-appropriate for rates spanning orders of magnitude, and
 * never collapses a component onto the simplex boundary — unlike an en-masse
 * Dirichlet resampling, which on a heterogeneous simplex (e.g. LG's exchangeabilities)
 * proposes near-zero components whose Dirichlet density / Hastings ratio diverge.
 *
 * Slot ownership: this term registers the canonical TKF92 slots
 * `'gtr.exchangeabilities'` and `'gtr.frequencies'` in
 * `TKF92_SLOT_SPECS` — the `tkf92ParamsFromState` reader detects them
 * and assembles a fresh `DenseRateMatrix` Q via the GTR formula
 * above.  No runner or kernel changes are needed; the term ships as a
 * pure plugin.
 *
 * Note (DNA / k=4): the standard 6-parameter GTR convention numbers
 * exchangeabilities in lexicographic (i, j) order with i < j: AC, AG,
 * AT, CG, CT, GT — i.e. `exch[0] = r(A,C)`, `exch[1] = r(A,G)`, …,
 * `exch[5] = r(G,T)`.  The order is determined by the natural
 * iteration `for i: for j > i`, which is what `tkf92ParamsFromState`'s
 * GTR fold uses.  Other k follow the same lexicographic convention.
 */
import { Integer, Real } from '../mathutil';
import { LogTargetTerm, ChainState, StateSlot, Operator } from '../priors';
import { RateMatrix } from '../submat';
import { logGamma } from './gamma';

// ============================================================================
// Dirichlet sampling, density, and operator helpers
// ============================================================================

/** Sample from `Γ(shape, scale=1)` via Marsaglia-Tsang (2000).  For
 *  `shape < 1`, uses the boosting trick `X = Y · U^(1/α)` where `Y ~ Γ(α+1, 1)`. */
function sampleGamma(shape: Real, rng: () => number): Real {
    if (!(shape > 0)) throw new Error(`sampleGamma: shape must be positive, got ${shape}`);
    if (shape < 1) {
        const u = Math.max(1e-300, rng());
        return sampleGamma(shape + 1, rng) * Math.pow(u, 1 / shape);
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
            x = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);  // N(0, 1)
            v = 1 + c * x;
        } while (v <= 0);
        v = v * v * v;
        const u = rng();
        if (u < 1 - 0.0331 * x * x * x * x) return d * v;
        if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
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
        s += (alpha[i] - 1) * Math.log(x[i]);
    }
    return s;
}

/** Standard-normal variate (Box-Muller). */
function sampleNormal(rng: () => number): Real {
    const u1 = Math.max(1e-300, rng());
    const u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}
const clampSigma = (s: Real): Real => Math.min(5, Math.max(1e-3, s));

// ============================================================================
// gtrSubstitutionPrior LogTargetTerm
// ============================================================================

export interface GtrSubstitutionPriorOpts {
    /** Alphabet size k (4 for DNA, 20 for protein, 61 for codon, etc.).
     *  Determines the slot lengths: exchangeabilities is k(k-1)/2,
     *  frequencies is k.  Must match the alphabet of `baseParams.sub`
     *  in the chain's `MCMCConfig.params`. */
    alphabetSize: Integer;
    /** Dirichlet prior concentration on exchangeabilities (length
     *  k(k-1)/2).  Default symmetric Dirichlet(1) — uniform on the
     *  simplex.  Larger values concentrate the prior near the centre. */
    exchPriorAlpha?: Real[];
    /** Dirichlet prior on frequencies (length k).  Default symmetric
     *  Dirichlet(1).  Pass the alphabet's empirical frequencies × N
     *  for an informative "+F" prior. */
    freqPriorAlpha?: Real[];
    /** Initial log-space step size σ of the single-component log-Gaussian move on
     *  exchangeabilities (adapted toward ~0.44 acceptance during burn-in).
     *  Default 0.3. */
    exchOpSigma?: Real;
    /** Initial log-space step size σ of the single-component log-Gaussian move on
     *  frequencies.  Default 0.3. */
    freqOpSigma?: Real;
    /** Selection weight of `exchSlide` in the runner's move pool. */
    exchOpWeight?: Real;
    /** Selection weight of `freqSlide` in the runner's move pool. */
    freqOpWeight?: Real;
    /** Fixed starting (exchangeabilities, frequencies) — typically decomposed from
     *  the model's substitution matrix via {@link gtrParamsFromRateMatrix}, so a
     *  `--gtr` chain STARTS at the supplied model (e.g. LG) and samples AROUND it,
     *  rather than from a uniform Dirichlet draw.  When omitted, `sampleInitial`
     *  draws from the prior (the SBC use-case).  Lengths must match k(k-1)/2 and k. */
    init?: { exchangeabilities: Real[]; frequencies: Real[] };
    /** #158 (opt-in): rescale the GTR Q to UNIT expected substitution rate
     *  (−Σ_i π_i Q_ii = 1) so branch lengths are expected-substitutions-per-site
     *  (MrBayes/BAli-Phy convention).  Default `false` ⇒ Q used as constructed
     *  (scale fixed by the exchangeability simplex), behaviour-preserving.  When
     *  true, registers the non-sampled config slot `gtr.normalize = [1]`. */
    normalize?: boolean;
}

/**
 * Single-component log-Gaussian multiplier on a simplex slot (LaTeX
 * \secref{subparam}).  Pick component `i` uniformly, draw `s ~ N(0,σ²)`, set
 * `x_i' = x_i·e^s` (reject if `≥ 1`), and rescale the rest proportionally to
 * restore the unit sum (`x_j' = x_j·(1-x_i')/(1-x_i)`).  Local, relative, and
 * scale-appropriate (a fractional step suits rates spanning orders of magnitude);
 * multiplicative ⇒ never collapses a component onto the simplex boundary (the
 * en-masse-Dirichlet failure mode).  Hastings ratio (the simplex-transform
 * Jacobian, n = #components): `s + (n-2)·[log(1-x_i') - log(1-x_i)]`.  σ is adapted
 * toward ~0.44 acceptance during burn-in.
 */
function makeLogMultiplierSimplexOperator(
    name: string, slotName: string, sigma0: Real, weight: Real,
): Operator {
    let sigma = sigma0;
    return {
        name,
        constraints: { preserves: [] },
        weight,
        propose: (state: ChainState, rng) => {
            const slot = state.extra.get(slotName);
            if (!slot) {
                throw new Error(`${name}: slot '${slotName}' not in state.extra`);
            }
            const x = (slot.value as Real[]).slice();
            const n = x.length;
            if (n < 2) return { proposed: state, logHR: -Infinity };   // 1-simplex is fixed at [1]
            const i = Math.min(n - 1, Math.floor(rng() * n));
            const xiOld = x[i];
            const s = sigma * sampleNormal(rng);
            const xiNew = xiOld * Math.exp(s);
            if (!(xiNew < 1)) return { proposed: state, logHR: -Infinity };   // out of support → reject
            const g = (1 - xiNew) / (1 - xiOld);
            for (let j = 0; j < n; j++) x[j] = j === i ? xiNew : x[j] * g;
            const patched = new Map(state.extra);
            patched.set(slotName, { kind: 'RealArray', value: x });
            return {
                proposed: { history: state.history, extra: patched },
                logHR: s + (n - 2) * (Math.log(1 - xiNew) - Math.log(1 - xiOld)),
            };
        },
        adapt: (a) => { sigma = clampSigma(sigma * Math.exp(a.acceptanceRate - 0.44)); },
    };
}

/**
 * Build a `LogTargetTerm` for the GTR substitution model: owns
 * canonical slots `'gtr.exchangeabilities'` and `'gtr.frequencies'`
 * and registers single-component log-Gaussian operators on each.  The
 * `tkf92ParamsFromState` reader (in `ts/tkf.ts`) detects the slot
 * pair and folds them into a fresh `DenseRateMatrix` whose entries
 * are `Q[i][j] = exch[(i,j)] · π[j]` for i ≠ j.
 *
 * Default priors: symmetric Dirichlet(1, 1, …, 1) on both vectors
 * (uniform on the simplex).  For an informative "+F" frequency prior,
 * pass `freqPriorAlpha = empiricalFreq.map(p => N * p)` where N is the
 * effective sample size.
 */
/**
 * Decompose a (reversible) rate matrix into the GTR slot form for SEEDING a
 * `gtrSubstitutionPrior` (so a `--gtr` chain starts at the model, e.g. LG, not a
 * uniform Dirichlet draw — substitution rates seeded from sensible values like
 * every other piece of chain state).  Returns `exchangeabilities` (the symmetric
 * `S_ij = Q_ij / π_j`, flattened upper-triangle in lexicographic order, RENORMALISED
 * to a simplex — the spec's exchangeability convention) and `frequencies` (= π).
 *
 * The overall scale dropped by the simplex normalisation (the sum Σ_{i<j} S_ij,
 * ≈ 194 for LG) is absorbed by branch lengths — the RELATIVE rates are preserved
 * EXACTLY (verified: a GTR Q rebuilt from this matches LG to machine precision up
 * to the single scale), so the GTR parameterisation reaches LG; this is purely the
 * starting point, not a reachability constraint.  For a mixture rate matrix the
 * class-weighted representative dense Q (`getRepresentativeDense`) is decomposed.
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

export function gtrSubstitutionPrior(opts: GtrSubstitutionPriorOpts): LogTargetTerm {
    const k = opts.alphabetSize;
    if (!(k >= 2) || !Number.isInteger(k)) {
        throw new Error(`gtrSubstitutionPrior: alphabetSize must be an integer ≥ 2, got ${k}`);
    }
    const numExch = (k * (k - 1)) / 2;

    const exchPriorAlpha = opts.exchPriorAlpha ?? new Array(numExch).fill(1);
    const freqPriorAlpha = opts.freqPriorAlpha ?? new Array(k).fill(1);

    if (exchPriorAlpha.length !== numExch) {
        throw new Error(
            `gtrSubstitutionPrior: exchPriorAlpha must have length k(k-1)/2 = ${numExch} for k=${k}, got ${exchPriorAlpha.length}`,
        );
    }
    if (freqPriorAlpha.length !== k) {
        throw new Error(
            `gtrSubstitutionPrior: freqPriorAlpha must have length k=${k}, got ${freqPriorAlpha.length}`,
        );
    }
    for (const a of exchPriorAlpha) {
        if (!(a > 0)) throw new Error(`gtrSubstitutionPrior: exchPriorAlpha entries must be > 0`);
    }
    for (const a of freqPriorAlpha) {
        if (!(a > 0)) throw new Error(`gtrSubstitutionPrior: freqPriorAlpha entries must be > 0`);
    }
    if (opts.init) {
        if (opts.init.exchangeabilities.length !== numExch) {
            throw new Error(`gtrSubstitutionPrior.init: exchangeabilities must have length k(k-1)/2 = ${numExch} for k=${k}, got ${opts.init.exchangeabilities.length}`);
        }
        if (opts.init.frequencies.length !== k) {
            throw new Error(`gtrSubstitutionPrior.init: frequencies must have length k=${k}, got ${opts.init.frequencies.length}`);
        }
    }

    const exchSigma = opts.exchOpSigma ?? 0.3;
    const freqSigma = opts.freqOpSigma ?? 0.3;
    const exchWeight = opts.exchOpWeight ?? 1;
    const freqWeight = opts.freqOpWeight ?? 1;
    // #163: unit-expected-rate normalization is now the DEFAULT (\secref{paramprior},
    // \secref{subparam}).  Without it the assembled Q = ρ·π is pinned by the
    // exchangeability simplex to expected rate ≈1/binom(|A|,2) (≈0.005 for protein),
    // mismatching branch lengths calibrated for rate 1 — e.g. seeding from LG gave a
    // Q running 194× too slow (−1488 nats at the warm-start).  Normalizing to unit
    // rate makes the seed reproduce LG exactly and carries absolute scale in branch
    // lengths (MrBayes/BEAST convention).  Disable with `--no-gtr-normalize` for
    // experiments.  The config slot is ALWAYS produced (value 1 = normalize, 0 = not)
    // so the fold reads an explicit choice rather than defaulting.
    const normalize = opts.normalize ?? true;

    const stateSchema = [
        { slotName: 'gtr.exchangeabilities', kind: 'RealArray' },
        { slotName: 'gtr.frequencies', kind: 'RealArray' },
        { slotName: 'gtr.normalize', kind: 'RealArray' },
    ];

    return {
        name: 'gtrSubstitutionPrior',
        stateSchema,
        requiredConstraints: {},
        sampleInitial: (rng) => {
            const m = new Map<string, StateSlot>();
            // Seed from the model (opts.init) when provided — the chain starts at
            // e.g. LG and samples around it; else draw from the prior (SBC).
            m.set('gtr.exchangeabilities', { kind: 'RealArray', value: opts.init ? [...opts.init.exchangeabilities] : sampleDirichlet(exchPriorAlpha, rng) });
            m.set('gtr.frequencies',       { kind: 'RealArray', value: opts.init ? [...opts.init.frequencies] : sampleDirichlet(freqPriorAlpha, rng) });
            m.set('gtr.normalize', { kind: 'RealArray', value: [normalize ? 1 : 0] });
            return m;
        },
        logProb: (state: ChainState) => {
            const xchSlot = state.extra.get('gtr.exchangeabilities');
            const freqSlot = state.extra.get('gtr.frequencies');
            if (!xchSlot || !freqSlot) return 0;
            return logDirichletDensity(xchSlot.value as Real[], exchPriorAlpha)
                 + logDirichletDensity(freqSlot.value as Real[], freqPriorAlpha);
        },
        operators: [
            makeLogMultiplierSimplexOperator('exchSlide', 'gtr.exchangeabilities', exchSigma, exchWeight),
            makeLogMultiplierSimplexOperator('freqSlide', 'gtr.frequencies',       freqSigma, freqWeight),
        ],
    };
}
