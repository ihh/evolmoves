/**
 * F2.1 — General Time-Reversible (GTR) substitution-model prior +
 * Dirichlet-walk operators on exchangeabilities and frequencies.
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
 * Both vectors are simplex-valued (positive, sum to 1) — the natural
 * prior is symmetric Dirichlet; the natural proposal is a concentration-
 * parameterised Dirichlet random walk centred at the current vector
 * (Lartillot & Philippe 2004 / BAli-Phy style).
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

/** Concentration-parameterised Dirichlet random-walk proposal on the
 *  simplex.  Propose `x' ~ Dirichlet(c · x)`; higher `c` ⇒ smaller
 *  step.  Returns `[newX, logHR]` where `logHR = log q(x|x') − log q(x'|x)`
 *  is the proposal Hastings ratio. */
function dirichletRandomWalk(
    current: Real[], concentration: Real, rng: () => number,
): { proposed: Real[]; logHR: Real } {
    const forwardAlpha = current.map(v => concentration * v);
    const proposed = sampleDirichlet(forwardAlpha, rng);
    const reverseAlpha = proposed.map(v => concentration * v);
    const logHR = logDirichletDensity(current, reverseAlpha)
                - logDirichletDensity(proposed, forwardAlpha);
    return { proposed, logHR };
}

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
    /** Concentration of the Dirichlet RW proposal on exchangeabilities.
     *  Higher = smaller step.  Default 100 (BAli-Phy-like). */
    exchOpConcentration?: Real;
    /** Concentration of the Dirichlet RW proposal on frequencies.
     *  Default 100. */
    freqOpConcentration?: Real;
    /** Selection weight of `exchSlide` in the runner's move pool. */
    exchOpWeight?: Real;
    /** Selection weight of `freqSlide` in the runner's move pool. */
    freqOpWeight?: Real;
    /** #158 (opt-in): rescale the GTR Q to UNIT expected substitution rate
     *  (−Σ_i π_i Q_ii = 1) so branch lengths are expected-substitutions-per-site
     *  (MrBayes/BAli-Phy convention).  Default `false` ⇒ Q used as constructed
     *  (scale fixed by the exchangeability simplex), behaviour-preserving.  When
     *  true, registers the non-sampled config slot `gtr.normalize = [1]`. */
    normalize?: boolean;
}

function makeDirichletSlideOperator(
    name: string, slotName: string, concentration: Real, weight: Real,
): Operator {
    return {
        name,
        constraints: { preserves: [] },
        weight,
        propose: (state: ChainState, rng) => {
            const slot = state.extra.get(slotName);
            if (!slot) {
                throw new Error(`${name}: slot '${slotName}' not in state.extra`);
            }
            const cur = slot.value as Real[];
            const { proposed, logHR } = dirichletRandomWalk(cur, concentration, rng);
            const patched = new Map(state.extra);
            patched.set(slotName, { kind: 'RealArray', value: proposed });
            return {
                proposed: { history: state.history, extra: patched },
                logHR,
            };
        },
    };
}

/**
 * Build a `LogTargetTerm` for the GTR substitution model: owns
 * canonical slots `'gtr.exchangeabilities'` and `'gtr.frequencies'`
 * and registers Dirichlet-walk operators on each.  The
 * `tkf92ParamsFromState` reader (in `ts/tkf.ts`) detects the slot
 * pair and folds them into a fresh `DenseRateMatrix` whose entries
 * are `Q[i][j] = exch[(i,j)] · π[j]` for i ≠ j.
 *
 * Default priors: symmetric Dirichlet(1, 1, …, 1) on both vectors
 * (uniform on the simplex).  For an informative "+F" frequency prior,
 * pass `freqPriorAlpha = empiricalFreq.map(p => N * p)` where N is the
 * effective sample size.
 */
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

    const exchConc = opts.exchOpConcentration ?? 100;
    const freqConc = opts.freqOpConcentration ?? 100;
    const exchWeight = opts.exchOpWeight ?? 1;
    const freqWeight = opts.freqOpWeight ?? 1;
    const normalize = opts.normalize ?? false;

    // #158: the unit-rate normalization is a NON-sampled config slot, declared +
    // produced ONLY when `normalize` is set — so a default GTR chain has no
    // `gtr.normalize` slot and is bit-identical to the pre-#158 behaviour.
    const stateSchema = [
        { slotName: 'gtr.exchangeabilities', kind: 'RealArray' },
        { slotName: 'gtr.frequencies', kind: 'RealArray' },
        ...(normalize ? [{ slotName: 'gtr.normalize', kind: 'RealArray' }] : []),
    ];

    return {
        name: 'gtrSubstitutionPrior',
        stateSchema,
        requiredConstraints: {},
        sampleInitial: (rng) => {
            const m = new Map<string, StateSlot>();
            m.set('gtr.exchangeabilities', { kind: 'RealArray', value: sampleDirichlet(exchPriorAlpha, rng) });
            m.set('gtr.frequencies',       { kind: 'RealArray', value: sampleDirichlet(freqPriorAlpha, rng) });
            if (normalize) m.set('gtr.normalize', { kind: 'RealArray', value: [1] });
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
            makeDirichletSlideOperator('exchSlide', 'gtr.exchangeabilities', exchConc, exchWeight),
            makeDirichletSlideOperator('freqSlide', 'gtr.frequencies',       freqConc, freqWeight),
        ],
    };
}
