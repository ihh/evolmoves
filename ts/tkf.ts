
import { Integer, Real, Util, logSumExp, log1mexp, logAddExp, RandomNumberGenerator } from "./mathutil";
import { RateMatrix } from "./submat";
import { PairHMM, PairHMMStateType, StateIndex, StateTransitionMatrix, EmissionFunction, StateTypeFunction } from './hmm';
import { SmidePairHMM, SmideStateIndex } from "./smide";
import { Alphabet, SymIndex } from "./sequence";
import { createRequire } from 'module';

// Lazy ESM-compatible require for the gap-block WASM shim.  See the
// matching pattern in `ts/felsenstein.ts`.
const _localRequire = createRequire(import.meta.url);

/**
 * Parameters for the TKF92 indel model.
 * 
 * The TKF92 model describes insertions and deletions as a birth-death process on indivisible multi-residue fragments.
 * It approximates the more complex GGI model while remaining computationally tractable.
 */
export type TKF92IndelParams = {
    lambda: Real; // insertion rate
    mu: Real;     // deletion rate
    r: Real;      // probability of match extension
};

/**
 * Combined parameters for the TKF92 model including both substitution
 * and indel components.
 *
 * **Tempering** (see LaTeX §"Tempered MCMC and replica exchange") is
 * controlled by two optional fields:
 *
 *   - `temperatureIndel` scales every per-step probability on the
 *     **indel side** of the likelihood: joint pair HMM transitions,
 *     triad HMM transitions, and the marginal-length
 *     distribution {@link tkf92RootLengthLogProb}.  At `T_ind > 1`,
 *     transitions toward I, D, and short-fragment states become more
 *     probable, so hot chains propose more-diverse alignments — at
 *     the cost of inflated ancestral-sequence lengths (Pair-HMM DP
 *     cost grows as $O(L^2)$ per branch).
 *
 *   - `temperatureSub` scales every per-step probability on the
 *     **substitution side**: the substitution matrix Q (equivalently
 *     the column profiles in Felsenstein) and the per-match
 *     emissions in the joint pair HMM.  At `T_sub > 1`, match
 *     emissions become less peaked, so hot chains tolerate more
 *     divergent substitutions — without inflating sequence lengths.
 *
 * Both default to 1 (untempered).  The legacy `temperature` field, if
 * set, supplies a fallback for either of the above when they are
 * unset — i.e., `temperature: T` is equivalent to
 * `temperatureSub: T, temperatureIndel: T` (the model-wide form).
 *
 * The replica-tempered kernel in `ts/replica-mcmc.ts` runs N chains at
 * independent ladders of `(T_sub^c, T_ind^c)` and swaps adjacent chains'
 * states with a two-term MC³ acceptance criterion computed on the
 * untempered indel and substitution likelihood factors separately.
 */
export type TKF92Params = {
    sub: RateMatrix; // substitution rate matrix
    indel: TKF92IndelParams;
    /** Substitution-side temperature; scales Q, column profiles, and
     *  Pair-HMM match emissions.  Default 1.  See type-doc above. */
    temperatureSub?: Real;
    /** Indel-side temperature; scales joint pair HMM transitions, triad
     *  HMM transitions, and marginal-length probability.  Default 1.
     *  See type-doc above. */
    temperatureIndel?: Real;
    /** Legacy "model-wide" temperature — equivalent to setting both
     *  `temperatureSub` and `temperatureIndel` to this value.  Lower
     *  precedence than the dedicated fields (an explicit
     *  `temperatureSub` overrides this). */
    temperature?: Real;
};

/** Resolves the effective substitution-side temperature from a TKF92Params
 *  object: prefers `temperatureSub`, falls back to `temperature`, else 1. */
export function getTempSub(p: { temperatureSub?: Real; temperature?: Real }): Real {
    return p.temperatureSub ?? p.temperature ?? 1;
}

/** Resolves the effective indel-side temperature from a TKF92Params
 *  object: prefers `temperatureIndel`, falls back to `temperature`, else 1. */
export function getTempIndel(p: { temperatureIndel?: Real; temperature?: Real }): Real {
    return p.temperatureIndel ?? p.temperature ?? 1;
}

/** Apply model-tempering `p -> p^(1/T)` to a 2D matrix of probabilities.
 *  At `T = 1` (or undefined) returns the input unchanged (no allocation).
 *  Zero probabilities stay zero. */
export function temperWeights(m: Real[][], temperature?: Real): Real[][] {
    if (temperature === undefined || temperature === 1) return m;
    const inv = 1 / temperature;
    return m.map(row => row.map(p => p === 0 ? 0 : Math.pow(p, inv)));
}

/** 1D version of {@link temperWeights}, for I/D emission vectors. */
export function temperWeights1D(v: Real[], temperature?: Real): Real[] {
    if (temperature === undefined || temperature === 1) return v;
    const inv = 1 / temperature;
    return v.map(p => p === 0 ? 0 : Math.pow(p, inv));
}

/**
 * Derived probabilities for the TKF92 model computed from the basic parameters.
 * 
 * These probabilities are used in the transition matrices of the corresponding HMMs.
 */
export type TKFProbs = {
    alpha: Real;
    beta: Real;
    gamma: Real;
    kappa: Real;
    nu: Real;
    /** Direct log-space values for α, 1−α, β, 1−β, γ, 1−γ.  Computed from
     *  the model formulae rather than via `Math.log(realProb)` so that
     *  underflow at extreme branch lengths (e.g. α rounding to 1.0 in
     *  float when μt < machine ε) doesn't poison downstream log-form
     *  constructions like the TKF92 triad transition matrix. */
    logAlpha: Real;
    log1mAlpha: Real;
    logBeta: Real;
    log1mBeta: Real;
    logGamma: Real;
    log1mGamma: Real;
    alphabet: Alphabet;  // observed alphabet
    pi: Real[]; // Insertion probabilities for each symbol
    exp_Qt: Real[][]; // exp_Qt[i][j] = P(descendant=j|ancestor=i) for 0 <= i,j < pi.size()
};

/**
 * Computes the derived probabilities for the TKF92 model at a given time.
 * 
 * This function transforms the basic TKF92 parameters into the specific probabilities
 * needed for the HMM transition matrices, incorporating the evolutionary time.
 * The derived probabilities include alpha (survival probability), beta (insertion
 * probability), gamma (orphaned insertion probability), and others used in the
 * TKF92 HMM construction.
 * 
 * @param params - The TKF92 model parameters including substitution matrix and indel parameters
 * @param t - The evolutionary time (branch length)
 * @returns The computed probabilities for use in HMM construction
 * 
 * @example
 * ```typescript
 * const params = { sub: rateMatrix, indel: { lambda: 0.1, mu: 0.2, r: 0.5 } };
 * const probs = ComputeTKFProbs(params, 1.0);
 * console.log('Alpha (survival):', probs.alpha);
 * ```
 */
export function ComputeTKFProbs(params: TKF92Params, t: Real): TKFProbs {
    const { lambda, mu, r } = params.indel;
    const exp_neg_mu_t = Util.exp(-mu * t);
    const exp_neg_lambda_t = Util.exp(-lambda * t);

    const alpha = exp_neg_mu_t;
    const numerator = lambda * (exp_neg_lambda_t - exp_neg_mu_t);
    const denominator = mu * exp_neg_lambda_t - lambda * exp_neg_mu_t;
    const kappa = lambda / mu;

    // β and γ have removable singularities in the closed-form formula
    // when t is very small or very large.  Float64 hits these because
    // exp(-μt) ≈ 1 at t ≪ 1/μ (rounds to 1.0 exactly) or exp(-μt) ≈ 0
    // at t ≫ 1/μ (underflows to 0).  The continuous-extension limits
    // are:
    //
    //   β:  t → 0:  numerator/denominator → 0 · (μ−λ) → 0/(μ−λ) = 0
    //       t → ∞:  both numerator and denominator → 0; L'Hôpital
    //               on the leading exp(−λt) term gives β → λ/μ = κ.
    //
    //   γ:  t → 0:  1−α → 0 and μβ → μ·λt, so μβ/[λ(1−α)] → 1, γ → 0.
    //       t → ∞:  α → 0 (so 1−α → 1), β → κ, so μβ/[λ·1] → 1, γ → 0.
    //
    // Detect each degenerate case from the same float-precision symptom
    // (denominator or 1−α rounds to exactly 0) and substitute the limit.
    // Clamp to [0, 1]: roundoff in the formula can produce a result
    // off by ~ulp in either direction (e.g. gamma slightly negative
    // for small t).  Mathematically both quantities are probabilities;
    // a one-ulp excursion outside [0, 1] is purely numerical noise.
    const clamp01 = (x: Real): Real => Math.max(0, Math.min(1, x));

    let beta: Real;
    if (denominator === 0) {
        // exp_neg_mu_t === 0 (both underflowed) → large-t limit β = κ;
        // otherwise (degenerate λ = μ or other cancellation) → 0.
        beta = exp_neg_mu_t === 0 ? kappa : 0;
    } else {
        beta = clamp01(numerator / denominator);
    }

    const one_minus_alpha = 1 - alpha;
    // γ = 1 - μβ/(λ(1-α)).  The closed form catastrophically cancels for
    // small (μ-λ)t; the same Taylor switch as the log-space γ below keeps
    // both forms consistent.  See doc/tex/main.tex §"Calculations in log space".
    const _gammaTaylorThreshold = 1e-6;
    const gamma = (mu - lambda) * t < _gammaTaylorThreshold
        ? clamp01((lambda * t / 2) * (1 - (5 * mu + 2 * lambda) * t / 6))
        : one_minus_alpha === 0 ? 0
        : clamp01(1 - (mu * beta) / (lambda * one_minus_alpha));

    const nu = r + (1 - r) * (lambda / mu);

    const alphabet = params.sub.getAlphabetMapping().augmentedAlph;
    const pi = params.sub.getEqmProbs();
    const exp_Qt = params.sub.exp(t).toArray() as Real[][];

    // Log-space values, computed from the model parameters directly so they
    // remain finite at branch lengths where the real-space probability
    // rounds to 0 or 1.  Critical for the TKF92 triad construction —
    // see doc/tex/main.tex §"Calculations in log space".
    //
    //   logα      = -μt                                  (always exact)
    //   log(1-α)  = log1mexp(μt)                         (uses expm1 for small μt)
    //   β         = λ·E1 / ((μ-λ) + λ·E1)  where E1 = -expm1(-(μ-λ)t)
    //   logβ      = log(λ) + log(E1) - log((μ-λ) + λ·E1)
    //   log(1-β)  = log(μ-λ) - log((μ-λ) + λ·E1)
    //   γ = 1 - μβ/(λ(1-α)); the closed form suffers catastrophic
    //   cancellation when (μ-λ)·t is small.  The relative error of the
    //   subtraction is ~u / ((μ-λ)·t); it rounds to 0 when (μ-λ)·t ≲ 1e-9.
    //   For (μ-λ)·t < ε' = 1e-6 we use the two-term Taylor expansion
    //     γ = (λt/2) · (1 - (5μ + 2λ)t/6) + O(t³),
    //   with log(1-γ) computed via log1mexp(-log γ) for stability.
    //   See doc/tex/main.tex §"Calculations in log space" for the
    //   derivation and threshold analysis.
    const logAlpha    = -mu * t;
    const log1mAlpha  = mu * t === 0 ? -Infinity : log1mexp(mu * t);
    const muMinusLam  = mu - lambda;
    const E1          = -Math.expm1(-muMinusLam * t);
    const denomMix    = muMinusLam + lambda * E1;
    const logE1       = E1 === 0 ? -Infinity : Math.log(E1);
    const logDenomMix = Math.log(denomMix);
    const logBeta     = Math.log(lambda) + logE1 - logDenomMix;
    const log1mBeta   = Math.log(muMinusLam) - logDenomMix;
    let logGamma:   Real;
    let log1mGamma: Real;
    const gammaTaylorThreshold = 1e-6;
    if (muMinusLam * t < gammaTaylorThreshold) {
        // Two-term Taylor: γ = (λt/2) · (1 - (5μ + 2λ)t/6).  The leading
        // λt/2 is computed in log space (log λ + log t − log 2) to avoid
        // overflow/underflow; the correction factor (1 − (5μ+2λ)t/6) is
        // small enough to evaluate directly and feed to log1p.
        const correction = (5 * mu + 2 * lambda) * t / 6;  // small, positive
        if (t === 0) {
            logGamma = -Infinity;
        } else {
            logGamma = Math.log(lambda) + Math.log(t) - Math.LN2
                     + Math.log1p(-correction);
        }
        log1mGamma = logGamma === -Infinity ? 0 : log1mexp(-logGamma);
    } else {
        logGamma   = gamma === 0 ? -Infinity : Math.log(gamma);
        log1mGamma = Math.log1p(-gamma);
    }

    return {
        alpha, beta, gamma, kappa, nu,
        logAlpha, log1mAlpha, logBeta, log1mBeta, logGamma, log1mGamma,
        alphabet, pi, exp_Qt,
    };
}

/**
 * Joint pairwise HMM for the TKF92 model.
 * 
 * This HMM computes the joint probability P(X,Y) for two sequences X and Y
 * evolved from a common ancestor under the TKF92 model. It's used for
 * computing the likelihood of observing both sequences.
 * 
 * The HMM has states S (start), M (match), I (insert), D (delete), and E (end).
 * Transition probabilities are derived from the TKF92 parameters and evolutionary time.
 */
export class TKF92JointPairHMM extends SmidePairHMM {
    /**
     * Constructs a TKF92 joint pairwise HMM.
     * 
     * This constructor creates a joint pairwise HMM for the TKF92 model, which computes
     * the joint probability P(X,Y) for two sequences evolved from a common ancestor.
     * It derives the appropriate transition probabilities from the TKF92 parameters
     * and sets up emission probabilities based on the substitution matrix and
     * equilibrium frequencies.
     * 
     * @param params - The complete TKF92 model parameters including substitution matrix and indel parameters
     * @param t - The evolutionary time (branch length) for probability computation
     * 
     * @example
     * ```typescript
     * const params = { sub: rateMatrix, indel: { lambda: 0.1, mu: 0.2, r: 0.5 } };
     * const jointHMM = new TKF92JointPairHMM(params, 1.0);
     * ```
     */
    constructor(params: TKF92Params, t: Real) {
        const probs = ComputeTKFProbs(params, t);
        super(probs.alphabet);
        // Build the TKF92 joint pair HMM transition matrix in log space
        // directly.  At extreme branch lengths some entries (e.g. the M→D
        // entry, which has factor (1-α) ≈ μt at small t) are subnormal in
        // real space but representable in log; building in log avoids the
        // precision loss that `Math.log(realEntry)` would introduce when
        // downstream code (logPathTransProb / SmideForwardMatrix) takes
        // sums of logs along a path.
        //
        // States: S, M, I, D, E (indices 0,1,2,3,4).  The TKF92 entries are
        // the TKF91 joint entries with a boundary-preserving r-correction:
        //   self-loop on non-terminal state i:
        //     logT[i][i] = logsumexp(log r, log(1-r) + logTKF91[i][i])
        //   off-diagonal or terminal (S, E):
        //     logT[i][j] = log(1-r) + logTKF91[i][j]
        const r = params.indel.r;
        const NINF = -Infinity;
        const log_r   = r === 0 ? NINF : Math.log(r);
        const log_1mr = Math.log1p(-r);
        const logTKF91 = buildTKF91JointMatrixLog(probs);

        const logT: Real[][] = Array.from({ length: 5 }, () => new Array<Real>(5).fill(NINF));
        for (let i = 0; i < 5; i++) {
            const isTerminal = i === SmideStateIndex.SmideStateS || i === SmideStateIndex.SmideStateE;
            for (let j = 0; j < 5; j++) {
                const offDiag = logTKF91[i][j] === NINF ? NINF : log_1mr + logTKF91[i][j];
                if (i === j && !isTerminal) {
                    logT[i][j] = logAddExp(log_r, offDiag);
                } else {
                    logT[i][j] = offDiag;
                }
            }
        }
        // S-row in TKF92 is identical to TKF91 (no r-correction).  Override
        // the above (which would have applied log(1-r) to the S row) using
        // the raw TKF91 log values.
        for (let j = 0; j < 5; j++) logT[SmideStateIndex.SmideStateS][j] = logTKF91[SmideStateIndex.SmideStateS][j];

        // Indel-side tempering on transitions: logT → logT / T_indel.
        const T_ind = getTempIndel(params);
        if (T_ind !== 1) {
            const invT = 1 / T_ind;
            for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) {
                logT[i][j] = logT[i][j] === NINF ? NINF : logT[i][j] * invT;
            }
        }
        this.setLogTransitionMatrix(logT);

        // Emission log-weights are pi * exp_Qt (kept in log space).
        // Log of zero handled by treating as -Infinity (matches the
        // structural-zero convention everywhere else).
        const A = probs.pi.length;
        const logPi = probs.pi.map(p => p > 0 ? Math.log(p) : NINF);
        const logExpQt = probs.exp_Qt.map(row => row.map(x => x > 0 ? Math.log(x) : NINF));
        const logMatch: Real[][] = Array.from({ length: A }, (_, i) =>
            Array.from({ length: A }, (_, j) =>
                logPi[i] === NINF || logExpQt[i][j] === NINF ? NINF : logPi[i] + logExpQt[i][j]));
        // Substitution-side tempering on emissions: log p / T_sub.
        const T_sub = getTempSub(params);
        const temperLog2D = (m: Real[][]): Real[][] =>
            T_sub === 1 ? m :
            m.map(row => row.map(x => x === NINF ? NINF : x / T_sub));
        const temperLog1D = (v: Real[]): Real[] =>
            T_sub === 1 ? v :
            v.map(x => x === NINF ? NINF : x / T_sub);
        this.setLogEmissionProbabilities(
            temperLog2D(logMatch),
            temperLog1D(logPi),
            temperLog1D(logPi),
        );
    }
}

// The 6-state TKF92 conditional pair HMM (with J = pre-immortal-link
// insert distinct from I) was removed in the strip-J refactor (June
// 2026).  Its role is now filled by the TKF91 conditional WFST
// (`buildTKF91CondMatrix` below) plus the boundary-preserving
// fragment-extension r-correction applied at the triad level.  See
// `doc/proposals/triad-strip-J.md` and LaTeX §"TKF92 triad HMM" for
// the design.

/** TKF91 joint pair HMM transition matrix (5×5, rows/cols = SMIDE).
 *  At r=0 the TKF92 joint pair HMM matrix reduces to this; we build
 *  it directly from the (α, β, γ, κ) probabilities so the strip-J
 *  TriadHMM constructor does not depend on the TKF92 joint pair HMM
 *  class (which always applies its own r-correction).  See LaTeX
 *  §"TKF91 joint pair HMM transition matrix". */
export function buildTKF91JointMatrix(probs: TKFProbs): Real[][] {
    const { alpha, beta, gamma, kappa } = probs;
    const oneMinusBeta = 1 - beta;
    const oneMinusGamma = 1 - gamma;
    const oneMinusAlpha = 1 - alpha;
    const oneMinusKappa = 1 - kappa;
    // Rows: S, M, I, D, E (matching SmideStateIndex).
    return [
        // S row
        [0, oneMinusBeta * kappa * alpha, beta, oneMinusBeta * kappa * oneMinusAlpha, oneMinusBeta * oneMinusKappa],
        // M row
        [0, oneMinusBeta * kappa * alpha, beta, oneMinusBeta * kappa * oneMinusAlpha, oneMinusBeta * oneMinusKappa],
        // I row (identical to M in TKF91 — no fragment-extension factor)
        [0, oneMinusBeta * kappa * alpha, beta, oneMinusBeta * kappa * oneMinusAlpha, oneMinusBeta * oneMinusKappa],
        // D row
        [0, oneMinusGamma * kappa * alpha, gamma, oneMinusGamma * kappa * oneMinusAlpha, oneMinusGamma * oneMinusKappa],
        // E row (absorbing)
        [0, 0, 0, 0, 0],
    ];
}

/**
 * Log-space version of `buildTKF91JointMatrix`.  Returns a 5×5 matrix of
 * log-probabilities (entries are `Math.log(realEntry)` where `realEntry > 0`,
 * and `-Infinity` for the structurally zero entries — the first column and
 * the absorbing E row).
 *
 * The matrix entries themselves don't underflow at the branch lengths
 * encountered by the chain (individual factors are ≥ ~μt at t ≈ 1e-13, well
 * above `Number.MIN_VALUE`), so log(realEntry) is safe.  The two-branch
 * product underflow that the new log-form construction is designed to avoid
 * happens one level up in the triad construction (Rule 3), not here.
 *
 * Uses `log1p` for `log(1-β), log(1-γ), log(1-κ)` to retain precision when
 * the subtraction would lose digits, and `log1mexp(μt)` for `log(1-α)`.
 */
export function buildTKF91JointMatrixLog(probs: TKFProbs): Real[][] {
    const { kappa,
            logAlpha, log1mAlpha, logBeta, log1mBeta, logGamma, log1mGamma } = probs;
    // Read log-space TKF probabilities directly from `probs` (computed
    // from the model formulae) — using `Math.log(real)` here would
    // underflow at extreme branch lengths where α rounds to 1.0 or β
    // rounds to 0 in IEEE double.
    const NINF = -Infinity;
    const logKappa    = Math.log(kappa);
    const log1mKappa  = Math.log1p(-kappa);
    // Repeated combinations.
    const mrowM = log1mBeta + logKappa + logAlpha;
    const mrowI = logBeta;
    const mrowD = log1mBeta + logKappa + log1mAlpha;
    const mrowE = log1mBeta + log1mKappa;
    const drowM = log1mGamma + logKappa + logAlpha;
    const drowI = logGamma;
    const drowD = log1mGamma + logKappa + log1mAlpha;
    const drowE = log1mGamma + log1mKappa;
    return [
        [NINF, mrowM, mrowI, mrowD, mrowE],  // S
        [NINF, mrowM, mrowI, mrowD, mrowE],  // M
        [NINF, mrowM, mrowI, mrowD, mrowE],  // I (= M in TKF91)
        [NINF, drowM, drowI, drowD, drowE],  // D
        [NINF, NINF,  NINF,  NINF,  NINF],   // E (absorbing)
    ];
}

/** TKF91 conditional WFST transition matrix (5×5, rows/cols = SMIDE).
 *  Derived from the joint by removing the κ factor on ancestor-consuming
 *  transitions and removing the (1-κ) factor on the → E transition (the
 *  singlet's stopping probability).  See LaTeX §"The TKF91 conditional
 *  WFST transition matrix". */
export function buildTKF91CondMatrix(probs: TKFProbs): Real[][] {
    const { alpha, beta, gamma } = probs;
    const oneMinusBeta = 1 - beta;
    const oneMinusGamma = 1 - gamma;
    const oneMinusAlpha = 1 - alpha;
    return [
        // S row
        [0, oneMinusBeta * alpha, beta, oneMinusBeta * oneMinusAlpha, oneMinusBeta],
        // M row
        [0, oneMinusBeta * alpha, beta, oneMinusBeta * oneMinusAlpha, oneMinusBeta],
        // I row (identical to M in TKF91)
        [0, oneMinusBeta * alpha, beta, oneMinusBeta * oneMinusAlpha, oneMinusBeta],
        // D row
        [0, oneMinusGamma * alpha, gamma, oneMinusGamma * oneMinusAlpha, oneMinusGamma],
        // E row (absorbing)
        [0, 0, 0, 0, 0],
    ];
}

/** Log-space version of `buildTKF91CondMatrix`.  See `buildTKF91JointMatrixLog`
 *  for the design rationale. */
export function buildTKF91CondMatrixLog(probs: TKFProbs): Real[][] {
    const { logAlpha, log1mAlpha, logBeta, log1mBeta, logGamma, log1mGamma } = probs;
    const NINF = -Infinity;
    const mrowM = log1mBeta + logAlpha;
    const mrowI = logBeta;
    const mrowD = log1mBeta + log1mAlpha;
    const mrowE = log1mBeta;
    const drowM = log1mGamma + logAlpha;
    const drowI = logGamma;
    const drowD = log1mGamma + log1mAlpha;
    const drowE = log1mGamma;
    return [
        [NINF, mrowM, mrowI, mrowD, mrowE],  // S
        [NINF, mrowM, mrowI, mrowD, mrowE],  // M
        [NINF, mrowM, mrowI, mrowD, mrowE],  // I (= M in TKF91)
        [NINF, drowM, drowI, drowD, drowE],  // D
        [NINF, NINF,  NINF,  NINF,  NINF],   // E (absorbing)
    ];
}

/**
 * Log-probability of the TKF92 equilibrium length distribution
 * `\rootlengthprob` evaluated at `L`:
 *   - `P(L = 0) = 1 - κ`
 *   - `P(L = k) = κ · ν^{k-1} · (1-ν)`     for `k > 0`
 * where `κ = λ/μ` and `ν = r + (1-r)κ`.
 *
 * The same distribution is also the equilibrium length distribution of the
 * TKF92 process; in the joint likelihood it appears as
 * `\marginallengthprob` (the per-node correction term).
 */
export function tkf92RootLengthLogProb(
    L: Integer,
    indel: TKF92IndelParams,
    temperature?: Real,
): Real {
    const { lambda, mu, r } = indel;
    const kappa = lambda / mu;
    const nu = r + (1 - r) * kappa;
    const logP = L === 0
        ? Math.log(1 - kappa)
        : Math.log(kappa) + (L - 1) * Math.log(nu) + Math.log(1 - nu);
    return (temperature === undefined || temperature === 1) ? logP : logP / temperature;
}

/** Alias: `\marginallengthprob` coincides with `\rootlengthprob`. */
export function tkf92MarginalLengthLogProb(
    L: Integer,
    indel: TKF92IndelParams,
    temperature?: Real,
): Real {
    return tkf92RootLengthLogProb(L, indel, temperature);
}

/**
 * Log-probability of the (non-zero-inflated) regularized singlet length
 * distribution: `P(L = k) = ν^k (1-ν)` for `k ≥ 0`.
 * This is the divisor singlet used in the regularized conditional pair HMM
 * (LaTeX `\regularizedsinglet`).  Provided for completeness; not used by
 * the MCMC kernel directly.
 */
export function tkf92RegularizedSingletLogProb(
    L: Integer,
    indel: TKF92IndelParams,
    temperature?: Real,
): Real {
    const { lambda, mu, r } = indel;
    const kappa = lambda / mu;
    const nu = r + (1 - r) * kappa;
    const logP = L * Math.log(nu) + Math.log(1 - nu);
    return (temperature === undefined || temperature === 1) ? logP : logP / temperature;
}

/**
 * Enumeration of states in the Triad HMM.
 * 
 * The Triad HMM models the evolution along two consecutive branches (grandparent->parent->child).
 * It has 14 states representing different combinations of matches, insertions, and deletions
 * on the two branches.
 */
export enum TriadStateIndex {
    SS = 0,
    sI = 1,   // (Y=Sta, Z=I) -- second-branch insert before any ancestor residue
    MM = 2,
    mI = 3,
    MD = 4,
    IM = 5,
    iI = 6,
    ID = 7,
    Ds = 8,
    Dm = 9,
    Di = 10,
    Dd = 11,
    EE = 12,
}

/**
 * Maps a Triad state to its corresponding PairHMM state type.
 * 
 * The Triad HMM states are mapped to their semantic meaning in terms of
 * standard PairHMM state types (Start, Match, Insert, Delete, End, or Null).
 * This mapping is essential for determining the emission behavior and
 * structural properties of each Triad state.
 * 
 * @param state - The Triad state to classify
 * @returns The corresponding PairHMM state type
 * @throws Error if the state is unknown or invalid
 * 
 * @example
 * ```typescript
 * const type = TriadStateType(TriadStateIndex.MM);
 * console.log(type); // PairHMMStateType.StateTypeM
 * ```
 */
export function TriadStateType(state: TriadStateIndex): PairHMMStateType {
    switch (state) {
        case TriadStateIndex.SS:
            return PairHMMStateType.StateTypeS;
        case TriadStateIndex.EE:
            return PairHMMStateType.StateTypeE;
        case TriadStateIndex.ID:
            return PairHMMStateType.StateTypeN;
        case TriadStateIndex.MM:
            return PairHMMStateType.StateTypeM;
        case TriadStateIndex.sI:
        case TriadStateIndex.mI:
        case TriadStateIndex.IM:
        case TriadStateIndex.iI:
            return PairHMMStateType.StateTypeI;
        case TriadStateIndex.MD:
        case TriadStateIndex.Ds:
        case TriadStateIndex.Dm:
        case TriadStateIndex.Di:
        case TriadStateIndex.Dd:
            return PairHMMStateType.StateTypeD;
        default:
            throw new Error(`Unknown TriadStateIndex: ${state}`);
    }
}

/**
 * Maps a Triad state to a pair of corresponding SMIDE states.
 * 
 * The Triad HMM can be decomposed into two separate pairwise HMMs,
 * each following the SMIDE (Start-Match-Insert-Delete-End) structure.
 * This function provides the decomposition by mapping each Triad state
 * to its constituent SMIDE states for the two lineages (first and second).
 * 
 * @param state - The Triad state to decompose
 * @returns A pair of SMIDE states [first_lineage, second_lineage]
 * @throws Error if the state is unknown or invalid
 * 
 * @example
 * ```typescript
 * const [state1, state2] = TriadStateToSmideStates(TriadStateIndex.MM);
 * console.log(state1, state2); // SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateM
 * ```
 */
/**
 * Maps a Triad state to its (Y, Z) components.
 *
 * Both Y and Z live in the 5-state SMIDE alphabet now (post strip-J
 * refactor).  Y is the first-branch (X→Y) joint pair HMM component;
 * Z is the second-branch (Y→Z) conditional WFST component.
 */
export function TriadStateToYZ(state: TriadStateIndex): [SmideStateIndex, SmideStateIndex] {
    switch (state) {
        case TriadStateIndex.SS:
            return [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateS];
        case TriadStateIndex.MM:
            return [SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateM];
        case TriadStateIndex.sI:
            return [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateI];
        case TriadStateIndex.mI:
            return [SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateI];
        case TriadStateIndex.IM:
            return [SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateM];
        case TriadStateIndex.iI:
            return [SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateI];
        case TriadStateIndex.MD:
            return [SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateD];
        case TriadStateIndex.ID:
            return [SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateD];
        case TriadStateIndex.Ds:
            return [SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateS];
        case TriadStateIndex.Dm:
            return [SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateM];
        case TriadStateIndex.Di:
            return [SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateI];
        case TriadStateIndex.Dd:
            return [SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateD];
        case TriadStateIndex.EE:
            return [SmideStateIndex.SmideStateE, SmideStateIndex.SmideStateE];
        default:
            throw new Error(`Unknown TriadStateIndex: ${state}`);
    }
}

/** Alias of {@link TriadStateToYZ}.  Kept for backwards compatibility
 *  during the strip-J refactor transition; new callers should use the
 *  shorter name.  */
export function TriadStateToSmideStates(state: TriadStateIndex): [SmideStateIndex, SmideStateIndex] {
    return TriadStateToYZ(state);
}

/**
 * Alphabet for representing middle sequences in the Triad HMM.
 * 
 * The middle sequence encodes the evolutionary history at internal nodes,
 * with symbols representing different evolutionary events.
 */
export const MidAlphabet: Alphabet = ['N', 'M', 'I', 'D'];

/**
 * Enumeration of symbol indices in the middle alphabet.
 * 
 * These indices correspond to the different types of evolutionary events
 * that can occur at internal nodes in a phylogenetic tree when modeling
 * sequence evolution through the Triad HMM.
 */
export enum MidAlphabetSymIndex {
    M = 1,  // Match: aligned position between ancestor and descendant
    I = 2,  // Insert: insertion in the descendant sequence
    D = 3   // Delete: deletion from the ancestor sequence
}

/**
 * Triad HMM implementation.
 * 
 * The Triad HMM models the joint evolution of three sequences: an ancestor
 * and two descendants. It implements the PairHMM interface where the input
 * is empty and the output is a MidAlphabet sequence representing the
 * evolutionary history.
 */
// Exposes direct write methods on the underlying transition matrix, to allow TriadElim to modify it

export class TriadHMM implements PairHMM {
    // Number of states in TriadHMM (13 in the strip-J refactored form;
    // see LaTeX §"The TKF91 triad HMM" / §"The TKF92 triad HMM" for the
    // state list).
    static readonly NUM_STATES = 13;

    // Log-space transition matrix: tLog[from][to] = log(t[from][to]).
    // The matrix is constructed directly in log-space so that Rule 3
    // (combined Y+Z update) entries — which are products of TKF91 joint
    // and conditional WFST transitions — don't underflow to zero at
    // extreme branch lengths.  See doc/tex/main.tex §"Calculations in
    // log space".
    public tLog: Real[][];

    /**
     * Constructs a TKF92 Triad HMM at branch lengths `ellY` (X→Y) and
     * `ellZ` (Y→Z).
     *
     * The 13-state TKF92 triad is built in two steps (LaTeX §3.6.8/9):
     *
     *   1. **TKF91 triad** = TKF91 joint pair HMM (5-state, branch ellY)
     *      × TKF91 conditional WFST (5-state, branch ellZ).
     *      Product gives a 13-state transition matrix indexed by
     *      {@link TriadStateIndex}.
     *
     *   2. **Boundary-preserving r-correction**: every non-zero TKF91
     *      self-loop is replaced by `r + (1-r) · t_TKF91`; every non-self-
     *      loop transition is scaled by `(1-r)`.  At `r = 0` this reduces
     *      to the TKF91 triad exactly; at `r > 0` the chain has a
     *      geometric fragment-extension probability per triad state.
     *
     * Compared to the previous 14-state form (constructed as the
     * TKF92JointPairHMM × TKF92CondPairHMM(6-state) product), the new
     * form is boundary-preserving (fragment boundaries on the first
     * branch are propagated into the second branch unchanged) and
     * therefore a slightly less faithful proposal density relative to
     * the GGI-like target distribution `makeTKFLogLikelihood`.  The
     * trade-off is justified by the much simpler code (no sJ/Dj states,
     * no J/I bookkeeping in SplitTriadPath/ComposeTriadPath, no
     * separate 6-state conditional pair HMM class) and faster DP.
     */
    constructor(params: TKF92Params, ellY: Real, ellZ: Real) {
        const probsY = ComputeTKFProbs(params, ellY);
        const probsZ = ComputeTKFProbs(params, ellZ);
        const r = params.indel.r;
        const N = TriadHMM.NUM_STATES;

        // Build TKF91 joint pair HMM transition matrix at ellY and
        // conditional WFST at ellZ, both in log space.  The triad's
        // Rule 3 entries are products of joint × cond entries, so in
        // log space they are sums — avoiding the floating-point
        // underflow that real-space products suffered at extreme
        // branch lengths.
        const logJointTKF91 = buildTKF91JointMatrixLog(probsY);
        const logCondTKF91  = buildTKF91CondMatrixLog(probsZ);

        // Build the 13-state TKF91 triad transition matrix in log space.
        const NINF = -Infinity;
        const logTKF91Triad: Real[][] = Array.from(
            { length: N }, () => new Array<Real>(N).fill(NINF),
        );
        for (let i = 0; i < N; i++) {
            for (let j = 0; j < N; j++) {
                const [i1, i2] = TriadStateToYZ(i as TriadStateIndex);
                const [j1, j2] = TriadStateToYZ(j as TriadStateIndex);

                if (j === TriadStateIndex.SS || i === TriadStateIndex.EE) {
                    logTKF91Triad[i][j] = NINF;
                } else if (
                    i1 !== SmideStateIndex.SmideStateD
                    && j1 === i1
                    && j2 === SmideStateIndex.SmideStateI
                ) {
                    // Rule 2 (Z-only insert): log weight = logTz[i2][j2].
                    logTKF91Triad[i][j] = logCondTKF91[i2][j2];
                } else if (
                    j === TriadStateIndex.EE
                    || (
                        (j1 === SmideStateIndex.SmideStateM
                          || j1 === SmideStateIndex.SmideStateI)
                        && (j2 === SmideStateIndex.SmideStateM
                          || j2 === SmideStateIndex.SmideStateD)
                    )
                ) {
                    // Rule 3 (combined Y+Z update): log weight =
                    // logTy[i1][j1] + logTz[i2][j2].  This is the
                    // critical sum that real-space construction lost to
                    // underflow.
                    const a = logJointTKF91[i1][j1], b = logCondTKF91[i2][j2];
                    logTKF91Triad[i][j] = (a === NINF || b === NINF) ? NINF : a + b;
                } else if (j1 === SmideStateIndex.SmideStateD && j2 === i2) {
                    // Rule 4 (Y-only D): log weight = logTy[i1][j1].
                    logTKF91Triad[i][j] = logJointTKF91[i1][j1];
                }
            }
        }

        // Boundary-preserving r-correction at the triad transition level,
        // in log space.  Non-terminal self-loop: logT = logsumexp(log r,
        // log(1-r) + logTKF91); off-diag and terminal: logT = log(1-r) +
        // logTKF91.  SS (start) and EE (end) get no self-loop r-correction
        // — they're structural endpoints.
        const log_r    = r === 0 ? NINF : Math.log(r);
        const log_1mr  = Math.log1p(-r);
        this.tLog = Array.from({ length: N }, () => new Array<Real>(N).fill(NINF));
        for (let i = 0; i < N; i++) {
            const isTerminal = i === TriadStateIndex.SS || i === TriadStateIndex.EE;
            for (let j = 0; j < N; j++) {
                if (i === j && !isTerminal) {
                    // logT = log(r + (1-r) · exp(logTKF91)).
                    const offDiag = log_1mr + logTKF91Triad[i][j];
                    this.tLog[i][j] = logAddExp(log_r, offDiag);
                } else {
                    this.tLog[i][j] = log_1mr + logTKF91Triad[i][j];
                }
            }
        }

        // Model-wide temperature (legacy hook; default T=1 leaves the
        // matrix unchanged).  Tempering acts as `p → p^(1/T)`, i.e.
        // Indel-side tempering at the triad transition level: logp → logp / T_indel.
        // Triad transitions live entirely on the indel side of the likelihood —
        // emissions are deterministic mid-alphabet symbols, not residue
        // emissions — so no T_sub scaling enters here.
        const T_ind_triad = getTempIndel(params);
        if (T_ind_triad !== 1) {
            const invT = 1 / T_ind_triad;
            for (let i = 0; i < N; i++) {
                for (let j = 0; j < N; j++) {
                    this.tLog[i][j] = this.tLog[i][j] === NINF ? NINF : this.tLog[i][j] * invT;
                }
            }
        }
    }

    // PairHMM interface implementation

    /**
     * Returns the number of states in the Triad HMM.
     * 
     * @returns The number of states (always 14 for Triad HMM)
     */
    getNumStates(): Integer {
        return TriadHMM.NUM_STATES;
    }

    /**
     * Returns the alphabet used by the Triad HMM.
     * 
     * @returns The middle alphabet containing evolutionary event symbols
     */
    getAlphabet(): Alphabet {
        return MidAlphabet;
    }

    /** Log-space transition matrix, the canonical storage.  Entries are
     *  log-probabilities; `-Infinity` for unreachable transitions. */
    getLogTransitionMatrix(): Real[][] {
        return this.tLog.map(row => [...row]);
    }

    /**
     * Returns the log-form emission function for the Triad HMM.
     *
     * Emission is deterministic: a state either does or doesn't emit a given
     * symbol.  Log values are 0 for emit, -Infinity for not emit.
     *
     * @returns Function returning log emission probability for state/symbol combinations
     */
    getLogEmissionFunction(): EmissionFunction {
        return (state: StateIndex,
                ancestorSymbol: SymIndex | null,
                descendantSymbol: SymIndex | null): Real => {
            if (ancestorSymbol !== null)
                return -Infinity;
            if (state === TriadStateIndex.SS || state === TriadStateIndex.EE)
                return descendantSymbol === null ? 0 : -Infinity;
            const sym = descendantSymbol as MidAlphabetSymIndex;
            return (((sym === MidAlphabetSymIndex.M && state === TriadStateIndex.MM)
                 || (sym === MidAlphabetSymIndex.I && TriadStateType(state) === PairHMMStateType.StateTypeI)
                 || (sym === MidAlphabetSymIndex.D && TriadStateType(state) === PairHMMStateType.StateTypeD))
                   ? 0 : -Infinity);
        };
    }

    /**
     * Returns the state type function for classifying Triad states.
     * 
     * @returns Function that maps Triad state indices to their corresponding PairHMM types
     */
    getStateTypeFunction(): StateTypeFunction {
        return TriadStateType;
    }

    /**
     * Returns the transition probability from one state to another.
     * 
     * @param i - Source state index
     * @param j - Target state index
     * @returns Transition probability from state i to state j
     */
    getTransition(i: TriadStateIndex, j: TriadStateIndex): Real {
        return Math.exp(this.tLog[i][j]);
    }

    /** Log-space transition; -Infinity for unreachable transitions. */
    getLogTransition(i: TriadStateIndex, j: TriadStateIndex): Real {
        return this.tLog[i][j];
    }

    /**
     * Sets the transition probability from one state to another.
     *
     * This method allows direct modification of the transition matrix,
     * which is useful for algorithms like null state elimination.
     *
     * @param i - Source state index
     * @param j - Target state index
     * @param value - New transition probability value (real-space).
     */
    setTransition(i: TriadStateIndex, j: TriadStateIndex, value: Real): void {
        this.tLog[i][j] = value > 0 ? Math.log(value) : -Infinity;
    }

}

/**
 * Eliminates the null state (insdel) from a TriadHMM transition matrix.
 * 
 * This function performs null state elimination by summing over all paths that pass
 * through the insdel state, following standard null-state elimination algorithms.
 * The geometric series for self-loops at the null state is computed and used to
 * redistribute transition probabilities to create an equivalent HMM without the null state.
 * 
 * @param m - The original TriadHMM with null state
 * @returns A new TriadHMM with the null state eliminated (insdel state remains but has no transitions)
 * 
 * @example
 * ```typescript
 * const originalHMM = new TriadHMM(jointHMM, conditionalHMM);
 * const eliminatedHMM = TriadElim(originalHMM);
 * // eliminatedHMM has equivalent behavior but no transitions through the null state
 * ```
 */
export function TriadElim(m: TriadHMM): TriadHMM {
    const N = TriadHMM.NUM_STATES;
    const INSDEL = TriadStateIndex.ID;  // null state
    const NINF = -Infinity;

    // Deep copy in log-space.  Operating in log throughout avoids the
    // underflow of `t[i][INSDEL] * qsum * t[INSDEL][j]` when the
    // individual real-space transitions are subnormal but the product is
    // still meaningful.
    const logT = m.tLog.map(row => [...row]);
    const logQ = logT[INSDEL][INSDEL];

    // log(qsum) where qsum = 1/(1-q):
    //   q = 0  (logQ = -∞) → qsum = 1   → log = 0
    //   0 < q < 1 (logQ < 0) → log(qsum) = -log(1-q) = -log1mexp(-logQ)
    //   q ≥ 1  (logQ ≥ 0) → qsum = 0   → log = -∞
    let logQSum: Real;
    if (logQ === NINF) {
        logQSum = 0;
    } else if (logQ >= 0) {
        logQSum = NINF;
    } else {
        logQSum = -log1mexp(-logQ);
    }

    for (let i = 0; i < N; i++) {
        if (i === INSDEL) continue;
        for (let j = 0; j < N; j++) {
            if (j === INSDEL) continue;
            const a = logT[i][INSDEL], b = logT[INSDEL][j];
            if (a === NINF || b === NINF || logQSum === NINF) continue;
            const logVia = a + logQSum + b;
            logT[i][j] = logAddExp(logT[i][j], logVia);
        }
    }
    // Remove all transitions into and out of insdel (log → -∞).
    for (let i = 0; i < N; i++) {
        logT[i][INSDEL] = NINF;
        logT[INSDEL][i] = NINF;
    }

    // Construct the eliminated HMM without re-running the TKF92 constructor.
    // The shared `t` getter on TriadHMM lazily derives the real-space matrix
    // from `tLog`, so we only need to set `tLog`.
    const elim = Object.create(Object.getPrototypeOf(m)) as TriadHMM;
    elim.tLog = logT;
    return elim;
}

/**
 * Forward dynamic programming matrix for the Triad HMM.
 * 
 * This class implements the forward algorithm for computing forward probabilities
 * in the Triad HMM. It processes a sequence of middle alphabet symbols and
 * computes the log forward probabilities for all states at each position.
 * The class also supports stochastic traceback for sampling state paths
 * from the posterior distribution.
 */
export class TriadForwardMatrix {
    /** Forward probability matrix: logF[position][state] */
    public logF: Real[][];
    /** The Triad HMM model being used */
    public model: TriadHMM;
    /** Length of the path (output sequence length + 2 for start/end) */
    public pathLength: Integer;
    /** Number of states in the HMM */
    public nStates: Integer;
    /** Output sequence of middle alphabet symbols */
    public output: MidAlphabetSymIndex[];

    /**
     * Constructs a forward matrix and computes forward probabilities.
     * 
     * This constructor initializes the forward dynamic programming matrix
     * and fills it using the standard forward algorithm. The algorithm
     * computes log forward probabilities to avoid numerical underflow.
     * 
     * @param model - The Triad HMM model (should have null state eliminated)
     * @param output - Sequence of middle alphabet symbols to process
     * 
     * @example
     * ```typescript
     * const triadHMM = new TriadHMM(jointHMM, conditionalHMM);
     * const eliminatedHMM = TriadElim(triadHMM);
     * const output = [MidAlphabetSymIndex.M, MidAlphabetSymIndex.M];
     * const matrix = new TriadForwardMatrix(eliminatedHMM, output);
     * ```
     */

    constructor(model: TriadHMM, output: MidAlphabetSymIndex[]) {
        this.model = model;
        this.output = output;
        this.nStates = model.getNumStates();
        this.pathLength = output.length;
        // f[pos][state]: forward probability at position pos, state
        this.logF = Array.from({ length: this.pathLength + 1 }, () =>
            Array(this.nStates).fill(-Infinity)
        );

        // Initialization: only start state at position 0
        this.logF[0][TriadStateIndex.SS] = 0; 

        // DP — read the HMM's log-form transition matrix directly so that
        // Rule 3 (combined Y+Z) entries don't lose precision in the
        // real → log round trip at extreme branch lengths.
        const logEmitFunc = model.getLogEmissionFunction();
        const logTrans = model.getLogTransitionMatrix();
        const allStates : TriadStateIndex[] = Array.from({ length: this.nStates }, (_, i) => i as TriadStateIndex);
        const allEmitStates : TriadStateIndex[] = allStates.filter(s => s !== TriadStateIndex.SS && s !== TriadStateIndex.EE && s !== TriadStateIndex.ID);
        for (let pos = 1; pos <= this.pathLength; pos++) {
            allEmitStates.forEach((j) => {
                const sym = this.output[pos - 1];
                // log-form emit: 0 for emit, -Infinity for not emit.
                if (logEmitFunc(j, null, sym) === 0)
                    this.logF[pos][j] = logSumExp (allStates.map((i:Integer) =>
                                         logTrans[i][j] + this.logF[pos - 1][i]));
            });
        }
        this.logF[this.pathLength][TriadStateIndex.EE] = logSumExp(
            allStates
            .filter((i: TriadStateIndex) => i !== TriadStateIndex.EE) // all incoming except EE
            .map((i: TriadStateIndex) =>
                 this.logF[this.pathLength][i] + logTrans[i][TriadStateIndex.EE]));
    }

    /**
     * Performs stochastic traceback to sample a state path from the forward matrix.
     * 
     * This method implements stochastic traceback by working backwards through
     * the forward matrix, probabilistically choosing previous states based on
     * their forward probabilities and transition probabilities. The sampling
     * uses numerical stabilization techniques to avoid overflow/underflow.
     * 
     * @param rng - Random number generator function returning uniform random values in [0,1)
     * @returns Object containing the sampled state path and its log probability
     * 
     * @example
     * ```typescript
     * const matrix = new TriadForwardMatrix(model, output);
     * const rng = () => Math.random();
     * const result = matrix.traceback(rng);
     * console.log('Sampled path:', result.path);
     * console.log('Log probability:', result.logProb);
     * ```
     */
    traceback(rng: RandomNumberGenerator): { path: TriadStateIndex[], logProb: Real} {
        const path: TriadStateIndex[] = [];
        let pos = this.pathLength;
        let state: TriadStateIndex = TriadStateIndex.EE;
        path.unshift(state);

        const logTrans = this.model.getLogTransitionMatrix();
        const allStates : TriadStateIndex[] = Array.from({ length: this.nStates }, (_, i) => i as TriadStateIndex);

        let logProb = 0;
        // Loop until we both reach pos = 0 AND have transitioned back to SS.
        // The earlier `while (pos > 0)` condition was buggy for empty inputs
        // (pathLength = 0): the loop never executed and the returned path was
        // just [EE] of length 1, which is structurally invalid (every valid
        // path must start at SS).  The fix handles empty inputs correctly by
        // still sampling the SS → EE transition.
        while (pos > 0 || state !== TriadStateIndex.SS) {
            // At position pos, state, find possible previous states
            const prevPos = state === TriadStateIndex.EE ? pos : (pos - 1);
            const logIncoming = allStates.map((i: Integer) => this.logF[prevPos][i] + logTrans[i][state]);
            const maxLogIncoming = Math.max(...logIncoming);
            const shiftedLogIncoming = logIncoming.map((l:Real) => l - maxLogIncoming); // Normalize for numerical stability
            const norm = logSumExp(shiftedLogIncoming);
            const pIncoming = shiftedLogIncoming.map((l: Real) => Util.exp(l - norm)); // Convert to probabilities
            let r: Real = rng();
            let prev: TriadStateIndex = 0;
            while (pIncoming[prev] < r && prev < this.nStates) {
                r -= pIncoming[prev];
                prev++;
            }
            logProb += Util.log(pIncoming[prev]);
            path.unshift(prev);
            state = prev;
            pos = prevPos;
        }
        return { path, logProb };
    }
}


// Null state restoration for triad

/**
 * Restores the null state (insdel, index 7) in a TriadHMM state path that was eliminated.
 * 
 * Given a TriadHMM model (with null state eliminated) and a path through the reduced state space,
 * this function samples a full path through the original state space (with null state) according 
 * to the correct probability distribution. The restoration process uses the original transition
 * probabilities to stochastically insert null states between consecutive states in the path.
 * 
 * The algorithm works backwards through the reduced path, and for each transition i→k,
 * it probabilistically decides whether to go directly (i→k) or via the null state (i→insdel→k),
 * accounting for possible self-loops at the null state.
 *
 * @param model - TriadHMM with null state eliminated
 * @param path - Path through reduced state space (no insdel states except possibly at start/end)
 * @param rng - Random number generator function returning uniform random values in [0,1)
 * @returns Object containing the restored path with possible insdel states and its log probability
 * @throws Error if the path has fewer than two states
 * 
 * @example
 * ```typescript
 * const eliminatedHMM = TriadElim(originalHMM);
 * const reducedPath = [TriadStateIndex.SS, TriadStateIndex.MM, TriadStateIndex.EE];
 * const rng = () => Math.random();
 * const restored = TriadRestoreNullState(eliminatedHMM, reducedPath, rng);
 * // restored.path may include additional insdel states
 * ```
 */
export function TriadRestoreNullState(
    model: TriadHMM,
    path: TriadStateIndex[],
    rng: RandomNumberGenerator
): { path: TriadStateIndex[], logProb: Real } {
    const INSDEL = TriadStateIndex.ID;
    const logT = model.getLogTransitionMatrix();
    // Geometric sum for self-loop at insdel in log space:
    //   qsum = 1 / (1 − q)   ⇒   log_qsum = −log(1 − q) = −log1mexp(−logQ)
    const logQ = logT[INSDEL][INSDEL];
    if (!Number.isFinite(logQ) && logQ !== -Infinity) {
        throw new Error(`TriadRestoreNullState: non-finite logT[ID][ID]=${logQ} in triad transition matrix`);
    }
    // logQ === -Infinity means q = 0, so log_qsum = 0; otherwise compute normally.
    const log_qsum = logQ === -Infinity ? 0 : -log1mexp(-logQ);

    if (path.length < 2) {
        throw new Error("Path must have at least two states (start and end).");
    }
    let restored: TriadStateIndex[] = [path[path.length - 1]];

    let logProb = 0;
    for (let p = path.length - 1; p > 0; p--) {
        const i = path[p-1];
        let k = path[p];
        while (true) {
            const log_pDirect   = logT[i][k];
            const log_pIndirect = logT[i][INSDEL] === -Infinity || logT[INSDEL][k] === -Infinity
                                  ? -Infinity
                                  : logT[i][INSDEL] + log_qsum + logT[INSDEL][k];
            const log_norm   = logAddExp(log_pDirect, log_pIndirect);
            const log_pK0    = log_pDirect   === -Infinity ? -Infinity : log_pDirect   - log_norm;
            const log_pK1    = log_pIndirect === -Infinity ? -Infinity : log_pIndirect - log_norm;
            const kNext   = [i, INSDEL];
            const pK0     = Math.exp(log_pK0);
            const idx     = rng() < pK0 ? 0 : 1;
            k = kNext[idx];
            logProb += idx === 0 ? log_pK0 : log_pK1;
            restored.unshift(k);
            if (k === i) break;
        }
    }
    return { path: restored, logProb };
}


/**
 * Splits a Triad HMM path into constituent pairwise HMM paths.
 * 
 * Given a path through the triad HMM, this function decomposes it into a pair of paths
 * through the constituent pairwise HMMs (joint and conditional). The decomposition
 * follows the mathematical relationship between the Triad HMM and its component HMMs,
 * where each Triad state corresponds to a combination of states from two SMIDE HMMs.
 * 
 * The function uses projection functions f_y and f_z to map Triad states to their
 * corresponding SMIDE states in the joint and conditional HMMs respectively.
 * 
 * @param path - Complete path through the Triad HMM state space
 * @returns Tuple containing [joint_HMM_path, conditional_HMM_path] as SMIDE state sequences
 * 
 * @example
 * ```typescript
 * const triadPath = [TriadStateIndex.SS, TriadStateIndex.MM, TriadStateIndex.EE];
 * const [jointPath, conditionalPath] = SplitTriadPath(triadPath);
 * // jointPath: [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateE]
 * // conditionalPath: [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateE]
 * ```
 */
export function SplitTriadPath(path: TriadStateIndex[]): [SmideStateIndex[], SmideStateIndex[]] {
    // f_y: Y (first-branch) component, 5-state SMIDE.  Per LaTeX
    // §"Single sequence HMM adapter" / `\splittriadpathtojointcondpaths`.
    function f_y(i: TriadStateIndex): SmideStateIndex | null {
        switch (i) {
            case TriadStateIndex.SS:
                return SmideStateIndex.SmideStateS;
            case TriadStateIndex.EE:
                return SmideStateIndex.SmideStateE;
            case TriadStateIndex.MM:
            case TriadStateIndex.MD:
                return SmideStateIndex.SmideStateM;
            case TriadStateIndex.IM:
            case TriadStateIndex.ID:
                return SmideStateIndex.SmideStateI;
            case TriadStateIndex.Ds:
            case TriadStateIndex.Dm:
            case TriadStateIndex.Di:
            case TriadStateIndex.Dd:
                return SmideStateIndex.SmideStateD;
            case TriadStateIndex.iI:
            case TriadStateIndex.mI:
            case TriadStateIndex.sI:
                return null;
            default:
                throw new Error(`Unknown TriadStateIndex: ${i}`);
        }
    }
    // f_z: Z (second-branch) component, 5-state SMIDE.
    function f_z(i: TriadStateIndex): SmideStateIndex | null {
        switch (i) {
            case TriadStateIndex.SS:
                return SmideStateIndex.SmideStateS;
            case TriadStateIndex.EE:
                return SmideStateIndex.SmideStateE;
            case TriadStateIndex.MM:
            case TriadStateIndex.IM:
                return SmideStateIndex.SmideStateM;
            case TriadStateIndex.sI:
            case TriadStateIndex.mI:
            case TriadStateIndex.iI:
                return SmideStateIndex.SmideStateI;
            case TriadStateIndex.MD:
            case TriadStateIndex.ID:
                return SmideStateIndex.SmideStateD;
            case TriadStateIndex.Ds:
            case TriadStateIndex.Dm:
            case TriadStateIndex.Di:
            case TriadStateIndex.Dd:
                return null;
            default:
                throw new Error(`Unknown TriadStateIndex: ${i}`);
        }
    }
    const y: SmideStateIndex[] = [];
    const z: SmideStateIndex[] = [];
    for (const s of path) {
        const fy = f_y(s);
        if (fy !== null) y.push(fy);
        const fz = f_z(s);
        if (fz !== null) z.push(fz);
    }
    return [y, z];
}

/**
 * Composes two pairwise HMM paths into a single Triad HMM path.
 * 
 * Given two state paths through the constituent pairwise HMMs (joint and conditional)
 * with SMIDE state spaces, this function constructs the corresponding path through
 * the Triad HMM. This is the inverse operation of SplitTriadPath.
 * 
 * The composition algorithm follows the mathematical relationship between SMIDE
 * and Triad HMMs, carefully handling the synchronization of the two constituent
 * paths according to their emission patterns (matches, insertions, deletions).
 * 
 * @param path1 - State path through the joint HMM (SMIDE states)
 * @param path2 - State path through the conditional HMM (SMIDE states) 
 * @returns Complete path through the Triad HMM state space
 * @throws Error if the paths cannot be properly composed or contain invalid state sequences
 * 
 * @example
 * ```typescript
 * const jointPath = [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateE];
 * const conditionalPath = [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateE];
 * const triadPath = ComposeTriadPath(jointPath, conditionalPath);
 * // triadPath: [TriadStateIndex.SS, TriadStateIndex.MM, TriadStateIndex.EE]
 * ```
 */
export function ComposeTriadPath(path1: SmideStateIndex[], path2: SmideStateIndex[]): TriadStateIndex[] {
    // Map (Y_smide, Z_smide) to TriadStateIndex.  Per LaTeX
    // `\composetriadpathfromjointcondpaths` (\algoref{composepaths}).
    // In the strip-J refactor, both Y and Z components live in the
    // 5-state SMIDE alphabet (the 6-state J-aware cond pair HMM is
    // gone), so the algorithm simplifies — there is no separate J
    // case to handle in path2.
    function triadIndex(y: SmideStateIndex, z: SmideStateIndex): TriadStateIndex {
        for (let k = 0; k < TriadHMM.NUM_STATES; ++k) {
            const [a, b] = TriadStateToYZ(k as TriadStateIndex);
            if (a === y && b === z) return k as TriadStateIndex;
        }
        throw new Error(`No TriadStateIndex for (Y=${y}, Z=${z})`);
    }
    let i = 0, j = 0;
    const n2 = path2.length;
    const result: TriadStateIndex[] = [];
    // Start state
    result.push(triadIndex(path1[i], path2[j]));
    while (path1[i] !== SmideStateIndex.SmideStateE) {
        if (path1[i] !== SmideStateIndex.SmideStateD) {
            // Consume any consecutive I states in path2 (Z inserts; Y stays put).
            while (j + 1 < n2 && path2[j + 1] === SmideStateIndex.SmideStateI) {
                j++;
                result.push(triadIndex(path1[i], path2[j]));
            }
        }
        i++;
        if (path1[i] === SmideStateIndex.SmideStateD) {
            // Y deletes; Z stays from previous step.
            result.push(triadIndex(path1[i], path2[j]));
        } else if (path1[i] === SmideStateIndex.SmideStateM
                || path1[i] === SmideStateIndex.SmideStateI) {
            j++;
            if (path2[j] === SmideStateIndex.SmideStateM
                || path2[j] === SmideStateIndex.SmideStateD) {
                result.push(triadIndex(path1[i], path2[j]));
            } else {
                throw new Error(`Unaccepted input token in path2: ${path2[j]} at index ${j}`);
            }
        }
    }
    // Check that we reached the end of both paths correctly (j lags by one)
    if (i !== path1.length - 1 || j !== path2.length - 2) {
        throw new Error(`Invalid path composition: ${path1} ${path2}`);
    }
    // End state
    result.push(triadIndex(path1[i], path2[j+1]));
    return result;
}


/**
 * Pair HMM representation of a triad gap subgraph.
 *
 * Constructed by buildTriadGapHMM from a TriadHMM, an anchor set, and a
 * specific (entry, exit) anchor pair. The resulting Pair HMM has:
 *   - State 0: virtual start (S^gap), corresponding to the entry anchor X
 *     in the original triad.
 *   - States 1..numStates-2: the gap states (subset of TriadStateIndex,
 *     excluding anchors and SS, EE, plus ID if not itself an anchor).
 *   - State numStates-1: virtual end (E^gap), corresponding to the exit
 *     anchor Y in the original triad.
 *
 * State types are reclassified from the (l, n) emission perspective:
 *   - StateTypeM: gap state emits one l-residue and one n-residue (does
 *     not occur for either of the two anchor sets used by the algorithms
 *     in mcmc.ts, since MM is always an anchor).
 *   - StateTypeI: gap state emits one n-residue.
 *   - StateTypeD: gap state emits one l-residue.
 *   - StateTypeN: gap state emits nothing (only ID, eliminated unless an
 *     anchor).
 */
export type TriadGapHMM = {
    numStates: Integer;
    /** Triad state indices for entries 1..numStates-2 of the gap subgraph. */
    gapStates: TriadStateIndex[];
    /** State types per HMM state index. */
    stateTypes: PairHMMStateType[];
    /** Log-form transition matrix tLog[i][j] = log Pr(i → j) over the new state space.
     *  -Infinity encodes structural zeros. */
    tLog: Real[][];
};


/**
 * Classifies a triad state by what its entry emits in the (l, n) view.
 * MM contributes both l and n; MD, Ds, Dm, Di, Dd contribute l only;
 * IM, sI, mI, iI contribute n only; ID contributes nothing.
 */
function classifyTriadGapState(k: TriadStateIndex): PairHMMStateType {
    switch (k) {
        case TriadStateIndex.MM:
            return PairHMMStateType.StateTypeM;
        case TriadStateIndex.MD:
        case TriadStateIndex.Ds:
        case TriadStateIndex.Dm:
        case TriadStateIndex.Di:
        case TriadStateIndex.Dd:
            return PairHMMStateType.StateTypeD;
        case TriadStateIndex.IM:
        case TriadStateIndex.sI:
        case TriadStateIndex.mI:
        case TriadStateIndex.iI:
            return PairHMMStateType.StateTypeI;
        case TriadStateIndex.ID:
            return PairHMMStateType.StateTypeN;
        default:
            throw new Error(`Cannot classify triad gap state ${k}`);
    }
}


/**
 * Builds a TriadGapHMM from a triad HMM, an anchor set, and a chosen
 * (entry, exit) anchor pair.
 *
 * If ID is not in the anchor set, ID is eliminated by Schur complement
 * (via TriadElim) before constructing the gap subgraph; otherwise the
 * full triad HMM transitions are used. The resulting Pair HMM's Forward
 * likelihood, evaluated on dummy length-d, length-s unit "PSWM" inputs,
 * equals the sum of triad path probabilities over all paths from X to Y
 * that emit d D-symbols and s I-symbols and visit no anchor in between.
 *
 * @see logTriadGapBlockProb for the higher-level entry point.
 */
export function buildTriadGapHMM(
    triadHMM: TriadHMM,
    anchorSet: ReadonlySet<TriadStateIndex>,
    X: TriadStateIndex,
    Y: TriadStateIndex
): TriadGapHMM {
    if (!anchorSet.has(X) && X !== TriadStateIndex.SS) {
        throw new Error(`Entry anchor ${X} not in anchor set and not SS`);
    }
    if (!anchorSet.has(Y) && Y !== TriadStateIndex.EE) {
        throw new Error(`Exit anchor ${Y} not in anchor set and not EE`);
    }

    // Step 1: eliminate ID if it is not itself an anchor
    const elim = anchorSet.has(TriadStateIndex.ID) ? triadHMM : TriadElim(triadHMM);
    const elimLogT = elim.getLogTransitionMatrix();

    // Step 2: identify gap states (non-anchor, non-SS, non-EE; non-ID if eliminated)
    const allTriadStates: TriadStateIndex[] = Array.from(
        { length: TriadHMM.NUM_STATES }, (_, i) => i as TriadStateIndex
    );
    const gapStates: TriadStateIndex[] = [];
    for (const k of allTriadStates) {
        if (k === TriadStateIndex.SS || k === TriadStateIndex.EE) continue;
        if (anchorSet.has(k)) continue;
        if (!anchorSet.has(TriadStateIndex.ID) && k === TriadStateIndex.ID) continue;
        gapStates.push(k);
    }

    // Step 3: build the new HMM with virtual S^gap and E^gap
    const numStates = gapStates.length + 2;
    const S_gap = 0;
    const E_gap = numStates - 1;

    // Map triad state -> new internal index
    const triadToInternal = new Map<TriadStateIndex, Integer>();
    gapStates.forEach((k, i) => triadToInternal.set(k, i + 1));

    // Allocate log-form transition matrix (default -Infinity = log 0)
    const tLog: Real[][] = Array.from({ length: numStates }, () =>
        Array<Real>(numStates).fill(-Infinity)
    );

    for (const k of gapStates) {
        tLog[S_gap][triadToInternal.get(k)!] = elimLogT[X][k];
    }
    tLog[S_gap][E_gap] = elimLogT[X][Y];

    for (const k1 of gapStates) {
        for (const k2 of gapStates) {
            tLog[triadToInternal.get(k1)!][triadToInternal.get(k2)!] = elimLogT[k1][k2];
        }
    }

    for (const k of gapStates) {
        tLog[triadToInternal.get(k)!][E_gap] = elimLogT[k][Y];
    }

    const stateTypes: PairHMMStateType[] = new Array<PairHMMStateType>(numStates);
    stateTypes[S_gap] = PairHMMStateType.StateTypeS;
    stateTypes[E_gap] = PairHMMStateType.StateTypeE;
    for (const k of gapStates) {
        stateTypes[triadToInternal.get(k)!] = classifyTriadGapState(k);
    }

    return { numStates, gapStates, stateTypes, tLog };
}


/**
 * Dedicated 2D dynamic-programming matrix for triad gap-block probabilities.
 *
 * Fills a (dMax+1) x (sMax+1) x numStates log-probability matrix once;
 * the gap-block probability for any (d, s) with d <= dMax and s <= sMax
 * is then read in O(1) from getLogProb(d, s).
 *
 * The recurrence mirrors the general Pair HMM Forward algorithm of
 * smide.ts but is specialized for:
 *   - dummy alphabet (no PSWM lookups, no emission factor),
 *   - small state space (typically <= 9 emitting states + S^gap + E^gap),
 *   - no M-type emitter (because MM is always in the anchor set; M-type
 *     contribution to the recurrence is therefore omitted).
 *
 * Memory: (dMax+1) * (sMax+1) * numStates Real entries.
 *
 * @see buildTriadGapHMM for constructing the underlying Pair HMM.
 * @see logTriadGapBlockProb for a one-shot wrapper that builds and
 *      queries this matrix in a single call.
 */
export class TriadGapBlockMatrix {
    public hmm: TriadGapHMM;
    public dMax: Integer;
    public sMax: Integer;
    /** logF[d][s][k] = log Pr(start at S^gap, consume d D-emissions and s I-emissions, end in state k).
     *  Populated only on the TS fallback path; WASM path leaves this empty and
     *  delegates queries to `wasmMat`. */
    public logF: Real[][][];
    private wasmMat: { get_log_prob(d: number, s: number): number } | null = null;

    constructor(hmm: TriadGapHMM, dMax: Integer, sMax: Integer) {
        this.hmm = hmm;
        this.dMax = dMax;
        this.sMax = sMax;
        this.logF = [];

        // WASM-accelerated path when available.  See ts/wasm/triad-gap-wasm.ts.
        // Lazy ESM-compatible require.
        const { makeTriadGapBlockMatrixWasm } = _localRequire('./wasm/triad-gap-wasm');
        const wasmMat = makeTriadGapBlockMatrixWasm(hmm.tLog, hmm.stateTypes, dMax, sMax);
        if (wasmMat) {
            this.wasmMat = wasmMat;
            return;
        }

        // TS fallback path.
        const N = hmm.numStates;
        const S = 0;
        const E = N - 1;
        const logT: Real[][] = hmm.tLog;

        // Allocate 3D matrix initialized to -Infinity (= log 0)
        this.logF = new Array(dMax + 1);
        for (let d = 0; d <= dMax; d++) {
            this.logF[d] = new Array(sMax + 1);
            for (let s = 0; s <= sMax; s++) {
                this.logF[d][s] = new Array<Real>(N).fill(-Infinity);
            }
        }

        // Initial: S^gap occupied at (0, 0)
        this.logF[0][0][S] = 0;

        // Precompute lists of D-type and I-type internal state indices
        const dStates: Integer[] = [];
        const iStates: Integer[] = [];
        for (let k = 1; k < N - 1; k++) {
            if (hmm.stateTypes[k] === PairHMMStateType.StateTypeD) dStates.push(k);
            else if (hmm.stateTypes[k] === PairHMMStateType.StateTypeI) iStates.push(k);
            // M-type and N-type should not appear under the algorithms in mcmc.ts;
            // if they do, they are silently skipped (logF stays at -Infinity).
        }

        // 2D DP: fill (d, s, k) in lexicographic (d, s) order.
        for (let d = 0; d <= dMax; d++) {
            for (let s = 0; s <= sMax; s++) {
                // Emitting states first
                if (d > 0) {
                    for (const k of dStates) {
                        const incoming: Real[] = new Array(N);
                        for (let kp = 0; kp < N; kp++) {
                            incoming[kp] = this.logF[d - 1][s][kp] + logT[kp][k];
                        }
                        this.logF[d][s][k] = logSumExp(incoming);
                    }
                }
                if (s > 0) {
                    for (const k of iStates) {
                        const incoming: Real[] = new Array(N);
                        for (let kp = 0; kp < N; kp++) {
                            incoming[kp] = this.logF[d][s - 1][kp] + logT[kp][k];
                        }
                        this.logF[d][s][k] = logSumExp(incoming);
                    }
                }
                // E^gap last (no emission, sums incoming at the same (d, s))
                const incomingE: Real[] = new Array(N);
                for (let kp = 0; kp < N; kp++) {
                    incomingE[kp] = this.logF[d][s][kp] + logT[kp][E];
                }
                this.logF[d][s][E] = logSumExp(incomingE);
            }
        }
    }

    /**
     * Returns log Pr(gap block of size (d, s) from S^gap to E^gap).
     *
     * @throws Error if (d, s) is out of bounds.
     */
    getLogProb(d: Integer, s: Integer): Real {
        if (d < 0 || d > this.dMax || s < 0 || s > this.sMax) {
            throw new Error(`Block size (${d}, ${s}) out of bounds (${this.dMax}, ${this.sMax})`);
        }
        if (this.wasmMat) return this.wasmMat.get_log_prob(d, s);
        return this.logF[d][s][this.hmm.numStates - 1];
    }
}


/**
 * Computes log Pr(gap block) under the triad gap subgraph defined by
 * (triadHMM, anchorSet, X, Y), for a block of size (d, s).
 *
 * Builds the gap HMM and a single-cell DP matrix in one shot. For batches
 * of blocks sharing the same (X, Y) anchor pair, prefer constructing a
 * single TriadGapBlockMatrix with the maximum (d, s) and reading multiple
 * gap-block probabilities from it.
 */
export function logTriadGapBlockProb(
    triadHMM: TriadHMM,
    anchorSet: ReadonlySet<TriadStateIndex>,
    X: TriadStateIndex,
    Y: TriadStateIndex,
    d: Integer,
    s: Integer
): Real {
    const hmm = buildTriadGapHMM(triadHMM, anchorSet, X, Y);
    const mat = new TriadGapBlockMatrix(hmm, d, s);
    return mat.getLogProb(d, s);
}
