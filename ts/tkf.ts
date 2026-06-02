
import { Integer, Real, Util, logSumExp, RandomNumberGenerator } from "./mathutil";
import { RateMatrix } from "./submat";
import { PairHMM, PairHMMStateType, StateIndex, StateTransitionMatrix, EmissionFunction, StateTypeFunction } from './hmm';
import { SmidePairHMM, SmideStateIndex } from "./smide";
import { Alphabet, SymIndex } from "./sequence";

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
 * `temperature` (default 1) is used by replica-tempered MCMC kernels.  It
 * is a "model-wide" temperature: every per-step log-probability the model
 * contributes — transition log-weights, emission log-weights, the
 * Felsenstein column log-probability, and the per-node marginal-length
 * log-probability — gets scaled by `1 / temperature`.  Equivalently,
 * each probability `p` becomes `p^(1/T)` before being multiplied into a
 * path or history weight.  At `T = 1` (or undefined) behaviour is
 * bit-for-bit identical to the untempered model.  At `T > 1` the model
 * flattens, raising proposal-density probability of moves like ID-state
 * insertion in the triad HMM, which is what lets hot chains escape
 * empty-state traps and similar slow-mixing regions.
 *
 * The replica-tempered kernel in `ts/replica-mcmc.ts` runs N chains at a
 * ladder of temperatures and swaps adjacent chains' states with the
 * standard MC³ acceptance criterion, computed on the *untempered*
 * target.  See `runReplicaMCMC`.
 */
export type TKF92Params = {
    sub: RateMatrix; // substitution rate matrix
    indel: TKF92IndelParams;
    temperature?: Real;  // default undefined ≡ 1; >= 1 means flatter
};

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
    const gamma = one_minus_alpha === 0 ? 0
        : clamp01(1 - (mu * beta) / (lambda * one_minus_alpha));

    const nu = r + (1 - r) * (lambda / mu);

    const alphabet = params.sub.getAlphabetMapping().augmentedAlph;
    const pi = params.sub.getEqmProbs();
    const exp_Qt = params.sub.exp(t).toArray() as Real[][];

    return { alpha, beta, gamma, kappa, nu, alphabet, pi, exp_Qt };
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
        // Build the transition matrix as per the latex definition
        // States: S, M, I, D, E (indices: 0,1,2,3,4)
        const { alpha, beta, gamma, kappa, nu } = probs;
        const r = params.indel.r;

        // Transition matrix: 5x5
        const T = [
            // S
            [0, (1 - beta) * kappa * alpha, beta, (1 - beta) * kappa * (1 - alpha), (1 - beta) * (1 - kappa)],
            // M
            [0, r + (1 - r) * (1 - beta) * kappa * alpha, (1 - r) * beta, (1 - r) * (1 - beta) * kappa * (1 - alpha), (1 - r) * (1 - beta) * (1 - kappa)],
            // I
            [0, (1 - r) * (1 - beta) * kappa * alpha, r + (1 - r) * beta, (1 - r) * (1 - beta) * kappa * (1 - alpha), (1 - r) * (1 - beta) * (1 - kappa)],
            // D
            [0, (1 - r) * (1 - gamma) * kappa * alpha, (1 - r) * gamma, r + (1 - r) * (1 - gamma) * kappa * (1 - alpha), (1 - r) * (1 - gamma) * (1 - kappa)],
            // E
            [0, 0, 0, 0, 0]
        ];
        // Emission weight is pi * exp_Qt
        const match = Array.from({ length: probs.pi.length },
             (_, i) => Array.from({ length: probs.pi.length },
                 (_, j) => probs.pi[i] * probs.exp_Qt[i][j]));

        // Apply optional model-wide temperature.  See `TKF92Params`.
        // At T = 1 (default) `temperWeights` returns the input unchanged.
        this.setTransitionMatrix(temperWeights(T, params.temperature));
        this.setEmissionProbabilities(
            temperWeights(match, params.temperature),
            temperWeights1D(probs.pi, params.temperature),
            temperWeights1D(probs.pi, params.temperature),
        );
    }
}

/**
 * State indices for the 6-state TKF92 conditional pair HMM.
 *
 * The 6-state structure {S, M, J, I, D, E} is required because the
 * singlet's emission weight differs between the first ancestor residue
 * (κ) and subsequent residues (ν = r + (1-r)κ).  J is the
 * "pre-immortal-link" insert state, reachable only from S; I is the
 * "post-immortal-link" insert state, reachable from M, I, D.
 *
 * Numbering: S, M, I, D, E mirror their {@link SmideStateIndex}
 * counterparts (0..4) so a CondPair index accidentally cast to a Smide
 * index keeps the same semantics for the shared five states.  J is at
 * index 5 (non-overlapping with Smide) so any leakage of a J state
 * through a Smide code path is detectable: Smide-sized lookup tables
 * have length 5 and will fault or be obviously out of range.
 *
 * See LaTeX §"TKF92 conditional pair HMM transition matrix"
 * (`\seclabel{tkfcondmatrix}`).
 */
export const enum CondPairStateIndex {
    CondPairStateS = 0,
    CondPairStateM = 1,
    CondPairStateI = 2,
    CondPairStateD = 3,
    CondPairStateE = 4,
    CondPairStateJ = 5,
}

/** Path through the 6-state TKF92 conditional pair HMM (S, M, J, I, D, E),
 *  with J distinct from I.  Counterpart to {@link SmideStatePath} for the
 *  5-state joint pair HMM.  Used by {@link SplitTriadPath} and
 *  {@link ComposeTriadPath} to preserve the J/I distinction. */
export type CondPairStatePath = CondPairStateIndex[];

/** Cardinality of {@link CondPairStateIndex} (= 6).  Use this anywhere
 *  a DP needs to allocate a state-indexed table whose width is
 *  independent of the integer values assigned to individual states. */
export const NUM_COND_STATES: Integer = 6;

/** Non-end states of the 6-state TKF92 conditional pair HMM, ordered
 *  arbitrarily.  Convenient for `for (const s of COND_NONEND)` loops
 *  in 2-branch DP code. */
export const COND_NONEND: CondPairStateIndex[] = [
    CondPairStateIndex.CondPairStateS,
    CondPairStateIndex.CondPairStateM,
    CondPairStateIndex.CondPairStateI,
    CondPairStateIndex.CondPairStateD,
    CondPairStateIndex.CondPairStateJ,
];

/**
 * Conditional pairwise HMM for the TKF92 model.
 *
 * This is the WFST `JointPairHMM / Singlet` -- the proper TKF92
 * conditional pair HMM.  It has 6 states {S, M, J, I, D, E} where J
 * and I are both insert-type states, distinguished by whether any
 * ancestor residue has been consumed yet.  J is only reachable from
 * S (and via J→J self-loop); I is reachable from M, I, D.
 *
 * The 6-state form is canonical: Singlet ∘ this WFST = JointPairHMM
 * exactly.  See LaTeX `\condpairmatrix` / `\condpairhmm`
 * (`tkfcondmatrix`, `tkfcond`).
 *
 * This HMM is used both as the proposal-density transducer in MCMC
 * moves (inside the Triad HMM) and as the per-branch model in the
 * forward simulator and the 2-leaf marginal-likelihood oracle DPs.
 * Standalone use sites (simulator.ts, marginal.ts) read its 6×6
 * transition matrix via `getTransitionMatrix()` and run their own DPs.
 */
export class TKF92CondPairHMM implements PairHMM {
    private alphabet: Alphabet;
    private nStates: Integer = 6;
    private t: Real[][];          // 6×6 transition matrix
    private subEmit: Real[][];    // |α| × |α| match emissions (= exp(Qt))
    private insEmit: Real[];      // |α| insert emissions (used for both J and I states)

    constructor(params: TKF92Params, t: Real) {
        const probs = ComputeTKFProbs(params, t);
        this.alphabet = probs.alphabet;
        const { alpha, beta, gamma, kappa, nu } = probs;
        const r = params.indel.r;
        const oneMinusR = 1 - r;
        const oneMinusBeta = 1 - beta;
        const oneMinusGamma = 1 - gamma;
        const oneMinusAlpha = 1 - alpha;

        // 6×6 transition matrix.  Filled by enum-name so the storage is
        // independent of the integer values in CondPairStateIndex (the
        // S/M/I/D/E indices mirror Smide and J is at 5 to avoid the
        // J-vs-I confusion that historically caused bugs).  Structural
        // zeros: S cannot reach I; M, I, D cannot reach J; J → I and
        // I → J are both 0.  See LaTeX §"TKF92 conditional pair HMM
        // transition matrix" for the derivation.
        const S = CondPairStateIndex.CondPairStateS;
        const M = CondPairStateIndex.CondPairStateM;
        const J = CondPairStateIndex.CondPairStateJ;
        const I = CondPairStateIndex.CondPairStateI;
        const D = CondPairStateIndex.CondPairStateD;
        const E = CondPairStateIndex.CondPairStateE;
        const T: Real[][] = Array.from({ length: 6 }, () => new Array<Real>(6).fill(0));

        // S row: WFST entries with κ-divisor for M/D, 1-κ for E.
        T[S][M] = oneMinusBeta * alpha;
        T[S][J] = beta;
        T[S][D] = oneMinusBeta * oneMinusAlpha;
        T[S][E] = oneMinusBeta;

        // M row: ν-divisor for M/D, 1 for E (= (1-r)(1-β)(1-κ)/(1-ν)).
        T[M][M] = (r + oneMinusR * oneMinusBeta * kappa * alpha) / nu;
        T[M][I] = oneMinusR * beta;
        T[M][D] = (oneMinusR * oneMinusBeta * kappa * oneMinusAlpha) / nu;
        T[M][E] = oneMinusBeta;

        // J row: no κ/ν factor on M/D (κ canceled by singlet's pre-emit divisor);
        // J → E carries factor (1-r) (from (1-κ) divisor at start).
        T[J][M] = oneMinusR * oneMinusBeta * alpha;
        T[J][J] = r + oneMinusR * beta;                                     // self-loop
        T[J][D] = oneMinusR * oneMinusBeta * oneMinusAlpha;
        T[J][E] = oneMinusR * oneMinusBeta;

        // I row: identical to standard 5-state I row.
        T[I][M] = (oneMinusR * oneMinusBeta * kappa * alpha) / nu;
        T[I][I] = r + oneMinusR * beta;                                     // self-loop
        T[I][D] = (oneMinusR * oneMinusBeta * kappa * oneMinusAlpha) / nu;
        T[I][E] = oneMinusBeta;

        // D row: standard, ν-divisor for M/D self-loop, 1-γ for E.
        T[D][M] = (oneMinusR * oneMinusGamma * kappa * alpha) / nu;
        T[D][I] = oneMinusR * gamma;
        T[D][D] = (r + oneMinusR * oneMinusGamma * kappa * oneMinusAlpha) / nu;
        T[D][E] = oneMinusGamma;

        // E row: absorbing (already all-zeros).

        // Apply optional model-wide temperature.  See `TKF92Params`.
        // At T = 1 (default) these calls return the inputs unchanged.
        this.t = temperWeights(T, params.temperature);
        this.subEmit = temperWeights(probs.exp_Qt, params.temperature);
        this.insEmit = temperWeights1D(probs.pi, params.temperature);
    }

    // PairHMM interface

    getNumStates(): Integer { return this.nStates; }
    getAlphabet(): Alphabet { return this.alphabet; }
    getTransitionMatrix(): StateTransitionMatrix { return this.t.map(row => [...row]); }

    getEmissionFunction(): EmissionFunction {
        return (state: StateIndex, anc: SymIndex | null, desc: SymIndex | null): Real => {
            switch (state as CondPairStateIndex) {
                case CondPairStateIndex.CondPairStateS:
                case CondPairStateIndex.CondPairStateE:
                    return (anc === null && desc === null) ? 1 : 0;
                case CondPairStateIndex.CondPairStateM:
                    return (anc !== null && desc !== null) ? this.subEmit[anc][desc] : 0;
                case CondPairStateIndex.CondPairStateJ:
                case CondPairStateIndex.CondPairStateI:
                    return (anc === null && desc !== null) ? this.insEmit[desc] : 0;
                case CondPairStateIndex.CondPairStateD:
                    return (anc !== null && desc === null) ? 1 : 0;
                default:
                    return 0;
            }
        };
    }

    getStateTypeFunction(): StateTypeFunction {
        return (state: StateIndex): PairHMMStateType => {
            switch (state as CondPairStateIndex) {
                case CondPairStateIndex.CondPairStateS: return PairHMMStateType.StateTypeS;
                case CondPairStateIndex.CondPairStateM: return PairHMMStateType.StateTypeM;
                case CondPairStateIndex.CondPairStateJ: return PairHMMStateType.StateTypeI;
                case CondPairStateIndex.CondPairStateI: return PairHMMStateType.StateTypeI;
                case CondPairStateIndex.CondPairStateD: return PairHMMStateType.StateTypeD;
                case CondPairStateIndex.CondPairStateE: return PairHMMStateType.StateTypeE;
                default:
                    throw new Error(`Unknown CondPairStateIndex: ${state}`);
            }
        };
    }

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
    sJ = 1,   // (Y=Sta, Z=J) -- the pre-immortal-link insert in Z, reachable only from SS
    MM = 2,
    mI = 3,
    MD = 4,
    IM = 5,
    iI = 6,
    ID = 7,
    Ds = 8,
    Dj = 9,   // (Y=Del, Z=j) -- reachable from sJ via Y D-update (Z stays at J)
    Dm = 10,
    Di = 11,
    Dd = 12,
    EE = 13,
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
        case TriadStateIndex.sJ:
        case TriadStateIndex.mI:
        case TriadStateIndex.IM:
        case TriadStateIndex.iI:
            return PairHMMStateType.StateTypeI;
        case TriadStateIndex.MD:
        case TriadStateIndex.Ds:
        case TriadStateIndex.Dj:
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
 * Y is in the joint pair HMM (SMIDE 5-state); Z is in the conditional
 * pair HMM (CondPair 6-state, with J distinct from I).  Only sJ has
 * Z = J; Dj has Z = j (= J that did not just update); other "Ins"
 * states have Z = I (the post-immortal-link insert).
 */
export function TriadStateToYZ(state: TriadStateIndex): [SmideStateIndex, CondPairStateIndex] {
    switch (state) {
        case TriadStateIndex.SS:
            return [SmideStateIndex.SmideStateS, CondPairStateIndex.CondPairStateS];
        case TriadStateIndex.MM:
            return [SmideStateIndex.SmideStateM, CondPairStateIndex.CondPairStateM];
        case TriadStateIndex.sJ:
            return [SmideStateIndex.SmideStateS, CondPairStateIndex.CondPairStateJ];
        case TriadStateIndex.mI:
            return [SmideStateIndex.SmideStateM, CondPairStateIndex.CondPairStateI];
        case TriadStateIndex.IM:
            return [SmideStateIndex.SmideStateI, CondPairStateIndex.CondPairStateM];
        case TriadStateIndex.iI:
            return [SmideStateIndex.SmideStateI, CondPairStateIndex.CondPairStateI];
        case TriadStateIndex.MD:
            return [SmideStateIndex.SmideStateM, CondPairStateIndex.CondPairStateD];
        case TriadStateIndex.ID:
            return [SmideStateIndex.SmideStateI, CondPairStateIndex.CondPairStateD];
        case TriadStateIndex.Ds:
            return [SmideStateIndex.SmideStateD, CondPairStateIndex.CondPairStateS];
        case TriadStateIndex.Dj:
            return [SmideStateIndex.SmideStateD, CondPairStateIndex.CondPairStateJ];
        case TriadStateIndex.Dm:
            return [SmideStateIndex.SmideStateD, CondPairStateIndex.CondPairStateM];
        case TriadStateIndex.Di:
            return [SmideStateIndex.SmideStateD, CondPairStateIndex.CondPairStateI];
        case TriadStateIndex.Dd:
            return [SmideStateIndex.SmideStateD, CondPairStateIndex.CondPairStateD];
        case TriadStateIndex.EE:
            return [SmideStateIndex.SmideStateE, CondPairStateIndex.CondPairStateE];
        default:
            throw new Error(`Unknown TriadStateIndex: ${state}`);
    }
}

/**
 * Backwards-compatible: returns (Y SMIDE, Z SMIDE) by collapsing
 * Z=J → Z=I.  Used by callers that work with SMIDE state paths
 * (e.g., `SplitTriadPath`, `ComposeTriadPath`).  Note: this collapses
 * the pre/post-immortal-link distinction in the returned Z component;
 * use `TriadStateToYZ` if that distinction matters.
 */
export function TriadStateToSmideStates(state: TriadStateIndex): [SmideStateIndex, SmideStateIndex] {
    const [y, z] = TriadStateToYZ(state);
    const condToSmide = (c: CondPairStateIndex): SmideStateIndex => {
        switch (c) {
            case CondPairStateIndex.CondPairStateS: return SmideStateIndex.SmideStateS;
            case CondPairStateIndex.CondPairStateM: return SmideStateIndex.SmideStateM;
            case CondPairStateIndex.CondPairStateJ: return SmideStateIndex.SmideStateI;
            case CondPairStateIndex.CondPairStateI: return SmideStateIndex.SmideStateI;
            case CondPairStateIndex.CondPairStateD: return SmideStateIndex.SmideStateD;
            case CondPairStateIndex.CondPairStateE: return SmideStateIndex.SmideStateE;
        }
    };
    return [y, condToSmide(z)];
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
    // Number of states in TriadHMM (14 with the new sJ + Dj split; see LaTeX
    // §"TKF92 triad HMM" for the state list).
    static readonly NUM_STATES = 14;

    // Transition matrix: t[from][to]
    public t: Real[][];

    /**
     * Constructs a Triad HMM from constituent joint and conditional pairwise HMMs.
     *
     * Builds the 14-state Triad HMM (LaTeX §"TKF92 triad HMM") by combining
     * the 5-state joint pair HMM (Y component) with the 6-state conditional
     * pair HMM (Z component, with J = pre-immortal-link insert distinct from
     * I = post-immortal-link insert).  The Z-only update rule (rule 2 in the
     * LaTeX) allows Z to enter either J or I (both are Ins-type states); the
     * cond pair HMM's outgoing transitions structurally enforce that S can
     * only reach J and that M, I, D can only reach I.
     */
    constructor (tkfJoint: TKF92JointPairHMM, tkfCond: TKF92CondPairHMM) {
        this.t = Array.from({ length: TriadHMM.NUM_STATES }, () =>
            Array(TriadHMM.NUM_STATES).fill(0)
        );
        const tJoint = tkfJoint.getTransitionMatrix();
        const tCond = tkfCond.getTransitionMatrix();  // 6×6

        const isCondIns = (s: CondPairStateIndex): boolean =>
            s === CondPairStateIndex.CondPairStateJ || s === CondPairStateIndex.CondPairStateI;

        for (let i = 0; i < TriadHMM.NUM_STATES; i++) {
            for (let j = 0; j < TriadHMM.NUM_STATES; j++) {
                const [i1, i2] = TriadStateToYZ(i as TriadStateIndex);
                const [j1, j2] = TriadStateToYZ(j as TriadStateIndex);

                if (j === TriadStateIndex.SS || i === TriadStateIndex.EE) {
                    this.t[i][j] = 0; // No transitions into SS or out of EE
                } else if (i1 !== SmideStateIndex.SmideStateD && j1 === i1 && isCondIns(j2)) {
                    // Z-only update: Y stays at i1 (which can't be D under rule 1),
                    // Z enters an Ins-type state (J or I).  Per the LaTeX:
                    //   t_{ik,jl} = tz_{kl}  if i ≠ D, l ∈ {J, I}, and j = toLower(i).
                    // The cond pair HMM's structural zeros (S→I = 0, M/I/D → J = 0)
                    // automatically suppress unreachable target J/I states.
                    this.t[i][j] = tCond[i2][j2];
                } else if (j === TriadStateIndex.EE
                          || ((j1 === SmideStateIndex.SmideStateM || j1 === SmideStateIndex.SmideStateI)
                           && (j2 === CondPairStateIndex.CondPairStateM || j2 === CondPairStateIndex.CondPairStateD))) {
                    // Combined Y+Z update: Y → M/I (or Fin), Z → M/D (or Fin).
                    this.t[i][j] = tJoint[i1][j1] * tCond[i2][j2];
                } else if (j1 === SmideStateIndex.SmideStateD && j2 === i2) {
                    // Y → D with Z staying (lowercase Z in target).  No Z transition
                    // weight contributes; only the Y-side joint weight matters.
                    this.t[i][j] = tJoint[i1][j1];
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

    /**
     * Returns a copy of the transition matrix.
     * 
     * @returns Deep copy of the transition probability matrix
     */
    getTransitionMatrix(): StateTransitionMatrix {
        return this.t.map(row => [...row]);
    }

    /**
     * Returns the emission function for the Triad HMM.
     * 
     * The emission function determines the probability of emitting a particular
     * symbol from a given state. For the Triad HMM, emission probabilities are
     * deterministic based on the state-symbol correspondence.
     * 
     * @returns Function that computes emission probabilities for state/symbol combinations
     */
    getEmissionFunction(): EmissionFunction {
        return (state: StateIndex,
                ancestorSymbol: SymIndex | null,
                descendantSymbol: SymIndex | null): Real => {
            if (ancestorSymbol !== null)
                return 0;
            if (state === TriadStateIndex.SS || state === TriadStateIndex.EE)
                return descendantSymbol === null ? 1 : 0;
            // For other states, return 1 for M, I, D symbols, 0 otherwise
            const sym = descendantSymbol as MidAlphabetSymIndex;
            return (((sym === MidAlphabetSymIndex.M && state === TriadStateIndex.MM)
                 || (sym === MidAlphabetSymIndex.I && TriadStateType(state) === PairHMMStateType.StateTypeI)
                 || (sym === MidAlphabetSymIndex.D && TriadStateType(state) === PairHMMStateType.StateTypeD))
                   ? 1 : 0);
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
        return this.t[i][j];
    }

    /**
     * Sets the transition probability from one state to another.
     * 
     * This method allows direct modification of the transition matrix,
     * which is useful for algorithms like null state elimination.
     * 
     * @param i - Source state index
     * @param j - Target state index
     * @param value - New transition probability value
     */
    setTransition(i: TriadStateIndex, j: TriadStateIndex, value: Real): void {
        this.t[i][j] = value;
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
    // Deep copy of transition matrix
    const t = m.getTransitionMatrix().map(row => [...row]);
    // Compute the geometric sum for self-loop at insdel
    const q = t[INSDEL][INSDEL];
    const qsum = q < 1 ? 1 / (1 - q) : 0;
    // For all i != insdel, j != insdel, add paths that go through insdel
    for (let i = 0; i < N; i++) {
        if (i === INSDEL) continue;
        for (let j = 0; j < N; j++) {
            if (j === INSDEL) continue;
            // Add t[i][insdel] * qsum * t[insdel][j]
            const via = t[i][INSDEL] * qsum * t[INSDEL][j];
            t[i][j] += via;
        }
    }
    // Remove all transitions into and out of insdel (including self-loop)
    for (let i = 0; i < N; i++) {
        t[i][INSDEL] = 0;
        t[INSDEL][i] = 0;
    }
    // Build new TriadHMM with the updated transition matrix
    const elim = Object.create(Object.getPrototypeOf(m)) as TriadHMM;
    elim.t = t;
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

        // DP
        const emitFunc = model.getEmissionFunction();
        const trans = model.getTransitionMatrix();
        const logTrans = trans.map(row => row.map(p => Util.log(p)));
        const allStates : TriadStateIndex[] = Array.from({ length: this.nStates }, (_, i) => i as TriadStateIndex);
        const allEmitStates : TriadStateIndex[] = allStates.filter(s => s !== TriadStateIndex.SS && s !== TriadStateIndex.EE && s !== TriadStateIndex.ID);
        for (let pos = 1; pos <= this.pathLength; pos++) {
            allEmitStates.forEach((j) => {
                const sym = this.output[pos - 1];
                const emitProb = emitFunc(j, null, sym);
                if (emitProb == 1)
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

        const emitFunc = this.model.getEmissionFunction();
        const trans = this.model.getTransitionMatrix();
        const logTrans = trans.map(row => row.map(p => Util.log(p)));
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
    // Get original transition matrix (with null state)
    const t = model.getTransitionMatrix();
    // Compute geometric sum for self-loop at insdel
    const q = t[INSDEL][INSDEL];
    // NaN-guard (added 2026-05-24): if the triad transition matrix has
    // a non-finite ID self-loop, the Geometric(1−q) sampler below
    // becomes a non-terminating loop.  Throw eagerly with the failing q
    // so the upstream caller surfaces the bug instead of hanging.
    if (!Number.isFinite(q)) {
        throw new Error(`TriadRestoreNullState: non-finite t[ID][ID]=${q} in triad transition matrix`);
    }
    const qsum = q < 1 ? 1 / (1 - q) : 0;  // = sum_{k=0}^\infty (t_{ID,ID})^k

    // Work backwards through the reduced path, restoring null states
    // The algorithm is as in the pseudocode: for each transition i->k in the reduced path,
    // sample a sequence of states (possibly with insdel) connecting i to k.

    // Start from the end state
    if (path.length < 2) {
        throw new Error("Path must have at least two states (start and end).");
    }
    let restored: TriadStateIndex[] = [path[path.length - 1]];

    // Work backwards through the reduced path
    let logProb = 0;
    for (let p = path.length - 1; p > 0; p--) {
        const i = path[p-1];
        let k = path[p];
        // Insert possible null states between i and k
        while (true) {
            const pDirect = t[i][k];
            const pIndirect = t[i][INSDEL] * qsum * t[INSDEL][k];
            const kNext = [i, INSDEL];
            const pK = [pDirect / (pDirect + pIndirect), pIndirect / (pDirect + pIndirect)];
            const idx = rng() < pK[0] ? 0 : 1;
            k = kNext[idx];
            logProb += Util.log(pK[idx]);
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
export function SplitTriadPath(path: TriadStateIndex[]): [SmideStateIndex[], CondPairStatePath] {
    // f_y: for joint HMM (first coordinate, 5-state SMIDE)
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
            case TriadStateIndex.Dj:
            case TriadStateIndex.Dm:
            case TriadStateIndex.Di:
            case TriadStateIndex.Dd:
                return SmideStateIndex.SmideStateD;
            case TriadStateIndex.iI:
            case TriadStateIndex.mI:
            case TriadStateIndex.sJ:
                return null;
            default:
                throw new Error(`Unknown TriadStateIndex: ${i}`);
        }
    }
    // f_z: for conditional HMM (second coordinate, 6-state with J distinct from I).
    // Per LaTeX `\splittriadpathtojointcondpaths` (doc/tex/main.tex, f_z definition).
    // J = pre-immortal-link insert (only reachable from S in the cond HMM);
    // I = post-immortal-link insert (reachable from M, I, D).
    function f_z(i: TriadStateIndex): CondPairStateIndex | null {
        switch (i) {
            case TriadStateIndex.SS:
                return CondPairStateIndex.CondPairStateS;
            case TriadStateIndex.EE:
                return CondPairStateIndex.CondPairStateE;
            case TriadStateIndex.MM:
            case TriadStateIndex.IM:
                return CondPairStateIndex.CondPairStateM;
            case TriadStateIndex.sJ:
                return CondPairStateIndex.CondPairStateJ;
            case TriadStateIndex.mI:
            case TriadStateIndex.iI:
                return CondPairStateIndex.CondPairStateI;
            case TriadStateIndex.MD:
            case TriadStateIndex.ID:
                return CondPairStateIndex.CondPairStateD;
            case TriadStateIndex.Ds:
            case TriadStateIndex.Dj:
            case TriadStateIndex.Dm:
            case TriadStateIndex.Di:
            case TriadStateIndex.Dd:
                return null;
            default:
                throw new Error(`Unknown TriadStateIndex: ${i}`);
        }
    }
    const y: SmideStateIndex[] = [];
    const z: CondPairStateIndex[] = [];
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
export function ComposeTriadPath(path1: SmideStateIndex[], path2: CondPairStatePath): TriadStateIndex[] {
    // Map (Y_smide, Z_cond) to TriadStateIndex.  Uses TriadStateToYZ which
    // preserves the J/I distinction in the Z component (unlike the older
    // TriadStateToSmideStates which collapses J→I and produces ambiguity).
    // Per LaTeX `\composetriadpathfromjointcondpaths` (doc/tex/main.tex,
    // \algoref{composepaths}).
    function triadIndex(y: SmideStateIndex, z: CondPairStateIndex): TriadStateIndex {
        for (let k = 0; k < TriadHMM.NUM_STATES; ++k) {
            const [a, b] = TriadStateToYZ(k as TriadStateIndex);
            if (a === y && b === z) return k as TriadStateIndex;
        }
        throw new Error(`No TriadStateIndex for (Y=${y}, Z=${z})`);
    }
    let i = 0, j = 0;
    const n1 = path1.length, n2 = path2.length;
    const result: TriadStateIndex[] = [];
    // Start state
    result.push(triadIndex(path1[i], path2[j]));
    while (path1[i] !== SmideStateIndex.SmideStateE) {
        if (path1[i] !== SmideStateIndex.SmideStateD) {
            // Insert all consecutive J/I states in path2 (Z inserts; Y stays put)
            while (j + 1 < n2 && (path2[j + 1] === CondPairStateIndex.CondPairStateJ
                                   || path2[j + 1] === CondPairStateIndex.CondPairStateI)) {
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
            if (path2[j] === CondPairStateIndex.CondPairStateM
                || path2[j] === CondPairStateIndex.CondPairStateD) {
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
    /** Transition matrix t[i][j] over the new state space. */
    t: Real[][];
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
        case TriadStateIndex.Dj:
        case TriadStateIndex.Dm:
        case TriadStateIndex.Di:
        case TriadStateIndex.Dd:
            return PairHMMStateType.StateTypeD;
        case TriadStateIndex.IM:
        case TriadStateIndex.sJ:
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
    const elimT = elim.getTransitionMatrix();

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

    // Allocate transition matrix
    const t: Real[][] = Array.from({ length: numStates }, () =>
        Array<Real>(numStates).fill(0)
    );

    // S^gap -> gap states: copy elimT[X][k] for each gap state k
    for (const k of gapStates) {
        t[S_gap][triadToInternal.get(k)!] = elimT[X][k];
    }
    // S^gap -> E^gap: direct (empty gap block) transition
    t[S_gap][E_gap] = elimT[X][Y];

    // gap -> gap: copy elimT
    for (const k1 of gapStates) {
        for (const k2 of gapStates) {
            t[triadToInternal.get(k1)!][triadToInternal.get(k2)!] = elimT[k1][k2];
        }
    }

    // gap -> E^gap: copy elimT[k][Y] for each gap state k
    for (const k of gapStates) {
        t[triadToInternal.get(k)!][E_gap] = elimT[k][Y];
    }

    // State types (reclassified for the (l, n) view)
    const stateTypes: PairHMMStateType[] = new Array<PairHMMStateType>(numStates);
    stateTypes[S_gap] = PairHMMStateType.StateTypeS;
    stateTypes[E_gap] = PairHMMStateType.StateTypeE;
    for (const k of gapStates) {
        stateTypes[triadToInternal.get(k)!] = classifyTriadGapState(k);
    }

    return { numStates, gapStates, stateTypes, t };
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
    /** logF[d][s][k] = log Pr(start at S^gap, consume d D-emissions and s I-emissions, end in state k). */
    public logF: Real[][][];

    constructor(hmm: TriadGapHMM, dMax: Integer, sMax: Integer) {
        this.hmm = hmm;
        this.dMax = dMax;
        this.sMax = sMax;

        const N = hmm.numStates;
        const S = 0;
        const E = N - 1;
        const logT: Real[][] = hmm.t.map(row => row.map(p => Util.log(p)));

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
