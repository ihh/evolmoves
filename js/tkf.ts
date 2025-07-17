
import { Integer, Real, Util, logSumExp, RandomNumberGenerator } from "./mathutil";
import { RateMatrix } from "./submat";
import { PairHMM, PairHMMStateType, StateIndex, StatePath, StateTransitionMatrix, EmissionFunction, StateTypeFunction } from './hmm';
import { SmidePairHMM, SmideStateIndex } from "./smide";
import { Alphabet, SymIndex } from "./sequence";
import { all } from "mathjs";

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
 * Combined parameters for the TKF92 model including both substitution and indel components.
 */
export type TKF92Params = {
    sub: RateMatrix; // substitution rate matrix
    indel: TKF92IndelParams;
};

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
 * 
 * @param params The TKF92 model parameters
 * @param t The evolutionary time (branch length)
 * @returns The computed probabilities for use in HMM construction
 */
export function ComputeTKFProbs(params: TKF92Params, t: Real): TKFProbs {
    const { lambda, mu, r } = params.indel;
    const exp_neg_mu_t = Util.exp(-mu * t);
    const exp_neg_lambda_t = Util.exp(-lambda * t);

    const alpha = exp_neg_mu_t;
    const numerator = lambda * (exp_neg_lambda_t - exp_neg_mu_t);
    const denominator = mu * exp_neg_lambda_t - lambda * exp_neg_mu_t;
    const beta = denominator !== 0 ? numerator / denominator : 0;
    const gamma = 1 - (mu * beta) / (lambda * (1 - alpha));
    const kappa = lambda / mu;
    const nu = r + (1 - r) * (lambda / mu);

    const alphabet = params.sub.getAlphabetMapping().observedAlph;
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
     * @param params The TKF92 model parameters
     * @param t The evolutionary time (branch length)
     */
    constructor(params: TKF92Params, t: Real) {
        const probs = ComputeTKFProbs(params, t);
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
        const ones = probs.pi.map(p => 1);

        super(probs.alphabet);
        this.setEmissionProbabilities(match, probs.pi, ones);
    }
}

/**
 * Conditional pairwise HMM for the TKF92 model.
 * 
 * This HMM computes the conditional probability P(Y|X) for sequence Y
 * given ancestor sequence X under the TKF92 model. It's used for
 * forward-backward algorithms and sequence alignment.
 * 
 * The transition probabilities are normalized to condition on the
 * ancestor sequence X.
 */
export class TKF92CondPairHMM extends SmidePairHMM {
    /**
     * Constructs a TKF92 conditional pairwise HMM.
     * 
     * @param params The TKF92 model parameters
     * @param t The evolutionary time (branch length)
     */
    constructor(params: TKF92Params, t: Real) {
        const probs = ComputeTKFProbs(params, t);
        const { alpha, beta, gamma, kappa, nu } = probs;
        const r = params.indel.r;

        // Transition matrix: 5x5
        const T = [
            // S
            [0, (1 - beta) * alpha, beta, (1 - beta) * (1 - alpha), 1 - beta],
            // M
            [0, (1 / nu) * (r + (1 - r) * (1 - beta) * kappa * alpha), (1 - r) * beta, (1 / nu) * (1 - r) * (1 - beta) * kappa * (1 - alpha), 1 - beta],
            // I
            [0, (1 / nu) * (1 - r) * (1 - beta) * kappa * alpha, r + (1 - r) * beta, (1 / nu) * (1 - r) * (1 - beta) * kappa * (1 - alpha), 1 - beta],
            // D
            [0, (1 / nu) * (1 - r) * (1 - gamma) * kappa * alpha, (1 - r) * gamma, (1 / nu) * (r + (1 - r) * (1 - gamma) * kappa * (1 - alpha)), 1 - gamma],
            // E
            [0, 0, 0, 0, 0]
        ];

        const ones = probs.pi.map(p => 1);
       
        super(probs.alphabet);
        this.setEmissionProbabilities (probs.exp_Qt, probs.pi, ones);
    }
}

/**
 * Enumeration of states in the Triad HMM.
 * 
 * The Triad HMM models the evolution along two consecutive branches (grandparent->parent->child).
 * It has 13 states representing different combinations of matches, insertions, and deletions
 * on the two branches.
 */
export enum TriadStateIndex {
    SS = 0,
    sI = 1,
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
    EE = 12
}

/**
 * Maps a Triad state to its corresponding PairHMM state type.
 * 
 * @param state The Triad state
 * @returns The corresponding PairHMM state type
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
 * 
 * @param state The Triad state
 * @returns A pair of SMIDE states [first_lineage, second_lineage]
 */
export function TriadStateToSmideStates(state: TriadStateIndex): [SmideStateIndex, SmideStateIndex] {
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

/**
 * Alphabet for representing middle sequences in the Triad HMM.
 * 
 * The middle sequence encodes the evolutionary history at internal nodes,
 * with symbols representing different evolutionary events.
 */
export const MidAlphabet: Alphabet = ['N', 'M', 'I', 'D'];

/**
 * Enumeration of symbol indices in the middle alphabet.
 */
export enum MidAlphabetSymIndex {
    M = 1,  // Match
    I = 2,  // Insert
    D = 3   // Delete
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
    // Number of states in TriadHMM
    static readonly NUM_STATES = 13;

    // Transition matrix: t[from][to]
    public t: Real[][];

    constructor (tkfJoint: TKF92JointPairHMM, tkfCond: TKF92CondPairHMM) {
        // Initialize transition matrix with zeros
        this.t = Array.from({ length: TriadHMM.NUM_STATES }, () =>
            Array(TriadHMM.NUM_STATES).fill(0)
        );
        // Set up the transition probabilities according to the algorithmic form
        const tJoint = tkfJoint.getTransitionMatrix();
        const tCond = tkfCond.getTransitionMatrix();
        for (let i = 0; i < TriadHMM.NUM_STATES; i++) {
            for (let j = 0; j < TriadHMM.NUM_STATES; j++) {
                const [i1, i2] = TriadStateToSmideStates(i as TriadStateIndex);
                const [j1, j2] = TriadStateToSmideStates(j as TriadStateIndex);

                if (j === TriadStateIndex.SS || i === TriadStateIndex.EE) {
                    this.t[i][j] = 0; // No transitions to start or from end
                } else if (i1 !== SmideStateIndex.SmideStateD && j2 === SmideStateIndex.SmideStateI && j1 === i1) {
                    this.t[i][j] = tCond[i2][j2];
                } else if (j === TriadStateIndex.EE
                          || ((j1 === SmideStateIndex.SmideStateM || j1 === SmideStateIndex.SmideStateI)
                           && (j2 === SmideStateIndex.SmideStateM || i1 === SmideStateIndex.SmideStateD))) {
                    this.t[i][j] = tJoint[i1][j1] * tCond[i2][j2];
                } else if (j1 === SmideStateIndex.SmideStateD && j2 === i2) {
                    this.t[i][j] = tJoint[i1][j1];
                }
            }
        }
    }

    // PairHMM interface stubs

    // Returns the number of states
    getNumStates(): Integer {
        return TriadHMM.NUM_STATES;
    }

    getAlphabet(): Alphabet {
        return MidAlphabet;
    }
    getTransitionMatrix(): StateTransitionMatrix {
        return this.t.map(row => [...row]);
    }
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
    getStateTypeFunction(): StateTypeFunction {
        return TriadStateType;
    }

    // Returns the transition probability from state i to state j
    getTransition(i: TriadStateIndex, j: TriadStateIndex): Real {
        return this.t[i][j];
    }

    // Sets the transition probability from state i to state j
    setTransition(i: TriadStateIndex, j: TriadStateIndex, value: Real): void {
        this.t[i][j] = value;
    }

}

/*

Implement the following explicit form of the transition matrix as a separate test function to compute it directly (that can be moved to a test file in due course):

\begin{eqnarray*}
\lefteqn{{\bf t} = } & & \\
& & \left( \begin{array}{r|ccccccccccccc}
& \triadstart & \stains & \matmat & \matins & \matdel & \insmat & \insins & \insdel & \delsta & \delmat & \delins & \deldel & \triadend \\
\hline
\triadstart & 0 & \tz{\sta\ins} & \ty{\sta\mat}\tz{\sta\mat} & 0 & \ty{\sta\mat}\tz{\sta\del} & \ty{\sta\ins}\tz{\sta\mat} & 0 & \ty{\sta\ins}\tz{\sta\del} & \ty{\sta\del} & 0 & 0 & 0 & \ty{\sta\fin} \tz{\sta\fin}
\\ \stains & 0 & \tz{\ins\ins} & \ty{\sta\mat}\tz{\ins\mat} & 0 & \ty{\sta\mat}\tz{\ins\del} & \ty{\sta\ins}\tz{\ins\mat} & 0 & \ty{\sta\ins}\tz{\ins\del} & 0 & 0 & \ty{\sta\del} & 0 & \ty{\sta\fin} \tz{\ins\fin}
\\ \matmat & 0 & 0 & \ty{\mat\mat}\tz{\mat\mat} & \tz{\mat\ins} & \ty{\mat\mat}\tz{\mat\del} & \ty{\mat\ins}\tz{\mat\mat} & 0 & \ty{\mat\ins}\tz{\mat\del} & 0 & \ty{\mat\del} & 0 & 0 & \ty{\mat\fin} \tz{\mat\fin}
\\ \matins & 0 & 0 & \ty{\mat\mat}\tz{\ins\mat} & \tz{\ins\ins} & \ty{\mat\mat}\tz{\ins\del} & \ty{\mat\ins}\tz{\ins\mat} & 0 & \ty{\mat\ins}\tz{\ins\del} & 0 & 0 & \ty{\mat\del} & 0 & \ty{\mat\fin} \tz{\ins\fin}
\\ \matdel & 0 & 0 & \ty{\mat\mat}\tz{\del\mat} & \tz{\del\ins} & \ty{\mat\mat}\tz{\del\del} & \ty{\mat\ins}\tz{\del\mat} & 0 & \ty{\mat\ins}\tz{\del\del} & 0 & 0 & 0 & \ty{\mat\del} & \ty{\mat\fin} \tz{\del\fin}
\\ \insmat & 0 & 0 & \ty{\ins\mat}\tz{\mat\mat} & 0 & \ty{\ins\mat}\tz{\mat\del} & \ty{\ins\ins}\tz{\mat\mat} & \tz{\mat\ins} & \ty{\ins\ins}\tz{\mat\del} & 0 & \ty{\ins\del} & 0 & 0 & \ty{\ins\fin} \tz{\mat\fin}
\\ \insins & 0 & 0 & \ty{\ins\mat}\tz{\ins\mat} & 0 & \ty{\ins\mat}\tz{\ins\del} & \ty{\ins\ins}\tz{\ins\mat} & \tz{\ins\ins} & \ty{\ins\ins}\tz{\ins\del} & 0 & 0 & \ty{\ins\del} & 0 & \ty{\ins\fin} \tz{\ins\fin}
\\ \insdel & 0 & 0 & \ty{\ins\mat}\tz{\del\mat} & 0 & \ty{\ins\mat}\tz{\del\del} & \ty{\ins\ins}\tz{\del\mat} & \tz{\del\ins} & \ty{\ins\ins}\tz{\del\del} & 0 & 0 & 0 & \ty{\ins\del} & \ty{\ins\fin} \tz{\del\fin}
\\ \delsta & 0 & 0 & \ty{\del\mat}\tz{\sta\mat} & 0 & \ty{\del\mat}\tz{\sta\del} & \ty{\del\ins}\tz{\sta\mat} & 0 & \ty{\del\ins}\tz{\sta\del} & \ty{\del\del} & 0 & 0 & 0 & \ty{\del\fin} \tz{\sta\fin}
\\ \delmat & 0 & 0 & \ty{\del\mat}\tz{\mat\mat} & 0 & \ty{\del\mat}\tz{\mat\del} & \ty{\del\ins}\tz{\mat\mat} & 0 & \ty{\del\ins}\tz{\mat\del} & 0 & \ty{\del\del} & 0 & 0 & \ty{\del\fin} \tz{\mat\fin}
\\ \delins & 0 & 0 & \ty{\del\mat}\tz{\ins\mat} & 0 & \ty{\del\mat}\tz{\ins\del} & \ty{\del\ins}\tz{\ins\mat} & 0 & \ty{\del\ins}\tz{\ins\del} & 0 & 0 & \ty{\del\del} & 0 & \ty{\del\fin} \tz{\ins\fin}
\\ \deldel & 0 & 0 & \ty{\del\mat}\tz{\del\mat} & 0 & \ty{\del\mat}\tz{\del\del} & \ty{\del\ins}\tz{\del\mat} & 0 & \ty{\del\ins}\tz{\del\del} & 0 & 0 & 0 & \ty{\del\del} & \ty{\del\fin} \tz{\del\fin}
\\ \triadend & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0
\end{array} \right)
\end{eqnarray*}
*/


// TriadElim (m: TriadHMM): TriadHMM
// Eliminates the null state (insdel, index 7) from the TriadHMM transition matrix
// by summing over all paths that pass through insdel, as per standard null-state elimination.
// Returns a new TriadHMM with the updated transition matrix (insdel state remains, but has no in/out transitions).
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
            const via = t[i][INSDEL] * qsum * t[INSDEL][j]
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

// TriadForwardMatrix - Forward DP for TriadHMM (null state eliminated)
export class TriadForwardMatrix {
    public logF: Real[][];
    public model: TriadHMM;
    public pathLength: Integer;
    public nStates: Integer;
    public output: MidAlphabetSymIndex[];

    constructor(model: TriadHMM, output: MidAlphabetSymIndex[]) {
        this.model = model;
        this.output = output;
        this.nStates = model.getNumStates();
        this.pathLength = output.length + 2; // +2 for start/end
        // f[pos][state]: forward probability at position pos, state
        this.logF = Array.from({ length: this.pathLength }, () =>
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
        for (let pos = 1; pos < this.pathLength; pos++) {
            allEmitStates.forEach((j) => {
                const sym = this.output[pos - 1];
                const emitProb = emitFunc(j, null, sym);
                if (emitProb == 1)
                    this.logF[pos][j] = logSumExp (allStates.map((i:Integer) =>
                                         logTrans[i][j] + this.logF[pos - 1][i]));
            });
        }
        this.logF[this.pathLength - 1][TriadStateIndex.EE] = logSumExp(
            allStates
            .filter((i: TriadStateIndex) => i !== TriadStateIndex.EE) // all incoming except EE
            .map((i: TriadStateIndex) =>
                 this.logF[this.pathLength - 1][i] + logTrans[i][TriadStateIndex.EE]));
    }

    // Traceback: sample a state path given the forward matrix
    // rng: RandomNumberGenerator, returns uniform random in [0,1)
    traceback(rng: RandomNumberGenerator): { path: TriadStateIndex[], logProb: Real} {
        const path: TriadStateIndex[] = [];
        let pos = this.pathLength - 1;
        let state: TriadStateIndex = TriadStateIndex.EE;
        path.unshift(state);

        const emitFunc = this.model.getEmissionFunction();
        const trans = this.model.getTransitionMatrix();
        const logTrans = trans.map(row => row.map(p => Util.log(p)));
        const allStates : TriadStateIndex[] = Array.from({ length: this.nStates }, (_, i) => i as TriadStateIndex);

        let logProb = 0;
        while (pos > 0) {
            // At position pos, state, find possible previous states
            const prevs: { i: TriadStateIndex, prob: Real }[] = [];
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
            pos--;
        }
        return { path, logProb };
    }
}


// Null state restoration for triad

/**
 * Restores the null state (insdel, index 7) in a TriadHMM state path that was eliminated.
 * Given a TriadHMM model (with null state eliminated) and a path through the reduced state space,
 * samples a full path through the original state space (with null state) according to the correct distribution.
 * Returns the restored path.
 *
 * @param model TriadHMM (with null state eliminated)
 * @param path TriadStateIndex[] (path through reduced state space, i.e., no insdel except possibly at start/end)
 * @param rng function RandomNumberGenerator, returns uniform random in [0,1)
 * @returns TriadStateIndex[] (restored path with possible insdel states)
 */
export function TriadRestoreNullState(
    model: TriadHMM,
    path: TriadStateIndex[],
    rng: RandomNumberGenerator
): { path: TriadStateIndex[], logProb: Real } {
    const N = TriadHMM.NUM_STATES;
    const INSDEL = TriadStateIndex.ID;
    // Get original transition matrix (with null state)
    const t = model.getTransitionMatrix();
    // Compute geometric sum for self-loop at insdel
    const q = t[INSDEL][INSDEL];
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
 * SplitTriadPath
 * Given a path through the triad HMM, returns a pair of paths through the constituent
 * Pair HMMs (joint and conditional), as described in the latex comments.
 * 
 * @param path TriadStateIndex[]
 * @returns [SmideStateIndex[], SmideStateIndex[]]
 */
export function SplitTriadPath(path: TriadStateIndex[]): [SmideStateIndex[], SmideStateIndex[]] {
    // f_y: for joint HMM (first coordinate)
    function f_y(i: TriadStateIndex): SmideStateIndex | null {
        switch (i) {
            case TriadStateIndex.SS: return SmideStateIndex.SmideStateS;
            case TriadStateIndex.EE: return SmideStateIndex.SmideStateE;
            case TriadStateIndex.MM:
            case TriadStateIndex.mI:
            case TriadStateIndex.MD:
                return SmideStateIndex.SmideStateM;
            case TriadStateIndex.IM:
            case TriadStateIndex.iI:
                return SmideStateIndex.SmideStateI;
            case TriadStateIndex.Ds:
            case TriadStateIndex.Dm:
            case TriadStateIndex.Di:
            case TriadStateIndex.Dd:
                return SmideStateIndex.SmideStateD;
            default:
                return null;
        }
    }
    // f_z: for conditional HMM (second coordinate)
    function f_z(i: TriadStateIndex): SmideStateIndex | null {
        switch (i) {
            case TriadStateIndex.SS: return SmideStateIndex.SmideStateS;
            case TriadStateIndex.EE: return SmideStateIndex.SmideStateE;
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
            default:
                return null;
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
 * ComposeTriadPath
 * Given two state paths through (joint & conditional) HMMs with SmideStateIndex state spaces,
 * returns a TriadStateIndex[] path through the triad HMM, as per the latex algorithm.
 * 
 * @param path1 SmideStateIndex[] (joint HMM)
 * @param path2 SmideStateIndex[] (conditional HMM)
 * @returns TriadStateIndex[]
 */
export function ComposeTriadPath(path1: SmideStateIndex[], path2: SmideStateIndex[]): TriadStateIndex[] {
    // Helper to map a pair of SmideStateIndex to TriadStateIndex
    function triadIndex(i: SmideStateIndex, j: SmideStateIndex): TriadStateIndex {
        for (let k = 0; k < 13; ++k) {
            const [a, b] = TriadStateToSmideStates(k as TriadStateIndex);
            if (a === i && b === j) return k as TriadStateIndex;
        }
        throw new Error(`No TriadStateIndex for pair (${i},${j})`);
    }
    let i = 0, j = 0;
    const n1 = path1.length, n2 = path2.length;
    const result: TriadStateIndex[] = [];
    // Start state
    result.push(triadIndex(path1[i], path2[j]));
    while (path1[i] !== SmideStateIndex.SmideStateE) {
        if (path1[i] !== SmideStateIndex.SmideStateD) {
            // Insert all consecutive insertions in path2
            while (j + 1 < n2 && path2[j + 1] === SmideStateIndex.SmideStateI) {
                j++;
                result.push(triadIndex(path1[i], path2[j]));
            }
        }
        i++;
        if (path1[i] === SmideStateIndex.SmideStateD) {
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
    // End state
    result.push(triadIndex(path1[i], path2[j]));
    return result;
}
