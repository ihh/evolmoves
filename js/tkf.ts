
import { Integer, Real } from "./mathutil";
import { RateMatrix } from "./submat";
import { PairHMM, PairHMMStateType, StateIndex, StatePath } from './hmm';
import { SmidePairHMM, SmideStateIndex } from "./smide";
import { Alphabet, SymIndex } from "./sequence";

export type TKF92IndelParams = {
    lambda: Real; // insertion rate
    mu: Real;     // deletion rate
    r: Real;      // probability of match extension
};

export type TKF92Params = {
    sub: RateMatrix; // substitution rate matrix
    indel: TKF92IndelParams;
};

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

export function ComputeTKFProbs(params: TKF92Params, t: Real): TKFProbs {
    const { lambda, mu, r } = params.indel;
    const exp_neg_mu_t = Math.exp(-mu * t);
    const exp_neg_lambda_t = Math.exp(-lambda * t);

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

// TKF92JointPairHMM: subclass of SmidePairHMM, constructor takes (TKF92Params, t: Real)
export class TKF92JointPairHMM extends SmidePairHMM {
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

// TKF92CondPairHMM: subclass of SmidePairHMM, constructor takes (TKF92Params, t: Real)
export class TKF92CondPairHMM extends SmidePairHMM {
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

// TriadStateIndex: Enum of 13 states for TriadHMM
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

// State type function TriadStateType(state: TriadStateIndex): PairHMMStateType;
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

// Map a TriadStateIndex to a pair of SmideStateIndex's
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

export enum MidAlphabet {
    M = 1,
    I = 2,
    D = 3
}

// TriadHMM
// Implements PairHMM interface where the input is empty & the output is a MidAlphabet sequence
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
                          || (j1 === SmideStateIndex.SmideStateM || j1 === SmideStateIndex.SmideStateI)
                          && (j2 === SmideStateIndex.SmideStateM || i1 === SmideStateIndex.SmideStateD)) {
                    this.t[i][j] = tJoint[i1][j1] * tCond[i2][j2];
                } else if (j1 === SmideStateIndex.SmideStateD && j2 === i2) {
                    this.t[i][j] = tJoint[i1][j1];
                }
            }
        }
    }

    // PairHMM interface stubs

    // Returns the number of states
    numStates(): Integer {
        return TriadHMM.NUM_STATES;
    }

    // Returns the transition probability from state i to state j
    transition(i: TriadStateIndex, j: TriadStateIndex): number {
        return this.t[i][j];
    }

    // Sets the transition probability from state i to state j
    setTransition(i: TriadStateIndex, j: TriadStateIndex, value: Real): void {
        this.t[i][j] = value;
    }

    // Returns the emission probability for a given state and symbol
    emission(state: TriadStateIndex, symbol: SymIndex): number {
        // TriadHMM emits only MidAlphabet symbols; stub returns 1 for now
        return 1;
    }

    // Returns the type of the given state
    stateType(state: TriadStateIndex): PairHMMStateType {
        return TriadStateType(state as TriadStateIndex);
    }
    // Returns the list of all states
    states(): TriadStateIndex[] {
        return Array.from({ length: TriadHMM.NUM_STATES }, (_, i) => i);
    }
}
// TriadHMM
// Implements PairHMM interface where the input is empty & the output is a MidAlphabet sequence
// Exposes direct write methods on the underlying transition matrix, to allow TriadElim to modify it

// TriadStateIndex enum:
/* There are 13 states (see above for two-letter case-sensitive abbreviations):
\triadstart, \stains, \matmat, \matins, \matdel, \insmat, \insins, \insdel, \delsta, \delmat, \delins, \deldel, \triadend
*/





/*
The transition matrix has the general form

\[
t_{ik,jl} = \left\{ \begin{array}{ll}
0 & \mbox{if $jl=\triadstart$ or $ik=\triadend$} \\
\tz{kl} & \mbox{if $i \neq \del$, $l=\ins$, and $j=\toLower(i)$} \\
\ty{ij}\tz{kl} & \mbox{if $j \in \{ \mat,\ins \}$ and $l \in \{ \mat,\del \}$} \\
\ty{ij} & \mbox{if $j = \del$ and $l = \toLower(k)$} \\
\ty{ij}\tz{kl} & \mbox{if $jl=\triadend$} \\
0 & \mbox{otherwise}
\end{array} \right.
\]

Here "ik" and "jl" represent TriadStateIndex's that can be converted to pairs of SmideStateIndex's (i,k) and (j,l) by the TriadStateToSmideStates() function

Use the above to implement the HMM's transition matrix algorithmically using the formula,
then include the following alternate explicit form as a separate test function to compute it directly (that can be moved to a test file in due course):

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

// Builder methods:
// TKFTriad (m1: TKFJointPairHMM, m2: TKFCondPairHMM): TriadHMM
// This is the constructor, it just delegates to the above-described algorithmic form to set the transition matrix

// TKFTriadElim (m: TriadHMM): TriadHMM
// Eliminates \insdel, summing over transitions "through" it
// Leaves \insdel in place, but with no in/out transitions.
// Other states' updated transition probabilities account for paths through \insdel.
// eliminateNullTriadState(t: TriadHMM): TriadHMM

// TriadForwardMatrix - Forward DP for TriadHMM - assume eliminated null state
// Single (output) sequence represents a path through a SmidePairHMM with start & end stripped.
// Overall initialization follows SmideForwardMatrix, but with no X sequence or substitution terms.
//  Traceback for TriadHMM - follows structure of SmideForwardMatrix traceback method, but no M or D states
//   traceback (rng: () => Real): TriadStateIndex[];
//  Constructor (TriadHMM, strippedPath: SmideStateIndex[]):
//   General structure follows SmideForwardMatrix, but with no match or delete states.
//   Inner loop dispatches on whether each "output symbol" (SmideStateIndex) is M, I, or D.


// Null state restoration for triad 
// TriadRestoreNullState (model: Triad, path: TriadStateIndex[]): TriadStateIndex[]
/*
\begin{algorithm}
\caption{$\restorestates(M,\Psi,\psi)$}
\index{\restorestates}
\alglabel{RestoreNull}
\algrequire{$M=(\states,\alphabet,{\bf t},{\bf e},\statetype)$, $\Psi \subset \states$, $\psi \in (\states \setminus \Psi)^\ast$}
\algensure{$\statepath \sim \prob{\statepath|\psi}$}
\begin{algorithmic}
\State ${\bf u} \gets {\bf I} + {\bf b}({\bf I} - {\bf d})^{-1}$
\Comment{${\bf b}$,${\bf d}$ defined in \secref{NullStateElimination}}
\State $\psi, k \gets \pop(\psi)$ \Comment{$k=\statepath_E$}
\State $\statepath \gets [\statepath_E]$
\State $p \gets 1$
\Repeat
  \State $\psi, i \gets \pop(\psi)$
  \Repeat
    \State $Z \gets \sum_j u_{ij} t_{jk}$
    \State $q_j \gets u_{ij} t_{jk} / Z$ for all $j \in \states$
    \State Sample $k \sim \prob{k=j} = q_j$
    \State $k \gets j$
    \State $\statepath \gets [k] + \statepath$
    \State $p \gets p q_k$
    \Until{$k = i$}
  \Until{$k = \statepath_S$}
\\
\Return $\statepath$, $p$
\end{algorithmic}
\end{algorithm}
*/

// SplitTriadPath (path: TriadStateIndex[]): [SmideStateIndex[], SmideStateIndex[]]
// ComposePaths (path1: SmideStateIndex[], path2: SmideStateIndex[]): TriadStateIndex[]

/*

Convert a path through the triad HMM (\secref{tkftriad})
into a pair of paths through the constituent
Pair HMMs (\secref{tkfjoint} and \secref{tkfcond})

\begin{eqnarray*}
\splitpath(\statepath_1 \ldots \statepath_K) & = &
\left(
\concat_{k=1}^K(f_y(\statepath_k)),\ 
\concat_{k=1}^K(f_z(\statepath_k))
\right) \\
f_y(i) & = & \left\{
\begin{array}{ll}
    \sta & \mbox{if $i = \triadstart$} \\
    \fin & \mbox{if $i = \triadend$} \\
    \mat & \mbox{if $i \in \{ \matmat, \matins, \matdel \}$} \\
    \ins & \mbox{if $i \in \{ \insmat, \insdel \}$} \\
    \del & \mbox{if $i \in \{ \delsta, \delmat, \delins, \deldel \}$} \\
    \epsilon & \mbox{otherwise}
\end{array}
\right. \\
f_z(i) & = & \left\{
\begin{array}{ll}
    \sta & \mbox{if $i = \triadstart$} \\
    \fin & \mbox{if $i = \triadend$} \\
    \mat & \mbox{if $i \in \{ \matmat, \insmat \}$} \\
    \ins & \mbox{if $i \in \{ \stains, \matins, \insins \}$} \\
    \del & \mbox{if $i \in \{ \matdel, \insdel \}$} \\
    \epsilon & \mbox{otherwise}
\end{array}
\right.
\end{eqnarray*}
that is, if $ij$ is a two-character state,
then $f_y(ij)$ returns $i$ only if $i$ is in uppercase
and  $f_z(ij)$ returns $j$ only if $j$ is in uppercase;
otherwise, both return the empty string
(which the \concat\ operation then effectively removes).

Conversely,
for two state paths $\statepath,\statepath'$
through HMMs with state spaces $\smide$
where the state paths have matching lengths ($\desclen(\statepath)=\anclen(\statepath')$)
we can define a composition operation,
analogously to the one we defined for pairwise alignments
\[
\statepath \compose \statepath' = \composepaths(\statepath,\statepath')
\]
using the transducer update rules given in \secref{tkftriad}.
The pseudocode for this is given in \algoref{composepaths}.

\begin{algorithm}
\caption{$\composepaths(\statepath,\statepath')$}
\alglabel{composepaths}
\index{\composepaths}
\algrequire{Two state paths $\statepath,\statepath'$ with $\desclen(\statepath)=\anclen(\statepath')$}
\algensure{State path $\statepath \compose \statepath'$ aligning ancestor of $\statepath$ with descendant of $\statepath'$}
\begin{algorithmic}
\State $i \gets 1$
\State $j \gets 1$
\State $\statepath'' \gets [\sta]$
\State \While{$\statepath_i \neq \fin$}
\State \If{$\statepath_i \neq \del$}
\State \While{$\statepath'_{j+1} = \ins$}
\State $j \gets j+1$
\State $\statepath'' \gets \statepath'' + [\ins]$
\EndWhile
\EndIf
\State $i \gets i+1$
\State \If{$\statepath_i = \del$}
\State $\statepath'' \gets \statepath'' + [\del]$
\State \ElsIf{$\statepath_i \in \{\mat,\ins\}$}
\State $j \gets j+1$
\State \If{$\statepath_j = \mat$}
\State $\statepath'' \gets \statepath'' + [\statepath_i]$
\State \ElsIf{$\statepath_i = \mat$}
\State $\statepath'' \gets \statepath'' + [\del]$
\EndIf
\EndIf
\EndWhile
\State $\statepath'' \gets \statepath'' + [\fin]$
\\
\Return $\statepath''$
\end{algorithmic}
\end{algorithm}
*/