
import { Integer, Real } from "./mathutil";
import { RateMatrix } from "./submat";
import { PairHMM, PairHMMStateType, StateIndex, StatePath } from './hmm';
import { SmidePairHMM, SmideStateIndex } from "./smide";
import { SymIndex } from "./sequence";

// To be implemented:
// TKF parameters:
//  TKF92IndelParams = { lambda, mu, r }
//  TKF92Params = { RateMatrix, TKF92IndelParams }

// TKFProbs = { alpha, beta, gamma, kappa, nu }
// CalcTKFProbs(TKF92Params, t: Real): TKFProbs
/*
\begin{eqnarray*}
    \alpha(\lambda,\mu,t) & = &
        \exp (-\mu t) \\
    \beta(\lambda,\mu,t) & = &
        \frac{\lambda \left( \exp (-\lambda t) - \exp (-\mu t) \right)}
        {\mu \exp (-\lambda t) - \lambda \exp (-\mu t)} \\
    \\
    \gamma(\lambda,\mu,t) & = &
        1 - \frac{\mu \beta}{\lambda (1- \alpha)}
    \\
   \kappa & = & \frac{\lambda}{\mu} \\
   \nu & = & r + (1-r)\frac{\lambda}{\mu} \\
    \tkfprobs(\lambda,\mu,t) & = & (\alpha,\beta,\gamma,\kappa,\nu)
\end{eqnarray*}
*/

// Prompt: Where shown with latex code, use pseudocode to implement the algorithms
// TKF92IndelParams type
export type TKF92IndelParams = {
    lambda: Real; // insertion rate
    mu: Real;     // deletion rate
    r: Real;      // probability of match extension
};

// TKF92Params type
export type TKF92Params = {
    sub: RateMatrix; // substitution rate matrix
    indel: TKF92IndelParams;
};

// TKFProbs type
export type TKFProbs = {
    alpha: Real;
    beta: Real;
    gamma: Real;
    kappa: Real;
    nu: Real;
};

// CalcTKFProbs implementation
export function CalcTKFProbs(params: TKF92Params, t: Real): TKFProbs {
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

    return { alpha, beta, gamma, kappa, nu };
}
// TKF92JointPairHMM: subclass of SmidePairHMM, constructor takes (TKF92Params, t: Real)
export class TKF92JointPairHMM extends SmidePairHMM {
    constructor(params: TKF92Params, t: Real) {
        const probs = CalcTKFProbs(params, t);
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

        super(T, params.sub);
    }
}

// TKF92CondPairHMM: subclass of SmidePairHMM, constructor takes (TKF92Params, t: Real)
export class TKF92CondPairHMM extends SmidePairHMM {
    constructor(params: TKF92Params, t: Real) {
        const probs = CalcTKFProbs(params, t);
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

        super(T, params.sub);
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
            return PairHMMStateType.StateTypeI;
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
    }
}

// TKF92JointPairHMM: subclass of SmidePairHMM, constructor takes (TKF92Params, t: Real)
/*
\begin{eqnarray*}
\lefteqn{\jointpairmx(\lambda,\mu,r,t) = } & & \\
& & \left( \begin{array}{r|ccccc}
   & \sta & \mat & \ins & \del & \fin \\
\hline
\sta & 0 & (1-\beta)\kappa\alpha & \beta & (1-\beta)\kappa(1-\alpha) & (1-\beta)(1-\kappa) \\
\mat & 0 & r + (1-r)(1-\beta)\kappa\alpha & (1-r)\beta & (1-r)(1-\beta)\kappa(1-\alpha) & (1-r)(1-\beta)(1-\kappa) \\
\ins & 0 & (1-r)(1-\beta)\kappa\alpha & r + (1-r)\beta & (1-r)(1-\beta)\kappa(1-\alpha) & (1-r)(1-\beta)(1-\kappa) \\
\del & 0 & (1-r)(1-\gamma)\kappa\alpha & (1-r)\gamma & r + (1-r)(1-\gamma)\kappa(1-\alpha) & (1-r)(1-\gamma)(1-\kappa) \\
\fin & 0 & 0 & 0 & 0 & 0
   \end{array} \right)
\end{eqnarray*}
*/

// TKF92CondPairHMM: subclass of SmidePairHMM, constructor takes (TKF92Params, t: Real)
/*

\begin{eqnarray*}
\lefteqn{\condpairmx(\lambda,\mu,r,t) = {\bf t} =} & & \\
& & \left( \begin{array}{r|ccccc}
   & \sta & \mat & \ins & \del & \fin \\
\hline
\sta & 0 & (1-\beta)\alpha & \beta & (1-\beta)(1-\alpha) & 1-\beta \\
\mat & 0 & \frac{1}{\nu}(r + (1-r)(1-\beta)\kappa\alpha) & (1-r)\beta & \frac{1}{\nu}(1-r)(1-\beta)\kappa(1-\alpha) & 1-\beta \\
\ins & 0 & \frac{1}{\nu}(1-r)(1-\beta)\kappa\alpha & r + (1-r)\beta & \frac{1}{\nu}(1-r)(1-\beta)\kappa(1-\alpha) & 1-\beta \\
\del & 0 & \frac{1}{\nu}(1-r)(1-\gamma)\kappa\alpha & (1-r)\gamma & \frac{1}{\nu}(r + (1-r)(1-\gamma)\kappa(1-\alpha)) & 1-\gamma \\
\fin & 0 & 0 & 0 & 0 & 0
   \end{array} \right)
\end{eqnarray*}
*/

// TriadStateIndex: Enum of 13 states for TriadHMM
/*
\newcommand\triadstart{{\tt SS}} = 0
\newcommand\stains{{\tt sI}} = 1
\newcommand\matmat{{\tt MM}} = ...
\newcommand\matins{{\tt mI}}
\newcommand\matdel{{\tt MD}}
\newcommand\insmat{{\tt IM}}
\newcommand\insins{{\tt iI}}
\newcommand\insdel{{\tt ID}}
\newcommand\delsta{{\tt Ds}}
\newcommand\delmat{{\tt Dm}}
\newcommand\delins{{\tt Di}}
\newcommand\deldel{{\tt Dd}}
\newcommand\triadend{{\tt EE}} = 12
*/
// State type function TriadStateType(state: TriadState): PairHMMStateType;
// State SS is S, EE is E, and ID is N.
// The ten other states are I. Each state emits only one of the three {M,I,D} symbols:
//  \matmat emits M's
//  \stains, \matins, \insmat, \ins\ins emit I's
//  \matdel, \delsta, \delmat, \delins, \deldel emit D's

export enum MidAlphabet {
    M = 1,
    I = 2,
    D = 3
}
// MidAlphabet: Alphabet with states {M=1, I=2, D=3} for TriadHMM
// These deliberately match the Realing of SmideStateIndex and PairHMMStateType for emit states M,I,D


// TriadHMM
// Implements PairHMM interface where the input is empty & the output is a MidAlphabet sequence
// Exposes direct write methods on the underlying transition matrix, to allow TriadElim to modify it

export class TriadHMM implements PairHMM {
    // Number of states in TriadHMM
    static readonly NUM_STATES = 13;

    // Transition matrix: t[from][to]
    public t: Real[][];

    constructor() {
        // Initialize transition matrix with zeros
        this.t = Array.from({ length: TriadHMM.NUM_STATES }, () =>
            Array(TriadHMM.NUM_STATES).fill(0)
        );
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