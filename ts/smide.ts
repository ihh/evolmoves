import { Integer, Real, Util, logSumExp, RandomNumberGenerator } from './mathutil'
import { PairHMM, StateIndex, PairHMMStateType, StatePath } from './hmm'
import { SeqPos, SeqLen } from './sequence'
import { AlignmentEnvelope } from './envelope'
import { PairwiseAlignment } from './pairalign'
import { LogProfile } from './felsenstein'

/**
 * Enumeration for SMIDE HMM state indices.
 * 
 * SMIDE stands for Start-Match-Insert-Delete-End, the canonical
 * five-state structure for pairwise sequence alignment HMMs.
 */
export const enum SmideStateIndex {
  SmideStateS = 0, // Start state
  SmideStateM = 1, // Match state
  SmideStateI = 2, // Insert state
  SmideStateD = 3, // Delete state
  SmideStateE = 4, // End state
}

/**
 * Type representing a path through SMIDE states.
 * 
 * A SmideStatePath is an array of SmideStateIndex values representing
 * a sequence of states in a pairwise alignment HMM.
 */
export type SmideStatePath = SmideStateIndex[];

/**
 * Transposes a SMIDE state path by flipping ancestor/descendant labels.
 * 
 * This function converts Insert states to Delete states and vice versa,
 * while keeping Start, Match, and End states unchanged. This operation
 * is equivalent to reversing the direction of evolution in the alignment.
 * 
 * @param path - The SMIDE state path to transpose
 * @returns The transposed state path
 * 
 * @example
 * ```typescript
 * const path = [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateE];
 * const transposed = TransposeSmideStatePath(path);
 * // Returns: [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateE]
 * ```
 */
export function TransposeSmideStatePath(path: SmideStatePath): SmideStatePath {
  return path.map(state => {
    switch (state) {
      case SmideStateIndex.SmideStateI:
        return SmideStateIndex.SmideStateD;
      case SmideStateIndex.SmideStateD:
        return SmideStateIndex.SmideStateI;
      default:
        return state; // S, M, E states remain unchanged
    }
  });
}

/**
 * Implementation of a pairwise HMM with the SMIDE structure.
 * 
 * This class provides a concrete implementation of the PairHMM interface
 * using the standard five-state structure: Start, Match, Insert, Delete, End.
 * It supports parameterized transition and emission probabilities.
 */
export class SmidePairHMM implements PairHMM {
  private alphabet: string[];
  private nStates: Integer;

  // Log-space transition matrix is the canonical storage.  All emission /
  // substitution / insert / delete weights are also kept in log space.
  // Real-space values are derived via `exp` only when the caller really
  // wants them (legacy fixture inputs, the Felsenstein column DP).
  private transLog: Real[][];
  private subLog:   Real[][];  // log emission weights, M-state, [anc][desc]
  private insLog:   Real[];    // log emission weights, I-state, [desc]
  private delLog:   Real[];    // log emission weights, D-state, [anc]

  /**
   * Creates a new SMIDE pairwise HMM.
   * 
   * @param alphabet The sequence alphabet
   */
  constructor(alphabet: string[]) {
    this.alphabet = alphabet;
    this.nStates = 5; // S, M, I, D, E
    this.transLog = Array.from({ length: this.nStates }, () => Array(this.nStates).fill(-Infinity));
    this.subLog   = Array.from({ length: this.alphabet.length }, () => Array(this.alphabet.length).fill(-Infinity));
    this.insLog   = Array(this.alphabet.length).fill(-Infinity);
    this.delLog   = Array(this.alphabet.length).fill(-Infinity);
  }

  /**
   * Returns the number of states in the HMM.
   * 
   * @returns The number of states (always 5 for SMIDE)
   */
  getNumStates(): Integer {
    return this.nStates;
  }

  /**
   * Returns the sequence alphabet.
   * 
   * @returns The alphabet array
   */
  getAlphabet(): string[] {
    return this.alphabet;
  }

  /**
   * Returns the state type function for classifying states.
   * 
   * @returns Function that maps state indices to their types
   */
  getStateTypeFunction(): (state: StateIndex) => PairHMMStateType {
    return (state: StateIndex) => ((state >= SmideStateIndex.SmideStateS && state <= SmideStateIndex.SmideStateD)
                                    ? (state as PairHMMStateType)
                                    : (state === SmideStateIndex.SmideStateE
                                       ? PairHMMStateType.StateTypeE
                                       : PairHMMStateType.StateTypeN));
  }

  /**
   * Returns the emission function for computing emission probabilities.
   * 
   * @returns Function that computes emission probabilities for state/symbol combinations
   */
  /** Log emission function.  Returns the log-emission for the
   *  (state, ancestorSymbol, descendantSymbol) triple; `−Infinity` for
   *  invalid combinations or zero-probability emissions. */
  getLogEmissionFunction(): (state: StateIndex, ancestorSymbol: SeqPos | null, descendantSymbol: SeqPos | null) => Real {
    return (state: StateIndex, ancestorSymbol: SeqPos | null, descendantSymbol: SeqPos | null): Real => {
      if (state === SmideStateIndex.SmideStateS || state === SmideStateIndex.SmideStateE) {
        return (ancestorSymbol === null && descendantSymbol === null) ? 0 : -Infinity;
      }
      if (state === SmideStateIndex.SmideStateM) {
        if (ancestorSymbol !== null && descendantSymbol !== null) {
          return this.subLog[ancestorSymbol][descendantSymbol];
        }
        return -Infinity;
      }
      if (state === SmideStateIndex.SmideStateI) {
        return ancestorSymbol === null && descendantSymbol !== null ? this.insLog[descendantSymbol] : -Infinity;
      }
      if (state === SmideStateIndex.SmideStateD) {
        return ancestorSymbol !== null && descendantSymbol === null ? this.delLog[ancestorSymbol] : -Infinity;
      }
      return -Infinity;
    };
  }

  /** Log-space transition matrix.  Canonical storage. */
  getLogTransitionMatrix(): Real[][] {
      return this.transLog.map(row => [...row]);
  }

  /** Sets the entire log-space transition matrix. */
  setLogTransitionMatrix(logMatrix: Real[][]): void {
      if (logMatrix.length !== this.nStates || logMatrix.some(row => row.length !== this.nStates)) {
          throw new Error('Invalid log-transition matrix dimensions');
      }
      this.transLog = logMatrix.map(row => [...row]);
  }

  /** Sets a specific entry in the log-space transition matrix. */
  setLogTransitionMatrixEntry(fromState: StateIndex, toState: StateIndex, logValue: Real): void {
      if (fromState < 0 || fromState >= this.nStates || toState < 0 || toState >= this.nStates) {
          throw new Error('Invalid state index');
      }
      this.transLog[fromState][toState] = logValue;
  }

  /** Log-space substitution matrix (`subLog[a][b] = log P(child=b | parent=a, M)`). */
  getLogSubstitutionMatrix(): Real[][] {
      return this.subLog.map(row => [...row]);
  }

  /** Log-space insertion-emission probabilities. */
  getLogInsertionProbabilities(): Real[] {
      return [...this.insLog];
  }

  /** Log-space deletion-emission probabilities. */
  getLogDeletionProbabilities(): Real[] {
      return [...this.delLog];
  }

  /** Sets the log-space substitution matrix. */
  setLogSubstitutionMatrix(matrix: Real[][]): void {
      if (matrix.length !== this.alphabet.length || matrix.some(row => row.length !== this.alphabet.length)) {
          throw new Error('Invalid substitution matrix dimensions');
      }
      this.subLog = matrix.map(row => [...row]);
  }

  /** Sets the log-space insertion probabilities. */
  setLogInsertionProbabilities(probabilities: Real[]): void {
      if (probabilities.length !== this.alphabet.length) {
          throw new Error('Invalid insertion probabilities length');
      }
      this.insLog = [...probabilities];
  }

  /** Sets the log-space deletion probabilities. */
  setLogDeletionProbabilities(probabilities: Real[]): void {
      if (probabilities.length !== this.alphabet.length) {
          throw new Error('Invalid deletion probabilities length');
      }
      this.delLog = [...probabilities];
  }

  /** Sets all log-space emission probabilities at once. */
  setLogEmissionProbabilities(subLog: Real[][], insLog: Real[], delLog: Real[]): void {
      this.setLogSubstitutionMatrix(subLog);
      this.setLogInsertionProbabilities(insLog);
      this.setLogDeletionProbabilities(delLog);
  }

  /** Sets a specific entry of the log-space substitution matrix. */
  setLogSubstitutionMatrixEntry(ancestorSymbol: SeqPos, descendantSymbol: SeqPos, logValue: Real): void {
      this.subLog[ancestorSymbol][descendantSymbol] = logValue;
  }

  /** Sets the log-space insertion probability for a single symbol. */
  setLogInsertionProbability(symbol: SeqPos, logValue: Real): void {
      this.insLog[symbol] = logValue;
  }

  /** Sets the log-space deletion probability for a single symbol. */
  setLogDeletionProbability(symbol: SeqPos, logValue: Real): void {
      this.delLog[symbol] = logValue;
  }
}

/**
 * Composes two SMIDE state paths into a single state path.
 * 
 * This function takes two state paths and composes them transitively,
 * where the second state machine's X tape corresponds to the first's Y tape.
 * The composition follows the algorithm for combining alignments through
 * a common intermediate sequence.
 * 
 * @param xPath - First state path (ancestor to intermediate)
 * @param yPath - Second state path (intermediate to descendant)
 * @returns Composed state path (ancestor to descendant)
 * 
 * @example
 * ```typescript
 * const path1 = [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateE];
 * const path2 = [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateE];
 * const composed = ComposeSmideStatePaths(path1, path2);
 * ```
 */
export function ComposeSmideStatePaths(
  xPath: SmideStatePath,
  yPath: SmideStatePath
): SmideStatePath {
  // Check that both paths have length >=2, start with the Start state, and end with the End state
  if (xPath.length < 2 || yPath.length < 2 ||
      xPath[0] !== SmideStateIndex.SmideStateS || yPath[0] !== SmideStateIndex.SmideStateS ||
      xPath[xPath.length - 1] !== SmideStateIndex.SmideStateE || yPath[yPath.length - 1] !== SmideStateIndex.SmideStateE) {
    throw new Error('Invalid state paths: must start with S and end with E');
  }

  const composedPath: SmideStatePath = [SmideStateIndex.SmideStateS];
  let i = 0;
  let j = 0;
  while (xPath[i] !== SmideStateIndex.SmideStateE) {
    if (xPath[i] !== SmideStateIndex.SmideStateD) {
      while (yPath[j+1] === SmideStateIndex.SmideStateI) {
        composedPath.push(SmideStateIndex.SmideStateI);
        j++;
      }
    }

    i++;
    if (xPath[i] === SmideStateIndex.SmideStateD) {
      composedPath.push(SmideStateIndex.SmideStateD);
    } else if (xPath[i] === SmideStateIndex.SmideStateM || xPath[i] === SmideStateIndex.SmideStateI) {
      j++;
      if (yPath[j] === SmideStateIndex.SmideStateE) {
        throw new Error('Invalid state path: premature end of yPath');
      } else if (yPath[j] === SmideStateIndex.SmideStateM) {
        composedPath.push(xPath[i]);
      } else if (xPath[i] === SmideStateIndex.SmideStateM) {
        composedPath.push(SmideStateIndex.SmideStateD);
      }
    }
  }
  if (j < yPath.length - 2) {
    throw new Error('Invalid state path: yPath not fully consumed');
  }

  composedPath.push(SmideStateIndex.SmideStateE);
  return composedPath;
}


/**
 * Implementation of the Forward dynamic programming matrix for SMIDE HMMs.
 *
 * This class computes the forward probabilities for pairwise sequence alignment
 * using the SMIDE (Start-Match-Insert-Delete-End) HMM structure. It operates
 * on log-transformed probability profiles and supports envelope-constrained
 * alignment for computational efficiency.
 *
 * The forward matrix stores log cumulative path probabilities and enables
 * both probability computation and stochastic traceback for sampling
 * alignments from the posterior distribution.
 *
 * ## Odds-ratio internal-forward convention (NON-OBVIOUS — read before touching this)
 *
 * Every Pair HMM path π emits every position of both sequences exactly once
 * — every x-residue is either matched or deleted; every y-residue is either
 * matched or inserted. Therefore the per-path emission product factorises:
 *
 *     pathEmitProb(π) = [Π_x e_D(x)] · [Π_y e_I(y)]
 *                       · Π_{match cells (i,j) ∈ π} [ e_M(x_i, y_j) /
 *                                                    (e_D(x_i) · e_I(y_j)) ]
 *                     = `logDelTotal · logInsTotal · Π_match oddsEmit`
 *
 * where `logDelTotal` and `logInsTotal` are path-INDEPENDENT constants
 * (functions only of the input sequences x, y), and the per-match
 * **odds-ratio emission** is `oddsEmit(i, j) = e_M / (e_D · e_I)`.
 *
 * Consequence for the DP: the I and D states need NO per-cell emission
 * factor inside the Forward recursion — those constants are added once at
 * the end. This is the "internal" forward matrix below:
 *
 *     internalLogForward = log Σ_π [ pathTransProb(π) · Π_match oddsEmit(π) ]
 *
 * The "real" Forward likelihood is then recovered by:
 *
 *     getLogForward() = internalLogForward + logDelTotal + logInsTotal
 *
 * ## Consequence for traceback / proposal densities
 *
 * The stochastic-traceback probability of sampling a specific path π is
 *
 *     q(π) = pathTransProb(π) · Π_match oddsEmit(π)
 *            / internalLogForward                                (1)
 *
 * Note the denominator: it is `internalLogForward` (the un-shifted DP
 * value), NOT `getLogForward()`. The constants `logDelTotal + logInsTotal`
 * cancel between numerator and denominator because they don't depend on π,
 * but the cancellation is only correct if the numerator is also written in
 * the odds-only form — the path's full emission product would re-introduce
 * the I/D emit factors and double-count.
 *
 * Equivalently, q(π) = pathprob(π) / forwardLikelihood, but the
 * internal/odds form (1) is what the code computes and is what any code
 * computing a traceback Hastings density (e.g. `logAlignNodesProb`,
 * `logSplitAndAlignProb`) MUST mirror exactly.
 *
 * If you "fix" a future "bug" by multiplying I/D emit factors back into
 * the traceback density, the chain will silently fail detailed balance.
 * Don't.
 */

/**
 * Thrown by `SmideForwardMatrix.traceback` when no positive-probability
 * candidate cell remains.  MCMC kernels catch this at the move boundary
 * and treat the move as a rejected proposal (`Q(h'|h) = 0` → reject).
 */
export class NoTracebackPathError extends Error {
    constructor(message: string = 'No valid traceback path found') {
        super(message);
        this.name = 'NoTracebackPathError';
    }
}

/**
 * Stochastic traceback over a SMIDE Forward DP.  Free-standing so the
 * WASM-backed Forward shim can reuse it (the WASM struct exposes
 * `getLogF`, and TS keeps the RNG-driven sampling for bit-equivalence
 * with the in-class traceback).
 *
 * `getLogF(i, j, state)` returns the cell's log-Forward value.  For
 * `state == SmideStateS` must return `0` at `(0, 0)` and `-Infinity`
 * elsewhere; this matches `SmideForwardMatrix.getLogF`.
 */
export function smideTraceback(
    Lx: Integer,
    Ly: Integer,
    getLogF: (i: Integer, j: Integer, state: SmideStateIndex) => Real,
    logTrans: Real[][],
    uniformRng: RandomNumberGenerator,
): { path: StatePath, logProb: Real } {
    const path: StatePath = [];
    let i = Lx;
    let j = Ly;
    let k: SmideStateIndex = SmideStateIndex.SmideStateE;
    path.unshift(k);

    let logPathProb = 0;

    const prevStates = (state: SmideStateIndex): { prev: SmideStateIndex, di: number, dj: number }[] => {
      switch (state) {
        case SmideStateIndex.SmideStateM:
          return [
            { prev: SmideStateIndex.SmideStateM, di: -1, dj: -1 },
            { prev: SmideStateIndex.SmideStateI, di: -1, dj: -1 },
            { prev: SmideStateIndex.SmideStateD, di: -1, dj: -1 },
            { prev: SmideStateIndex.SmideStateS, di: -1, dj: -1 },
          ];
        case SmideStateIndex.SmideStateI:
          return [
            { prev: SmideStateIndex.SmideStateM, di: 0, dj: -1 },
            { prev: SmideStateIndex.SmideStateI, di: 0, dj: -1 },
            { prev: SmideStateIndex.SmideStateD, di: 0, dj: -1 },
            { prev: SmideStateIndex.SmideStateS, di: 0, dj: -1 },
          ];
        case SmideStateIndex.SmideStateD:
          return [
            { prev: SmideStateIndex.SmideStateM, di: -1, dj: 0 },
            { prev: SmideStateIndex.SmideStateI, di: -1, dj: 0 },
            { prev: SmideStateIndex.SmideStateD, di: -1, dj: 0 },
            { prev: SmideStateIndex.SmideStateS, di: -1, dj: 0 },
          ];
        case SmideStateIndex.SmideStateE:
          return [
            { prev: SmideStateIndex.SmideStateM, di: 0, dj: 0 },
            { prev: SmideStateIndex.SmideStateI, di: 0, dj: 0 },
            { prev: SmideStateIndex.SmideStateD, di: 0, dj: 0 },
            { prev: SmideStateIndex.SmideStateS, di: 0, dj: 0 },
          ];
        default:
          return [];
      }
    };

    while (k !== SmideStateIndex.SmideStateS) {
      const candidates: { prev: SmideStateIndex, di: number, dj: number, logF: Real, logTrans: Real }[] = [];
      for (const { prev, di, dj } of prevStates(k)) {
        const ni = i + di;
        const nj = j + dj;
        if (ni < 0 || nj < 0) continue;
        let logF: Real;
        if (prev === SmideStateIndex.SmideStateS) {
          if (ni !== 0 || nj !== 0) continue;
          logF = 0;
        } else {
          logF = getLogF(ni, nj, prev);
        }
        const lt = logTrans[prev][k];
        if (logF > -Infinity && lt > -Infinity) {
          candidates.push({ prev, di, dj, logF, logTrans: lt });
        }
      }
      if (candidates.length === 0) {
        throw new NoTracebackPathError();
      }
      const logProbs = candidates.map(c => c.logF + c.logTrans);
      const logSum = logSumExp(logProbs);
      const r = uniformRng();
      let acc = 0;
      let chosenIdx = 0;
      for (let idx = 0; idx < candidates.length; ++idx) {
        const prob = Util.exp(logProbs[idx] - logSum);
        acc += prob;
        if (r <= acc) {
          chosenIdx = idx;
          break;
        }
      }
      const chosen = candidates[chosenIdx];
      logPathProb += logProbs[chosenIdx] - logSum;
      i += chosen.di;
      j += chosen.dj;
      k = chosen.prev;
      path.unshift(k);
    }

    return { path, logProb: logPathProb };
}

export class SmideForwardMatrix {
  private hmm: SmidePairHMM;
  private x: LogProfile;
  private y: LogProfile;
  private envelope: AlignmentEnvelope;

  // Precomputed log probabilities for transitions, substitutions, insertions, deletions, and log odds
  private logTrans: Real[][];  // logTrans[i][j] = log hmm.getTransitionMatrix()[i][j]
  private logSub: Real[][];  // logSub[i][j] = log(sub[i][j])
  private logIns: Real[];  // logIns[i] = log(ins[i])
  private logDel: Real[];  // logDel[i] = log(del[i])
  private logOdds: Real[][]; // logOdds[i][j] = log(sub[i][j]) - log(del[i]) - log(ins[j])

  // Precomputed log_x_odds matrix for x, and log_y for y
  // The log odds emit score for position (i,j) is log(sum_{k in alphabet} exp(logXSub[i][k] + logY[k][j]))
  private xOdds: LogProfile;  // logXOdds[i][j] = log(sum_{k in alphabet} exp(log(x[i][k]) + logSub[k][j]))
  private logDelTotal: Real;  // logDelTotal = sum_{position i in x} log(sum_{j in alphabet} exp(log(x[i][j]) + logDel[j]))
  private logInsTotal: Real;  // logInsTotal = sum_{position i in y} log(sum_{j in alphabet} exp(log(y[i][j]) + logIns[j]))

  private logF: Real[][][];  // (Lx,Ly,3) 3D matrix for log cumulative path totals for M, I, D cells
  private logForward: Real;  // log of final Forward probability, minus logInsTotal and logDelTotal

  /**
   * Gets the log forward probability for a specific cell and state.
   * 
   * @param i - Position in sequence x
   * @param j - Position in sequence y  
   * @param state - SMIDE state index
   * @returns Log forward probability, or -Infinity if out of bounds
   */
  getLogF (i: Integer, j: Integer, state: SmideStateIndex): Real {
    if (i < 0 || i > this.x.length || j < 0 || j > this.y.length || state < 0 || state > this.hmm.getNumStates()) {
        return -Infinity; // Out of bounds
      }
    if (state === SmideStateIndex.SmideStateS)
      return i === 0 && j === 0 ? 0 : -Infinity; // Start state only valid at (0,0)
    if (state === SmideStateIndex.SmideStateE)
      return i === this.x.length && j === this.y.length ? this.logForward : -Infinity; // End state only valid at (Lx,Ly)
    return this.logF[i][j][state - 1];
  }

  /**
   * Sets the log forward probability for a specific cell and state.
   * 
   * @param i - Position in sequence x
   * @param j - Position in sequence y
   * @param state - SMIDE state index
   * @param value - Log forward probability to set
   * @throws Error if indices are out of bounds
   */
  setLogF (i: Integer, j: Integer, state: SmideStateIndex, value: Real): void {
    if (i < 0 || i > this.x.length || j < 0 || j > this.y.length || state < 0 || state >= this.hmm.getNumStates()) {
        throw new Error('Out of bounds');
      }
    this.logF[i][j][state - 1] = value;
  }

  /**
   * Gets the total log forward probability for the alignment.
   * 
   * @returns Total log forward probability including insertion and deletion totals
   */
  getLogForward(): Real {
    return this.logForward + this.logDelTotal + this.logInsTotal;
  }

  /**
   * Performs stochastic traceback to sample a state path from the forward matrix.
   * 
   * This method samples a state path from the posterior distribution represented
   * by the forward matrix, using stochastic traceback. The sampling is performed
   * by walking backwards from the end state, probabilistically choosing previous
   * states based on their forward probabilities and transition probabilities.
   * 
   * @param uniformRng - Random number generator for sampling
   * @returns Object containing the sampled state path and its log probability
   * @throws Error if no valid traceback path is found
   * 
   * @example
   * ```typescript
   * const rng = () => Math.random();
   * const result = matrix.traceback(rng);
   * console.log('Sampled path:', result.path);
   * console.log('Log probability:', result.logProb);
   * ```
   */
  traceback(uniformRng: RandomNumberGenerator): { path: StatePath, logProb: Real } {
    return smideTraceback(
      this.x.length,
      this.y.length,
      (i, j, s) => this.getLogF(i, j, s),
      this.logTrans,
      uniformRng,
    );
  }
 
  /**
   * Constructs a new SmideForwardMatrix and computes the forward probabilities.
   * 
   * The constructor performs several preprocessing steps:
   * 1. Converts all HMM probabilities to log space
   * 2. Precomputes log odds ratios for efficient emission scoring
   * 3. Creates optimized log probability profiles
   * 4. Fills the forward dynamic programming matrix
   * 5. Computes the final forward probability
   * 
   * @param hmm - The SMIDE pairwise HMM with transition and emission parameters
   * @param x - Log probability profile for the ancestor sequence
   * @param y - Log probability profile for the descendant sequence  
   * @param envelope - Alignment envelope constraining the DP computation
   */
  constructor(hmm: SmidePairHMM, x: LogProfile, y: LogProfile, envelope: AlignmentEnvelope) {
    this.hmm = hmm;
    this.x = x;
    this.y = y;
    this.envelope = envelope;

    this.logTrans = hmm.getLogTransitionMatrix();

    const alphabetSize = hmm.getAlphabet().length;
    const alphabetSymbolIndices = Array.from({ length: alphabetSize }, (_, i) => i);
    this.logSub = Array.from({ length: alphabetSize }, () => Array(alphabetSize).fill(0));
    this.logIns = Array(alphabetSize).fill(0);
    this.logDel = Array(alphabetSize).fill(0);
    this.logOdds = Array.from({ length: alphabetSize }, () => Array(alphabetSize).fill(0));

    const logEmit = hmm.getLogEmissionFunction();
    for (let i = 0; i < alphabetSize; i++) {
      for (let j = 0; j < alphabetSize; j++) {
        this.logSub[i][j] = logEmit(SmideStateIndex.SmideStateM, i, j);
      }
      this.logIns[i] = logEmit(SmideStateIndex.SmideStateI, null, i);
      this.logDel[i] = logEmit(SmideStateIndex.SmideStateD, i, null);
    }
    for (let i = 0; i < alphabetSize; i++) {
      for (let j = 0; j < alphabetSize; j++) {
          this.logOdds[i][j] = this.logSub[i][j] - (this.logDel[i] + this.logIns[j]);
      }
    }

    // Precompute baseline total log probabilities for insertions and deletions
    this.logDelTotal = x.reduce((sum, xi) => sum + logSumExp(xi.map((xij, j) => xij + this.logDel[j])), 0);
    this.logInsTotal = y.reduce((sum, yi) => sum + logSumExp(yi.map((yij, j) => yij + this.logIns[j])), 0);
    // Precompute logXOdds matrix
    this.xOdds = x.map((xi) => alphabetSymbolIndices.map((j) => 
        logSumExp (alphabetSymbolIndices.map((k) => xi[k] + this.logOdds[k][j]))));

    // Initialize the Forward matrix with -Infinity
    this.logF = Array.from({ length: this.x.length + 1 }, () =>
        Array.from({ length: this.y.length + 1 }, () => Array(3).fill(-Infinity))
    );

    // Fill Forward matrix, looping over all cells and states, testing the envelope, and then switching on the state
    for (let i = 0; i <= this.x.length; i++) {
      for (let j = 0; j <= this.y.length; j++) {
        // Match state
        if (i > 0 && j > 0 && this.envelope.visits(i, j, SmideStateIndex.SmideStateM)) {
          const logMatch = logSumExp (this.xOdds[i-1].map((xi,k) => xi + this.y[j-1][k]));
          const logPrevStart = (i == 1 && j == 1   // Start state only at (0,0)
                                 ? this.logTrans[SmideStateIndex.SmideStateS][SmideStateIndex.SmideStateM]
                                 : -Infinity);
          const logPrevMatch = this.logF[i - 1][j - 1][SmideStateIndex.SmideStateM - 1] + this.logTrans[SmideStateIndex.SmideStateM][SmideStateIndex.SmideStateM];
          const logPrevInsert = this.logF[i - 1][j - 1][SmideStateIndex.SmideStateI - 1] + this.logTrans[SmideStateIndex.SmideStateI][SmideStateIndex.SmideStateM];
          const logPrevDelete = this.logF[i - 1][j - 1][SmideStateIndex.SmideStateD - 1] + this.logTrans[SmideStateIndex.SmideStateD][SmideStateIndex.SmideStateM];

          this.logF[i][j][SmideStateIndex.SmideStateM - 1] = logSumExp([logPrevStart, logPrevMatch, logPrevInsert, logPrevDelete]) + logMatch;
        }

        // Insert state
        if (j > 0 && this.envelope.visits(i, j, SmideStateIndex.SmideStateI)) {
            const logPrevStart = (i == 0 && j == 1) // Start state only at (0,0)
                ? this.logTrans[SmideStateIndex.SmideStateS][SmideStateIndex.SmideStateI]
                : -Infinity;
          const logPrevMatch = this.logF[i][j - 1][SmideStateIndex.SmideStateM - 1] + this.logTrans[SmideStateIndex.SmideStateM][SmideStateIndex.SmideStateI];
          const logPrevInsert = this.logF[i][j - 1][SmideStateIndex.SmideStateI - 1] + this.logTrans[SmideStateIndex.SmideStateI][SmideStateIndex.SmideStateI];
          const logPrevDelete = this.logF[i][j - 1][SmideStateIndex.SmideStateD - 1] + this.logTrans[SmideStateIndex.SmideStateD][SmideStateIndex.SmideStateI];

          this.logF[i][j][SmideStateIndex.SmideStateI - 1] = logSumExp([logPrevStart, logPrevMatch, logPrevInsert, logPrevDelete]);
        }

        // Delete state
        if (i > 0 && this.envelope.visits(i, j, SmideStateIndex.SmideStateD)) {
          const logPrevStart = (i == 1 && j == 0) // Start state only at (0,0)
              ? this.logTrans[SmideStateIndex.SmideStateS][SmideStateIndex.SmideStateD]
              : -Infinity;
          const logPrevMatch = this.logF[i - 1][j][SmideStateIndex.SmideStateM - 1] + this.logTrans[SmideStateIndex.SmideStateM][SmideStateIndex.SmideStateD];
          const logPrevInsert = this.logF[i - 1][j][SmideStateIndex.SmideStateI - 1] + this.logTrans[SmideStateIndex.SmideStateI][SmideStateIndex.SmideStateD];
          const logPrevDelete = this.logF[i - 1][j][SmideStateIndex.SmideStateD - 1] + this.logTrans[SmideStateIndex.SmideStateD][SmideStateIndex.SmideStateD];

          this.logF[i][j][SmideStateIndex.SmideStateD - 1] = logSumExp([logPrevStart, logPrevMatch, logPrevInsert, logPrevDelete]);
        }
      }
    }

    // Final state E
    this.logForward = logSumExp ([SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateD]
                .map ((i) => this.getLogF(this.x.length, this.y.length, i) + this.logTrans[i][SmideStateIndex.SmideStateE])
                .concat (x.length == 0 && y.length == 0 ? [this.logTrans[SmideStateIndex.SmideStateS][SmideStateIndex.SmideStateE]] : []));

  }
}


/**
 * Linear-space Forward likelihood — `\forwardstriplikelihood`
 * (LaTeX §3.5.4 "Linear-space Forward likelihood").
 *
 * Returns the total log Forward probability — identical to
 * `new SmideForwardMatrix(hmm, x, y, envelope).getLogForward()` — but
 * stores only two rolling rows of the DP (`O(\smide · (Ly+1))` memory)
 * instead of the full `O(\smide · Lx · Ly)` table.  Time is unchanged:
 * every cell is evaluated exactly once.
 *
 * This is the `\forwardstrip` primitive (§3.5.5) run once end-to-end and
 * read at the absorbing state; the linear-space stochastic traceback runs
 * the same strip twice (forward + reverse) per recursion level.
 *
 * Rolls over the `i` (x) axis, so the retained row has `Ly+1` cells.  For
 * `O(\smide · min(Lx,Ly))` on inputs with `Ly > Lx`, run the column-major
 * orientation (a follow-up; the spec's "cut the longer axis to be i").
 *
 * The recurrence, S-boundary handling, envelope gating, and odds-ratio
 * emission convention are identical to {@link SmideForwardMatrix}; this is
 * deliberately a line-for-line rolling-row mirror so the two stay in sync.
 */
export function forwardLikelihoodLinearSpace(
    hmm: SmidePairHMM,
    x: LogProfile,
    y: LogProfile,
    envelope: AlignmentEnvelope,
): Real {
    const Lx = x.length, Ly = y.length;
    const S = SmideStateIndex.SmideStateS, M = SmideStateIndex.SmideStateM,
          I = SmideStateIndex.SmideStateI, D = SmideStateIndex.SmideStateD,
          E = SmideStateIndex.SmideStateE;
    const lt = hmm.getLogTransitionMatrix();

    // Precompute (mirrors the SmideForwardMatrix constructor).
    const A = hmm.getAlphabet().length;
    const logEmit = hmm.getLogEmissionFunction();
    const logSub: Real[][] = [], logIns: Real[] = [], logDel: Real[] = [];
    for (let a = 0; a < A; a++) {
        const row: Real[] = [];
        for (let b = 0; b < A; b++) row.push(logEmit(M, a, b));
        logSub.push(row);
        logIns.push(logEmit(I, null, a));
        logDel.push(logEmit(D, a, null));
    }
    const logOdds: Real[][] = logSub.map((row, a) => row.map((v, b) => v - (logDel[a] + logIns[b])));
    const logDelTotal = x.reduce((s, xi) => s + logSumExp(xi.map((v, j) => v + logDel[j])), 0);
    const logInsTotal = y.reduce((s, yi) => s + logSumExp(yi.map((v, j) => v + logIns[j])), 0);
    const xOdds: LogProfile = x.map((xi) =>
        Array.from({ length: A }, (_, j) => logSumExp(xi.map((xik, k) => xik + logOdds[k][j]))));

    // Two rolling rows; each row is (Ly+1) cells of [M,I,D] (state-1 indexed).
    const newRow = (): Real[][] => Array.from({ length: Ly + 1 }, () => [-Infinity, -Infinity, -Infinity]);
    let prev = newRow(); // row i-1 (row -1 is all -Infinity)
    let cur = newRow();  // row i

    for (let i = 0; i <= Lx; i++) {
        for (let j = 0; j <= Ly; j++) { cur[j][0] = -Infinity; cur[j][1] = -Infinity; cur[j][2] = -Infinity; }
        for (let j = 0; j <= Ly; j++) {
            // Match: reads row i-1, column j-1.
            if (i > 0 && j > 0 && envelope.visits(i, j, M)) {
                const logMatch = logSumExp(xOdds[i - 1].map((xv, k) => xv + y[j - 1][k]));
                const ps = (i === 1 && j === 1) ? lt[S][M] : -Infinity;
                cur[j][M - 1] = logSumExp([
                    ps,
                    prev[j - 1][M - 1] + lt[M][M],
                    prev[j - 1][I - 1] + lt[I][M],
                    prev[j - 1][D - 1] + lt[D][M],
                ]) + logMatch;
            }
            // Delete: reads row i-1, column j.
            if (i > 0 && envelope.visits(i, j, D)) {
                const ps = (i === 1 && j === 0) ? lt[S][D] : -Infinity;
                cur[j][D - 1] = logSumExp([
                    ps,
                    prev[j][M - 1] + lt[M][D],
                    prev[j][I - 1] + lt[I][D],
                    prev[j][D - 1] + lt[D][D],
                ]);
            }
            // Insert: reads the current row, column j-1 (so fill left→right).
            if (j > 0 && envelope.visits(i, j, I)) {
                const ps = (i === 0 && j === 1) ? lt[S][I] : -Infinity;
                cur[j][I - 1] = logSumExp([
                    ps,
                    cur[j - 1][M - 1] + lt[M][I],
                    cur[j - 1][I - 1] + lt[I][I],
                    cur[j - 1][D - 1] + lt[D][I],
                ]);
            }
        }
        const tmp = prev; prev = cur; cur = tmp; // `prev` now holds row i
    }

    // `prev` holds the final row (i = Lx).  Read the absorbing-state mass.
    const finalRow = prev;
    const terms = [M, I, D].map((s) => finalRow[Ly][s - 1] + lt[s][E]);
    if (Lx === 0 && Ly === 0) terms.push(lt[S][E]);
    const logForward = logSumExp(terms);
    return logForward + logDelTotal + logInsTotal;
}


/**
 * Finds the most probable state path for a given pairwise alignment.
 * 
 * This function converts a pairwise alignment into the corresponding SMIDE
 * state path by deterministically assigning states based on the alignment
 * structure. Insertions correspond to Insert states, deletions to Delete
 * states, and aligned positions to Match states.
 * 
 * @param pairwise - The pairwise alignment to convert
 * @param lenX - Length of the ancestor sequence
 * @param lenY - Length of the descendant sequence
 * @returns The most probable state path corresponding to the alignment
 * 
 * @example
 * ```typescript
 * const alignment = new PairwiseAlignment([[0,0], [1,2]], 2, 3);
 * const path = MostProbableStatePath(alignment, 2, 3);
 * // Returns: [S, M, I, M, E] representing: Start, Match, Insert, Match, End
 * ```
 */
export function MostProbableStatePath(
  pairwise: PairwiseAlignment,
  lenX: SeqLen,
  lenY: SeqLen
): SmideStatePath {
  const path: SmideStatePath = [SmideStateIndex.SmideStateS];
  const I = SmideStateIndex.SmideStateI;
  const D = SmideStateIndex.SmideStateD;
  const M = SmideStateIndex.SmideStateM;
  let x = 0;
  let y = 0;

  for (const [i, j] of pairwise.getPairs()) {
    while (y < j) {
      path.push(I);
      y++;
    }
    while (x < i) {
      path.push(D);
      x++;
    }
    path.push(M);
    x++;
    y++;
  }

  while (y < lenY) {
    path.push(I);
    y++;
  }
  while (x < lenX) {
    path.push(D);
    x++;
  }

  path.push(SmideStateIndex.SmideStateE);

  return path;
}