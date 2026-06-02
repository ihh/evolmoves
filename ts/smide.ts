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

  private trans: Real[][];  // Transition matrix, size nStates x nStates
  private sub: Real[][];  // Emission weights for entering match state, size alphabet.length x alphabet.length
  private ins: Real[];  // Emission weights for entering insert state, size alphabet.length
  private del: Real[];  // Emission weights for entering delete state, size alphabet.length

  /**
   * Creates a new SMIDE pairwise HMM.
   * 
   * @param alphabet The sequence alphabet
   */
  constructor(alphabet: string[]) {
    this.alphabet = alphabet;
    this.nStates = 5; // S, M, I, D, E
    this.trans = Array.from({ length: this.nStates }, () => Array(this.nStates).fill(0));
    this.sub = Array.from({ length: this.alphabet.length }, () => Array(this.alphabet.length).fill(0));
    this.ins = Array(this.alphabet.length).fill(0);
    this.del = Array(this.alphabet.length).fill(0);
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
  getEmissionFunction(): (state: StateIndex, ancestorSymbol: SeqPos | null, descendantSymbol: SeqPos | null) => Real {
    return (state: StateIndex, ancestorSymbol: SeqPos | null, descendantSymbol: SeqPos | null): Real => {
      if (state === SmideStateIndex.SmideStateS || state === SmideStateIndex.SmideStateE) {
        return (ancestorSymbol === null && descendantSymbol === null) ? 1 : 0;
      }
      if (state === SmideStateIndex.SmideStateM) {
        if (ancestorSymbol !== null && descendantSymbol !== null) {
          return this.sub[ancestorSymbol][descendantSymbol];
        }
        return 0;
      }
      if (state === SmideStateIndex.SmideStateI) {
        return ancestorSymbol === null && descendantSymbol !== null ? this.ins[descendantSymbol] : 0;
      }
      if (state === SmideStateIndex.SmideStateD) {
        return ancestorSymbol !== null && descendantSymbol === null ? this.del[ancestorSymbol] : 0;
      }
      return 0; // Invalid state
    };
  }

  /**
   * Returns a copy of the transition matrix.
   * 
   * @returns Deep copy of the transition probability matrix
   */
  getTransitionMatrix(): Real[][] {
      // return deep copy of this.trans
      return this.trans.map(row => [...row]);
  }

  /**
   * Sets a specific entry in the transition matrix.
   * 
   * @param fromState Source state index
   * @param toState Target state index
   * @param value Transition probability
   * @throws Error if state indices are invalid
   */
  setTransitionMatrixEntry(fromState: StateIndex, toState: StateIndex, value: Real): void {
      if (fromState < 0 || fromState >= this.nStates || toState < 0 || toState >= this.nStates) {
          throw new Error('Invalid state index');
      }
      this.trans[fromState][toState] = value;
  }

  /**
   * Sets the entire transition matrix.
   * 
   * @param matrix - 2D array of transition probabilities (nStates x nStates)
   * @throws Error if matrix dimensions don't match the number of states
   */
  setTransitionMatrix(matrix: Real[][]): void {
    if (matrix.length !== this.nStates || matrix.some(row => row.length !== this.nStates)) {
      throw new Error('Invalid transition matrix dimensions');
    }
    this.trans = matrix.map(row => [...row]);
  }

  /**
   * Returns a copy of the substitution matrix.
   * 
   * @returns Deep copy of the substitution probability matrix
   */
  getSubstitutionMatrix(): Real[][] {
      // return deep copy of this.sub
      return this.sub.map(row => [...row]);
  }

  /**
   * Returns a copy of the insertion probabilities.
   * 
   * @returns Deep copy of the insertion probability array
   */
  getInsertionProbabilities(): Real[] {
      // return deep copy of this.ins
      return [...this.ins];
  }

  /**
   * Returns a copy of the deletion probabilities.
   * 
   * @returns Deep copy of the deletion probability array
   */
  getDeletionProbabilities(): Real[] {
        // return deep copy of this.del
        return [...this.del];
    }
    
    /**
     * Sets a specific entry in the substitution matrix.
     * 
     * @param ancestorSymbol - Symbol index in the ancestor sequence alphabet
     * @param descendantSymbol - Symbol index in the descendant sequence alphabet
     * @param value - Substitution probability for this symbol pair
     * @throws Error if symbol indices are invalid
     */
    setSubstitutionMatrixEntry(ancestorSymbol: SeqPos, descendantSymbol: SeqPos, value: Real): void {
        if (ancestorSymbol < 0 || ancestorSymbol >= this.alphabet.length ||
            descendantSymbol < 0 || descendantSymbol >= this.alphabet.length) {
            throw new Error('Invalid symbol index');
        }
        this.sub[ancestorSymbol][descendantSymbol] = value;
    }

    /**
     * Sets the insertion probability for a specific symbol.
     * 
     * @param symbol - Symbol index in the alphabet
     * @param value - Insertion probability for this symbol
     * @throws Error if symbol index is invalid
     */
    setInsertionProbability(symbol: SeqPos, value: Real): void {
        if (symbol < 0 || symbol >= this.alphabet.length) {
            throw new Error('Invalid symbol index');
        }
        this.ins[symbol] = value;
    }

    /**
     * Sets the deletion probability for a specific symbol.
     * 
     * @param symbol - Symbol index in the alphabet
     * @param value - Deletion probability for this symbol
     * @throws Error if symbol index is invalid
     */
    setDeletionProbability(symbol: SeqPos, value: Real): void {
        if (symbol < 0 || symbol >= this.alphabet.length) {
            throw new Error('Invalid symbol index');
        }
        this.del[symbol] = value;
    }

    /**
     * Sets the entire substitution matrix.
     * 
     * @param matrix - 2D array of substitution probabilities (alphabet.length x alphabet.length)
     * @throws Error if matrix dimensions don't match the alphabet size
     */
    setSubstitutionMatrix(matrix: Real[][]): void {
        if (matrix.length !== this.alphabet.length || matrix.some(row => row.length !== this.alphabet.length)) {
            throw new Error('Invalid substitution matrix dimensions');
        }
        this.sub = matrix.map(row => [...row]);
    }

    /**
     * Sets the entire insertion probabilities array.
     * 
     * @param probabilities - Array of insertion probabilities (length must equal alphabet size)
     * @throws Error if array length doesn't match the alphabet size
     */
    setInsertionProbabilities(probabilities: Real[]): void {
        if (probabilities.length !== this.alphabet.length) {
            throw new Error('Invalid insertion probabilities length');
        }
        this.ins = [...probabilities];
    }

    /**
     * Sets the entire deletion probabilities array.
     * 
     * @param probabilities - Array of deletion probabilities (length must equal alphabet size)
     * @throws Error if array length doesn't match the alphabet size
     */
    setDeletionProbabilities(probabilities: Real[]): void {
        if (probabilities.length !== this.alphabet.length) {
            throw new Error('Invalid deletion probabilities length');
        }
        this.del = [...probabilities];
    }

    /**
     * Sets all emission probabilities (substitution, insertion, and deletion) at once.
     * 
     * @param sub - Substitution matrix (alphabet.length x alphabet.length)
     * @param ins - Insertion probabilities array (length must equal alphabet size)
     * @param del - Deletion probabilities array (length must equal alphabet size)
     * @throws Error if any array dimensions don't match the alphabet size
     */
    setEmissionProbabilities(sub: Real[][], ins: Real[], del: Real[]): void {
        this.setSubstitutionMatrix(sub);
        this.setInsertionProbabilities(ins);
        this.setDeletionProbabilities(del);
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
 */

/**
 * Thrown by `SmideForwardMatrix.traceback` when the entire Forward DP
 * has underflowed to log -∞ (no positive-probability cell exists).
 * This is a legitimate signal that the model assigns zero probability
 * to *any* alignment of the given (x, y) under the supplied parameters
 * — e.g., when a branch length is so small that exp(Qt) for any
 * substitution underflows to zero.  MCMC kernels catch this and treat
 * the corresponding move as rejected (Q = 0 → reject).
 */
export class NoTracebackPathError extends Error {
    constructor(message: string = 'No valid traceback path found') {
        super(message);
        this.name = 'NoTracebackPathError';
    }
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
    const path: StatePath = [];
    let i = this.x.length;
    let j = this.y.length;
    let k = SmideStateIndex.SmideStateE;
    path.unshift(k);

    // Compute log probability of the sampled path
    let logPathProb = 0;

    // Helper to get possible previous states and their (i',j') offsets
    const prevStates = (state: SmideStateIndex): { prev: SmideStateIndex, di: number, dj: number }[] => {
      switch (state) {
        case SmideStateIndex.SmideStateM:
          return [
            { prev: SmideStateIndex.SmideStateM, di: -1, dj: -1 },
            { prev: SmideStateIndex.SmideStateI, di: -1, dj: -1 },
            { prev: SmideStateIndex.SmideStateD, di: -1, dj: -1 },
            { prev: SmideStateIndex.SmideStateS, di: -1, dj: -1 }
          ];
        case SmideStateIndex.SmideStateI:
          return [
            { prev: SmideStateIndex.SmideStateM, di: 0, dj: -1 },
            { prev: SmideStateIndex.SmideStateI, di: 0, dj: -1 },
            { prev: SmideStateIndex.SmideStateD, di: 0, dj: -1 },
            { prev: SmideStateIndex.SmideStateS, di: 0, dj: -1 }
          ];
        case SmideStateIndex.SmideStateD:
          return [
            { prev: SmideStateIndex.SmideStateM, di: -1, dj: 0 },
            { prev: SmideStateIndex.SmideStateI, di: -1, dj: 0 },
            { prev: SmideStateIndex.SmideStateD, di: -1, dj: 0 },
            { prev: SmideStateIndex.SmideStateS, di: -1, dj: 0 }
          ];
        case SmideStateIndex.SmideStateE:
          return [
            { prev: SmideStateIndex.SmideStateM, di: 0, dj: 0 },
            { prev: SmideStateIndex.SmideStateI, di: 0, dj: 0 },
            { prev: SmideStateIndex.SmideStateD, di: 0, dj: 0 },
            { prev: SmideStateIndex.SmideStateS, di: 0, dj: 0 }
          ];
        default:
          return [];
      }
    };

    // Start from E, walk back to S
    while (k !== SmideStateIndex.SmideStateS) {
      let candidates: { prev: SmideStateIndex, di: number, dj: number, logF: Real, logTrans: Real }[] = [];
      for (const { prev, di, dj } of prevStates(k)) {
        const ni = i + di;
        const nj = j + dj;
        if (ni < 0 || nj < 0) continue;
        // Only consider valid transitions
        let logF: Real;
        if (prev === SmideStateIndex.SmideStateS) {
          // Only allow S at (0,0)
          if (ni !== 0 || nj !== 0) continue;
          logF = 0;
        } else {
          logF = this.getLogF(ni, nj, prev);
        }
        const logTrans = this.logTrans[prev][k];
        if (logF > -Infinity && logTrans > -Infinity) {
          candidates.push({ prev, di, dj, logF, logTrans });
        }
      }
      if (candidates.length === 0) {
        throw new NoTracebackPathError();
      }
      // Compute normalized probabilities in log-space
      const logProbs = candidates.map(c => c.logF + c.logTrans);
      const logSum = logSumExp(logProbs);
      // Sample previous state
      let r = uniformRng();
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
      // Update logPathProb
      logPathProb += logProbs[chosenIdx] - logSum;
      // Step back
      i += chosen.di;
      j += chosen.dj;
      k = chosen.prev;
      path.unshift(k);
    }

    return { path, logProb: logPathProb };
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

    this.logTrans = hmm.getTransitionMatrix().map(row => row.map(Util.log));

    const alphabetSize = hmm.getAlphabet().length;
    const alphabetSymbolIndices = Array.from({ length: alphabetSize }, (_, i) => i);
    this.logSub = Array.from({ length: alphabetSize }, () => Array(alphabetSize).fill(0));
    this.logIns = Array(alphabetSize).fill(0);
    this.logDel = Array(alphabetSize).fill(0);
    this.logOdds = Array.from({ length: alphabetSize }, () => Array(alphabetSize).fill(0));

    // Precompute logs of substitution, insertion, and deletion probabilities
    for (let i = 0; i < alphabetSize; i++) {
      for (let j = 0; j < alphabetSize; j++) {
        const subProb = hmm.getEmissionFunction()(SmideStateIndex.SmideStateM, i, j);
        this.logSub[i][j] = Util.log(subProb);
      }
      const insProb = hmm.getEmissionFunction()(SmideStateIndex.SmideStateI, null, i);
      const delProb = hmm.getEmissionFunction()(SmideStateIndex.SmideStateD, i, null);
      this.logIns[i] = Util.log(insProb);
      this.logDel[i] = Util.log(delProb);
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