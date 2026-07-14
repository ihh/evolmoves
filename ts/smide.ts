import { Integer, Real, Util, logSumExp, RandomNumberGenerator } from './mathutil'
import { ForkedRng } from './rng'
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
  // Substitution block size for site-class mixtures: the M-state emission
  // (subLog) is block-DIAGONAL over `numClasses` contiguous blocks of
  // `subBlockSize` symbols (a residue can only substitute within its class).
  // Defaults to the full alphabet (single class); set via setSubBlockSize when
  // the model is a BlockyRateMatrix.  The Forward variants restrict their
  // emission premultiply (xOdds) to within-block — O(C·A²), not O((C·A)²) —
  // bit-identically (cross-block emissions are −∞).
  private subBlockSize: Integer;

  // Log-space transition matrix is the canonical storage.  All emission /
  // substitution / insert / delete weights are also kept in log space.
  // Real-space values are derived via `exp` only when the caller really
  // wants them (legacy fixture inputs, the Felsenstein column DP).
  private transLog: Real[][];
  // M-state emission, stored PER BLOCK to keep site-class mixtures O(C·A²), not
  // O((C·A)²): `subLogBlocks[c][i][j]` = log P(child=(c,j) | parent=(c,i), M).
  // A residue substitutes only within its class, so the augmented (C·A)×(C·A)
  // matrix is block-diagonal and only the C diagonal A×A blocks are stored.
  // LAZY: `null` until first emission ACCESS or a set*.  Avoids eagerly
  // allocating C·A² (or, for a mixture before setSubBlockSize, the dense
  // (C·A)²) in the constructor — the per-branch-per-eval cost that dominated
  // mixture likelihood (a transitions-only HMM never touches it at all).
  private subLogBlocks: Real[][][] | null;
  private insLog:   Real[];    // log emission weights, I-state, [desc]
  private delLog:   Real[];    // log emission weights, D-state, [anc]

  /**
   * Creates a new SMIDE pairwise HMM.
   * 
   * @param alphabet The sequence alphabet
   */
  constructor(alphabet: string[]) {
    this.alphabet = alphabet;
    this.subBlockSize = alphabet.length; // single class by default
    this.nStates = 5; // S, M, I, D, E
    this.transLog = Array.from({ length: this.nStates }, () => Array(this.nStates).fill(-Infinity));
    // Emission allocated lazily (see field doc + ensureSubLogBlocks): NOT here,
    // so the per-branch indel-likelihood HMM (which needs only transitions)
    // never pays the C·A² fill.
    this.subLogBlocks = null;
    this.insLog   = Array(this.alphabet.length).fill(-Infinity);
    this.delLog   = Array(this.alphabet.length).fill(-Infinity);
  }

  /** Lazily materialise the default M-emission: `numClasses` blocks of
   *  `subBlockSize²` filled with −∞ (O(C·A²)).  Single class ⇒ one A×A block,
   *  byte-identical to the old eager default.  Called on first emission read or
   *  per-entry write; the per-block setters replace it wholesale and skip this. */
  private ensureSubLogBlocks(): Real[][][] {
    if (this.subLogBlocks === null) {
      const bs = this.subBlockSize;
      const nb = this.alphabet.length / bs;
      this.subLogBlocks = Array.from({ length: nb }, () =>
        Array.from({ length: bs }, () => new Array<Real>(bs).fill(-Infinity)));
    }
    return this.subLogBlocks;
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

  /** Substitution block size (site-class mixtures): the M-emission is
   *  block-diagonal over contiguous blocks of this width.  Equals the full
   *  alphabet size for a single class. */
  getSubBlockSize(): Integer {
    return this.subBlockSize;
  }

  /** Set the substitution block size (called by mixture-model HMM subclasses,
   *  e.g. TKF92JointPairHMM from a BlockyRateMatrix). */
  setSubBlockSize(bs: Integer): void {
    this.subBlockSize = bs;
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
    const blocks = this.ensureSubLogBlocks(); // materialise once; the HMM is fully built before this is called
    return (state: StateIndex, ancestorSymbol: SeqPos | null, descendantSymbol: SeqPos | null): Real => {
      if (state === SmideStateIndex.SmideStateS || state === SmideStateIndex.SmideStateE) {
        return (ancestorSymbol === null && descendantSymbol === null) ? 0 : -Infinity;
      }
      if (state === SmideStateIndex.SmideStateM) {
        if (ancestorSymbol !== null && descendantSymbol !== null) {
          const bs = this.subBlockSize;
          const blk = Math.floor(ancestorSymbol / bs);
          if (Math.floor(descendantSymbol / bs) !== blk) return -Infinity; // cross-block substitution
          return blocks[blk][ancestorSymbol - blk * bs][descendantSymbol - blk * bs];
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

  /** Log-space substitution matrix (`[a][b] = log P(child=b | parent=a, M)`),
   *  reassembled from the per-block storage (block-diagonal; off-block = −∞).
   *  Prefer {@link getSubLogBlocks} on hot paths to avoid the (C·A)² array. */
  getLogSubstitutionMatrix(): Real[][] {
      const A = this.alphabet.length, bs = this.subBlockSize;
      const subLogBlocks = this.ensureSubLogBlocks();
      const full = Array.from({ length: A }, () => Array<Real>(A).fill(-Infinity));
      for (let c = 0; c < subLogBlocks.length; c++) {
          const off = c * bs, blk = subLogBlocks[c];
          for (let i = 0; i < bs; i++) for (let j = 0; j < bs; j++) full[off + i][off + j] = blk[i][j];
      }
      return full;
  }

  /** Per-block M-emission (numClasses × subBlockSize²) — the O(C·A²) storage the
   *  Forward variants + WASM/WGSL marshalling read directly. */
  getSubLogBlocks(): Real[][][] {
      return this.ensureSubLogBlocks();
  }

  /** Log-space insertion-emission probabilities. */
  getLogInsertionProbabilities(): Real[] {
      return [...this.insLog];
  }

  /** Log-space deletion-emission probabilities. */
  getLogDeletionProbabilities(): Real[] {
      return [...this.delLog];
  }

  /** Sets the M-emission from a full (C·A)×(C·A) matrix by extracting its
   *  diagonal blocks (single class = one block).  Convenience for single-class
   *  callers / fixtures; the off-block entries (−∞) are discarded. */
  setLogSubstitutionMatrix(matrix: Real[][]): void {
      if (matrix.length !== this.alphabet.length || matrix.some(row => row.length !== this.alphabet.length)) {
          throw new Error('Invalid substitution matrix dimensions');
      }
      const bs = this.subBlockSize, nb = this.alphabet.length / bs;
      this.subLogBlocks = Array.from({ length: nb }, (_, c) => {
          const off = c * bs;
          return Array.from({ length: bs }, (_, i) => Array.from({ length: bs }, (_, j) => matrix[off + i][off + j]));
      });
  }

  /** Sets the M-emission directly from per-block matrices (the O(C·A²) path). */
  setLogSubstitutionBlocks(blocks: Real[][][]): void {
      this.subLogBlocks = blocks.map(b => b.map(row => [...row]));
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

  /** Sets all log-space emission probabilities at once (full-matrix M-emission). */
  setLogEmissionProbabilities(subLog: Real[][], insLog: Real[], delLog: Real[]): void {
      this.setLogSubstitutionMatrix(subLog);
      this.setLogInsertionProbabilities(insLog);
      this.setLogDeletionProbabilities(delLog);
  }

  /** Sets all log-space emission probabilities, M-emission PER BLOCK (O(C·A²)). */
  setLogEmissionBlocks(subLogBlocks: Real[][][], insLog: Real[], delLog: Real[]): void {
      this.setLogSubstitutionBlocks(subLogBlocks);
      this.setLogInsertionProbabilities(insLog);
      this.setLogDeletionProbabilities(delLog);
  }

  /** Sets a specific M-emission entry (must be within a class block; cross-block
   *  entries are structurally −∞). */
  setLogSubstitutionMatrixEntry(ancestorSymbol: SeqPos, descendantSymbol: SeqPos, logValue: Real): void {
      const bs = this.subBlockSize, blk = Math.floor(ancestorSymbol / bs);
      this.ensureSubLogBlocks()[blk][ancestorSymbol - blk * bs][descendantSymbol - blk * bs] = logValue;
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
  private logIns: Real[];  // logIns[i] = log(ins[i])
  private logDel: Real[];  // logDel[i] = log(del[i])

  // Ancestral PSWM premultiplied by the substitution matrix:
  //   xOdds[i][k] = log Σ_κ x[i][κ] e_M(κ,k).
  // The match emission is the PROFILE-level odds E_M(i,j)/(E_D(i)·E_I(j)); the
  // E_D(i)/E_I(j) backgrounds are subtracted per-cell in logMatch.  NB this is
  // NOT a per-residue odds e_M/(e_D·e_I) summed over the profile — that form is
  // only exact for one-hot profiles or uniform equilibrium (see diag-odds-emission).
  private xOdds: LogProfile;
  private logExD: Real[];     // logExD[i] = log Σ_κ x[i][κ] e_D(κ)   (per ancestor position)
  private logEyI: Real[];     // logEyI[j] = log Σ_k  y[j][k] e_I(k)   (per descendant position)
  private logDelTotal: Real;  // = Σ_i logExD[i]   (path-independent)
  private logInsTotal: Real;  // = Σ_j logEyI[j]   (path-independent)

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
   * @param opts.memoryBudget - When finite, sample the path in linear strip
   *   memory via {@link smideForwardTracebackLinearSpace} instead of reading
   *   off this full O(SMIDE·Lx·Ly) matrix: subrectangles of ≤ `memoryBudget`
   *   envelope cells fall back to a one-shot traceback, larger ones are M/D
   *   row-cut and recursed.  The default (`Infinity`) keeps the legacy full-
   *   matrix traceback, which is bit-identical for SBC reproducibility.
   *   Both draw from the same conditional posterior over paths.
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
  traceback(uniformRng: RandomNumberGenerator, opts?: { memoryBudget?: number }): { path: StatePath, logProb: Real } {
    const budget = opts?.memoryBudget ?? Infinity;
    if (budget === Infinity) {
      return smideTraceback(
        this.x.length,
        this.y.length,
        (i, j, s) => this.getLogF(i, j, s),
        this.logTrans,
        uniformRng,
      );
    }
    return smideForwardTracebackLinearSpace(this.hmm, this.x, this.y, this.envelope, uniformRng, budget);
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
    const subBlockSize = hmm.getSubBlockSize(); // site-class block (= alphabetSize for single class)
    const alphabetSymbolIndices = Array.from({ length: alphabetSize }, (_, i) => i);
    // M-emission read PER BLOCK (numClasses × subBlockSize²) — never a (C·A)²
    // array.  Off-block emissions are −∞ (a residue substitutes within its class).
    const subLogBlocks = hmm.getSubLogBlocks();
    this.logIns = Array(alphabetSize).fill(0);
    this.logDel = Array(alphabetSize).fill(0);

    const logEmit = hmm.getLogEmissionFunction();
    for (let i = 0; i < alphabetSize; i++) {
      this.logIns[i] = logEmit(SmideStateIndex.SmideStateI, null, i);
      this.logDel[i] = logEmit(SmideStateIndex.SmideStateD, i, null);
    }

    // Per-position single-sequence backgrounds E_D(i), E_I(j) and their
    // (path-independent) totals.
    this.logExD = x.map((xi) => logSumExp(xi.map((xik, k) => xik + this.logDel[k])));
    this.logEyI = y.map((yj) => logSumExp(yj.map((yjk, k) => yjk + this.logIns[k])));
    this.logDelTotal = this.logExD.reduce((s, v) => s + v, 0);
    this.logInsTotal = this.logEyI.reduce((s, v) => s + v, 0);
    // Premultiply the ancestral PSWM by the per-block substitution emission:
    // xOdds[i][k] = log Σ_{κ in k's class} x[i][κ] + subLogBlocks[blk][κ_local][k_local].
    // Single class ⇒ one block, identical to the full premultiply.
    this.xOdds = x.map((xi) => alphabetSymbolIndices.map((k) => {
      const blk = Math.floor(k / subBlockSize), off = blk * subBlockSize, kl = k - off;
      const bm = subLogBlocks[blk];
      const terms: Real[] = [];
      for (let a = 0; a < subBlockSize; a++) terms.push(xi[off + a] + bm[a][kl]);
      return logSumExp(terms);
    }));

    // Initialize the Forward matrix with -Infinity
    this.logF = Array.from({ length: this.x.length + 1 }, () =>
        Array.from({ length: this.y.length + 1 }, () => Array(3).fill(-Infinity))
    );

    // Fill Forward matrix, looping over all cells and states, testing the envelope, and then switching on the state
    for (let i = 0; i <= this.x.length; i++) {
      for (let j = 0; j <= this.y.length; j++) {
        // Match state
        if (i > 0 && j > 0 && this.envelope.visits(i, j, SmideStateIndex.SmideStateM)) {
          const logMatch = logSumExp (this.xOdds[i-1].map((xik,k) => xik + this.y[j-1][k]))
                           - this.logExD[i-1] - this.logEyI[j-1];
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
 * Band-compact, analytic-delete Forward — the *optimized* form of the
 * envelope Forward.  LaTeX §"Forward algorithm with envelope" explicitly
 * invites this: its cell-by-cell recurrence is "presented succinctly for
 * debugging and verification", with the optimized implementation expected to
 * differ (line 1498-1503).  This computes the identical `F(i,j,k)` and
 * `ForwardLikelihood` as {@link SmideForwardMatrix}, but materializes ONLY
 * the coordinate band `[xbegin(y), xend(y))` per descendant row; the
 * trailing-delete staircase (`i >= xend(y)`, LaTeX line 1292) is NEVER
 * stored — its geometric D-continuation
 *   `F(i,y,D) = F(xend(y), y, D) · t_DD^{i - xend(y)}`
 * is computed in closed form, on demand, only where it feeds the next row's
 * overhang cells `[xend(y), xend(y+1))`.
 *
 * Orientation: outer over descendant rows `j`, inner over ancestor band `i`
 * (transposed from {@link SmideForwardMatrix}'s `i`-outer loop), because `D`
 * recurs *within* a row (`D[i,j] <- (i-1,j)`) while `M`/`I` read the previous
 * row.  Design follows the JAX reference sketch.
 *
 * Requires `envelope.coordBounds` (set by `CoordEnvelope` / `FullEnvelope` /
 * `AlignmentBandedEnvelope`).  Throws for envelopes without it (e.g.
 * `LocalAlignmentEnvelope`'s path region) — the caller should fall back to
 * {@link SmideForwardMatrix}.
 *
 * `getLogF(i,j,k)` answers any cell — band cells from storage, staircase `D`
 * cells from the closed form — so it is cell-for-cell comparable to the
 * materialize-everything oracle.  `traceback` is NOT yet implemented: the
 * backward pass needs analytic delete-run sampling (a separate analysis).
 */
export class SmideForwardBandCompact {
  private hmm: SmidePairHMM;
  private y: LogProfile;
  private Lx: Integer;
  private Ly: Integer;
  private logTrans: Real[][];
  private logIns: Real[];
  private logDel: Real[];
  private xOdds: LogProfile;
  private logDelTotal: Real;
  private logInsTotal: Real;
  private xbegin: SeqPos[];
  private xend: SeqPos[];
  private xreach: SeqPos[];   // F2.10: trailing-D staircase reaches up to (one before) xreach[j].
  // band[j][i - xbegin[j]] = [F(i,j,M), F(i,j,I), F(i,j,D)] for the band only.
  private band: Real[][][];
  // logDseed[j] = log F(xend[j], j, D), the first staircase cell of row j;
  // F(i,j,D) for i >= xend[j] is logDseed[j] + (i - xend[j]) * logTrans[D][D].
  private logDseed: Real[];
  private logForward: Real; // internal (odds-ratio) normaliser, sans del/ins totals

  constructor(hmm: SmidePairHMM, x: LogProfile, y: LogProfile, envelope: AlignmentEnvelope) {
    // Convention contract: this coordBounds `(begin,end,reach)` staircase band-compact is a valid
    // fast path for NON-TRANSPOSED envelopes only (its production contract — `MakeEnvelope` never
    // transposes the forward envelope).  The canonical convention is `env.visits()` (used by
    // `SmideForwardMatrix` + the D&C traceback's per-lane visits() scan), which alone can express a
    // TRANSPOSED band's I↔D lane swap; a single coordBounds triple cannot, so on a manually-
    // transposed band this kernel disagrees with the visits() reference by ~1e-3.  That is
    // structurally UNREACHABLE here: the transpose path uses a pure visits() wrapper with no
    // coordBounds, so it hits the guard below (throws) rather than silently mis-scoring.  See
    // `ts/smide-probspace-band.ts` + doc/findings/probspace-conversion-2026-07-13.md.
    if (!envelope.coordBounds) {
      throw new Error('SmideForwardBandCompact requires envelope.coordBounds (CoordEnvelope/FullEnvelope/banded); use SmideForwardMatrix for path/local envelopes');
    }
    this.hmm = hmm;
    this.y = y;
    this.Lx = x.length;
    this.Ly = y.length;
    this.logTrans = hmm.getLogTransitionMatrix();

    const A = hmm.getAlphabet().length;
    const bs = hmm.getSubBlockSize(); // site-class block (= A for single class)
    const idx = Array.from({ length: A }, (_, i) => i);
    const logEmit = hmm.getLogEmissionFunction();
    // M-emission read PER BLOCK (numClasses × bs²) — no (C·A)² array.
    const subLogBlocks = hmm.getSubLogBlocks();
    this.logIns = Array(A).fill(0);
    this.logDel = Array(A).fill(0);
    for (let a = 0; a < A; a++) {
      this.logIns[a] = logEmit(SmideStateIndex.SmideStateI, null, a);
      this.logDel[a] = logEmit(SmideStateIndex.SmideStateD, a, null);
    }
    // Profile-level odds: premultiply ancestral PSWM by the substitution matrix and
    // subtract per-cell E_D/E_I backgrounds in logMatch (NOT per-residue odds, which
    // is only exact for one-hot profiles / uniform equilibrium).
    const logExD = x.map((xi) => logSumExp(xi.map((v, b) => v + this.logDel[b])));
    const logEyI = y.map((yi) => logSumExp(yi.map((v, b) => v + this.logIns[b])));
    this.logDelTotal = logExD.reduce((s, v) => s + v, 0);
    this.logInsTotal = logEyI.reduce((s, v) => s + v, 0);
    this.xOdds = x.map((xi) => idx.map((b) => {
      const blk = Math.floor(b / bs), off = blk * bs, bl = b - off, bm = subLogBlocks[blk];
      const terms: Real[] = [];
      for (let a = 0; a < bs; a++) terms.push(xi[off + a] + bm[a][bl]);
      return logSumExp(terms);
    }));

    this.xbegin = envelope.coordBounds.xbegin;
    this.xend = envelope.coordBounds.xend;
    // F2.10: default reach = Lx+1 (unbounded staircase, = the historical behaviour) when the
    // envelope predates the (start,end,reach) triple.
    this.xreach = envelope.coordBounds.xreach ?? new Array(this.Ly + 1).fill(this.Lx + 1);
    if (this.xbegin.length !== this.Ly + 1 || this.xend.length !== this.Ly + 1) {
      throw new Error(`coordBounds length ${this.xbegin.length}/${this.xend.length} != Ly+1=${this.Ly + 1}`);
    }

    const S = SmideStateIndex.SmideStateS, M = SmideStateIndex.SmideStateM,
      I = SmideStateIndex.SmideStateI, D = SmideStateIndex.SmideStateD, E = SmideStateIndex.SmideStateE;
    const t = this.logTrans;
    this.band = new Array(this.Ly + 1);
    this.logDseed = new Array(this.Ly + 1).fill(-Infinity);

    for (let j = 0; j <= this.Ly; j++) {
      const xb = this.xbegin[j], xe = this.xend[j];
      const width = Math.max(0, Math.min(xe, this.Lx + 1) - xb);
      const row: Real[][] = Array.from({ length: width }, () => [-Infinity, -Infinity, -Infinity]);
      this.band[j] = row;
      for (let i = xb; i < xe && i <= this.Lx; i++) {
        const w = i - xb;
        // M[i][j] <- (i-1, j-1); odds-ratio match emission.
        let logM = -Infinity;
        if (i > 0 && j > 0) {
          const terms: Real[] = [];
          if (i === 1 && j === 1) terms.push(t[S][M]);
          terms.push(this.internalF(i - 1, j - 1, M) + t[M][M]);
          terms.push(this.internalF(i - 1, j - 1, I) + t[I][M]);
          terms.push(this.internalF(i - 1, j - 1, D) + t[D][M]);
          const logMatch = logSumExp(this.xOdds[i - 1].map((xo, k) => xo + this.y[j - 1][k])) - logExD[i - 1] - logEyI[j - 1];
          logM = logSumExp(terms) + logMatch;
        }
        // I[i][j] <- (i, j-1); no emission (odds-ratio).
        let logI = -Infinity;
        if (j > 0) {
          const terms: Real[] = [];
          if (i === 0 && j === 1) terms.push(t[S][I]);
          terms.push(this.internalF(i, j - 1, M) + t[M][I]);
          terms.push(this.internalF(i, j - 1, I) + t[I][I]);
          terms.push(this.internalF(i, j - 1, D) + t[D][I]);
          logI = logSumExp(terms);
        }
        // Write M/I before D so the same-row D-recurrence reads the just-set cell.
        row[w][M - 1] = logM;
        row[w][I - 1] = logI;
        // D[i][j] <- (i-1, j) SAME row; no emission.
        let logD = -Infinity;
        if (i > 0) {
          const terms: Real[] = [];
          if (i === 1 && j === 0) terms.push(t[S][D]);
          terms.push(this.internalF(i - 1, j, M) + t[M][D]);
          terms.push(this.internalF(i - 1, j, I) + t[I][D]);
          terms.push(this.internalF(i - 1, j, D) + t[D][D]);
          logD = logSumExp(terms);
        }
        row[w][D - 1] = logD;
      }
      // Seed the staircase from this row's last band cell (xend[j]-1).
      const lastI = Math.min(xe, this.Lx + 1) - 1;
      if (lastI >= xb && lastI <= this.Lx) {
        const last = row[lastI - xb];
        this.logDseed[j] = logSumExp([last[M - 1] + t[M][D], last[I - 1] + t[I][D], last[D - 1] + t[D][D]]);
      }
    }

    const terms: Real[] = [
      this.internalF(this.Lx, this.Ly, M) + t[M][E],
      this.internalF(this.Lx, this.Ly, I) + t[I][E],
      this.internalF(this.Lx, this.Ly, D) + t[D][E],
    ];
    if (this.Lx === 0 && this.Ly === 0) terms.push(t[S][E]);
    this.logForward = logSumExp(terms);
  }

  /** F(i,j,state) for M/I/D — band cell from storage, staircase D from the
   *  closed form, else -Infinity.  Used both by the recurrence (reading the
   *  previous row / the just-filled same-row cells) and by `getLogF`. */
  private internalF(i: Integer, j: Integer, state: SmideStateIndex): Real {
    if (j < 0 || j > this.Ly || i < 0 || i > this.Lx) return -Infinity;
    const xb = this.xbegin[j], xe = this.xend[j];
    if (i >= xb && i < xe) {
      const row = this.band[j];
      const w = i - xb;
      if (w < row.length) return row[w][state - 1];
      return -Infinity;
    }
    if (i >= xe && i < this.xreach[j] && state === SmideStateIndex.SmideStateD) {
      const seed = this.logDseed[j];
      if (seed === -Infinity) return -Infinity;
      return seed + (i - xe) * this.logTrans[SmideStateIndex.SmideStateD][SmideStateIndex.SmideStateD];
    }
    return -Infinity;
  }

  getLogF(i: Integer, j: Integer, state: SmideStateIndex): Real {
    if (i < 0 || i > this.Lx || j < 0 || j > this.Ly || state < 0 || state > this.hmm.getNumStates()) return -Infinity;
    if (state === SmideStateIndex.SmideStateS) return i === 0 && j === 0 ? 0 : -Infinity;
    if (state === SmideStateIndex.SmideStateE) return i === this.Lx && j === this.Ly ? this.logForward : -Infinity;
    return this.internalF(i, j, state);
  }

  getLogForward(): Real {
    return this.logForward + this.logDelTotal + this.logInsTotal;
  }

  /**
   * Stochastic traceback.  The band-only storage suffices: {@link getLogF}
   * answers staircase `D` cells analytically, so the standard backward walk
   * samples correctly *through* delete-runs (cell-by-cell, each an O(1)
   * closed-form lookup).  Because `getLogF` is cell-for-cell equal to
   * {@link SmideForwardMatrix}, the sampled-path distribution is identical
   * (given the same RNG stream, the same path).
   *
   * A long delete-run is walked one cell at a time here; drawing the run
   * length in O(1) from its geometric weights is a possible optimization,
   * not needed for correctness — and distinct from the linear-space
   * divide-and-conquer reverse-strip analysis (deferred to the strip kernels).
   */
  traceback(uniformRng: RandomNumberGenerator): { path: StatePath, logProb: Real } {
    return smideTraceback(
      this.Lx,
      this.Ly,
      (i, j, s) => this.getLogF(i, j, s),
      this.logTrans,
      uniformRng,
    );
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
    opts?: { internal?: boolean },
): Real {
    const Lx = x.length, Ly = y.length;
    const S = SmideStateIndex.SmideStateS, M = SmideStateIndex.SmideStateM,
          I = SmideStateIndex.SmideStateI, D = SmideStateIndex.SmideStateD,
          E = SmideStateIndex.SmideStateE;
    const lt = hmm.getLogTransitionMatrix();

    // Precompute (mirrors the SmideForwardMatrix constructor).
    const A = hmm.getAlphabet().length;
    const logEmit = hmm.getLogEmissionFunction();
    const bs = hmm.getSubBlockSize(); // site-class block (= A for single class)
    const subLogBlocks = hmm.getSubLogBlocks(); // per-block M-emission (no (C·A)² array)
    const logIns: Real[] = [], logDel: Real[] = [];
    for (let a = 0; a < A; a++) {
        logIns.push(logEmit(I, null, a));
        logDel.push(logEmit(D, a, null));
    }
    // Profile-level odds (premultiply by substitution matrix; per-cell E_D/E_I in logMatch).
    const logExD = x.map((xi) => logSumExp(xi.map((v, j) => v + logDel[j])));
    const logEyI = y.map((yi) => logSumExp(yi.map((v, j) => v + logIns[j])));
    const logDelTotal = logExD.reduce((s, v) => s + v, 0);
    const logInsTotal = logEyI.reduce((s, v) => s + v, 0);
    const xOdds: LogProfile = x.map((xi) =>
        Array.from({ length: A }, (_, j) => {
          const blk = Math.floor(j / bs), off = blk * bs, jl = j - off, bm = subLogBlocks[blk];
          const terms: Real[] = [];
          for (let a = 0; a < bs; a++) terms.push(xi[off + a] + bm[a][jl]);
          return logSumExp(terms);
        }));

    // Two rolling rows; each row is (Ly+1) cells of [M,I,D] (state-1 indexed).
    const newRow = (): Real[][] => Array.from({ length: Ly + 1 }, () => [-Infinity, -Infinity, -Infinity]);
    let prev = newRow(); // row i-1 (row -1 is all -Infinity)
    let cur = newRow();  // row i

    for (let i = 0; i <= Lx; i++) {
        for (let j = 0; j <= Ly; j++) { cur[j][0] = -Infinity; cur[j][1] = -Infinity; cur[j][2] = -Infinity; }
        for (let j = 0; j <= Ly; j++) {
            // Match: reads row i-1, column j-1.
            if (i > 0 && j > 0 && envelope.visits(i, j, M)) {
                const logMatch = logSumExp(xOdds[i - 1].map((xv, k) => xv + y[j - 1][k])) - logExD[i - 1] - logEyI[j - 1];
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
    // `internal:true` returns the odds-convention Forward — exactly
    // SmideForwardMatrix's `this.logForward` / `getLogF(Lx,Ly,E)`, WITHOUT the
    // logDelTotal/logInsTotal factors.  Callers that score a path in the same
    // odds convention (e.g. logAlignNodesProb's normalizer) need this.  The
    // default returns the full log Forward, identical to getLogForward().
    return opts?.internal ? logForward : logForward + logDelTotal + logInsTotal;
}


// ============================================================
// Linear-space stochastic Forward sampling — \linearspacetraceback
// (LaTeX §3.5.5).  Exact posterior path samples (same conditional
// distribution as smideTraceback) in O(SMIDE · min(Lx,Ly)) rolling-strip
// memory + O(budget) base-case memory, via Hirschberg-style M/D-cut divide
// and conquer.  The recursion itself only ever cuts by row; the spec's
// "cut the longer axis" is obtained by orienting the longer sequence onto
// the row axis once at the top (transposeSmideHMM), so the row-cut strips
// always roll over the shorter axis — no separate column-strip DP needed.
// ============================================================

const _S = SmideStateIndex.SmideStateS, _M = SmideStateIndex.SmideStateM,
      _I = SmideStateIndex.SmideStateI, _D = SmideStateIndex.SmideStateD,
      _E = SmideStateIndex.SmideStateE;

export interface SmideLinSpaceCtx {
    Lx: Integer; Ly: Integer;
    lt: Real[][];                              // log transition matrix
    env: AlignmentEnvelope;
    lm: (i: Integer, j: Integer) => Real;      // log-match emission of M at (i+1,j+1)
    // On-the-fly emission inputs (for the GPU strips, which compute lm(i,j) =
    // logSumExp_k(xOdds[i][k] + yProf[j][k]) per cell instead of materialising
    // an O(Lx·Ly) log_match table — the genome-scale linear-space path).
    xOdds: Real[][];                           // Lx × A: ancestral profile × substitution matrix (log Σ_κ x[i][κ] e_M(κ,k))
    yProf: Real[][];                           // Ly × A: descendant log profile (= y)
    A: Integer;                                // alphabet size
    // Per-position single-sequence backgrounds; the on-the-fly match emission is
    //   lm(i,j) = logSumExp_k(xOdds[i][k] + yProf[j][k]) - logExD[i] - logEyI[j]
    // (profile-level odds; GPU strips MUST subtract these too).
    logExD: Real[];                            // Lx: log Σ_κ x[i][κ] e_D(κ)
    logEyI: Real[];                            // Ly: log Σ_k  y[j][k] e_I(k)
}

// Precompute shared by all strip/subrect DPs (mirrors SmideForwardMatrix).
export function makeSmideLinSpaceCtx(hmm: SmidePairHMM, x: LogProfile, y: LogProfile, envelope: AlignmentEnvelope): SmideLinSpaceCtx {
    const lt = hmm.getLogTransitionMatrix();
    const A = hmm.getAlphabet().length;
    const logEmit = hmm.getLogEmissionFunction();
    const bs = hmm.getSubBlockSize(); // site-class block (= A for single class)
    const subLogBlocks = hmm.getSubLogBlocks(); // per-block M-emission (no (C·A)² array)
    const logIns: Real[] = [], logDel: Real[] = [];
    for (let a = 0; a < A; a++) {
        logIns.push(logEmit(_I, null, a));
        logDel.push(logEmit(_D, a, null));
    }
    const logExD = x.map((xi) => logSumExp(xi.map((v, b) => v + logDel[b])));
    const logEyI = y.map((yi) => logSumExp(yi.map((v, b) => v + logIns[b])));
    const xOdds = x.map((xi) => Array.from({ length: A }, (_, j) => {
        const blk = Math.floor(j / bs), off = blk * bs, jl = j - off, bm = subLogBlocks[blk];
        const terms: Real[] = [];
        for (let a = 0; a < bs; a++) terms.push(xi[off + a] + bm[a][jl]);
        return logSumExp(terms);
    }));
    const lm = (i: Integer, j: Integer): Real => logSumExp(xOdds[i].map((xv, k) => xv + y[j][k])) - logExD[i] - logEyI[j];
    return { Lx: x.length, Ly: y.length, lt, env: envelope, lm, xOdds, yProf: y, A, logExD, logEyI };
}

// Full forward DP over the subrectangle [i0,i1]×[j0,j1], seeded so the path
// is in state s0 at (i0,j0) (s0 ∈ {S,M,D}; S only at (0,0)).  The seed cell
// carries mass 1 with no re-emission (its emission is counted by the parent
// cut).  Returns F[i-i0][j-j0][state-1].  Used by the base case.
function smideForwardSubrect(c: SmideLinSpaceCtx, i0: Integer, j0: Integer, s0: SmideStateIndex, i1: Integer, j1: Integer): Real[][][] {
    const lt = c.lt;
    const F = Array.from({ length: i1 - i0 + 1 }, () => Array.from({ length: j1 - j0 + 1 }, () => [-Infinity, -Infinity, -Infinity]));
    for (let i = i0; i <= i1; i++) {
        for (let j = j0; j <= j1; j++) {
            const ri = i - i0, rj = j - j0;
            if (i > i0 && j > j0 && c.env.visits(i, j, _M)) {
                const ps = (s0 === _S && i === i0 + 1 && j === j0 + 1) ? lt[_S][_M] : -Infinity;
                F[ri][rj][_M - 1] = logSumExp([ps, F[ri - 1][rj - 1][_M - 1] + lt[_M][_M], F[ri - 1][rj - 1][_I - 1] + lt[_I][_M], F[ri - 1][rj - 1][_D - 1] + lt[_D][_M]]) + c.lm(i - 1, j - 1);
            }
            if (i > i0 && c.env.visits(i, j, _D)) {
                const ps = (s0 === _S && i === i0 + 1 && j === j0) ? lt[_S][_D] : -Infinity;
                F[ri][rj][_D - 1] = logSumExp([ps, F[ri - 1][rj][_M - 1] + lt[_M][_D], F[ri - 1][rj][_I - 1] + lt[_I][_D], F[ri - 1][rj][_D - 1] + lt[_D][_D]]);
            }
            if (j > j0 && c.env.visits(i, j, _I)) {
                const ps = (s0 === _S && i === i0 && j === j0 + 1) ? lt[_S][_I] : -Infinity;
                F[ri][rj][_I - 1] = logSumExp([ps, F[ri][rj - 1][_M - 1] + lt[_M][_I], F[ri][rj - 1][_I - 1] + lt[_I][_I], F[ri][rj - 1][_D - 1] + lt[_D][_I]]);
            }
            if (i === i0 && j === j0 && s0 !== _S) F[ri][rj][s0 - 1] = logSumExp([F[ri][rj][s0 - 1], 0]); // seed mass
        }
    }
    return F;
}

// Forward strip: the same recurrence but rolling two rows, returning only
// row iCut as [j-j0][state-1].  O(SMIDE·(j1-j0+1)) memory.
function smideForwardStripLastRow(c: SmideLinSpaceCtx, i0: Integer, j0: Integer, s0: SmideStateIndex, iCut: Integer, j1: Integer): Real[][] {
    const lt = c.lt, Cn = j1 - j0 + 1;
    const newRow = (): Real[][] => Array.from({ length: Cn }, () => [-Infinity, -Infinity, -Infinity]);
    let prev = newRow(), cur = newRow();
    for (let i = i0; i <= iCut; i++) {
        for (let rj = 0; rj < Cn; rj++) { cur[rj][0] = -Infinity; cur[rj][1] = -Infinity; cur[rj][2] = -Infinity; }
        for (let j = j0; j <= j1; j++) {
            const rj = j - j0;
            if (i > i0 && j > j0 && c.env.visits(i, j, _M)) {
                const ps = (s0 === _S && i === i0 + 1 && j === j0 + 1) ? lt[_S][_M] : -Infinity;
                cur[rj][_M - 1] = logSumExp([ps, prev[rj - 1][_M - 1] + lt[_M][_M], prev[rj - 1][_I - 1] + lt[_I][_M], prev[rj - 1][_D - 1] + lt[_D][_M]]) + c.lm(i - 1, j - 1);
            }
            if (i > i0 && c.env.visits(i, j, _D)) {
                const ps = (s0 === _S && i === i0 + 1 && j === j0) ? lt[_S][_D] : -Infinity;
                cur[rj][_D - 1] = logSumExp([ps, prev[rj][_M - 1] + lt[_M][_D], prev[rj][_I - 1] + lt[_I][_D], prev[rj][_D - 1] + lt[_D][_D]]);
            }
            if (j > j0 && c.env.visits(i, j, _I)) {
                const ps = (s0 === _S && i === i0 && j === j0 + 1) ? lt[_S][_I] : -Infinity;
                cur[rj][_I - 1] = logSumExp([ps, cur[rj - 1][_M - 1] + lt[_M][_I], cur[rj - 1][_I - 1] + lt[_I][_I], cur[rj - 1][_D - 1] + lt[_D][_I]]);
            }
            if (i === i0 && j === j0 && s0 !== _S) cur[rj][s0 - 1] = logSumExp([cur[rj][s0 - 1], 0]);
        }
        const t = prev; prev = cur; cur = t;
    }
    return prev; // row iCut
}

// Reverse strip: backward mass over [iCut,i1]×[j0,j1], seeded so the path
// ends at state s1 at (i1,j1) (s1 ∈ {M,D,E}; E only at (Lx,Ly)).  Rolling two
// rows; returns row iCut as [j-j0][state-1].
function smideReverseStripLastRow(c: SmideLinSpaceCtx, iCut: Integer, j0: Integer, i1: Integer, j1: Integer, s1: SmideStateIndex): Real[][] {
    const lt = c.lt, Cn = j1 - j0 + 1;
    const newRow = (): Real[][] => Array.from({ length: Cn }, () => [-Infinity, -Infinity, -Infinity]);
    let next = newRow(), cur = newRow();
    const calc = (i: Integer, j: Integer, s: SmideStateIndex, curR: Real[][], nextR: Real[][]): Real => {
        const rj = j - j0, terms: Real[] = [];
        if (i === i1 && j === j1 && s === s1) terms.push(0);
        if (s1 === _E && i === c.Lx && j === c.Ly) terms.push(lt[s][_E]);
        if (i < i1 && j < j1 && c.env.visits(i + 1, j + 1, _M)) terms.push(lt[s][_M] + c.lm(i, j) + nextR[rj + 1][_M - 1]);
        if (j < j1 && c.env.visits(i, j + 1, _I)) terms.push(lt[s][_I] + curR[rj + 1][_I - 1]);
        if (i < i1 && c.env.visits(i + 1, j, _D)) terms.push(lt[s][_D] + nextR[rj][_D - 1]);
        return logSumExp(terms);
    };
    for (let i = i1; i >= iCut; i--) {
        for (let rj = 0; rj < Cn; rj++) { cur[rj][0] = -Infinity; cur[rj][1] = -Infinity; cur[rj][2] = -Infinity; }
        for (let j = j1; j >= j0; j--) {
            const rj = j - j0;
            cur[rj][_M - 1] = calc(i, j, _M, cur, next);
            cur[rj][_I - 1] = calc(i, j, _I, cur, next);
            cur[rj][_D - 1] = calc(i, j, _D, cur, next);
        }
        const t = next; next = cur; cur = t;
    }
    return next; // row iCut
}

// Base case: full subrect Forward + stochastic backward sampling from
// s1@(i1,j1) to s0@(i0,j0).  Returns the states s0…(excluding s1) and the
// log sampling probability.
function smideBaseSubrectTraceback(c: SmideLinSpaceCtx, i0: Integer, j0: Integer, s0: SmideStateIndex, i1: Integer, j1: Integer, s1: SmideStateIndex, rng: RandomNumberGenerator): { states: SmideStateIndex[], logProb: Real } {
    const F = smideForwardSubrect(c, i0, j0, s0, i1, j1);
    const states: SmideStateIndex[] = [];
    let i = i1, j = j1, k: SmideStateIndex = s1; states.push(k);
    let logProb = 0;
    while (!(i === i0 && j === j0 && k === s0)) {
        const prevs: [SmideStateIndex, number, number][] =
            k === _M ? [[_M, -1, -1], [_I, -1, -1], [_D, -1, -1], [_S, -1, -1]] :
            k === _I ? [[_M, 0, -1], [_I, 0, -1], [_D, 0, -1], [_S, 0, -1]] :
            k === _D ? [[_M, -1, 0], [_I, -1, 0], [_D, -1, 0], [_S, -1, 0]] :
            k === _E ? [[_M, 0, 0], [_I, 0, 0], [_D, 0, 0], [_S, 0, 0]] : [];
        const cands: { p: SmideStateIndex, ni: number, nj: number, lp: Real }[] = [];
        for (const [p, di, dj] of prevs) {
            const ni = i + di, nj = j + dj;
            if (ni < i0 || nj < j0) continue;
            let lf: Real;
            if (p === _S) { if (!(ni === i0 && nj === j0 && s0 === _S)) continue; lf = 0; }
            else lf = F[ni - i0][nj - j0][p - 1];
            const ltpk = c.lt[p][k];
            if (lf > -Infinity && ltpk > -Infinity) cands.push({ p, ni, nj, lp: lf + ltpk });
        }
        if (cands.length === 0) throw new NoTracebackPathError();
        const lz = logSumExp(cands.map((x) => x.lp));
        const r = rng(); let acc = 0; let chosen = cands[0];
        for (const cd of cands) { acc += Util.exp(cd.lp - lz); if (r <= acc) { chosen = cd; break; } }
        logProb += chosen.lp - lz;
        i = chosen.ni; j = chosen.nj; k = chosen.p; states.push(k);
    }
    states.reverse();   // s0 … s1
    states.pop();       // drop s1 (the recursion is inclusive of s0, exclusive of s1)
    return { states, logProb };
}

// Recursion over a subproblem ((i0,j0,s0),(i1,j1,s1)).  Returns the states
// s0…(excluding s1) and the accumulated log sampling probability.
function smideLinSpaceTracebackRec(c: SmideLinSpaceCtx, i0: Integer, j0: Integer, s0: SmideStateIndex, i1: Integer, j1: Integer, s1: SmideStateIndex, budget: Real, rng: RandomNumberGenerator): { states: SmideStateIndex[], logProb: Real } {
    const cells = (i1 - i0 + 1) * (j1 - j0 + 1);
    if (cells <= budget || i1 - i0 <= 1) {
        return smideBaseSubrectTraceback(c, i0, j0, s0, i1, j1, s1, rng);
    }
    const cut = Math.floor((i0 + i1) / 2);
    const Fr = smideForwardStripLastRow(c, i0, j0, s0, cut, j1);
    const Rr = smideReverseStripLastRow(c, cut, j0, i1, j1, s1);
    // Sample the first-entry cut cell (cut, j, s∈{M,D}) ∝ F·R.
    const opts: { j: number, s: SmideStateIndex, lp: Real }[] = [];
    for (let j = j0; j <= j1; j++) {
        const rj = j - j0;
        for (const s of [_M, _D] as SmideStateIndex[]) {
            const lf = Fr[rj][s - 1], lr = Rr[rj][s - 1];
            if (lf > -Infinity && lr > -Infinity && c.env.visits(cut, j, s)) opts.push({ j, s, lp: lf + lr });
        }
    }
    if (opts.length === 0) throw new NoTracebackPathError();
    const lz = logSumExp(opts.map((o) => o.lp));
    const r = rng(); let acc = 0; let chosen = opts[0];
    for (const o of opts) { acc += Util.exp(o.lp - lz); if (r <= acc) { chosen = o; break; } }
    const upper = smideLinSpaceTracebackRec(c, i0, j0, s0, cut, chosen.j, chosen.s, budget, rng);
    const lower = smideLinSpaceTracebackRec(c, cut, chosen.j, chosen.s, i1, j1, s1, budget, rng);
    return { states: upper.states.concat(lower.states), logProb: (chosen.lp - lz) + upper.logProb + lower.logProb };
}

/**
 * Transpose a SMIDE HMM: swap the Insert/Delete lanes so that running the
 * Forward DP on the swapped pair `(y, x)` under `transposeSmideHMM(hmm)` is
 * equivalent to running it on `(x, y)` under `hmm`, up to the I↔D relabelling
 * of {@link TransposeSmideStatePath}.  Because SMIDE's I and D lanes are
 * asymmetric (insertion rate λ vs deletion rate μ), this is a genuine model
 * transform — not merely a relabelling of the sequence pair:
 *   - transitions  `tᵀ[a][b] = t[π(a)][π(b)]`, π swapping I↔D (S/M/E fixed);
 *   - substitution `subᵀ[a][b] = sub[b][a]` (matrix transpose);
 *   - emissions    `insᵀ = del`, `delᵀ = ins`.
 * {@link smideForwardTracebackLinearSpace} uses it to orient the longer
 * sequence onto the row axis, so the row-cut strips roll over the shorter
 * axis — the spec's longer-axis cut, giving O(SMIDE·min(Lx,Ly)) memory with
 * no separate column-strip DP.
 */
export function transposeSmideHMM(hmm: SmidePairHMM): SmidePairHMM {
    const swap = (s: SmideStateIndex): SmideStateIndex => (s === _I ? _D : (s === _D ? _I : s));
    const t = new SmidePairHMM(hmm.getAlphabet());
    t.setSubBlockSize(hmm.getSubBlockSize());
    const lt = hmm.getLogTransitionMatrix();
    const n = hmm.getNumStates();
    for (let a = 0; a < n; a++)
        for (let b = 0; b < n; b++)
            t.setLogTransitionMatrixEntry(a, b, lt[swap(a)][swap(b)]);
    // Transpose the M-emission PER BLOCK (subᵀ[a][b]=sub[b][a] within each class)
    // — no (C·A)² array.  The substitution is block-diagonal, so transposing
    // each diagonal block is the full transpose.
    t.setLogSubstitutionBlocks(
        hmm.getSubLogBlocks().map((blk) => blk.map((_row, a) => blk.map((row) => row[a]))),
    );
    t.setLogInsertionProbabilities(hmm.getLogDeletionProbabilities());
    t.setLogDeletionProbabilities(hmm.getLogInsertionProbabilities());
    return t;
}

// Transpose an envelope to match transposeSmideHMM: visitsᵀ(i,j,s) =
// visits(j,i,π(s)) with π swapping I↔D.  The strip/subrect DPs touch the
// envelope only through `.visits`, so this thin wrapper suffices.
function transposeSmideEnvelope(env: AlignmentEnvelope): AlignmentEnvelope {
    const swap = (s: StateIndex): StateIndex => (s === _I ? _D : (s === _D ? _I : s));
    return { visits: (i: SeqPos, j: SeqPos, s: StateIndex) => env.visits(j, i, swap(s)) };
}

/**
 * Linear-space stochastic Forward traceback — `\linearspacetraceback`
 * (LaTeX §3.5.5).  Samples a state path from the same conditional posterior
 * as {@link smideTraceback}, but in O(SMIDE · min(Lx,Ly)) rolling-strip
 * memory plus O(`memoryBudget`) for the base case, instead of the full
 * O(SMIDE · Lx · Ly) Forward matrix.
 *
 * `memoryBudget` is a cell count: subrectangles with ≤ that many envelope
 * cells fall back to a one-shot constrained traceback; larger ones are
 * halved (M/D cut) and recursed.  At `Infinity` it degenerates to a single
 * base case over the whole rectangle.  Returns the path (S … E) and its log
 * sampling probability, matching `smideTraceback`'s contract.
 *
 * The recursion only ever cuts by row, so its strips roll over the column
 * (Ly) extent.  To realise the spec's longer-axis cut — and hence the
 * min(Lx,Ly) memory bound — we orient the longer sequence onto the row axis
 * once here: when Ly > Lx we transpose the HMM (see {@link transposeSmideHMM}),
 * swap the sequence profiles and envelope, sample on `(y, x)`, and map the
 * path back with {@link TransposeSmideStatePath}.  The sampling distribution
 * and logProb are invariant under this transpose (the model transform exactly
 * relabels I↔D and i↔j), so no separate column-strip DP is needed.
 */
export function smideForwardTracebackLinearSpace(
    hmm: SmidePairHMM, x: LogProfile, y: LogProfile, envelope: AlignmentEnvelope,
    rng: RandomNumberGenerator, memoryBudget: Real = Infinity,
): { path: StatePath, logProb: Real } {
    if (y.length > x.length) {
        // Orient longer-on-rows: recurse on the transposed problem (its y is
        // the old x, so the guard is false on re-entry — terminates at once).
        const r = smideForwardTracebackLinearSpace(
            transposeSmideHMM(hmm), y, x, transposeSmideEnvelope(envelope), rng, memoryBudget,
        );
        return { path: TransposeSmideStatePath(r.path as SmideStatePath) as StatePath, logProb: r.logProb };
    }
    const c = makeSmideLinSpaceCtx(hmm, x, y, envelope);
    const res = smideLinSpaceTracebackRec(c, 0, 0, _S, c.Lx, c.Ly, _E, memoryBudget, rng);
    return { path: res.states.concat([_E]) as StatePath, logProb: res.logProb };
}


// ============================================================
// Shared SAMPLE-OR-SCORE linear-space traceback (detailed-balance grade)
// ============================================================
//
// The functions above SAMPLE a path and report its logProb.  To use a
// linear-space traceback as an MCMC *proposal*, the Metropolis-Hastings ratio
// also needs the proposal density of the REVERSE move — i.e. the probability
// that the SAME sampler, run on the other history, would produce the current
// alignment.  Detailed balance is exact iff the density plugged into the ratio
// equals the true law of the mechanism that drew the sample.  That is NOT a
// statement about float precision: it requires the reverse density to be the
// SAME computation (same cut schedule, same strips, same arithmetic) as the
// sampler — only the per-cut "choose" step differs (draw vs. force-to-path).
//
// `linSpaceSampleOrScore` is that one computation.  In `sample` mode it draws
// each cut/base choice with the RNG; in `score` mode it forces each choice to
// the supplied path and accumulates the identical log-prob terms.  Because the
// strip/forward tableaux depend only on the (fixed) sequences + model — never
// on the current alignment — scoring the reverse path reads the same tableau
// the forward sample read, so the two densities are mutually consistent to the
// last bit (given a deterministic provider).  This is what makes an f32/GPU
// linear-space proposal detailed-balance-exact: pair the f32 sampler with an
// f32 score from the SAME {@link LinSpaceStripProvider}; do NOT mix it with the
// whole-matrix density (a different decomposition — equal only in exact
// arithmetic, ~1e-3 apart in f32 over long sequences).
//
// The recursion is async so a GPU provider can await readbacks; the CPU
// provider resolves synchronously.  Both the sampler and the scorer here are
// independent of the sync `smideForwardTracebackLinearSpace` above (which
// remains the fast path for the f64 in-process budget traceback); this block
// is the DB-grade machinery shared by the WebGPU dispatcher.

/**
 * The three DP primitives the linear-space recursion needs, abstracted so the
 * identical control flow runs on CPU (f64) or GPU (f32).  Rows are
 * `(j - j0)`-indexed: `row[rj] = [M, I, D]` in the odds-ratio convention,
 * matching {@link smideForwardStripLastRow} / {@link smideReverseStripLastRow};
 * `baseForward` returns `F[i-i0][j-j0][state-1]` like {@link smideForwardSubrect}.
 */
export interface LinSpaceStripProvider {
    forwardRow(i0: Integer, j0: Integer, s0: SmideStateIndex, iCut: Integer, j1: Integer): Promise<Real[][]>;
    reverseRow(iCut: Integer, j0: Integer, i1: Integer, j1: Integer, s1: SmideStateIndex): Promise<Real[][]>;
    baseForward(i0: Integer, j0: Integer, s0: SmideStateIndex, i1: Integer, j1: Integer): Promise<Real[][][]>;
}

/** CPU (f64) provider: thin async wrappers over the in-process strip/subrect DPs. */
export function makeCpuStripProvider(c: SmideLinSpaceCtx): LinSpaceStripProvider {
    return {
        forwardRow: (i0, j0, s0, iCut, j1) => Promise.resolve(smideForwardStripLastRow(c, i0, j0, s0, iCut, j1)),
        reverseRow: (iCut, j0, i1, j1, s1) => Promise.resolve(smideReverseStripLastRow(c, iCut, j0, i1, j1, s1)),
        baseForward: (i0, j0, s0, i1, j1) => Promise.resolve(smideForwardSubrect(c, i0, j0, s0, i1, j1)),
    };
}

/** A path element annotated with its DP coordinates (for score mode). */
interface LinSpaceAnn { s: SmideStateIndex; i: Integer; j: Integer; }

type LinSpaceMode =
    | { kind: 'sample'; rng: ForkedRng }
    | { kind: 'score'; slice: LinSpaceAnn[] };   // (i0,j0,s0) … (i1,j1,s1) inclusive

/**
 * Annotate a full state path `S … E` with its `(i, j)` DP coordinates, starting
 * at the origin.  The result is the top-level `score`-mode slice: element 0 is
 * `S@(0,0)`, the last is `E@(Lx,Ly)`.
 */
function annotateLinSpacePath(path: SmideStatePath): LinSpaceAnn[] {
    const ann: LinSpaceAnn[] = [];
    let i = 0, j = 0;
    for (let k = 0; k < path.length; k++) {
        const s = path[k];
        if (k > 0) { if (s === _M) { i++; j++; } else if (s === _I) { j++; } else if (s === _D) { i++; } }
        ann.push({ s, i, j });
    }
    return ann;
}

// Base case: full subrect Forward, then a backward walk that either samples
// each predecessor (sample mode) or forces it to the slice (score mode).  The
// per-step log-prob arithmetic is identical to {@link smideBaseSubrectTraceback};
// score mode returns logProb = −∞ for a path the sampler cannot produce.
async function linSpaceBaseGeneric(
    c: SmideLinSpaceCtx, provider: LinSpaceStripProvider,
    i0: Integer, j0: Integer, s0: SmideStateIndex, i1: Integer, j1: Integer, s1: SmideStateIndex,
    mode: LinSpaceMode,
): Promise<{ states: SmideStateIndex[], logProb: Real }> {
    const F = await provider.baseForward(i0, j0, s0, i1, j1);
    const states: SmideStateIndex[] = [];
    let i = i1, j = j1, k: SmideStateIndex = s1; states.push(k);
    let logProb = 0;
    let t = mode.kind === 'score' ? mode.slice.length - 1 : -1;  // slice cursor at (i1,j1,s1)
    while (!(i === i0 && j === j0 && k === s0)) {
        const prevs: [SmideStateIndex, number, number][] =
            k === _M ? [[_M, -1, -1], [_I, -1, -1], [_D, -1, -1], [_S, -1, -1]] :
            k === _I ? [[_M, 0, -1], [_I, 0, -1], [_D, 0, -1], [_S, 0, -1]] :
            k === _D ? [[_M, -1, 0], [_I, -1, 0], [_D, -1, 0], [_S, -1, 0]] :
            k === _E ? [[_M, 0, 0], [_I, 0, 0], [_D, 0, 0], [_S, 0, 0]] : [];
        const cands: { p: SmideStateIndex, ni: number, nj: number, lp: Real }[] = [];
        for (const [p, di, dj] of prevs) {
            const ni = i + di, nj = j + dj;
            if (ni < i0 || nj < j0) continue;
            let lf: Real;
            if (p === _S) { if (!(ni === i0 && nj === j0 && s0 === _S)) continue; lf = 0; }
            else lf = F[ni - i0][nj - j0][p - 1];
            const ltpk = c.lt[p][k];
            if (lf > -Infinity && ltpk > -Infinity) cands.push({ p, ni, nj, lp: lf + ltpk });
        }
        if (cands.length === 0) {
            if (mode.kind === 'score') return { states: [], logProb: -Infinity };
            throw new NoTracebackPathError();
        }
        const lz = logSumExp(cands.map((x) => x.lp));
        let chosen: { p: SmideStateIndex, ni: number, nj: number, lp: Real };
        if (mode.kind === 'sample') {
            const r = mode.rng(); let acc = 0; chosen = cands[0];
            for (const cd of cands) { acc += Util.exp(cd.lp - lz); if (r <= acc) { chosen = cd; break; } }
        } else {
            const pred = mode.slice[t - 1];
            const found = cands.find((cd) => cd.p === pred.s && cd.ni === pred.i && cd.nj === pred.j);
            if (!found) return { states: [], logProb: -Infinity };
            chosen = found; t -= 1;
        }
        logProb += chosen.lp - lz;
        i = chosen.ni; j = chosen.nj; k = chosen.p; states.push(k);
    }
    states.reverse();   // s0 … s1
    states.pop();       // drop s1 (inclusive of s0, exclusive of s1)
    return { states, logProb };
}

/**
 * Generic linear-space stochastic traceback over the subproblem
 * `((i0,j0,s0) → (i1,j1,s1))`, driven by a {@link LinSpaceStripProvider}.  In
 * `sample` mode it draws a path; in `score` mode it computes the log sampling
 * probability of the supplied path (−∞ if unreachable).  Both modes share the
 * cut schedule and arithmetic exactly — the detailed-balance guarantee.
 */
export async function linSpaceSampleOrScore(
    c: SmideLinSpaceCtx, provider: LinSpaceStripProvider,
    i0: Integer, j0: Integer, s0: SmideStateIndex, i1: Integer, j1: Integer, s1: SmideStateIndex,
    budget: Real, mode: LinSpaceMode,
): Promise<{ states: SmideStateIndex[], logProb: Real }> {
    const cells = (i1 - i0 + 1) * (j1 - j0 + 1);
    if (cells <= budget || i1 - i0 <= 1) {
        return linSpaceBaseGeneric(c, provider, i0, j0, s0, i1, j1, s1, mode);
    }
    const cut = Math.floor((i0 + i1) / 2);
    const Fr = await provider.forwardRow(i0, j0, s0, cut, j1);
    const Rr = await provider.reverseRow(cut, j0, i1, j1, s1);
    const opts: { j: number, s: SmideStateIndex, lp: Real }[] = [];
    for (let j = j0; j <= j1; j++) {
        const rj = j - j0;
        for (const s of [_M, _D] as SmideStateIndex[]) {
            const lf = Fr[rj][s - 1], lr = Rr[rj][s - 1];
            if (lf > -Infinity && lr > -Infinity && c.env.visits(cut, j, s)) opts.push({ j, s, lp: lf + lr });
        }
    }
    if (opts.length === 0) {
        if (mode.kind === 'score') return { states: [], logProb: -Infinity };
        throw new NoTracebackPathError();
    }
    const lz = logSumExp(opts.map((o) => o.lp));
    let chosen: { j: number, s: SmideStateIndex, lp: Real };
    let upperMode: LinSpaceMode, lowerMode: LinSpaceMode;
    if (mode.kind === 'sample') {
        const r = mode.rng(); let acc = 0; chosen = opts[0];
        for (const o of opts) { acc += Util.exp(o.lp - lz); if (r <= acc) { chosen = o; break; } }
        upperMode = mode; lowerMode = mode;   // same RNG stream, like the sync recursion
    } else {
        // The cut cell is the first slice element at row `cut` (entered via M/D).
        let idx = -1;
        for (let t = 0; t < mode.slice.length; t++) {
            const a = mode.slice[t];
            if (a.i === cut && (a.s === _M || a.s === _D)) { idx = t; break; }
        }
        if (idx < 0) return { states: [], logProb: -Infinity };
        const cell = mode.slice[idx];
        const found = opts.find((o) => o.j === cell.j && o.s === cell.s);
        if (!found) return { states: [], logProb: -Infinity };
        chosen = found;
        upperMode = { kind: 'score', slice: mode.slice.slice(0, idx + 1) };
        lowerMode = { kind: 'score', slice: mode.slice.slice(idx) };
    }
    const upper = await linSpaceSampleOrScore(c, provider, i0, j0, s0, cut, chosen.j, chosen.s, budget, upperMode);
    if (upper.logProb === -Infinity) return { states: [], logProb: -Infinity };
    const lower = await linSpaceSampleOrScore(c, provider, cut, chosen.j, chosen.s, i1, j1, s1, budget, lowerMode);
    if (lower.logProb === -Infinity) return { states: [], logProb: -Infinity };
    return { states: upper.states.concat(lower.states), logProb: (chosen.lp - lz) + upper.logProb + lower.logProb };
}

/**
 * Sample a path via {@link linSpaceSampleOrScore} with a caller-supplied
 * provider (CPU by default), orienting the longer sequence onto the row axis
 * exactly as {@link smideForwardTracebackLinearSpace} does.  Async twin of that
 * function; used by the WebGPU dispatcher (GPU provider) and by tests.
 */
export async function smideForwardTracebackLinearSpaceWithProvider(
    hmm: SmidePairHMM, x: LogProfile, y: LogProfile, envelope: AlignmentEnvelope,
    rng: ForkedRng, memoryBudget: Real,
    makeProvider?: (c: SmideLinSpaceCtx) => LinSpaceStripProvider | Promise<LinSpaceStripProvider>,
): Promise<{ path: StatePath, logProb: Real }> {
    if (y.length > x.length) {
        const r = await smideForwardTracebackLinearSpaceWithProvider(
            transposeSmideHMM(hmm), y, x, transposeSmideEnvelope(envelope), rng, memoryBudget, makeProvider,
        );
        return { path: TransposeSmideStatePath(r.path as SmideStatePath) as StatePath, logProb: r.logProb };
    }
    const c = makeSmideLinSpaceCtx(hmm, x, y, envelope);
    const provider = await (makeProvider ?? makeCpuStripProvider)(c);
    const res = await linSpaceSampleOrScore(c, provider, 0, 0, _S, c.Lx, c.Ly, _E, memoryBudget, { kind: 'sample', rng });
    return { path: res.states.concat([_E]) as StatePath, logProb: res.logProb };
}

/**
 * Score (compute the log sampling probability of) a given path under the
 * linear-space sampler — the reverse-density companion of
 * {@link smideForwardTracebackLinearSpaceWithProvider}.  Returns −∞ if the
 * sampler cannot produce `path`.  Uses the SAME provider/decomposition as the
 * sampler, so `score(sampled path) === sampled logProb` to the last bit (with a
 * deterministic provider) — the detailed-balance guarantee for an MCMC
 * proposal.  Orients the longer axis onto rows like the sampler (transposing
 * the path too).
 */
export async function smideLinearSpaceScoreWithProvider(
    hmm: SmidePairHMM, x: LogProfile, y: LogProfile, envelope: AlignmentEnvelope,
    path: SmideStatePath, memoryBudget: Real,
    makeProvider?: (c: SmideLinSpaceCtx) => LinSpaceStripProvider | Promise<LinSpaceStripProvider>,
): Promise<Real> {
    if (y.length > x.length) {
        return smideLinearSpaceScoreWithProvider(
            transposeSmideHMM(hmm), y, x, transposeSmideEnvelope(envelope),
            TransposeSmideStatePath(path), memoryBudget, makeProvider,
        );
    }
    const c = makeSmideLinSpaceCtx(hmm, x, y, envelope);
    const provider = await (makeProvider ?? makeCpuStripProvider)(c);
    const slice = annotateLinSpacePath(path);
    const res = await linSpaceSampleOrScore(c, provider, 0, 0, _S, c.Lx, c.Ly, _E, memoryBudget, { kind: 'score', slice });
    return res.logProb;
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