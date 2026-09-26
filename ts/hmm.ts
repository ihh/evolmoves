import { Integer, Real, RandomNumberGenerator, Util } from './mathutil'
import { Alphabet, SymIndex, SeqPos, SeqLen } from './sequence';
import { hypergeom2F1, logHypergeom2F1, logSumExp, safeLogSub } from './mathutil';
import { PairwiseAlignment } from './pairalign';
import { LogProfile } from './felsenstein';
export type { LogProfile } from './felsenstein';

/**
 * Enumeration for Pair HMM state types.
 * 
 * These types classify the different kinds of states in a pairwise HMM
 * used for sequence alignment and evolutionary modeling.
 */
export const enum PairHMMStateType {
  StateTypeS = 0, // Start state
  StateTypeM = 1, // Match state
  StateTypeI = 2, // Insert state
  StateTypeD = 3, // Delete state
  StateTypeN = 4, // Null state
  StateTypeE = 5, // End state
}

/**
 * Type for a state index in a Pair HMM.
 * States are indexed by integers starting from 0.
 */
export type StateIndex = Integer;

/**
 * Type for a state type function.
 * Maps a state index to its corresponding state type (PairHMMStateType).
 */
export type StateTypeFunction = (state: StateIndex) => PairHMMStateType;

/**
 * Type for a state transition probability matrix.
 * Entry [i][j] represents the probability of transitioning from state i to state j.
 */
export type StateTransitionMatrix = Real[][];

/**
 * Type for an emission function in a Pair HMM.
 * Maps a state index and two symbols (or null for gaps) to an emission probability.
 * Used to compute the probability of observing specific symbol pairs in different states.
 */
export type EmissionFunction = (
  state: StateIndex,
  ancestorSymbol: SymIndex | null,
  descendantSymbol: SymIndex | null
) => Real;

/** 
 * Interface for Pair HMM implementations.
 * 
 * A Pair HMM models the evolutionary relationship between two sequences,
 * incorporating both substitutions and indels (insertions/deletions).
 * This interface provides access to the essential components: states, alphabet,
 * transition probabilities, emission probabilities, and state classifications.
 */
export interface PairHMM {
  getNumStates(): Integer;
  getAlphabet(): Alphabet;
  /** Log-space transition matrix.  Entries are log-probabilities;
   *  `-Infinity` for structurally zero transitions. */
  getLogTransitionMatrix(): StateTransitionMatrix;
  /** Log-space emission function.  Returns log P(emit | state, ancestor, descendant). */
  getLogEmissionFunction(): EmissionFunction;
  getStateTypeFunction(): StateTypeFunction;
};

/**
 * Finds a state of a specific type in a Pair HMM.
 * 
 * This helper function searches through all states to find one matching
 * the specified type. It ensures that exactly one state of the given type exists.
 * 
 * @param hmm The Pair HMM to search
 * @param type The state type to find
 * @returns The state index of the matching state
 * @throws Error if no state or multiple states of the specified type are found
 */
export function findStateByType(hmm: PairHMM, type: PairHMMStateType): StateIndex {
    const numStates = hmm.getNumStates();
    const stateTypeFn = hmm.getStateTypeFunction();
    const statesOfType = Array.from({ length: numStates }, (_, i) => i).filter(i => stateTypeFn(i) === type);
    if (statesOfType.length == 0)
        throw new Error(`No state of type ${type} found in the Pair HMM`);
    // For HMMs with multiple states of the same type (e.g., the 6-state
    // TKF92 conditional pair HMM has both J and I as StateTypeI), this
    // returns the lowest-index match.  Callers that need predicate
    // semantics ("is state X of type T?") should use `isStateOfType`.
    return statesOfType[0];
}

/**
 * Predicate: is the given state of the specified type?
 *
 * Use this in place of `state === findStateByType(hmm, type)` when the HMM
 * may have multiple states of the same type (e.g., the 6-state TKF92
 * conditional pair HMM has both `J` and `I` as `StateTypeI`).
 */
export function isStateOfType(hmm: PairHMM, state: StateIndex, type: PairHMMStateType): boolean {
    return hmm.getStateTypeFunction()(state) === type;
}

/**
 * Returns the start state of a Pair HMM.
 * 
 * @param hmm The Pair HMM
 * @returns The state index of the start state
 */
export function getStartState(hmm: PairHMM): StateIndex {
    return findStateByType(hmm, PairHMMStateType.StateTypeS);
}

/**
 * Returns the end state of a Pair HMM.
 * 
 * @param hmm The Pair HMM
 * @returns The state index of the end state
 */
export function getEndState(hmm: PairHMM): StateIndex {
    return findStateByType(hmm, PairHMMStateType.StateTypeE);
}

/**
 * Returns the match state of a Pair HMM.
 * 
 * @param hmm The Pair HMM
 * @returns The state index of the match state
 */
export function getMatchState(hmm: PairHMM): StateIndex {
    return findStateByType(hmm, PairHMMStateType.StateTypeM);
}

/**
 * Returns the insert state of a Pair HMM.
 * 
 * @param hmm The Pair HMM
 * @returns The state index of the insert state
 */
export function getInsertState(hmm: PairHMM): StateIndex {
    return findStateByType(hmm, PairHMMStateType.StateTypeI);
}

/**
 * Returns the delete state of a Pair HMM.
 * 
 * @param hmm The Pair HMM
 * @returns The state index of the delete state
 */
export function getDeleteState(hmm: PairHMM): StateIndex {
    return findStateByType(hmm, PairHMMStateType.StateTypeD);
}

/**
 * Calculates the sum of probabilities of all paths from state X to state Y 
 * via a specified number of deletions and insertions.
 * 
 * This function implements the "gap probability" calculation described in the
 * phylogenetic alignment literature. It uses hypergeometric functions to
 * efficiently sum over all possible orderings of indel events.
 * 
 * @param hmm The Pair HMM instance
 * @param X Start state index
 * @param Y End state index
 * @param I Insert state index
 * @param D Delete state index
 * @param i Total number of deletions in the path
 * @param j Total number of insertions in the path
 * @returns The sum of probabilities over all valid paths
 */
export function GapProb(
    hmm: PairHMM,
    X: StateIndex,
    Y: StateIndex,
    I: StateIndex,
    D: StateIndex,
    i: Integer,
    j: Integer
): Real {
  const logT = hmm.getLogTransitionMatrix();
  const a = Util.exp(logT[X][Y]);
  const b = Util.exp(logT[X][I]);
  const c = Util.exp(logT[X][D]);
  const f = Util.exp(logT[I][Y]);
  const g = Util.exp(logT[I][I]);
  const h = Util.exp(logT[I][D]);
  const p = Util.exp(logT[D][Y]);
  const q = Util.exp(logT[D][I]);
  const r = Util.exp(logT[D][D]);
  const gr = g*r;
  const z = gr > 0 ? h*q/(gr) : 0;   // self-loops g=t_II/r=t_DD underflow to 0 at extreme branch lengths → 0/0; z=0 ⇒ 2F1(·,0)=1 (no I/D interleaving), the correct limit
  if (i === 0) {
    return j === 0 ? a : b*Util.pow(g,j-1)*f;
  } else if (j === 0)
    return c*Util.pow(r,i-1)*p;
  return Util.pow(g,j-1) * Util.pow(r,i-1) *
              ((j > 1 ? hypergeom2F1(1-i,2-j,2,z)*(j-1)*z*b*r*f : 0)
             + hypergeom2F1(1-i,1-j,1,z)*(b*h*p + c*q*f)
             + (i > 1 ? hypergeom2F1(2-i,1-j,2,z)*(i-1)*z*c*g*p : 0));
}

/**
 * Calculates the log of the sum of probabilities of all paths from state X to state Y 
 * via a specified number of deletions and insertions.
 * 
 * This is the log-space version of GapProb, which is numerically more stable
 * for small probabilities. It uses log-space arithmetic throughout.
 * 
 * @param hmm The Pair HMM instance
 * @param X Start state index
 * @param Y End state index
 * @param I Insert state index
 * @param D Delete state index
 * @param i Total number of deletions in the path
 * @param j Total number of insertions in the path
 * @returns The log of the sum of probabilities over all valid paths
 */
export function logGapProb (
  hmm: PairHMM,
  X: StateIndex,
  Y: StateIndex,
  I: StateIndex,
  D: StateIndex,
  i: Integer,
  j: Integer
) : Real {
  // Guard: gap counts must be finite, non-negative integers.  A NaN/undefined
  // here — e.g. from a History.seqLen entry that is missing for a tree node, so
  // `lenY - (prevY + 1)` evaluates to `undefined - k = NaN` in logPairAlignGapProb
  // — would otherwise propagate into the 2F1 hypergeometric below and surface as
  // a cryptic "a and b must be non-positive integers" deep in mathutil.  Throw a
  // clear error here, well before the hypergeometric, naming the offending counts.
  // (A legitimate zero-length sequence yields i===0 or j===0, handled exactly
  // below, so this guard never fires for empty sequences — only for corruption.)
  if (!Number.isInteger(i) || !Number.isInteger(j) || i < 0 || j < 0) {
    throw new Error(
      `logGapProb: gap counts must be non-negative integers, got i=${i}, j=${j}. ` +
      `This usually means a sequence length was undefined or NaN (a History.seqLen ` +
      `entry is missing for a tree node referenced by a pairwise alignment).`);
  }
  const logT = hmm.getLogTransitionMatrix();
  const a = Util.exp(logT[X][Y]);
  const b = Util.exp(logT[X][I]);
  const c = Util.exp(logT[X][D]);
  const f = Util.exp(logT[I][Y]);
  const g = Util.exp(logT[I][I]);
  const h = Util.exp(logT[I][D]);
  const p = Util.exp(logT[D][Y]);
  const q = Util.exp(logT[D][I]);
  const r = Util.exp(logT[D][D]);
  const gr = g*r;
  const z = gr > 0 ? h*q/(gr) : 0;   // self-loops g=t_II/r=t_DD underflow to 0 at extreme branch lengths → 0/0; z=0 ⇒ 2F1(·,0)=1 (no I/D interleaving), the correct limit
  // Underflow guard (issue #48).  The prefactors below are products of transition
  // probabilities formed in LINEAR space; at extreme branch lengths such a product
  // can underflow to 0 (log → −∞) although every factor has a finite log.  The gap
  // probability then reads −∞ while a single path through the same gap is finite —
  // impossible, since the gap sum dominates each of its paths — and the caller's
  // H-R becomes finite − (−∞) = +∞, then NaN.  So each product is logged directly
  // only while it is a normal float (bit-identical to the previous code on every
  // non-degenerate input); otherwise it is assembled as a sum of its factors' logs,
  // read from the log-transition matrix itself wherever the linear value underflowed.
  const lT = (u: StateIndex, v: StateIndex, lin: Real): Real => lin > 0 ? Util.log(lin) : logT[u][v];
  const la = lT(X, Y, a), lb = lT(X, I, b), lc = lT(X, D, c);
  const lf = lT(I, Y, f), lg = lT(I, I, g), lh = lT(I, D, h);
  const lp = lT(D, Y, p), lq = lT(D, I, q), lr = lT(D, D, r);
  const logProd = (prod: Real, logs: Real[]): Real =>
    prod >= MIN_NORMAL_DOUBLE ? Util.log(prod) : logs.reduce((acc, x) => acc + x, 0);
  // k·log(x) with k = 0 is exactly 0 — never 0·(−∞) = NaN when x underflowed.
  const pow = (k: Integer, logx: Real): Real => k === 0 ? 0 : k * logx;
  if (i === 0) {
    return j === 0 ? la : logProd(b*f, [lb, lf]) + pow(j-1, lg);
  } else if (j === 0)
    return logProd(c*p, [lc, lp]) + pow(i-1, lr);

  const logZ = Util.log(z);
  const cross = b*h*p + c*q*f;
  const logCross = cross >= MIN_NORMAL_DOUBLE ? Util.log(cross) : logSumExp([lb + lh + lp, lc + lq + lf]);
  return pow(j-1, lg) + pow(i-1, lr) + logSumExp(
              [(j > 1 ? logHypergeom2F1(1-i,2-j,2,z) + logProd(z*(j-1)*b*r*f, [logZ, Util.log(j-1), lb, lr, lf]) : -Infinity),
               (logHypergeom2F1(1-i,1-j,1,z) + logCross),
               (i > 1 ? logHypergeom2F1(2-i,1-j,2,z) + logProd(z*(i-1)*c*g*p, [logZ, Util.log(i-1), lc, lg, lp]) : -Infinity)]);
}

/** Smallest positive normal IEEE-754 double; a product below it has lost precision (or is 0). */
const MIN_NORMAL_DOUBLE = 2.2250738585072014e-308;

/**
 * Samples a path from state X to state Y via a specified number of deletions and insertions.
 * 
 * This function implements the "gap traceback" algorithm that stochastically samples
 * one of the possible paths contributing to the gap probability calculation.
 * It uses the transition probabilities to guide the sampling process.
 * 
 * @param rng Random number generator for sampling
 * @param hmm The Pair HMM instance
 * @param X Start state index
 * @param Y End state index
 * @param I Insert state index
 * @param D Delete state index
 * @param i Total number of deletions in the path
 * @param j Total number of insertions in the path
 * @returns Sampled path as an array of StateIndex
 */
export function GapTraceback(
  rng: RandomNumberGenerator,
  hmm: PairHMM,
  X: StateIndex,
  Y: StateIndex,
  I: StateIndex,
  D: StateIndex,
  i: Integer,
  j: Integer
): StateIndex[] {

  const tracebackState = initGapTracebackState(hmm, X, Y, I, D, i, j);
  const path: StateIndex[] = [];
  while (!tracebackState.done()) {
    const pDelete = tracebackState.pDelete();
    const prevState : StateIndex = rng() < pDelete ? D : I;
    tracebackState.update (prevState);
      path.unshift(prevState);
  }
  return path;
};

export function initGapTracebackState(
  hmm: PairHMM,
  X: StateIndex,
  Y: StateIndex,
  I: StateIndex,
  D: StateIndex,
  i: Integer,
  j: Integer
): {
  done: () => boolean;
  pDelete: () => Real;
  update: (prevState: StateIndex) => void
} {
  const logT = hmm.getLogTransitionMatrix();
  // Real-form copy of the rows we index (consistent with GapProb/logGapProb).
  // Real-form is fine here: pDelete only ever compares ratios of small log-
  // probabilities via logSumExp, so the exp on individual entries is just a
  // unit-conversion, not a path product.
  const transitionMatrix = logT.map(row => row.map(x => Util.exp(x)));
  let currentState = Y;

  const done : () => boolean = () => (i === 0 && j === 0);

  const pDelete : () => Real = () => {
    if (i === 0)
      return 0;
    if (j === 0)
      return 1;
    // Compute probabilities for choosing delete or insert
    const log_qDelete = logGapProb(hmm, X, D, I, D, i - 1, j) + (transitionMatrix[D][currentState] > 0 ? Util.log(transitionMatrix[D][currentState]) : logT[D][currentState]);
    const log_qInsert = logGapProb(hmm, X, I, I, D, i, j - 1) + (transitionMatrix[I][currentState] > 0 ? Util.log(transitionMatrix[I][currentState]) : logT[I][currentState]);
    return Util.exp (log_qDelete - logSumExp ([log_qDelete, log_qInsert]));
  };

  const update : (prevState : StateIndex) => void = (prevState) => {
    if (prevState === D)
      --i;
   else
      --j;
   currentState = prevState;
  };

  return { done, pDelete, update };
};

export type StatePath = StateIndex[];

/**
 * logPathTransProb
 * Calculates the log of the transition probability for a given path through the Pair HMM.
 * @param hmm PairHMM instance.
 * @param path Array of state indices representing the path.
 * @returns Log of the transition probability for the path.
 */
export function logPathTransProb(hmm: PairHMM, path: StatePath): Real {
  const logT = hmm.getLogTransitionMatrix();
  let logProb = 0;
  for (let i = 0; i < path.length - 1; i++) {
    const entry = logT[path[i]][path[i + 1]];
    if (entry === -Infinity) return -Infinity;
    logProb += entry;
  }
  return logProb;
}

// Implementing the remaining functions based on the plan

/**
 * logPairAlignEmitProb
 * Calculates the log probability of the pairwise alignment emission probabilities.
 * @param hmm PairHMM instance.
 * @param pairwise PairwiseAlignment.
 * @param profileX LogProfile for sequence X.
 * @param profileY LogProfile for sequence Y.
 * @returns Log probability of the pairwise alignment emission probabilities.
 */
export function logPairAlignEmitProb(
  hmm: PairHMM,
  pairwise: PairwiseAlignment,
  profileX: LogProfile,
  profileY: LogProfile
): Real {
  const logEmit = hmm.getLogEmissionFunction();
  const matchState = getMatchState(hmm);
  const insertState = getInsertState(hmm);
  const deleteState = getDeleteState(hmm);

  let logProb = 0;
  const visitedX: Set<SeqPos> = new Set();
  const visitedY: Set<SeqPos> = new Set();
  for (const [x, y] of pairwise.getPairs()) {
    let sum : Real[] = [];
    for (let ancestorSymbol = 0; ancestorSymbol < profileX[x].length; ancestorSymbol++)
      for (let descendantSymbol = 0; descendantSymbol < profileY[y].length; descendantSymbol++)
        sum.push (profileX[x][ancestorSymbol] + profileY[y][descendantSymbol] + logEmit(matchState, ancestorSymbol, descendantSymbol));
    logProb += logSumExp(sum);
    visitedX.add(x);
    visitedY.add(y);
  }
  for (let y = 0; y < profileY.length; y++) {
    if (!visitedY.has(y)) {
    let sum : Real[] = [];
      for (let descendantSymbol = 0; descendantSymbol < profileY[y].length; descendantSymbol++)
        sum.push (profileY[y][descendantSymbol] + logEmit(insertState, null, descendantSymbol));
      logProb += logSumExp(sum);
    }
  }
  for (let x = 0; x < profileX.length; x++) {
    if (!visitedX.has(x)) {
    let sum : Real[] = [];
      for (let ancestorSymbol = 0; ancestorSymbol < profileX[x].length; ancestorSymbol++)
        sum.push (profileX[x][ancestorSymbol] + logEmit(deleteState, ancestorSymbol, null));
      logProb += logSumExp(sum);
    }
  }

  return logProb;
}

/**
 * StatePathToPairAlign
 * Converts a state path to a pairwise alignment.
 * @param hmm PairHMM instance.
 * @param path StatePath.
 * @returns PairwiseAlignment.
 */
export function StatePathToPairAlign(
  hmm: PairHMM,
  path: StatePath
): PairwiseAlignment {
  // Use type predicates rather than equality-with-the-single-Ins-state,
  // because the 6-state TKF92 conditional pair HMM has two insert states
  // (J and I).  Match and Delete are always unique by type.
  const stateTypeFn = hmm.getStateTypeFunction();
  const pairs: [SeqPos, SeqPos][] = [];

  let x = 0;
  let y = 0;
  for (const state of path) {
    const stype = stateTypeFn(state);
    if (stype === PairHMMStateType.StateTypeM) {
      pairs.push([x, y]);
      x++;
      y++;
    } else if (stype === PairHMMStateType.StateTypeI) {
      y++;
    } else if (stype === PairHMMStateType.StateTypeD) {
      x++;
    }
  }

  return new PairwiseAlignment(pairs, x, y);
}

/**
 * logPathEmitProb
 * Calculates the log probability of the emission probabilities for a given state path.
 * @param hmm PairHMM instance.
 * @param path StatePath.
 * @param profileX LogProfile for sequence X.
 * @param profileY LogProfile for sequence Y.
 * @returns Log probability of the emission probabilities for the state path.
 */
export function logPathEmitProb(
  hmm: PairHMM,
  path: StatePath,
  profileX: LogProfile,
  profileY: LogProfile
): Real {
  const pairwise = StatePathToPairAlign(hmm, path);
  return logPairAlignEmitProb(hmm, pairwise, profileX, profileY);
}

/**
 * logPathProb
 * Calculates the log probability of a given state path.
 * @param hmm PairHMM instance.
 * @param path StatePath.
 * @param profileX LogProfile for sequence X.
 * @param profileY LogProfile for sequence Y.
 * @returns Log probability of the state path.
 */
export function logPathProb(
  hmm: PairHMM,
  path: StatePath,
  profileX: LogProfile,
  profileY: LogProfile
): Real {
  const logTransProb = logPathTransProb(hmm, path);
  const logEmitProb = logPathEmitProb(hmm, path, profileX, profileY);
  return logTransProb + logEmitProb;
}

/**
 * logPairAlignGapProb
 * Calculates the log probability of the pairwise alignment gap probabilities.
 * @param hmm PairHMM instance.
 * @param pairwise PairwiseAlignment.
 * @param lenX Length of sequence X.
 * @param lenY Length of sequence Y.
 * @returns Log probability of the pairwise alignment gap probabilities.
 */
export function logPairAlignGapProb(
  hmm: PairHMM,
  pairwise: PairwiseAlignment,
  lenX: SeqLen,
  lenY: SeqLen
): Real {
  const startState = getStartState(hmm);
  const matchState = getMatchState(hmm);
  const insertState = getInsertState(hmm);
  const deleteState = getDeleteState(hmm);
  const endState = getEndState(hmm);

  let logProb = 0;
  let prevX = -1;
  let prevY = -1;
  let prevState = startState;

  for (const [x, y] of pairwise.getPairs()) {
    const gapX = x - (prevX + 1);
    const gapY = y - (prevY + 1);
    logProb += logGapProb(hmm, prevState, matchState, insertState, deleteState, gapX, gapY);
    prevX = x;
    prevY = y;
    prevState = matchState;
  }

  const finalGapX = lenX - (prevX + 1);
  const finalGapY = lenY - (prevY + 1);
  logProb += logGapProb(hmm, prevState, endState, insertState, deleteState, finalGapX, finalGapY);

  return logProb;
}

/**
 * The sufficient statistics of a fixed pairwise alignment for the TKF92 indel
 * likelihood: the multiset of gap "blocks" — each `(fromStart, toEnd, gapX,
 * gapY)` tuple `logPairAlignGapProb` evaluates, with multiplicity.  A block's
 * `logGapProb` depends on the branch length only through the HMM, so a fixed
 * alignment's per-branch indel term at ANY length is a dot product of these
 * counts against the length-dependent `logGapProb` values (`logGapBlocksProb`).
 *
 * This is the "summarise the indel paths by TKF92 pair-HMM transition counts"
 * reduction: the move's reattachment candidates change only branch lengths, so
 * the counts are computed once and re-scored per candidate without re-walking
 * the alignment.  `interior` blocks are match→match (`prev = match`, `next =
 * match`); the first block is `fromStart`, the last is `toEnd`.
 */
export interface GapBlock { fromStart: boolean; toEnd: boolean; gapX: number; gapY: number; count: number; }

export function gapBlockCounts(
  pairwise: PairwiseAlignment,
  lenX: SeqLen,
  lenY: SeqLen,
): GapBlock[] {
  const tally = new Map<string, GapBlock>();
  const add = (fromStart: boolean, toEnd: boolean, gapX: number, gapY: number): void => {
    const key = `${fromStart ? 1 : 0}|${toEnd ? 1 : 0}|${gapX}|${gapY}`;
    const e = tally.get(key);
    if (e) e.count++;
    else tally.set(key, { fromStart, toEnd, gapX, gapY, count: 1 });
  };
  let prevX = -1, prevY = -1, atStart = true;
  for (const [x, y] of pairwise.getPairs()) {
    add(atStart, false, x - (prevX + 1), y - (prevY + 1));
    prevX = x; prevY = y; atStart = false;
  }
  add(atStart, true, lenX - (prevX + 1), lenY - (prevY + 1));
  return [...tally.values()];
}

/**
 * Re-score gap-block counts (from {@link gapBlockCounts}) at a given HMM (i.e. a
 * given branch length).  Equals `logPairAlignGapProb(hmm, a, lenX, lenY)` for the
 * alignment the counts came from, to f64 round-off (count·v vs a running sum of
 * `v`s — the same terms, regrouped).
 */
export function logGapBlocksProb(hmm: PairHMM, blocks: GapBlock[]): Real {
  const startState = getStartState(hmm);
  const matchState = getMatchState(hmm);
  const insertState = getInsertState(hmm);
  const deleteState = getDeleteState(hmm);
  const endState = getEndState(hmm);
  let logProb = 0;
  for (const b of blocks) {
    const prevState = b.fromStart ? startState : matchState;
    const nextState = b.toEnd ? endState : matchState;
    logProb += b.count * logGapProb(hmm, prevState, nextState, insertState, deleteState, b.gapX, b.gapY);
  }
  return logProb;
}

/**
 * logPairAlignProb
 * Calculates the log probability of the pairwise alignment.
 * @param hmm PairHMM instance.
 * @param pairwise PairwiseAlignment.
 * @param profileX LogProfile for sequence X.
 * @param profileY LogProfile for sequence Y.
 * @returns Log probability of the pairwise alignment.
 */
export function logPairAlignProb(
  hmm: PairHMM,
  pairwise: PairwiseAlignment,
  profileX: LogProfile,
  profileY: LogProfile
): Real {
  const logEmitProb = logPairAlignEmitProb(hmm, pairwise, profileX, profileY);
  const logGapProb = logPairAlignGapProb(hmm, pairwise, profileX.length, profileY.length);
  return logEmitProb + logGapProb;
}

/**
 * AlignTraceback
 * Performs traceback to align two sequences using the Pair HMM.
 * @param hmm PairHMM instance.
 * @param lenX Length of sequence X.
 * @param lenY Length of sequence Y.
 * @param pairwise PairwiseAlignment.
 * @returns State path for the alignment.
 */
export function AlignTraceback(
  rng: RandomNumberGenerator,
  hmm: PairHMM,
  lenX: SeqLen,
  lenY: SeqLen,
  pairwise: PairwiseAlignment
): [StatePath, Real] {
  const startState = getStartState(hmm);
  const matchState = getMatchState(hmm);
  const insertState = getInsertState(hmm);
  const deleteState = getDeleteState(hmm);
  const endState = getEndState(hmm);

  const path: StatePath = [startState];
  let prevX = -1;
  let prevY = -1;

  for (const [x, y] of pairwise.getPairs()) {
    const gapX = x - (prevX + 1);
    const gapY = y - (prevY + 1);
    path.push(...GapTraceback(rng, hmm, matchState, matchState, insertState, deleteState, gapX, gapY));
    path.push(matchState);
    prevX = x;
    prevY = y;
  }

  const finalGapX = lenX - (prevX + 1);
  const finalGapY = lenY - (prevY + 1);
  path.push(...GapTraceback(rng, hmm, matchState, matchState, insertState, deleteState, finalGapX, finalGapY));
  path.push(endState);

  const logPathPostProb = safeLogSub(logPathTransProb(hmm, path), logPairAlignGapProb(hmm, pairwise, lenX, lenY));

  return [path, logPathPostProb];
}

/**
 * AncestorLength
 * Calculates the length of the ancestor sequence from the state path.
 * @param hmm PairHMM instance.
 * @param path StatePath.
 * @returns Length of the ancestor sequence.
 */
export function AncestorLength(
  hmm: PairHMM,
  path: StatePath
): Integer {
  const t = hmm.getStateTypeFunction();
  return path.filter((state) => {
    const stateType = t(state);
    return stateType === PairHMMStateType.StateTypeM ||
           stateType === PairHMMStateType.StateTypeD;
  }).length;
}

/**
 * DescendantLength
 * Calculates the length of the descendant sequence from the state path.
 * @param hmm PairHMM instance.
 * @param path StatePath.
 * @returns Length of the descendant sequence.
 */
export function DescendantLength(
  hmm: PairHMM,
  path: StatePath
): Integer {
  const t = hmm.getStateTypeFunction();
  return path.filter((state) => {
    const stateType = t(state);
    return stateType === PairHMMStateType.StateTypeM ||
           stateType === PairHMMStateType.StateTypeI;
  }).length;
}


// StripPath(StatePath): StatePath. Strips the start and end states from a state path.
export function StripPath(path: StatePath): StatePath {
  if (path.length < 2) {
    throw new Error("Path must have at least start and end states");
  }
  return path.slice(1, -1);
}