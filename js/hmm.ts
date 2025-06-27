import { Integer, Real, RandomNumberGenerator, Repro } from './mathutil'
import { Alphabet, SymIndex, SeqPos, SeqLen } from './sequence';
import { hypergeom2F1, logHypergeom2F1, logSumExp } from './mathutil';
import { PairwiseAlignment } from './pairalign';
import { LogProfile } from './felsenstein';

/**
 * Enumeration for Pair HMM state types.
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
 * Type for a state index.
 */
export type StateIndex = Integer;

/**
 * Type for a state type function.
 * Maps a state index to its type (PairHMMState).
 */
export type StateTypeFunction = (state: StateIndex) => PairHMMStateType;

/**
 * Type for a state transition probability matrix.
 * Represents the transition probabilities between states.
 */
export type StateTransitionMatrix = Real[][];

/**
 * Type for an emission function.
 * Maps a state index and two symbols (or null for gaps) to an emission probability.
 */
export type EmissionFunction = (
  state: StateIndex,
  ancestorSymbol: SymIndex | null,
  descendantSymbol: SymIndex | null
) => Real;

/** 
 * Pair HMM interface. Exports number of states, alphabet, transition matrix, emission function, and state type function.
 */
export interface PairHMM {
  getNumStates(): Integer;
  getAlphabet(): Alphabet;
  getTransitionMatrix(): StateTransitionMatrix;
  getEmissionFunction(): EmissionFunction;
  getStateTypeFunction(): StateTypeFunction;
};

/**
 * Helpers to get the start and end states of a Pair HMM, by looking for the state types.
 */
export function findStateByType(hmm: PairHMM, type: PairHMMStateType): StateIndex {
    const numStates = hmm.getNumStates();
    const stateTypeFn = hmm.getStateTypeFunction();
    const statesOfType = Array.from({ length: numStates }, (_, i) => i).filter(i => stateTypeFn(i) === type);
    if (statesOfType.length == 0)
        throw new Error(`No state of type ${type} found in the Pair HMM`);
    if (statesOfType.length > 1)
        throw new Error(`Multiple states of type ${type} found in the Pair HMM`);
    return statesOfType[0];
}

export function getStartState(hmm: PairHMM): StateIndex {
    return findStateByType(hmm, PairHMMStateType.StateTypeS);
}

export function getEndState(hmm: PairHMM): StateIndex {
    return findStateByType(hmm, PairHMMStateType.StateTypeE);
}

export function getMatchState(hmm: PairHMM): StateIndex {
    return findStateByType(hmm, PairHMMStateType.StateTypeM);
}
export function getInsertState(hmm: PairHMM): StateIndex {
    return findStateByType(hmm, PairHMMStateType.StateTypeI);
}
export function getDeleteState(hmm: PairHMM): StateIndex {
    return findStateByType(hmm, PairHMMStateType.StateTypeD);
}

// precompute logs of emission and transition matrix

/**
 * GapProb
 * Calculates the sum of probabilities of all paths from X to Y via i deletes (D) and j inserts (I).
 * @param hmm PairHMM instance.
 * @param X Start state index.
 * @param Y End state index.
 * @param I Insert state index.
 * @param D Delete state index.
 * @param i Total number of deletes in the path.
 * @param j Total number of inserts in the path.
 * @returns Sampled path as an array of StateIndex.
 */
export function GapProb (
  hmm: PairHMM,
  X: StateIndex,
  Y: StateIndex,
  I: StateIndex,
  D: StateIndex,
  i: Integer,
  j: Integer
) : Real {
  const transitionMatrix = hmm.getTransitionMatrix();
  const a = transitionMatrix[X][Y];
  const b = transitionMatrix[X][I];
  const c = transitionMatrix[X][D];
  const f = transitionMatrix[I][Y];
  const g = transitionMatrix[I][I];
  const h = transitionMatrix[I][D];
  const p = transitionMatrix[D][Y];
  const q = transitionMatrix[D][I];
  const r = transitionMatrix[D][D];
  const z = h*q/(g*r);
  if (i === 0) {
    return j === 0 ? a : b*Math.pow(g,j-1)*f;
  } else if (j === 0)
    return c*Math.pow(r,i-1)*p;
  return Math.pow(g,j-1) * Math.pow(r,i-1) *
              ((j > 1 ? hypergeom2F1(1-i,2-j,2,z)*(j-1)*z*b*r*f : 0)
             + hypergeom2F1(1-i,1-j,1,z)*(b*h*p + c*q*f)
             + (i > 1 ? hypergeom2F1(2-i,1-j,2,z)*(i-1)*z*c*g*p : 0));
};

/**
 * logGapProb
 * Calculates the log of the sum of probabilities of all paths from X to Y via i deletes (D) and j inserts (I).
 * @param hmm PairHMM instance.
 * @param X Start state index.
 * @param Y End state index.
 * @param I Insert state index.
 * @param D Delete state index.
 * @param i Total number of deletes in the path.
 * @param j Total number of inserts in the path.
 * @returns Sampled path as an array of StateIndex.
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
  const transitionMatrix = hmm.getTransitionMatrix();
  const a = transitionMatrix[X][Y];
  const b = transitionMatrix[X][I];
  const c = transitionMatrix[X][D];
  const f = transitionMatrix[I][Y];
  const g = transitionMatrix[I][I];
  const h = transitionMatrix[I][D];
  const p = transitionMatrix[D][Y];
  const q = transitionMatrix[D][I];
  const r = transitionMatrix[D][D];
  const z = h*q/(g*r);
  if (i === 0) {
    return j === 0 ? Repro.log(a) : Repro.log(b*f) + (j-1) * Repro.log(g);
  } else if (j === 0)
    return Repro.log(c*p) + (i-1) * Repro.log(r);

  return (j-1) * Repro.log(g) + (i-1) * Repro.log(r) + logSumExp(
              [(j > 1 ? logHypergeom2F1(1-i,2-j,2,z) + Repro.log(z*(j-1)*b*r*f) : -Infinity),
               (logHypergeom2F1(1-i,1-j,1,z) + Repro.log (b*h*p + c*q*f)),
               (i > 1 ? logHypergeom2F1(2-i,1-j,2,z) + Repro.log(z*(i-1)*c*g*p) : -Infinity)]);
};

/**
 * GapTraceback algorithm.
 * Samples a path from X to Y via i deletes (D) and j inserts (I).
 * @param hmm PairHMM instance.
 * @param X Start state index.
 * @param Y End state index.
 * @param I Insert state index.
 * @param D Delete state index.
 * @param i Total number of deletes in the path.
 * @param j Total number of inserts in the path.
 * @returns Sampled path as an array of StateIndex.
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
  // Get transition matrix
  const transitionMatrix = hmm.getTransitionMatrix();
  let currentState = Y;

  const done : () => boolean = () => (i === 0 && j === 0);

  const pDelete : () => Real = () => {
    if (i === 0)
      return 0;
    if (j === 0)
      return 1;
    // Compute probabilities for choosing delete or insert
    const log_qDelete = logGapProb(hmm, X, D, I, D, i - 1, j) + Repro.log(transitionMatrix[D][currentState]);
    const log_qInsert = logGapProb(hmm, X, I, I, D, i, j - 1) + Repro.log(transitionMatrix[I][currentState]);
    return Repro.exp (log_qDelete - logSumExp ([log_qDelete, log_qInsert]));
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
  const transitionMatrix = hmm.getTransitionMatrix();
  let logProb = 0;

  for (let i = 0; i < path.length - 1; i++) {
    const currentState = path[i];
    const nextState = path[i + 1];
    const transProb = transitionMatrix[currentState][nextState];

    if (transProb < 0) {
      throw new Error(`Invalid transition probability from state ${currentState} to state ${nextState}`);
    }
    if (transProb == 0)
      return -Infinity;

    logProb += Repro.log(transProb);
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
  const emissionFunction = hmm.getEmissionFunction();
  const matchState = getMatchState(hmm);
  const insertState = getInsertState(hmm);
  const deleteState = getDeleteState(hmm);

  let logProb = 0;
  // keep a set of visited x and y indices to avoid counting them as deletes or inserts
  const visitedX: Set<SeqPos> = new Set();
  const visitedY: Set<SeqPos> = new Set();
  for (const [x, y] of pairwise.getPairs()) {
    // Sum over all ancestor and descendant symbols at this position
    let sum : Real[] = [];
    for (let ancestorSymbol = 0; ancestorSymbol < profileX[x].length; ancestorSymbol++)
      for (let descendantSymbol = 0; descendantSymbol < profileY[y].length; descendantSymbol++)
        sum.push (profileX[x][ancestorSymbol] + profileY[y][descendantSymbol] + Repro.log(emissionFunction(matchState, ancestorSymbol, descendantSymbol)));
    logProb += logSumExp(sum);
    visitedX.add(x);
    visitedY.add(y);
  }
  // Count inserts
  for (let y = 0; y < profileY.length; y++) {
    if (!visitedY.has(y)) {
    let sum : Real[] = [];
      for (let descendantSymbol = 0; descendantSymbol < profileY[y].length; descendantSymbol++)
        sum.push (profileY[y][descendantSymbol] + Repro.log(emissionFunction(insertState, null, descendantSymbol)));
      logProb += logSumExp(sum);
    }
  }
  // Count deletes
  for (let x = 0; x < profileX.length; x++) {
    if (!visitedX.has(x)) {
    let sum : Real[] = [];
      for (let ancestorSymbol = 0; ancestorSymbol < profileX[x].length; ancestorSymbol++)
        sum.push (profileX[x][ancestorSymbol] + Repro.log(emissionFunction(deleteState, ancestorSymbol, null)));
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
  const matchState = getMatchState(hmm);
  const pairs: [SeqPos, SeqPos][] = [];

  let x = 0;
  let y = 0;
  for (const state of path) {
    if (state === matchState) {
      pairs.push([x, y]);
      x++;
      y++;
    } else if (state === getInsertState(hmm)) {
      y++;
    } else if (state === getDeleteState(hmm)) {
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

  const logPathPostProb = logPathTransProb(hmm, path) - logPairAlignGapProb(hmm, pairwise, lenX, lenY);  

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

/**
 * MostProbableStatePath
 * Finds the most probable state path for a given pairwise alignment.
 * @param pairwise PairwiseAlignment.
 * @param lenX Length of sequence X.
 * @param lenY Length of sequence Y.
 * @returns Most probable state path.
 */
export function MostProbableStatePath(
  hmm: PairHMM,
  pairwise: PairwiseAlignment,
  lenX: SeqLen,
  lenY: SeqLen
): StatePath {
  const path: StatePath = [getStartState(hmm)];
  const I = getInsertState(hmm);
  const D = getDeleteState(hmm);
  const M = getMatchState(hmm);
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

  path.push(getEndState(hmm));

  return path;
}

// To be implemented:
// StripPath(StatePath): StatePath. Strips the start and end states from a state path.
export function StripPath(path: StatePath): StatePath {
  if (path.length < 2) {
    throw new Error("Path must have at least start and end states");
  }
  return path.slice(1, -1);
}