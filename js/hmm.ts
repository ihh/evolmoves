import { SymIndex, SeqLen } from './sequence';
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

/** Enumeration for TKF Pair HMM state indices.
 */
export const enum TKFPairHMMStateIndex {
  StateS = 0, // Start state
  StateM = 1, // Match state
  StateI = 2, // Insert state
  StateD = 3, // Delete state
  StateE = 4, // End state
}

/**
 * Type for a state index.
 */
export type StateIndex = number;

/**
 * Type for a state type function.
 * Maps a state index to its type (PairHMMState).
 */
export type StateTypeFunction = (state: StateIndex) => PairHMMStateType;

/**
 * Type for a state transition probability matrix.
 * Represents the transition probabilities between states.
 */
export type StateTransitionMatrix = number[][];

/**
 * Type for an emission function.
 * Maps a state index and two symbols (or null for gaps) to an emission probability.
 */
export type EmissionFunction = (
  state: StateIndex,
  ancestorSymbol: SymIndex | null,
  descendantSymbol: SymIndex | null
) => number;

/** 
 * Pair HMM interface. Exports number of states, alphabet, transition matrix, emission function, and state type function.
 */
export interface PairHMM {
  getNumStates(): number;
  getAlphabet(): SymIndex[];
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
    if (statesOfType.length > 0)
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
  i: number,
  j: number
) : number {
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
  i: number,
  j: number
) : number {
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
    return j === 0 ? Math.log(a) : Math.log(b*f) + (j-1) * Math.log(g);
  } else if (j === 0)
    return Math.log(c*p) + (i-1) * Math.log(r);

  return (j-1) * Math.log(g) + (i-1) * Math.log(r) + logSumExp(
              [(j > 1 ? logHypergeom2F1(1-i,2-j,2,z) + Math.log(z*(j-1)*b*r*f) : -Infinity),
               (logHypergeom2F1(1-i,1-j,1,z) + Math.log (b*h*p + c*q*f)),
               (i > 1 ? logHypergeom2F1(2-i,1-j,2,z) + Math.log(z*(i-1)*c*g*p) : -Infinity)]);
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
  hmm: PairHMM,
  X: StateIndex,
  Y: StateIndex,
  I: StateIndex,
  D: StateIndex,
  i: number,
  j: number
): StateIndex[] {

  const tracebackState = initGapTracebackState(hmm, X, Y, I, D, i, j);
  const path: StateIndex[] = [];
  while (!tracebackState.done()) {
    const pDelete = tracebackState.pDelete();
    const prevState : StateIndex = Math.random() < pDelete ? D : I;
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
  i: number,
  j: number
): {
  done: () => boolean;
  pDelete: () => number;
  update: (prevState: StateIndex) => void
} {
  // Get transition matrix
  const transitionMatrix = hmm.getTransitionMatrix();
  let currentState = Y;

  const done : () => boolean = () => (i === 0 && j === 0);

  const pDelete : ()  => number = () => {
    if (i === 0)
      return 0;
    if (j === 0)
      return 1;
    // Compute probabilities for choosing delete or insert
    const log_qDelete = logGapProb(hmm, X, D, I, D, i - 1, j) + Math.log(transitionMatrix[D][currentState]);
    const log_qInsert = logGapProb(hmm, X, I, I, D, i, j - 1) + Math.log(transitionMatrix[I][currentState]);
    return Math.exp (log_qDelete - logSumExp ([log_qDelete, log_qInsert]));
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
export function logPathTransProb(hmm: PairHMM, path: StatePath): number {
  const transitionMatrix = hmm.getTransitionMatrix();
  let logProb = 0;

  for (let i = 0; i < path.length - 1; i++) {
    const currentState = path[i];
    const nextState = path[i + 1];
    const transProb = transitionMatrix[currentState][nextState];

    if (transProb <= 0) {
      throw new Error(`Invalid transition probability from state ${currentState} to state ${nextState}`);
    }

    logProb += Math.log(transProb);
  }

  return logProb;
}

// Implement the following functions using the given function signatures and implementation sketches:
// logPairAlignEmitProb: (PairHMM,PairwiseAlignment,LogProfile,LogProfile) => number
// (this should use the PairwiseAlignment as defined in pairalign.ts,
//  partition the alignment into match/insert/delete columns,
//  use getMatchState/getInsertState/getDeleteState to get the states for each column,
//  and use the emission function of the PairHMM to tally the log probabilities)
// StatePathToPairAlign: (PairHMM,StatePath) => PairwiseAlignment (get coords of match states in path)
// logPathEmitProb: (PairHMM,StatePath,LogProfile,LogProfile) => number (call StatePathToPairAlign, then logPairAlignEmitProb)
// logPathProb: (PairHMM,StatePath,LogProfile,LogProfile) => number (call logPathTransProb, then logPathEmitProb, then add)
// logPairAlignGapProb: (PairHMM,PairwiseAlignment,SeqLen,SeqLen) => number (sum of logGapProb for each gap between matches, including start and end [if there is at least one match] or start-to-end if no matches. Do this efficiently, minimizig calls to logGapProb by caching results for each (i,j) pair.)
// logPairAlignProb: (PairHMM,PairwiseAlignment,LogProfile,LogProfile) => number (call logPairAlignEmitProb, then logPairAlignGapProb, then add)
// AlignTraceback: (PairHMM,SeqLen,SeqLen,PairwiseAlignment) => StatePath (iterate over gaps as described for logPairAlignGapProb, calling GapTraceback for each gap, and return the state path.)
// AncestorLength: (PairHMM,StatePath) => number (count the number of match and delete states in the path)
// DescendantLength: (PairHMM,StatePath) => number (count the number of match and insert states in the path)
// MostProbableStatePath: (PairwiseAlignment,SeqLen,SeqLen) => StatePath (assume TKF state indices, assume each gap has inserts before deletes)
