import { SymIndex } from './sequence';
import { gaussianHypergeometric } from './mathutil';

/**
 * Enumeration for Pair HMM state types.
 */
export const enum PairHMMStateType {
  StateTypeS = 0, // Start state
  StateTypeM = 1, // Match state
  StateTypeI = 2, // Insert state
  StateTypeD = 3, // Delete state
  StateTypeN = 4, // Delete state
  StateTypeE = 5, // End state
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
  return Math.pow(g,j-1) * Math.pow(r,-1) *
              (gaussianHypergeometric(-i,1-j,z)*b*r*f
             + gaussianHypergeometric(1-i,1-j,z)*(b*h*p + c*q*f)
             + gaussianHypergeometric(1-i,-j,z)*c*g*p);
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

  // Transition probabilities
  const t_XI = transitionMatrix[X][I];
  const t_XD = transitionMatrix[X][D];
  const t_II = transitionMatrix[I][I];
  const t_ID = transitionMatrix[I][D];
  const t_DI = transitionMatrix[D][I];
  const t_DD = transitionMatrix[D][D];

  // Useful products
  const u = t_XI * t_DD, v = t_XI * t_ID, w = t_XD * t_DI, x = t_XD * t_II;
  const z = (t_ID * t_DI) / (t_II * t_DD);

  // Compute hypergeometric terms.
  // C_store[a+1][b+1] is initialized to 2F1(a-i,b-j,1,z) where a,b \in { -1, 0, +1 }
  const C_store: number[][] =
     Array(3).fill(0).map((_:any, a_plus_one:number) =>
         Array(3).fill(0).map((_:any, b_plus_one:number) =>
            gaussianHypergeometric(a_plus_one-1 - i, b_plus_one-1 - j, z)));
             
  // Provide wrappers for -1 based indexing
  const C : (a: number, b: number) => number = (a, b) => C_store[a + 1][b + 1];
  const setC: (a: number, b: number, value: number) => void = (a, b, value) => { C_store[a + 1][b + 1] = value; };

  let currentState = Y;

  const done : () => boolean = () => (i === 0 && j === 0);

  const pDelete : ()  => number = () => {
    if (i === 0)
      return 0;
    if (j === 0)
      return 1;    
    // Compute probabilities for choosing delete or insert
    // Divide out common factor of Math.pow(t_II, j - 2) * Math.pow(t_DD, i - 2)
    const qDelete = transitionMatrix[D][currentState]
                      * t_II
                      * (i == 1
                        ? (t_XI * t_ID / t_DD)
                        : (u*t_ID*C(-1,1) + (v*t_DD + w*t_ID)*C(0,1) + x*t_DD*C(0,0)));
    const qInsert = transitionMatrix[I][currentState]
                      * t_DD
                      * (j == 1
                        ? (t_XD * t_DI / t_II)
                        : (u*t_II*C(0,0) + (v*t_DI + w*t_II)*C(1,0) + x*t_II*C(1,-1)));
    return qDelete / (qDelete + qInsert);
  };

  const update : (prevState : StateIndex) => void = (prevState) => {
    if (prevState === D) {
      --i;
      let b : number;
      for (b = -1; b < 2; b++) {
          setC(-1, b, C(0,b));
          setC(0, b, C(1,b));
          setC(1, b, ((2*i + 1 + (j - i) * z) * C(0,b) - (i + 1) * C(-1,b)) / (i*(1 - z)));
      }
   } else {
      --j;
      let a : number;
      for (a = -1; a < 2; a++) {
          setC(a, -1, C(a,0));
          setC(a, 0, C(a,1));
          setC(a, 1, ((2*j + 1 + (i - j) * z) * C(a,0) - (j + 1) * C(a,-1)) / (j*(1 - z)));
      }
   }
   currentState = prevState;
  };

  return { done, pDelete, update };
};

