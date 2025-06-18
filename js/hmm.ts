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
     Array.from({ length: 3 }, (a_plus_one:number) =>
         Array.from({ length: 3 }, (b_plus_one:number) =>
             gaussianHypergeometric(a_plus_one-1 - i, b_plus_one-1 - j, 1, z)));
  // Provide wrappers for -1 based indexing
  const C : (a: number, b: number) => number = (a, b) => C_store[a + 1][b + 1];
  const setC: (a: number, b: number, value: number) => void = (a, b, value) => { C_store[a + 1][b + 1] = value; };

  // Initialize path
  const path: StateIndex[] = [];
  let currentState = Y, prevState = Y;

  while (i > 0 || j > 0) {
    if (i === 0) {
      // Only inserts remain
      prevState = I;
      j--;
    } else if (j === 0) {
      // Only deletes remain
      prevState = D;
      i--;
    } else {
        // Compute probabilities for choosing delete or insert
        // Divide out common factor of Math.pow(t_II, j - 2) * Math.pow(t_DD, i - 2)
        const pDelete = transitionMatrix[D][currentState]
                         * t_II
                         * (i == 1
                            ? (t_XI * t_ID / t_DD)
                            : (u*t_ID*C(-1,1) + (v*t_DD + w*t_ID)*C(0,1) + x*t_DD*C(0,0)));
        const pInsert = transitionMatrix[I][currentState]
                         * t_DD
                         * (j == 1
                            ? (t_XD * t_DI / t_II)
                            : (u*t_II*C(0,0) + (v*t_DI + w*t_II)*C(1,0) + x*t_II*C(1,-1)));

        // Sample next state based on probabilities
        prevState = (Math.random() < (pDelete / (pDelete + pInsert))) ? D : I;
     }
     if (prevState === D) {
        --i;
        for (let b = -1; b < 2; b++) {
            setC(-1, b, C(0,b));
            setC(0, b, C(1,b));
            setC(1, b, ((2*i + 1 + (j - i) * z) * C(0,b) - (i + 1) * C(-1,b)) / (i*(1 - z)));
        }
     } else {
        --j;
        for (let a = -1; a < 2; a++) {
            setC(a, -1, C(a,0));
            setC(a, 0, C(a,1));
            setC(a, 1, ((2*j + 1 + (i - j) * z) * C(a,0) - (j + 1) * C(a,-1)) / (j*(1 - z)));
        }
     }
     // prepend prevState to path
     path.unshift(prevState);
    }

    return path;
}

