import {
  SmideStateIndex,
  SmidePairHMM,
  SmideForwardMatrix,
  ComposeSmideStatePaths,
  MostProbableStatePath,
  TransposeSmideStatePath,
  SmideStatePath
} from '../smide';
import { PairHMMStateType } from '../hmm';
import { PairwiseAlignment } from '../pairalign';
import { FullEnvelope } from '../envelope';
import { LogProfile } from '../felsenstein';
import { Real } from '../mathutil';

describe('SMIDE HMM Tests', () => {
  // Test alphabet: DNA
  const alphabet = ['A', 'C', 'G', 'T'];
  const alphabetSize = alphabet.length;

  // Create a deterministic random number generator for reproducible tests
  const createMockRng = (values: number[]) => {
    let index = 0;
    return () => {
      const value = values[index % values.length];
      index++;
      return value;
    };
  };

  // Helper function to create a SMIDE HMM with low indel probability
  // and purine/pyrimidine-only transitions
  const createTestHMM = (): SmidePairHMM => {
    const hmm = new SmidePairHMM(alphabet);

    // Set transition probabilities (low indel probability)
    const transProb = 0.01; // Low indel probability
    const stayProb = 1 - 3 * transProb;

    // S -> M, I, D, E
    hmm.setTransitionMatrixEntry(SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateM, stayProb);
    hmm.setTransitionMatrixEntry(SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateI, transProb);
    hmm.setTransitionMatrixEntry(SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateD, transProb);
    hmm.setTransitionMatrixEntry(SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateE, transProb);

    // M -> M, I, D, E
    hmm.setTransitionMatrixEntry(SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateM, stayProb);
    hmm.setTransitionMatrixEntry(SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateI, transProb);
    hmm.setTransitionMatrixEntry(SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateD, transProb);
    hmm.setTransitionMatrixEntry(SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateE, transProb);

    // I -> M, I, D, E
    hmm.setTransitionMatrixEntry(SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateM, transProb);
    hmm.setTransitionMatrixEntry(SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateI, stayProb);
    hmm.setTransitionMatrixEntry(SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateD, transProb);
    hmm.setTransitionMatrixEntry(SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateE, transProb);

    // D -> M, I, D, E
    hmm.setTransitionMatrixEntry(SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateM, transProb);
    hmm.setTransitionMatrixEntry(SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateI, 0);
    hmm.setTransitionMatrixEntry(SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateD, stayProb + transProb);
    hmm.setTransitionMatrixEntry(SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateE, transProb);

    // E -> nothing (all zeros, already initialized)

    // Set substitution matrix: purines (A,G) align to purines, pyrimidines (C,T) to pyrimidines
    const subMatrix: Real[][] = [
      // A    C    G    T
      [0.1,  0.0,   0.15, 0.0], // A -> (A, G)
      [0.0,  0.175, 0.0,  0.075], // C -> (C, T)
      [0.15, 0.0,   0.1,  0.0], // G -> (A, G)
      [0.0,  0.075, 0.0,  0.175]  // T -> (C, T)
    ];
    hmm.setSubstitutionMatrix(subMatrix);

    // Set uniform insertion and deletion probabilities
    const uniformProb = 0.25;
    const insProbs = [uniformProb, uniformProb, uniformProb, uniformProb];
    const delProbs = [uniformProb, uniformProb, uniformProb, uniformProb];
    hmm.setInsertionProbabilities(insProbs);
    hmm.setDeletionProbabilities(delProbs);

    return hmm;
  };

  // Helper function to create log profiles for sequences
  const createLogProfile = (sequence: number[]): LogProfile => {
    return sequence.map(symbol => {
      const profile = new Array(alphabetSize).fill(-Infinity);
      profile[symbol] = 0;
      return profile;
    });
  };

  describe('SmidePairHMM', () => {
    let hmm: SmidePairHMM;

    beforeEach(() => {
      hmm = createTestHMM();
    });

    test('should initialize with correct alphabet and state count', () => {
      expect(hmm.getAlphabet()).toEqual(alphabet);
      expect(hmm.getNumStates()).toBe(5);
    });

    test('should return correct state type function', () => {
      const stateTypeFunc = hmm.getStateTypeFunction();
      expect(stateTypeFunc(SmideStateIndex.SmideStateS)).toBe(PairHMMStateType.StateTypeS);
      expect(stateTypeFunc(SmideStateIndex.SmideStateM)).toBe(PairHMMStateType.StateTypeM);
      expect(stateTypeFunc(SmideStateIndex.SmideStateI)).toBe(PairHMMStateType.StateTypeI);
      expect(stateTypeFunc(SmideStateIndex.SmideStateD)).toBe(PairHMMStateType.StateTypeD);
      expect(stateTypeFunc(SmideStateIndex.SmideStateE)).toBe(PairHMMStateType.StateTypeE);
    });

    test('should return correct emission function', () => {
      const emissionFunc = hmm.getEmissionFunction();
      
      // Test start/end states
      expect(emissionFunc(SmideStateIndex.SmideStateS, null, null)).toBe(1);
      expect(emissionFunc(SmideStateIndex.SmideStateE, null, null)).toBe(1);
      expect(emissionFunc(SmideStateIndex.SmideStateS, 0, null)).toBe(0);

      // Test match state
      expect(emissionFunc(SmideStateIndex.SmideStateM, 0, 0)).toBe(0.1); // A->A
      expect(emissionFunc(SmideStateIndex.SmideStateM, 0, 2)).toBe(0.15); // A->G
      expect(emissionFunc(SmideStateIndex.SmideStateM, 0, 1)).toBe(0.0); // A->C (forbidden)

      // Test insert state
      expect(emissionFunc(SmideStateIndex.SmideStateI, null, 0)).toBe(0.25); // Insert A
      expect(emissionFunc(SmideStateIndex.SmideStateI, 0, 0)).toBe(0); // Invalid

      // Test delete state
      expect(emissionFunc(SmideStateIndex.SmideStateD, 0, null)).toBe(0.25); // Delete A
      expect(emissionFunc(SmideStateIndex.SmideStateD, 0, 0)).toBe(0); // Invalid
    });

    test('should get and set transition matrix entries', () => {
      expect(hmm.getTransitionMatrix()[SmideStateIndex.SmideStateS][SmideStateIndex.SmideStateM]).toBe(0.97);
      
      hmm.setTransitionMatrixEntry(SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateM, 0.5);
      expect(hmm.getTransitionMatrix()[SmideStateIndex.SmideStateS][SmideStateIndex.SmideStateM]).toBe(0.5);
    });

    test('should get and set substitution matrix', () => {
      const subMatrix = hmm.getSubstitutionMatrix();
      expect(subMatrix[0][0]).toBe(0.1); // A->A
      expect(subMatrix[0][1]).toBe(0.0); // A->C

      hmm.setSubstitutionMatrixEntry(0, 1, 0.2);
      expect(hmm.getSubstitutionMatrix()[0][1]).toBe(0.2);
    });

    test('should get and set insertion/deletion probabilities', () => {
      const insProbs = hmm.getInsertionProbabilities();
      const delProbs = hmm.getDeletionProbabilities();
      
      expect(insProbs).toEqual([0.25, 0.25, 0.25, 0.25]);
      expect(delProbs).toEqual([0.25, 0.25, 0.25, 0.25]);

      hmm.setInsertionProbability(0, 0.5);
      hmm.setDeletionProbability(0, 0.6);
      
      expect(hmm.getInsertionProbabilities()[0]).toBe(0.5);
      expect(hmm.getDeletionProbabilities()[0]).toBe(0.6);
    });

    test('should validate matrix dimensions', () => {
      expect(() => hmm.setSubstitutionMatrix([[0.5]])).toThrow('Invalid substitution matrix dimensions');
      expect(() => hmm.setInsertionProbabilities([0.5])).toThrow('Invalid insertion probabilities length');
      expect(() => hmm.setDeletionProbabilities([0.5])).toThrow('Invalid deletion probabilities length');
    });

    test('should validate symbol indices', () => {
      expect(() => hmm.setInsertionProbability(-1, 0.5)).toThrow('Invalid symbol index');
      expect(() => hmm.setDeletionProbability(4, 0.5)).toThrow('Invalid symbol index');
      expect(() => hmm.setSubstitutionMatrixEntry(-1, 0, 0.5)).toThrow('Invalid symbol index');
    });
  });

  describe('ComposeSmideStatePaths', () => {
    test('should compose simple paths correctly', () => {
      const path1 = [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateE];
      const path2 = [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateE];
      const composed = ComposeSmideStatePaths(path1, path2);
      
      expect(composed).toEqual([
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateE
      ]);
    });

    test('should handle insertions in second path', () => {
      const path1 = [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateE];
      const path2 = [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateE];
      const composed = ComposeSmideStatePaths(path1, path2);
      
      expect(composed).toEqual([
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateI,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateI,
        SmideStateIndex.SmideStateE
      ]);
    });

    test('should handle deletions in first path', () => {
      const path1 = [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateE];
      const path2 = [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateE];
      const composed = ComposeSmideStatePaths(path1, path2);
      
      expect(composed).toEqual([
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateE
      ]);
    });

    test('should handle complex composition', () => {
      const path1 = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateI,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateE
      ];
      const path2 = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateI,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateE
      ];
      const composed = ComposeSmideStatePaths(path1, path2);
      
      expect(composed).toEqual([
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateI,
        SmideStateIndex.SmideStateI,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateE
      ]);
    });
  });

  describe('MostProbableStatePath', () => {
    test('should convert perfect alignment to match states', () => {
      const alignment = new PairwiseAlignment([[0, 0], [1, 1], [2, 2]], 3, 3);
      const path = MostProbableStatePath(alignment, 3, 3);
      
      expect(path).toEqual([
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateE
      ]);
    });

    test('should handle insertions', () => {
      const alignment = new PairwiseAlignment([[0, 0], [1, 2]], 2, 3);
      const path = MostProbableStatePath(alignment, 2, 3);
      
      expect(path).toEqual([
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateI,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateE
      ]);
    });

    test('should handle deletions', () => {
      const alignment = new PairwiseAlignment([[0, 0], [2, 1]], 3, 2);
      const path = MostProbableStatePath(alignment, 3, 2);
      
      expect(path).toEqual([
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateE
      ]);
    });

    test('should handle trailing insertions and deletions', () => {
      const alignment = new PairwiseAlignment([[0, 0]], 2, 3);
      const path = MostProbableStatePath(alignment, 2, 3);
      
      expect(path).toEqual([
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateI,
        SmideStateIndex.SmideStateI,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateE
      ]);
    });
  });

  describe('SmideForwardMatrix', () => {
    let hmm: SmidePairHMM;

    beforeEach(() => {
      hmm = createTestHMM();
    });

    test('should compute forward probabilities for simple case', () => {
      // Test sequences: A->A (should have high probability path)
      const seqX = [0]; // A
      const seqY = [0]; // A
      const profileX = createLogProfile(seqX);
      const profileY = createLogProfile(seqY);
      
      const envelope = FullEnvelope(seqX.length, seqY.length, hmm.getNumStates());
      const matrix = new SmideForwardMatrix(hmm, profileX, profileY, envelope);
      
      // Test access to forward probabilities
      expect(matrix.getLogF(0, 0, SmideStateIndex.SmideStateM)).toBe(-Infinity);
      expect(matrix.getLogForward()).toBeGreaterThan(-Infinity);
      
      // Out of bounds should return -Infinity
      expect(matrix.getLogF(-1, 0, SmideStateIndex.SmideStateM)).toBe(-Infinity);
      expect(matrix.getLogF(0, -1, SmideStateIndex.SmideStateM)).toBe(-Infinity);
    });

    test('should compute correct forward probability for A->A alignment', () => {
      // Simple case: A aligns to A
      const seqX = [0]; // A
      const seqY = [0]; // A
      const profileX = createLogProfile(seqX);
      const profileY = createLogProfile(seqY);
      
      const envelope = FullEnvelope(seqX.length, seqY.length, hmm.getNumStates());
      const matrix = new SmideForwardMatrix(hmm, profileX, profileY, envelope);
      
      // Manual calculation of expected log forward probability
      // Path: S -> M -> E
      // Transition probs: S->M (0.98), M->E (0.0, but we need to check the actual transition)
      // Actually, let's just verify it's a reasonable value
      const logForward = matrix.getLogForward();
      expect(logForward).toBeGreaterThan(-10); // Should be reasonably high probability
      expect(logForward).toBeLessThan(0); // Should be a log probability (≤ 0)
    });

    test('should compute forward probability for purine-purine alignment', () => {
      // Test A->G alignment (allowed purine transition)
      const seqX = [0]; // A
      const seqY = [2]; // G
      const profileX = createLogProfile(seqX);
      const profileY = createLogProfile(seqY);
      
      const envelope = FullEnvelope(seqX.length, seqY.length, hmm.getNumStates());
      const matrix = new SmideForwardMatrix(hmm, profileX, profileY, envelope);
      
      const logForward = matrix.getLogForward();
      expect(logForward).toBeGreaterThan(-10); // Should be reasonably high
      expect(logForward).toBeLessThan(0);
    });

    test('should have lower probability for purine-pyrimidine alignment', () => {
      // Test A->C alignment (forbidden transition)
      const seqX = [0]; // A
      const seqY = [1]; // C
      const profileX = createLogProfile(seqX);
      const profileY = createLogProfile(seqY);
      
      const envelope = FullEnvelope(seqX.length, seqY.length, hmm.getNumStates());
      const matrix = new SmideForwardMatrix(hmm, profileX, profileY, envelope);
      
      const logForward = matrix.getLogForward();
      expect(logForward).toBeLessThan(-5); // Should be much lower probability
    });

    test('should perform stochastic traceback correctly', () => {
      // Create a simple case where there's clearly one best path
      const seqX = [0, 2]; // A, G (purines)
      const seqY = [0, 2]; // A, G (purines)
      const profileX = createLogProfile(seqX);
      const profileY = createLogProfile(seqY);
      
      const envelope = FullEnvelope(seqX.length, seqY.length, hmm.getNumStates());
      const matrix = new SmideForwardMatrix(hmm, profileX, profileY, envelope);
      
      // Create a mock RNG that will always choose the first (most likely) option
      const mockRng = createMockRng([0.1, 0.1, 0.1, 0.1, 0.1]);
      
      const result = matrix.traceback(mockRng);
      
      // With our setup, the most likely path should be S -> M -> M -> E
      expect(result.path).toEqual([
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateE
      ]);
      
      expect(result.logProb).toBeLessThan(0); // Log probability
      expect(result.logProb).toBeGreaterThan(-Infinity);
    });

    test('should handle boundary conditions in traceback', () => {
      // Single position case
      const seqX = [0]; // A
      const seqY = [0]; // A
      const profileX = createLogProfile(seqX);
      const profileY = createLogProfile(seqY);
      
      const envelope = FullEnvelope(seqX.length, seqY.length, hmm.getNumStates());
      const matrix = new SmideForwardMatrix(hmm, profileX, profileY, envelope);
      
      const mockRng = createMockRng([0.1]);
      const result = matrix.traceback(mockRng);
      
      // Should be S -> M -> E for single position
      expect(result.path).toEqual([
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateE
      ]);
    });

    test('should throw error for out of bounds setLogF', () => {
      const seqX = [0];
      const seqY = [0];
      const profileX = createLogProfile(seqX);
      const profileY = createLogProfile(seqY);
      
      const envelope = FullEnvelope(seqX.length, seqY.length, hmm.getNumStates());
      const matrix = new SmideForwardMatrix(hmm, profileX, profileY, envelope);
      
      expect(() => {
        matrix.setLogF(-1, 0, SmideStateIndex.SmideStateM, 0);
      }).toThrow('Out of bounds');
    });

    test('should calculate specific forward probability manually', () => {
      // Test case: single A->A alignment
      // Manual calculation for verification
      const seqX = [0]; // A
      const seqY = [0]; // A  
      const profileX = createLogProfile(seqX);
      const profileY = createLogProfile(seqY);
      
      const envelope = FullEnvelope(seqX.length, seqY.length, hmm.getNumStates());
      const matrix = new SmideForwardMatrix(hmm, profileX, profileY, envelope);
      
      // Manual calculation:
      // Path S->M->E:  0.97 * 0.1 * 0.01
      // Path S->I->D->E:  0.01 * 0.25 * 0.01 * 0.25 * 0.01
      
      const logForward = matrix.getLogForward();
      expect(logForward).toBeCloseTo(Math.log(0.97 * 0.1 * 0.01 + 0.01 * 0.25 * 0.01 * 0.25 * 0.01), 5);
      
      // Check specific cell values
      const logFMatch = matrix.getLogF(1, 1, SmideStateIndex.SmideStateM);
      expect(logFMatch).toBeCloseTo(Math.log(0.97 * 0.1 / (0.25*0.25)), 5);
    });

    test('should handle longer sequences with mixed purines/pyrimidines', () => {
      // Test: AG -> AG (purine-purine alignments)
      const seqX = [0, 2]; // A, G
      const seqY = [0, 2]; // A, G
      const profileX = createLogProfile(seqX);
      const profileY = createLogProfile(seqY);
      
      const envelope = FullEnvelope(seqX.length, seqY.length, hmm.getNumStates());
      const matrix = new SmideForwardMatrix(hmm, profileX, profileY, envelope);

      // Manual calculation:
      // Path S->M->M->E:        0.97 * 0.1 * 0.97 * 0.1 * 0.01
      // Path S->I->D->M->E:     0.01 * 0.25 * 0.01 * 0.25 * 0.01 * 0.1 * 0.01
      // Path S->M->I->D->E:     0.97 * 0.1 * 0.01 * 0.25 * 0.01 * 0.25 * 0.01
      // Path S->I->M->D->E:     0.01 * 0.25 * 0.01 * 0.15 * 0.01 * 0.25 * 0.01
      // Path S->D->M->I->E:     0.01 * 0.25 * 0.01 * 0.15 * 0.01 * 0.25 * 0.01
      // Path S->I->I->D->D->E:  0.01 * 0.25 * 0.97 * 0.25 * 0.01 * 0.25 * 0.98 * 0.25 * 0.01

      const stay = .97, stay_d = .98, trans = .01, emit_a = .25, emit_g = .25, emit_aa = .1, emit_gg = .1, emit_ag = .15, emit_ga = .15;

      const logForward = matrix.getLogForward();
      expect(logForward).toBeCloseTo(Math.log(
        stay * emit_aa * stay * emit_gg * trans +
        trans * emit_a * trans * emit_a * trans * emit_gg * trans +
        stay * emit_aa * trans * emit_g * trans * emit_g * trans +
        trans * emit_a * trans * emit_ag * trans * emit_g * trans +
        trans * emit_g * trans * emit_ga * trans * emit_a * trans +
        trans * emit_a * stay * emit_g * trans * emit_a * stay_d * emit_g * trans
    ), 5);
      
      // Test traceback
      const mockRng = createMockRng([0.1, 0.1, 0.1, 0.1, 0.1]);
      const result = matrix.traceback(mockRng);
      
      // Most likely path should be all matches
      expect(result.path).toEqual([
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateE
      ]);
    });
  });

  describe('TransposeSmideStatePath', () => {
    it('should correctly reverse time by flipping Insert and Delete states', () => {
      const originalPath: SmideStatePath = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateI,
        SmideStateIndex.SmideStateI,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateE
      ];

      const expectedReversed: SmideStatePath = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateI,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateE
      ];

      const reversedPath = TransposeSmideStatePath(originalPath);
      expect(reversedPath).toEqual(expectedReversed);
    });

    it('should handle path with only Start and End states', () => {
      const path: SmideStatePath = [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateE];
      const reversed = TransposeSmideStatePath(path);
      expect(reversed).toEqual(path);
    });

    it('should handle path with only Match states', () => {
      const path: SmideStatePath = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateE
      ];
      const reversed = TransposeSmideStatePath(path);
      expect(reversed).toEqual(path);
    });

    it('should be its own inverse', () => {
      const originalPath: SmideStatePath = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateI,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateE
      ];

      const doubleReversed = TransposeSmideStatePath(TransposeSmideStatePath(originalPath));
      expect(doubleReversed).toEqual(originalPath);
    });
  });
});
