import {
  SmideStateIndex,
  SmidePairHMM,
  SmideForwardMatrix,
  forwardLikelihoodLinearSpace,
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

  // Test helpers to bridge real-form test fixtures to the log-form HMM API.
  const logOrNinf = (p: number): number => p > 0 ? Math.log(p) : -Infinity;
  const logRow = (row: number[]): number[] => row.map(logOrNinf);
  const setTrans = (h: SmidePairHMM, from: SmideStateIndex, to: SmideStateIndex, p: number) =>
      h.setLogTransitionMatrixEntry(from, to, logOrNinf(p));

  // Helper function to create a SMIDE HMM with low indel probability
  // and purine/pyrimidine-only transitions
  const createTestHMM = (): SmidePairHMM => {
    const hmm = new SmidePairHMM(alphabet);

    const transProb = 0.01;
    const stayProb = 1 - 3 * transProb;

    setTrans(hmm, SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateM, stayProb);
    setTrans(hmm, SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateI, transProb);
    setTrans(hmm, SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateD, transProb);
    setTrans(hmm, SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateE, transProb);

    setTrans(hmm, SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateM, stayProb);
    setTrans(hmm, SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateI, transProb);
    setTrans(hmm, SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateD, transProb);
    setTrans(hmm, SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateE, transProb);

    setTrans(hmm, SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateM, transProb);
    setTrans(hmm, SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateI, stayProb);
    setTrans(hmm, SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateD, transProb);
    setTrans(hmm, SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateE, transProb);

    setTrans(hmm, SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateM, transProb);
    setTrans(hmm, SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateI, 0);
    setTrans(hmm, SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateD, stayProb + transProb);
    setTrans(hmm, SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateE, transProb);

    const subMatrix: Real[][] = [
      [0.1,  0.0,   0.15, 0.0],
      [0.0,  0.175, 0.0,  0.075],
      [0.15, 0.0,   0.1,  0.0],
      [0.0,  0.075, 0.0,  0.175]
    ];
    hmm.setLogSubstitutionMatrix(subMatrix.map(logRow));

    const uniformProb = 0.25;
    const insProbs = [uniformProb, uniformProb, uniformProb, uniformProb];
    const delProbs = [uniformProb, uniformProb, uniformProb, uniformProb];
    hmm.setLogInsertionProbabilities(logRow(insProbs));
    hmm.setLogDeletionProbabilities(logRow(delProbs));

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

    test('should return correct log emission function', () => {
      const logEmit = hmm.getLogEmissionFunction();
      // Log emission: 0 for emit, -Infinity for not emit; for stochastic emit,
      // a log probability < 0.
      expect(logEmit(SmideStateIndex.SmideStateS, null, null)).toBe(0);
      expect(logEmit(SmideStateIndex.SmideStateE, null, null)).toBe(0);
      expect(logEmit(SmideStateIndex.SmideStateS, 0, null)).toBe(-Infinity);

      expect(logEmit(SmideStateIndex.SmideStateM, 0, 0)).toBeCloseTo(Math.log(0.1), 12);
      expect(logEmit(SmideStateIndex.SmideStateM, 0, 2)).toBeCloseTo(Math.log(0.15), 12);
      expect(logEmit(SmideStateIndex.SmideStateM, 0, 1)).toBe(-Infinity);

      expect(logEmit(SmideStateIndex.SmideStateI, null, 0)).toBeCloseTo(Math.log(0.25), 12);
      expect(logEmit(SmideStateIndex.SmideStateI, 0, 0)).toBe(-Infinity);

      expect(logEmit(SmideStateIndex.SmideStateD, 0, null)).toBeCloseTo(Math.log(0.25), 12);
      expect(logEmit(SmideStateIndex.SmideStateD, 0, 0)).toBe(-Infinity);
    });

    test('should get and set log transition matrix entries', () => {
      expect(hmm.getLogTransitionMatrix()[SmideStateIndex.SmideStateS][SmideStateIndex.SmideStateM]).toBeCloseTo(Math.log(0.97), 12);

      hmm.setLogTransitionMatrixEntry(SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateM, Math.log(0.5));
      expect(hmm.getLogTransitionMatrix()[SmideStateIndex.SmideStateS][SmideStateIndex.SmideStateM]).toBeCloseTo(Math.log(0.5), 12);
    });

    test('should get and set log substitution matrix', () => {
      const subMatrix = hmm.getLogSubstitutionMatrix();
      expect(subMatrix[0][0]).toBeCloseTo(Math.log(0.1), 12);
      expect(subMatrix[0][1]).toBe(-Infinity);

      hmm.setLogSubstitutionMatrixEntry(0, 1, Math.log(0.2));
      expect(hmm.getLogSubstitutionMatrix()[0][1]).toBeCloseTo(Math.log(0.2), 12);
    });

    test('should get and set log insertion/deletion probabilities', () => {
      const insLog = hmm.getLogInsertionProbabilities();
      const delLog = hmm.getLogDeletionProbabilities();

      const expected = Math.log(0.25);
      expect(insLog.every(x => Math.abs(x - expected) < 1e-12)).toBe(true);
      expect(delLog.every(x => Math.abs(x - expected) < 1e-12)).toBe(true);

      hmm.setLogInsertionProbability(0, Math.log(0.5));
      hmm.setLogDeletionProbability(0, Math.log(0.6));

      expect(hmm.getLogInsertionProbabilities()[0]).toBeCloseTo(Math.log(0.5), 12);
      expect(hmm.getLogDeletionProbabilities()[0]).toBeCloseTo(Math.log(0.6), 12);
    });

    test('should validate matrix dimensions', () => {
      expect(() => hmm.setLogSubstitutionMatrix([[0]])).toThrow('Invalid substitution matrix dimensions');
      expect(() => hmm.setLogInsertionProbabilities([0])).toThrow('Invalid insertion probabilities length');
      expect(() => hmm.setLogDeletionProbabilities([0])).toThrow('Invalid deletion probabilities length');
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

  describe('SmideForwardMatrix empty-sequence edge cases', () => {
    // These are exactly the cases where subtle off-by-one bugs hide:
    // the index ranges in the Forward recurrence are different at
    // i = 0 (no D transitions can fire), j = 0 (no I transitions can
    // fire), and the (0, 0) cell's S → E shortcut.  Pair-HMM
    // implementations have historically had bugs here that show up
    // only deep into MCMC chains.  Keep these tiny, analytic, and
    // tied to the SMIDE conventions exactly.

    /** Analytic expected log Forward for an empty pair (Lx = Ly = 0).
     *  Only path is S → E. */
    function expectedLogZ_empty(hmm: SmidePairHMM): Real {
      const lt = hmm.getLogTransitionMatrix();
      return lt[SmideStateIndex.SmideStateS][SmideStateIndex.SmideStateE];
    }

    /** Analytic expected log Forward for ancestor-only (Lx > 0, Ly = 0).
     *  Only path is S → D^Lx → E.  Internal log F[Lx, 0, E] = log_trans[S→D] +
     *  (Lx - 1) · log_trans[D→D] + log_trans[D→E]; total adds logDelTotal
     *  (with one-hot x: sum of log_del[x_i]) and logInsTotal = 0. */
    function expectedLogZ_emptyDescendant(hmm: SmidePairHMM, x: LogProfile): Real {
      const lt = hmm.getLogTransitionMatrix();
      const Lx = x.length;
      if (Lx === 0) throw new Error('use expectedLogZ_empty for both-empty');
      let internal = lt[SmideStateIndex.SmideStateS][SmideStateIndex.SmideStateD];
      for (let i = 1; i < Lx; i++) {
        internal += lt[SmideStateIndex.SmideStateD][SmideStateIndex.SmideStateD];
      }
      internal += lt[SmideStateIndex.SmideStateD][SmideStateIndex.SmideStateE];

      // logDelTotal: sum_i logsumexp_k (x[i][k] + log_del[k]).  For
      // one-hot x[i] at symbol s_i, that's log_del[s_i].
      const logEmit = hmm.getLogEmissionFunction();
      const alphSize = hmm.getAlphabet().length;
      let logDelTotal = 0;
      for (let i = 0; i < Lx; i++) {
        // Each row of x is one-hot or a general LogProfile; reduce
        // via the canonical logsumexp.
        let acc = -Infinity;
        for (let k = 0; k < alphSize; k++) {
          const v = x[i][k] + logEmit(SmideStateIndex.SmideStateD, k, null);
          if (v <= -Infinity) continue;
          if (acc <= -Infinity) { acc = v; continue; }
          const m = Math.max(acc, v);
          acc = m + Math.log(Math.exp(acc - m) + Math.exp(v - m));
        }
        logDelTotal += acc;
      }
      return internal + logDelTotal;
    }

    /** Analytic expected log Forward for descendant-only (Lx = 0, Ly > 0).
     *  Symmetric to expectedLogZ_emptyDescendant. */
    function expectedLogZ_emptyAncestor(hmm: SmidePairHMM, y: LogProfile): Real {
      const lt = hmm.getLogTransitionMatrix();
      const Ly = y.length;
      if (Ly === 0) throw new Error('use expectedLogZ_empty for both-empty');
      let internal = lt[SmideStateIndex.SmideStateS][SmideStateIndex.SmideStateI];
      for (let j = 1; j < Ly; j++) {
        internal += lt[SmideStateIndex.SmideStateI][SmideStateIndex.SmideStateI];
      }
      internal += lt[SmideStateIndex.SmideStateI][SmideStateIndex.SmideStateE];

      const logEmit = hmm.getLogEmissionFunction();
      const alphSize = hmm.getAlphabet().length;
      let logInsTotal = 0;
      for (let j = 0; j < Ly; j++) {
        let acc = -Infinity;
        for (let k = 0; k < alphSize; k++) {
          const v = y[j][k] + logEmit(SmideStateIndex.SmideStateI, null, k);
          if (v <= -Infinity) continue;
          if (acc <= -Infinity) { acc = v; continue; }
          const m = Math.max(acc, v);
          acc = m + Math.log(Math.exp(acc - m) + Math.exp(v - m));
        }
        logInsTotal += acc;
      }
      return internal + logInsTotal;
    }

    it('both empty: log Forward = log_trans[S → E]', () => {
      const hmm = createTestHMM();
      const x: LogProfile = [];
      const y: LogProfile = [];
      const env = FullEnvelope(0, 0, hmm.getNumStates());
      const fwd = new SmideForwardMatrix(hmm, x, y, env);
      const expected = expectedLogZ_empty(hmm);
      expect(fwd.getLogForward()).toBeCloseTo(expected, 12);
    });

    it('empty descendant: log Forward = D-cascade + logDelTotal', () => {
      const hmm = createTestHMM();
      const x: LogProfile = createLogProfile([0, 1, 0]); // syms A, C, A
      const y: LogProfile = [];
      const env = FullEnvelope(x.length, 0, hmm.getNumStates());
      const fwd = new SmideForwardMatrix(hmm, x, y, env);
      const expected = expectedLogZ_emptyDescendant(hmm, x);
      expect(fwd.getLogForward()).toBeCloseTo(expected, 12);
      // Sanity: log Forward at (Lx, 0, M) and (Lx, 0, I) must be -∞.
      expect(fwd.getLogF(x.length, 0, SmideStateIndex.SmideStateM)).toBe(-Infinity);
      expect(fwd.getLogF(x.length, 0, SmideStateIndex.SmideStateI)).toBe(-Infinity);
    });

    it('empty ancestor: log Forward = I-cascade + logInsTotal', () => {
      const hmm = createTestHMM();
      const x: LogProfile = [];
      const y: LogProfile = createLogProfile([2, 3]); // syms G, T
      const env = FullEnvelope(0, y.length, hmm.getNumStates());
      const fwd = new SmideForwardMatrix(hmm, x, y, env);
      const expected = expectedLogZ_emptyAncestor(hmm, y);
      expect(fwd.getLogForward()).toBeCloseTo(expected, 12);
      // Sanity: log Forward at (0, Ly, M) and (0, Ly, D) must be -∞.
      expect(fwd.getLogF(0, y.length, SmideStateIndex.SmideStateM)).toBe(-Infinity);
      expect(fwd.getLogF(0, y.length, SmideStateIndex.SmideStateD)).toBe(-Infinity);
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

  describe('forwardLikelihoodLinearSpace (LaTeX §3.5.4)', () => {
    // The rolling-row linear-space Forward likelihood must equal the full
    // O(Lx·Ly) SmideForwardMatrix likelihood exactly (same recurrence,
    // same logSumExp order), including the empty / single-axis boundaries.
    const hmm = createTestHMM();
    const cases: [number[], number[]][] = [
      [[], []],
      [[], [0, 1, 2]],
      [[0, 1, 2], []],
      [[0], [1]],
      [[0, 1], [2, 0, 3]],
      [[0, 1, 2, 3, 0], [1, 2, 3, 0]],
      [[2, 0, 1, 3, 2, 0, 1, 1], [3, 1, 0, 2, 2, 0, 1]],
    ];
    for (const [seqX, seqY] of cases) {
      it(`matches the full matrix likelihood for |x|=${seqX.length}, |y|=${seqY.length}`, () => {
        const x = createLogProfile(seqX);
        const y = createLogProfile(seqY);
        const env = FullEnvelope(seqX.length, seqY.length, hmm.getNumStates());
        const full = new SmideForwardMatrix(hmm, x, y, env).getLogForward();
        const strip = forwardLikelihoodLinearSpace(hmm, x, y, env);
        expect(strip).toBeCloseTo(full, 10);
      });
    }
  });
});
