import {
  SmideStateIndex,
  SmidePairHMM,
  SmideForwardMatrix,
  forwardLikelihoodLinearSpace,
  smideForwardTracebackLinearSpace,
  smideForwardTracebackLinearSpaceWithProvider,
  smideLinearSpaceScoreWithProvider,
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
import { mersenneTwisterRNG, forkRng } from '../rng';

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

    test('should initialize with correct alphabet and state count', async () => {
      expect(hmm.getAlphabet()).toEqual(alphabet);
      expect(hmm.getNumStates()).toBe(5);
    });

    test('should return correct state type function', async () => {
      const stateTypeFunc = hmm.getStateTypeFunction();
      expect(stateTypeFunc(SmideStateIndex.SmideStateS)).toBe(PairHMMStateType.StateTypeS);
      expect(stateTypeFunc(SmideStateIndex.SmideStateM)).toBe(PairHMMStateType.StateTypeM);
      expect(stateTypeFunc(SmideStateIndex.SmideStateI)).toBe(PairHMMStateType.StateTypeI);
      expect(stateTypeFunc(SmideStateIndex.SmideStateD)).toBe(PairHMMStateType.StateTypeD);
      expect(stateTypeFunc(SmideStateIndex.SmideStateE)).toBe(PairHMMStateType.StateTypeE);
    });

    test('should return correct log emission function', async () => {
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

    test('should get and set log transition matrix entries', async () => {
      expect(hmm.getLogTransitionMatrix()[SmideStateIndex.SmideStateS][SmideStateIndex.SmideStateM]).toBeCloseTo(Math.log(0.97), 12);

      hmm.setLogTransitionMatrixEntry(SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateM, Math.log(0.5));
      expect(hmm.getLogTransitionMatrix()[SmideStateIndex.SmideStateS][SmideStateIndex.SmideStateM]).toBeCloseTo(Math.log(0.5), 12);
    });

    test('should get and set log substitution matrix', async () => {
      const subMatrix = hmm.getLogSubstitutionMatrix();
      expect(subMatrix[0][0]).toBeCloseTo(Math.log(0.1), 12);
      expect(subMatrix[0][1]).toBe(-Infinity);

      hmm.setLogSubstitutionMatrixEntry(0, 1, Math.log(0.2));
      expect(hmm.getLogSubstitutionMatrix()[0][1]).toBeCloseTo(Math.log(0.2), 12);
    });

    test('should get and set log insertion/deletion probabilities', async () => {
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

    test('should validate matrix dimensions', async () => {
      expect(() => hmm.setLogSubstitutionMatrix([[0]])).toThrow('Invalid substitution matrix dimensions');
      expect(() => hmm.setLogInsertionProbabilities([0])).toThrow('Invalid insertion probabilities length');
      expect(() => hmm.setLogDeletionProbabilities([0])).toThrow('Invalid deletion probabilities length');
    });
  });

  describe('ComposeSmideStatePaths', () => {
    test('should compose simple paths correctly', async () => {
      const path1 = [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateE];
      const path2 = [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateE];
      const composed = ComposeSmideStatePaths(path1, path2);
      
      expect(composed).toEqual([
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateE
      ]);
    });

    test('should handle insertions in second path', async () => {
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

    test('should handle deletions in first path', async () => {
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

    test('should handle complex composition', async () => {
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
    test('should convert perfect alignment to match states', async () => {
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

    test('should handle insertions', async () => {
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

    test('should handle deletions', async () => {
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

    test('should handle trailing insertions and deletions', async () => {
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

    test('should compute forward probabilities for simple case', async () => {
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

    test('should compute correct forward probability for A->A alignment', async () => {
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

    test('should compute forward probability for purine-purine alignment', async () => {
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

    test('should have lower probability for purine-pyrimidine alignment', async () => {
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

    test('should perform stochastic traceback correctly', async () => {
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

    test('should handle boundary conditions in traceback', async () => {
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

    test('should throw error for out of bounds setLogF', async () => {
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

    test('should calculate specific forward probability manually', async () => {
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

    test('should handle longer sequences with mixed purines/pyrimidines', async () => {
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

    it('both empty: log Forward = log_trans[S → E]', async () => {
      const hmm = createTestHMM();
      const x: LogProfile = [];
      const y: LogProfile = [];
      const env = FullEnvelope(0, 0, hmm.getNumStates());
      const fwd = new SmideForwardMatrix(hmm, x, y, env);
      const expected = expectedLogZ_empty(hmm);
      expect(fwd.getLogForward()).toBeCloseTo(expected, 12);
    });

    it('empty descendant: log Forward = D-cascade + logDelTotal', async () => {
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

    it('empty ancestor: log Forward = I-cascade + logInsTotal', async () => {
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
    it('should correctly reverse time by flipping Insert and Delete states', async () => {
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

    it('should handle path with only Start and End states', async () => {
      const path: SmideStatePath = [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateE];
      const reversed = TransposeSmideStatePath(path);
      expect(reversed).toEqual(path);
    });

    it('should handle path with only Match states', async () => {
      const path: SmideStatePath = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateE
      ];
      const reversed = TransposeSmideStatePath(path);
      expect(reversed).toEqual(path);
    });

    it('should be its own inverse', async () => {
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
      it(`matches the full matrix likelihood for |x|=${seqX.length}, |y|=${seqY.length}`, async () => {
        const x = createLogProfile(seqX);
        const y = createLogProfile(seqY);
        const env = FullEnvelope(seqX.length, seqY.length, hmm.getNumStates());
        const full = new SmideForwardMatrix(hmm, x, y, env).getLogForward();
        const strip = forwardLikelihoodLinearSpace(hmm, x, y, env);
        expect(strip).toBeCloseTo(full, 10);
      });
    }
  });

  describe('smideForwardTracebackLinearSpace (LaTeX §3.5.5)', () => {
    // The linear-space stochastic traceback must draw paths from the SAME
    // conditional posterior as the full-matrix SmideForwardMatrix.traceback,
    // for every memory budget.  `memoryBudget` is a cell count: subrects of
    // ≤budget envelope cells fall back to a one-shot constrained traceback,
    // larger ones are M/D row-cut and recursed (Infinity ⇒ a single base
    // case over the whole rectangle; 1 ⇒ maximal recursion).  A path's
    // sampling probability is path-determined — P(π|F) = pathscore(π)/F(E),
    // independent of how the matrix is decomposed — so (a) both methods must
    // report the same logProb for any path either can produce, and (b) the
    // linear-space sampler must draw π with probability exp(logProb).
    const hmm = createTestHMM();
    // A G C  vs  T A C: a mix of allowed (A·A, G·A, C·C, C·T) and forbidden
    // (A·T, G·T, …) match cells (the test sub-matrix zeroes purine↔pyrimidine),
    // so the pure diagonal is barred and the posterior spreads over many
    // indel-bearing paths — a non-degenerate distribution to match, and it
    // exercises −∞ emission handling.
    const seqX = [0, 2, 1];
    const seqY = [3, 0, 1];
    const x = createLogProfile(seqX);
    const y = createLogProfile(seqY);
    const env = FullEnvelope(seqX.length, seqY.length, hmm.getNumStates());
    const matrix = new SmideForwardMatrix(hmm, x, y, env);
    const N = 6000;

    // Draw N paths; bucket counts + reported logProb keyed by path string.
    const sample = (draw: () => { path: SmideStatePath, logProb: Real }) => {
      const count = new Map<string, number>();
      const lp = new Map<string, Real>();
      for (let n = 0; n < N; n++) {
        const r = draw();
        const key = r.path.join('');
        count.set(key, (count.get(key) ?? 0) + 1);
        lp.set(key, r.logProb);
      }
      return { count, lp };
    };

    // exp(logProb) over the distinct sampled paths is a subset of a valid
    // distribution: it must not exceed 1 (a correct sampler never over-counts
    // mass), and with a peaked-but-spread posterior the sampled subset should
    // capture nearly all of it.  Empirical frequency must track exp(logProb)
    // for every well-populated bucket (the defining contract of the sampler).
    const assertSelfConsistent = (s: { count: Map<string, number>, lp: Map<string, Real> }) => {
      let total = 0;
      for (const v of s.lp.values()) total += Math.exp(v);
      expect(total).toBeLessThanOrEqual(1 + 1e-9);
      expect(total).toBeGreaterThan(0.95);
      for (const [key, n] of s.count) {
        if (n < 50) continue;
        const p = Math.exp(s.lp.get(key)!);
        const se = Math.sqrt(p * (1 - p) / N);
        expect(Math.abs(n / N - p)).toBeLessThan(6 * se);
      }
    };

    it('budget=Infinity (single base case): draws π with probability exp(logProb)', async () => {
      const rng = mersenneTwisterRNG(20260605);
      assertSelfConsistent(sample(() => smideForwardTracebackLinearSpace(hmm, x, y, env, rng, Infinity)));
    });

    it('budget=1 (maximal M/D-cut recursion): draws π with probability exp(logProb)', async () => {
      const rng = mersenneTwisterRNG(20260606);
      assertSelfConsistent(sample(() => smideForwardTracebackLinearSpace(hmm, x, y, env, rng, 1)));
    });

    it('matches the full-matrix traceback: same path-determined logProb and same distribution', async () => {
      const rngFull = mersenneTwisterRNG(101);
      const rngLin = mersenneTwisterRNG(202);
      const full = sample(() => matrix.traceback(rngFull));
      const lin = sample(() => smideForwardTracebackLinearSpace(hmm, x, y, env, rngLin, 1));
      // logProb is a function of the path alone ⇒ identical wherever both
      // methods produced the same path.
      let shared = 0;
      for (const [key, v] of lin.lp) {
        if (full.lp.has(key)) { expect(v).toBeCloseTo(full.lp.get(key)!, 9); shared++; }
      }
      expect(shared).toBeGreaterThan(3);
      // Two-sample chi² over shared, well-populated buckets ⇒ same marginal
      // path distribution (≈1 for a match; fixed seeds ⇒ deterministic).
      const keys = new Set([...full.count.keys(), ...lin.count.keys()]);
      let chi2 = 0, dof = 0;
      for (const key of keys) {
        const a = full.count.get(key) ?? 0;
        const b = lin.count.get(key) ?? 0;
        if (a + b < 25) continue;          // pool only well-populated buckets
        chi2 += (a - b) * (a - b) / (a + b);
        dof++;
      }
      expect(dof).toBeGreaterThan(3);
      expect(chi2 / dof).toBeLessThan(3);
    });

    it('orients the longer axis onto rows (Ly > Lx ⇒ transpose path): matches the full-matrix traceback', async () => {
      // Ancestor shorter than descendant ⇒ the sampler transposes the HMM
      // (swapping the asymmetric I/D lanes), samples on (y, x), and maps the
      // path back.  It must still match the untransposed full-matrix traceback
      // in both marginal distribution and per-path logProb — the end-to-end
      // proof that transposeSmideHMM + the back-map are exact.
      const sx = [0, 2];          // A G          (|x| = 2)
      const sy = [0, 2, 0];       // A G A        (|y| = 3 > |x|)
      // All-purine: every residue can match every other (A·A, A·G, G·A, G·G
      // are all non-zero), so many alignments compete ⇒ a spread distribution
      // both samplers populate, not one dominant path.
      const px = createLogProfile(sx);
      const py = createLogProfile(sy);
      const e = FullEnvelope(sx.length, sy.length, hmm.getNumStates());
      const m = new SmideForwardMatrix(hmm, px, py, e);
      const rngFull = mersenneTwisterRNG(808);
      const rngLin = mersenneTwisterRNG(909);
      const full = sample(() => m.traceback(rngFull));
      const lin = sample(() => smideForwardTracebackLinearSpace(hmm, px, py, e, rngLin, 1));
      assertSelfConsistent(lin);
      // path-determined logProb identical across the two methods
      let shared = 0;
      for (const [key, v] of lin.lp) {
        if (full.lp.has(key)) { expect(v).toBeCloseTo(full.lp.get(key)!, 9); shared++; }
      }
      expect(shared).toBeGreaterThan(3);
      // two-sample chi² ⇒ same marginal path distribution
      const keys = new Set([...full.count.keys(), ...lin.count.keys()]);
      let chi2 = 0, dof = 0;
      for (const key of keys) {
        const a = full.count.get(key) ?? 0;
        const b = lin.count.get(key) ?? 0;
        if (a + b < 25) continue;
        chi2 += (a - b) * (a - b) / (a + b);
        dof++;
      }
      expect(dof).toBeGreaterThan(3);
      expect(chi2 / dof).toBeLessThan(3);
    });

    it('SmideForwardMatrix.traceback dispatches to the linear-space sampler under a finite budget', async () => {
      const rng = mersenneTwisterRNG(505);
      const s = sample(() => matrix.traceback(rng, { memoryBudget: 4 }));
      assertSelfConsistent(s);
      for (const key of s.count.keys()) {
        expect(key.startsWith(String(SmideStateIndex.SmideStateS))).toBe(true);
        expect(key.endsWith(String(SmideStateIndex.SmideStateE))).toBe(true);
      }
    });
  });

  // Detailed-balance-grade SAMPLE-OR-SCORE replay (LaTeX §linspace, "Scoring a
  // path: reverse-cut replay").  These exercise the shared async recursion
  // (smideForwardTracebackLinearSpaceWithProvider / smideLinearSpaceScore
  // WithProvider) on the default CPU (f64) provider — the same recursion the
  // WebGPU f32 provider reuses.  The contract is: the constrained replay of a
  // path is the proposal density the sampler actually used, so (a) scoring a
  // freshly drawn sample returns its own logProb to the last bit, and (b) the
  // density sums to 1 over the full path support — the two facts that make an
  // f32/GPU linear-space traceback a detailed-balance-exact MH proposal.
  describe('linSpaceSampleOrScore — reverse-cut replay density (LaTeX §linspace)', () => {
    const hmm = createTestHMM();
    const M = SmideStateIndex.SmideStateM, I = SmideStateIndex.SmideStateI,
          D = SmideStateIndex.SmideStateD, S = SmideStateIndex.SmideStateS,
          E = SmideStateIndex.SmideStateE;

    // Every geometrically valid SMIDE path S…E over an Lx×Ly rectangle (all
    // monotone lattice walks) — the full support of the sampler.
    const enumeratePaths = (Lx: number, Ly: number): SmideStatePath[] => {
      const out: SmideStatePath[] = [];
      const walk = (i: number, j: number, acc: SmideStateIndex[]) => {
        if (i === Lx && j === Ly) { out.push([S, ...acc, E]); return; }
        if (i < Lx && j < Ly) walk(i + 1, j + 1, [...acc, M]);
        if (j < Ly) walk(i, j + 1, [...acc, I]);
        if (i < Lx) walk(i + 1, j, [...acc, D]);
      };
      walk(0, 0, []);
      return out;
    };

    it('score(π) === the sampler’s reported logProb, every budget (telescoping identity)', async () => {
      const seqX = [0, 2, 1, 3], seqY = [3, 0, 1];   // 4×3, mixed allowed/forbidden cells
      const x = createLogProfile(seqX), y = createLogProfile(seqY);
      const env = FullEnvelope(seqX.length, seqY.length, hmm.getNumStates());
      for (const budget of [Infinity, 4, 1]) {
        const rng = mersenneTwisterRNG(424242);
        for (let n = 0; n < 150; n++) {
          const s = await smideForwardTracebackLinearSpaceWithProvider(hmm, x, y, env, forkRng(rng), budget);
          const scored = await smideLinearSpaceScoreWithProvider(hmm, x, y, env, s.path as SmideStatePath, budget);
          expect(scored).toBeCloseTo(s.logProb, 12);   // CPU f64 ⇒ bit-identical
        }
      }
    });

    it('Σ_π exp(score(π)) === 1 over the full path support, every budget (proper density)', async () => {
      const seqX = [0, 2, 1], seqY = [3, 0];   // 3×2: small enough to enumerate
      const x = createLogProfile(seqX), y = createLogProfile(seqY);
      const env = FullEnvelope(seqX.length, seqY.length, hmm.getNumStates());
      const paths = enumeratePaths(seqX.length, seqY.length);
      for (const budget of [Infinity, 2, 1]) {
        let total = 0;
        for (const p of paths) {
          const lp = await smideLinearSpaceScoreWithProvider(hmm, x, y, env, p, budget);
          if (lp > -Infinity) total += Math.exp(lp);
        }
        expect(total).toBeCloseTo(1, 9);
      }
    });

    it('unreachable paths score −∞ (zero forward–reverse mass)', async () => {
      // D→I is barred (t=0) in the test HMM, so any path with a D immediately
      // followed by I has zero mass and must score −∞.
      const seqX = [0, 2], seqY = [3, 0];
      const x = createLogProfile(seqX), y = createLogProfile(seqY);
      const env = FullEnvelope(seqX.length, seqY.length, hmm.getNumStates());
      const bad: SmideStatePath = [S, D, I, M, E];   // D→I forbidden; D@(1,0), I@(1,1), M@(2,2)
      const lp = await smideLinearSpaceScoreWithProvider(hmm, x, y, env, bad, 1);
      expect(lp).toBe(-Infinity);
    });

    it('provider-based async sampler draws π with probability exp(logProb)', async () => {
      const seqX = [0, 2, 1], seqY = [3, 0, 1];
      const x = createLogProfile(seqX), y = createLogProfile(seqY);
      const env = FullEnvelope(seqX.length, seqY.length, hmm.getNumStates());
      const N = 6000;
      const rng = mersenneTwisterRNG(20260606);
      const count = new Map<string, number>(); const lp = new Map<string, Real>();
      for (let n = 0; n < N; n++) {
        const r = await smideForwardTracebackLinearSpaceWithProvider(hmm, x, y, env, forkRng(rng), 1);
        const key = (r.path as SmideStatePath).join('');
        count.set(key, (count.get(key) ?? 0) + 1); lp.set(key, r.logProb);
      }
      let total = 0; for (const v of lp.values()) total += Math.exp(v);
      expect(total).toBeLessThanOrEqual(1 + 1e-9);
      expect(total).toBeGreaterThan(0.95);
      for (const [key, n] of count) {
        if (n < 50) continue;
        const p = Math.exp(lp.get(key)!); const se = Math.sqrt(p * (1 - p) / N);
        expect(Math.abs(n / N - p)).toBeLessThan(6 * se);
      }
    });

    it('transpose orientation (Ly > Lx): score(π) === sampler logProb', async () => {
      const seqX = [0, 2], seqY = [0, 2, 0];   // Ly > Lx ⇒ the sampler transposes
      const x = createLogProfile(seqX), y = createLogProfile(seqY);
      const env = FullEnvelope(seqX.length, seqY.length, hmm.getNumStates());
      const rng = mersenneTwisterRNG(99);
      for (let n = 0; n < 100; n++) {
        const s = await smideForwardTracebackLinearSpaceWithProvider(hmm, x, y, env, forkRng(rng), 1);
        const scored = await smideLinearSpaceScoreWithProvider(hmm, x, y, env, s.path as SmideStatePath, 1);
        expect(scored).toBeCloseTo(s.logProb, 12);
      }
    });
  });
});
