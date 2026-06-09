import {
  TKF92IndelParams,
  TKF92Params,
  ComputeTKFProbs,
  TKF92JointPairHMM,
  TriadStateIndex,
  TriadStateType,
  TriadStateToSmideStates,
  MidAlphabet,
  MidAlphabetSymIndex,
  TriadHMM,
  TriadElim,
  TriadForwardMatrix,
  SplitTriadPath,
  ComposeTriadPath,
  buildTriadGapHMM,
  TriadGapBlockMatrix,
  logTriadGapBlockProb,
} from '../tkf';
import { DenseRateMatrix } from '../submat';
import { SmideStateIndex, SmideForwardMatrix } from '../smide';
import { createDummyAlphabetMapping } from '../sequence';
import { PairHMMStateType } from '../hmm';
import { logPathTransProb } from '../hmm';
import { LogProfile } from '../felsenstein';
import { FullEnvelope } from '../envelope';
import { Real, Util, logSumExp } from '../mathutil';

describe('TKF92 Model Tests', () => {
  let alphabet: string[];
  let alphabetMapping: any;
  let rateMatrix: DenseRateMatrix;
  let tkf92indelParams: TKF92IndelParams;
  let tkf91indelParams: TKF92IndelParams;
  let tkf92Params: TKF92Params;
  let tkf91Params: TKF92Params;

  beforeEach(() => {
    alphabet = ['A', 'C', 'G', 'T'];
    alphabetMapping = createDummyAlphabetMapping(alphabet);
    
    // Create a simple rate matrix
    rateMatrix = new DenseRateMatrix(alphabetMapping);
    rateMatrix.setRate(0, 1, 0.1); // A->C
    rateMatrix.setRate(0, 2, 0.2); // A->G
    rateMatrix.setRate(0, 3, 0.3); // A->T
    rateMatrix.setRate(1, 0, 0.1); // C->A
    rateMatrix.setRate(1, 2, 0.4); // C->G
    rateMatrix.setRate(1, 3, 0.2); // C->T
    rateMatrix.setRate(2, 0, 0.2); // G->A
    rateMatrix.setRate(2, 1, 0.4); // G->C
    rateMatrix.setRate(2, 3, 0.1); // G->T
    rateMatrix.setRate(3, 0, 0.3); // T->A
    rateMatrix.setRate(3, 1, 0.2); // T->C
    rateMatrix.setRate(3, 2, 0.1); // T->G
    rateMatrix.setNegativeDiagonal();

    tkf92indelParams = {
      lambda: 0.1,
      mu: 0.2,
      r: 0.5
    };

    tkf91indelParams = {
      lambda: 0.1,
      mu: 0.2,
      r: 0
    };

    tkf92Params = {
      sub: rateMatrix,
      indel: tkf92indelParams
    };

    tkf91Params = {
      sub: rateMatrix,
      indel: tkf91indelParams
    };
  });

  describe('ComputeTKFProbs', () => {
    it('should compute TKF probabilities correctly', async () => {
      const t = 1.0;
      const probs = ComputeTKFProbs(tkf92Params, t);

      expect(probs.alpha).toBeCloseTo(Math.exp(-tkf92indelParams.mu * t));
      expect(probs.kappa).toBeCloseTo(tkf92indelParams.lambda / tkf92indelParams.mu);
      expect(probs.nu).toBeCloseTo(tkf92indelParams.r + (1 - tkf92indelParams.r) * (tkf92indelParams.lambda / tkf92indelParams.mu));
      expect(probs.alphabet).toEqual(alphabet);
      expect(probs.pi).toHaveLength(alphabet.length);
      expect(probs.exp_Qt).toHaveLength(alphabet.length);
    });

    it('should have valid probability values', async () => {
      const t = 0.5;
      const probs = ComputeTKFProbs(tkf92Params, t);

      expect(probs.alpha).toBeGreaterThanOrEqual(0);
      expect(probs.alpha).toBeLessThanOrEqual(1);
      expect(probs.beta).toBeGreaterThanOrEqual(0);
      expect(probs.beta).toBeLessThanOrEqual(1);
      expect(probs.gamma).toBeGreaterThanOrEqual(0);
      expect(probs.gamma).toBeLessThanOrEqual(1);
      expect(probs.kappa).toBeGreaterThan(0);
      expect(probs.nu).toBeGreaterThan(0);
    });

    // Regression test for the iter-16629 stall (2026-05-24): BranchSliding
    // can drive a branch length to ~1e-15.  At that t, mu*t is below
    // ulp(1.0), so exp(-mu*t) rounds to 1.0 exactly; the formula then
    // produces gamma = 1 - 0/0 = NaN, which propagates into the triad
    // HMM transition matrix and traps TriadRestoreNullState in its
    // Geometric(1-q) sampling loop with q = NaN.
    //
    // The fix is to substitute the L'Hopital limits (gamma → 0 as
    // t → 0, beta → 0 as t → 0).  Test that ComputeTKFProbs returns
    // finite values across the full t spectrum: 0, tiny, normal, huge.
    it('returns finite gamma and beta across the full t spectrum', async () => {
      const ts = [0, 1e-300, 1e-200, 1e-100, 1e-50, 1e-20, 1e-15, 1e-10, 1e-5,
                  0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0];
      for (const t of ts) {
        const probs = ComputeTKFProbs(tkf92Params, t);
        expect(Number.isFinite(probs.alpha)).toBe(true);
        expect(Number.isFinite(probs.beta)).toBe(true);
        expect(Number.isFinite(probs.gamma)).toBe(true);
        expect(probs.alpha).toBeGreaterThanOrEqual(0);
        expect(probs.alpha).toBeLessThanOrEqual(1);
        expect(probs.beta).toBeGreaterThanOrEqual(0);
        expect(probs.beta).toBeLessThanOrEqual(1);
        expect(probs.gamma).toBeGreaterThanOrEqual(0);
        expect(probs.gamma).toBeLessThanOrEqual(1);
      }
    });

    it('beta and gamma match their L\'Hopital limits at t → 0 and t → ∞', async () => {
      const kappa = tkf92indelParams.lambda / tkf92indelParams.mu;

      // t = 0 exactly: limits hit on the dot.
      const at_zero = ComputeTKFProbs(tkf92Params, 0);
      expect(at_zero.beta).toBe(0);
      expect(at_zero.gamma).toBe(0);

      // t very small but nonzero: limits approached, both at most O(t).
      // Pre-fix, this regime hit alpha = 1.0 exactly (mu*t < ulp(1)),
      // forcing gamma = 1 − 0/0 = NaN; post-fix the limit substitutes.
      const at_tiny = ComputeTKFProbs(tkf92Params, 1e-15);
      expect(Number.isFinite(at_tiny.beta)).toBe(true);
      expect(Number.isFinite(at_tiny.gamma)).toBe(true);
      expect(at_tiny.beta).toBeLessThan(1e-14);  // O(λt)
      expect(at_tiny.gamma).toBeLessThan(1e-14); // O(t) too

      // t → ∞ limit: beta → kappa, gamma → 0.  (alpha = exp(-mu*t)
      // underflows to 0 in float64 when mu*t > ~745.)
      const at_huge = ComputeTKFProbs(tkf92Params, 1e6);
      expect(at_huge.alpha).toBe(0);
      expect(at_huge.beta).toBeCloseTo(kappa, 10);
      expect(at_huge.gamma).toBe(0);
    });
  });

  describe('TKF92JointPairHMM', () => {
    it('should create a valid joint pair HMM', async () => {
      const t = 1.0;
      const jointHMM = new TKF92JointPairHMM(tkf92Params, t);

      expect(jointHMM.getNumStates()).toBe(5);
      expect(jointHMM.getAlphabet()).toEqual(alphabet);
      
      const transMatrix = jointHMM.getLogTransitionMatrix().map(row => row.map(Math.exp));
      expect(transMatrix).toHaveLength(5);
      expect(transMatrix[0]).toHaveLength(5);
      
      // Check that probabilities are valid
      for (let i = 0; i < 4; i++) {
        for (let j = 1; j < 5; j++) {
          expect(transMatrix[i][j]).toBeGreaterThan(0);
          expect(transMatrix[i][j]).toBeLessThan(1);
        }
      }
      for (let i = 0; i < 5; i++) {
        expect(transMatrix[i][0]).toBe(0);  // transitions to start state
        expect(transMatrix[4][i]).toBe(0);  // transitions from end state
      }
    });
  });

  // The 6-state TKF92 conditional pair HMM was removed in the strip-J
  // refactor (June 2026).  Its role is filled by the boundary-preserving
  // TKF92 triad construction (TKF91 base + r-correction); see
  // doc/proposals/triad-strip-J.md.

  describe('TriadStateType', () => {
    it('should correctly classify triad states', async () => {
      expect(TriadStateType(TriadStateIndex.SS)).toBe(PairHMMStateType.StateTypeS);
      expect(TriadStateType(TriadStateIndex.EE)).toBe(PairHMMStateType.StateTypeE);
      expect(TriadStateType(TriadStateIndex.MM)).toBe(PairHMMStateType.StateTypeM);
      expect(TriadStateType(TriadStateIndex.sI)).toBe(PairHMMStateType.StateTypeI);
      expect(TriadStateType(TriadStateIndex.mI)).toBe(PairHMMStateType.StateTypeI);
      expect(TriadStateType(TriadStateIndex.IM)).toBe(PairHMMStateType.StateTypeI);
      expect(TriadStateType(TriadStateIndex.iI)).toBe(PairHMMStateType.StateTypeI);
      expect(TriadStateType(TriadStateIndex.MD)).toBe(PairHMMStateType.StateTypeD);
      expect(TriadStateType(TriadStateIndex.ID)).toBe(PairHMMStateType.StateTypeN);
      expect(TriadStateType(TriadStateIndex.Ds)).toBe(PairHMMStateType.StateTypeD);
      expect(TriadStateType(TriadStateIndex.Dm)).toBe(PairHMMStateType.StateTypeD);
      expect(TriadStateType(TriadStateIndex.Di)).toBe(PairHMMStateType.StateTypeD);
      expect(TriadStateType(TriadStateIndex.Dd)).toBe(PairHMMStateType.StateTypeD);
    });
  });

  describe('TriadStateToSmideStates', () => {
    it('should correctly decompose triad states', async () => {
      expect(TriadStateToSmideStates(TriadStateIndex.SS)).toEqual([SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateS]);
      expect(TriadStateToSmideStates(TriadStateIndex.MM)).toEqual([SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateM]);
      expect(TriadStateToSmideStates(TriadStateIndex.sI)).toEqual([SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateI]);
      expect(TriadStateToSmideStates(TriadStateIndex.mI)).toEqual([SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateI]);
      expect(TriadStateToSmideStates(TriadStateIndex.IM)).toEqual([SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateM]);
      expect(TriadStateToSmideStates(TriadStateIndex.iI)).toEqual([SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateI]);
      expect(TriadStateToSmideStates(TriadStateIndex.MD)).toEqual([SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateD]);
      expect(TriadStateToSmideStates(TriadStateIndex.ID)).toEqual([SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateD]);
      expect(TriadStateToSmideStates(TriadStateIndex.Ds)).toEqual([SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateS]);
      expect(TriadStateToSmideStates(TriadStateIndex.Dm)).toEqual([SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateM]);
      expect(TriadStateToSmideStates(TriadStateIndex.Di)).toEqual([SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateI]);
      expect(TriadStateToSmideStates(TriadStateIndex.Dd)).toEqual([SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateD]);
      expect(TriadStateToSmideStates(TriadStateIndex.EE)).toEqual([SmideStateIndex.SmideStateE, SmideStateIndex.SmideStateE]);
    });
  });

  describe('MidAlphabet', () => {
    it('should have correct alphabet', async () => {
      expect(MidAlphabet).toEqual(['N', 'M', 'I', 'D']);
    });

    it('should have correct symbol indices', async () => {
      expect(MidAlphabetSymIndex.M).toBe(1);
      expect(MidAlphabetSymIndex.I).toBe(2);
      expect(MidAlphabetSymIndex.D).toBe(3);
    });
  });

  describe('TriadHMM', () => {
    let triadHMM: TriadHMM;

    beforeEach(() => {
      triadHMM = new TriadHMM(tkf92Params, 0.5, 0.3);
    });

    it('should create a valid triad HMM', async () => {
      // 13 states after strip-J: SS, sI, MM, mI, MD, IM, iI, ID, Ds,
      // Dm, Di, Dd, EE.
      expect(triadHMM.getNumStates()).toBe(13);
      expect(triadHMM.getAlphabet()).toEqual(MidAlphabet);

      const transMatrix = triadHMM.getLogTransitionMatrix().map(row => row.map(Math.exp));
      expect(transMatrix).toHaveLength(13);
      expect(transMatrix[0]).toHaveLength(13);

      // Check that probabilities are valid
      for (let i = 0; i < 13; i++) {
        for (let j = 0; j < 13; j++) {
          expect(transMatrix[i][j]).toBeGreaterThanOrEqual(0);
          expect(transMatrix[i][j]).toBeLessThanOrEqual(1);
        }
      }
    });

    it('should have correct log emission function', async () => {
      // Log-form emit: 0 means emit (real prob 1), -Infinity means not emit.
      const emit = triadHMM.getLogEmissionFunction();

      expect(emit(TriadStateIndex.SS, null, null)).toBe(0);
      expect(emit(TriadStateIndex.SS, null, MidAlphabetSymIndex.M)).toBe(-Infinity);
      expect(emit(TriadStateIndex.EE, null, null)).toBe(0);
      expect(emit(TriadStateIndex.EE, null, MidAlphabetSymIndex.M)).toBe(-Infinity);

      expect(emit(TriadStateIndex.MM, null, MidAlphabetSymIndex.M)).toBe(0);
      expect(emit(TriadStateIndex.MM, null, MidAlphabetSymIndex.I)).toBe(-Infinity);
      expect(emit(TriadStateIndex.MM, null, MidAlphabetSymIndex.D)).toBe(-Infinity);

      expect(emit(TriadStateIndex.sI, null, MidAlphabetSymIndex.I)).toBe(0);
      expect(emit(TriadStateIndex.mI, null, MidAlphabetSymIndex.I)).toBe(0);
      expect(emit(TriadStateIndex.IM, null, MidAlphabetSymIndex.I)).toBe(0);
      expect(emit(TriadStateIndex.iI, null, MidAlphabetSymIndex.I)).toBe(0);

      expect(emit(TriadStateIndex.MD, null, MidAlphabetSymIndex.D)).toBe(0);
      expect(emit(TriadStateIndex.Ds, null, MidAlphabetSymIndex.D)).toBe(0);
      expect(emit(TriadStateIndex.Dm, null, MidAlphabetSymIndex.D)).toBe(0);
      expect(emit(TriadStateIndex.Di, null, MidAlphabetSymIndex.D)).toBe(0);
      expect(emit(TriadStateIndex.Dd, null, MidAlphabetSymIndex.D)).toBe(0);
    });
  });

  describe('TriadElim', () => {
    let triadHMM: TriadHMM;
    let elimHMM: TriadHMM;

    beforeEach(() => {
      triadHMM = new TriadHMM(tkf92Params, 0.5, 0.3);
      elimHMM = TriadElim(triadHMM);
    });

    it('should eliminate null state transitions', async () => {
      const transMatrix = elimHMM.getLogTransitionMatrix().map(row => row.map(Math.exp));
      const INSDEL = TriadStateIndex.ID;

      // No transitions into or out of INSDEL
      for (let i = 0; i < 13; i++) {
        expect(transMatrix[i][INSDEL]).toBe(0);
        expect(transMatrix[INSDEL][i]).toBe(0);
      }
    });

    it('should preserve valid transition probabilities', async () => {
      const transMatrix = elimHMM.getLogTransitionMatrix().map(row => row.map(Math.exp));
      for (let i = 0; i < 13; i++) {
        for (let j = 0; j < 13; j++) {
          expect(transMatrix[i][j]).toBeGreaterThanOrEqual(0);
          expect(transMatrix[i][j]).toBeLessThanOrEqual(1);
        }
      }
    });
  });

  describe('SplitTriadPath', () => {
    it('should correctly split a simple triad path', async () => {
      const triadPath: TriadStateIndex[] = [
        TriadStateIndex.SS,
        TriadStateIndex.MM,
        TriadStateIndex.MM,
        TriadStateIndex.EE
      ];

      const [path1, path2] = SplitTriadPath(triadPath);

      expect(path1).toEqual([
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateE
      ]);

      expect(path2).toEqual([
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateE
      ]);
    });

    it('should handle complex triad paths with inserts and deletes', async () => {
      const triadPath: TriadStateIndex[] = [
        TriadStateIndex.SS,
        TriadStateIndex.sI,
        TriadStateIndex.IM,
        TriadStateIndex.Dm,
        TriadStateIndex.MD,
        TriadStateIndex.Dd,
        TriadStateIndex.Dd,
        TriadStateIndex.EE
      ];

      const [path1, path2] = SplitTriadPath(triadPath);

      expect(path1).toEqual([
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateI,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateE
      ]);

      // path2 is now 5-state SMIDE (no J distinction).  sI contributes
      // an I; IM/Dm contribute M; MD/Dd contribute D; EE contributes E.
      expect(path2).toEqual([
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateI,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateE
      ]);
    });
  });

  describe('ComposeTriadPath', () => {
    it('should correctly compose simple joint/cond paths', async () => {
      const path1: SmideStateIndex[] = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateI,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateE
      ];

      // path2 is 5-state SMIDE; the I before the first M/D maps to sI.
      const path2: SmideStateIndex[] = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateI,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateE
      ];

      const triadPath = ComposeTriadPath(path1, path2);

      expect(triadPath).toEqual([
        TriadStateIndex.SS,
        TriadStateIndex.sI,
        TriadStateIndex.IM,
        TriadStateIndex.Dm,
        TriadStateIndex.MD,
        TriadStateIndex.Dd,
        TriadStateIndex.Dd,
        TriadStateIndex.EE
      ]);
    });

    it('should handle insertions correctly', async () => {
      const path1: SmideStateIndex[] = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateE
      ];

      const path2: SmideStateIndex[] = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateI,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateE
      ];

      const triadPath = ComposeTriadPath(path1, path2);

      expect(triadPath).toEqual([
        TriadStateIndex.SS,
        TriadStateIndex.sI,
        TriadStateIndex.MM,
        TriadStateIndex.EE
      ]);
    });

    it('should handle a valid decomposable path', async () => {
      const originalPath: TriadStateIndex[] = [
        TriadStateIndex.SS,
        TriadStateIndex.MM,
        TriadStateIndex.mI,
        TriadStateIndex.MM,
        TriadStateIndex.EE
      ];

      const [path1, path2] = SplitTriadPath(originalPath);
      const reconstructed = ComposeTriadPath(path1, path2);

      expect(reconstructed).toEqual(originalPath);
    });
  });

  describe('TriadForwardMatrix', () => {
    let elimHMM: TriadHMM;

    beforeEach(() => {
      const triadHMM = new TriadHMM(tkf92Params, 0.5, 0.3);
      elimHMM = TriadElim(triadHMM);
    });

    it('should compute forward probabilities correctly', async () => {
      const output: MidAlphabetSymIndex[] = [
        MidAlphabetSymIndex.M,
        MidAlphabetSymIndex.M
      ];
      const trans = elimHMM.getLogTransitionMatrix().map(row => row.map(Math.exp));

      const matrix = new TriadForwardMatrix(elimHMM, output);

      expect(matrix.logF).toHaveLength(output.length + 1);
      expect(matrix.logF[0]).toHaveLength(13);

      expect(matrix.logF[0][TriadStateIndex.SS]).toBe(0);

      const expectedLogLike = Math.log(trans[TriadStateIndex.SS][TriadStateIndex.MM] * trans[TriadStateIndex.MM][TriadStateIndex.MM] * trans[TriadStateIndex.MM][TriadStateIndex.EE]);
      expect(matrix.logF[output.length][TriadStateIndex.EE]).toBeCloseTo(expectedLogLike);
    });

    it('should support traceback', async () => {
      const output: MidAlphabetSymIndex[] = [
        MidAlphabetSymIndex.M,
        MidAlphabetSymIndex.M
      ];
      const matrix = new TriadForwardMatrix(elimHMM, output);
      const mockRng = () => 0.5;
      const result = matrix.traceback(mockRng);
      expect(result.path).toHaveLength(output.length + 2);
      expect(result.path[0]).toBe(TriadStateIndex.SS);
      expect(result.path[result.path.length - 1]).toBe(TriadStateIndex.EE);
      expect(typeof result.logProb).toBe('number');
    });
  });

  describe('TKF91 triad reduces to direct joint pair HMM', () => {
    // At r=0 (TKF91) the boundary-preserving r-correction is the identity;
    // the 13-state triad transition probabilities are exactly the products
    // of TKF91 joint × TKF91 cond entries.  Marginalising out the middle
    // node should reproduce P(α-β) directly under joint(t1+t2).
    it('matches direct joint(t1+t2) likelihood at r=0', async () => {
      const t1 = 0.3;
      const t2 = 0.2;
      const totalTime = t1 + t2;

      const shortSequence: MidAlphabetSymIndex[] = [
        MidAlphabetSymIndex.M,
        MidAlphabetSymIndex.M,
      ];

      function check(params: TKF92Params, midSequence: MidAlphabetSymIndex[], tol: number) {
        const triadHMM = new TriadHMM(params, t1, t2);
        const elimHMM = TriadElim(triadHMM);
        const jointHMM_ac = new TKF92JointPairHMM(params, totalTime);

        const acPath = [SmideStateIndex.SmideStateS]
          .concat(midSequence.map(s => (s as number) as SmideStateIndex))
          .concat([SmideStateIndex.SmideStateE]);
        const acPathLogProb = logPathTransProb(jointHMM_ac, acPath);

        const forwardMatrix = new TriadForwardMatrix(elimHMM, midSequence);
        const triadLogProb = forwardMatrix.logF[midSequence.length][TriadStateIndex.EE];

        expect(acPathLogProb).toBeGreaterThan(-Infinity);
        expect(Math.abs(acPathLogProb - triadLogProb)).toBeLessThanOrEqual(tol);
      }

      // At r=0 the marginalisation property of the 13-state triad
      // (sum out middle node = direct joint) should be exact.
      check(tkf91Params, shortSequence, 1e-9);
    });
  });

  describe('Additional Utility Functions', () => {
    it('should handle edge cases in SplitTriadPath', async () => {
      const emptyPath: TriadStateIndex[] = [];
      const [path1, path2] = SplitTriadPath(emptyPath);
      expect(path1).toEqual([]);
      expect(path2).toEqual([]);
    });

    it('should handle minimal paths in ComposeTriadPath', async () => {
      const minPath1: SmideStateIndex[] = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateE
      ];
      const minPath2: SmideStateIndex[] = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateE
      ];

      const result = ComposeTriadPath(minPath1, minPath2);
      expect(result).toEqual([
        TriadStateIndex.SS,
        TriadStateIndex.EE
      ]);
    });

    it('should validate triad state types are consistent', async () => {
      // Test that all triad states map to valid PairHMM state types
      for (let i = 0; i < 13; i++) {
        const stateType = TriadStateType(i as TriadStateIndex);
        expect([
          PairHMMStateType.StateTypeS,
          PairHMMStateType.StateTypeM,
          PairHMMStateType.StateTypeI,
          PairHMMStateType.StateTypeD,
          PairHMMStateType.StateTypeN,
          PairHMMStateType.StateTypeE
        ]).toContain(stateType);
      }
    });

    it('should validate triad state decomposition is complete', async () => {
      // Test that all triad states can be decomposed to SMIDE states
      for (let i = 0; i < 13; i++) {
        const [state1, state2] = TriadStateToSmideStates(i as TriadStateIndex);
        expect([
          SmideStateIndex.SmideStateS,
          SmideStateIndex.SmideStateM,
          SmideStateIndex.SmideStateI,
          SmideStateIndex.SmideStateD,
          SmideStateIndex.SmideStateE
        ]).toContain(state1);
        expect([
          SmideStateIndex.SmideStateS,
          SmideStateIndex.SmideStateM,
          SmideStateIndex.SmideStateI,
          SmideStateIndex.SmideStateD,
          SmideStateIndex.SmideStateE
        ]).toContain(state2);
      }
    });
  });

  describe('Jukes-Cantor Forward Matrix vs Manual Enumeration', () => {
    it('should match manually enumerated path probabilities for AC->CG', async () => {
      // Set up Jukes-Cantor substitution model
      const alpha = 0.1; // substitution rate
      const t = 0.5; // evolutionary time
      
      const jcMatrix = new DenseRateMatrix(alphabetMapping);
      // Set all off-diagonal rates to alpha
      for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) {
          if (i !== j) {
            jcMatrix.setRate(i, j, alpha);
          }
        }
      }
      jcMatrix.setNegativeDiagonal();
      
      // Create TKF parameters with JC substitution model
      const jcTkfParams: TKF92Params = {
        sub: jcMatrix,
        indel: tkf92indelParams
      };
      
      // Compute TKF probabilities
      const tkfProbs = ComputeTKFProbs(jcTkfParams, t);
      
      // Create joint pair HMM
      const jointHMM = new TKF92JointPairHMM(jcTkfParams, t);
      
      // Jukes-Cantor probabilities
      const expTerm = Math.exp(-4 * alpha * t);
      const pDiag = 0.25 + 0.75 * expTerm;  // P(same nucleotide)
      const pOffDiag = 0.25 - 0.25 * expTerm;  // P(different nucleotide)
      
      // Sequences: ancestor AC, descendant CG
      // A=0, C=1, G=2, T=3
      const ancestorProf: LogProfile = [
        [0, -Infinity, -Infinity, -Infinity],  // Position 0: A
        [-Infinity, 0, -Infinity, -Infinity]   // Position 1: C
      ];
      const ancestorSeq = [0, 1]; // AC
      
      const descendantProf: LogProfile = [
        [-Infinity, 0, -Infinity, -Infinity],  // Position 0: C
        [-Infinity, -Infinity, 0, -Infinity]   // Position 1: G
      ];
      const descendantSeq = [1, 2]; // CG
      
      // Compute forward matrix probability
      const envelope = FullEnvelope(ancestorProf.length, descendantProf.length, jointHMM.getNumStates());
      const forwardMatrix = new SmideForwardMatrix(jointHMM, ancestorProf, descendantProf, envelope);
      const forwardLogProb = forwardMatrix.getLogForward();
      
      // Manual enumeration of all possible state paths for length-2 sequences
      const paths = [
        'SMME',    // S -> M -> M -> E
        'SMIDE',   // S -> M -> I -> D -> E  
        'SMDIE',   // S -> M -> D -> I -> E
        'SIDME',   // S -> I -> D -> M -> E
        'SDIME',   // S -> D -> I -> M -> E
        'SIMDE',   // S -> I -> M -> D -> E
        'SDMIE',   // S -> D -> M -> I -> E
        'SIIDDE',  // S -> I -> I -> D -> D -> E
        'SDDIIE',  // S -> D -> D -> I -> I -> E
        'SIDDIE',  // S -> I -> D -> D -> I -> E
        'SDIIDE',  // S -> D -> I -> I -> D -> E
        'SIDIDE',  // S -> I -> D -> I -> D -> E
        'SDIDIE'   // S -> D -> I -> D -> I -> E
      ];
      
      const manualLogProbs: Real[] = [];
      
      for (const pathStr of paths) {
        let logProb = 0;
        
        // Convert path string to state indices
        const stateSeq = pathStr.split('').map(c => {
          switch (c) {
            case 'S': return SmideStateIndex.SmideStateS;
            case 'M': return SmideStateIndex.SmideStateM;
            case 'I': return SmideStateIndex.SmideStateI;
            case 'D': return SmideStateIndex.SmideStateD;
            case 'E': return SmideStateIndex.SmideStateE;
            default: throw new Error(`Unknown state: ${c}`);
          }
        });
        
        // Calculate transition probabilities using TKF probabilities
        const transMatrix = jointHMM.getLogTransitionMatrix().map(row => row.map(Math.exp));
        for (let i = 0; i < stateSeq.length - 1; i++) {
          logProb += Util.log(transMatrix[stateSeq[i]][stateSeq[i + 1]]);
        }
        
        // Calculate emission probabilities based on path
        let ancPos = 0, descPos = 0;
        
        for (let i = 1; i < stateSeq.length - 1; i++) { // Skip S and E states
          const state = stateSeq[i];
          
          switch (state) {
            case SmideStateIndex.SmideStateM:
              // Match: emit both ancestor and descendant symbols
              const ancSym = ancestorSeq[ancPos];
              const descSym = descendantSeq[descPos];
              
              // Use manually computed probabilities
              const emitProb = (ancSym === descSym ? pDiag : pOffDiag) / 4;
              logProb += Util.log(emitProb);
              
              ancPos++;
              descPos++;
              break;
              
            case SmideStateIndex.SmideStateI:
              logProb += Util.log(0.25);
              descPos++;
              break;
              
            case SmideStateIndex.SmideStateD:
              logProb += Util.log(0.25); 
              ancPos++;
              break;
          }
        }
        
        manualLogProbs.push(logProb);
      }
      
      // Sum all path probabilities in log space
      const manualTotalLogProb = logSumExp(manualLogProbs);
      
      // Compare forward matrix result with manual enumeration
      // They should match within numerical precision
      expect(forwardLogProb).toBeCloseTo(manualTotalLogProb, 10);
    });
  });

  describe('TriadGapHMM and TriadGapBlockMatrix', () => {
    function makeTriad(t1: Real, t2: Real): TriadHMM {
      return new TriadHMM(tkf92Params, t1, t2);
    }

    it('builds a numerator gap HMM with the expected non-anchor states', async () => {
      const triad = makeTriad(0.5, 0.5);
      const anchorSet: ReadonlySet<TriadStateIndex> = new Set([
        TriadStateIndex.MM, TriadStateIndex.MD, TriadStateIndex.IM, TriadStateIndex.ID,
      ]);
      const gapHMM = buildTriadGapHMM(triad, anchorSet, TriadStateIndex.SS, TriadStateIndex.EE);
      // Gap states (post strip-J): sI, mI, iI, Ds, Dm, Di, Dd (7 states);
      // plus S^gap and E^gap = 9 states.
      expect(gapHMM.numStates).toBe(9);
      expect(gapHMM.gapStates.sort()).toEqual([
        TriadStateIndex.sI, TriadStateIndex.mI, TriadStateIndex.iI,
        TriadStateIndex.Ds, TriadStateIndex.Dm, TriadStateIndex.Di, TriadStateIndex.Dd,
      ].sort());
    });

    it('builds a denominator gap HMM that promotes MD, IM, and ID-eliminated to gap states', async () => {
      const triad = makeTriad(0.5, 0.5);
      const anchorSet: ReadonlySet<TriadStateIndex> = new Set([TriadStateIndex.MM]);
      const gapHMM = buildTriadGapHMM(triad, anchorSet, TriadStateIndex.SS, TriadStateIndex.EE);
      // ID is null so eliminated by Schur, leaving:
      //   sI, mI, iI, MD, IM, Ds, Dm, Di, Dd  (9 emitting gap states)
      // plus S^gap and E^gap = 11 states.
      expect(gapHMM.numStates).toBe(11);
      expect(gapHMM.gapStates).toContain(TriadStateIndex.MD);
      expect(gapHMM.gapStates).toContain(TriadStateIndex.IM);
      expect(gapHMM.gapStates).not.toContain(TriadStateIndex.ID);
    });

    it('TriadGapBlockMatrix(d=0, s=0) equals the no-gap S^gap -> E^gap transition', async () => {
      const triad = makeTriad(0.5, 0.5);
      // With ID in the anchor set, buildTriadGapHMM does NOT Schur-eliminate
      // ID, so the (0, 0) block probability equals t[MM][MM] in the original
      // (un-eliminated) triad.
      const anchorSet: ReadonlySet<TriadStateIndex> = new Set([
        TriadStateIndex.MM, TriadStateIndex.MD, TriadStateIndex.IM, TriadStateIndex.ID,
      ]);
      const gapHMM = buildTriadGapHMM(triad, anchorSet, TriadStateIndex.MM, TriadStateIndex.MM);
      const mat = new TriadGapBlockMatrix(gapHMM, 0, 0);
      const direct = Util.log(triad.getLogTransitionMatrix().map(row => row.map(Math.exp))[TriadStateIndex.MM][TriadStateIndex.MM]);
      expect(mat.getLogProb(0, 0)).toBeCloseTo(direct, 12);
    });

    it('TriadGapBlockMatrix(d=2, s=0) sums over D-only paths in the un-eliminated triad', async () => {
      // For an MM -> MM block of size (d=2, s=0), the gap-block sum equals
      // the marginal over MM -> X1 -> X2 -> MM where each Xi is a D-emitting
      // gap state in the un-eliminated triad (since ID is itself an anchor
      // for the numerator anchor set, no Schur elimination happens).
      const triad = makeTriad(0.5, 0.5);
      const t = triad.getLogTransitionMatrix().map(row => row.map(Math.exp));
      const MM = TriadStateIndex.MM;
      const dStates = [TriadStateIndex.Ds, TriadStateIndex.Dm, TriadStateIndex.Di, TriadStateIndex.Dd];

      let directProb = 0;
      for (const x1 of dStates) {
        for (const x2 of dStates) {
          directProb += t[MM][x1] * t[x1][x2] * t[x2][MM];
        }
      }
      const directLog = Util.log(directProb);

      const anchorSet: ReadonlySet<TriadStateIndex> = new Set([
        TriadStateIndex.MM, TriadStateIndex.MD, TriadStateIndex.IM, TriadStateIndex.ID,
      ]);
      const blockLog = logTriadGapBlockProb(triad, anchorSet, MM, MM, 2, 0);
      expect(blockLog).toBeCloseTo(directLog, 10);
    });

    it('TriadGapBlockMatrix is reusable across many (d, s) values', async () => {
      const triad = makeTriad(0.5, 0.5);
      const anchorSet: ReadonlySet<TriadStateIndex> = new Set([
        TriadStateIndex.MM, TriadStateIndex.MD, TriadStateIndex.IM, TriadStateIndex.ID,
      ]);
      const gapHMM = buildTriadGapHMM(triad, anchorSet, TriadStateIndex.MM, TriadStateIndex.MM);
      const mat = new TriadGapBlockMatrix(gapHMM, 3, 3);
      // Each (d, s) lookup is O(1) and consistent with a freshly built matrix.
      for (let d = 0; d <= 3; d++) {
        for (let s = 0; s <= 3; s++) {
          const cached = mat.getLogProb(d, s);
          const fresh = logTriadGapBlockProb(
            triad, anchorSet, TriadStateIndex.MM, TriadStateIndex.MM, d, s);
          expect(cached).toBeCloseTo(fresh, 12);
        }
      }
    });
  });
});
