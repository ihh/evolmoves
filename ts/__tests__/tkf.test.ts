import {
  TKF92IndelParams,
  TKF92Params,
  ComputeTKFProbs,
  TKF92JointPairHMM,
  TKF92CondPairHMM,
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
  CondPairStateIndex,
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
    it('should compute TKF probabilities correctly', () => {
      const t = 1.0;
      const probs = ComputeTKFProbs(tkf92Params, t);

      expect(probs.alpha).toBeCloseTo(Math.exp(-tkf92indelParams.mu * t));
      expect(probs.kappa).toBeCloseTo(tkf92indelParams.lambda / tkf92indelParams.mu);
      expect(probs.nu).toBeCloseTo(tkf92indelParams.r + (1 - tkf92indelParams.r) * (tkf92indelParams.lambda / tkf92indelParams.mu));
      expect(probs.alphabet).toEqual(alphabet);
      expect(probs.pi).toHaveLength(alphabet.length);
      expect(probs.exp_Qt).toHaveLength(alphabet.length);
    });

    it('should have valid probability values', () => {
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
    it('returns finite gamma and beta across the full t spectrum', () => {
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

    it('beta and gamma match their L\'Hopital limits at t → 0 and t → ∞', () => {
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
    it('should create a valid joint pair HMM', () => {
      const t = 1.0;
      const jointHMM = new TKF92JointPairHMM(tkf92Params, t);

      expect(jointHMM.getNumStates()).toBe(5);
      expect(jointHMM.getAlphabet()).toEqual(alphabet);
      
      const transMatrix = jointHMM.getTransitionMatrix();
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

  describe('TKF92CondPairHMM', () => {
    it('should create a valid conditional pair HMM', () => {
      const t = 1.0;
      const condHMM = new TKF92CondPairHMM(tkf92Params, t);

      // 6-state cond pair HMM: {S, M, J, I, D, E}.
      expect(condHMM.getNumStates()).toBe(6);
      expect(condHMM.getAlphabet()).toEqual(alphabet);

      const transMatrix = condHMM.getTransitionMatrix();
      expect(transMatrix).toHaveLength(6);
      expect(transMatrix[0]).toHaveLength(6);

      // Cond pair HMM is a conditionally normalized WFST (Singlet ∘ this =
      // joint Pair HMM); individual rows are NOT locally row-stochastic.
      // Just check non-negative and finite.
      for (let i = 0; i < 6; i++) {
        for (let j = 0; j < 6; j++) {
          expect(transMatrix[i][j]).toBeGreaterThanOrEqual(0);
          expect(Number.isFinite(transMatrix[i][j])).toBe(true);
        }
      }
    });
  });

  describe('TriadStateType', () => {
    it('should correctly classify triad states', () => {
      expect(TriadStateType(TriadStateIndex.SS)).toBe(PairHMMStateType.StateTypeS);
      expect(TriadStateType(TriadStateIndex.EE)).toBe(PairHMMStateType.StateTypeE);
      expect(TriadStateType(TriadStateIndex.MM)).toBe(PairHMMStateType.StateTypeM);
      expect(TriadStateType(TriadStateIndex.sJ)).toBe(PairHMMStateType.StateTypeI);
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
    it('should correctly decompose triad states', () => {
      expect(TriadStateToSmideStates(TriadStateIndex.SS)).toEqual([SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateS]);
      expect(TriadStateToSmideStates(TriadStateIndex.MM)).toEqual([SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateM]);
      expect(TriadStateToSmideStates(TriadStateIndex.sJ)).toEqual([SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateI]);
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
    it('should have correct alphabet', () => {
      expect(MidAlphabet).toEqual(['N', 'M', 'I', 'D']);
    });

    it('should have correct symbol indices', () => {
      expect(MidAlphabetSymIndex.M).toBe(1);
      expect(MidAlphabetSymIndex.I).toBe(2);
      expect(MidAlphabetSymIndex.D).toBe(3);
    });
  });

  describe('TriadHMM', () => {
    let jointHMM: TKF92JointPairHMM;
    let condHMM: TKF92CondPairHMM;
    let triadHMM: TriadHMM;

    beforeEach(() => {
      const t1 = 0.5;
      const t2 = 0.3;
      jointHMM = new TKF92JointPairHMM(tkf92Params, t1);
      condHMM = new TKF92CondPairHMM(tkf92Params, t2);
      triadHMM = new TriadHMM(jointHMM, condHMM);
    });

    it('should create a valid triad HMM', () => {
      // 14 states: SS, sJ, MM, mI, MD, IM, iI, ID, Ds, Dj, Dm, Di, Dd, EE.
      expect(triadHMM.getNumStates()).toBe(14);
      expect(triadHMM.getAlphabet()).toEqual(MidAlphabet);

      const transMatrix = triadHMM.getTransitionMatrix();
      expect(transMatrix).toHaveLength(14);
      expect(transMatrix[0]).toHaveLength(14);
      
      // Check that probabilities are valid
      for (let i = 0; i < 13; i++) {
        for (let j = 0; j < 13; j++) {
          expect(transMatrix[i][j]).toBeGreaterThanOrEqual(0);
          expect(transMatrix[i][j]).toBeLessThanOrEqual(1);
        }
      }
    });

    it('should have correct emission function', () => {
      const emitFunc = triadHMM.getEmissionFunction();
      
      // Start and end states should emit null
      expect(emitFunc(TriadStateIndex.SS, null, null)).toBe(1);
      expect(emitFunc(TriadStateIndex.SS, null, MidAlphabetSymIndex.M)).toBe(0);
      expect(emitFunc(TriadStateIndex.EE, null, null)).toBe(1);
      expect(emitFunc(TriadStateIndex.EE, null, MidAlphabetSymIndex.M)).toBe(0);
      
      // Match state should emit M
      expect(emitFunc(TriadStateIndex.MM, null, MidAlphabetSymIndex.M)).toBe(1);
      expect(emitFunc(TriadStateIndex.MM, null, MidAlphabetSymIndex.I)).toBe(0);
      expect(emitFunc(TriadStateIndex.MM, null, MidAlphabetSymIndex.D)).toBe(0);
      
      // Insert states should emit I
      expect(emitFunc(TriadStateIndex.sJ, null, MidAlphabetSymIndex.I)).toBe(1);
      expect(emitFunc(TriadStateIndex.mI, null, MidAlphabetSymIndex.I)).toBe(1);
      expect(emitFunc(TriadStateIndex.IM, null, MidAlphabetSymIndex.I)).toBe(1);
      expect(emitFunc(TriadStateIndex.iI, null, MidAlphabetSymIndex.I)).toBe(1);
      
      // Delete states should emit D
      expect(emitFunc(TriadStateIndex.MD, null, MidAlphabetSymIndex.D)).toBe(1);
      expect(emitFunc(TriadStateIndex.Ds, null, MidAlphabetSymIndex.D)).toBe(1);
      expect(emitFunc(TriadStateIndex.Dm, null, MidAlphabetSymIndex.D)).toBe(1);
      expect(emitFunc(TriadStateIndex.Di, null, MidAlphabetSymIndex.D)).toBe(1);
      expect(emitFunc(TriadStateIndex.Dd, null, MidAlphabetSymIndex.D)).toBe(1);
    });
  });

  describe('TriadElim', () => {
    let triadHMM: TriadHMM;
    let elimHMM: TriadHMM;

    beforeEach(() => {
      const t1 = 0.5;
      const t2 = 0.3;
      const jointHMM = new TKF92JointPairHMM(tkf92Params, t1);
      const condHMM = new TKF92CondPairHMM(tkf92Params, t2);
      triadHMM = new TriadHMM(jointHMM, condHMM);
      elimHMM = TriadElim(triadHMM);
    });

    it('should eliminate null state transitions', () => {
      const transMatrix = elimHMM.getTransitionMatrix();
      const INSDEL = TriadStateIndex.ID;
      
      // No transitions into or out of INSDEL
      for (let i = 0; i < 13; i++) {
        expect(transMatrix[i][INSDEL]).toBe(0);
        expect(transMatrix[INSDEL][i]).toBe(0);
      }
    });

    it('should preserve valid transition probabilities', () => {
      const transMatrix = elimHMM.getTransitionMatrix();
      
      // Check that probabilities are still valid
      for (let i = 0; i < 13; i++) {
        for (let j = 0; j < 13; j++) {
          expect(transMatrix[i][j]).toBeGreaterThanOrEqual(0);
          expect(transMatrix[i][j]).toBeLessThanOrEqual(1);
        }
      }
    });
  });

  describe('SplitTriadPath', () => {
    it('should correctly split a simple triad path', () => {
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

      // path2 is now 6-state CondPair (J distinct from I).
      expect(path2).toEqual([
        CondPairStateIndex.CondPairStateS,
        CondPairStateIndex.CondPairStateM,
        CondPairStateIndex.CondPairStateM,
        CondPairStateIndex.CondPairStateE
      ]);
    });

    it('should handle complex triad paths with inserts and deletes', () => {
      const triadPath: TriadStateIndex[] = [
        TriadStateIndex.SS,
        TriadStateIndex.sJ,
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

      // path2 has J (pre-immortal) from sJ, M from IM/Dm, D from MD/Dd, E from EE.
      expect(path2).toEqual([
        CondPairStateIndex.CondPairStateS,
        CondPairStateIndex.CondPairStateJ,
        CondPairStateIndex.CondPairStateM,
        CondPairStateIndex.CondPairStateD,
        CondPairStateIndex.CondPairStateE
      ]);
    });
  });

  describe('ComposeTriadPath', () => {
    it('should correctly compose simple joint/cond paths', () => {
      const path1: SmideStateIndex[] = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateI,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateE
      ];

      // path2 is 6-state CondPair: J for pre-immortal insert before M/D.
      const path2: CondPairStateIndex[] = [
        CondPairStateIndex.CondPairStateS,
        CondPairStateIndex.CondPairStateJ,
        CondPairStateIndex.CondPairStateM,
        CondPairStateIndex.CondPairStateD,
        CondPairStateIndex.CondPairStateE
      ];

      const triadPath = ComposeTriadPath(path1, path2);

      expect(triadPath).toEqual([
        TriadStateIndex.SS,
        TriadStateIndex.sJ,
        TriadStateIndex.IM,
        TriadStateIndex.Dm,
        TriadStateIndex.MD,
        TriadStateIndex.Dd,
        TriadStateIndex.Dd,
        TriadStateIndex.EE
      ]);
    });

    it('should handle insertions correctly', () => {
      const path1: SmideStateIndex[] = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateE
      ];

      // J (pre-immortal) since the insert is before the first M/D.
      const path2: CondPairStateIndex[] = [
        CondPairStateIndex.CondPairStateS,
        CondPairStateIndex.CondPairStateJ,
        CondPairStateIndex.CondPairStateM,
        CondPairStateIndex.CondPairStateE
      ];

      const triadPath = ComposeTriadPath(path1, path2);

      expect(triadPath).toEqual([
        TriadStateIndex.SS,
        TriadStateIndex.sJ,
        TriadStateIndex.MM,
        TriadStateIndex.EE
      ]);
    });

    it('should handle a valid decomposable path', () => {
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

    it('should distinguish Di from Dj based on Z state', () => {
      // This is the bug case that caused 200x over-visit on bimodal fixture.
      // (D, I) post-M-or-D should map to Di, NOT Dj.
      const path1: SmideStateIndex[] = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateM,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateD,
        SmideStateIndex.SmideStateE
      ];
      // path2 has I's POST-M (post-immortal-link), so they're I not J.
      const path2: CondPairStateIndex[] = [
        CondPairStateIndex.CondPairStateS,
        CondPairStateIndex.CondPairStateM,
        CondPairStateIndex.CondPairStateM,
        CondPairStateIndex.CondPairStateI,
        CondPairStateIndex.CondPairStateI,
        CondPairStateIndex.CondPairStateE
      ];
      const triadPath = ComposeTriadPath(path1, path2);
      expect(triadPath).toEqual([
        TriadStateIndex.SS,
        TriadStateIndex.MM,
        TriadStateIndex.MM,
        TriadStateIndex.mI,
        TriadStateIndex.mI,
        TriadStateIndex.Di,   // NOT Dj — this is the bug-fix case
        TriadStateIndex.Di,   // NOT Dj
        TriadStateIndex.EE
      ]);
    });
  });

  describe('TriadForwardMatrix', () => {
    let elimHMM: TriadHMM;

    beforeEach(() => {
      const t1 = 0.5;
      const t2 = 0.3;
      const jointHMM = new TKF92JointPairHMM(tkf92Params, t1);
      const condHMM = new TKF92CondPairHMM(tkf92Params, t2);
      const triadHMM = new TriadHMM(jointHMM, condHMM);
      elimHMM = TriadElim(triadHMM);
    });

    it('should compute forward probabilities correctly', () => {
      const output: MidAlphabetSymIndex[] = [
        MidAlphabetSymIndex.M,
        MidAlphabetSymIndex.M
      ];
      const trans = elimHMM.getTransitionMatrix();
      
      const matrix = new TriadForwardMatrix(elimHMM, output);
      
      expect(matrix.logF).toHaveLength(output.length + 1);
      expect(matrix.logF[0]).toHaveLength(14);
      
      // Start state should have probability 1 at position 0
      expect(matrix.logF[0][TriadStateIndex.SS]).toBe(0);
      
      // End state should correspond to path S->M->M->E
      const expectedLogLike = Math.log (trans[TriadStateIndex.SS][TriadStateIndex.MM] * trans[TriadStateIndex.MM][TriadStateIndex.MM] * trans[TriadStateIndex.MM][TriadStateIndex.EE]);
      expect(matrix.logF[output.length][TriadStateIndex.EE]).toBeCloseTo(expectedLogLike);
    });

    it('should support traceback', () => {
      const output: MidAlphabetSymIndex[] = [
        MidAlphabetSymIndex.M,
        MidAlphabetSymIndex.M
      ];
      
      const matrix = new TriadForwardMatrix(elimHMM, output);
      
      // Mock RNG that always returns 0.5
      const mockRng = () => 0.5;
      
      const result = matrix.traceback(mockRng);
      
      expect(result.path).toHaveLength(output.length + 2);
      expect(result.path[0]).toBe(TriadStateIndex.SS);
      expect(result.path[result.path.length - 1]).toBe(TriadStateIndex.EE);
      expect(typeof result.logProb).toBe('number');
    });
  });

  describe('Core Equivalence Test: Joint vs Triad HMM', () => {
    it('should show equivalence between joint HMM and triad forward matrix', () => {
      const t1 = 0.3;
      const t2 = 0.2;
      const totalTime = t1 + t2;
      
    const shortSequence: MidAlphabetSymIndex[] = [
        MidAlphabetSymIndex.M,
        MidAlphabetSymIndex.M
      ];

      const longerSequence: MidAlphabetSymIndex[] = [
        MidAlphabetSymIndex.I,
        MidAlphabetSymIndex.M,
        MidAlphabetSymIndex.D,
        MidAlphabetSymIndex.D,
        MidAlphabetSymIndex.M
      ];

      // This test relies on the Chapman-Kolmogorov equation: a triad
      // (joint(t1) ⊗ cond(t2)) should reproduce paths under joint(t1+t2)
      // only if cond is the "CK-friendly" divisor of the joint.
      //
      // The cond pair HMM here is the *regularized* form (TKF92RegularizedCondPairHMM
      // = JointPairHMM / RegularizedSinglet) — it is the conditionally
      // normalized WFST suitable as a proposal density, NOT the
      // CK-respecting divisor `JointPairHMM / RootLengthProb`.  The
      // triad therefore systematically deviates from joint(t1+t2) for
      // r > 0 (TKF92), and the deviation grows with r.  For r = 0
      // (TKF91), ν = κ and the regularized divisor coincides with the
      // root-length divisor, so equivalence is exact.
      function testTriadEquivalence(params: TKF92Params, midSequence: MidAlphabetSymIndex[], fractionalError: number) {
        // Create HMMs
        const jointHMM_ab = new TKF92JointPairHMM(params, t1);
        const condHMM_bc = new TKF92CondPairHMM(params, t2);
        const triadHMM = new TriadHMM(jointHMM_ab, condHMM_bc);
        const elimHMM = TriadElim(triadHMM);
        const jointHMM_ac = new TKF92JointPairHMM(params, totalTime);

        // Compute joint HMM path transition likelihood
        const acPath = [SmideStateIndex.SmideStateS].concat(midSequence.map((s)=>(s as number) as SmideStateIndex)).concat([SmideStateIndex.SmideStateE]);
        const acPathLogProb = logPathTransProb(jointHMM_ac, acPath);

        // Compute forward matrix for triad HMM
        const forwardMatrix = new TriadForwardMatrix(elimHMM, midSequence);
        const triadLogProb = forwardMatrix.logF[midSequence.length][TriadStateIndex.EE];

        // These two probabilities should be close to each other
        expect(acPathLogProb).toBeGreaterThan(-Infinity);
        expect(Math.abs(acPathLogProb - triadLogProb) / Math.abs(acPathLogProb)).toBeLessThanOrEqual(fractionalError);
      };

      // For TKF92 (r > 0): structural deviation from CK can be ~15% with the
      // regularized cond divisor; threshold widened accordingly.
      testTriadEquivalence(tkf92Params, shortSequence, 0.20);
      testTriadEquivalence(tkf92Params, longerSequence, 0.20);

      // Repeat this test for tkf91Params. In this case, the equivalence should be exact, since TKF91 is an
      // exact solution of the special case of the GGI process when the indel extension probability is zero.
      testTriadEquivalence(tkf91Params, shortSequence, 0.00001);
      testTriadEquivalence(tkf91Params, longerSequence, 0.00001);
    });
  });

  describe('Additional Utility Functions', () => {
    it('should handle edge cases in SplitTriadPath', () => {
      const emptyPath: TriadStateIndex[] = [];
      const [path1, path2] = SplitTriadPath(emptyPath);
      expect(path1).toEqual([]);
      expect(path2).toEqual([]);
    });

    it('should handle minimal paths in ComposeTriadPath', () => {
      const minPath1: SmideStateIndex[] = [
        SmideStateIndex.SmideStateS,
        SmideStateIndex.SmideStateE
      ];
      const minPath2: CondPairStateIndex[] = [
        CondPairStateIndex.CondPairStateS,
        CondPairStateIndex.CondPairStateE
      ];

      const result = ComposeTriadPath(minPath1, minPath2);
      expect(result).toEqual([
        TriadStateIndex.SS,
        TriadStateIndex.EE
      ]);
    });

    it('should validate triad state types are consistent', () => {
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

    it('should validate triad state decomposition is complete', () => {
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
    it('should match manually enumerated path probabilities for AC->CG', () => {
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
        const transMatrix = jointHMM.getTransitionMatrix();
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
      const joint = new TKF92JointPairHMM(tkf92Params, t1);
      const cond = new TKF92CondPairHMM(tkf92Params, t2);
      return new TriadHMM(joint, cond);
    }

    it('builds a numerator gap HMM with the expected non-anchor states', () => {
      const triad = makeTriad(0.5, 0.5);
      const anchorSet: ReadonlySet<TriadStateIndex> = new Set([
        TriadStateIndex.MM, TriadStateIndex.MD, TriadStateIndex.IM, TriadStateIndex.ID,
      ]);
      // Use SS as the conceptual entry anchor and EE as the conceptual exit anchor
      // (these are not in anchorSet but are recognized by buildTriadGapHMM via the
      // SS != anchor / EE != anchor short-circuit rule).
      const gapHMM = buildTriadGapHMM(triad, anchorSet, TriadStateIndex.SS, TriadStateIndex.EE);
      // Gap states: sJ, mI, iI, Ds, Dj, Dm, Di, Dd  (8 states); plus S^gap and E^gap
      expect(gapHMM.numStates).toBe(10);
      expect(gapHMM.gapStates.sort()).toEqual([
        TriadStateIndex.sJ, TriadStateIndex.mI, TriadStateIndex.iI,
        TriadStateIndex.Ds, TriadStateIndex.Dj, TriadStateIndex.Dm, TriadStateIndex.Di, TriadStateIndex.Dd,
      ].sort());
    });

    it('builds a denominator gap HMM that promotes MD, IM, and ID-eliminated to gap states', () => {
      const triad = makeTriad(0.5, 0.5);
      const anchorSet: ReadonlySet<TriadStateIndex> = new Set([TriadStateIndex.MM]);
      const gapHMM = buildTriadGapHMM(triad, anchorSet, TriadStateIndex.SS, TriadStateIndex.EE);
      // ID is null so eliminated by Schur, leaving:
      //   sJ, mI, iI, MD, IM, Ds, Dj, Dm, Di, Dd  (10 emitting gap states)
      // plus S^gap and E^gap = 12 states.
      expect(gapHMM.numStates).toBe(12);
      expect(gapHMM.gapStates).toContain(TriadStateIndex.MD);
      expect(gapHMM.gapStates).toContain(TriadStateIndex.IM);
      expect(gapHMM.gapStates).not.toContain(TriadStateIndex.ID);
    });

    it('TriadGapBlockMatrix(d=0, s=0) equals the no-gap S^gap -> E^gap transition', () => {
      const triad = makeTriad(0.5, 0.5);
      // With ID in the anchor set, buildTriadGapHMM does NOT Schur-eliminate
      // ID, so the (0, 0) block probability equals t[MM][MM] in the original
      // (un-eliminated) triad.
      const anchorSet: ReadonlySet<TriadStateIndex> = new Set([
        TriadStateIndex.MM, TriadStateIndex.MD, TriadStateIndex.IM, TriadStateIndex.ID,
      ]);
      const gapHMM = buildTriadGapHMM(triad, anchorSet, TriadStateIndex.MM, TriadStateIndex.MM);
      const mat = new TriadGapBlockMatrix(gapHMM, 0, 0);
      const direct = Util.log(triad.getTransitionMatrix()[TriadStateIndex.MM][TriadStateIndex.MM]);
      expect(mat.getLogProb(0, 0)).toBeCloseTo(direct, 12);
    });

    it('TriadGapBlockMatrix(d=2, s=0) sums over D-only paths in the un-eliminated triad', () => {
      // For an MM -> MM block of size (d=2, s=0), the gap-block sum equals
      // the marginal over MM -> X1 -> X2 -> MM where each Xi is a D-emitting
      // gap state in the un-eliminated triad (since ID is itself an anchor
      // for the numerator anchor set, no Schur elimination happens).
      const triad = makeTriad(0.5, 0.5);
      const t = triad.getTransitionMatrix();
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

    it('TriadGapBlockMatrix is reusable across many (d, s) values', () => {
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
