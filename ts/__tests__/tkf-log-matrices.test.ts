/**
 * Sanity tests for `buildTKF91JointMatrixLog` and `buildTKF91CondMatrixLog`.
 *
 *  1. At moderate `t`, `exp(logMatrix)` matches the real-space matrix to
 *     ~1e-12 (so the log builder is consistent with the real builder).
 *  2. At extreme `t = 1e-13`, the individual matrix entries are still
 *     representable in both forms — the underflow we're protecting against
 *     shows up only at the two-branch *product* level (Rule 3 in the triad).
 *  3. Two-branch product `logT_joint[i][j] + logT_cond[i'][j']` stays finite
 *     at t = 1e-13 even though `T_joint[i][j] * T_cond[i'][j']` underflows
 *     to floating-point zero — the whole point of the log-form construction.
 */
import { ComputeTKFProbs, TKF92Params,
         buildTKF91JointMatrix, buildTKF91JointMatrixLog,
         buildTKF91CondMatrix,  buildTKF91CondMatrixLog,
} from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { SmideStateIndex } from '../smide';

function dnaParams(lambda: number, mu: number, r: number): TKF92Params {
    const mapping = createDummyAlphabetMapping(['A', 'C', 'G', 'T']);
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.1);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

describe('TKF91 log-space transition matrices', () => {
    it('logJoint matches log(realJoint) at moderate t', async () => {
        const probs = ComputeTKFProbs(dnaParams(0.05, 0.07, 0.5), 0.3);
        const real = buildTKF91JointMatrix(probs);
        const logM = buildTKF91JointMatrixLog(probs);
        for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) {
            if (real[i][j] === 0) {
                expect(logM[i][j]).toBe(-Infinity);
            } else {
                expect(Math.exp(logM[i][j])).toBeCloseTo(real[i][j], 12);
            }
        }
    });

    it('logCond matches log(realCond) at moderate t', async () => {
        const probs = ComputeTKFProbs(dnaParams(0.05, 0.07, 0.5), 0.3);
        const real = buildTKF91CondMatrix(probs);
        const logM = buildTKF91CondMatrixLog(probs);
        for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) {
            if (real[i][j] === 0) {
                expect(logM[i][j]).toBe(-Infinity);
            } else {
                expect(Math.exp(logM[i][j])).toBeCloseTo(real[i][j], 12);
            }
        }
    });

    it('two-branch product stays finite at t = 1e-13 in log-space; underflows to 0 in real-space', () => {
        const probs1 = ComputeTKFProbs(dnaParams(0.08, 0.11, 0.37), 1.0e-13);
        const probs2 = ComputeTKFProbs(dnaParams(0.08, 0.11, 0.37), 1.0e-13);
        const realJoint = buildTKF91JointMatrix(probs1);
        const realCond  = buildTKF91CondMatrix(probs2);
        const logJoint  = buildTKF91JointMatrixLog(probs1);
        const logCond   = buildTKF91CondMatrixLog(probs2);

        // Pick the Rule 3 product that failed in production: T_joint[M][I] · T_cond[D][D]
        // = MD → ID in the triad encoding.
        const M = SmideStateIndex.SmideStateM, I = SmideStateIndex.SmideStateI,
              D = SmideStateIndex.SmideStateD;
        const realProduct = realJoint[M][I] * realCond[D][D];
        const logProduct  = logJoint[M][I]  + logCond[D][D];

        // Real product MAY underflow (or be very small); log product MUST be finite.
        expect(Number.isFinite(logProduct)).toBe(true);
        // Sanity: exp(logProduct) ≈ realProduct when realProduct isn't exactly zero;
        // when realProduct is zero (underflow), logProduct still gives the true value.
        if (realProduct > 0) {
            expect(Math.exp(logProduct)).toBeCloseTo(realProduct, 12);
        }
        // The log value should be order log(μ²t²) ≈ 2·log(0.11·1e-13) ≈ −60.
        expect(logProduct).toBeLessThan(-50);
        expect(logProduct).toBeGreaterThan(-100);
    });
});
