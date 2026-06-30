/**
 * F2.8 dynfield (LF-3) — parity gate for the cherry-emission kernel against the
 * live Python reference `~/tkf-dp/.../dynfield/emission.py::cluster_emission_per_theta`
 * (and the Interp-2 `jump_weights` / `field_marginal_joint`).
 *
 * The reference values were captured by running the Python reference (via
 * ~/subby/.venv with jax) on a DETERMINISTIC fixture — π_field is a fixed
 * normalised function of (c,θ,a) and S a fixed symmetric function of (i,j), with
 * NO RNG — so the exact same inputs are reconstructed here and only the scalar
 * outputs are pinned.  Capture command in the module docstring of
 * ts/cluster/dynfield-emission.ts.
 */
import {
    perClassFieldQ, jumpWeights, fieldMarginalJoint,
    dynfieldCherryPrecompute, dynfieldCherryBlockLogLik,
} from '../cluster/dynfield-emission';

const A = 20, Kc = 2, L = 3;
const RHO = [0.5, 0.3, 0.2], T = 0.4, RHO_CHAIN = 0.8, ETA = 1.0;

// Deterministic π_field (normalised over a) and symmetric S — identical to the
// Python capture fixture (no RNG).
function makeFixture(): { piField: number[][][]; S: number[][] } {
    const piField: number[][][] = [];
    for (let c = 0; c < Kc; c++) {
        piField.push([]);
        for (let th = 0; th < L; th++) {
            const raw = Array.from({ length: A }, (_, a) => 1.0 + ((c * 53 + th * 17 + a * 7) % 11));
            const sum = raw.reduce((u, v) => u + v, 0);
            piField[c].push(raw.map((v) => v / sum));
        }
    }
    const S: number[][] = Array.from({ length: A }, () => new Array<number>(A).fill(0));
    for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) {
        const mn = Math.min(i, j), mx = Math.max(i, j);
        S[i][j] = 1.0 + ((mn * 31 + mx * 13) % 17) * 0.2;
    }
    return { piField, S };
}

describe('dynfield cherry-emission kernel — parity vs the Python reference', () => {
    const { piField, S } = makeFixture();

    test('jumpWeights (Interp-2 α, β, w_J, w_π) match the reference', () => {
        const { alpha, beta, wJ, wPi } = jumpWeights(RHO, T, RHO_CHAIN);
        expect(alpha).toBeCloseTo(0.852143788966, 10);
        const eBeta = [0.923116346387, 0.894044257500, 0.879853379145];
        const eWJ = [1.923116346387, 1.395452549769, 1.230631456642];
        const eWPi = [-0.923116346387, -0.395452549769, -0.230631456642];
        for (let th = 0; th < L; th++) {
            expect(beta[th]).toBeCloseTo(eBeta[th], 10);
            expect(wJ[th]).toBeCloseTo(eWJ[th], 10);
            expect(wPi[th]).toBeCloseTo(eWPi[th], 10);
        }
    });

    test('field-marginal joint J^(0,1)(3,3) matches the reference', () => {
        const J = fieldMarginalJoint(RHO, piField);
        expect(J[0][1][3][3]).toBeCloseTo(0.004090715614, 11);
    });

    test('block log-likelihoods match the reference for m = 1, 2, 3', () => {
        const pre = dynfieldCherryPrecompute(T, RHO, piField, S, ETA, RHO_CHAIN);
        // m=1 singleton, class 0, X=3 Y=3
        expect(dynfieldCherryBlockLogLik(RHO, piField, pre, [0], [3], [3])).toBeCloseTo(-3.751098598482, 9);
        // m=1 singleton, class 1, X=7 Y=9
        expect(dynfieldCherryBlockLogLik(RHO, piField, pre, [1], [7], [9])).toBeCloseTo(-6.451378890583, 9);
        // m=2 doublet
        expect(dynfieldCherryBlockLogLik(RHO, piField, pre, [0, 1], [3, 7], [3, 9])).toBeCloseTo(-10.392269874057, 9);
        // m=3 triplet (exercises the per-column product generalisation)
        expect(dynfieldCherryBlockLogLik(RHO, piField, pre, [0, 1, 0], [3, 7, 2], [3, 9, 2])).toBeCloseTo(-14.547792317315, 9);
    });

    test('Q rows sum to zero (valid generator) and Σ is a proper joint', () => {
        const Q = perClassFieldQ(piField, S);
        for (let i = 0; i < A; i++) {
            let r = 0; for (let j = 0; j < A; j++) r += Q[0][0][i][j];
            expect(r).toBeCloseTo(0, 10);
        }
        // Σ^(c,θ) sums to 1 over (a,b) (it is a joint distribution of the two leaves).
        const pre = dynfieldCherryPrecompute(T, RHO, piField, S, ETA, RHO_CHAIN);
        let sig = 0; for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) sig += pre.Sigma[0][0][a][b];
        expect(sig).toBeCloseTo(1, 10);
    });
});
