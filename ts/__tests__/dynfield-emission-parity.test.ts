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
import * as math from 'mathjs';
import {
    perClassFieldQ, jumpWeights, fieldMarginalJoint,
    dynfieldCherryPrecompute, dynfieldCherryBlockLogLik,
    dynfieldTreeBlockLogLik, DynfieldTreeNode,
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

    test('LF-3b: the augmented TREE pruning reduces EXACTLY to the cherry kernel on a 2-leaf cherry', () => {
        // A cherry of diameter T = root with two leaves at t/2 each.  The exact
        // full-tree augmented (θ, residue) pruning must equal the validated LF-3a
        // closed form (the 2×2 jump status = the 4 cases).
        const pre = dynfieldCherryPrecompute(T, RHO, piField, S, ETA, RHO_CHAIN);
        const cherry = (classes: number[], X: number[], Y: number[]): number => {
            const node: DynfieldTreeNode = { children: [{ child: { residues: X }, t: T / 2 }, { child: { residues: Y }, t: T / 2 }] };
            return dynfieldTreeBlockLogLik(node, classes, RHO, piField, S, ETA, RHO_CHAIN);
        };
        // m=1 singleton
        expect(cherry([0], [3], [3])).toBeCloseTo(dynfieldCherryBlockLogLik(RHO, piField, pre, [0], [3], [3]), 10);
        expect(cherry([1], [7], [9])).toBeCloseTo(dynfieldCherryBlockLogLik(RHO, piField, pre, [1], [7], [9]), 10);
        // m=2 doublet — exercises the joint (θ, r_1, r_2) state + the shared jump status
        expect(cherry([0, 1], [3, 7], [3, 9])).toBeCloseTo(dynfieldCherryBlockLogLik(RHO, piField, pre, [0, 1], [3, 7], [3, 9]), 10);
        expect(cherry([1, 0], [5, 2], [8, 2])).toBeCloseTo(dynfieldCherryBlockLogLik(RHO, piField, pre, [1, 0], [5, 2], [8, 2]), 10);
    });

    test('LF-3b: a 3-leaf tree block log-likelihood matches an independent brute-force enumeration', () => {
        // 3-leaf tree: root → {leafA, internal}; internal → {leafB, leafC}.  Brute-force
        // marginalises the field θ at EVERY node (root, internal) and the residues at
        // every internal node, against the per-(c,θ) GTR pruning + the jump-modulated
        // branch kernel — an independent path to the same likelihood.
        const m = 2, classes = [0, 1];
        const tRA = 0.25, tRI = 0.18, tIB = 0.22, tIC = 0.3;
        const leafA = [3, 5], leafB = [7, 2], leafC = [4, 9];
        const tree: DynfieldTreeNode = {
            children: [
                { child: { residues: leafA }, t: tRA },
                { child: { children: [{ child: { residues: leafB }, t: tIB }, { child: { residues: leafC }, t: tIC }] }, t: tRI },
            ],
        };
        const got = dynfieldTreeBlockLogLik(tree, classes, RHO, piField, S, ETA, RHO_CHAIN);

        // Independent brute force: prune the augmented (θ, r1, r2) state by hand with
        // an explicit per-branch kernel built from expm + the field transition.
        const A = 20;
        const Pbranch = (c: number, th: number, t: number): number[][] => {
            const Q: number[][] = Array.from({ length: A }, () => new Array<number>(A).fill(0));
            for (let i = 0; i < A; i++) { let r = 0; for (let j = 0; j < A; j++) if (i !== j) { const q = S[i][j] * piField[c][th][j]; Q[i][j] = q; r += q; } Q[i][i] = -r; }
            const e = math.expm(math.matrix(Q.map((row) => row.map((q) => q * t)))).toArray() as number[][];
            return e;
        };
        const bf = (() => {
            // clv over (θ, r1, r2): apply the kernel per branch, leaf = indicator.
            const branch = (childClv: number[][][], t: number): number[][][] => {
                const out: number[][][] = [];
                const betaFull = RHO.map((rp) => Math.exp(-RHO_CHAIN * (1 - rp) * t));
                const Pf = (thp: number) => RHO.map((rp, thc) => rp + ((thp === thc ? 1 : 0) - rp) * Math.exp(-RHO_CHAIN * t));
                for (let thp = 0; thp < L; thp++) {
                    const P1 = Pbranch(classes[0], thp, t), P2 = Pbranch(classes[1], thp, t);
                    const pfRow = Pf(thp);
                    const marg = RHO.map((_, thc) => { let s = 0; for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) s += piField[classes[0]][thc][a] * piField[classes[1]][thc][b] * childClv[thc][a][b]; return s; });
                    let jump = 0; for (let thc = 0; thc < L; thc++) jump += (pfRow[thc] - (thc === thp ? betaFull[thp] : 0)) * marg[thc];
                    const grid: number[][] = Array.from({ length: A }, () => new Array<number>(A).fill(0));
                    for (let ap = 0; ap < A; ap++) for (let bp = 0; bp < A; bp++) {
                        let nj = 0; for (let ac = 0; ac < A; ac++) for (let bc = 0; bc < A; bc++) nj += P1[ap][ac] * P2[bp][bc] * childClv[thp][ac][bc];
                        grid[ap][bp] = betaFull[thp] * nj + jump;
                    }
                    out.push(grid);
                }
                return out;
            };
            const leaf = (res: number[]): number[][][] => RHO.map(() => Array.from({ length: A }, (_, a) => Array.from({ length: A }, (_, b) => (a === res[0] && b === res[1]) ? 1 : 0)));
            const prod = (x: number[][][], y: number[][][]): number[][][] => x.map((g, th) => g.map((row, a) => row.map((v, b) => v * y[th][a][b])));
            const internalClv = prod(branch(leaf(leafB), tIB), branch(leaf(leafC), tIC));
            const rootClv = prod(branch(leaf(leafA), tRA), branch(internalClv, tRI));
            let total = 0;
            for (let th = 0; th < L; th++) { let s = 0; for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) s += piField[classes[0]][th][a] * piField[classes[1]][th][b] * rootClv[th][a][b]; total += RHO[th] * s; }
            return Math.log(total);
        })();
        expect(got).toBeCloseTo(bf, 9);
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
