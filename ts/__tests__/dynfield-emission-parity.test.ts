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
    dynfieldHistoryBlockLogLik, dynfieldHistoryBlockLogLikMM, dynfieldTreeBlockLogLikMM,
} from '../cluster/dynfield-emission';
import { parseTreeAndMSA, BuildMSA } from '../history';
import { ColumnNodes, ColumnResidues, MSAColumn } from '../msa';
import { GetTreeNodes, Node } from '../tree';
import { Alphabet } from '../sequence';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { makeLatentFieldModel } from '../cluster/covariation-model';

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

// ===========================================================================
// LF-3 (BlockScorer wiring) — `dynfieldHistoryBlockLogLik` over a real `History`,
// including PARTIAL PRESENCE (the user's missing-data treatment), and the
// `makeLatentFieldModel` class-marginalised BlockScorer.
// ===========================================================================

const { piField, S } = makeFixture();
// 20-symbol alphabet (residue index r ↦ ALPH20[r]) so the History fixtures use the
// same A=20 deterministic π_field/S as the cherry/tree parity gates above.
const ALPH20 = '0123456789ABCDEFGHIJ'.split('') as Alphabet;
const ch = (r: number): string => ALPH20[r];

// 3-leaf rooted tree  R → { A, I → { B, C } }  (matches the brute-force topology).
const tRA = 0.25, tRI = 0.18, tIB = 0.22, tIC = 0.30;
const NEWICK = `((B:${tIB},C:${tIC})I:${tRI},A:${tRA})R;`;

function buildHistory(rows: Record<string, string>) {
    const { history } = parseTreeAndMSA(NEWICK, new Map(Object.entries(rows)) as never, ALPH20);
    const nodes = Array.from(GetTreeNodes(history.tree));
    const root = nodes[nodes.length - 1];
    const msa = BuildMSA(history);
    return { history, root, msa };
}

/** Pick the column whose OBSERVED-leaf present-set equals `names` (sorted leaf labels). */
function colByLeaves(history: ReturnType<typeof buildHistory>['history'], msa: MSAColumn[], names: string[]): MSAColumn {
    const want = [...names].sort().join(',');
    const leafName = (n: Node) => history.nodeName!.nodeToName.get(n)!;
    for (const col of msa) {
        const leaves = [...ColumnResidues(col, history.seqs).keys()].map(leafName).sort().join(',');
        if (leaves === want) return col;
    }
    throw new Error(`no column with observed leaves {${want}}`);
}

/** Independent brute-force CLV (linear-space, explicit per-(θ,a,b) grids) for an
 *  m=2 block on the R→{A, I→{B,C}} tree with optional ABSENT leaf columns (null).
 *  This is the validated parity-test recursion extended with a partial leaf. */
function bruteForce2(
    leafA: (number | null)[], leafB: (number | null)[], leafC: (number | null)[], classes: number[],
): number {
    const Pbranch = (c: number, th: number, t: number): number[][] => {
        const Q: number[][] = Array.from({ length: A }, () => new Array<number>(A).fill(0));
        for (let i = 0; i < A; i++) { let r = 0; for (let j = 0; j < A; j++) if (i !== j) { const q = S[i][j] * piField[c][th][j]; Q[i][j] = q; r += q; } Q[i][i] = -r; }
        return math.expm(math.matrix(Q.map((row) => row.map((q) => q * t * ETA)))).toArray() as number[][];
    };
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
    const leaf = (res: (number | null)[]): number[][][] => RHO.map(() => Array.from({ length: A }, (_, a) => Array.from({ length: A }, (_, b) => ((res[0] === null || a === res[0]) && (res[1] === null || b === res[1])) ? 1 : 0)));
    const prod = (x: number[][][], y: number[][][]): number[][][] => x.map((g, th) => g.map((row, a) => row.map((v, b) => v * y[th][a][b])));
    const internalClv = prod(branch(leaf(leafB), tIB), branch(leaf(leafC), tIC));
    const rootClv = prod(branch(leaf(leafA), tRA), branch(internalClv, tRI));
    let total = 0;
    for (let th = 0; th < L; th++) { let s = 0; for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) s += piField[classes[0]][th][a] * piField[classes[1]][th][b] * rootClv[th][a][b]; total += RHO[th] * s; }
    return Math.log(total);
}

describe('dynfieldHistoryBlockLogLik — partial presence over a real History', () => {
    test('fully-present block matches the linear-space dynfieldTreeBlockLogLik (m=1, 2)', () => {
        // leaf residues:  A=(3,7)  B=(5,2)  C=(1,9);  classes (0,1).
        const { history, root, msa } = buildHistory({ A: ch(3) + ch(7), B: ch(5) + ch(2), C: ch(1) + ch(9), I: '**', R: '**' });
        const col0 = colByLeaves(history, msa, ['A', 'B', 'C']);   // first column (all present)
        // both columns are fully present here, distinguish by observed residue at A.
        const cols = msa.filter((c) => ColumnNodes(c).size > 0);
        const c0 = cols.find((c) => ColumnResidues(c, history.seqs).get(history.nodeName!.nameToNode.get('A')!) === 3)!;
        const c1 = cols.find((c) => ColumnResidues(c, history.seqs).get(history.nodeName!.nameToNode.get('A')!) === 7)!;
        void col0;

        const treeNode = (rA: number[], rB: number[], rC: number[]): DynfieldTreeNode => ({
            children: [
                { child: { residues: rA }, t: tRA },
                { child: { children: [{ child: { residues: rB }, t: tIB }, { child: { residues: rC }, t: tIC }] }, t: tRI },
            ],
        });
        // m=1 (column 0, class 0): residues A=3,B=5,C=1.
        const h1 = dynfieldHistoryBlockLogLik(history, root, [c0], [0], RHO, piField, S, ETA, RHO_CHAIN);
        const t1 = dynfieldTreeBlockLogLik(treeNode([3], [5], [1]), [0], RHO, piField, S, ETA, RHO_CHAIN);
        expect(h1).toBeCloseTo(t1, 9);
        // m=2 (columns 0,1; classes 0,1): A=(3,7) B=(5,2) C=(1,9).
        const h2 = dynfieldHistoryBlockLogLik(history, root, [c0, c1], [0, 1], RHO, piField, S, ETA, RHO_CHAIN);
        const t2 = dynfieldTreeBlockLogLik(treeNode([3, 7], [5, 2], [1, 9]), [0, 1], RHO, piField, S, ETA, RHO_CHAIN);
        expect(h2).toBeCloseTo(t2, 9);
    });

    test('partial-presence block (col0 absent at C) matches an independent brute-force', () => {
        // A=(3,7)  B=(5,2)  C=(-,9):  col0 present at {A,B}, col1 present at {A,B,C}.
        const { history, root, msa } = buildHistory({ A: ch(3) + ch(7), B: ch(5) + ch(2), C: '-' + ch(9), I: '**', R: '**' });
        const col0 = colByLeaves(history, msa, ['A', 'B']);        // gapped at C
        const col1 = colByLeaves(history, msa, ['A', 'B', 'C']);   // all present
        const got = dynfieldHistoryBlockLogLik(history, root, [col0, col1], [0, 1], RHO, piField, S, ETA, RHO_CHAIN);
        const bf = bruteForce2([3, 7], [5, 2], [null, 9], [0, 1]);
        expect(got).toBeCloseTo(bf, 9);
    });

    test('an absent column integrates out (missing-data): [col, ∅] == [col]', () => {
        const { history, root, msa } = buildHistory({ A: ch(3) + ch(7), B: ch(5) + ch(2), C: ch(1) + ch(9), I: '**', R: '**' });
        const c0 = msa.find((c) => ColumnResidues(c, history.seqs).get(history.nodeName!.nameToNode.get('A')!) === 3)!;
        const empty: MSAColumn = new Map();
        const m1 = dynfieldHistoryBlockLogLik(history, root, [c0], [0], RHO, piField, S, ETA, RHO_CHAIN);
        const m2 = dynfieldHistoryBlockLogLik(history, root, [c0, empty], [0, 1], RHO, piField, S, ETA, RHO_CHAIN);
        expect(m2).toBeCloseTo(m1, 10);
    });
});

describe('dynfield moment-matching ELBO scorer (linear; exact at cherries + ρ_chain limits)', () => {
    const pre = dynfieldCherryPrecompute(T, RHO, piField, S, ETA, RHO_CHAIN);
    test('EXACT at cap-2 cherries: MM == the shared-field 4-case (m = 1, 2, 3)', () => {
        const cherry = (X: number[], Y: number[]): DynfieldTreeNode => ({ children: [{ child: { residues: X }, t: T / 2 }, { child: { residues: Y }, t: T / 2 }] });
        expect(dynfieldTreeBlockLogLikMM(cherry([3], [3]), [0], RHO, piField, S, ETA, RHO_CHAIN)).toBeCloseTo(dynfieldCherryBlockLogLik(RHO, piField, pre, [0], [3], [3]), 9);
        expect(dynfieldTreeBlockLogLikMM(cherry([3, 7], [3, 9]), [0, 1], RHO, piField, S, ETA, RHO_CHAIN)).toBeCloseTo(dynfieldCherryBlockLogLik(RHO, piField, pre, [0, 1], [3, 7], [3, 9]), 9);
        expect(dynfieldTreeBlockLogLikMM(cherry([3, 7, 2], [3, 9, 2]), [0, 1, 0], RHO, piField, S, ETA, RHO_CHAIN)).toBeCloseTo(dynfieldCherryBlockLogLik(RHO, piField, pre, [0, 1, 0], [3, 7, 2], [3, 9, 2]), 9);
    });

    // depth-2 tree: R → {A, I → {B, C}}.
    const tree2 = (rA: number[], rB: number[], rC: number[]): DynfieldTreeNode => ({
        children: [{ child: { residues: rA }, t: 0.25 }, { child: { children: [{ child: { residues: rB }, t: 0.22 }, { child: { residues: rC }, t: 0.30 }] }, t: 0.18 }],
    });
    test('EXACT vs the A^m oracle for m=1 on a depth-2 tree (no cross-site coupling to approximate)', () => {
        const t = tree2([3], [5], [1]);
        expect(dynfieldTreeBlockLogLikMM(t, [0], RHO, piField, S, ETA, RHO_CHAIN)).toBeCloseTo(dynfieldTreeBlockLogLik(t, [0], RHO, piField, S, ETA, RHO_CHAIN), 8);
    });
    test('EXACT vs A^m in the ρ_chain→0 and →∞ limits (m=2 depth-2)', () => {
        const t = tree2([3, 7], [5, 2], [1, 9]);
        for (const rc of [1e-7, 60]) {
            expect(dynfieldTreeBlockLogLikMM(t, [0, 1], RHO, piField, S, ETA, rc)).toBeCloseTo(dynfieldTreeBlockLogLik(t, [0, 1], RHO, piField, S, ETA, rc), 5);
        }
    });
    test('a SMALL principled approximation vs A^m at intermediate ρ_chain (m=2 depth-2)', () => {
        const t = tree2([3, 7], [5, 2], [1, 9]);
        const mm = dynfieldTreeBlockLogLikMM(t, [0, 1], RHO, piField, S, ETA, RHO_CHAIN);
        const ex = dynfieldTreeBlockLogLik(t, [0, 1], RHO, piField, S, ETA, RHO_CHAIN);
        expect(Math.abs(mm - ex)).toBeLessThan(0.01);   // ~1e-3 nats
        expect(mm).not.toBeCloseTo(ex, 6);              // genuinely approximate (not exact) deeper
    });
    test('History MM == tree MM on a fully-present depth-2 tree (port consistency)', () => {
        const { history, root, msa } = buildHistory({ A: ch(3) + ch(7), B: ch(5) + ch(2), C: ch(1) + ch(9), I: '**', R: '**' });
        const c0 = msa.find((c) => ColumnResidues(c, history.seqs).get(history.nodeName!.nameToNode.get('A')!) === 3)!;
        const c1 = msa.find((c) => ColumnResidues(c, history.seqs).get(history.nodeName!.nameToNode.get('A')!) === 7)!;
        // m=1 History MM is EXACT vs A^m (no coupling to approximate).
        expect(dynfieldHistoryBlockLogLikMM(history, root, [c0], [0], RHO, piField, S, ETA, RHO_CHAIN))
            .toBeCloseTo(dynfieldHistoryBlockLogLik(history, root, [c0], [0], RHO, piField, S, ETA, RHO_CHAIN), 8);
        // m=2 History MM is the same small approximation as the tree MM.
        const hmm = dynfieldHistoryBlockLogLikMM(history, root, [c0, c1], [0, 1], RHO, piField, S, ETA, RHO_CHAIN);
        expect(Math.abs(hmm - dynfieldHistoryBlockLogLik(history, root, [c0, c1], [0, 1], RHO, piField, S, ETA, RHO_CHAIN))).toBeLessThan(0.01);
    });
});

describe('makeLatentFieldModel — fixed-site-class BlockScorer (moment-matching ELBO)', () => {
    const model = makeLatentFieldModel({ rho: RHO, piField, S, eta: ETA, rhoChain: RHO_CHAIN });

    test('maxBlockSize is Infinity (uncapped — the linear ELBO needs no cap)', () => {
        expect(model.maxBlockSize).toBe(Infinity);
    });

    test('singletonLogLik conditions on the sampled site-class (default 0), NOT a K_c marginal', () => {
        const { history, msa } = buildHistory({ A: ch(3) + ch(7), B: ch(5) + ch(2), C: ch(1) + ch(9), I: '**', R: '**' });
        const ctx = buildClusterContext(history);
        const col = msa.find((c) => ColumnResidues(c, history.seqs).get(history.nodeName!.nameToNode.get('A')!) === 3)!;
        // default (no siteClass): class 0 for every column.
        const s0 = model.prepare(history, ctx, { sub: undefined as never, H: [] });
        expect(s0.singletonLogLik(col)).toBeCloseTo(dynfieldHistoryBlockLogLikMM(history, ctx.root, [col], [0], RHO, piField, S, ETA, RHO_CHAIN), 10);
        // an injected site-class assignment is honoured.
        const sc = new Map<string, number>([[ctx.colHash.get(col)!, 1]]);
        const s1 = model.prepare(history, ctx, { sub: undefined as never, H: [], siteClass: sc });
        expect(s1.singletonLogLik(col)).toBeCloseTo(dynfieldHistoryBlockLogLikMM(history, ctx.root, [col], [1], RHO, piField, S, ETA, RHO_CHAIN), 10);
    });

    test('couplingExcess([col]) == 0 for a singleton (trivially)', () => {
        const { history, msa } = buildHistory({ A: ch(3) + ch(7), B: ch(5) + ch(2), C: ch(1) + ch(9), I: '**', R: '**' });
        const ctx = buildClusterContext(history);
        const scorer = model.prepare(history, ctx, { sub: undefined as never, H: [] });
        const a = msa.find((c) => ColumnResidues(c, history.seqs).get(history.nodeName!.nameToNode.get('A')!) === 3)!;
        expect(scorer.couplingExcess([a])).toBe(0);
    });

    test('couplingExcess → 0 at the FULL factorable-null point (field-flat π AND ρ_chain=0)', () => {
        // The dynfield block couples columns TWO ways through the shared field: (1) the
        // field VALUE (which π^{c,θ}) — killed by field-flat π; (2) the shared field-JUMP
        // status (the whole block resets-or-evolves together, a β²-mixture of products) —
        // killed by ρ_chain=0 (no jumps).  BOTH are needed to decouple: then
        // p(block) = ∏_s p(col_s) and couplingExcess == 0.  (Field-flat π alone does NOT
        // decouple — the shared jump still correlates the columns.)
        const flatPi = piField.map((perC) => perC.map(() => perC[0].slice()));   // π^{c,θ} = π^{c,0}
        const nullModel = makeLatentFieldModel({ rho: RHO, piField: flatPi, S, eta: ETA, rhoChain: 0 });
        const { history, msa } = buildHistory({ A: ch(3) + ch(7), B: ch(5) + ch(2), C: ch(1) + ch(9), I: '**', R: '**' });
        const ctx = buildClusterContext(history);
        const scorer = nullModel.prepare(history, ctx, { sub: undefined as never, H: [] });
        const a = msa.find((c) => ColumnResidues(c, history.seqs).get(history.nodeName!.nameToNode.get('A')!) === 3)!;
        const b = msa.find((c) => ColumnResidues(c, history.seqs).get(history.nodeName!.nameToNode.get('A')!) === 7)!;
        expect(scorer.couplingExcess([a, b])).toBeCloseTo(0, 9);
    });

    test('empty-column reduction: blockLogLik([col,∅]) == singletonLogLik(col)', () => {
        const { history, msa } = buildHistory({ A: ch(3) + ch(7), B: ch(5) + ch(2), C: ch(1) + ch(9), I: '**', R: '**' });
        const ctx = buildClusterContext(history);
        const scorer = model.prepare(history, ctx, { sub: undefined as never, H: [] });
        const col = msa.find((c) => ColumnResidues(c, history.seqs).get(history.nodeName!.nameToNode.get('A')!) === 3)!;
        const empty: MSAColumn = new Map();
        expect(scorer.blockLogLik([col, empty])).toBeCloseTo(scorer.singletonLogLik(col), 9);
    });
});
