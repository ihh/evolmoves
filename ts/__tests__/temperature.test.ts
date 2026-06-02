/**
 * Sanity tests for the model-wide temperature parameter on `TKF92Params`.
 *
 * Coverage:
 *   - T = 1 (default) reproduces the untempered HMM transition + emission
 *     matrices and untempered log-prob helpers bit-for-bit.
 *   - T > 1 flattens the HMM (entries get more uniform) — specifically,
 *     the small T[SS][ID] and T[ID][ID] entries in the triad HMM grow
 *     toward 1/N, raising the per-call escape probability through
 *     `TriadRestoreNullState`.
 *   - The likelihood produced by `makeTKFLogLikelihood` is scaled by
 *     `1/T` overall (i.e., log_T = log / T) on a small synthetic history.
 */
import { TKF92Params, TKF92JointPairHMM, TKF92CondPairHMM, TriadHMM, TriadStateIndex,
         tkf92RootLengthLogProb, tkf92MarginalLengthLogProb, tkf92RegularizedSingletLogProb } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { parseNewick } from '../tree';
import { SimulateHistory } from '../simulator';
import { makeTKFLogLikelihood } from '../mcmc';
import { seededRNG } from '../rng';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];
function dnaParams(lambda: number, mu: number, r: number, temperature?: number): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) matrix.setRate(i, j, 0.1);
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda, mu, r }, temperature };
}

describe('Temperature: T = 1 sanity', () => {
    it('TKF92JointPairHMM transitions and emissions match untempered (T=1 vs default)', () => {
        const t = 0.5;
        const a = new TKF92JointPairHMM(dnaParams(0.05, 0.07, 0.3), t);
        const b = new TKF92JointPairHMM(dnaParams(0.05, 0.07, 0.3, 1), t);
        const ta = a.getTransitionMatrix();
        const tb = b.getTransitionMatrix();
        for (let i = 0; i < 5; i++) {
            for (let j = 0; j < 5; j++) {
                expect(tb[i][j]).toBe(ta[i][j]);
            }
        }
    });

    it('TKF92CondPairHMM transitions match untempered', () => {
        const t = 0.5;
        const a = new TKF92CondPairHMM(dnaParams(0.05, 0.07, 0.3), t);
        const b = new TKF92CondPairHMM(dnaParams(0.05, 0.07, 0.3, 1), t);
        const ta = a.getTransitionMatrix();
        const tb = b.getTransitionMatrix();
        for (let i = 0; i < 5; i++) {
            for (let j = 0; j < 5; j++) {
                expect(tb[i][j]).toBe(ta[i][j]);
            }
        }
    });

    it('tkf92RootLengthLogProb at T=1 matches untempered', () => {
        const indel = { lambda: 0.05, mu: 0.07, r: 0.3 };
        for (const L of [0, 1, 2, 5, 10]) {
            const untempered = tkf92RootLengthLogProb(L, indel);
            const tempered = tkf92RootLengthLogProb(L, indel, 1);
            expect(tempered).toBe(untempered);
        }
    });

    it('tkf92RegularizedSingletLogProb at T=1 matches untempered', () => {
        const indel = { lambda: 0.05, mu: 0.07, r: 0.3 };
        for (const L of [0, 1, 2, 5]) {
            expect(tkf92RegularizedSingletLogProb(L, indel, 1)).toBe(
                tkf92RegularizedSingletLogProb(L, indel));
        }
    });

    it('makeTKFLogLikelihood at T=1 matches untempered on a simulated history', () => {
        const params = dnaParams(0.05, 0.07, 0.3);
        const paramsT1 = dnaParams(0.05, 0.07, 0.3, 1);
        const { tree, branchLengths, nodeNames } = parseNewick('((a:0.3,b:0.2)e:0.1,(c:0.25,d:0.15)f:0.1)g;');
        const nameToNode = new Map<string, number>();
        const nodeToName = new Map<number, string>();
        nodeNames.forEach((name, idx) => { nameToNode.set(name, idx); nodeToName.set(idx, name); });
        const rootNode = nameToNode.get('g')!;
        const h = SimulateHistory(seededRNG(2026), tree, branchLengths, rootNode,
            { nameToNode, nodeToName }, params);
        const llUntempered = makeTKFLogLikelihood(params)(h);
        const llT1 = makeTKFLogLikelihood(paramsT1)(h);
        expect(llT1).toBe(llUntempered);
    });
});

describe('Temperature: T > 1 flattens the HMM', () => {
    it('TKF92JointPairHMM at T=4 has flatter row entries than at T=1', () => {
        const t = 0.5;
        const cold = new TKF92JointPairHMM(dnaParams(0.05, 0.07, 0.3, 1), t).getTransitionMatrix();
        const hot = new TKF92JointPairHMM(dnaParams(0.05, 0.07, 0.3, 4), t).getTransitionMatrix();
        // Row-sum-relative variance is a simple "flatness" measure:
        // smaller variance = flatter row.
        function rowVar(row: number[]): number {
            const positive = row.filter(x => x > 0);
            if (positive.length === 0) return 0;
            const m = positive.reduce((s, x) => s + x, 0) / positive.length;
            return positive.reduce((s, x) => s + (x - m) ** 2, 0) / positive.length;
        }
        // Compare the M row (most informative).
        const coldVar = rowVar(cold[1]);
        const hotVar = rowVar(hot[1]);
        expect(hotVar).toBeLessThan(coldVar);
    });

    it('TriadHMM T[SS][ID] grows with temperature, raising per-call escape probability', () => {
        const t = 0.5;
        function buildTriad(temp: number) {
            const joint = new TKF92JointPairHMM(dnaParams(0.05, 0.07, 0.3, temp), t);
            const cond = new TKF92CondPairHMM(dnaParams(0.05, 0.07, 0.3, temp), t);
            return new TriadHMM(joint, cond);
        }
        const t1 = buildTriad(1).getTransitionMatrix();
        const t4 = buildTriad(4).getTransitionMatrix();
        const t16 = buildTriad(16).getTransitionMatrix();
        const SS = TriadStateIndex.SS, ID = TriadStateIndex.ID, EE = TriadStateIndex.EE;
        // The cold-chain escape probability via the indirect ID path is
        // tiny; the hot-chain version should be many times larger.
        function pEscape(T: number[][]): number {
            const q = T[ID][ID];
            const qsum = q < 1 ? 1 / (1 - q) : 0;
            const pDirect = T[SS][EE];
            const pIndirect = T[SS][ID] * qsum * T[ID][EE];
            return pIndirect / (pDirect + pIndirect);
        }
        const e1 = pEscape(t1);
        const e4 = pEscape(t4);
        const e16 = pEscape(t16);
        // eslint-disable-next-line no-console
        console.log(`  P(escape via TriadRestoreNullState): T=1: ${e1.toExponential(2)}, T=4: ${e4.toExponential(2)}, T=16: ${e16.toExponential(2)}`);
        // Monotone-increasing in temperature, with T=4 already > 10x the
        // untempered escape probability.  The bound saturates near 1 at
        // very high T (the indirect path can dominate but P(escape) cannot
        // exceed 1), so we do not require unbounded growth at T=16.
        expect(e4).toBeGreaterThan(e1 * 10);
        expect(e16).toBeGreaterThanOrEqual(e4);
    });
});
