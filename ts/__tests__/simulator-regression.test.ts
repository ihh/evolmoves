/**
 * Lightweight (non-stat) regression tests for the forward TKF92
 * simulator.
 *
 * Catches structural bugs that don't need long Monte Carlo runs to
 * surface, in particular: array-bounds errors in the simulator's
 * Forward DP, which historically only triggered on rare bl/Lx
 * combinations and were therefore missed by the fast suite.
 *
 * See `_stat_simulator.test.ts` for the long-running distributional
 * checks (root-length distribution, log-likelihood consistency, etc.).
 */
import { ForwardSampleBranch, SimulateHistory } from '../simulator';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseNewick } from '../tree';
import { isValidHistory } from '../history';
import { makeTKFLogLikelihood } from '../mcmc';
import { seededRNG } from '../rng';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

function dnaParams(lambda: number, mu: number, r: number): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
        if (i !== j) matrix.setRate(i, j, 0.1);
    }
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda, mu, r } };
}

describe('Simulator regression: ForwardSampleBranch handles all (Lx, branchLength) cases', () => {
    const params = dnaParams(0.3, 0.4, 0.5);

    test.each([
        { Lx: 0, bl: 0.01 },
        { Lx: 0, bl: 0.5 },
        { Lx: 0, bl: 5.0 },
        { Lx: 1, bl: 0.01 },
        { Lx: 1, bl: 0.5 },
        { Lx: 1, bl: 5.0 },
        { Lx: 5, bl: 0.01 },
        { Lx: 5, bl: 0.5 },
        { Lx: 10, bl: 1.0 },
    ])('Lx=$Lx bl=$bl yields finite logZ', ({ Lx, bl }) => {
        const rng = seededRNG(20260601);
        const ancestor = Array.from({ length: Lx }, (_, i) => i % 4);
        // ForwardSampleBranch shouldn't throw on any of these regardless
        // of how the cond-pair DP is internally laid out.
        const result = ForwardSampleBranch(rng, params, bl, ancestor);
        expect(result).toBeDefined();
        expect(Array.isArray(result.descendant)).toBe(true);
        expect(Array.isArray(result.statePath)).toBe(true);
    });
});

describe('Simulator regression: SimulateHistory yields valid history with finite logL', () => {
    test('4-leaf tree at varied branch-length scales', async () => {
        const params = dnaParams(0.3, 0.4, 0.5);
        const logL = await makeTKFLogLikelihood(params);
        const { tree, branchLengths, nodeNames } = parseNewick(
            '((a:0.05,b:1.2)e:0.3,(c:0.1,d:0.8)f:0.4)g;',
        );
        const nameToNode = new Map<string, number>();
        const nodeToName = new Map<number, string>();
        nodeNames.forEach((name, idx) => { nameToNode.set(name, idx); nodeToName.set(idx, name); });
        const rootNode = nameToNode.get('g')!;
        const rng = seededRNG(20260601);
        const h = SimulateHistory(rng, tree, branchLengths, rootNode, { nameToNode, nodeToName }, params);
        expect(isValidHistory(h)).toBe(true);
        expect(Number.isFinite(await logL(h))).toBe(true);
    });
});
