/**
 * F3 Yule (pure-birth) tree prior (`\secref{yuleprior}`) — the density, the tree
 * statistics, the term's logProb reading the Mode-2 slots, and the conjugate-Gamma
 * λ-Gibbs move.  Mirrors timetree-terms.test.ts (the coalescent sibling).
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import {
    yuleLogDensity, yuleTreeStats, rootAgeLogPrior, yuleTerm, yuleTermFixedLambda,
} from '../timetree/yule';
import { seededRNG } from '../rng';

// The same 3-leaf rooted timed tree as timetree-terms.test.ts:
// leaves 0,1,2 at age 0; node 3 = parent(0,1) at 0.5; root 4 at 1.0.
const tree: Tree = new Set<BranchKey>([
    makeBranchKey(0, 3), makeBranchKey(1, 3), makeBranchKey(3, 4), makeBranchKey(2, 4),
]);
const root: Node = 4;
const nodeTimes = new Map<Node, number>([[0, 0], [1, 0], [2, 0], [3, 0.5], [4, 1.0]]);
// N=3; L = |0-.5|+|0-.5|+|.5-1|+|0-1| = .5+.5+.5+1 = 2.5; rootAge = 1.0.
const N_EXPECTED = 3, L_EXPECTED = 2.5, ROOT_EXPECTED = 1.0;

function emptyHistory(t: Tree): History {
    return {
        pairwise: new PairwiseAlignmentMap(), tree: t, branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
    };
}

function mode2State(extraSlots: [string, StateSlot][] = []): ChainState {
    const clockRates = new Map<BranchKey, number>();
    for (const bk of tree) clockRates.set(bk, 1.0);
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
        ['tree.clockRates', clockRatesStateSlot(clockRates)],
        ['tree.root', rootStateSlot(root)],
        ...extraSlots,
    ]);
    return { history: emptyHistory(tree), extra };
}

describe('F3 Yule tree prior (\\secref{yuleprior})', () => {
    it('yuleTreeStats reads N, total tree length, and root age from the timed tree', () => {
        const { N, treeLen, rootAge } = yuleTreeStats(tree, nodeTimes);
        expect(N).toBe(N_EXPECTED);
        expect(treeLen).toBeCloseTo(L_EXPECTED, 12);
        expect(rootAge).toBeCloseTo(ROOT_EXPECTED, 12);
    });

    it('yuleLogDensity = (N-2) log λ − λ L', () => {
        for (const lambda of [0.3, 1.0, 2.0, 5.5]) {
            expect(yuleLogDensity(3, 2.5, lambda)).toBeCloseTo((3 - 2) * Math.log(lambda) - lambda * 2.5, 12);
        }
    });

    it('yuleLogDensity is −∞ for non-positive λ', () => {
        expect(yuleLogDensity(3, 2.5, 0)).toBe(-Infinity);
        expect(yuleLogDensity(3, 2.5, -1)).toBe(-Infinity);
    });

    it('term logProb = Yule density + λ Exp-prior + root-age Exp-prior, reading Mode-2 slots', () => {
        const term = yuleTerm({ lambdaPriorRate: 1, rootAgePriorRate: 1 });
        const lambda = 1.7;
        const st = mode2State([['yule.lambda', { kind: 'RealArray', value: [lambda] }]]);
        const expected = yuleLogDensity(3, 2.5, lambda)
            + (Math.log(1) - 1 * lambda)                    // λ ~ Exp(1)
            + rootAgeLogPrior(ROOT_EXPECTED, 1);
        expect(term.logProb(st)).toBeCloseTo(expected, 12);
        expect(term.ownsTreePrior).toBe(true);
        expect(term.providesTimeCalibration).toBe(true);
        expect(term.name).toBe('yule');
    });

    it('fixed-λ term logProb = Yule density + root-age prior (no λ prior, no operators)', () => {
        const term = yuleTermFixedLambda(2.0, { rootAgePriorRate: 1 });
        const st = mode2State();
        const expected = yuleLogDensity(3, 2.5, 2.0) + rootAgeLogPrior(ROOT_EXPECTED, 1);
        expect(term.logProb(st)).toBeCloseTo(expected, 12);
        expect(term.operators.length).toBe(0);
    });

    it('term logProb throws without Mode-2 node times', () => {
        const term = yuleTerm();
        const noTimes: ChainState = { history: emptyHistory(tree), extra: new Map([['yule.lambda', { kind: 'RealArray', value: [1] }]]) };
        expect(() => term.logProb(noTimes)).toThrow(/Mode 2/);
    });

    it('λ-Gibbs samples the exact conjugate Gamma(N-1, L+rate)', () => {
        const rate = 1, term = yuleTerm({ lambdaPriorRate: rate });
        const op = term.operators.find(o => o.name === 'yule.lambdaGibbs')!;
        expect(op.kind).toBe('gibbs');
        const rng = seededRNG(20260701);
        let sum = 0, sum2 = 0; const M = 8000;
        let st = mode2State([['yule.lambda', { kind: 'RealArray', value: [1] }]]);
        for (let i = 0; i < M; i++) {
            const { proposed, logHR } = op.propose(st, rng);
            expect(logHR).toBe(0);
            const lam = (proposed.extra.get('yule.lambda')!.value as number[])[0];
            sum += lam; sum2 += lam * lam; st = proposed;
        }
        const mean = sum / M, varr = sum2 / M - mean * mean;
        // Gamma(shape=N-1=2, rate=L+rate=3.5): mean 2/3.5, var 2/3.5².
        expect(mean).toBeCloseTo(2 / 3.5, 1);
        expect(varr).toBeCloseTo(2 / (3.5 * 3.5), 1);
    });

    it('sampleInitial seeds a positive λ from Exp(rate)', () => {
        const init = yuleTerm({ lambdaPriorRate: 2 }).sampleInitial(seededRNG(3), mode2State());
        const lam = (init.get('yule.lambda')!.value as number[])[0];
        expect(lam).toBeGreaterThan(0);
        expect(Number.isFinite(lam)).toBe(true);
    });
});
