/**
 * F3 Mode-2 model-term densities (\secref{coalescent}, \secref{strictclock}).
 *
 * Increment 1: the constant-Ne Kingman coalescent tree prior + its Ne-Gibbs
 * full conditional, and the strict-clock lognormal.  Pure densities checked
 * against hand-computed values on the 3-leaf timed fixture, plus the term-level
 * `logProb` (which reads the Mode-2 slots) and the Ne-Gibbs operator's Erlang
 * full conditional.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import {
    coalescentLogDensity, neHyperLogPrior, constantCoalescentTerm,
} from '../timetree/coalescent';
import { lognormalLogDensity, strictClockTerm } from '../timetree/clocks';
import { seededRNG } from '../rng';

// 3-leaf rooted timed tree (matches tree-state-timetree.test.ts):
// leaves 0,1,2 at age 0; node 3 = parent(0,1) at 0.5; root 4 at 1.0.
const tree: Tree = new Set<BranchKey>([
    makeBranchKey(0, 3), makeBranchKey(1, 3), makeBranchKey(3, 4), makeBranchKey(2, 4),
]);
const root: Node = 4;
const nodeTimes = new Map<Node, number>([[0, 0], [1, 0], [2, 0], [3, 0.5], [4, 1.0]]);
// N=3, internal ages [0.5,1.0]; S = C(3,2)*0.5 + C(2,2)*0.5 = 1.5 + 0.5 = 2.0.
const S_EXPECTED = 2.0;

function emptyHistory(t: Tree): History {
    return {
        pairwise: new PairwiseAlignmentMap(), tree: t, branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
    };
}

function mode2State(Ne: number, allEqualRate?: number): ChainState {
    const rate = allEqualRate ?? 1.0;
    const clockRates = new Map<BranchKey, number>();
    for (const bk of tree) clockRates.set(bk, rate);
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
        ['tree.clockRates', clockRatesStateSlot(clockRates)],
        ['tree.root', rootStateSlot(root)],
        ['coalescent.Ne', { kind: 'RealArray', value: [Ne] }],
    ]);
    return { history: emptyHistory(tree), extra };
}

describe('F3 constant-Ne coalescent (\\secref{coalescent})', () => {
    it('coalescentLogDensity matches -(N-1)logNe - S/Ne', () => {
        // S = 2.0 (hand-computed above).
        for (const Ne of [0.5, 1.0, 2.0, 7.3]) {
            const expected = -(3 - 1) * Math.log(Ne) - S_EXPECTED / Ne;
            expect(coalescentLogDensity([0.5, 1.0], 3, Ne)).toBeCloseTo(expected, 12);
        }
    });

    it('returns -Infinity on time-order violation and non-positive Ne', () => {
        expect(coalescentLogDensity([1.0, 0.5], 3, 2.0)).toBe(-Infinity); // descending ages
        expect(coalescentLogDensity([0.5, 1.0], 3, 0)).toBe(-Infinity);
        expect(coalescentLogDensity([0.5, 1.0], 3, -1)).toBe(-Infinity);
    });

    it('neHyperLogPrior = log rate - rate/Ne - 2 log Ne (1/Ne~Exp(rate) with Jacobian)', () => {
        const Ne = 2.0, rate = 1.5;
        expect(neHyperLogPrior(Ne, rate)).toBeCloseTo(Math.log(rate) - rate / Ne - 2 * Math.log(Ne), 12);
        expect(neHyperLogPrior(0, 1)).toBe(-Infinity);
    });

    it('term logProb = coalescent density + Ne hyperprior, reading the Mode-2 slots', () => {
        const term = constantCoalescentTerm({ neHyperRate: 1 });
        const Ne = 2.0;
        const expected = coalescentLogDensity([0.5, 1.0], 3, Ne) + neHyperLogPrior(Ne, 1);
        expect(term.logProb(mode2State(Ne))).toBeCloseTo(expected, 12);
        // sanity: -2 ln2 - 2/2  +  (0 - 1/2 - 2 ln2)  = -4 ln2 - 1.5
        expect(term.logProb(mode2State(2.0))).toBeCloseTo(-4 * Math.log(2) - 1.5, 12);
    });

    it('term logProb throws without Mode-2 node times', () => {
        const term = constantCoalescentTerm();
        const noTimes: ChainState = {
            history: emptyHistory(tree),
            extra: new Map<string, StateSlot>([['coalescent.Ne', { kind: 'RealArray', value: [2.0] }]]),
        };
        expect(() => term.logProb(noTimes)).toThrow(/Mode 2/);
    });

    it('Ne-Gibbs operator draws the Erlang full conditional Gamma(N, S+rate)', () => {
        const neHyperRate = 1.0;
        const term = constantCoalescentTerm({ neHyperRate });
        const op = term.operators[0];
        expect(op.kind).toBe('gibbs');
        const beta = S_EXPECTED + neHyperRate; // = 3.0
        const N = 3;
        // x = 1/Ne ~ Gamma(shape=N, rate=beta): mean N/beta, var N/beta^2.
        const rng = seededRNG(20260617);
        const start = mode2State(2.0);
        // Structural properties checked once (out of the statistical hot loop):
        const first = op.propose(start, rng);
        expect(first.logHR).toBe(0); // gibbs: logHR ignored, but conventionally 0
        expect((first.proposed.extra.get('coalescent.Ne')!.value as number[])[0]).toBeGreaterThan(0);
        expect(first.proposed.history).toBe(start.history); // history untouched; only Ne changes
        // Statistical check on the Erlang mean.
        let sumX = 0;
        const M = 50000;
        for (let i = 0; i < M; i++) {
            const Ne = (op.propose(start, rng).proposed.extra.get('coalescent.Ne')!.value as number[])[0];
            sumX += 1 / Ne;
        }
        const meanX = sumX / M;
        const expectedMeanX = N / beta; // = 1.0
        // SD of the sample mean = sqrt(N/beta^2 / M) ~ 2.6e-3; tolerance is ~7.7-sigma.
        expect(Math.abs(meanX - expectedMeanX)).toBeLessThan(0.02);
    });

    it('sampleInitial draws Ne from the 1/Ne~Exp(rate) prior (positive, finite)', () => {
        const term = constantCoalescentTerm({ neHyperRate: 2.0 });
        const rng = seededRNG(11);
        const slots = term.sampleInitial(rng, { history: emptyHistory(tree), extra: new Map() });
        const Ne = (slots.get('coalescent.Ne')!.value as number[])[0];
        expect(Ne).toBeGreaterThan(0);
        expect(Number.isFinite(Ne)).toBe(true);
    });
});

describe('F3 strict clock (\\secref{strictclock})', () => {
    it('lognormalLogDensity matches -log(x sigma sqrt2pi) - (logx-M)^2/(2 sigma^2)', () => {
        for (const [x, M, sigma] of [[0.5, 0, 1], [1.0, 0, 1], [2.7, 0.3, 0.8]] as const) {
            const expected = -Math.log(x * sigma * Math.sqrt(2 * Math.PI))
                - (Math.log(x) - M) ** 2 / (2 * sigma * sigma);
            expect(lognormalLogDensity(x, M, sigma)).toBeCloseTo(expected, 12);
        }
        expect(lognormalLogDensity(0, 0, 1)).toBe(-Infinity);
        expect(lognormalLogDensity(-1, 0, 1)).toBe(-Infinity);
    });

    it('strict-clock term scores ONE lognormal on the common rate', () => {
        const term = strictClockTerm({ logMean: 0, logSd: 1 });
        const rho = 0.5;
        expect(term.logProb(mode2State(2.0, rho))).toBeCloseTo(lognormalLogDensity(rho, 0, 1), 12);
        // independent of how many branches carry that common rate (scored once)
        expect(term.logProb(mode2State(2.0, 1.3))).toBeCloseTo(lognormalLogDensity(1.3, 0, 1), 12);
    });

    it('throws if clock rates are unequal (strict invariant) or slot absent', () => {
        const term = strictClockTerm();
        const unequal = new Map<BranchKey, number>();
        let i = 0;
        for (const bk of tree) unequal.set(bk, 1.0 + 0.1 * i++); // 1.0,1.1,1.2,1.3
        const bad: ChainState = {
            history: emptyHistory(tree),
            extra: new Map<string, StateSlot>([['tree.clockRates', clockRatesStateSlot(unequal)]]),
        };
        expect(() => term.logProb(bad)).toThrow(/not all equal/);
        const noRates: ChainState = { history: emptyHistory(tree), extra: new Map() };
        expect(() => term.logProb(noRates)).toThrow(/Mode 2/);
    });

    it('strictClockTerm validates its hyperparameters', () => {
        expect(() => strictClockTerm({ logSd: 0 })).toThrow(/logSd/);
        expect(() => strictClockTerm({ logSd: -1 })).toThrow(/logSd/);
        expect(() => strictClockTerm({ logMean: Infinity })).toThrow(/logMean/);
    });
});
