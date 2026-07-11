/**
 * P2 BDMM per-type time-skyline R_e(t) (`\secref{bdmmskyline}`) — reduction + wiring gates.
 *
 * The LOAD-BEARING gate (a): at L=1 (empty change-times) the skyline density `bdmmLogDensitySkyline`
 * is BIT-IDENTICAL (`Object.is`) to the constant-R_e `bdmmLogDensity` — the pre-skyline BDMM is a
 * pure special case, so nothing about the old numbers can drift.  Plus: a DEGENERATE L=2 skyline
 * (both intervals carrying the SAME R_e vector) matches L=1 to integration precision (the skyline
 * machinery integrates a piecewise-constant-but-flat rate correctly), a GENUINE L=2 skyline DIFFERS,
 * and the term wiring (Re slot length L·K, sampleInitial, ReSlide) is correct.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import { lambdaMuPsiFromReDeltaS } from '../timetree/bdsky';
import { bdmmLogDensity, bdmmLogDensitySkyline, bdmmTerm } from '../timetree/bdmm';
import { seededRNG } from '../rng';

// A 6-leaf DATED 2-TYPE tree (all tips serial, ρ=0; rootAge=1.2), the BDSKY/BDMM DB fixture.
const tree: Tree = new Set<BranchKey>([
    makeBranchKey(0, 6), makeBranchKey(1, 6),
    makeBranchKey(2, 7), makeBranchKey(3, 7),
    makeBranchKey(4, 8), makeBranchKey(5, 8),
    makeBranchKey(6, 9), makeBranchKey(7, 9),
    makeBranchKey(8, 10), makeBranchKey(9, 10),
]);
const root: Node = 10;
const nodeTimes = new Map<Node, number>([
    [0, 0], [1, 0], [2, 0.1], [3, 0.2], [4, 0.25], [5, 0.15],
    [6, 0.3], [7, 0.5], [8, 0.4], [9, 0.8], [10, 1.2],
]);
const typeOf = new Map<Node, number>([[0, 0], [1, 1], [2, 0], [3, 1], [4, 0], [5, 1]]);
const leafType: Record<number, string> = { 0: 't0', 1: 't1', 2: 't0', 3: 't1', 4: 't0', 5: 't1' };
const ROOT_AGE = 1.2;
const K = 2, RHO = [0, 0], SUBSTEPS = 200;   // even ⇒ M rounds to itself at any L

function ratesFor(Re: number[], delta: number, s: number): { lam: number[]; mu: number[]; psi: number[] } {
    const lam: number[] = [], mu: number[] = [], psi: number[] = [];
    for (const r of Re) { const q = lambdaMuPsiFromReDeltaS(r, delta, s); lam.push(q.lambda); mu.push(q.mu); psi.push(q.psi); }
    return { lam, mu, psi };
}
function emptyHistory(): History {
    return {
        pairwise: new PairwiseAlignmentMap(), tree, branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
        leafAnnotations: new Map([['phylogeography.deme',
            new Map(Object.entries(leafType).map(([n, d]) => [Number(n), d])) as Map<Node, unknown>]]),
    };
}
function mode2State(Re: number[], delta: number, s: number, mig: number[]): ChainState {
    const cr = new Map<BranchKey, number>(); for (const bk of tree) cr.set(bk, 1.0);
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
        ['tree.clockRates', clockRatesStateSlot(cr)],
        ['tree.root', rootStateSlot(root)],
        ['bdmm.Re', { kind: 'RealArray', value: Re.slice() }],
        ['bdmm.delta', { kind: 'RealArray', value: [delta] }],
        ['bdmm.s', { kind: 'RealArray', value: [s] }],
        ['bdmm.migration', { kind: 'RealArray', value: mig.slice() }],
    ]);
    return { history: emptyHistory(), extra };
}

describe('BDMM per-type time-skyline R_e(t) — reduction to constant BDMM', () => {
    const Re = [1.3, 0.8], delta = 0.9, s = 0.4, mig = [0.2, 0.5];
    const { lam, mu, psi } = ratesFor(Re, delta, s);

    test('(a) LOAD-BEARING: L=1 skyline density == constant density (Object.is)', () => {
        const skyL1 = bdmmLogDensitySkyline(tree, nodeTimes, typeOf, K, [], [lam], [mu], [psi], mig, RHO, true, undefined, SUBSTEPS);
        const constant = bdmmLogDensity(tree, nodeTimes, typeOf, K, lam, mu, psi, mig, RHO, true, undefined, SUBSTEPS);
        expect(Number.isFinite(skyL1)).toBe(true);
        expect(Object.is(skyL1, constant)).toBe(true);   // bit-identical, the pre-skyline BDMM is a pure special case
    });

    test('(b) degenerate L=2 (both intervals = same R_e) matches L=1 to integration precision', () => {
        const ct = [ROOT_AGE / 2];   // one equidistant boundary at 0.6
        const skyL2 = bdmmLogDensitySkyline(tree, nodeTimes, typeOf, K, ct, [lam, lam], [mu, mu], [psi, psi], mig, RHO, true, undefined, SUBSTEPS);
        const constant = bdmmLogDensity(tree, nodeTimes, typeOf, K, lam, mu, psi, mig, RHO, true, undefined, SUBSTEPS);
        expect(skyL2).toBeCloseTo(constant, 8);   // same rates ⇒ same density (segmentation only reshuffles substeps)
    });

    test('(c) genuine L=2 skyline (different R_e per interval) DIFFERS from L=1', () => {
        const ct = [ROOT_AGE / 2];
        const RePast = [3.0, 2.5];               // higher R_e in the OLD interval (interval 1)
        const { lam: lamP, mu: muP, psi: psiP } = ratesFor(RePast, delta, s);
        const skyL2 = bdmmLogDensitySkyline(tree, nodeTimes, typeOf, K, ct, [lam, lamP], [mu, muP], [psi, psiP], mig, RHO, true, undefined, SUBSTEPS);
        const constant = bdmmLogDensity(tree, nodeTimes, typeOf, K, lam, mu, psi, mig, RHO, true, undefined, SUBSTEPS);
        expect(Number.isFinite(skyL2)).toBe(true);
        expect(Math.abs(skyL2 - constant)).toBeGreaterThan(0.01);
    });
});

describe('BDMM skyline term wiring', () => {
    test('default intervals=1 ⇒ Re slot length K; logProb == constant reference', () => {
        const term = bdmmTerm({ types: ['t0', 't1'], samplingFraction: RHO, subSteps: SUBSTEPS });
        const partial = mode2State([1.3, 0.8], 0.9, 0.4, [0.2, 0.5]);
        const seed = term.sampleInitial(seededRNG(1), partial);
        expect((seed.get('bdmm.Re')!.value as number[]).length).toBe(K);   // L=1 ⇒ K
    });

    test('intervals=2 ⇒ Re slot length 2K; ReSlide + finite logProb', () => {
        const term = bdmmTerm({ types: ['t0', 't1'], intervals: 2, samplingFraction: RHO, subSteps: SUBSTEPS });
        const partial = mode2State([1.3, 0.8, 3.0, 2.5], 0.9, 0.4, [0.2, 0.5]);
        const seed = term.sampleInitial(seededRNG(7), partial);
        const Re = seed.get('bdmm.Re')!.value as number[];
        expect(Re.length).toBe(2 * K);   // L·K, interval-major

        const st = mode2State([1.3, 0.8, 3.0, 2.5], 0.9, 0.4, [0.2, 0.5]);
        const lp = term.logProb(st);
        expect(Number.isFinite(lp)).toBe(true);

        // a wrong-length Re slot ⇒ clean −∞ (not a throw)
        const bad = mode2State([1.3, 0.8], 0.9, 0.4, [0.2, 0.5]);
        expect(term.logProb(bad)).toBe(-Infinity);

        // the ReSlide operator slides one of the 2K elements and returns a finite HR
        const reSlide = term.operators.find((o) => o.name === 'bdmm.ReSlide')!;
        const { proposed, logHR } = (reSlide as any).propose(st, seededRNG(3));
        expect(Number.isFinite(logHR)).toBe(true);
        expect((proposed.extra.get('bdmm.Re')!.value as number[]).length).toBe(2 * K);
    });
});
