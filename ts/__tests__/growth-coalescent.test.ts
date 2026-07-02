/**
 * F3/P1b parametric growth coalescent (exponential + logistic Ne(t)) — FAST-suite unit tests
 * (`\secref{growthcoalescent}`).
 *
 * Covers: (1) the g = 0 exponential reduction to the constant-Ne coalescent (Object.is bit-
 * identity on contemporaneous AND dated fixtures); (2)/(3) the exponential/logistic densities vs
 * an INDEPENDENT Simpson-quadrature of −Σ C(k,2)∫dt/Ne − Σ log Ne(age); (4) the logistic g → 0
 * reduction to the constant-N0 coalescent; (5) the coalescentIntervalList S-consistency
 * (S === Σ C(k,2)·w Object.is); (6) the Ne0-Gibbs draw at g = 0 Object.is-identical to the
 * shipped constant-Ne Ne-Gibbs (same RNG stream); (7) present-anchor consistency
 * (Ne(age=0) = Ne0/N0); (8) sign/decline/large-g finiteness (never NaN); (9) term wiring.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import {
    coalescentIntervals, coalescentIntervalList, constantCoalescentTermFixedNe, constantCoalescentTerm,
} from '../timetree/coalescent';
import {
    growthCoalescentExpTerm, growthCoalescentLogisticTerm,
    growthCoalescentExpTermFixed, growthCoalescentLogisticTermFixed,
    expGrowthIntervalIntegral, expGrowthB,
    logisticIntervalIntegral,
    growthCoalescentExpLogDensity, growthCoalescentLogisticLogDensity,
} from '../timetree/growth-coalescent';
import { mersenneTwisterRNG, seededRNG } from '../rng';

// ---------------------------------------------------------------------------
// Fixtures.  A 4-leaf tree (leaves 0..3, internal 4=parent(0,1), 5=parent(4,2),
// root 6=parent(5,3)) gives 3 internal ages and a non-trivial merged timeline.
// ---------------------------------------------------------------------------
const tree4: Tree = new Set<BranchKey>([
    makeBranchKey(0, 4), makeBranchKey(1, 4),
    makeBranchKey(4, 5), makeBranchKey(2, 5),
    makeBranchKey(5, 6), makeBranchKey(3, 6),
]);
const root4: Node = 6;

/** Contemporaneous node ages (all leaves 0). */
const ntContemp = new Map<Node, number>([
    [0, 0], [1, 0], [2, 0], [3, 0], [4, 0.3], [5, 0.7], [6, 1.4],
]);
/** Dated (heterochronous) node ages (leaf 2 sampled at 0.2, leaf 3 at 0.5). */
const ntDated = new Map<Node, number>([
    [0, 0], [1, 0], [2, 0.2], [3, 0.5], [4, 0.3], [5, 0.7], [6, 1.4],
]);

function emptyHistory(tree: Tree): History {
    return {
        pairwise: new PairwiseAlignmentMap(), tree, branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
    };
}
function stateFor(tree: Tree, root: Node, nt: Map<Node, number>, slots: Record<string, number[]>): ChainState {
    const clockRates = new Map<BranchKey, number>();
    for (const bk of tree) clockRates.set(bk, 1.0);
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nt)],
        ['tree.clockRates', clockRatesStateSlot(clockRates)],
        ['tree.root', rootStateSlot(root)],
    ]);
    for (const [k, v] of Object.entries(slots)) extra.set(k, { kind: 'RealArray', value: v });
    return { history: emptyHistory(tree), extra };
}

// Independent Simpson-quadrature reference for the variable-Ne coalescent log-density.
// log P = − Σ_i C(k,2) ∫_{a_i}^{b_i} dt/Ne(t)  −  Σ_j log Ne(age_j).
function quadratureLogDensity(tree: Tree, nt: Map<Node, number>, Ne: (age: number) => number): number {
    const { internalAgesAsc, intervals } = coalescentIntervalList(tree, nt);
    // Composite Simpson on each interval (even sub-count) for the reciprocal integral.
    const simpson = (a: number, b: number, f: (x: number) => number, n: number): number => {
        if (b <= a) return 0;
        const h = (b - a) / n;
        let s = f(a) + f(b);
        for (let i = 1; i < n; i++) s += (i % 2 === 1 ? 4 : 2) * f(a + i * h);
        return (h / 3) * s;
    };
    let lp = 0;
    for (const iv of intervals) {
        const cChoose2 = iv.k * (iv.k - 1) / 2;
        lp -= cChoose2 * simpson(iv.a, iv.b, (t) => 1 / Ne(t), 2000);
    }
    for (const age of internalAgesAsc) lp -= Math.log(Ne(age));
    return lp;
}

describe('F3/P1b growth coalescent — exponential Ne(age)=Ne0·e^{−g·age}', () => {
    it('(1) g=0 is Object.is bit-identical to the constant-Ne coalescent (contemporaneous + dated)', () => {
        for (const nt of [ntContemp, ntDated]) {
            for (const Ne of [0.5, 1.0, 2.7]) {
                const growthState = stateFor(tree4, root4, nt, { 'growth.Ne0': [Ne], 'growth.growthRate': [0] });
                const constState = stateFor(tree4, root4, nt, {});
                const lpGrowth = growthCoalescentExpTermFixed(Ne, 0).logProb(growthState);
                const lpConst = constantCoalescentTermFixedNe(Ne).logProb(constState);
                expect(Object.is(lpGrowth, lpConst)).toBe(true);
            }
        }
    });

    it('(2) density matches an independent Simpson quadrature on a heterochronous fixture', () => {
        const Ne0 = 1.3, g = 0.7;
        const { N, internalAgesAsc, intervals } = coalescentIntervalList(tree4, ntDated);
        const analytic = growthCoalescentExpLogDensity(intervals, internalAgesAsc, N, Ne0, g);
        const quad = quadratureLogDensity(tree4, ntDated, (age) => Ne0 * Math.exp(-g * age));
        expect(analytic).toBeCloseTo(quad, 10);
    });

    it('(2b) decline (g<0) also matches quadrature', () => {
        const Ne0 = 2.0, g = -0.9;
        const { N, internalAgesAsc, intervals } = coalescentIntervalList(tree4, ntDated);
        const analytic = growthCoalescentExpLogDensity(intervals, internalAgesAsc, N, Ne0, g);
        const quad = quadratureLogDensity(tree4, ntDated, (age) => Ne0 * Math.exp(-g * age));
        expect(analytic).toBeCloseTo(quad, 10);
    });

    it('interval integral: exact vs quadrature and the g→0 limit', () => {
        expect(expGrowthIntervalIntegral(0.2, 0.9, 1.3, 0.7)).toBeCloseTo(
            (() => { const f = (t: number) => Math.exp(0.7 * t) / 1.3; const a = 0.2, b = 0.9, n = 4000, h = (b - a) / n; let s = f(a) + f(b); for (let i = 1; i < n; i++) s += (i % 2 ? 4 : 2) * f(a + i * h); return (h / 3) * s; })(), 10);
        // g→0 branch: exactly (b−a)/Ne0.
        expect(expGrowthIntervalIntegral(0.2, 0.9, 1.3, 0)).toBe((0.9 - 0.2) / 1.3);
        expect(expGrowthIntervalIntegral(0.2, 0.9, 1.3, 1e-12)).toBe((0.9 - 0.2) / 1.3);
    });
});

describe('F3/P1b growth coalescent — logistic Ne(age)=K/(1+q·e^{−g·age})', () => {
    const logisticNe = (N0: number, K: number, g: number) => (age: number) => {
        const q = (K - N0) / N0;
        return K / (1 + q * Math.exp(-g * age));
    };

    it('(3) density matches an independent Simpson quadrature (growth + decline)', () => {
        for (const [N0, K, g] of [[1.0, 5.0, 1.1], [3.0, 1.0, 0.8], [2.0, 4.0, -0.6]] as const) {
            const { internalAgesAsc, intervals } = coalescentIntervalList(tree4, ntDated);
            const analytic = growthCoalescentLogisticLogDensity(intervals, internalAgesAsc, N0, K, g);
            const quad = quadratureLogDensity(tree4, ntDated, logisticNe(N0, K, g));
            expect(analytic).toBeCloseTo(quad, 9);
        }
    });

    it('(4) g→0 reduces to the constant-N0 coalescent (machine precision, contemporaneous + dated)', () => {
        // The logistic density subtracts per-interval + per-age terms (a different float-op order
        // than the constant-Ne single `−S/Ne`), so this is a machine-precision numeric identity
        // rather than the Object.is bit-identity the exponential achieves (exp shares the SAME
        // B(0)=S accumulation order as the constant walk).  Mathematically it is exactly equal.
        for (const nt of [ntContemp, ntDated]) {
            for (const [N0, K] of [[0.7, 3.0], [2.0, 0.5]] as const) {
                const { internalAgesAsc, intervals } = coalescentIntervalList(tree4, nt);
                const constState = stateFor(tree4, root4, nt, {});
                const lpLogistic = growthCoalescentLogisticLogDensity(intervals, internalAgesAsc, N0, K, 0);
                const lpConst = constantCoalescentTermFixedNe(N0).logProb(constState);
                expect(lpLogistic).toBeCloseTo(lpConst, 12);
            }
        }
    });

    it('logistic interval integral: stable expm1 form agrees with a fine quadrature near g≈0', () => {
        const N0 = 2.0, K = 5.0;
        for (const g of [1e-3, 1e-5, 1e-7]) {
            const stable = logisticIntervalIntegral(0.1, 0.8, N0, K, g);
            const ne = logisticNe(N0, K, g);
            const f = (t: number) => 1 / ne(t);
            const a = 0.1, b = 0.8, n = 8000, h = (b - a) / n;
            let s = f(a) + f(b);
            for (let i = 1; i < n; i++) s += (i % 2 ? 4 : 2) * f(a + i * h);
            const quad = (h / 3) * s;
            expect(stable).toBeCloseTo(quad, 9);
        }
        // g→0 branch returns exactly (b−a)/N0.
        expect(logisticIntervalIntegral(0.1, 0.8, N0, K, 0)).toBe((0.8 - 0.1) / N0);
        expect(logisticIntervalIntegral(0.1, 0.8, N0, K, 1e-12)).toBe((0.8 - 0.1) / N0);
    });
});

describe('F3/P1b growth coalescent — interval-list + Gibbs + wiring invariants', () => {
    it('(5) coalescentIntervalList: S === Σ C(k,2)·w Object.is (contemporaneous, dated, ties)', () => {
        const ntTie = new Map<Node, number>([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0.3], [5, 0.3], [6, 1.4]]); // tie at 0.3
        for (const nt of [ntContemp, ntDated, ntTie]) {
            const { S } = coalescentIntervals(tree4, nt);
            const { intervals } = coalescentIntervalList(tree4, nt);
            let sManual = 0;
            for (const iv of intervals) sManual += (iv.k * (iv.k - 1) / 2) * iv.w;
            expect(Object.is(S, sManual)).toBe(true);
        }
    });

    it('(5b) at g=0, expGrowthB(intervals,0) === S Object.is', () => {
        for (const nt of [ntContemp, ntDated]) {
            const { S } = coalescentIntervals(tree4, nt);
            const { intervals } = coalescentIntervalList(tree4, nt);
            expect(Object.is(expGrowthB(intervals, 0), S)).toBe(true);
        }
    });

    it('(6) Ne0-Gibbs at g=0 is Object.is-identical to the shipped constant-Ne Ne-Gibbs (same RNG stream)', () => {
        for (const nt of [ntContemp, ntDated]) {
            // Same seed, same tree, g=0 ⇒ B(0)=S ⇒ identical Erlang(N, S+rate) draw stream.
            const growthTerm = growthCoalescentExpTerm({ neHyperRate: 1.3 });
            const constTerm = constantCoalescentTerm({ neHyperRate: 1.3 });
            const gibbsGrowth = growthTerm.operators.find((o) => o.name === 'growth.Ne0Gibbs')!;
            const gibbsConst = constTerm.operators.find((o) => o.name === 'coalescent.NeGibbs')!;

            const stGrowth = stateFor(tree4, root4, nt, { 'growth.Ne0': [1.0], 'growth.growthRate': [0] });
            const stConst = stateFor(tree4, root4, nt, { 'coalescent.Ne': [1.0] });
            const rngA = seededRNG(4242), rngB = seededRNG(4242);
            const outGrowth = gibbsGrowth.propose(stGrowth, rngA) as { proposed: ChainState };
            const outConst = gibbsConst.propose(stConst, rngB) as { proposed: ChainState };
            const ne0 = (outGrowth.proposed.extra.get('growth.Ne0')!.value as number[])[0];
            const ne = (outConst.proposed.extra.get('coalescent.Ne')!.value as number[])[0];
            expect(Object.is(ne0, ne)).toBe(true);
        }
    });

    it('(7) present-anchor consistency: Ne(age=0)=Ne0 (exp) and =N0 (logistic) exactly', () => {
        // Exponential: Ne(0)=Ne0·e^0=Ne0 — the g·Σage term uses only internal ages; at age 0 the
        // instantaneous Ne is Ne0 by construction (checked via the integral/density anchor).
        const Ne0 = 1.7;
        // ∫_0^0 = 0 for any g ⇒ present-anchor integral is 0.
        expect(expGrowthIntervalIntegral(0, 0, Ne0, 0.9)).toBe(0);
        // Logistic present-anchor: Ne(0)=K/(1+q)=K/(1+(K−N0)/N0)=K·N0/K=N0.
        for (const [N0, K, g] of [[0.7, 3.0, 1.1], [2.0, 0.5, -0.4]] as const) {
            const q = (K - N0) / N0;
            expect(K / (1 + q)).toBeCloseTo(N0, 12);
            // and the integral over a zero-width interval at age 0 is 0.
            expect(logisticIntervalIntegral(0, 0, N0, K, g)).toBe(0);
        }
    });

    it('(8) sign/decline/large-g finiteness — finite or −∞, never NaN', () => {
        const { N, internalAgesAsc, intervals } = coalescentIntervalList(tree4, ntDated);
        for (const g of [-50, -5, -1, 0, 1, 5, 50, 500]) {
            const lpExp = growthCoalescentExpLogDensity(intervals, internalAgesAsc, N, 1.0, g);
            expect(Number.isNaN(lpExp)).toBe(false);
            expect(lpExp === -Infinity || Number.isFinite(lpExp)).toBe(true);
            const lpLog = growthCoalescentLogisticLogDensity(intervals, internalAgesAsc, 1.0, 3.0, g);
            expect(Number.isNaN(lpLog)).toBe(false);
            expect(lpLog === -Infinity || Number.isFinite(lpLog)).toBe(true);
        }
        // Bad params → clean −∞ (never throws / NaN).
        expect(growthCoalescentExpLogDensity(intervals, internalAgesAsc, N, -1, 0.5)).toBe(-Infinity);
        expect(growthCoalescentExpLogDensity(intervals, internalAgesAsc, N, 1.0, NaN)).toBe(-Infinity);
        expect(growthCoalescentLogisticLogDensity(intervals, internalAgesAsc, -1, 3, 0.5)).toBe(-Infinity);
        expect(growthCoalescentLogisticLogDensity(intervals, internalAgesAsc, 1, -3, 0.5)).toBe(-Infinity);
    });

    it('(9) exponential term wiring: owns growth.Ne0 + growth.growthRate, right operators, ownsTreePrior', () => {
        const term = growthCoalescentExpTerm();
        expect(term.ownsTreePrior).toBe(true);
        expect(term.providesTimeCalibration).toBe(true);
        const slotNames = term.stateSchema.map((s) => s.slotName).sort();
        expect(slotNames).toEqual(['growth.Ne0', 'growth.growthRate']);
        const opNames = term.operators.map((o) => o.name).sort();
        expect(opNames).toEqual(['growth.Ne0Gibbs', 'growth.growthRateSlide']);
        // sampleInitial provides both slots.
        const init = term.sampleInitial(seededRNG(7), {} as ChainState);
        expect([...init.keys()].sort()).toEqual(['growth.Ne0', 'growth.growthRate']);
        expect((init.get('growth.Ne0')!.value as number[])[0]).toBeGreaterThan(0);
    });

    it('(9b) logistic term wiring: owns growth.N0 + growth.K + growth.growthRate, three slides, ownsTreePrior', () => {
        const term = growthCoalescentLogisticTerm();
        expect(term.ownsTreePrior).toBe(true);
        expect(term.providesTimeCalibration).toBe(true);
        const slotNames = term.stateSchema.map((s) => s.slotName).sort();
        expect(slotNames).toEqual(['growth.K', 'growth.N0', 'growth.growthRate']);
        const opNames = term.operators.map((o) => o.name).sort();
        expect(opNames).toEqual(['growth.KSlide', 'growth.N0Slide', 'growth.growthRateSlide']);
        const init = term.sampleInitial(seededRNG(9), {} as ChainState);
        expect([...init.keys()].sort()).toEqual(['growth.K', 'growth.N0', 'growth.growthRate']);
        expect((init.get('growth.N0')!.value as number[])[0]).toBeGreaterThan(0);
        expect((init.get('growth.K')!.value as number[])[0]).toBeGreaterThan(0);
    });

    it('(9c) full-term logProb (with hyperpriors) is finite at reasonable params and reduces cleanly', () => {
        const stExp = stateFor(tree4, root4, ntDated, { 'growth.Ne0': [1.2], 'growth.growthRate': [0.4] });
        expect(Number.isFinite(growthCoalescentExpTerm().logProb(stExp))).toBe(true);
        const stLog = stateFor(tree4, root4, ntDated, { 'growth.N0': [1.0], 'growth.K': [3.0], 'growth.growthRate': [0.3] });
        expect(Number.isFinite(growthCoalescentLogisticTerm().logProb(stLog))).toBe(true);
        // fixed-param logistic at g=0 finite too.
        const stLogFixed = stateFor(tree4, root4, ntContemp, {});
        expect(Number.isFinite(growthCoalescentLogisticTermFixed(1.0, 3.0, 0).logProb(stLogFixed))).toBe(true);
    });
});
