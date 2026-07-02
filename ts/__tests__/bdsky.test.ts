/**
 * P0 birth-death skyline (BDSKY, `\secref{bdsky}`) — the piecewise-constant-rate FBD.
 *
 * The correctness backbone is TWO independent checks (the L=1 reduction alone cannot exercise
 * the interval-boundary E-handoff or the cross-interval logQ accumulation — where a boundary
 * bug hides):
 *   1. L=1 (single interval) reduces to the constant-rate FBD `fbdLogDensity`.
 *   2. A ≥3-interval tree cross-checked against an INDEPENDENT numerical-ODE reference that
 *      integrates E' = μ − (λ+μ+ψ)E + λE² and logQ' = 2λE − (λ+μ+ψ) interval-by-interval
 *      (RK4/Simpson) — sharing NO code with the closed-form c2-recursion.
 * Plus the adversarial edge-cases (interval-boundary convention, rho=0 guards, subcritical
 * R_e<1 D>0 guard, empty-interval inertness).
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import {
    bdskyLogDensity, bdskyTreeStats, bdskyTerm, bdskyTermFixed,
    intervalOf, equidistantChangeTimes, lambdaMuPsiFromReDeltaS,
} from '../timetree/bdsky';
import { fbdLogDensity } from '../timetree/fbd';
import { rootAgeLogPrior } from '../timetree/yule';
import { seededRNG } from '../rng';

// ---- an INDEPENDENT numerical-ODE reference (interval-by-interval RK4/Simpson) ----------
function integrateInterval(E0: number, lQ0: number, lam: number, m: number, p: number, width: number, steps: number) {
    const h = width / steps; let E = E0, lQ = lQ0;
    const f = (e: number) => m - (lam + m + p) * e + lam * e * e;
    const g = (e: number) => 2 * lam * e - (lam + m + p);
    for (let k = 0; k < steps; k++) {
        const k1 = f(E), k2 = f(E + h / 2 * k1), k3 = f(E + h / 2 * k2), k4 = f(E + h * k3);
        const Emid = E + h / 2 * k1, Enext = E + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4);
        lQ += h / 6 * (g(E) + 4 * g(Emid) + g(Enext));
        E = Enext;
    }
    return { E, lQ };
}
function boundaries(changeTimesAsc: number[], lambda: number[], mu: number[], psi: number[], rho: number) {
    const L = lambda.length;
    const alpha = [0, ...changeTimesAsc];   // length L
    const Eb = new Array<number>(L), logQb = new Array<number>(L);
    Eb[0] = 1 - rho; logQb[0] = 0;
    for (let i = 0; i < L - 1; i++) {
        const { E, lQ } = integrateInterval(Eb[i], logQb[i], lambda[i], mu[i], psi[i], alpha[i + 1] - alpha[i], 20000);
        Eb[i + 1] = E; logQb[i + 1] = lQ;
    }
    return { alpha, Eb, logQb };
}
function refE(ct: number[], lambda: number[], mu: number[], psi: number[], age: number, b: ReturnType<typeof boundaries>) {
    const i = intervalOf(age, ct);
    return integrateInterval(b.Eb[i], 0, lambda[i], mu[i], psi[i], age - b.alpha[i], 8000).E;
}
function refLogQ(ct: number[], lambda: number[], mu: number[], psi: number[], age: number, b: ReturnType<typeof boundaries>) {
    const i = intervalOf(age, ct);
    return integrateInterval(b.Eb[i], b.logQb[i], lambda[i], mu[i], psi[i], age - b.alpha[i], 8000).lQ;
}
function refBdskyLogDensity(ct: number[], lambda: number[], mu: number[], psi: number[], rho: number,
    internalAgesAsc: number[], serialTipAges: number[], nExtant: number, cond: boolean) {
    const b = boundaries(ct, lambda, mu, psi, rho);
    const rootAge = internalAgesAsc[internalAgesAsc.length - 1];
    let lp = nExtant > 0 ? nExtant * Math.log(rho) : 0;
    for (const t of internalAgesAsc) lp += Math.log(lambda[intervalOf(t, ct)]) + refLogQ(ct, lambda, mu, psi, t, b);
    lp += refLogQ(ct, lambda, mu, psi, rootAge, b);
    for (const y of serialTipAges) lp += Math.log(psi[intervalOf(y, ct)]) - refLogQ(ct, lambda, mu, psi, y, b);
    if (cond) lp -= Math.log(1 - refE(ct, lambda, mu, psi, rootAge, b));
    return lp;
}

describe('BDSKY interval bookkeeping (\\secref{bdsky})', () => {
    it('intervalOf is low-closed: a boundary belongs to the upper interval; rootAge → L−1', () => {
        const L = 4, rootAge = 2.0;
        const ct = equidistantChangeTimes(rootAge, L);   // [0.5, 1.0, 1.5], length 3 = L−1
        expect(ct.length).toBe(L - 1);
        expect(intervalOf(0.0, ct)).toBe(0);
        expect(intervalOf(0.3, ct)).toBe(0);
        expect(intervalOf(0.5, ct)).toBe(1);       // boundary → upper
        expect(intervalOf(1.5, ct)).toBe(3);       // boundary → upper
        expect(intervalOf(rootAge, ct)).toBe(L - 1);   // rootAge lands in the top interval, never L
        expect(intervalOf(rootAge, ct)).toBeLessThan(L);
    });

    it('(R_e, δ, s) ↔ (λ, μ, ψ): λ=R_e·δ, ψ=s·δ, μ=δ(1−s); R_e<1 allowed (λ<μ+ψ)', () => {
        for (const [Re, delta, s] of [[2.0, 1.0, 0.3], [0.5, 1.5, 0.1], [1.0, 0.8, 0.5]]) {
            const { lambda, mu, psi } = lambdaMuPsiFromReDeltaS(Re, delta, s);
            expect(lambda / (mu + psi)).toBeCloseTo(Re, 12);
            expect(mu + psi).toBeCloseTo(delta, 12);
            expect(psi / (mu + psi)).toBeCloseTo(s, 12);
        }
    });
});

describe('BDSKY density — reductions & independent cross-check (\\eqref{eq:bdskydensity})', () => {
    it('L=1 REDUCTION: bdskyLogDensity([], [λ],[μ],[ψ], ...) == fbdLogDensity(..., λ,μ,ψ, ...)', () => {
        const internalAgesAsc = [0.5, 1.0], serialTipAges = [0.3], nExtant = 2, rho = 0.6;
        for (const [l, m, p] of [[1.8, 0.6, 0.25], [1.2, 0.1, 0.5], [2.5, 0.9, 0.4]]) {
            for (const cond of [false, true]) {
                const bd = bdskyLogDensity([], [l], [m], [p], rho, internalAgesAsc, serialTipAges, nExtant, cond);
                const fb = fbdLogDensity(internalAgesAsc, serialTipAges, nExtant, l, m, p, rho, cond);
                expect(bd).toBeCloseTo(fb, 10);   // == up to rate-term summation order
            }
        }
    });

    it('≥3-INTERVAL independent numerical-ODE cross-check (mixed serial + extant tips, ρ>0)', () => {
        const ct = [0.5, 1.0];   // L=3 intervals: [0,0.5], [0.5,1.0], [1.0,∞)
        const internalAgesAsc = [0.3, 0.6, 0.9, 1.3, 1.5];   // root 1.5 (interval 2)
        const serialTipAges = [0.2, 0.7, 1.2];                // one per interval
        const nExtant = 3, rho = 0.6;                          // N=6, nInternal=5
        // varied per-interval rates (interval 1 is subcritical R_e<1)
        const lambda = [1.6, 0.7, 1.9], mu = [0.5, 0.9, 0.4], psi = [0.3, 0.35, 0.25];
        for (const cond of [false, true]) {
            const got = bdskyLogDensity(ct, lambda, mu, psi, rho, internalAgesAsc, serialTipAges, nExtant, cond);
            const ref = refBdskyLogDensity(ct, lambda, mu, psi, rho, internalAgesAsc, serialTipAges, nExtant, cond);
            expect(got).toBeCloseTo(ref, 6);
        }
    });

    it('≥3-interval cross-check for a PURE-SERIAL epidemic (ρ=0, incl. an age-0 ψ-sample)', () => {
        const ct = [0.5, 1.0];
        const internalAgesAsc = [0.3, 0.6, 0.9, 1.3, 1.5];
        const serialTipAges = [0.0, 0.2, 0.7, 1.1, 1.2, 1.4];   // 6 serial, nExtant=0, N=6
        const nExtant = 0, rho = 0;
        const lambda = [1.6, 0.7, 1.9], mu = [0.5, 0.9, 0.4], psi = [0.3, 0.35, 0.25];
        const got = bdskyLogDensity(ct, lambda, mu, psi, rho, internalAgesAsc, serialTipAges, nExtant, true);
        const ref = refBdskyLogDensity(ct, lambda, mu, psi, rho, internalAgesAsc, serialTipAges, nExtant, true);
        expect(Number.isFinite(got)).toBe(true);
        expect(got).toBeCloseTo(ref, 6);
    });

    it('EMPTY / equal-rate intervals are inert: L=3 equal rates == L=1 same rate', () => {
        const internalAgesAsc = [0.4, 0.8, 1.2], serialTipAges = [0.5], nExtant = 2, rho = 0.7;   // N=4
        const l = 1.7, m = 0.5, p = 0.3;
        const three = bdskyLogDensity([0.5, 1.0], [l, l, l], [m, m, m], [p, p, p], rho, internalAgesAsc, serialTipAges, nExtant, true);
        const one = bdskyLogDensity([], [l], [m], [p], rho, internalAgesAsc, serialTipAges, nExtant, true);
        expect(three).toBeCloseTo(one, 10);
    });
});

describe('BDSKY density — adversarial guards', () => {
    const internalAgesAsc = [0.5, 1.0], serialTipAges = [0.3], nExtant2 = 2;
    it('ρ=0 with extant tips ⇒ −∞; ρ=0 pure-serial ⇒ finite', () => {
        // ρ=0 but nExtant>0 is impossible:
        expect(bdskyLogDensity([], [1.5], [0.4], [0.3], 0, internalAgesAsc, serialTipAges, nExtant2, false)).toBe(-Infinity);
        // ρ=0, all serial (nExtant=0): finite
        expect(Number.isFinite(bdskyLogDensity([], [1.5], [0.4], [0.3], 0, [0.5, 1.0], [0.2, 0.4, 0.7], 0, false))).toBe(true);
    });
    it('out-of-range ρ, bad array lengths, and bad internal count ⇒ −∞', () => {
        expect(bdskyLogDensity([], [1.5], [0.4], [0.3], 1.5, internalAgesAsc, serialTipAges, nExtant2, false)).toBe(-Infinity); // ρ>1
        expect(bdskyLogDensity([0.5], [1.5], [0.4], [0.3], 0.5, internalAgesAsc, serialTipAges, nExtant2, false)).toBe(-Infinity); // changeTimes length ≠ L−1
        expect(bdskyLogDensity([], [1.5], [0.4], [0.3], 0.5, internalAgesAsc, [], 5, false)).toBe(-Infinity); // nInternal ≠ N−1
    });
    it('degenerate c1=0 interval (λ=μ, ψ=0) ⇒ −∞, not NaN', () => {
        const v = bdskyLogDensity([], [1.0], [1.0], [0.0], 1, internalAgesAsc, [], 3, false);
        expect(v).toBe(-Infinity);
        expect(Number.isNaN(v)).toBe(false);
    });
    it('a ψ=0 interval containing a serial tip ⇒ −∞ (no ψ-sampling there)', () => {
        // interval 0 has ψ=0 but a serial tip at age 0.2 falls in it:
        expect(bdskyLogDensity([0.5], [1.5, 1.5], [0.6, 0.4], [0.0, 0.3], 0, [0.4, 1.0], [0.2, 0.7], 1, false)).toBe(-Infinity);
    });
});

// ---- a small dated tree for the term / operator tests ---------------------------------
const A = 0, B = 1, C = 2, P = 3, R = 4;
const tree: Tree = new Set<BranchKey>([makeBranchKey(A, P), makeBranchKey(B, P), makeBranchKey(P, R), makeBranchKey(C, R)]);
const root: Node = R;
// leaf C serial at age 0.4; A,B serial too (ρ=0 default); P at 0.6, root R at 1.0.
const nodeTimes = new Map<Node, number>([[A, 0], [B, 0.1], [C, 0.4], [P, 0.6], [R, 1.0]]);

function emptyHistory(): History {
    return {
        pairwise: new PairwiseAlignmentMap(), tree, branchLength: new Map(),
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
    return { history: emptyHistory(), extra };
}

describe('BDSKY tree stats + term (\\secref{bdsky})', () => {
    it('bdskyTreeStats ρ-dependent split: ρ=0 ⇒ ALL tips serial (incl. age 0); ρ>0 ⇒ age-0 extant', () => {
        const s0 = bdskyTreeStats(tree, nodeTimes, 0);
        expect(s0.nExtant).toBe(0);
        expect(s0.serialTipAges.sort()).toEqual([0, 0.1, 0.4]);
        const s1 = bdskyTreeStats(tree, nodeTimes, 1);
        expect(s1.nExtant).toBe(1);   // only A at age 0
        expect(s1.serialTipAges.sort()).toEqual([0.1, 0.4]);
        expect(s0.rootAge).toBeCloseTo(1.0, 12);
    });

    it('term logProb = BDSKY density + R_e LogNormal + δ Exp + root prior (s Uniform ⇒ 0)', () => {
        const term = bdskyTerm({ intervals: 2, samplingFraction: 0, deltaPriorRate: 1, rePriorLogMean: 0, rePriorLogSd: 1, rootAgePriorRate: 1 });
        const Re = [1.3, 0.8], delta = 1.1, s = 0.4;
        const st = mode2State([
            ['bdsky.Re', { kind: 'RealArray', value: Re }],
            ['bdsky.delta', { kind: 'RealArray', value: [delta] }],
            ['bdsky.s', { kind: 'RealArray', value: [s] }],
        ]);
        const { nExtant, serialTipAges, internalAgesAsc, rootAge } = bdskyTreeStats(tree, nodeTimes, 0);
        const ct = equidistantChangeTimes(rootAge, 2);
        const lambda: number[] = [], mu: number[] = [], psi: number[] = [];
        for (const r of Re) { const q = lambdaMuPsiFromReDeltaS(r, delta, s); lambda.push(q.lambda); mu.push(q.mu); psi.push(q.psi); }
        const lnPdf = (x: number) => -Math.log(x) - 0.5 * Math.log(2 * Math.PI) - (Math.log(x) ** 2) / 2;
        const expected = bdskyLogDensity(ct, lambda, mu, psi, 0, internalAgesAsc, serialTipAges, nExtant, true)
            + lnPdf(Re[0]) + lnPdf(Re[1])
            + (Math.log(1) - 1 * delta)
            + rootAgeLogPrior(rootAge, 1);
        expect(term.logProb(st)).toBeCloseTo(expected, 10);
        expect(term.ownsTreePrior).toBe(true);
        expect(term.name).toBe('bdsky');
        expect(term.operators.map(o => o.name).sort()).toEqual(['bdsky.ReSlide', 'bdsky.deltaSlide', 'bdsky.sSlide']);
    });

    it('fixed term at L=1 reduces to the FBD density on the same tree (+ root prior)', () => {
        // bdskyTermFixed with one interval, Re/δ/s giving (λ,μ,ψ), ρ=0.6 (fbd requires ρ>0).
        const Re = [1.5], delta = 1.2, s = 0.25, rho = 0.6;
        const { lambda, mu, psi } = lambdaMuPsiFromReDeltaS(Re[0], delta, s);
        const term = bdskyTermFixed(Re, delta, s, { samplingFraction: rho, conditionOnSampling: true, rootAgePriorRate: 1 });
        const st = mode2State();
        const { nExtant, serialTipAges, internalAgesAsc, rootAge } = bdskyTreeStats(tree, nodeTimes, rho);
        const expected = fbdLogDensity(internalAgesAsc, serialTipAges, nExtant, lambda, mu, psi, rho, true)
            + rootAgeLogPrior(rootAge, 1);
        expect(term.logProb(st)).toBeCloseTo(expected, 9);
        expect(term.operators.length).toBe(0);
    });

    it('R_e slide is a per-interval multiplicative MH move (logHR = log R_e,i′/R_e,i)', () => {
        const term = bdskyTerm({ intervals: 3, samplingFraction: 0 });
        const op = term.operators.find(o => o.name === 'bdsky.ReSlide')!;
        expect(op.kind).toBe('mh');
        const rng = seededRNG(20260701);
        const st = mode2State([
            ['bdsky.Re', { kind: 'RealArray', value: [1.0, 1.2, 0.9] }],
            ['bdsky.delta', { kind: 'RealArray', value: [1.0] }],
            ['bdsky.s', { kind: 'RealArray', value: [0.3] }],
        ]);
        const { proposed, logHR } = op.propose(st, rng);
        const before = [1.0, 1.2, 0.9];
        const after = proposed.extra.get('bdsky.Re')!.value as number[];
        // exactly one interval changed
        const changed = after.map((x, i) => x !== before[i]);
        expect(changed.filter(Boolean).length).toBe(1);
        const i = changed.indexOf(true);
        expect(logHR).toBeCloseTo(Math.log(after[i]) - Math.log(before[i]), 12);
    });

    it('sampleInitial seeds an L-vector of positive R_e, δ>0, s∈(0,1)', () => {
        const init = bdskyTerm({ intervals: 4 }).sampleInitial(seededRNG(3), mode2State());
        const Re = init.get('bdsky.Re')!.value as number[];
        expect(Re.length).toBe(4);
        expect(Re.every(x => x > 0)).toBe(true);
        expect((init.get('bdsky.delta')!.value as number[])[0]).toBeGreaterThan(0);
        const s = (init.get('bdsky.s')!.value as number[])[0];
        expect(s).toBeGreaterThan(0); expect(s).toBeLessThan(1);
    });

    it('term logProb throws without Mode-2 node times', () => {
        const term = bdskyTerm();
        const noTimes: ChainState = {
            history: emptyHistory(),
            extra: new Map([
                ['bdsky.Re', { kind: 'RealArray', value: [1, 1, 1, 1, 1] }],
                ['bdsky.delta', { kind: 'RealArray', value: [1] }],
                ['bdsky.s', { kind: 'RealArray', value: [0.3] }],
            ]),
        };
        expect(() => term.logProb(noTimes)).toThrow(/Mode 2/);
    });
});
