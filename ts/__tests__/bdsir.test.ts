/**
 * P1a birth-death SIR (BDSIR, `\secref{bdsir}`) — BDSKY with per-interval λ_i = β·S(t_i)/N
 * pinned by a deterministic SIR solve.  Correctness backbone (adversarial-review-mandated):
 *   A1 — young-edge collocation: sirSusceptibleVector[i] == an INDEPENDENT forward RK4 at
 *        forward time origin−α_i;
 *   A2 — EXACT reduction via frozen S (I0=0 ⇒ S≡N ⇒ λ≡β=R0·δ) equals the constant-rate
 *        skyline; plus the N→∞ LIMIT (residual ∝ 1/N) with the real I0=1;
 *   A3 — λ non-decreasing into the past (R_e declines to the present) — no epidemic inversion;
 *   C  — SIR blow-up / N≤#tips guards return −∞, never NaN.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import { sirSusceptibleVector, bdsirRates, bdsirLogDensity, bdsirTerm, bdsirTermFixed } from '../timetree/bdsir';
import { bdskyLogDensity, bdskyTreeStats, equidistantChangeTimes } from '../timetree/bdsky';
import { rootAgeLogPrior } from '../timetree/yule';
import { seededRNG } from '../rng';

// independent forward-RK4 S(t_fwd) reference (no interpolation)
function sForwardAt(R0: number, delta: number, N: number, I0: number, tTarget: number, steps: number): number {
    const beta = R0 * delta, h = tTarget / steps;
    let S = N - I0, I = I0;
    const dS = (s: number, i: number) => -beta * s * i / N, dI = (s: number, i: number) => beta * s * i / N - delta * i;
    for (let k = 0; k < steps; k++) {
        const k1s = dS(S, I), k1i = dI(S, I);
        const k2s = dS(S + h / 2 * k1s, I + h / 2 * k1i), k2i = dI(S + h / 2 * k1s, I + h / 2 * k1i);
        const k3s = dS(S + h / 2 * k2s, I + h / 2 * k2i), k3i = dI(S + h / 2 * k2s, I + h / 2 * k2i);
        const k4s = dS(S + h * k3s, I + h * k3i), k4i = dI(S + h * k3s, I + h * k3i);
        S += h / 6 * (k1s + 2 * k2s + 2 * k3s + k4s); I += h / 6 * (k1i + 2 * k2i + 2 * k3i + k4i);
    }
    return S;
}

describe('BDSIR SIR solver + collocation (\\eqref{eq:bdsirode})', () => {
    it('A1: young-edge collocation matches an independent forward RK4 at origin−α_i', () => {
        const R0 = 3, delta = 1, N = 200, origin = 2.0, L = 5;
        const ct = equidistantChangeTimes(origin, L);
        const S = sirSusceptibleVector(R0, delta, N, 1, origin, ct, 4000)!;
        expect(S).not.toBeNull();
        for (let i = 0; i < L; i++) {
            const alpha = i === 0 ? 0 : ct[i - 1];
            const ref = sForwardAt(R0, delta, N, 1, origin - alpha, 40000);
            expect(Math.abs(S[i] - ref) / N).toBeLessThan(1e-5);
        }
    });

    it('A3: S non-decreasing into the past ⇒ λ non-decreasing (R_e declines to the present)', () => {
        const R0 = 3, delta = 1, s = 0.3, N = 150, origin = 3.0, L = 6;
        const ct = equidistantChangeTimes(origin, L);
        const { lambda } = bdsirRates(R0, delta, s, N, 1, origin, ct, 2000)!;
        for (let i = 1; i < L; i++) expect(lambda[i]).toBeGreaterThanOrEqual(lambda[i - 1] - 1e-12);
        // present birth-rate strictly below the origin's (a visibly depleting epidemic)
        expect(lambda[0]).toBeLessThan(lambda[L - 1]);
        // R_e at the origin (S≈N) ≈ R0; at the present it has declined
        expect(lambda[L - 1] / delta).toBeLessThan(R0 + 1e-9);
        expect(lambda[0] / delta).toBeLessThan(lambda[L - 1] / delta);
    });

    it('R_e(t) = R0·S(t)/N identity', () => {
        const R0 = 2.5, delta = 1.2, s = 0.2, N = 500, origin = 1.5, L = 4;
        const ct = equidistantChangeTimes(origin, L);
        const S = sirSusceptibleVector(R0, delta, N, 1, origin, ct, 2000)!;
        const { lambda } = bdsirRates(R0, delta, s, N, 1, origin, ct, 2000)!;
        for (let i = 0; i < L; i++) expect(lambda[i] / delta).toBeCloseTo(R0 * S[i] / N, 9);
    });

    it('C: RK4 converges (M vs 4M agree to 1e-6·N); a stiff case returns null or valid, never NaN', () => {
        const ct = equidistantChangeTimes(2.0, 4);
        const a = sirSusceptibleVector(3, 1, 300, 1, 2.0, ct, 1000)!;
        const b = sirSusceptibleVector(3, 1, 300, 1, 2.0, ct, 4000)!;
        for (let i = 0; i < 4; i++) expect(Math.abs(a[i] - b[i]) / 300).toBeLessThan(1e-6);
        const stiff = sirSusceptibleVector(20, 1, 50, 1, 5.0, ct, 200);   // may deplete S→0
        if (stiff !== null) for (const x of stiff) expect(Number.isFinite(x) && x > 0).toBe(true);
    });
});

describe('BDSIR density — reductions to BDSKY (\\secref{bdsir})', () => {
    // dated tree: leaves at 0, 0.1, 0.4 (all serial, ρ=0); P at 0.6, root at 1.0.
    const internalAgesAsc = [0.6, 1.0], serialTipAges = [0, 0.1, 0.4], nExtant = 0, rho = 0, L = 4;
    const ct = equidistantChangeTimes(1.0, L);

    it('A2 EXACT: frozen S (I0=0 ⇒ S≡N ⇒ λ≡β=R0·δ) equals the constant-rate skyline', () => {
        const R0 = 2, delta = 1.3, s = 0.3, N = 1000;
        const beta = R0 * delta;
        for (const cond of [false, true]) {
            const bd = bdsirLogDensity(R0, delta, s, N, /*I0=*/0, ct, internalAgesAsc, serialTipAges, nExtant, rho, cond, 500);
            const lambda = new Array(L).fill(beta), mu = new Array(L).fill(delta * (1 - s)), psi = new Array(L).fill(s * delta);
            const sky = bdskyLogDensity(ct, lambda, mu, psi, rho, internalAgesAsc, serialTipAges, nExtant, cond);
            expect(bd).toBeCloseTo(sky, 9);
        }
    });

    it('A2 LIMIT: with real I0=1, bdsirLogDensity(N) → constant-skyline as N→∞, residual ∝ 1/N', () => {
        const R0 = 2, delta = 1.3, s = 0.3, beta = R0 * delta;
        const lambda = new Array(L).fill(beta), mu = new Array(L).fill(delta * (1 - s)), psi = new Array(L).fill(s * delta);
        const target = bdskyLogDensity(ct, lambda, mu, psi, rho, internalAgesAsc, serialTipAges, nExtant, true);
        let prev = Infinity;
        const resid: number[] = [];
        for (const N of [1e3, 1e5, 1e7]) {
            const bd = bdsirLogDensity(R0, delta, s, N, 1, ct, internalAgesAsc, serialTipAges, nExtant, rho, true, 500);
            const r = Math.abs(bd - target);
            resid.push(r);
            expect(r).toBeLessThan(prev);        // monotone decreasing
            prev = r;
        }
        // each ×100 in N shrinks the residual ~×100 (∝ 1/N)
        expect(resid[0] / resid[1]).toBeGreaterThan(20);
        expect(resid[1] / resid[2]).toBeGreaterThan(20);
    });
});

// ---- term / operator tests on a small dated tree --------------------------------------
const A = 0, B = 1, C = 2, P = 3, R = 4;
const tree: Tree = new Set<BranchKey>([makeBranchKey(A, P), makeBranchKey(B, P), makeBranchKey(P, R), makeBranchKey(C, R)]);
const root: Node = R;
const nodeTimes = new Map<Node, number>([[A, 0], [B, 0.1], [C, 0.4], [P, 0.6], [R, 1.0]]);
function emptyHistory(): History {
    return { pairwise: new PairwiseAlignmentMap(), tree, branchLength: new Map(), nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map() };
}
function mode2State(extraSlots: [string, StateSlot][] = []): ChainState {
    const clockRates = new Map<BranchKey, number>(); for (const bk of tree) clockRates.set(bk, 1.0);
    return { history: emptyHistory(), extra: new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)], ['tree.clockRates', clockRatesStateSlot(clockRates)], ['tree.root', rootStateSlot(root)], ...extraSlots]) };
}

describe('BDSIR term (\\secref{bdsir})', () => {
    it('term logProb = BDSIR density + R0 LogNormal + δ Exp + root prior (N fixed, s Uniform)', () => {
        const term = bdsirTerm({ intervals: 4, samplingFraction: 0, populationSize: 500, deltaPriorRate: 1, r0PriorLogMean: Math.log(2), r0PriorLogSd: 0.5, rootAgePriorRate: 1, subSteps: 500 });
        const R0 = 2.2, delta = 1.1, s = 0.3, N = 500;
        const st = mode2State([
            ['bdsir.R0', { kind: 'RealArray', value: [R0] }],
            ['bdsir.delta', { kind: 'RealArray', value: [delta] }],
            ['bdsir.s', { kind: 'RealArray', value: [s] }],
        ]);
        const { serialTipAges, internalAgesAsc, rootAge, nExtant } = bdskyTreeStats(tree, nodeTimes, 0);
        const ct = equidistantChangeTimes(rootAge, 4);
        const lnR0 = -Math.log(R0) - Math.log(0.5) - 0.5 * Math.log(2 * Math.PI) - ((Math.log(R0) - Math.log(2)) ** 2) / (2 * 0.25);
        const expected = bdsirLogDensity(R0, delta, s, N, 1, ct, internalAgesAsc, serialTipAges, nExtant, 0, true, 500)
            + lnR0 + (Math.log(1) - 1 * delta) + rootAgeLogPrior(rootAge, 1);
        expect(term.logProb(st)).toBeCloseTo(expected, 9);
        expect(term.ownsTreePrior).toBe(true);
        expect(term.name).toBe('bdsir');
        expect(term.operators.map(o => o.name).sort()).toEqual(['bdsir.R0Slide', 'bdsir.deltaSlide', 'bdsir.sSlide']);
    });

    it('N ≤ #sampled-tips ⇒ −∞ (population cannot be below the sample count)', () => {
        const term = bdsirTerm({ intervals: 4, samplingFraction: 0, populationSize: 2 });   // 3 tips > N=2
        const st = mode2State([
            ['bdsir.R0', { kind: 'RealArray', value: [2] }],
            ['bdsir.delta', { kind: 'RealArray', value: [1] }],
            ['bdsir.s', { kind: 'RealArray', value: [0.3] }],
        ]);
        expect(term.logProb(st)).toBe(-Infinity);
    });

    it('sampleN adds the N slot + slide; default keeps N fixed (3 operators, no N slot)', () => {
        const fixed = bdsirTerm({ populationSize: 1000 });
        expect(fixed.stateSchema.map(s => s.slotName)).not.toContain('bdsir.N');
        expect(fixed.operators.length).toBe(3);
        const sampled = bdsirTerm({ populationSize: 1000, sampleN: true });
        expect(sampled.stateSchema.map(s => s.slotName)).toContain('bdsir.N');
        expect(sampled.operators.map(o => o.name)).toContain('bdsir.NSlide');
    });

    it('fixed term at I0=0 reduces to the constant-rate skyline density (+ root prior)', () => {
        const R0 = 2, delta = 1.2, s = 0.25, N = 800, beta = R0 * delta;
        const term = bdsirTermFixed(R0, delta, s, N, { intervals: 4, samplingFraction: 0, conditionOnSampling: true, rootAgePriorRate: 1, subSteps: 500, I0: 0 });
        const st = mode2State();
        const { serialTipAges, internalAgesAsc, rootAge, nExtant } = bdskyTreeStats(tree, nodeTimes, 0);
        const ct = equidistantChangeTimes(rootAge, 4);
        const lambda = new Array(4).fill(beta), mu = new Array(4).fill(delta * (1 - s)), psi = new Array(4).fill(s * delta);
        const expected = bdskyLogDensity(ct, lambda, mu, psi, 0, internalAgesAsc, serialTipAges, nExtant, true) + rootAgeLogPrior(rootAge, 1);
        expect(term.logProb(st)).toBeCloseTo(expected, 8);
        expect(term.operators.length).toBe(0);
    });

    it('R0 slide is multiplicative MH; sampleInitial seeds R0>0, δ>0, s∈(0,1); throws without Mode-2', () => {
        const term = bdsirTerm({ populationSize: 500 });
        const op = term.operators.find(o => o.name === 'bdsir.R0Slide')!;
        expect(op.kind).toBe('mh');
        const st = mode2State([['bdsir.R0', { kind: 'RealArray', value: [2] }], ['bdsir.delta', { kind: 'RealArray', value: [1] }], ['bdsir.s', { kind: 'RealArray', value: [0.3] }]]);
        const { proposed, logHR } = op.propose(st, seededRNG(1));
        const r0New = (proposed.extra.get('bdsir.R0')!.value as number[])[0];
        expect(logHR).toBeCloseTo(Math.log(r0New) - Math.log(2), 12);
        const init = term.sampleInitial(seededRNG(3), mode2State());
        expect((init.get('bdsir.R0')!.value as number[])[0]).toBeGreaterThan(0);
        expect((init.get('bdsir.delta')!.value as number[])[0]).toBeGreaterThan(0);
        const s = (init.get('bdsir.s')!.value as number[])[0]; expect(s > 0 && s < 1).toBe(true);
        const noTimes: ChainState = { history: emptyHistory(), extra: new Map([['bdsir.R0', { kind: 'RealArray', value: [2] }], ['bdsir.delta', { kind: 'RealArray', value: [1] }], ['bdsir.s', { kind: 'RealArray', value: [0.3] }]]) };
        expect(() => term.logProb(noTimes)).toThrow(/Mode 2/);
    });
});
