/**
 * P3a PhyDyn (Volz ODE-structured single-population SIR coalescent, `\secref{phydyn}`) — the
 * coalescent analog of BDSIR: a deterministic SIR generates Ne(t) and the timed genealogy is
 * scored under the standard heterochronous variable-Ne coalescent with Ne PINNED to the SIR solve.
 *
 * Correctness backbone (adversarial-review-mandated):
 *   A0 — sirTrajectory matches an INDEPENDENT forward RK4 for (S, I) and the analytic frozen-S I.
 *   A1 — the coalescent-hazard accumulator A(t_fwd) (route A of the interval integral) matches an
 *        INDEPENDENT Simpson quadrature of 1/Ne(age) (route B) — the load-bearing cross-check.
 *   R1 — frozen-S (N→∞) reduces to the exponential-growth coalescent with g=γ(R0−1) and Ne0
 *        COMPUTED at t_fwd=origin (the anchoring landmine — never hardcode I0/(2β)); residual → 0
 *        as N→∞ (∝ 1/N) AND stays put under RK4 refinement (a constant-offset bug would NOT).
 *   R2 — R0=1 in the frozen-S regime ⇒ constant Ne ⇒ the constant-Ne SERIAL coalescent
 *        (coalescentLogDensityFromS — serial-aware, NOT the contemporaneous Kingman reference).
 *   C  — RK4 convergence; the I≥k time-local modeling guard; origin<rootAge / N≤#tips ⇒ −∞, never NaN.
 *   + term wiring (logProb reads slots, slide HR signs, operators, sampleInitial, Mode-2 throw).
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import {
    sirTrajectory, phydynNeAt, phydynLogDensity, phydynTreeStats, phydynTerm, phydynTermFixed, subStepsFor,
} from '../timetree/phydyn';
import { growthCoalescentExpLogDensity } from '../timetree/growth-coalescent';
import { coalescentLogDensityFromS, coalescentIntervals, coalescentIntervalList } from '../timetree/coalescent';
import { rootAgeLogPrior } from '../timetree/yule';
import { seededRNG } from '../rng';

// ---------------------------------------------------------------------------
// Fixtures: a dated 4-leaf tree (leaves 0,1 at age 0; 2 at 0.2, 3 at 0.5; internal ages 0.3,0.7;
// root age 1.4) gives a non-trivial merged serial timeline.
// ---------------------------------------------------------------------------
const tree4: Tree = new Set<BranchKey>([
    makeBranchKey(0, 4), makeBranchKey(1, 4),
    makeBranchKey(4, 5), makeBranchKey(2, 5),
    makeBranchKey(5, 6), makeBranchKey(3, 6),
]);
const root4: Node = 6;
const ntDated = new Map<Node, number>([[0, 0], [1, 0], [2, 0.2], [3, 0.5], [4, 0.3], [5, 0.7], [6, 1.4]]);
const ntContemp = new Map<Node, number>([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0.3], [5, 0.7], [6, 1.4]]);

function emptyHistory(): History {
    return { pairwise: new PairwiseAlignmentMap(), tree: tree4, branchLength: new Map(), nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map() };
}
function mode2State(extraSlots: [string, StateSlot][] = [], nt: Map<Node, number> = ntDated): ChainState {
    const clockRates = new Map<BranchKey, number>(); for (const bk of tree4) clockRates.set(bk, 1.0);
    return { history: emptyHistory(), extra: new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nt)], ['tree.clockRates', clockRatesStateSlot(clockRates)], ['tree.root', rootStateSlot(root4)], ...extraSlots]) };
}

// Independent forward RK4 for (S, I) at forward time t (no interpolation, no accumulator).
function siForwardAt(R0: number, gamma: number, N: number, I0: number, tTarget: number, steps: number): { S: number; I: number } {
    const beta = R0 * gamma, h = tTarget / steps;
    let S = N - I0, I = I0;
    const dS = (s: number, i: number) => -beta * s * i / N, dI = (s: number, i: number) => beta * s * i / N - gamma * i;
    for (let k = 0; k < steps; k++) {
        const k1s = dS(S, I), k1i = dI(S, I);
        const k2s = dS(S + h / 2 * k1s, I + h / 2 * k1i), k2i = dI(S + h / 2 * k1s, I + h / 2 * k1i);
        const k3s = dS(S + h / 2 * k2s, I + h / 2 * k2i), k3i = dI(S + h / 2 * k2s, I + h / 2 * k2i);
        const k4s = dS(S + h * k3s, I + h * k3i), k4i = dI(S + h * k3s, I + h * k3i);
        S += h / 6 * (k1s + 2 * k2s + 2 * k3s + k4s); I += h / 6 * (k1i + 2 * k2i + 2 * k3i + k4i);
    }
    return { S, I };
}

describe('PhyDyn SIR trajectory + coalescent hazard (\\eqref{eq:phydynne})', () => {
    it('A0: sirTrajectory (S,I) match an independent forward RK4; frozen-S I is analytic exponential', () => {
        const R0 = 2.5, gamma = 1.1, N = 400, origin = 2.0;
        const traj = sirTrajectory(R0, gamma, N, 1, origin, 8000)!;
        expect(traj).not.toBeNull();
        for (const f of [0, 0.5, 1.0, 1.7, 2.0]) {
            const ref = siForwardAt(R0, gamma, N, 1, f, 40000);
            const S = phydynNeAt({ SGrid: traj.SGrid, IGrid: traj.IGrid, h: traj.h, M: traj.M }, R0, gamma, N, origin, origin - f); // reuse interp via NeAt indirectly
            // read S,I directly by interpolation for the comparison
            const x = f / traj.h; const kk = Math.min(traj.M - 1, Math.max(0, Math.floor(x))); const fr = x - kk;
            const Si = traj.SGrid[kk] * (1 - fr) + traj.SGrid[kk + 1] * fr;
            const Ii = traj.IGrid[kk] * (1 - fr) + traj.IGrid[kk + 1] * fr;
            expect(Math.abs(Si - ref.S) / N).toBeLessThan(1e-5);
            expect(Math.abs(Ii - ref.I) / N).toBeLessThan(1e-5);
            expect(Number.isFinite(S)).toBe(true);
        }
        // frozen-S (N huge): I(t_fwd) = I0·e^{(β−γ)t_fwd} (RELATIVE error — the value spans ~200×).
        const beta = R0 * gamma, g = beta - gamma;
        const trajFrozen = sirTrajectory(R0, gamma, 1e10, 10, origin, 40000)!;
        for (const f of [0.3, 1.0, 1.9]) {
            const x = f / trajFrozen.h; const kk = Math.floor(x); const fr = x - kk;
            const Ii = trajFrozen.IGrid[kk] * (1 - fr) + trajFrozen.IGrid[kk + 1] * fr;
            const analytic = 10 * Math.exp(g * f);
            expect(Math.abs(Ii - analytic) / analytic).toBeLessThan(1e-5);
        }
    });

    it('A1: route-A (accumulator) interval integral == route-B (independent Simpson of 1/Ne(age))', () => {
        const R0 = 2, gamma = 1.3, N = 500, origin = 2.0;
        const { internalAgesAsc, intervals, N: nLeaves } = phydynTreeStats(tree4, ntDated);
        const sub = 40000;
        const ldA = phydynLogDensity(R0, gamma, N, 1, origin, intervals, internalAgesAsc, nLeaves, sub);
        // route B: independent Simpson quadrature of 1/Ne(age) on the SAME trajectory read via phydynNeAt.
        const traj = sirTrajectory(R0, gamma, N, 1, origin, sub)!;
        const trajLite = { SGrid: traj.SGrid, IGrid: traj.IGrid, h: traj.h, M: traj.M };
        const simpson = (a: number, b: number, f: (x: number) => number, n: number) => {
            if (b <= a) return 0; const h = (b - a) / n; let s = f(a) + f(b);
            for (let i = 1; i < n; i++) s += (i % 2 ? 4 : 2) * f(a + i * h); return (h / 3) * s;
        };
        let ldB = 0;
        for (const iv of intervals) { const c = iv.k * (iv.k - 1) / 2; if (c === 0) continue; ldB -= c * simpson(iv.a, iv.b, (age) => 1 / phydynNeAt(trajLite, R0, gamma, N, origin, age), 2000); }
        for (const age of internalAgesAsc) ldB -= Math.log(phydynNeAt(trajLite, R0, gamma, N, origin, age));
        expect(ldA).toBeCloseTo(ldB, 9);
    });
});

describe('PhyDyn density — reductions (\\eqref{eq:phydynreductions})', () => {
    // I0 kept ≥ #leaves so the frozen small-I test tree is compatible with the Volz rate (I≥k).
    it('R1: frozen S (N→∞) reduces to the exponential-growth coalescent, Ne0 computed at t_fwd=origin', () => {
        const R0 = 2, gamma = 1.3, origin = 2.0, I0 = 10;
        const beta = R0 * gamma, g = beta - gamma;                 // g = γ(R0−1)
        expect(g).toBeCloseTo(gamma * (R0 - 1), 12);
        const { N, internalAgesAsc, intervals } = coalescentIntervalList(tree4, ntDated);
        // Ne0 = I(present)/(2β) with I(present)=I0·e^{(β−γ)·origin} (frozen-S) — NOT I0/(2β).
        const Ne0 = I0 * Math.exp(g * origin) / (2 * beta);
        const ldGrowth = growthCoalescentExpLogDensity(intervals, internalAgesAsc, N, Ne0, g);
        // N→∞ ⇒ residual ∝ 1/N (anchoring is correct); each ×100 in N shrinks the residual ~×100.
        const resid: number[] = [];
        let prev = Infinity;
        for (const Npop of [1e4, 1e6, 1e8]) {
            const ld = phydynLogDensity(R0, gamma, Npop, I0, origin, intervals, internalAgesAsc, N, 8000);
            const r = Math.abs(ld - ldGrowth);
            resid.push(r);
            expect(r).toBeLessThan(prev); prev = r;
        }
        expect(resid[0] / resid[1]).toBeGreaterThan(20);            // ∝ 1/N, not a constant offset
        expect(resid[1] / resid[2]).toBeGreaterThan(20);
        expect(Math.abs(phydynLogDensity(R0, gamma, 1e10, I0, origin, intervals, internalAgesAsc, N, 8000) - ldGrowth)).toBeLessThan(1e-6);
        // RK4-refinement invariance at fixed large N: a constant-offset anchoring bug would NOT shrink,
        // but here the value is essentially N-limited, so refinement leaves it put.
        const a = phydynLogDensity(R0, gamma, 1e8, I0, origin, intervals, internalAgesAsc, N, 2000);
        const b = phydynLogDensity(R0, gamma, 1e8, I0, origin, intervals, internalAgesAsc, N, 32000);
        expect(Math.abs(a - b)).toBeLessThan(1e-7);
    });

    it('R2: R0=1 (g=0) in the frozen-S regime reduces to the constant-Ne SERIAL coalescent', () => {
        const R0 = 1, gamma = 1.5, origin = 1.8, I0 = 10;
        const beta = R0 * gamma;
        const NeConst = I0 / (2 * beta);                            // Ne = I0/(2β) constant
        for (const nt of [ntDated, ntContemp]) {
            const { N, internalAgesAsc, intervals } = coalescentIntervalList(tree4, nt);
            const { S } = coalescentIntervals(tree4, nt);            // serial-aware S
            const ldConst = coalescentLogDensityFromS(S, N, NeConst);
            const ldPhy = phydynLogDensity(R0, gamma, 1e9, I0, origin, intervals, internalAgesAsc, N, 40000);
            expect(ldPhy).toBeCloseTo(ldConst, 5);
        }
    });
});

describe('PhyDyn density — RK4 convergence + modeling guards (C)', () => {
    it('RK4 converges: refining subSteps → a stable value (real N, growing epidemic)', () => {
        const R0 = 2.5, gamma = 1.1, N = 500, origin = 2.0;
        const { internalAgesAsc, intervals, N: nLeaves } = phydynTreeStats(tree4, ntDated);
        const ref = phydynLogDensity(R0, gamma, N, 1, origin, intervals, internalAgesAsc, nLeaves, 200000);
        expect(Number.isFinite(ref)).toBe(true);
        const coarse = phydynLogDensity(R0, gamma, N, 1, origin, intervals, internalAgesAsc, nLeaves, 400);
        const mid = phydynLogDensity(R0, gamma, N, 1, origin, intervals, internalAgesAsc, nLeaves, 6400);
        expect(Math.abs(coarse - ref)).toBeLessThan(1e-6);          // RK4 O(h⁴): even 400 steps is tight
        expect(Math.abs(mid - ref)).toBeLessThan(Math.abs(coarse - ref) + 1e-12);
    });

    it('I≥k modeling guard: a tiny epidemic incompatible with the sample (I(age)<k) ⇒ −∞', () => {
        // origin barely above the root and N barely above #leaves ⇒ near the root I is small while
        // k=4 lineages coexist near the tips ⇒ reject the incompatible-origin region.
        const { internalAgesAsc, intervals, N: nLeaves } = phydynTreeStats(tree4, ntDated);
        const bad = phydynLogDensity(5, 1, 6, 1, 1.45, intervals, internalAgesAsc, nLeaves, 4000);
        expect(bad).toBe(-Infinity);
        // a large, deep epidemic supporting all k lineages is finite.
        const ok = phydynLogDensity(5, 1, 1000, 1, 3.0, intervals, internalAgesAsc, nLeaves, 4000);
        expect(Number.isFinite(ok)).toBe(true);
    });

    it('origin ≤ rootAge ⇒ −∞ (the origin must sit strictly above the root)', () => {
        const { internalAgesAsc, intervals, N: nLeaves } = phydynTreeStats(tree4, ntDated);
        expect(phydynLogDensity(2, 1, 500, 1, 1.4, intervals, internalAgesAsc, nLeaves, 4000)).toBe(-Infinity);
        expect(phydynLogDensity(2, 1, 500, 1, 1.0, intervals, internalAgesAsc, nLeaves, 4000)).toBe(-Infinity);
    });

    it('invalid params (R0/γ/N ≤ 0, non-finite) ⇒ −∞, never NaN or throw', () => {
        const { internalAgesAsc, intervals, N: nLeaves } = phydynTreeStats(tree4, ntDated);
        for (const [R0, g, N] of [[-1, 1, 500], [2, -1, 500], [2, 1, -5], [NaN, 1, 500], [2, Infinity, 500]] as const) {
            const ld = phydynLogDensity(R0, g, N, 1, 2.0, intervals, internalAgesAsc, nLeaves, 400);
            expect(Number.isNaN(ld)).toBe(false);
            expect(ld).toBe(-Infinity);
        }
        // sirTrajectory returns null (not throw) on a depleting-to-zero epidemic.
        const blown = sirTrajectory(50, 1, 20, 1, 5.0, 200);
        if (blown !== null) for (const x of blown.IGrid) expect(Number.isFinite(x) && x >= 0).toBe(true);
    });

    it('subStepsFor scales with |g|·origin (e-foldings), floored at 400', () => {
        expect(subStepsFor(1.0, 1, 5)).toBe(400);                   // R0=1 ⇒ g=0 ⇒ floor
        expect(subStepsFor(3, 1, 10)).toBeGreaterThan(400);         // 2·10 = 20 e-foldings ⇒ 200·20
    });
});

describe('PhyDyn term (\\secref{phydyn})', () => {
    it('term logProb = PhyDyn density + R0 LogNormal + γ Exp + origin Exp (N fixed)', () => {
        const term = phydynTerm({ populationSize: 500, gammaPriorRate: 1, r0PriorLogMean: Math.log(2), r0PriorLogSd: 0.5, originPriorRate: 1, subSteps: 8000 });
        const R0 = 2.2, gamma = 1.1, origin = 2.0, N = 500;
        const st = mode2State([
            ['phydyn.R0', { kind: 'RealArray', value: [R0] }],
            ['phydyn.gamma', { kind: 'RealArray', value: [gamma] }],
            ['phydyn.origin', { kind: 'RealArray', value: [origin] }],
        ]);
        const { internalAgesAsc, intervals, N: nLeaves } = phydynTreeStats(tree4, ntDated);
        const lnR0 = -Math.log(R0) - Math.log(0.5) - 0.5 * Math.log(2 * Math.PI) - ((Math.log(R0) - Math.log(2)) ** 2) / (2 * 0.25);
        const expected = phydynLogDensity(R0, gamma, N, 1, origin, intervals, internalAgesAsc, nLeaves, 8000)
            + lnR0 + (Math.log(1) - 1 * gamma) + rootAgeLogPrior(origin, 1);
        expect(term.logProb(st)).toBeCloseTo(expected, 9);
        expect(term.ownsTreePrior).toBe(true);
        expect(term.name).toBe('phydyn');
        expect(term.operators.map(o => o.name).sort()).toEqual(['phydyn.R0Slide', 'phydyn.gammaSlide', 'phydyn.originSlide']);
    });

    it('N ≤ #sampled-tips ⇒ −∞ (population cannot be below the sample count)', () => {
        const term = phydynTerm({ populationSize: 3 });   // 4 leaves > N=3
        const st = mode2State([
            ['phydyn.R0', { kind: 'RealArray', value: [2] }],
            ['phydyn.gamma', { kind: 'RealArray', value: [1] }],
            ['phydyn.origin', { kind: 'RealArray', value: [2] }],
        ]);
        expect(term.logProb(st)).toBe(-Infinity);
    });

    it('sampleN adds the N slot + slide; default keeps N fixed (3 operators, no N slot)', () => {
        const fixed = phydynTerm({ populationSize: 1000 });
        expect(fixed.stateSchema.map(s => s.slotName)).not.toContain('phydyn.N');
        expect(fixed.operators.length).toBe(3);
        const sampled = phydynTerm({ populationSize: 1000, sampleN: true });
        expect(sampled.stateSchema.map(s => s.slotName)).toContain('phydyn.N');
        expect(sampled.operators.map(o => o.name)).toContain('phydyn.NSlide');
        expect(sampled.operators.length).toBe(4);
    });

    it('fixed term reduces cleanly: logProb = density + origin prior', () => {
        const R0 = 2, gamma = 1.2, N = 800, origin = 2.0;
        const term = phydynTermFixed(R0, gamma, N, origin, { originPriorRate: 1, subSteps: 8000 });
        const st = mode2State();
        const { internalAgesAsc, intervals, N: nLeaves } = phydynTreeStats(tree4, ntDated);
        const expected = phydynLogDensity(R0, gamma, N, 1, origin, intervals, internalAgesAsc, nLeaves, 8000) + rootAgeLogPrior(origin, 1);
        expect(term.logProb(st)).toBeCloseTo(expected, 9);
        expect(term.operators.length).toBe(0);
    });

    it('R0/γ/origin slides are multiplicative MH (logHR = log(x′/x)); origin slide moves origin', () => {
        const term = phydynTerm({ populationSize: 500 });
        for (const [opName, slot, cur] of [['phydyn.R0Slide', 'phydyn.R0', 2], ['phydyn.gammaSlide', 'phydyn.gamma', 1], ['phydyn.originSlide', 'phydyn.origin', 2]] as const) {
            const op = term.operators.find(o => o.name === opName)!;
            expect(op.kind).toBe('mh');
            const st = mode2State([
                ['phydyn.R0', { kind: 'RealArray', value: [2] }],
                ['phydyn.gamma', { kind: 'RealArray', value: [1] }],
                ['phydyn.origin', { kind: 'RealArray', value: [2] }],
            ]);
            const { proposed, logHR } = op.propose(st, seededRNG(11));
            const xNew = (proposed.extra.get(slot)!.value as number[])[0];
            expect(logHR).toBeCloseTo(Math.log(xNew) - Math.log(cur), 12);
            expect(xNew).toBeGreaterThan(0);
        }
    });

    it('sampleInitial seeds R0>0, γ>0, origin>0 AND a VALID (finite-logProb) state; throws without Mode-2', () => {
        const term = phydynTerm({ populationSize: 500 });
        // The seeded state must be valid-by-construction (finite logProb): the origin must sit above
        // the root AND be large enough that I(origin) ≥ #leaves.  Regression for the CLI NaN-at-iter-0
        // bug — origin was drawn from the prior, ignoring the tree, so I(origin) < #leaves ⇒ logProb
        // −∞ ⇒ every move's target ratio was NaN.
        for (const seed of [1, 3, 7, 42]) {
            const seededInit = term.sampleInitial(seededRNG(seed), mode2State());
            expect((seededInit.get('phydyn.R0')!.value as number[])[0]).toBeGreaterThan(0);
            expect((seededInit.get('phydyn.gamma')!.value as number[])[0]).toBeGreaterThan(0);
            expect((seededInit.get('phydyn.origin')!.value as number[])[0]).toBeGreaterThan(0);
            expect(Number.isFinite(term.logProb(mode2State([...seededInit])))).toBe(true);
        }
        const init = term.sampleInitial(seededRNG(3), mode2State());
        expect((init.get('phydyn.R0')!.value as number[])[0]).toBeGreaterThan(0);
        expect((init.get('phydyn.gamma')!.value as number[])[0]).toBeGreaterThan(0);
        expect((init.get('phydyn.origin')!.value as number[])[0]).toBeGreaterThan(0);
        const noTimes: ChainState = { history: emptyHistory(), extra: new Map([
            ['phydyn.R0', { kind: 'RealArray', value: [2] }], ['phydyn.gamma', { kind: 'RealArray', value: [1] }], ['phydyn.origin', { kind: 'RealArray', value: [2] }]]) };
        expect(() => term.logProb(noTimes)).toThrow(/Mode 2/);
    });

    it('missing slot throws a clear error', () => {
        const term = phydynTerm({ populationSize: 500 });
        const st = mode2State([['phydyn.R0', { kind: 'RealArray', value: [2] }], ['phydyn.gamma', { kind: 'RealArray', value: [1] }]]);
        expect(() => term.logProb(st)).toThrow(/phydyn.origin slot absent/);
    });
});
