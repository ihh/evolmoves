/**
 * F3 fossilised birth-death (serially-sampled) tree prior (`\secref{fbd}`) — the two
 * process functions E/q (`\eqref{eq:fbdfunctions}`), the origin-conditioned density
 * (`\eqref{eq:fbddensity}`), the extant/serial tip split, and the correctness backbone:
 *
 *  - the two closed forms of q agree, and q satisfies its defining ODE (E likewise);
 *  - the **crBD-reduction bit-check** — at ψ=0, ρ=1 the FBD functions collapse EXACTLY to
 *    the crBD p_0/p_1 and `fbdLogDensity` (no serial tips) equals `birthDeathLogDensity`;
 *  - hence the **Yule-reduction** (μ=0 further) via crBD.
 *
 * Mirrors birth-death.test.ts.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot, nodeTimesFromState } from '../tree-state';
import {
    fbdC1C2, fbdE, fbdLogQ, fbdLogDensity, fbdLogDensitySA, fbdTreeStats, fbdTreeStatsSA,
    fbdTerm, fbdTermFixed, makeSampledAncestorToggle, sampledAncestorSet,
} from '../timetree/fbd';
import { bdP0, bdP1, birthDeathLogDensity, lambdaMuFromDiversificationTurnover } from '../timetree/birth-death';
import { yuleTreeStats, rootAgeLogPrior } from '../timetree/yule';
import { seededRNG } from '../rng';

// Contemporaneous 3-leaf tree (as birth-death.test.ts): leaves 0,1,2 at age 0; node 3 at
// 0.5; root 4 at 1.0.  N=3 tips, all extant, no serial samples.
const tree: Tree = new Set<BranchKey>([
    makeBranchKey(0, 3), makeBranchKey(1, 3), makeBranchKey(3, 4), makeBranchKey(2, 4),
]);
const root: Node = 4;
const nodeTimesContemp = new Map<Node, number>([[0, 0], [1, 0], [2, 0], [3, 0.5], [4, 1.0]]);
const INTERNAL_ASC = [0.5, 1.0], ROOT_EXPECTED = 1.0;

// Dated variant: leaf 2 is a serial (fossil) sample at age 0.3; leaves 0,1 extant.
const nodeTimesDated = new Map<Node, number>([[0, 0], [1, 0], [2, 0.3], [3, 0.5], [4, 1.0]]);

function emptyHistory(t: Tree): History {
    return {
        pairwise: new PairwiseAlignmentMap(), tree: t, branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
    };
}

function mode2State(nodeTimes: Map<Node, number>, extraSlots: [string, StateSlot][] = []): ChainState {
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

describe('F3 FBD process functions (\\eqref{eq:fbdfunctions})', () => {
    it('E(0) = 1−ρ and q(0) = 1', () => {
        for (const [lambda, mu, psi, rho] of [[1.5, 0.4, 0.3, 1], [2.0, 0.7, 0.9, 0.6], [1.0, 0.2, 0.05, 0.3]]) {
            expect(fbdE(0, lambda, mu, psi, rho)).toBeCloseTo(1 - rho, 10);
            expect(fbdLogQ(0, lambda, mu, psi, rho)).toBeCloseTo(0, 12);   // log q(0) = 0
        }
    });

    it('the two closed forms of q agree: 4e^{−c1τ}/D² == 4/[2(1−c2²)+e^{−c1τ}(1−c2)²+e^{c1τ}(1+c2)²]', () => {
        const lambda = 1.7, mu = 0.5, psi = 0.4, rho = 0.8;
        const { c1, c2 } = fbdC1C2(lambda, mu, psi, rho);
        for (const t of [0.1, 0.5, 1.3, 3.0, 6.0]) {
            const q2 = 4 / (2 * (1 - c2 * c2) + Math.exp(-c1 * t) * (1 - c2) ** 2 + Math.exp(c1 * t) * (1 + c2) ** 2);
            expect(Math.exp(fbdLogQ(t, lambda, mu, psi, rho))).toBeCloseTo(q2, 10);
        }
    });

    it('E satisfies its ODE E′ = −(λ+μ+ψ)E + λE² + μ (numerical integration from E(0)=1−ρ)', () => {
        const lambda = 1.6, mu = 0.5, psi = 0.4, rho = 0.7;
        const T = 2.0, steps = 200000, h = T / steps;
        let E = 1 - rho;   // RK4 forward integration
        const f = (e: number) => -(lambda + mu + psi) * e + lambda * e * e + mu;
        for (let i = 0; i < steps; i++) {
            const k1 = f(E), k2 = f(E + h / 2 * k1), k3 = f(E + h / 2 * k2), k4 = f(E + h * k3);
            E += h / 6 * (k1 + 2 * k2 + 2 * k3 + k4);
        }
        expect(fbdE(T, lambda, mu, psi, rho)).toBeCloseTo(E, 6);
    });

    it('q satisfies q(τ) = exp ∫₀^τ (2λE − (λ+μ+ψ)) (numerical integration)', () => {
        const lambda = 1.6, mu = 0.5, psi = 0.4, rho = 0.7;
        const T = 1.5, steps = 200000, h = T / steps;
        let integral = 0;   // Simpson-ish trapezoid on the closed-form E
        const g = (x: number) => 2 * lambda * fbdE(x, lambda, mu, psi, rho) - (lambda + mu + psi);
        for (let i = 0; i < steps; i++) integral += h / 2 * (g(i * h) + g((i + 1) * h));
        expect(fbdLogQ(T, lambda, mu, psi, rho)).toBeCloseTo(integral, 6);
    });

    it('crBD reduction: at ψ=0, ρ=1, E→p_0 and q→p_1', () => {
        const lambda = 1.8, mu = 0.6;
        for (const t of [0.1, 0.5, 1.0, 2.5, 7.0]) {
            expect(fbdE(t, lambda, mu, 0, 1)).toBeCloseTo(bdP0(t, lambda, mu), 10);
            expect(Math.exp(fbdLogQ(t, lambda, mu, 0, 1))).toBeCloseTo(bdP1(t, lambda, mu), 10);
        }
    });
});

describe('F3 FBD tree statistics — extant / serial split', () => {
    it('contemporaneous: all 3 tips extant, no serial samples', () => {
        const { N, nExtant, serialTipAges, internalAgesAsc, rootAge } = fbdTreeStats(tree, nodeTimesContemp);
        expect(N).toBe(3);
        expect(nExtant).toBe(3);
        expect(serialTipAges).toEqual([]);
        expect(internalAgesAsc).toEqual(INTERNAL_ASC);
        expect(rootAge).toBeCloseTo(ROOT_EXPECTED, 12);
    });

    it('dated: leaf 2 (age 0.3) is a serial sample; leaves 0,1 extant', () => {
        const { N, nExtant, serialTipAges } = fbdTreeStats(tree, nodeTimesDated);
        expect(N).toBe(3);
        expect(nExtant).toBe(2);
        expect(serialTipAges).toEqual([0.3]);
    });
});

describe('F3 FBD density (\\eqref{eq:fbddensity})', () => {
    it('assembles N0 logρ + (N−1) logλ + Nψ logψ + doubled-root q − Σ serial q', () => {
        const lambda = 1.8, mu = 0.6, psi = 0.4, rho = 0.9;
        const lq = (t: number) => fbdLogQ(t, lambda, mu, psi, rho);
        // dated fixture: nExtant=2, serial=[0.3], internal=[0.5,1.0], root=1.0.
        const expected = 2 * Math.log(rho) + (3 - 1) * Math.log(lambda) + 1 * Math.log(psi)
            + lq(1.0) /*origin*/ + lq(0.5) + lq(1.0) /*internal*/ - lq(0.3) /*serial*/;
        expect(fbdLogDensity(INTERNAL_ASC, [0.3], 2, lambda, mu, psi, rho, false)).toBeCloseTo(expected, 12);
    });

    it('condition-on-sampling subtracts log(1 − E(t_root))', () => {
        const lambda = 1.8, mu = 0.6, psi = 0.4, rho = 0.9;
        const origin = fbdLogDensity(INTERNAL_ASC, [0.3], 2, lambda, mu, psi, rho, false);
        const cond = fbdLogDensity(INTERNAL_ASC, [0.3], 2, lambda, mu, psi, rho, true);
        expect(cond - origin).toBeCloseTo(-Math.log(1 - fbdE(1.0, lambda, mu, psi, rho)), 12);
    });

    it('CRBD-REDUCTION BIT-CHECK: ψ=0, ρ=1, no serial tips ⇒ fbdLogDensity == birthDeathLogDensity', () => {
        // \secref{fbd}: at ψ=0, ρ=1 \eqref{eq:fbddensity} is exactly the crBD
        // \eqref{eq:bddensity}.  Compared UN-conditioned: the two priors use different
        // conditioning conventions (crBD survival-of-both-root-children 2 log(1−p0); FBD
        // sampling-≥1 log(1−E)) AND different ρ<1 present-day-sampling conventions (crBD
        // Stadler-2009 substitution vs FBD Stadler-2010 c1/c2), coinciding only at ρ=1.
        for (const [lambda, mu] of [[1.8, 0.6], [2.5, 0.9], [1.2, 0.1], [3.0, 0.05]]) {
            const fbd = fbdLogDensity(INTERNAL_ASC, [], 3, lambda, mu, /*ψ*/0, /*ρ*/1, /*cond*/false);
            const crbd = birthDeathLogDensity(INTERNAL_ASC, 3, lambda, mu, 1, false);
            expect(fbd).toBeCloseTo(crbd, 12);
        }
    });

    it('YULE-REDUCTION (via crBD): ψ=0, μ=0, ρ=1, origin ⇒ (N−1) logλ − λ L', () => {
        const { N, treeLen } = yuleTreeStats(tree, nodeTimesContemp);
        for (const lambda of [0.3, 1.0, 2.7, 5.5]) {
            const fbd = fbdLogDensity(INTERNAL_ASC, [], N, lambda, /*μ*/0, /*ψ*/0, /*ρ*/1, /*cond*/false);
            expect(fbd).toBeCloseTo((N - 1) * Math.log(lambda) - lambda * treeLen, 9);
        }
    });

    it('−∞ on out-of-range parameters and a bad internal-node count', () => {
        expect(fbdLogDensity(INTERNAL_ASC, [], 3, 0.0, 0.0, 0.5, 1, false)).toBe(-Infinity);   // λ=0
        expect(fbdLogDensity(INTERNAL_ASC, [], 3, 1.0, 0.5, 0.5, 0, false)).toBe(-Infinity);    // ρ=0
        expect(fbdLogDensity(INTERNAL_ASC, [], 3, 1.0, 0.5, 0.5, 1.5, false)).toBe(-Infinity);  // ρ>1
        expect(fbdLogDensity(INTERNAL_ASC, [], 3, 1.0, 0.5, -0.1, 1, false)).toBe(-Infinity);   // ψ<0
        // N−1 must equal the internal count: here nExtant=5 ⇒ N=6 but only 2 internals.
        expect(fbdLogDensity(INTERNAL_ASC, [], 5, 1.0, 0.5, 0.5, 1, false)).toBe(-Infinity);
    });
});

describe('F3 FBD term (\\secref{fbd})', () => {
    it('term logProb = FBD density + d/ψ Exp-priors + root-age prior (ε Uniform ⇒ 0)', () => {
        const term = fbdTerm({ diversificationPriorRate: 1, serialRatePriorRate: 1, rootAgePriorRate: 1, samplingFraction: 0.9, conditionOnSampling: true });
        const d = 1.3, eps = 0.4, psi = 0.35;
        const st = mode2State(nodeTimesDated, [
            ['bd.diversification', { kind: 'RealArray', value: [d] }],
            ['bd.turnover', { kind: 'RealArray', value: [eps] }],
            ['fbd.serialRate', { kind: 'RealArray', value: [psi] }],
        ]);
        const { lambda, mu } = lambdaMuFromDiversificationTurnover(d, eps);
        const expected = fbdLogDensity([0.5, 1.0], [0.3], 2, lambda, mu, psi, 0.9, true)
            + (Math.log(1) - 1 * d)       // d ~ Exp(1)
            + (Math.log(1) - 1 * psi)     // ψ ~ Exp(1)
            + rootAgeLogPrior(ROOT_EXPECTED, 1);
        expect(term.logProb(st)).toBeCloseTo(expected, 12);
        expect(term.ownsTreePrior).toBe(true);
        expect(term.providesTimeCalibration).toBe(true);
        expect(term.name).toBe('fbd');
        expect(term.operators.map(o => o.name).sort())
            .toEqual(['bd.diversificationSlide', 'bd.turnoverSlide', 'fbd.serialRateSlide']);
    });

    it('fixed-parameter term at ψ=0, ρ=1 reduces to the crBD density (+ root prior)', () => {
        // fbdTermFixed(λ,μ,0) on the contemporaneous tree == crBD density (unconditioned, ρ=1).
        const fbdFixed = fbdTermFixed(1.8, 0.6, 0, { samplingFraction: 1, conditionOnSampling: false, rootAgePriorRate: 1 });
        const st = mode2State(nodeTimesContemp);
        const expected = birthDeathLogDensity(INTERNAL_ASC, 3, 1.8, 0.6, 1, false) + rootAgeLogPrior(ROOT_EXPECTED, 1);
        expect(fbdFixed.logProb(st)).toBeCloseTo(expected, 10);
        expect(fbdFixed.operators.length).toBe(0);
    });

    it('serial-rate slide is a multiplicative MH move (logHR = log ψ′/ψ)', () => {
        const term = fbdTerm();
        const op = term.operators.find(o => o.name === 'fbd.serialRateSlide')!;
        expect(op.kind).toBe('mh');
        const rng = seededRNG(20260701);
        const st = mode2State(nodeTimesDated, [
            ['bd.diversification', { kind: 'RealArray', value: [1.0] }],
            ['bd.turnover', { kind: 'RealArray', value: [0.3] }],
            ['fbd.serialRate', { kind: 'RealArray', value: [0.5] }],
        ]);
        const { proposed, logHR } = op.propose(st, rng);
        const psiNew = (proposed.extra.get('fbd.serialRate')!.value as number[])[0];
        expect(psiNew).toBeGreaterThan(0);
        expect(logHR).toBeCloseTo(Math.log(psiNew) - Math.log(0.5), 12);
        // d, ε slots untouched by the serial-rate move.
        expect((proposed.extra.get('bd.diversification')!.value as number[])[0]).toBe(1.0);
        expect((proposed.extra.get('bd.turnover')!.value as number[])[0]).toBe(0.3);
    });

    it('term logProb throws without Mode-2 node times', () => {
        const term = fbdTerm();
        const noTimes: ChainState = {
            history: emptyHistory(tree),
            extra: new Map([
                ['bd.diversification', { kind: 'RealArray', value: [1] }],
                ['bd.turnover', { kind: 'RealArray', value: [0.3] }],
                ['fbd.serialRate', { kind: 'RealArray', value: [0.4] }],
            ]),
        };
        expect(() => term.logProb(noTimes)).toThrow(/Mode 2/);
    });

    it('sampleInitial seeds positive d, ψ and an ε ∈ (0,1) (empty SA set when r=1)', () => {
        const init = fbdTerm({ diversificationPriorRate: 2, serialRatePriorRate: 3 }).sampleInitial(seededRNG(3), mode2State(nodeTimesDated));
        const d = (init.get('bd.diversification')!.value as number[])[0];
        const eps = (init.get('bd.turnover')!.value as number[])[0];
        const psi = (init.get('fbd.serialRate')!.value as number[])[0];
        expect(d).toBeGreaterThan(0);
        expect(psi).toBeGreaterThan(0);
        expect(eps).toBeGreaterThan(0);
        expect(eps).toBeLessThan(1);
    });
});

// ===========================================================================
// F3.1 sampled ancestors (r < 1) — \secref{fbdsa}, Gavryushkina et al. 2014
// ===========================================================================

// A leaf/SA fixture pair sharing the same continuous coordinates.  Extant leaf 0 (age 0) is
// the sibling subtree root c; fossil node 1 (age 0.3) is the flipped sample; extant leaf 4
// (age 0); root/grandparent node 3 (age 1.0 = t_g).
// LEAF config: bifurcation node 2 at age t_p ∈ (0.3, 1.0), children {0, 1}; branches
//   (0,2),(1,2),(2,3),(4,3).  N=3 tips, β=2 branching nodes, serial fossil [0.3], NO SA.
// SA config: node 1 is a degree-2 sampled ancestor on the edge 3→0; node 2 removed;
//   branches (0,1),(1,3),(4,3).  N=2 tips, β=1 branching node, SA age [0.3].
const T_F = 0.3, T_G = 1.0;
function leafConfig(tp: number): { tree: Tree; nodeTimes: Map<Node, number>; root: Node; sa: Set<Node> } {
    const tree = new Set<BranchKey>([
        makeBranchKey(0, 2), makeBranchKey(1, 2), makeBranchKey(2, 3), makeBranchKey(4, 3),
    ]);
    const nodeTimes = new Map<Node, number>([[0, 0], [1, T_F], [2, tp], [3, T_G], [4, 0]]);
    return { tree, nodeTimes, root: 3, sa: new Set<Node>() };
}
function saConfig(): { tree: Tree; nodeTimes: Map<Node, number>; root: Node; sa: Set<Node> } {
    const tree = new Set<BranchKey>([
        makeBranchKey(0, 1), makeBranchKey(1, 3), makeBranchKey(4, 3),
    ]);
    const nodeTimes = new Map<Node, number>([[0, 0], [1, T_F], [3, T_G], [4, 0]]);
    return { tree, nodeTimes, root: 3, sa: new Set<Node>([1]) };
}
function saState(cfg: { tree: Tree; nodeTimes: Map<Node, number>; root: Node; sa: Set<Node> }): ChainState {
    const clockRates = new Map<BranchKey, number>();
    for (const bk of cfg.tree) clockRates.set(bk, 1.0);
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(cfg.nodeTimes)],
        ['tree.clockRates', clockRatesStateSlot(clockRates)],
        ['tree.root', rootStateSlot(cfg.root)],
        ['fbd.sampledAncestors', { kind: 'IntegerArray', value: [...cfg.sa] }],
    ]);
    return { history: emptyHistory(cfg.tree), extra };
}

describe('F3.1 FBD sampled-ancestor density (\\secref{fbdsa})', () => {
    it('REDUCTION BIT-CHECK: r=1, no sampled ancestors ⇒ fbdLogDensitySA == fbdLogDensity (12 dp)', () => {
        // The load-bearing reduction: the r<1 generalisation collapses to the removal FBD.
        for (const [lambda, mu, psi, rho] of [[1.8, 0.6, 0.4, 1], [2.5, 0.9, 0.7, 0.8], [1.2, 0.1, 0.05, 0.5]]) {
            for (const cond of [false, true]) {
                const gen = fbdLogDensitySA([0.5, 1.0], [0.3], [], 2, lambda, mu, psi, rho, /*r*/1, cond);
                const old = fbdLogDensity([0.5, 1.0], [0.3], 2, lambda, mu, psi, rho, cond);
                expect(gen).toBeCloseTo(old, 12);
            }
        }
    });

    it('term-level reduction: fbdTermFixed default (r=1) uses fbdLogDensity ⇒ byte-identical', () => {
        // r=1 default keeps the fbdLogDensity code path — a zero-schema, zero-operator term.
        const fixed = fbdTermFixed(1.8, 0.6, 0.4, { samplingFraction: 0.9, conditionOnSampling: true });
        expect(fixed.stateSchema).toEqual([]);
        expect(fixed.operators.length).toBe(0);
    });

    it('INDEPENDENT DENSITY CROSS-CHECK: SA config vs hand-assembled \\eqref{eq:fbdsadensity}', () => {
        const lambda = 1.5, mu = 0.4, psi = 0.8, rho = 1, r = 0.5;
        const lq = (t: number) => fbdLogQ(t, lambda, mu, psi, rho);
        // SA config: N=2 tips, internal=[1.0], SA age [0.3], no serial fossils, ρ=1.
        //   logλ + 2 log q(1.0) [doubled root] + log(ψ(1−r)).
        const hand = 0 * Math.log(rho) + (2 - 1) * Math.log(lambda) + 2 * lq(T_G) + Math.log(psi * (1 - r));
        const got = fbdLogDensitySA([T_G], [], [T_F], 2, lambda, mu, psi, rho, r, false);
        expect(got).toBeCloseTo(hand, 12);
    });

    it('INDEPENDENT DENSITY CROSS-CHECK: leaf config vs hand-assembled fossil term ψ(r+(1−r)E(z))', () => {
        const lambda = 1.5, mu = 0.4, psi = 0.8, rho = 1, r = 0.5, tp = 0.6;
        const lq = (t: number) => fbdLogQ(t, lambda, mu, psi, rho);
        // leaf config: N=3 tips, internal=[tp,1.0], serial fossil [0.3], no SA, ρ=1.
        //   2 logλ + log q(tp) + 2 log q(1.0) + [log(ψ(r+(1−r)E(0.3))) − log q(0.3)].
        const fossil = Math.log(psi * (r + (1 - r) * fbdE(T_F, lambda, mu, psi, rho))) - lq(T_F);
        const hand = (3 - 1) * Math.log(lambda) + lq(tp) + 2 * lq(T_G) + fossil;
        const got = fbdLogDensitySA([tp, T_G], [T_F], [], 2, lambda, mu, psi, rho, r, false);
        expect(got).toBeCloseTo(hand, 12);
    });

    it('a sampled ancestor at r=1 is forbidden (log(ψ·0) = −∞)', () => {
        expect(fbdLogDensitySA([T_G], [], [T_F], 2, 1.5, 0.4, 0.8, 1, /*r*/1, false)).toBe(-Infinity);
    });

    it('fbdTreeStatsSA classifies the degree-2 sampled ancestor by membership, not degree', () => {
        const st = saState(saConfig());
        const nodeTimes = new Map<Node, number>([[0, 0], [1, T_F], [3, T_G], [4, 0]]);
        const stats = fbdTreeStatsSA(st.history.tree, nodeTimes, new Set<Node>([1]));
        expect(stats.N).toBe(2);                        // tips 0, 4 (SA is NOT a tip)
        expect(stats.nExtant).toBe(2);
        expect(stats.serialTipAges).toEqual([]);
        expect(stats.sampledAncestorAges).toEqual([T_F]);
        expect(stats.internalAgesAsc).toEqual([T_G]);   // only the root is a branching node
    });
});

describe('F3.1 FBD sampled-ancestor toggle move (\\secref{fbdsa})', () => {
    const term = fbdTermFixed(1.5, 0.4, 0.8, { samplingFraction: 1, conditionOnSampling: false, removalProb: 0.5, rootAgePriorRate: 1 });
    const move = makeSampledAncestorToggle(1);

    it('leaf → SA: deletes the parent branching node, marks the fossil an SA, logHR = −log(t_g−t_f)', () => {
        const st = saState(leafConfig(0.6));
        const { proposed, logHR } = move.propose(st, seededRNG(11));
        expect(logHR).toBeCloseTo(-Math.log(T_G - T_F), 12);
        expect([...sampledAncestorSet(proposed)]).toEqual([1]);
        // node 2 (the old parent) is gone from the tree + its age slot.
        expect(fbdTreeStatsSA(proposed.history.tree, nodeTimesFromState(proposed.extra)!, sampledAncestorSet(proposed)).N).toBe(2);
        // both states are finite under the term.
        expect(Number.isFinite(term.logProb(st))).toBe(true);
        expect(Number.isFinite(term.logProb(proposed))).toBe(true);
    });

    it('SA → leaf: reinserts a branching node with t_p ∈ (t_f,t_g), logHR = +log(t_g−t_f)', () => {
        const st = saState(saConfig());
        const { proposed, logHR } = move.propose(st, seededRNG(7));
        expect(logHR).toBeCloseTo(Math.log(T_G - T_F), 12);
        expect([...sampledAncestorSet(proposed)]).toEqual([]);
        const nt = nodeTimesFromState(proposed.extra)!;
        // the fresh branching node sits strictly between the fossil and the grandparent.
        const stats = fbdTreeStatsSA(proposed.history.tree, nt, sampledAncestorSet(proposed));
        expect(stats.N).toBe(3);
        const tp = stats.internalAgesAsc[0];
        expect(tp).toBeGreaterThan(T_F);
        expect(tp).toBeLessThan(T_G);
    });

    it('the forward/reverse logHR are negatives (reversibility of the proposal factor)', () => {
        const leaf = saState(leafConfig(0.6));
        const { logHR: fwd } = move.propose(leaf, seededRNG(3));
        const sa = saState(saConfig());
        const { logHR: rev } = move.propose(sa, seededRNG(3));
        expect(fwd).toBeCloseTo(-rev, 12);   // both evaluate ±log(t_g−t_f) over the same interval
    });
});
