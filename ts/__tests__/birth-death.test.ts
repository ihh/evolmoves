/**
 * F3 constant-rate birth-death (crBD) tree prior (`\secref{bdpriors}`) — the two
 * process functions p_0/p_1, the origin-conditioned density, the tree statistics, the
 * (d, ε) ↔ (λ, μ) reparameterisation, the term's logProb reading the Mode-2 slots, and
 * the **Yule-reduction bit-check** (`\eqref{eq:bddensity}` at μ=0,ρ=1 collapses to the
 * origin form of the Yule `(N-1) log λ − λ L`).  Mirrors yule.test.ts.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import {
    bdP0, bdP1, birthDeathLogDensity, birthDeathTreeStats,
    lambdaMuFromDiversificationTurnover, birthDeathTerm, birthDeathTermFixed,
} from '../timetree/birth-death';
import { yuleTreeStats, rootAgeLogPrior } from '../timetree/yule';
import { seededRNG } from '../rng';

// The same 3-leaf rooted timed tree as yule.test.ts / timetree-terms.test.ts:
// leaves 0,1,2 at age 0; node 3 = parent(0,1) at 0.5; root 4 at 1.0.
const tree: Tree = new Set<BranchKey>([
    makeBranchKey(0, 3), makeBranchKey(1, 3), makeBranchKey(3, 4), makeBranchKey(2, 4),
]);
const root: Node = 4;
const nodeTimes = new Map<Node, number>([[0, 0], [1, 0], [2, 0], [3, 0.5], [4, 1.0]]);
const N_EXPECTED = 3, L_EXPECTED = 2.5, ROOT_EXPECTED = 1.0;
// Internal nodes 3 (age 0.5) and 4 (age 1.0, root); ascending [0.5, 1.0].
const INTERNAL_ASC = [0.5, 1.0];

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

describe('F3 birth-death process functions (\\eqref{eq:bdfunctions})', () => {
    it('p_0/p_1 match the closed forms at ρ=1', () => {
        const lambda = 1.5, mu = 0.4, r = lambda - mu;
        for (const t of [0, 0.3, 1.0, 2.5, 7.0]) {
            const den = lambda - mu * Math.exp(-r * t);
            expect(bdP0(t, lambda, mu)).toBeCloseTo((mu * (1 - Math.exp(-r * t))) / den, 12);
            expect(bdP1(t, lambda, mu)).toBeCloseTo((r * r * Math.exp(-r * t)) / (den * den), 12);
        }
    });

    it('p_1(t) = e^{−rt}(1 − p_0(t))² at ρ=1 (the second equality)', () => {
        const lambda = 2.0, mu = 0.7, r = lambda - mu;
        for (const t of [0.1, 0.5, 1.3, 4.0]) {
            const alt = Math.exp(-r * t) * Math.pow(1 - bdP0(t, lambda, mu), 2);
            expect(bdP1(t, lambda, mu)).toBeCloseTo(alt, 12);
        }
    });

    it('p_0(0) = 0, p_1(0) = 1 (no time to go extinct / one lineage)', () => {
        expect(bdP0(0, 1.5, 0.4)).toBeCloseTo(0, 12);
        expect(bdP1(0, 1.5, 0.4)).toBeCloseTo(1, 12);
    });

    it('p_0(t) → μ/λ as t → ∞', () => {
        const lambda = 1.5, mu = 0.4;
        expect(bdP0(1000, lambda, mu)).toBeCloseTo(mu / lambda, 8);
    });
});

describe('F3 birth-death density (\\eqref{eq:bddensity})', () => {
    it('birthDeathTreeStats reads N, ascending internal ages, and root age', () => {
        const { N, internalAgesAsc, rootAge } = birthDeathTreeStats(tree, nodeTimes);
        expect(N).toBe(N_EXPECTED);
        expect(internalAgesAsc).toEqual(INTERNAL_ASC);
        expect(rootAge).toBeCloseTo(ROOT_EXPECTED, 12);
    });

    it('density = N logρ + (N-1) logλ + 2 log p_1(t_1) + Σ_{i≥2} log p_1(t_i), origin conditioning', () => {
        const lambda = 1.8, mu = 0.6, rho = 1;
        const logP1 = (t: number) => Math.log(bdP1(t, lambda, mu, rho));
        // Internal ages ascending [0.5, 1.0]; root = 1.0.
        const expected = N_EXPECTED * Math.log(rho) + (N_EXPECTED - 1) * Math.log(lambda)
            + 2 * logP1(1.0) + logP1(0.5);
        expect(birthDeathLogDensity(INTERNAL_ASC, N_EXPECTED, lambda, mu, rho, false))
            .toBeCloseTo(expected, 12);
    });

    it('survival conditioning subtracts 2 log(1 − p_0(t_1))', () => {
        const lambda = 1.8, mu = 0.6, rho = 1;
        const origin = birthDeathLogDensity(INTERNAL_ASC, N_EXPECTED, lambda, mu, rho, false);
        const survival = birthDeathLogDensity(INTERNAL_ASC, N_EXPECTED, lambda, mu, rho, true);
        expect(survival - origin).toBeCloseTo(-2 * Math.log(1 - bdP0(1.0, lambda, mu, rho)), 12);
    });

    it('Yule-reduction bit-check: μ=0, ρ=1, origin conditioning ⇒ (N-1) logλ − λ L', () => {
        // \secref{bdpriors}: at μ=0,ρ=1 the crBD density collapses to the ORIGIN form of
        // the Yule, (N-1) logλ − λ L, using 2 t_1 + Σ_{i≥2} t_i = L.
        const { N, treeLen } = yuleTreeStats(tree, nodeTimes);   // L via the Yule accountancy
        expect(treeLen).toBeCloseTo(L_EXPECTED, 12);
        for (const lambda of [0.3, 1.0, 2.7, 5.5]) {
            const bd = birthDeathLogDensity(INTERNAL_ASC, N, lambda, /*mu*/0, /*rho*/1, /*survival*/false);
            const yuleOrigin = (N - 1) * Math.log(lambda) - lambda * treeLen;
            expect(bd).toBeCloseTo(yuleOrigin, 9);
        }
    });

    it('density is −∞ for out-of-range parameters (μ≥λ, λ≤0, ρ∉(0,1])', () => {
        expect(birthDeathLogDensity(INTERNAL_ASC, 3, 1.0, 1.0, 1, false)).toBe(-Infinity); // μ=λ
        expect(birthDeathLogDensity(INTERNAL_ASC, 3, 1.0, 2.0, 1, false)).toBe(-Infinity); // μ>λ
        expect(birthDeathLogDensity(INTERNAL_ASC, 3, 0.0, 0.0, 1, false)).toBe(-Infinity); // λ=0
        expect(birthDeathLogDensity(INTERNAL_ASC, 3, 1.0, 0.0, 0, false)).toBe(-Infinity); // ρ=0
        expect(birthDeathLogDensity(INTERNAL_ASC, 3, 1.0, 0.0, 1.5, false)).toBe(-Infinity); // ρ>1
    });
});

describe('F3 birth-death reparameterisation (d, ε) ↔ (λ, μ)', () => {
    it('λ = d/(1−ε), μ = εd/(1−ε); r = λ−μ = d', () => {
        for (const [d, eps] of [[1.0, 0.0], [2.0, 0.5], [0.7, 0.9], [3.0, 0.25]]) {
            const { lambda, mu } = lambdaMuFromDiversificationTurnover(d, eps);
            expect(lambda - mu).toBeCloseTo(d, 12);         // net diversification
            expect(mu / lambda).toBeCloseTo(eps, 12);       // turnover
        }
    });

    it('ε=0 recovers the pure-birth (Yule) point μ=0, λ=d', () => {
        const { lambda, mu } = lambdaMuFromDiversificationTurnover(1.7, 0);
        expect(lambda).toBeCloseTo(1.7, 12);
        expect(mu).toBeCloseTo(0, 12);
    });
});

describe('F3 birth-death term (\\secref{bdpriors})', () => {
    it('term logProb = crBD density + d Exp-prior + root-age Exp-prior (ε Uniform ⇒ 0)', () => {
        const term = birthDeathTerm({ diversificationPriorRate: 1, rootAgePriorRate: 1, conditionOnSurvival: true });
        const d = 1.3, eps = 0.4;
        const st = mode2State([
            ['bd.diversification', { kind: 'RealArray', value: [d] }],
            ['bd.turnover', { kind: 'RealArray', value: [eps] }],
        ]);
        const { lambda, mu } = lambdaMuFromDiversificationTurnover(d, eps);
        const expected = birthDeathLogDensity(INTERNAL_ASC, N_EXPECTED, lambda, mu, 1, true)
            + (Math.log(1) - 1 * d)                 // d ~ Exp(1)
            + rootAgeLogPrior(ROOT_EXPECTED, 1);
        expect(term.logProb(st)).toBeCloseTo(expected, 12);
        expect(term.ownsTreePrior).toBe(true);
        expect(term.providesTimeCalibration).toBe(true);
        expect(term.name).toBe('birthDeath');
        expect(term.operators.map(o => o.name).sort())
            .toEqual(['bd.diversificationSlide', 'bd.turnoverSlide']);
    });

    it('fixed-parameter term logProb = crBD density + root-age prior (no operators)', () => {
        const term = birthDeathTermFixed(1.8, 0.6, { rootAgePriorRate: 1, conditionOnSurvival: true });
        const st = mode2State();
        const expected = birthDeathLogDensity(INTERNAL_ASC, N_EXPECTED, 1.8, 0.6, 1, true)
            + rootAgeLogPrior(ROOT_EXPECTED, 1);
        expect(term.logProb(st)).toBeCloseTo(expected, 12);
        expect(term.operators.length).toBe(0);
    });

    it('term logProb is −∞ for a boundary/out-of-range ε (ε≥1)', () => {
        const term = birthDeathTerm();
        const st = mode2State([
            ['bd.diversification', { kind: 'RealArray', value: [1.0] }],
            ['bd.turnover', { kind: 'RealArray', value: [1.0] }],   // ε=1 ⇒ μ=λ ⇒ invalid
        ]);
        expect(term.logProb(st)).toBe(-Infinity);
    });

    it('term logProb throws without Mode-2 node times', () => {
        const term = birthDeathTerm();
        const noTimes: ChainState = {
            history: emptyHistory(tree),
            extra: new Map([
                ['bd.diversification', { kind: 'RealArray', value: [1] }],
                ['bd.turnover', { kind: 'RealArray', value: [0.3] }],
            ]),
        };
        expect(() => term.logProb(noTimes)).toThrow(/Mode 2/);
    });

    it('diversification slide is a multiplicative MH move (logHR = log d′/d)', () => {
        const term = birthDeathTerm();
        const op = term.operators.find(o => o.name === 'bd.diversificationSlide')!;
        expect(op.kind).toBe('mh');
        const rng = seededRNG(20260701);
        const st = mode2State([
            ['bd.diversification', { kind: 'RealArray', value: [2.0] }],
            ['bd.turnover', { kind: 'RealArray', value: [0.3] }],
        ]);
        const { proposed, logHR } = op.propose(st, rng);
        const dNew = (proposed.extra.get('bd.diversification')!.value as number[])[0];
        expect(dNew).toBeGreaterThan(0);
        expect(logHR).toBeCloseTo(Math.log(dNew) - Math.log(2.0), 12);
        // turnover slot untouched by the diversification move.
        expect((proposed.extra.get('bd.turnover')!.value as number[])[0]).toBe(0.3);
    });

    it('turnover slide is a logit MH move keeping ε ∈ (0,1) (logHR = log ε′(1−ε′)/[ε(1−ε)])', () => {
        const term = birthDeathTerm();
        const op = term.operators.find(o => o.name === 'bd.turnoverSlide')!;
        expect(op.kind).toBe('mh');
        const rng = seededRNG(7);
        let st = mode2State([
            ['bd.diversification', { kind: 'RealArray', value: [1.0] }],
            ['bd.turnover', { kind: 'RealArray', value: [0.4] }],
        ]);
        for (let i = 0; i < 200; i++) {
            const prev = (st.extra.get('bd.turnover')!.value as number[])[0];
            const { proposed, logHR } = op.propose(st, rng);
            const eps = (proposed.extra.get('bd.turnover')!.value as number[])[0];
            expect(eps).toBeGreaterThan(0);
            expect(eps).toBeLessThan(1);
            const expectHR = Math.log(eps * (1 - eps)) - Math.log(prev * (1 - prev));
            expect(logHR).toBeCloseTo(expectHR, 12);
            st = proposed;
        }
    });

    it('sampleInitial seeds a positive d and an ε ∈ [0,1)', () => {
        const init = birthDeathTerm({ diversificationPriorRate: 2 }).sampleInitial(seededRNG(3), mode2State());
        const d = (init.get('bd.diversification')!.value as number[])[0];
        const eps = (init.get('bd.turnover')!.value as number[])[0];
        expect(d).toBeGreaterThan(0);
        expect(Number.isFinite(d)).toBe(true);
        expect(eps).toBeGreaterThanOrEqual(0);
        expect(eps).toBeLessThan(1);
    });
});
