/**
 * P3b EpiInf — the exact stochastic-epidemic tree likelihood (`\secref{epiinf}`), v1 linear-BD
 * limit.  Two gates here (the DB gate is `_stat_db_epiinf`):
 *
 *   (1) REDUCTION ANCHOR — the EpiInf density (assembled from the master-equation ODE integration)
 *       equals its shipped sibling in the linear-BD limit: `bdskyLogDensity` at L=1 (the constant-
 *       rate skyline, ρ=0 serial) AND `fbdLogDensity` (ρ=1), to integration accuracy.
 *   (2) INDEPENDENT CROSS-CHECK — the ODE integrator is checked a SECOND way: a fine forward-Euler
 *       integration of the SAME E-ODE agrees with the RK4 `integrateEpiinfEQ`; the RK4 E/logQ match
 *       the FBD closed form (`fbdE`/`fbdLogQ`); and the RK4 shows order-4 convergence.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import {
    epiinfLogDensity, epiinfTerm, epiinfTermFixed, integrateEpiinfEQ, lambdaMuPsiFromReDeltaS,
} from '../timetree/epiinf';
import { bdskyLogDensity, bdskyTreeStats } from '../timetree/bdsky';
import { fbdLogDensity, fbdE, fbdLogQ } from '../timetree/fbd';
import { seededRNG } from '../rng';

// Dated 6-leaf tree (rootAge 1.2) — the BDSIR/PhyDyn DB fixture shape.
const tree: Tree = new Set<BranchKey>([
    makeBranchKey(0, 6), makeBranchKey(1, 6), makeBranchKey(2, 7), makeBranchKey(3, 7),
    makeBranchKey(4, 8), makeBranchKey(5, 8), makeBranchKey(6, 9), makeBranchKey(7, 9),
    makeBranchKey(8, 10), makeBranchKey(9, 10),
]);
const root: Node = 10;
const nodeTimes = new Map<Node, number>([
    [0, 0], [1, 0], [2, 0.1], [3, 0.2], [4, 0.25], [5, 0.15], [6, 0.3], [7, 0.5], [8, 0.4], [9, 0.8], [10, 1.2],
]);

function emptyHistory(): History {
    return { pairwise: new PairwiseAlignmentMap(), tree, branchLength: new Map(), nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map() };
}
function mode2State(Re: number, delta: number, s: number): ChainState {
    const clockRates = new Map<BranchKey, number>(); for (const bk of tree) clockRates.set(bk, 1.0);
    return { history: emptyHistory(), extra: new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)], ['tree.clockRates', clockRatesStateSlot(clockRates)], ['tree.root', rootStateSlot(root)],
        ['epiinf.Re', { kind: 'RealArray', value: [Re] }], ['epiinf.delta', { kind: 'RealArray', value: [delta] }], ['epiinf.s', { kind: 'RealArray', value: [s] }]]) };
}

describe('EpiInf ODE integrator (\\secref{epiinf})', () => {
    it('the RK4-integrated E, logQ match the FBD closed form fbdE/fbdLogQ', () => {
        const Re = 1.7, delta = 1.3, s = 0.4, rho = 0.5;
        const { lambda, mu, psi } = lambdaMuPsiFromReDeltaS(Re, delta, s);
        const ages = [0.05, 0.2, 0.5, 0.8, 1.2, 2.0];
        const eq = integrateEpiinfEQ(lambda, mu, psi, rho, ages, 200)!;
        expect(eq).not.toBeNull();
        for (let i = 0; i < ages.length; i++) {
            expect(eq.E[i]).toBeCloseTo(fbdE(ages[i], lambda, mu, psi, rho), 8);
            expect(eq.logQ[i]).toBeCloseTo(fbdLogQ(ages[i], lambda, mu, psi, rho), 7);
        }
    });

    it('INDEPENDENT cross-check: a fine forward-Euler integration of the SAME E-ODE agrees with RK4', () => {
        const Re = 2.1, delta = 0.9, s = 0.3, rho = 0.0;
        const { lambda, mu, psi } = lambdaMuPsiFromReDeltaS(Re, delta, s);
        const tot = lambda + mu + psi;
        // Forward-Euler reference (shares NO code with integrateEpiinfEQ's RK4): dE/dτ = μ−tot·E+λE².
        const eulerE = (tau: number, steps: number): number => {
            let E = 1 - rho; const h = tau / steps;
            for (let k = 0; k < steps; k++) E += h * (mu - tot * E + lambda * E * E);
            return E;
        };
        for (const tau of [0.3, 0.7, 1.2]) {
            const rk4 = integrateEpiinfEQ(lambda, mu, psi, rho, [tau], 200)!;
            expect(rk4.E[0]).toBeCloseTo(eulerE(tau, 200000), 5);
        }
    });

    it('the RK4 shows 4th-order convergence in the E value (error ~16× smaller per halving of h)', () => {
        const Re = 1.5, delta = 1.1, s = 0.35, rho = 0.4;
        const { lambda, mu, psi } = lambdaMuPsiFromReDeltaS(Re, delta, s);
        const tau = 1.2;
        const exact = fbdE(tau, lambda, mu, psi, rho);
        const eCoarse = integrateEpiinfEQ(lambda, mu, psi, rho, [tau], 8)!.E[0];
        const eFine = integrateEpiinfEQ(lambda, mu, psi, rho, [tau], 16)!.E[0];
        const errCoarse = Math.abs(eCoarse - exact), errFine = Math.abs(eFine - exact);
        // Order-4: halving h shrinks the error by ~2^4 = 16 (allow a generous band).
        expect(errFine).toBeLessThan(errCoarse / 8);
    });

    it('an invalid trajectory (blow-up / non-finite) returns null', () => {
        // λ huge with negative required-age ordering would trip guards; here force a bad age list.
        expect(integrateEpiinfEQ(1, 1, 1, 0.5, [0.5, 0.2])).toBeNull();  // not ascending
    });
});

describe('EpiInf density — reduction to shipped siblings (\\secref{epiinf})', () => {
    const { serialTipAges, internalAgesAsc, nExtant } = bdskyTreeStats(tree, nodeTimes, 0);

    it('REDUCTION ANCHOR: equals bdskyLogDensity at L=1 (constant-rate skyline, ρ=0 serial)', () => {
        for (const [Re, delta, s] of [[1.7, 1.3, 0.4], [3.0, 0.6, 0.2], [0.8, 2.0, 0.7]]) {
            const { lambda, mu, psi } = lambdaMuPsiFromReDeltaS(Re, delta, s);
            const epi = epiinfLogDensity(Re, delta, s, 0, internalAgesAsc, serialTipAges, nExtant, true, 300);
            const bdsky = bdskyLogDensity([], [lambda], [mu], [psi], 0, internalAgesAsc, serialTipAges, nExtant, true);
            expect(Number.isFinite(epi)).toBe(true);
            expect(epi).toBeCloseTo(bdsky, 6);   // integration accuracy
        }
    });

    it('REDUCTION ANCHOR: equals fbdLogDensity (ρ=1, mixed extant+serial tips)', () => {
        // Make the two age-0 tips EXTANT (ρ-sampled) by using ρ=1.
        const stats = bdskyTreeStats(tree, nodeTimes, 1);
        const Re = 1.6, delta = 1.2, s = 0.35;
        const { lambda, mu, psi } = lambdaMuPsiFromReDeltaS(Re, delta, s);
        const epi = epiinfLogDensity(Re, delta, s, 1, stats.internalAgesAsc, stats.serialTipAges, stats.nExtant, true, 300);
        const fbd = fbdLogDensity(stats.internalAgesAsc, stats.serialTipAges, stats.nExtant, lambda, mu, psi, 1, true);
        expect(Number.isFinite(epi)).toBe(true);
        expect(epi).toBeCloseTo(fbd, 6);
    });

    it('rejects out-of-support parameters with −∞', () => {
        expect(epiinfLogDensity(-1, 1, 0.5, 0, internalAgesAsc, serialTipAges, nExtant, true)).toBe(-Infinity);
        expect(epiinfLogDensity(2, 1, 0, 0, internalAgesAsc, serialTipAges, nExtant, true)).toBe(-Infinity);   // s=0
        expect(epiinfLogDensity(2, 1, 1, 0, internalAgesAsc, serialTipAges, nExtant, true)).toBe(-Infinity);   // s=1
        expect(epiinfLogDensity(2, -1, 0.5, 0, internalAgesAsc, serialTipAges, nExtant, true)).toBe(-Infinity);
    });
});

describe('EpiInf term wiring (\\secref{epiinf})', () => {
    it('epiinfTermFixed logProb is finite on a valid Mode-2 dated state', () => {
        const term = epiinfTermFixed(1.7, 1.3, 0.4, { samplingFraction: 0, subSteps: 200 });
        expect(Number.isFinite(term.logProb(mode2State(1.7, 1.3, 0.4)))).toBe(true);
    });

    it('epiinfTerm: logProb finite, the three slides own their slots and propose valid states', () => {
        const term = epiinfTerm({ samplingFraction: 0, subSteps: 200 });
        expect(term.ownsTreePrior).toBe(true);
        expect(term.operators.map(o => o.name).sort()).toEqual(['epiinf.ReSlide', 'epiinf.deltaSlide', 'epiinf.sSlide'].sort());
        const st = mode2State(2, 1, 0.5);
        expect(Number.isFinite(term.logProb(st))).toBe(true);
        const rng = seededRNG(42);
        for (const op of term.operators) {
            const { proposed, logHR } = op.propose(st, rng);
            expect(Number.isFinite(logHR)).toBe(true);
            expect(Number.isFinite(term.logProb(proposed))).toBe(true);
        }
    });

    it('sampleInitial seeds the three scalar slots in-support', () => {
        const term = epiinfTerm();
        const slots = term.sampleInitial!(seededRNG(7), mode2State(2, 1, 0.5));
        const Re = (slots.get('epiinf.Re')!.value as number[])[0];
        const delta = (slots.get('epiinf.delta')!.value as number[])[0];
        const s = (slots.get('epiinf.s')!.value as number[])[0];
        expect(Re).toBeGreaterThan(0);
        expect(delta).toBeGreaterThan(0);
        expect(s).toBeGreaterThan(0); expect(s).toBeLessThan(1);
    });
});
