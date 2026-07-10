/**
 * P3a(struct) structured multi-deme SIR PhyDyn (`\secref{seirphydyn}`) — correctness backbone.
 *
 * The LOAD-BEARING gates:
 *   R1  — K=1 (single deme, no migration) reduces to the shipped PhyDyn density `phydynLogDensity`
 *         to integration precision (MASCO within-deme penalty with a one-hot p == the phydyn hazard).
 *         This is ALSO an independent-scheme cross-check: the structured core uses a left-point
 *         Riemann substep integral, PhyDyn uses an exact RK4 hazard accumulator — two schemes agree.
 *   R2  — a CONSTANT per-deme Ne makes the shared core {@link structuredCoalescentLogDensity}
 *         BIT-IDENTICAL to the independent MASCO implementation `mascotLogDensity` (the constant-Ne
 *         structured coalescent) — the R2 reduction anchor + a second independent oracle.
 *   XC  — an INDEPENDENT test-local structured-coalescent walk (independent SIR RK4 for Ne_i(age),
 *         midpoint penalty quadrature) agrees with the production K=2 finite-migration density.
 *   C   — nSub / subSteps convergence; asymmetric-migration sensitivity (a transpose would differ);
 *         guards (origin ≤ root ⇒ −∞, invalid params ⇒ −∞ not NaN).
 *   + term wiring (logProb reads slots, priors, operators, sampleInitial validity, Mode-2 throw).
 */
import * as math from 'mathjs';
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot, validateTreePriorOwnership } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import { phydynLogDensity, phydynTreeStats, phydynNeAt, sirTrajectory } from '../timetree/phydyn';
import { mascotLogDensity, migrationGenerator } from '../phylogeo/mascot';
import { rootAgeLogPrior } from '../timetree/yule';
import {
    seirPhydynLogDensity, structuredCoalescentLogDensity, seirPhydynTerm, seirPhydynTermFixed,
    seirPhydynTreeStats, sirDemeTrajectories,
    SEIR_R0_SLOT, SEIR_GAMMA_SLOT, SEIR_ORIGIN_SLOT, SEIR_MIG_SLOT,
} from '../timetree/seir-phydyn';
import { seededRNG } from '../rng';

// ---------------------------------------------------------------------------
// Fixtures: a dated 4-leaf caterpillar (leaves 0,1 age 0; 2 at 0.2; 3 at 0.5; internal 0.3,0.7;
// root 1.4) — the PhyDyn tree4.  Demes assign leaves across two demes A(0)/B(1).
// ---------------------------------------------------------------------------
const tree4: Tree = new Set<BranchKey>([
    makeBranchKey(0, 4), makeBranchKey(1, 4),
    makeBranchKey(4, 5), makeBranchKey(2, 5),
    makeBranchKey(5, 6), makeBranchKey(3, 6),
]);
const root4: Node = 6;
const ntDated = new Map<Node, number>([[0, 0], [1, 0], [2, 0.2], [3, 0.5], [4, 0.3], [5, 0.7], [6, 1.4]]);

const demeAllA = new Map<Node, number>([[0, 0], [1, 0], [2, 0], [3, 0]]);          // K=1 reduction
const deme2 = new Map<Node, number>([[0, 0], [1, 1], [2, 0], [3, 1]]);              // K=2 split

function emptyHistory(demeByLeaf?: Record<number, string>): History {
    const h: History = {
        pairwise: new PairwiseAlignmentMap(), tree: tree4, branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
    };
    if (demeByLeaf) h.leafAnnotations = new Map([['phylogeography.deme', new Map(Object.entries(demeByLeaf).map(([n, d]) => [Number(n), d])) as Map<Node, unknown>]]);
    return h;
}
function mode2State(extraSlots: [string, StateSlot][] = [], demeByLeaf?: Record<number, string>): ChainState {
    const clockRates = new Map<BranchKey, number>(); for (const bk of tree4) clockRates.set(bk, 1.0);
    return { history: emptyHistory(demeByLeaf), extra: new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(ntDated)], ['tree.clockRates', clockRatesStateSlot(clockRates)], ['tree.root', rootStateSlot(root4)], ...extraSlots]) };
}

describe('SEIR-PhyDyn reductions (\\secref{seirphydyn})', () => {
    it('R1: K=1 (single deme, no migration) reduces to phydynLogDensity (integration precision + independent scheme)', () => {
        const R0 = 2.2, gamma = 1.1, N = 500, origin = 2.0, SUB = 40000;
        const { internalAgesAsc, intervals, N: nLeaves } = phydynTreeStats(tree4, ntDated);
        const ldPhydyn = phydynLogDensity(R0, gamma, N, 1, origin, intervals, internalAgesAsc, nLeaves, SUB);
        // Structured density, K=1, all leaves in deme 0, nOff=0.  High nSub so the left-point Riemann
        // substep integral matches the exact RK4 accumulator.
        const ldStruct = seirPhydynLogDensity(tree4, ntDated, demeAllA, 1, [R0], gamma, [N], 1, origin, [], SUB, 4000);
        expect(Number.isFinite(ldStruct)).toBe(true);
        expect(ldStruct).toBeCloseTo(ldPhydyn, 2);   // Riemann vs RK4-accumulator ⇒ ~1e-3 agreement
        // Convergence: refining nSub shrinks the gap toward phydyn.
        const coarse = Math.abs(seirPhydynLogDensity(tree4, ntDated, demeAllA, 1, [R0], gamma, [N], 1, origin, [], SUB, 200) - ldPhydyn);
        const fine = Math.abs(ldStruct - ldPhydyn);
        expect(fine).toBeLessThan(coarse);
    });

    it('R2: constant per-deme Ne makes the shared core BIT-IDENTICAL to mascotLogDensity (K=2, asym migration)', () => {
        const NeConst = [1.3, 0.7];
        const mig = [0.4, 0.15];   // ASYMMETRIC (a transpose would show up)
        const nSub = 64;
        const invNeAt = (k: number, _age: number) => 1 / NeConst[k];
        const ldCore = structuredCoalescentLogDensity(tree4, ntDated, deme2, 2, invNeAt, mig, undefined, nSub);
        const ldMasco = mascotLogDensity(tree4, ntDated, deme2, NeConst, mig, nSub);
        expect(ldCore).toBe(ldMasco);   // exact — same left-point / migrate-after scheme, constant invNe
    });

    it('R2 (density level): frozen-S (large N, R0=1) approaches the constant-Ne structured coalescent', () => {
        // R0=1 frozen-S ⇒ Ne_i = I0/(2 β_i) constant; large N ⇒ residual → 0 (∝ 1/N), like PhyDyn R1.
        const gamma = 1.4, origin = 1.8, mig = [0.3, 0.1], I0 = 8;
        const R0 = [1, 1];   // g=0 ⇒ constant Ne under frozen S
        const beta = R0.map((r) => r * gamma);
        const NeConst = beta.map((b) => I0 / (2 * b));
        const ldMasco = mascotLogDensity(tree4, ntDated, deme2, NeConst, mig, 64);
        let prev = Infinity;
        for (const Npop of [1e5, 1e7, 1e9]) {
            const ld = seirPhydynLogDensity(tree4, ntDated, deme2, 2, R0, gamma, [Npop, Npop], I0, origin, mig, 40000, 64);
            const r = Math.abs(ld - ldMasco);
            expect(r).toBeLessThan(prev + 1e-9); prev = r;
        }
        expect(Math.abs(seirPhydynLogDensity(tree4, ntDated, deme2, 2, R0, gamma, [1e10, 1e10], I0, origin, mig, 40000, 64) - ldMasco)).toBeLessThan(1e-2);
    });
});

describe('SEIR-PhyDyn — independent structured cross-check (XC)', () => {
    it('production K=2 density matches an independent test-local structured walk (independent SIR RK4 + midpoint penalty)', () => {
        const R0 = [2.3, 1.7], gamma = 1.2, N = [600, 400], origin = 2.0, mig = [0.35, 0.12], I0 = 1;
        // Precompute an INDEPENDENT per-deme (S,I) grid ONCE via forward RK4 (shares no code with
        // sirTrajectory), then interpolate — invNe_k(age) = 2 β_k S_k / (N_k I_k) at f=origin−age.
        const GSTEPS = 40000, gh = origin / GSTEPS;
        const grids = R0.map((r0, k) => {
            const beta = r0 * gamma, Npop = N[k];
            const Sg = new Array<number>(GSTEPS + 1), Ig = new Array<number>(GSTEPS + 1);
            let S = Npop - I0, I = I0; Sg[0] = S; Ig[0] = I;
            const dS = (s: number, i: number) => -beta * s * i / Npop, dI = (s: number, i: number) => beta * s * i / Npop - gamma * i;
            for (let n = 0; n < GSTEPS; n++) {
                const k1s = dS(S, I), k1i = dI(S, I);
                const k2s = dS(S + gh / 2 * k1s, I + gh / 2 * k1i), k2i = dI(S + gh / 2 * k1s, I + gh / 2 * k1i);
                const k3s = dS(S + gh / 2 * k2s, I + gh / 2 * k2i), k3i = dI(S + gh / 2 * k2s, I + gh / 2 * k2i);
                const k4s = dS(S + gh * k3s, I + gh * k3i), k4i = dI(S + gh * k3s, I + gh * k3i);
                S += gh / 6 * (k1s + 2 * k2s + 2 * k3s + k4s); I += gh / 6 * (k1i + 2 * k2i + 2 * k3i + k4i);
                Sg[n + 1] = S; Ig[n + 1] = I;
            }
            return { Sg, Ig };
        });
        const interp = (g: number[], f: number): number => { const x = f / gh; const kk = Math.min(GSTEPS - 1, Math.max(0, Math.floor(x))); const fr = x - kk; return g[kk] * (1 - fr) + g[kk + 1] * fr; };
        const invNeIndep = (k: number, age: number): number => {
            const f = origin - age, S = interp(grids[k].Sg, f), I = interp(grids[k].Ig, f);
            return 2 * (R0[k] * gamma) * S / (N[k] * I);   // 1/Ne_k(age)
        };
        // Independent structured walk: MIDPOINT penalty quadrature (vs the core's left-point), own event loop.
        const indepStructured = (nSub: number): number => {
            const K = 2, G = migrationGenerator(mig, K);
            const Gt = math.transpose(math.matrix(G)) as math.Matrix;
            type Ev = { node: Node; age: number; sample: boolean };
            const events: Ev[] = [
                { node: 0, age: 0, sample: true }, { node: 1, age: 0, sample: true },
                { node: 2, age: 0.2, sample: true }, { node: 3, age: 0.5, sample: true },
                { node: 4, age: 0.3, sample: false }, { node: 5, age: 0.7, sample: false }, { node: 6, age: 1.4, sample: false },
            ];
            events.sort((a, b) => (a.age - b.age) || (a.sample === b.sample ? 0 : a.sample ? -1 : 1));
            const kids: Record<number, [number, number]> = { 4: [0, 1], 5: [4, 2], 6: [5, 3] };
            const dm: Record<number, number> = { 0: 0, 1: 1, 2: 0, 3: 1 };
            const p = new Map<number, number[]>(); const extant = new Set<number>();
            let logD = 0, prevAge = events[0].age;
            for (const ev of events) {
                const w = ev.age - prevAge;
                if (w > 0 && extant.size >= 2) {
                    const dt = w / nSub, ext = [...extant];
                    const Pstep = math.expm(math.multiply(Gt, dt) as math.Matrix) as math.Matrix;
                    for (let s = 0; s < nSub; s++) {
                        const age = prevAge + (s + 0.5) * dt;   // MIDPOINT
                        let rate = 0;
                        for (let i = 0; i < ext.length; i++) for (let j = i + 1; j < ext.length; j++) {
                            const pa = p.get(ext[i])!, pb = p.get(ext[j])!;
                            for (let k = 0; k < K; k++) rate += invNeIndep(k, age) * pa[k] * pb[k];
                        }
                        logD -= rate * dt;
                        for (const n of ext) p.set(n, math.multiply(Pstep, p.get(n)!).valueOf() as number[]);
                    }
                } else if (w > 0 && extant.size === 1) {
                    const dt = w, ext = [...extant];
                    const Pstep = math.expm(math.multiply(Gt, dt) as math.Matrix) as math.Matrix;
                    for (const n of ext) p.set(n, math.multiply(Pstep, p.get(n)!).valueOf() as number[]);
                }
                if (ev.sample) { const v = [0, 0]; v[dm[ev.node]] = 1; p.set(ev.node, v); extant.add(ev.node); }
                else {
                    const [c1, c2] = kids[ev.node]; const pa = p.get(c1)!, pb = p.get(c2)!;
                    let lam = 0; const mg = [0, 0];
                    for (let k = 0; k < K; k++) { const m = invNeIndep(k, ev.age) * pa[k] * pb[k]; mg[k] = m; lam += m; }
                    logD += Math.log(lam);
                    for (let k = 0; k < K; k++) mg[k] /= lam;
                    extant.delete(c1); extant.delete(c2); p.set(ev.node, mg); extant.add(ev.node);
                }
                prevAge = ev.age;
            }
            return logD;
        };
        const ldProd = seirPhydynLogDensity(tree4, ntDated, deme2, 2, R0, gamma, N, I0, origin, mig, 40000, 4000);
        const ldIndep = indepStructured(4000);
        expect(Number.isFinite(ldProd)).toBe(true);
        expect(ldProd).toBeCloseTo(ldIndep, 2);   // two independent SIR RK4 + left-point vs midpoint ⇒ ~1e-3
    });
});

describe('SEIR-PhyDyn — sensitivity + guards (C)', () => {
    it('asymmetric migration is direction-sensitive (a transpose would change the density)', () => {
        const R0 = [2.5, 1.5], gamma = 1.1, N = [500, 500], origin = 2.0;
        const fwd = seirPhydynLogDensity(tree4, ntDated, deme2, 2, R0, gamma, N, 1, origin, [1.5, 0.02], 8000, 32);
        const rev = seirPhydynLogDensity(tree4, ntDated, deme2, 2, R0, gamma, N, 1, origin, [0.02, 1.5], 8000, 32);
        expect(Number.isFinite(fwd)).toBe(true);
        expect(Number.isFinite(rev)).toBe(true);
        expect(Math.abs(fwd - rev)).toBeGreaterThan(1e-6);
    });

    it('origin ≤ rootAge ⇒ −∞; invalid params ⇒ −∞ (never NaN)', () => {
        expect(seirPhydynLogDensity(tree4, ntDated, deme2, 2, [2, 2], 1, [500, 500], 1, 1.4, [0.1, 0.1], 4000, 16)).toBe(-Infinity);
        for (const [R0a, g, Na] of [[-1, 1, 500], [2, -1, 500], [2, 1, -5], [NaN, 1, 500]] as const) {
            const ld = seirPhydynLogDensity(tree4, ntDated, deme2, 2, [R0a, 2], g, [Na, 500], 1, 2.0, [0.1, 0.1], 400, 16);
            expect(Number.isNaN(ld)).toBe(false);
            expect(ld).toBe(-Infinity);
        }
    });

    it('sirDemeTrajectories returns null when any deme is invalid', () => {
        expect(sirDemeTrajectories([2, 2], 1, [500, 1], 1, 2.0, 200)).toBeNull();   // deme 1: N−I0=0 ⇒ sirTrajectory null
    });
});

describe('SEIR-PhyDyn term (\\secref{seirphydyn})', () => {
    const demeByLeaf = { 0: 'A', 1: 'B', 2: 'A', 3: 'B' };
    it('term logProb = structured density + R0 LogNormal + γ Exp + origin Exp + migration Exp (N fixed)', () => {
        const term = seirPhydynTerm({ demes: ['A', 'B'], populationSize: [500, 500], r0PriorLogMean: Math.log(2), r0PriorLogSd: 0.5, gammaPriorRate: 1, originPriorRate: 1, migPriorRate: 1, subSteps: 8000, nSub: 32 });
        const R0 = [2.2, 1.6], gamma = 1.1, origin = 2.0, mig = [0.3, 0.1];
        const st = mode2State([
            [SEIR_R0_SLOT, { kind: 'RealArray', value: R0 }],
            [SEIR_GAMMA_SLOT, { kind: 'RealArray', value: [gamma] }],
            [SEIR_ORIGIN_SLOT, { kind: 'RealArray', value: [origin] }],
            [SEIR_MIG_SLOT, { kind: 'RealArray', value: mig }],
        ], demeByLeaf);
        const density = seirPhydynLogDensity(tree4, ntDated, deme2, 2, R0, gamma, [500, 500], 1, origin, mig, 8000, 32);
        const lnR0 = (x: number) => -Math.log(x) - Math.log(0.5) - 0.5 * Math.log(2 * Math.PI) - ((Math.log(x) - Math.log(2)) ** 2) / (2 * 0.25);
        const migPrior = mig.reduce((a, m) => a + (Math.log(1) - 1 * m), 0);
        const expected = density + lnR0(R0[0]) + lnR0(R0[1]) + (Math.log(1) - gamma) + rootAgeLogPrior(origin, 1) + migPrior;
        expect(term.logProb(st)).toBeCloseTo(expected, 8);
        expect(term.ownsTreePrior).toBe(true);
        expect(term.operators.map(o => o.name).sort()).toEqual(['seirphydyn.R0Slide', 'seirphydyn.gammaSlide', 'seirphydyn.migSlide', 'seirphydyn.originSlide']);
        expect(() => validateTreePriorOwnership([term])).not.toThrow();
    });

    it('total N ≤ #sampled-tips ⇒ −∞', () => {
        const term = seirPhydynTerm({ demes: ['A', 'B'], populationSize: [2, 1] });   // total 3 < 4 leaves
        const st = mode2State([
            [SEIR_R0_SLOT, { kind: 'RealArray', value: [2, 2] }],
            [SEIR_GAMMA_SLOT, { kind: 'RealArray', value: [1] }],
            [SEIR_ORIGIN_SLOT, { kind: 'RealArray', value: [2] }],
            [SEIR_MIG_SLOT, { kind: 'RealArray', value: [0.1, 0.1] }],
        ], demeByLeaf);
        expect(term.logProb(st)).toBe(-Infinity);
    });

    it('sampleInitial seeds a VALID (finite-logProb) state; throws without Mode-2', () => {
        const term = seirPhydynTerm({ demes: ['A', 'B'], populationSize: [500, 500] });
        for (const seed of [1, 3, 7, 42]) {
            const init = term.sampleInitial!(seededRNG(seed), mode2State([], demeByLeaf));
            expect((init.get(SEIR_R0_SLOT)!.value as number[]).length).toBe(2);
            expect((init.get(SEIR_R0_SLOT)!.value as number[]).every(x => x > 0)).toBe(true);
            expect((init.get(SEIR_ORIGIN_SLOT)!.value as number[])[0]).toBeGreaterThan(0);
            expect(Number.isFinite(term.logProb(mode2State([...init], demeByLeaf)))).toBe(true);
        }
        const noTimes: ChainState = { history: emptyHistory(demeByLeaf), extra: new Map([
            [SEIR_R0_SLOT, { kind: 'RealArray', value: [2, 2] }], [SEIR_GAMMA_SLOT, { kind: 'RealArray', value: [1] }], [SEIR_ORIGIN_SLOT, { kind: 'RealArray', value: [2] }], [SEIR_MIG_SLOT, { kind: 'RealArray', value: [0.1, 0.1] }]]) };
        expect(() => term.logProb(noTimes)).toThrow(/Mode 2/);
    });

    it('sampleN adds the N slot + slide; default keeps N fixed', () => {
        const fixed = seirPhydynTerm({ demes: ['A', 'B'], populationSize: [1000, 1000] });
        expect(fixed.stateSchema.map(s => s.slotName)).not.toContain('seirphydyn.N');
        const sampled = seirPhydynTerm({ demes: ['A', 'B'], populationSize: [1000, 1000], sampleN: true });
        expect(sampled.stateSchema.map(s => s.slotName)).toContain('seirphydyn.N');
        expect(sampled.operators.map(o => o.name)).toContain('seirphydyn.NSlide');
    });

    it('fixed term reduces cleanly: logProb = density + origin prior', () => {
        const R0 = [2, 1.5], gamma = 1.2, N = [800, 600], origin = 2.0, mig = [0.2, 0.1];
        const term = seirPhydynTermFixed(['A', 'B'], R0, gamma, N, origin, mig, { originPriorRate: 1, subSteps: 8000, nSub: 32 });
        const st = mode2State([], demeByLeaf);
        const expected = seirPhydynLogDensity(tree4, ntDated, deme2, 2, R0, gamma, N, 1, origin, mig, 8000, 32) + rootAgeLogPrior(origin, 1);
        expect(term.logProb(st)).toBeCloseTo(expected, 9);
    });

    it('seirPhydynTreeStats reports leaves, rootAge, per-deme counts', () => {
        const { nLeaves, rootAge, demeLeafCount } = seirPhydynTreeStats(tree4, ntDated, deme2, 2);
        expect(nLeaves).toBe(4);
        expect(rootAge).toBeCloseTo(1.4, 12);
        expect(demeLeafCount).toEqual([2, 2]);
    });
});
