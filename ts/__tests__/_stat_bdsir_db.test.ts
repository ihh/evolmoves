/**
 * P1a birth-death SIR — detailed-balance validation of the (R_0, δ, s) slides
 * (`\secref{bdsir}`).  N is FIXED (the weakly-identified parameter — sampled only opt-in), so
 * the free posterior on a fixed dated tree is
 *
 *   π(R_0, δ, s | tree) ∝ exp(bdsirLogDensity) · LogNormal(R_0) · Exp(δ) · Uniform(s),
 *
 * validated against independent importance sampling.  The new DB surface over BDSKY is only
 * the deterministic (R_0,δ,s,N)→λ SIR map; the density itself is the validated BDSKY one.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import { bdsirTerm, bdsirLogDensity } from '../timetree/bdsir';
import { bdskyTreeStats, equidistantChangeTimes } from '../timetree/bdsky';
import { mersenneTwisterRNG } from '../rng';

const tree: Tree = new Set<BranchKey>([
    makeBranchKey(0, 6), makeBranchKey(1, 6), makeBranchKey(2, 7), makeBranchKey(3, 7),
    makeBranchKey(4, 8), makeBranchKey(5, 8), makeBranchKey(6, 9), makeBranchKey(7, 9),
    makeBranchKey(8, 10), makeBranchKey(9, 10),
]);
const root: Node = 10;
const nodeTimes = new Map<Node, number>([
    [0, 0], [1, 0], [2, 0.1], [3, 0.2], [4, 0.25], [5, 0.15], [6, 0.3], [7, 0.5], [8, 0.4], [9, 0.8], [10, 1.2],
]);
const L = 3, RHO = 0, COND = true, N = 500, R0_LM = Math.log(2), R0_LS = 0.5, DELTA_RATE = 1, SUB = 200;

function emptyHistory(): History {
    return { pairwise: new PairwiseAlignmentMap(), tree, branchLength: new Map(), nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map() };
}
function mode2State(R0: number, delta: number, s: number): ChainState {
    const clockRates = new Map<BranchKey, number>(); for (const bk of tree) clockRates.set(bk, 1.0);
    return { history: emptyHistory(), extra: new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)], ['tree.clockRates', clockRatesStateSlot(clockRates)], ['tree.root', rootStateSlot(root)],
        ['bdsir.R0', { kind: 'RealArray', value: [R0] }], ['bdsir.delta', { kind: 'RealArray', value: [delta] }], ['bdsir.s', { kind: 'RealArray', value: [s] }]]) };
}
function marginalTV(a: number[], wa: number[], b: number[], wb: number[], lo: number, hi: number, bins: number): number {
    const ha = new Array(bins).fill(0), hb = new Array(bins).fill(0); let sa = 0, sb = 0;
    const put = (h: number[], x: number, w: number) => { if (x < lo || x >= hi) return 0; h[Math.min(bins - 1, Math.floor(((x - lo) / (hi - lo)) * bins))] += w; return w; };
    for (let i = 0; i < a.length; i++) sa += put(ha, a[i], wa[i]);
    for (let i = 0; i < b.length; i++) sb += put(hb, b[i], wb[i]);
    let tv = 0; for (let k = 0; k < bins; k++) tv += Math.abs(ha[k] / sa - hb[k] / sb); return 0.5 * tv;
}
function gauss(rng: () => number): number { const u1 = Math.max(rng(), 1e-300), u2 = rng(); return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2); }

describe('BDSIR (R_0, δ, s) slides — detailed balance (\\secref{bdsir})', () => {
    it('the R_0 / δ / s slides sample the exact BDSIR-prior posterior (N fixed)', () => {
        const { serialTipAges, internalAgesAsc, rootAge, nExtant } = bdskyTreeStats(tree, nodeTimes, RHO);
        const ct = equidistantChangeTimes(rootAge, L);
        const density = (R0: number, delta: number, s: number) =>
            bdsirLogDensity(R0, delta, s, N, 1, ct, internalAgesAsc, serialTipAges, nExtant, RHO, COND, SUB);
        const term = bdsirTerm({ intervals: L, samplingFraction: RHO, populationSize: N, r0PriorLogMean: R0_LM, r0PriorLogSd: R0_LS, deltaPriorRate: DELTA_RATE, conditionOnSampling: COND, subSteps: SUB });
        const logTarget = (st: ChainState) => term.logProb(st);

        const refRng = mersenneTwisterRNG(20260701);
        const K = 300_000;
        const rR: number[] = [], rD: number[] = [], rS: number[] = [], rW: number[] = [];
        for (let i = 0; i < K; i++) {
            const R0 = Math.exp(R0_LM + R0_LS * gauss(refRng));
            let u = refRng(); while (u <= 0) u = refRng();
            const delta = -Math.log(u) / DELTA_RATE;
            const s = refRng();
            const ld = density(R0, delta, s);
            if (!Number.isFinite(ld)) continue;
            rR.push(R0); rD.push(delta); rS.push(s); rW.push(Math.exp(ld));
        }

        const mcRng = mersenneTwisterRNG(97531);
        const ops = term.operators;
        let st = mode2State(2, 1, 0.5);
        let cur = logTarget(st);
        const ITERS = 240_000, BURN = 24_000, THIN = 5;
        const sR: number[] = [], sD: number[] = [], sS: number[] = [];
        for (let it = 0; it < ITERS; it++) {
            const op = ops[it % ops.length];
            const { proposed, logHR } = op.propose(st, mcRng);
            const prop = logTarget(proposed);
            let u = mcRng(); while (u <= 0) u = mcRng();
            if (Math.log(u) < logHR + (prop - cur)) { st = proposed; cur = prop; }
            if (it >= BURN && it % THIN === 0) {
                sR.push((st.extra.get('bdsir.R0')!.value as number[])[0]);
                sD.push((st.extra.get('bdsir.delta')!.value as number[])[0]);
                sS.push((st.extra.get('bdsir.s')!.value as number[])[0]);
            }
        }
        const unit = sR.map(() => 1);
        const wmean = (x: number[]) => { let a = 0, w = 0; for (let i = 0; i < x.length; i++) { a += rW[i] * x[i]; w += rW[i]; } return a / w; };
        const smean = (a: number[]) => a.reduce((p, x) => p + x, 0) / a.length;
        expect(smean(sR)).toBeCloseTo(wmean(rR), 1);
        expect(smean(sD)).toBeCloseTo(wmean(rD), 1);
        expect(smean(sS)).toBeCloseTo(wmean(rS), 1);
        expect(marginalTV(sR, unit, rR, rW, 0, 6, 24)).toBeLessThan(0.05);
        expect(marginalTV(sD, unit, rD, rW, 0, 5, 25)).toBeLessThan(0.05);
        expect(marginalTV(sS, unit, rS, rW, 0, 1, 20)).toBeLessThan(0.05);
    });
});
