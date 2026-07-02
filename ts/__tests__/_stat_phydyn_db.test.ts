/**
 * P3a PhyDyn — detailed-balance validation of the (R_0, γ, origin) slides (`\secref{phydyn}`).
 *
 * N is FIXED (the weakly-identified parameter — sampled only opt-in, exactly like BDSIR's N), so
 * the free posterior on a fixed DATED tree is
 *
 *   π(R_0, γ, origin | tree) ∝ exp(phydynLogDensity) · LogNormal(R_0) · Exp(γ) · Exp(origin),
 *
 * validated against INDEPENDENT self-normalised importance sampling (correct on a ridge posterior
 * per [[exact-grid-unreliable-for-ridge-posteriors]]).  The DB surface over the constant-Ne
 * coalescent is only the deterministic (R_0,γ,origin,N)→Ne(t) SIR map; the multiplicative
 * log-space RW-MH slides are the SAME kernel already DB-proven for BDSIR / the growth coalescent
 * (Jacobian logHR = log(x′/x); the runner adds the target Δ), so DB inherits — the R1/R2 reductions
 * + the route-A/route-B cross-check (phydyn.test.ts) are the proof of the density itself.
 *
 * The origin prior is a TRUNCATED Exp(rate) on the raw origin value restricted to (rootAge, ∞) —
 * the term returns −∞ below rootAge — so the IS reference draws origin ~ Exp and rejects origin ≤
 * rootAge, matching the term's effective prior exactly.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import { phydynTerm, phydynLogDensity, phydynTreeStats } from '../timetree/phydyn';
import { mersenneTwisterRNG } from '../rng';

// dated 6-leaf tree (rootAge 1.2), the BDSIR-DB fixture shape.
const tree: Tree = new Set<BranchKey>([
    makeBranchKey(0, 6), makeBranchKey(1, 6), makeBranchKey(2, 7), makeBranchKey(3, 7),
    makeBranchKey(4, 8), makeBranchKey(5, 8), makeBranchKey(6, 9), makeBranchKey(7, 9),
    makeBranchKey(8, 10), makeBranchKey(9, 10),
]);
const root: Node = 10;
const nodeTimes = new Map<Node, number>([
    [0, 0], [1, 0], [2, 0.1], [3, 0.2], [4, 0.25], [5, 0.15], [6, 0.3], [7, 0.5], [8, 0.4], [9, 0.8], [10, 1.2],
]);
const N = 500, R0_LM = Math.log(2), R0_LS = 0.5, GAMMA_RATE = 1, ORIGIN_RATE = 1, SUB = 2000;

function emptyHistory(): History {
    return { pairwise: new PairwiseAlignmentMap(), tree, branchLength: new Map(), nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map() };
}
function mode2State(R0: number, gamma: number, origin: number): ChainState {
    const clockRates = new Map<BranchKey, number>(); for (const bk of tree) clockRates.set(bk, 1.0);
    return { history: emptyHistory(), extra: new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)], ['tree.clockRates', clockRatesStateSlot(clockRates)], ['tree.root', rootStateSlot(root)],
        ['phydyn.R0', { kind: 'RealArray', value: [R0] }], ['phydyn.gamma', { kind: 'RealArray', value: [gamma] }], ['phydyn.origin', { kind: 'RealArray', value: [origin] }]]) };
}
function marginalTV(a: number[], wa: number[], b: number[], wb: number[], lo: number, hi: number, bins: number): number {
    const ha = new Array(bins).fill(0), hb = new Array(bins).fill(0); let sa = 0, sb = 0;
    const put = (h: number[], x: number, w: number) => { if (x < lo || x >= hi) return 0; h[Math.min(bins - 1, Math.floor(((x - lo) / (hi - lo)) * bins))] += w; return w; };
    for (let i = 0; i < a.length; i++) sa += put(ha, a[i], wa[i]);
    for (let i = 0; i < b.length; i++) sb += put(hb, b[i], wb[i]);
    let tv = 0; for (let k = 0; k < bins; k++) tv += Math.abs(ha[k] / sa - hb[k] / sb); return 0.5 * tv;
}
function gauss(rng: () => number): number { const u1 = Math.max(rng(), 1e-300), u2 = rng(); return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2); }

describe('PhyDyn (R_0, γ, origin) slides — detailed balance (\\secref{phydyn})', () => {
    it('the R_0 / γ / origin slides sample the exact PhyDyn-prior posterior (N fixed)', () => {
        const { internalAgesAsc, intervals, N: nLeaves, rootAge } = phydynTreeStats(tree, nodeTimes);
        const density = (R0: number, gamma: number, origin: number) =>
            phydynLogDensity(R0, gamma, N, 1, origin, intervals, internalAgesAsc, nLeaves, SUB);
        const term = phydynTerm({ populationSize: N, r0PriorLogMean: R0_LM, r0PriorLogSd: R0_LS, gammaPriorRate: GAMMA_RATE, originPriorRate: ORIGIN_RATE, subSteps: SUB });
        const logTarget = (st: ChainState) => term.logProb(st);

        // Independent importance-sampling reference: draw from the prior, weight by exp(density).
        // origin ~ Exp(ORIGIN_RATE) truncated to (rootAge, ∞) (density = −∞ below rootAge ⇒ w=0).
        const refRng = mersenneTwisterRNG(20260702);
        const K = 400_000;
        const rR: number[] = [], rG: number[] = [], rO: number[] = [], rW: number[] = [];
        for (let i = 0; i < K; i++) {
            const R0 = Math.exp(R0_LM + R0_LS * gauss(refRng));
            let u = refRng(); while (u <= 0) u = refRng();
            const gamma = -Math.log(u) / GAMMA_RATE;
            let v = refRng(); while (v <= 0) v = refRng();
            const origin = -Math.log(v) / ORIGIN_RATE;
            const ld = density(R0, gamma, origin);
            if (!Number.isFinite(ld)) continue;
            rR.push(R0); rG.push(gamma); rO.push(origin); rW.push(Math.exp(ld));
        }

        // MCMC via the term's own slides, runner-mirroring accept: log u < logHR + (prop − cur).
        const mcRng = mersenneTwisterRNG(97531);
        const ops = term.operators;
        let st = mode2State(2, 1, rootAge + 0.5);
        let cur = logTarget(st);
        const ITERS = 300_000, BURN = 30_000, THIN = 5;
        const sR: number[] = [], sG: number[] = [], sO: number[] = [];
        for (let it = 0; it < ITERS; it++) {
            const op = ops[it % ops.length];
            const { proposed, logHR } = op.propose(st, mcRng);
            const prop = logTarget(proposed);
            let u = mcRng(); while (u <= 0) u = mcRng();
            if (Math.log(u) < logHR + (prop - cur)) { st = proposed; cur = prop; }
            if (it >= BURN && it % THIN === 0) {
                sR.push((st.extra.get('phydyn.R0')!.value as number[])[0]);
                sG.push((st.extra.get('phydyn.gamma')!.value as number[])[0]);
                sO.push((st.extra.get('phydyn.origin')!.value as number[])[0]);
            }
        }
        const unit = sR.map(() => 1);
        const wmean = (x: number[]) => { let a = 0, w = 0; for (let i = 0; i < x.length; i++) { a += rW[i] * x[i]; w += rW[i]; } return a / w; };
        const smean = (a: number[]) => a.reduce((p, x) => p + x, 0) / a.length;
        expect(smean(sR)).toBeCloseTo(wmean(rR), 1);
        expect(smean(sG)).toBeCloseTo(wmean(rG), 1);
        expect(smean(sO)).toBeCloseTo(wmean(rO), 1);
        expect(marginalTV(sR, unit, rR, rW, 0, 6, 24)).toBeLessThan(0.05);
        expect(marginalTV(sG, unit, rG, rW, 0, 5, 25)).toBeLessThan(0.05);
        expect(marginalTV(sO, unit, rO, rW, 0, 5, 25)).toBeLessThan(0.05);
    });
});
