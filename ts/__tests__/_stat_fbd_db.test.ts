/**
 * F3 fossilised birth-death (serially-sampled) — detailed-balance validation of the
 * (d, ε, ψ) parameter slides (`\secref{fbd}`).
 *
 * The three Metropolis slides (multiplicative on net diversification `d = λ − μ`, logit on
 * turnover `ε = μ/λ`, multiplicative on the serial sampling rate `ψ`) must leave the
 * FBD-prior posterior invariant.  With the DATED TREE FIXED (no likelihood, no data), that
 * posterior is
 *
 *   π(d, ε, ψ | tree) ∝ exp(fbdLogDensity) · Exp(d) · Uniform(ε) · Exp(ψ),
 *
 * a proper 3-D target that meaningfully depends on ψ because the tree carries serial
 * (dated) tips.  We validate the three marginals against an INDEPENDENT reference —
 * self-normalised importance sampling that draws (d, ε, ψ) from the priors and weights by
 * the tree density (an exact posterior draw; no grid-resolution fragility on the ridge-
 * shaped surface, cf. the "exact-grid-unreliable-for-ridge-posteriors" note).  The accept
 * rule mirrors the runner's exactly.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import { fbdTerm, fbdLogDensity, fbdTreeStats } from '../timetree/fbd';
import { lambdaMuFromDiversificationTurnover } from '../timetree/birth-death';
import { mersenneTwisterRNG } from '../rng';

// A fixed 6-leaf DATED reconstructed timed tree: leaves 0,1 extant (age 0); leaves
// 2,3,4,5 serially sampled at ages 0.1,0.2,0.25,0.15; internal nodes 6..10.
const tree: Tree = new Set<BranchKey>([
    makeBranchKey(0, 6), makeBranchKey(1, 6),
    makeBranchKey(2, 7), makeBranchKey(3, 7),
    makeBranchKey(4, 8), makeBranchKey(5, 8),
    makeBranchKey(6, 9), makeBranchKey(7, 9),
    makeBranchKey(8, 10), makeBranchKey(9, 10),
]);
const root: Node = 10;
const nodeTimes = new Map<Node, number>([
    [0, 0], [1, 0], [2, 0.1], [3, 0.2], [4, 0.25], [5, 0.15],
    [6, 0.3], [7, 0.5], [8, 0.4], [9, 0.8], [10, 1.2],
]);
const D_RATE = 1.0, PSI_RATE = 1.0, RHO = 1.0, COND = true;

function emptyHistory(): History {
    return {
        pairwise: new PairwiseAlignmentMap(), tree, branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
    };
}
function mode2State(d: number, eps: number, psi: number): ChainState {
    const clockRates = new Map<BranchKey, number>();
    for (const bk of tree) clockRates.set(bk, 1.0);
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
        ['tree.clockRates', clockRatesStateSlot(clockRates)],
        ['tree.root', rootStateSlot(root)],
        ['bd.diversification', { kind: 'RealArray', value: [d] }],
        ['bd.turnover', { kind: 'RealArray', value: [eps] }],
        ['fbd.serialRate', { kind: 'RealArray', value: [psi] }],
    ]);
    return { history: emptyHistory(), extra };
}

/** Binned total-variation distance between two weighted samples over a common range. */
function marginalTV(
    a: number[], wa: number[], b: number[], wb: number[], lo: number, hi: number, bins: number,
): number {
    const ha = new Array(bins).fill(0), hb = new Array(bins).fill(0);
    let sa = 0, sb = 0;
    const put = (h: number[], x: number, w: number) => {
        if (x < lo || x >= hi) return 0;
        h[Math.min(bins - 1, Math.floor(((x - lo) / (hi - lo)) * bins))] += w;
        return w;
    };
    for (let i = 0; i < a.length; i++) sa += put(ha, a[i], wa[i]);
    for (let i = 0; i < b.length; i++) sb += put(hb, b[i], wb[i]);
    let tv = 0;
    for (let k = 0; k < bins; k++) tv += Math.abs(ha[k] / sa - hb[k] / sb);
    return 0.5 * tv;
}

describe('F3 FBD (d, ε, ψ) slides — detailed balance (\\secref{fbd})', () => {
    it('the diversification + turnover + serial-rate slides sample the exact FBD-prior posterior', () => {
        const { nExtant, serialTipAges, internalAgesAsc } = fbdTreeStats(tree, nodeTimes);
        const term = fbdTerm({ diversificationPriorRate: D_RATE, serialRatePriorRate: PSI_RATE, samplingFraction: RHO, conditionOnSampling: COND });
        const logTarget = (st: ChainState) => term.logProb(st);

        // --- Independent reference: importance-resampling from the priors ---------
        const refRng = mersenneTwisterRNG(20260701);
        const K = 600_000;
        const refD: number[] = [], refE: number[] = [], refP: number[] = [], refW: number[] = [];
        for (let i = 0; i < K; i++) {
            let u = refRng(); while (u <= 0) u = refRng();
            const d = -Math.log(u) / D_RATE;                 // d ~ Exp
            const eps = refRng();                             // ε ~ Uniform(0,1)
            let up = refRng(); while (up <= 0) up = refRng();
            const psi = -Math.log(up) / PSI_RATE;             // ψ ~ Exp
            const { lambda, mu } = lambdaMuFromDiversificationTurnover(d, eps);
            const ld = fbdLogDensity(internalAgesAsc, serialTipAges, nExtant, lambda, mu, psi, RHO, COND);
            if (!Number.isFinite(ld)) continue;
            refD.push(d); refE.push(eps); refP.push(psi); refW.push(Math.exp(ld));
        }

        // --- The sampler: cycle the three slides with the runner's accept rule -----
        const mcRng = mersenneTwisterRNG(13579);
        const ops = term.operators;
        let st = mode2State(1.0, 0.5, 0.5);
        let cur = logTarget(st);
        const ITERS = 300_000, BURN = 30_000, THIN = 5;
        const smD: number[] = [], smE: number[] = [], smP: number[] = [];
        for (let it = 0; it < ITERS; it++) {
            const op = ops[it % ops.length];
            const { proposed, logHR } = op.propose(st, mcRng);
            const prop = logTarget(proposed);
            const logAcc = logHR + (prop - cur);
            let u = mcRng(); while (u <= 0) u = mcRng();
            if (Math.log(u) < logAcc) { st = proposed; cur = prop; }
            if (it >= BURN && it % THIN === 0) {
                smD.push((st.extra.get('bd.diversification')!.value as number[])[0]);
                smE.push((st.extra.get('bd.turnover')!.value as number[])[0]);
                smP.push((st.extra.get('fbd.serialRate')!.value as number[])[0]);
            }
        }
        const unitW = smD.map(() => 1);

        // Weighted reference means (self-normalised IS).
        let wsum = 0, dmean = 0, emean = 0, pmean = 0;
        for (let i = 0; i < refD.length; i++) { wsum += refW[i]; dmean += refW[i] * refD[i]; emean += refW[i] * refE[i]; pmean += refW[i] * refP[i]; }
        dmean /= wsum; emean /= wsum; pmean /= wsum;
        const smMean = (a: number[]) => a.reduce((s, x) => s + x, 0) / a.length;

        expect(smMean(smD)).toBeCloseTo(dmean, 1);   // d posterior mean
        expect(smMean(smE)).toBeCloseTo(emean, 1);   // ε posterior mean
        expect(smMean(smP)).toBeCloseTo(pmean, 1);   // ψ posterior mean
        expect(marginalTV(smD, unitW, refD, refW, 0, 4.0, 24)).toBeLessThan(0.05);
        expect(marginalTV(smE, unitW, refE, refW, 0, 1.0, 20)).toBeLessThan(0.05);
        expect(marginalTV(smP, unitW, refP, refW, 0, 5.0, 25)).toBeLessThan(0.05);
    });
});
