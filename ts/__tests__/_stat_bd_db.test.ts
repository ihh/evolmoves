/**
 * F3 constant-rate birth-death (crBD) tree prior — detailed-balance validation of the
 * (d, ε) parameter slides (`\secref{bdpriors}`).
 *
 * The two Metropolis slides (multiplicative on net diversification `d = λ − μ`, logit on
 * turnover `ε = μ/λ`) must leave the crBD-prior posterior invariant.  With the TREE FIXED
 * (no likelihood, no data), that posterior is
 *
 *   π(d, ε | tree) ∝ exp(birthDeathLogDensity) · Exp(d; rate) · Uniform(ε; 0,1),
 *
 * a proper 2-D target.  We validate by matching the sampler's marginals against an
 * INDEPENDENT reference — self-normalised importance sampling that draws (d, ε) from the
 * priors and weights by the tree density (an exact posterior draw, no grid-resolution
 * fragility on the mildly ridge-shaped (d, ε) surface; cf. the "exact-grid-unreliable-
 * for-ridge-posteriors" note).  The accept rule mirrors the runner's exactly: the slide
 * returns only its proposal-Hastings ratio and the loop adds Δ(target logProb).
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import {
    birthDeathTerm, birthDeathLogDensity, birthDeathTreeStats,
    lambdaMuFromDiversificationTurnover,
} from '../timetree/birth-death';
import { mersenneTwisterRNG } from '../rng';

// A fixed 6-leaf reconstructed timed tree (5 internal nodes at varied ages ⇒ a density
// that meaningfully tilts BOTH d and ε away from their priors — a discriminating target).
const tree: Tree = new Set<BranchKey>([
    makeBranchKey(0, 6), makeBranchKey(1, 6),
    makeBranchKey(2, 7), makeBranchKey(3, 7),
    makeBranchKey(4, 8), makeBranchKey(5, 8),
    makeBranchKey(6, 9), makeBranchKey(7, 9),
    makeBranchKey(8, 10), makeBranchKey(9, 10),
]);
const root: Node = 10;
const nodeTimes = new Map<Node, number>([
    [0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0],
    [6, 0.3], [7, 0.5], [8, 0.4], [9, 0.8], [10, 1.2],
]);
const D_RATE = 1.0;                 // d ~ Exp(1)
const SURVIVAL = true;

function emptyHistory(): History {
    return {
        pairwise: new PairwiseAlignmentMap(), tree, branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
    };
}
function mode2State(d: number, eps: number): ChainState {
    const clockRates = new Map<BranchKey, number>();
    for (const bk of tree) clockRates.set(bk, 1.0);
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
        ['tree.clockRates', clockRatesStateSlot(clockRates)],
        ['tree.root', rootStateSlot(root)],
        ['bd.diversification', { kind: 'RealArray', value: [d] }],
        ['bd.turnover', { kind: 'RealArray', value: [eps] }],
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

describe('F3 birth-death (d, ε) slides — detailed balance (\\secref{bdpriors})', () => {
    it('the diversification + turnover slides sample the exact crBD-prior posterior', () => {
        const { N, internalAgesAsc } = birthDeathTreeStats(tree, nodeTimes);
        const term = birthDeathTerm({ diversificationPriorRate: D_RATE, conditionOnSurvival: SURVIVAL });
        const logTarget = (st: ChainState) => term.logProb(st);

        // --- Independent reference: importance-resampling from the priors ---------
        const refRng = mersenneTwisterRNG(20260701);
        const K = 400_000;
        const refD: number[] = [], refE: number[] = [], refW: number[] = [];
        for (let i = 0; i < K; i++) {
            let u = refRng(); while (u <= 0) u = refRng();
            const d = -Math.log(u) / D_RATE;          // d ~ Exp
            const eps = refRng();                      // ε ~ Uniform(0,1)
            const { lambda, mu } = lambdaMuFromDiversificationTurnover(d, eps);
            const ld = birthDeathLogDensity(internalAgesAsc, N, lambda, mu, 1, SURVIVAL);
            if (!Number.isFinite(ld)) continue;
            refD.push(d); refE.push(eps); refW.push(Math.exp(ld));   // weight = tree density
        }

        // --- The sampler: alternate the two slides with the runner's accept rule ---
        const mcRng = mersenneTwisterRNG(13579);
        const ops = term.operators;
        let st = mode2State(1.0, 0.5);
        let cur = logTarget(st);
        const ITERS = 200_000, BURN = 20_000, THIN = 5;
        const smD: number[] = [], smE: number[] = [];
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
            }
        }
        const unitW = smD.map(() => 1);

        // --- Compare marginals to the independent reference ------------------------
        // Weighted reference moments (self-normalised IS).
        let wsum = 0, dmean = 0, emean = 0;
        for (let i = 0; i < refD.length; i++) { wsum += refW[i]; dmean += refW[i] * refD[i]; emean += refW[i] * refE[i]; }
        dmean /= wsum; emean /= wsum;
        const smMean = (a: number[]) => a.reduce((s, x) => s + x, 0) / a.length;

        // Scalar means agree, and the full binned marginals agree in TV.
        expect(smMean(smD)).toBeCloseTo(dmean, 1);          // d posterior mean
        expect(smMean(smE)).toBeCloseTo(emean, 1);          // ε posterior mean
        const tvD = marginalTV(smD, unitW, refD, refW, 0, 4.0, 24);
        const tvE = marginalTV(smE, unitW, refE, refW, 0, 1.0, 20);
        expect(tvD).toBeLessThan(0.04);
        expect(tvE).toBeLessThan(0.04);
    });
});
