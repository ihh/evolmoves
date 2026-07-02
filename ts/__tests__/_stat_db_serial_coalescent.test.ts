/**
 * F3.5 tip-dating — DB/recovery gate for the heterochronous (serial) coalescent
 * (`\secref{coalescent}`).  A fixed-Ne serial coalescent on a 3-leaf tree with ONE dated tip
 * (C at age d) is sampled by the Mode-2 node-time moves (node-height + root-height slides, plus
 * the times-scaling move whose tip-date out-of-support guard is exercised).  The stationary
 * internal-age distribution must match the serial-coalescent law `∝ exp(−(N−1)logNe − S/Ne)`
 * over the valid region, where `S` is the merged-timeline sum.  We compare the sampled `(t_P,t_R)`
 * marginals to a fine 2-D grid integration of that density.  A wrong k-walk (e.g. not raising k
 * at the C sampling) would bias the ages measurably.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot, nodeTimesFromState } from '../tree-state';
import { coalescentIntervals, coalescentLogDensityFromS, constantCoalescentTermFixedNe } from '../timetree/coalescent';
import { timeTreeMovesTerm } from '../timetree/moves';
import { mersenneTwisterRNG } from '../rng';

// 3-leaf tree ((A,B)P, C)R.  A,B at 0; C dated at d; internals P (=MRCA(A,B)), R (=root).
const A = 0, B = 1, C = 2, P = 3, R = 4;
const tree: Tree = new Set<BranchKey>([makeBranchKey(A, P), makeBranchKey(B, P), makeBranchKey(P, R), makeBranchKey(C, R)]);
const D_TIP = 0.5;   // C's sampling age
const NE = 1.3;

function stateOf(tP: number, tR: number): ChainState {
    const nodeTimes = new Map<Node, number>([[A, 0], [B, 0], [C, D_TIP], [P, tP], [R, tR]]);
    const clockRates = new Map<BranchKey, number>();
    for (const bk of tree) clockRates.set(bk, 1.0);
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
        ['tree.clockRates', clockRatesStateSlot(clockRates)],
        ['tree.root', rootStateSlot(R)],
    ]);
    const history: History = {
        pairwise: new PairwiseAlignmentMap(), tree, branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
    };
    return { history, extra };
}
const agesOf = (st: ChainState): [number, number] => {
    const nt = nodeTimesFromState(st.extra)!;
    return [nt.get(P)!, nt.get(R)!];
};

/** Serial-coalescent unnormalised log-density at (t_P, t_R) (valid region only). */
function logDens(tP: number, tR: number): number {
    if (!(tP > 0) || !(tR > tP) || !(tR > D_TIP)) return -Infinity;
    const { N, S } = coalescentIntervals(tree, new Map<Node, number>([[A, 0], [B, 0], [C, D_TIP], [P, tP], [R, tR]]));
    return coalescentLogDensityFromS(S, N, NE);
}

describe('_stat_ serial coalescent tip-dating DB/recovery (\\secref{coalescent})', () => {
    it('node-time moves sample the serial-coalescent internal-age law (vs grid)', () => {
        const term = constantCoalescentTermFixedNe(NE);
        const moves = timeTreeMovesTerm({ logScaleBound: 0.6 }).operators;   // node-height, times-scaling, root-height
        const logTarget = (st: ChainState) => term.logProb(st);
        const rng = mersenneTwisterRNG(20260701);

        let st = stateOf(0.6, 1.2);
        let cur = logTarget(st);
        const ITERS = 300_000, BURN = 20_000, THIN = 10;
        const smP: number[] = [], smR: number[] = [];
        for (let it = 0; it < ITERS; it++) {
            const op = moves[it % moves.length];
            const { proposed, logHR } = op.propose(st, rng);
            const prop = logTarget(proposed);
            let u = rng(); while (u <= 0) u = rng();
            if (Math.log(u) < logHR + (prop - cur)) { st = proposed; cur = prop; }
            if (it >= BURN && it % THIN === 0) { const [tp, tr] = agesOf(st); smP.push(tp); smR.push(tr); }
        }

        // Grid reference over the valid region.
        const GN = 400, TMAX = 12;
        const grid: { tP: number; tR: number; w: number }[] = [];
        let mx = -Infinity;
        for (let i = 0; i < GN; i++) for (let j = 0; j < GN; j++) {
            const tP = (i + 0.5) * TMAX / GN, tR = (j + 0.5) * TMAX / GN;
            const ld = logDens(tP, tR);
            if (ld > mx) mx = ld;
            if (Number.isFinite(ld)) grid.push({ tP, tR, w: ld });
        }
        let Z = 0; for (const g of grid) Z += Math.exp(g.w - mx);
        const gridMeanP = grid.reduce((s, g) => s + g.tP * Math.exp(g.w - mx), 0) / Z;
        const gridMeanR = grid.reduce((s, g) => s + g.tR * Math.exp(g.w - mx), 0) / Z;

        const binTV = (samp: number[], sel: (g: typeof grid[0]) => number, lo: number, hi: number, bins: number): number => {
            const hs = new Array(bins).fill(0), hg = new Array(bins).fill(0);
            const bin = (x: number) => Math.min(bins - 1, Math.max(0, Math.floor((x - lo) / (hi - lo) * bins)));
            for (const x of samp) hs[bin(x)] += 1;
            for (const g of grid) hg[bin(sel(g))] += Math.exp(g.w - mx);
            const sS = samp.length, sG = Z;
            let tv = 0; for (let k = 0; k < bins; k++) tv += Math.abs(hs[k] / sS - hg[k] / sG);
            return 0.5 * tv;
        };
        const mean = (a: number[]) => a.reduce((s, x) => s + x, 0) / a.length;
        // eslint-disable-next-line no-console
        console.log(`serial-coalescent DB: meanP mcmc=${mean(smP).toFixed(3)} grid=${gridMeanP.toFixed(3)}; meanR mcmc=${mean(smR).toFixed(3)} grid=${gridMeanR.toFixed(3)}`);
        expect(mean(smP)).toBeCloseTo(gridMeanP, 1);
        expect(mean(smR)).toBeCloseTo(gridMeanR, 1);
        expect(binTV(smP, g => g.tP, 0, 8, 24)).toBeLessThan(0.05);
        expect(binTV(smR, g => g.tR, 0, 12, 24)).toBeLessThan(0.05);
    });
});
