/**
 * F3.5 sampled tip-date uncertainty — DB/recovery gate (proposed spec:
 * `doc/proposals/tip-date-uncertainty-latex-amendment.md`; `\secref{coalescent}` tip-date
 * uncertainty).  A fixed-Ne serial coalescent on a 2-leaf tree (A at 0, B UNCERTAIN under a
 * uniform leaf-age prior) is sampled by the bounded tip-date slide (moving t_B) together with
 * the root-height slide + times-scaling (moving t_R).  The stationary joint of (t_B, t_R) must
 * match the target
 *     π(t_B, t_R) ∝ exp(−(N−1)logNe − S/Ne) · 1[lo ≤ t_B ≤ hi] · 1[t_R > t_B],
 * where `S` is the merged-timeline sum and the uniform factor is the leaf-age prior — i.e. the
 * SAME `_stat_db_serial_coalescent` methodology, but now with the LEAF age as a sampled
 * coordinate.  A wrong H-R (e.g. omitting the tree-prior recompute, or a non-symmetric
 * proposal) would bias the (t_B, t_R) marginals measurably vs the 2-D grid.
 *
 * SMOKE (committed) iters keep the suite fast; the parent runs the full count (env
 * `TIP_DATE_DB_ITERS`).
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot, nodeTimesFromState } from '../tree-state';
import { coalescentIntervals, coalescentLogDensityFromS, constantCoalescentTermFixedNe } from '../timetree/coalescent';
import { tipDatePriorTerm, tipDateSlideOp, TipDateSpec } from '../timetree/tip-dates';
import { rootHeightSlideOp, timesScalingOp } from '../timetree/moves';
import { mersenneTwisterRNG } from '../rng';

// 2-leaf tree (A, B)R.  A at 0 (fixed); B the uncertain tip; R = root (coalescence).
const A = 0, B = 1, R = 2;
const tree: Tree = new Set<BranchKey>([makeBranchKey(A, R), makeBranchKey(B, R)]);
const NE = 1.3;
const LO = 0.2, HI = 1.0;                                   // B's uniform age prior support
const uniformFam = { kind: 'uniform' as const, lo: LO, hi: HI };
const specs: TipDateSpec[] = [{ node: B, name: 'B', family: uniformFam }];

function stateOf(tB: number, tR: number): ChainState {
    const nodeTimes = new Map<Node, number>([[A, 0], [B, tB], [R, tR]]);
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
    return [nt.get(B)!, nt.get(R)!];
};

/** Target unnormalised log-density at (t_B, t_R) over the valid region. */
function logDens(tB: number, tR: number): number {
    if (!(tB >= LO) || !(tB <= HI) || !(tR > tB) || !(tR > 0)) return -Infinity;
    const { N, S } = coalescentIntervals(tree, new Map<Node, number>([[A, 0], [B, tB], [R, tR]]));
    // coalescent density + uniform leaf-age prior (the −log(HI−LO) constant drops out of any ratio).
    return coalescentLogDensityFromS(S, N, NE) - Math.log(HI - LO);
}

describe('_stat_ tip-date uncertainty DB/recovery (\\secref{coalescent})', () => {
    it('the tip-date slide samples the correct leaf-age posterior (vs 2-D grid)', () => {
        const coal = constantCoalescentTermFixedNe(NE);
        const tipPrior = tipDatePriorTerm({ specs, windowScale: 0.8 });
        const slide = tipDateSlideOp(specs, { windowScale: 0.8 });
        const moves = [slide, rootHeightSlideOp({ logScaleBound: 0.6 }), timesScalingOp({ logScaleBound: 0.6 })];
        const logTarget = (st: ChainState) => coal.logProb(st) + tipPrior.logProb(st);
        const rng = mersenneTwisterRNG(20260710);

        let st = stateOf(0.5, 1.1);
        let cur = logTarget(st);
        const ITERS = process.env.TIP_DATE_DB_ITERS ? parseInt(process.env.TIP_DATE_DB_ITERS, 10) : 300_000;
        const BURN = Math.floor(ITERS * 0.07), THIN = 10;
        const smB: number[] = [], smR: number[] = [];
        for (let it = 0; it < ITERS; it++) {
            const op = moves[it % moves.length];
            const { proposed, logHR } = op.propose(st, rng);
            const prop = logTarget(proposed);
            let u = rng(); while (u <= 0) u = rng();
            if (Math.log(u) < logHR + (prop - cur)) { st = proposed; cur = prop; }
            if (it >= BURN && it % THIN === 0) { const [b, r] = agesOf(st); smB.push(b); smR.push(r); }
        }

        // Grid reference over the valid region.
        const GB = 240, GR = 400, TMAX = 12;
        const grid: { tB: number; tR: number; w: number }[] = [];
        let mx = -Infinity;
        for (let i = 0; i < GB; i++) for (let j = 0; j < GR; j++) {
            const tB = LO + (i + 0.5) * (HI - LO) / GB, tR = (j + 0.5) * TMAX / GR;
            const ld = logDens(tB, tR);
            if (ld > mx) mx = ld;
            if (Number.isFinite(ld)) grid.push({ tB, tR, w: ld });
        }
        let Z = 0; for (const g of grid) Z += Math.exp(g.w - mx);
        const gridMeanB = grid.reduce((s, g) => s + g.tB * Math.exp(g.w - mx), 0) / Z;
        const gridMeanR = grid.reduce((s, g) => s + g.tR * Math.exp(g.w - mx), 0) / Z;

        const binTV = (samp: number[], sel: (g: typeof grid[0]) => number, lo: number, hi: number, bins: number): number => {
            const hs = new Array(bins).fill(0), hg = new Array(bins).fill(0);
            const bin = (x: number) => Math.min(bins - 1, Math.max(0, Math.floor((x - lo) / (hi - lo) * bins)));
            for (const x of samp) hs[bin(x)] += 1;
            for (const g of grid) hg[bin(sel(g))] += Math.exp(g.w - mx);
            let tv = 0; for (let k = 0; k < bins; k++) tv += Math.abs(hs[k] / samp.length - hg[k] / Z);
            return 0.5 * tv;
        };
        const mean = (a: number[]) => a.reduce((s, x) => s + x, 0) / a.length;
        // eslint-disable-next-line no-console
        console.log(`tip-date DB: meanB mcmc=${mean(smB).toFixed(3)} grid=${gridMeanB.toFixed(3)}; meanR mcmc=${mean(smR).toFixed(3)} grid=${gridMeanR.toFixed(3)}; n=${smB.length}`);
        expect(mean(smB)).toBeCloseTo(gridMeanB, 1);
        expect(mean(smR)).toBeCloseTo(gridMeanR, 1);
        expect(binTV(smB, g => g.tB, LO, HI, 20)).toBeLessThan(0.05);
        expect(binTV(smR, g => g.tR, 0, TMAX, 24)).toBeLessThan(0.05);
    });
});
