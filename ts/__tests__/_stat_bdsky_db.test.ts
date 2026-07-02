/**
 * P0 birth-death skyline — detailed-balance validation of the (R_e-vector, δ, s) slides
 * (`\secref{bdsky}`).
 *
 * The three Metropolis slides (per-interval multiplicative on R_e, multiplicative on the
 * shared δ, logit on the shared s) must leave the BDSKY-prior posterior invariant.  With the
 * DATED TREE FIXED (so the equidistant interval boundaries are fixed too), that posterior is
 *
 *   π(R_e, δ, s | tree) ∝ exp(bdskyLogDensity) · Πᵢ LogNormal(R_e,i) · Exp(δ) · Uniform(s),
 *
 * a proper (L+2)-D target.  We validate the marginals against an INDEPENDENT reference —
 * self-normalised importance sampling drawing (R_e, δ, s) from the priors and weighting by
 * the tree density.  The accept rule mirrors the runner's exactly.  L=2 keeps the parameter
 * count modest (identifiability, Louca-Pennell); both intervals carry tree events.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import { bdskyTerm, bdskyLogDensity, bdskyTreeStats, equidistantChangeTimes, lambdaMuPsiFromReDeltaS } from '../timetree/bdsky';
import { mersenneTwisterRNG } from '../rng';

// A fixed 6-leaf DATED tree (all tips serial under ρ=0); rootAge=1.2, L=2 ⇒ boundary at 0.6.
// Interval 0 [0,0.6] holds all serial tips + 3 branchings; interval 1 [0.6,1.2] holds 2 branchings.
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
const L = 2, RHO = 0, COND = true, RE_LM = 0, RE_LS = 1, DELTA_RATE = 1;

function emptyHistory(): History {
    return {
        pairwise: new PairwiseAlignmentMap(), tree, branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
    };
}
function mode2State(Re: number[], delta: number, s: number): ChainState {
    const clockRates = new Map<BranchKey, number>();
    for (const bk of tree) clockRates.set(bk, 1.0);
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
        ['tree.clockRates', clockRatesStateSlot(clockRates)],
        ['tree.root', rootStateSlot(root)],
        ['bdsky.Re', { kind: 'RealArray', value: Re.slice() }],
        ['bdsky.delta', { kind: 'RealArray', value: [delta] }],
        ['bdsky.s', { kind: 'RealArray', value: [s] }],
    ]);
    return { history: emptyHistory(), extra };
}

function marginalTV(a: number[], wa: number[], b: number[], wb: number[], lo: number, hi: number, bins: number): number {
    const ha = new Array(bins).fill(0), hb = new Array(bins).fill(0);
    let sa = 0, sb = 0;
    const put = (h: number[], x: number, w: number) => {
        if (x < lo || x >= hi) return 0;
        h[Math.min(bins - 1, Math.floor(((x - lo) / (hi - lo)) * bins))] += w; return w;
    };
    for (let i = 0; i < a.length; i++) sa += put(ha, a[i], wa[i]);
    for (let i = 0; i < b.length; i++) sb += put(hb, b[i], wb[i]);
    let tv = 0;
    for (let k = 0; k < bins; k++) tv += Math.abs(ha[k] / sa - hb[k] / sb);
    return 0.5 * tv;
}

describe('BDSKY (R_e, δ, s) slides — detailed balance (\\secref{bdsky})', () => {
    it('the R_e / δ / s slides sample the exact BDSKY-prior posterior', () => {
        const { nExtant, serialTipAges, internalAgesAsc, rootAge } = bdskyTreeStats(tree, nodeTimes, RHO);
        const ct = equidistantChangeTimes(rootAge, L);
        const density = (Re: number[], delta: number, s: number): number => {
            const lambda: number[] = [], mu: number[] = [], psi: number[] = [];
            for (const r of Re) { const q = lambdaMuPsiFromReDeltaS(r, delta, s); lambda.push(q.lambda); mu.push(q.mu); psi.push(q.psi); }
            return bdskyLogDensity(ct, lambda, mu, psi, RHO, internalAgesAsc, serialTipAges, nExtant, COND);
        };
        const term = bdskyTerm({ intervals: L, samplingFraction: RHO, rePriorLogMean: RE_LM, rePriorLogSd: RE_LS, deltaPriorRate: DELTA_RATE, conditionOnSampling: COND });
        const logTarget = (st: ChainState) => term.logProb(st);

        // --- Independent reference: importance-resampling from the priors -----------
        const refRng = mersenneTwisterRNG(20260701);
        const K = 700_000;
        const r0: number[] = [], r1: number[] = [], rd: number[] = [], rs: number[] = [], rw: number[] = [];
        for (let i = 0; i < K; i++) {
            const Re = [Math.exp(RE_LM + RE_LS * gauss(refRng)), Math.exp(RE_LM + RE_LS * gauss(refRng))];
            let u = refRng(); while (u <= 0) u = refRng();
            const delta = -Math.log(u) / DELTA_RATE;          // δ ~ Exp
            const s = refRng();                                // s ~ Uniform(0,1)
            const ld = density(Re, delta, s);
            if (!Number.isFinite(ld)) continue;
            r0.push(Re[0]); r1.push(Re[1]); rd.push(delta); rs.push(s); rw.push(Math.exp(ld));
        }

        // --- The sampler: cycle the three slides with the runner's accept rule ------
        const mcRng = mersenneTwisterRNG(24680);
        const ops = term.operators;
        let st = mode2State([1, 1], 1, 0.5);
        let cur = logTarget(st);
        const ITERS = 400_000, BURN = 40_000, THIN = 5;
        const s0: number[] = [], s1: number[] = [], sd: number[] = [], ss: number[] = [];
        for (let it = 0; it < ITERS; it++) {
            const op = ops[it % ops.length];
            const { proposed, logHR } = op.propose(st, mcRng);
            const prop = logTarget(proposed);
            const logAcc = logHR + (prop - cur);
            let u = mcRng(); while (u <= 0) u = mcRng();
            if (Math.log(u) < logAcc) { st = proposed; cur = prop; }
            if (it >= BURN && it % THIN === 0) {
                const re = st.extra.get('bdsky.Re')!.value as number[];
                s0.push(re[0]); s1.push(re[1]);
                sd.push((st.extra.get('bdsky.delta')!.value as number[])[0]);
                ss.push((st.extra.get('bdsky.s')!.value as number[])[0]);
            }
        }
        const unit = s0.map(() => 1);

        const wmean = (x: number[]) => { let a = 0, w = 0; for (let i = 0; i < x.length; i++) { a += rw[i] * x[i]; w += rw[i]; } return a / w; };
        const smean = (a: number[]) => a.reduce((p, x) => p + x, 0) / a.length;
        expect(smean(s0)).toBeCloseTo(wmean(r0), 1);
        expect(smean(s1)).toBeCloseTo(wmean(r1), 1);
        expect(smean(sd)).toBeCloseTo(wmean(rd), 1);
        expect(smean(ss)).toBeCloseTo(wmean(rs), 1);
        expect(marginalTV(s0, unit, r0, rw, 0, 5, 25)).toBeLessThan(0.05);
        expect(marginalTV(s1, unit, r1, rw, 0, 5, 25)).toBeLessThan(0.05);
        expect(marginalTV(sd, unit, rd, rw, 0, 5, 25)).toBeLessThan(0.05);
        expect(marginalTV(ss, unit, rs, rw, 0, 1, 20)).toBeLessThan(0.05);
    });
});

/** Standard normal (Box–Muller). */
function gauss(rng: () => number): number {
    const u1 = Math.max(rng(), 1e-300), u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}
