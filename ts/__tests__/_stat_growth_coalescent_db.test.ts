/**
 * F3/P1b parametric growth coalescent — detailed-balance validation of the parameter moves
 * (`\secref{growthcoalescent}`).
 *
 * With the TREE FIXED (no likelihood, no data), each term's posterior is
 *
 *   exponential:  π(Ne0, g | tree) ∝ exp(density) · [1/Ne0 ~ Exp(rate)] · [g ~ Normal(0, σ_g)]
 *   logistic:     π(N0, K, g | tree) ∝ exp(density) · [1/N0 ~ Exp] · [1/K ~ Exp] · [g ~ Normal(0, σ_g)]
 *
 * The parameter moves (exp: Ne0-Gibbs + additive g-slide; logistic: multiplicative N0/K slides +
 * additive g-slide) must leave this posterior invariant.  We validate by matching the sampler's
 * marginals against an INDEPENDENT self-normalised importance-sampling reference: draw the params
 * from their priors, weight by exp(density) (an exact posterior draw — these (Ne0,g)/(N0,K,g)
 * surfaces are ridge-shaped, so a Riemann grid is resolution-fragile; cf.
 * [[exact-grid-unreliable-for-ridge-posteriors]]).  The accept rule mirrors the runner's exactly:
 * each move returns its proposal-Hastings ratio and the loop adds Δ(target logProb).
 *
 * Two gates (exp, logistic), each on a CONTEMPORANEOUS and a DATED 6-leaf fixture, TV < 0.05.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import { coalescentIntervalList } from '../timetree/coalescent';
import {
    growthCoalescentExpTerm, growthCoalescentLogisticTerm,
    growthCoalescentExpLogDensity, growthCoalescentLogisticLogDensity,
} from '../timetree/growth-coalescent';
import { mersenneTwisterRNG } from '../rng';

jest.setTimeout(600000);

// A fixed 6-leaf timed tree (5 internal nodes) — the _stat_bd_db scaffold.
const tree: Tree = new Set<BranchKey>([
    makeBranchKey(0, 6), makeBranchKey(1, 6),
    makeBranchKey(2, 7), makeBranchKey(3, 7),
    makeBranchKey(4, 8), makeBranchKey(5, 8),
    makeBranchKey(6, 9), makeBranchKey(7, 9),
    makeBranchKey(8, 10), makeBranchKey(9, 10),
]);
const root: Node = 10;

// Contemporaneous: all leaves at 0.
const ntContemp = new Map<Node, number>([
    [0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0],
    [6, 0.3], [7, 0.5], [8, 0.4], [9, 0.8], [10, 1.2],
]);
// Dated: leaves 4,5 sampled at 0.2, 0.35 (heterochronous merged timeline).
const ntDated = new Map<Node, number>([
    [0, 0], [1, 0], [2, 0], [3, 0], [4, 0.2], [5, 0.35],
    [6, 0.3], [7, 0.5], [8, 0.4], [9, 0.8], [10, 1.2],
]);

const NE_RATE = 1.0;       // 1/Ne0 ~ Exp(1),  1/N0 ~ Exp(1),  1/K ~ Exp(1)
const SIGMA_G = 1.0;       // g ~ Normal(0, 1)

function emptyHistory(): History {
    return {
        pairwise: new PairwiseAlignmentMap(), tree, branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
    };
}
function mode2State(slots: Record<string, number[]>, nt: Map<Node, number>): ChainState {
    const clockRates = new Map<BranchKey, number>();
    for (const bk of tree) clockRates.set(bk, 1.0);
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nt)],
        ['tree.clockRates', clockRatesStateSlot(clockRates)],
        ['tree.root', rootStateSlot(root)],
    ]);
    for (const [k, v] of Object.entries(slots)) extra.set(k, { kind: 'RealArray', value: v });
    return { history: emptyHistory(), extra };
}

/** Standard normal (Box–Muller), for the IS reference g-draw. */
function stdNormal(rng: () => number): number {
    const u1 = Math.max(rng(), 1e-300), u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/** Binned total-variation distance between two weighted samples over a common range. */
function marginalTV(a: number[], wa: number[], b: number[], wb: number[], lo: number, hi: number, bins: number): number {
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

/** Self-normalised IS effective sample size fraction (Kish) — must be non-degenerate. */
function essFraction(weights: number[]): number {
    let s = 0, s2 = 0;
    for (const w of weights) { s += w; s2 += w * w; }
    return (s * s) / (s2 * weights.length);
}

/** Weighted median of a sample — a ROBUST location statistic (unlike the raw mean, which the
 *  heavy right tail of the coalescent's `1/Ne ~ Exp` posterior makes fragile). */
function weightedMedian(x: number[], w: number[]): number {
    const idx = x.map((_, i) => i).sort((a, b) => x[a] - x[b]);
    let ws = 0; for (const wi of w) ws += wi;
    let acc = 0;
    for (const i of idx) { acc += w[i] / ws; if (acc >= 0.5) return x[i]; }
    return x[idx[idx.length - 1]];
}
function sampleMedian(a: number[]): number {
    const s = [...a].sort((x, y) => x - y);
    return s[Math.floor(s.length / 2)];
}
/** Location tolerance for a robust median of a HEAVY-TAILED marginal — generous, since the
 *  binned marginal-TV (< 0.05) is the primary detailed-balance gate; the median is a
 *  sanity backstop, not the DB signal. */
const MEDIAN_TOL = 0.12;

describe('F3/P1b growth coalescent — exponential (Ne0, g) detailed balance (\\secref{growthcoalescent})', () => {
    for (const [label, nt] of [['contemporaneous', ntContemp], ['dated', ntDated]] as const) {
        it(`Ne0-Gibbs + additive g-slide sample the exact exp-growth posterior (${label})`, () => {
            const { N, internalAgesAsc, intervals } = coalescentIntervalList(tree, nt);
            const term = growthCoalescentExpTerm({ neHyperRate: NE_RATE, growthRateSd: SIGMA_G });
            const logTarget = (st: ChainState) => term.logProb(st);

            // --- Independent reference: importance-resampling from the priors -----------
            const refRng = mersenneTwisterRNG(20260702);
            const K = 500_000;
            const refNe: number[] = [], refG: number[] = [], refW: number[] = [];
            for (let i = 0; i < K; i++) {
                let u = refRng(); while (u <= 0) u = refRng();
                const Ne0 = 1 / (-Math.log(u) / NE_RATE);       // 1/Ne0 ~ Exp
                const g = SIGMA_G * stdNormal(refRng);          // g ~ Normal(0, σ_g)
                const ld = growthCoalescentExpLogDensity(intervals, internalAgesAsc, N, Ne0, g);
                if (!Number.isFinite(ld)) continue;
                refNe.push(Ne0); refG.push(g); refW.push(Math.exp(ld));
            }
            expect(essFraction(refW)).toBeGreaterThan(0.05);   // non-degenerate IS reference

            // --- The sampler: alternate the moves with the runner's accept rule --------
            const mcRng = mersenneTwisterRNG(24680);
            const ops = term.operators;
            let st = mode2State({ 'growth.Ne0': [1.0], 'growth.growthRate': [0.0] }, nt);
            let cur = logTarget(st);
            const ITERS = 300_000, BURN = 30_000, THIN = 5;
            const smNe: number[] = [], smG: number[] = [];
            for (let it = 0; it < ITERS; it++) {
                const op = ops[it % ops.length];
                const { proposed, logHR } = op.propose(st, mcRng) as { proposed: ChainState; logHR: number };
                const prop = logTarget(proposed);
                if (op.kind === 'gibbs') {
                    // A Gibbs move draws from the exact full conditional ⇒ accept deterministically
                    // (the runner's kind:'gibbs' handling); NEVER run it through the MH accept rule
                    // (that would reject its own conditional draws and bias the chain).
                    st = proposed; cur = prop;
                } else {
                    const logAcc = logHR + (prop - cur);
                    let u = mcRng(); while (u <= 0) u = mcRng();
                    if (Math.log(u) < logAcc) { st = proposed; cur = prop; }
                }
                if (it >= BURN && it % THIN === 0) {
                    smNe.push((st.extra.get('growth.Ne0')!.value as number[])[0]);
                    smG.push((st.extra.get('growth.growthRate')!.value as number[])[0]);
                }
            }
            const unitW = smNe.map(() => 1);

            // --- Compare marginals to the independent reference ------------------------
            // Robust location (weighted median — the Ne0 posterior is heavy-tailed so the raw
            // mean is fragile) + the binned marginal TV as the primary DB gate.
            expect(Math.abs(sampleMedian(smNe) - weightedMedian(refNe, refW))).toBeLessThan(MEDIAN_TOL);
            expect(Math.abs(sampleMedian(smG) - weightedMedian(refG, refW))).toBeLessThan(MEDIAN_TOL);
            const tvNe = marginalTV(smNe, unitW, refNe, refW, 0, 6.0, 24);
            const tvG = marginalTV(smG, unitW, refG, refW, -3.0, 3.0, 24);
            // eslint-disable-next-line no-console
            console.log(`  [exp ${label}] tvNe=${tvNe.toFixed(4)} tvG=${tvG.toFixed(4)} refESS=${(100 * essFraction(refW)).toFixed(1)}%`);
            expect(tvNe).toBeLessThan(0.05);
            expect(tvG).toBeLessThan(0.05);
        });
    }
});

describe('F3/P1b growth coalescent — logistic (N0, K, g) detailed balance (\\secref{growthcoalescent})', () => {
    for (const [label, nt] of [['contemporaneous', ntContemp], ['dated', ntDated]] as const) {
        it(`the three slides sample the exact logistic-growth posterior (${label})`, () => {
            const { internalAgesAsc, intervals } = coalescentIntervalList(tree, nt);
            const term = growthCoalescentLogisticTerm({ n0HyperRate: NE_RATE, kHyperRate: NE_RATE, growthRateSd: SIGMA_G });
            const logTarget = (st: ChainState) => term.logProb(st);

            // --- Independent reference: importance-resampling from the priors -----------
            const refRng = mersenneTwisterRNG(20260703);
            const K = 800_000;
            const refN0: number[] = [], refK: number[] = [], refG: number[] = [], refW: number[] = [];
            for (let i = 0; i < K; i++) {
                let u = refRng(); while (u <= 0) u = refRng();
                const N0 = 1 / (-Math.log(u) / NE_RATE);
                let v = refRng(); while (v <= 0) v = refRng();
                const Kc = 1 / (-Math.log(v) / NE_RATE);
                const g = SIGMA_G * stdNormal(refRng);
                const ld = growthCoalescentLogisticLogDensity(intervals, internalAgesAsc, N0, Kc, g);
                if (!Number.isFinite(ld)) continue;
                refN0.push(N0); refK.push(Kc); refG.push(g); refW.push(Math.exp(ld));
            }
            expect(essFraction(refW)).toBeGreaterThan(0.02);   // non-degenerate (3-D, so looser floor)

            // --- The sampler -----------------------------------------------------------
            const mcRng = mersenneTwisterRNG(97531);
            const ops = term.operators;
            let st = mode2State({ 'growth.N0': [1.0], 'growth.K': [2.0], 'growth.growthRate': [0.0] }, nt);
            let cur = logTarget(st);
            const ITERS = 450_000, BURN = 45_000, THIN = 5;
            const smN0: number[] = [], smK: number[] = [], smG: number[] = [];
            for (let it = 0; it < ITERS; it++) {
                const op = ops[it % ops.length];
                const { proposed, logHR } = op.propose(st, mcRng) as { proposed: ChainState; logHR: number };
                const prop = logTarget(proposed);
                if (op.kind === 'gibbs') {
                    st = proposed; cur = prop;   // deterministic accept (none here, but consistent)
                } else {
                    const logAcc = logHR + (prop - cur);
                    let u = mcRng(); while (u <= 0) u = mcRng();
                    if (Math.log(u) < logAcc) { st = proposed; cur = prop; }
                }
                if (it >= BURN && it % THIN === 0) {
                    smN0.push((st.extra.get('growth.N0')!.value as number[])[0]);
                    smK.push((st.extra.get('growth.K')!.value as number[])[0]);
                    smG.push((st.extra.get('growth.growthRate')!.value as number[])[0]);
                }
            }
            const unitW = smN0.map(() => 1);

            // Robust location (weighted median) + the binned marginal TV as the primary DB gate.
            expect(Math.abs(sampleMedian(smN0) - weightedMedian(refN0, refW))).toBeLessThan(MEDIAN_TOL);
            expect(Math.abs(sampleMedian(smG) - weightedMedian(refG, refW))).toBeLessThan(MEDIAN_TOL);
            const tvN0 = marginalTV(smN0, unitW, refN0, refW, 0, 6.0, 24);
            const tvK = marginalTV(smK, unitW, refK, refW, 0, 6.0, 24);
            const tvG = marginalTV(smG, unitW, refG, refW, -3.0, 3.0, 24);
            // eslint-disable-next-line no-console
            console.log(`  [logistic ${label}] tvN0=${tvN0.toFixed(4)} tvK=${tvK.toFixed(4)} tvG=${tvG.toFixed(4)} refESS=${(100 * essFraction(refW)).toFixed(1)}%`);
            expect(tvN0).toBeLessThan(0.05);
            expect(tvK).toBeLessThan(0.05);
            expect(tvG).toBeLessThan(0.05);
        });
    }
});
