/**
 * P2 BDMM per-type time-skyline R_e(t) (`\secref{bdmmskyline}`) — detailed-balance validation.
 *
 * The L=2 generalisation of `_stat_bdmm_db.test.ts`: per-type R_e is now PIECEWISE-CONSTANT over
 * two equidistant intervals (a length-L·K = 4 `bdmm.Re` skyline vector), δ, s and the ASYMMETRIC
 * forward migration shared.  The slides (per-(interval,type) multiplicative on R_e, multiplicative
 * δ, logit s, per-entry multiplicative migration) must leave the skyline posterior
 *
 *   π(R_e^{(0)}, R_e^{(1)}, δ, s, m | tree) ∝ exp(bdmmLogDensitySkyline)
 *        · Π LogNormal(R_e,ℓ,i) · Exp(δ) · Uniform(s) · Π Exp(m_e)
 *
 * invariant.  Validated against an INDEPENDENT self-normalised importance-sampling reference
 * (draw from the priors, weight by exp(bdmmLogDensitySkyline)); the accept rule mirrors the runner.
 * A COARSE RK4 grid is shared by sampler + reference (DB-exact — same density code).  The DATED tree
 * is FIXED so the root age (hence the equidistant change-time 0.6 and the E-grid domain) is fixed.
 * SMOKE-tunable via BDMM_SKYLINE_DB_ITERS / BDMM_SKYLINE_IS_N.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import { lambdaMuPsiFromReDeltaS } from '../timetree/bdsky';
import { bdmmTerm, bdmmLogDensitySkyline } from '../timetree/bdmm';
import { mersenneTwisterRNG } from '../rng';

jest.setTimeout(1_200_000);

// The FIXED 6-leaf DATED 2-TYPE tree (all tips serial, ρ=0); rootAge=1.2 ⇒ L=2 change-time 0.6.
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
const typeOf = new Map<Node, number>([[0, 0], [1, 1], [2, 0], [3, 1], [4, 0], [5, 1]]);
const leafType: Record<number, string> = { 0: 't0', 1: 't1', 2: 't0', 3: 't1', 4: 't0', 5: 't1' };

const K = 2, L = 2, RHO = [0, 0], COND = true;
const CHANGE_TIMES = [0.6];                     // one equidistant boundary (rootAge/L)
const RE_LM = 0.693, RE_LS = 0.5, DELTA_RATE = 0.6, MIG_RATE = 0.7;
// SUBSTEPS is COARSE on purpose: DB is exact at any resolution (sampler + reference share this exact
// density code — [[reason-dont-experiment-for-db]]); keeping it low keeps the ODE cost tractable for
// the many iterations the 4-element skyline ReSlide needs.  Even ⇒ the boundary at 0.6 lands on a node.
const SUBSTEPS = 80;

function emptyHistory(): History {
    return {
        pairwise: new PairwiseAlignmentMap(), tree, branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
        leafAnnotations: new Map([['phylogeography.deme',
            new Map(Object.entries(leafType).map(([n, d]) => [Number(n), d])) as Map<Node, unknown>]]),
    };
}
function mode2State(Re: number[], delta: number, s: number, mig: number[]): ChainState {
    const cr = new Map<BranchKey, number>(); for (const bk of tree) cr.set(bk, 1.0);
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
        ['tree.clockRates', clockRatesStateSlot(cr)],
        ['tree.root', rootStateSlot(root)],
        ['bdmm.Re', { kind: 'RealArray', value: Re.slice() }],
        ['bdmm.delta', { kind: 'RealArray', value: [delta] }],
        ['bdmm.s', { kind: 'RealArray', value: [s] }],
        ['bdmm.migration', { kind: 'RealArray', value: mig.slice() }],
    ]);
    return { history: emptyHistory(), extra };
}
/** Vector-δ/s/mig state for the skyline δ/s/mig term (δ,s length L; mig length L·K(K−1) interval-major). */
function mode2StateSky(Re: number[], delta: number[], s: number[], mig: number[]): ChainState {
    const cr = new Map<BranchKey, number>(); for (const bk of tree) cr.set(bk, 1.0);
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
        ['tree.clockRates', clockRatesStateSlot(cr)],
        ['tree.root', rootStateSlot(root)],
        ['bdmm.Re', { kind: 'RealArray', value: Re.slice() }],
        ['bdmm.delta', { kind: 'RealArray', value: delta.slice() }],
        ['bdmm.s', { kind: 'RealArray', value: s.slice() }],
        ['bdmm.migration', { kind: 'RealArray', value: mig.slice() }],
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
function gauss(rng: () => number): number {
    const u1 = Math.max(rng(), 1e-300), u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

describe('BDMM SKYLINE (per-(interval,type) R_e, δ, s, migration) slides — detailed balance (P2)', () => {
    it('the slides sample the exact L=2 BDMM-skyline posterior (2-type, ASYMMETRIC migration)', () => {
        // Re is length L·K = 4, interval-major: [Re0^{(0)}, Re1^{(0)}, Re0^{(1)}, Re1^{(1)}].
        const density = (Re: number[], delta: number, s: number, mig: number[]): number => {
            const lambdaSky: number[][] = [], muSky: number[][] = [], psiSky: number[][] = [];
            for (let ell = 0; ell < L; ell++) {
                const lam: number[] = [], mu: number[] = [], psi: number[] = [];
                for (let i = 0; i < K; i++) { const q = lambdaMuPsiFromReDeltaS(Re[ell * K + i], delta, s); lam.push(q.lambda); mu.push(q.mu); psi.push(q.psi); }
                lambdaSky.push(lam); muSky.push(mu); psiSky.push(psi);
            }
            return bdmmLogDensitySkyline(tree, nodeTimes, typeOf, K, CHANGE_TIMES, lambdaSky, muSky, psiSky, mig, RHO, COND, undefined, SUBSTEPS);
        };
        const term = bdmmTerm({
            types: ['t0', 't1'], intervals: L, samplingFraction: RHO, conditionOnSampling: COND,
            rePriorLogMean: RE_LM, rePriorLogSd: RE_LS, deltaPriorRate: DELTA_RATE, migPriorRate: MIG_RATE,
            subSteps: SUBSTEPS,
        });
        const logTarget = (st: ChainState) => term.logProb(st);

        // --- Independent reference: importance-resampling from the priors -----------
        const refRng = mersenneTwisterRNG(20260710);
        const NIS = Number(process.env.BDMM_SKYLINE_IS_N ?? 400_000);
        const cols: number[][] = [[], [], [], [], [], [], []];   // Re0^0,Re1^0,Re0^1,Re1^1,delta,mig0,mig1
        const rw: number[] = [];
        let swSum = 0, sw2Sum = 0;
        const rs: number[] = [];
        for (let i = 0; i < NIS; i++) {
            const Re = [0, 0, 0, 0].map(() => Math.exp(RE_LM + RE_LS * gauss(refRng)));
            let u = refRng(); while (u <= 0) u = refRng();
            const delta = -Math.log(u) / DELTA_RATE;
            const s = refRng();
            let u0 = refRng(); while (u0 <= 0) u0 = refRng();
            let u1 = refRng(); while (u1 <= 0) u1 = refRng();
            const mig = [-Math.log(u0) / MIG_RATE, -Math.log(u1) / MIG_RATE];
            const ld = density(Re, delta, s, mig);
            if (!Number.isFinite(ld)) continue;
            const w = Math.exp(ld);
            cols[0].push(Re[0]); cols[1].push(Re[1]); cols[2].push(Re[2]); cols[3].push(Re[3]);
            cols[4].push(delta); cols[5].push(mig[0]); cols[6].push(mig[1]); rs.push(s); rw.push(w);
            swSum += w; sw2Sum += w * w;
        }
        const ess = (swSum * swSum) / sw2Sum;
        expect(ess).toBeGreaterThan(0.02 * rw.length);   // IS reference non-degenerate

        // --- The sampler: cycle the slides with the runner's accept rule -------
        const mcRng = mersenneTwisterRNG(24680);
        const ops = term.operators;
        let st = mode2State([2, 2, 2, 2], 1.5, 0.4, [1.5, 1.5]);
        let cur = logTarget(st);
        // The 4-element skyline ReSlide sees only 1/(4·L·K)=1/16 of proposals per Re element, so this
        // needs ~2× the iterations of the K=2 `_stat_bdmm_db` (320k) to reach the same per-element budget.
        const ITERS = Number(process.env.BDMM_SKYLINE_DB_ITERS ?? 720_000);
        const BURN = Math.floor(ITERS * 0.1), THIN = 4;
        const scol: number[][] = [[], [], [], [], [], [], []];
        const ssS: number[] = [];
        for (let it = 0; it < ITERS; it++) {
            const op = ops[it % ops.length];
            const { proposed, logHR } = op.propose(st, mcRng);
            const prop = logTarget(proposed);
            const logAcc = logHR + (prop - cur);
            let u = mcRng(); while (u <= 0) u = mcRng();
            if (Math.log(u) < logAcc) { st = proposed; cur = prop; }
            if (it >= BURN && it % THIN === 0) {
                const re = st.extra.get('bdmm.Re')!.value as number[];
                scol[0].push(re[0]); scol[1].push(re[1]); scol[2].push(re[2]); scol[3].push(re[3]);
                scol[4].push((st.extra.get('bdmm.delta')!.value as number[])[0]);
                const m = st.extra.get('bdmm.migration')!.value as number[];
                scol[5].push(m[0]); scol[6].push(m[1]);
                ssS.push((st.extra.get('bdmm.s')!.value as number[])[0]);
            }
        }
        const unit = scol[0].map(() => 1);
        const wmean = (x: number[]) => { let a = 0, w = 0; for (let i = 0; i < x.length; i++) { a += rw[i] * x[i]; w += rw[i]; } return a / w; };
        const smean = (a: number[]) => a.reduce((p, x) => p + x, 0) / a.length;

        // per-(interval,type) R_e, δ, s, and the two asymmetric migration rates
        for (let c = 0; c < 5; c++) expect(smean(scol[c])).toBeCloseTo(wmean(cols[c]), 0);
        for (let c = 5; c < 7; c++) expect(smean(scol[c])).toBeCloseTo(wmean(cols[c]), 0);
        expect(smean(ssS)).toBeCloseTo(wmean(rs), 1);
        for (let c = 0; c < 4; c++) expect(marginalTV(scol[c], unit, cols[c], rw, 0, 8, 25)).toBeLessThan(0.05);
        expect(marginalTV(scol[4], unit, cols[4], rw, 0, 6, 25)).toBeLessThan(0.05);        // δ
        expect(marginalTV(ssS, unit, rs, rw, 0, 1, 20)).toBeLessThan(0.05);                 // s
        expect(marginalTV(scol[5], unit, cols[5], rw, 0, 8, 25)).toBeLessThan(0.05);        // m_01
        expect(marginalTV(scol[6], unit, cols[6], rw, 0, 8, 25)).toBeLessThan(0.05);        // m_10
    });

    // -------------------------------------------------------------------------------------------
    // Task 2: δ, s AND migration ALSO piecewise-constant per interval (skyline δ/s/mig).
    // -------------------------------------------------------------------------------------------
    it('the skyline δ/s/mig slides sample the exact per-interval posterior (2-type, L=2, ASYMMETRIC migration)', () => {
        // Everything is now per-interval: R_e (length L·K=4), δ (L=2), s (L=2), migration (L·K(K−1)=4,
        // interval-major [m01^0,m10^0,m01^1,m10^1]).  Independent IS reference draws all 12 params from
        // the priors and weights by the skyline density.  SMOKE-tunable BDMM_SKYD_DB_ITERS / BDMM_SKYD_IS_N.
        const density = (Re: number[], delta: number[], s: number[], mig: number[]): number => {
            const lambdaSky: number[][] = [], muSky: number[][] = [], psiSky: number[][] = [];
            for (let ell = 0; ell < L; ell++) {
                const lam: number[] = [], mu: number[] = [], psi: number[] = [];
                for (let i = 0; i < K; i++) { const q = lambdaMuPsiFromReDeltaS(Re[ell * K + i], delta[ell], s[ell]); lam.push(q.lambda); mu.push(q.mu); psi.push(q.psi); }
                lambdaSky.push(lam); muSky.push(mu); psiSky.push(psi);
            }
            const migSky = [mig.slice(0, 2), mig.slice(2, 4)];
            return bdmmLogDensitySkyline(tree, nodeTimes, typeOf, K, CHANGE_TIMES, lambdaSky, muSky, psiSky, migSky[0], RHO, COND, undefined, SUBSTEPS, undefined, migSky);
        };
        const term = bdmmTerm({
            types: ['t0', 't1'], intervals: L, samplingFraction: RHO, conditionOnSampling: COND,
            rePriorLogMean: RE_LM, rePriorLogSd: RE_LS, deltaPriorRate: DELTA_RATE, migPriorRate: MIG_RATE,
            subSteps: SUBSTEPS, skylineDelta: true, skylineS: true, skylineMig: true,
        });
        const logTarget = (st: ChainState) => term.logProb(st);

        // --- IS reference -------------------------------------------------------------------------
        const refRng = mersenneTwisterRNG(20260711);
        const NIS = Number(process.env.BDMM_SKYD_IS_N ?? 600_000);
        // columns: Re0^0,Re1^0,Re0^1,Re1^1, δ^0,δ^1, m01^0,m10^0,m01^1,m10^1  (+ s^0,s^1 tracked separately)
        const cols: number[][] = Array.from({ length: 10 }, () => [] as number[]);
        const rs0: number[] = [], rs1: number[] = [], rw: number[] = [];
        let swSum = 0, sw2Sum = 0;
        for (let i = 0; i < NIS; i++) {
            const Re = [0, 0, 0, 0].map(() => Math.exp(RE_LM + RE_LS * gauss(refRng)));
            const delta = [0, 0].map(() => { let u = refRng(); while (u <= 0) u = refRng(); return -Math.log(u) / DELTA_RATE; });
            const s = [refRng(), refRng()];
            const mig = [0, 0, 0, 0].map(() => { let u = refRng(); while (u <= 0) u = refRng(); return -Math.log(u) / MIG_RATE; });
            const ld = density(Re, delta, s, mig);
            if (!Number.isFinite(ld)) continue;
            const w = Math.exp(ld);
            for (let c = 0; c < 4; c++) cols[c].push(Re[c]);
            cols[4].push(delta[0]); cols[5].push(delta[1]);
            cols[6].push(mig[0]); cols[7].push(mig[1]); cols[8].push(mig[2]); cols[9].push(mig[3]);
            rs0.push(s[0]); rs1.push(s[1]); rw.push(w);
            swSum += w; sw2Sum += w * w;
        }
        const ess = (swSum * swSum) / sw2Sum;
        expect(ess).toBeGreaterThan(0.01 * rw.length);   // 12-D IS reference non-degenerate

        // --- The sampler --------------------------------------------------------------------------
        const mcRng = mersenneTwisterRNG(11223);
        const ops = term.operators;
        let st = mode2StateSky([2, 2, 2, 2], [1.5, 1.5], [0.4, 0.4], [1.5, 1.5, 1.5, 1.5]);
        let cur = logTarget(st);
        const ITERS = Number(process.env.BDMM_SKYD_DB_ITERS ?? 1_600_000);
        const BURN = Math.floor(ITERS * 0.1), THIN = 4;
        const scol: number[][] = Array.from({ length: 10 }, () => [] as number[]);
        const ss0: number[] = [], ss1: number[] = [];
        for (let it = 0; it < ITERS; it++) {
            const op = ops[it % ops.length];
            const { proposed, logHR } = op.propose(st, mcRng);
            const prop = logTarget(proposed);
            const logAcc = logHR + (prop - cur);
            let u = mcRng(); while (u <= 0) u = mcRng();
            if (Math.log(u) < logAcc) { st = proposed; cur = prop; }
            if (it >= BURN && it % THIN === 0) {
                const re = st.extra.get('bdmm.Re')!.value as number[];
                for (let c = 0; c < 4; c++) scol[c].push(re[c]);
                const d = st.extra.get('bdmm.delta')!.value as number[];
                scol[4].push(d[0]); scol[5].push(d[1]);
                const m = st.extra.get('bdmm.migration')!.value as number[];
                scol[6].push(m[0]); scol[7].push(m[1]); scol[8].push(m[2]); scol[9].push(m[3]);
                const sv = st.extra.get('bdmm.s')!.value as number[];
                ss0.push(sv[0]); ss1.push(sv[1]);
            }
        }
        const unit = scol[0].map(() => 1);
        const wmean = (x: number[]) => { let a = 0, w = 0; for (let i = 0; i < x.length; i++) { a += rw[i] * x[i]; w += rw[i]; } return a / w; };
        const smean = (a: number[]) => a.reduce((p, x) => p + x, 0) / a.length;

        // Means: all 4 R_e, both per-interval δ, both s, all 4 migration entries.
        for (let c = 0; c < 10; c++) expect(smean(scol[c])).toBeCloseTo(wmean(cols[c]), 0);
        expect(smean(ss0)).toBeCloseTo(wmean(rs0), 1);
        expect(smean(ss1)).toBeCloseTo(wmean(rs1), 1);
        // Marginal TV: per-interval δ, per-interval s, per-interval migration.
        expect(marginalTV(scol[4], unit, cols[4], rw, 0, 6, 25)).toBeLessThan(0.05);   // δ^0
        expect(marginalTV(scol[5], unit, cols[5], rw, 0, 6, 25)).toBeLessThan(0.05);   // δ^1
        expect(marginalTV(ss0, unit, rs0, rw, 0, 1, 20)).toBeLessThan(0.05);           // s^0
        expect(marginalTV(ss1, unit, rs1, rw, 0, 1, 20)).toBeLessThan(0.05);           // s^1
        expect(marginalTV(scol[6], unit, cols[6], rw, 0, 8, 25)).toBeLessThan(0.05);   // m01^0
        expect(marginalTV(scol[7], unit, cols[7], rw, 0, 8, 25)).toBeLessThan(0.05);   // m10^0
        expect(marginalTV(scol[8], unit, cols[8], rw, 0, 8, 25)).toBeLessThan(0.05);   // m01^1
        expect(marginalTV(scol[9], unit, cols[9], rw, 0, 8, 25)).toBeLessThan(0.05);   // m10^1
    });
});
