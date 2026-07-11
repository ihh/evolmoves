/**
 * P2 BDMM — detailed-balance validation of the (R_e-vector, δ, s, migration) slides.
 *
 * The four Metropolis slides (per-type multiplicative on R_e, multiplicative on the shared δ,
 * logit on the shared s, and the per-entry multiplicative migration slide) must leave the
 * BDMM-prior posterior invariant.  With the DATED 2-TYPE TREE FIXED (so the root age — and hence
 * the E-grid domain — is fixed), that posterior is
 *
 *   π(R_e, δ, s, m | tree) ∝ exp(bdmmLogDensity) · Πᵢ LogNormal(R_e,i) · Exp(δ) · Uniform(s) · Πₑ Exp(m_e),
 *
 * a proper (2·K + 2)-D target with ASYMMETRIC migration (m_01, m_10 sampled independently — a
 * symmetric fixture cannot catch a transpose error).  We validate the marginals against an
 * INDEPENDENT reference — self-normalised importance sampling drawing (R_e, δ, s, m) from the
 * priors and weighting by exp(bdmmLogDensity) (NOT a Riemann grid — the multi-type posterior is a
 * ridge; see [[exact-grid-unreliable-for-ridge-posteriors]]).  The accept rule mirrors the
 * runner's exactly.  A COARSE RK4 grid (subSteps) is used for BOTH the sampler and the reference —
 * DB-exact since they share the density code — to keep the ODE cost tractable.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import { lambdaMuPsiFromReDeltaS } from '../timetree/bdsky';
import { bdmmTerm, bdmmLogDensity } from '../timetree/bdmm';
import { mersenneTwisterRNG } from '../rng';

jest.setTimeout(600000);

// A fixed 6-leaf DATED 2-TYPE tree (all tips serial under ρ=0); rootAge=1.2.
// Leaves 0,2,4 → type 0; leaves 1,3,5 → type 1 (mixed types ⇒ migration matters).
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

const K = 2, RHO = [0, 0], COND = true;
const RE_LM = 0.693, RE_LS = 0.5, DELTA_RATE = 0.6, MIG_RATE = 0.7;   // tuned so the IS ESS is non-degenerate
const SUBSTEPS = 200;

function emptyHistory(): History {
    return {
        pairwise: new PairwiseAlignmentMap(), tree, branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
        leafAnnotations: new Map([['phylogeography.deme',
            new Map(Object.entries(leafType).map(([n, d]) => [Number(n), d])) as Map<Node, unknown>]]),
    };
}
function mode2State(Re: number[], delta: number, s: number, mig: number[]): ChainState {
    const clockRates = new Map<BranchKey, number>();
    for (const bk of tree) clockRates.set(bk, 1.0);
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
        ['tree.clockRates', clockRatesStateSlot(clockRates)],
        ['tree.root', rootStateSlot(root)],
        ['bdmm.Re', { kind: 'RealArray', value: Re.slice() }],
        ['bdmm.delta', { kind: 'RealArray', value: [delta] }],
        ['bdmm.s', { kind: 'RealArray', value: [s] }],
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

/** Standard normal (Box–Muller). */
function gauss(rng: () => number): number {
    const u1 = Math.max(rng(), 1e-300), u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

describe('BDMM (R_e-vec, δ, s, migration) slides — detailed balance (P2)', () => {
    it('the four slides sample the exact BDMM-prior posterior (2-type, ASYMMETRIC migration)', () => {
        const density = (Re: number[], delta: number, s: number, mig: number[]): number => {
            const lambda: number[] = [], mu: number[] = [], psi: number[] = [];
            for (const r of Re) { const q = lambdaMuPsiFromReDeltaS(r, delta, s); lambda.push(q.lambda); mu.push(q.mu); psi.push(q.psi); }
            return bdmmLogDensity(tree, nodeTimes, typeOf, K, lambda, mu, psi, mig, RHO, COND, undefined, SUBSTEPS);
        };
        const term = bdmmTerm({
            types: ['t0', 't1'], samplingFraction: RHO, conditionOnSampling: COND,
            rePriorLogMean: RE_LM, rePriorLogSd: RE_LS, deltaPriorRate: DELTA_RATE, migPriorRate: MIG_RATE,
            subSteps: SUBSTEPS,
        });
        const logTarget = (st: ChainState) => term.logProb(st);

        // --- Independent reference: importance-resampling from the priors -----------
        const refRng = mersenneTwisterRNG(20260702);
        const NIS = 300_000;
        const r0: number[] = [], r1: number[] = [], rd: number[] = [], rs: number[] = [], rm0: number[] = [], rm1: number[] = [], rw: number[] = [];
        let swSum = 0, sw2Sum = 0;
        for (let i = 0; i < NIS; i++) {
            const Re = [Math.exp(RE_LM + RE_LS * gauss(refRng)), Math.exp(RE_LM + RE_LS * gauss(refRng))];
            let u = refRng(); while (u <= 0) u = refRng();
            const delta = -Math.log(u) / DELTA_RATE;                       // δ ~ Exp
            const s = refRng();                                            // s ~ Uniform(0,1)
            let u0 = refRng(); while (u0 <= 0) u0 = refRng();
            let u1 = refRng(); while (u1 <= 0) u1 = refRng();
            const mig = [-Math.log(u0) / MIG_RATE, -Math.log(u1) / MIG_RATE];   // m_ij ~ Exp
            const ld = density(Re, delta, s, mig);
            if (!Number.isFinite(ld)) continue;
            const w = Math.exp(ld);
            r0.push(Re[0]); r1.push(Re[1]); rd.push(delta); rs.push(s); rm0.push(mig[0]); rm1.push(mig[1]); rw.push(w);
            swSum += w; sw2Sum += w * w;
        }
        const ess = (swSum * swSum) / sw2Sum;
        expect(ess).toBeGreaterThan(0.05 * rw.length);   // IS reference must be non-degenerate (> ~5%)

        // --- The sampler: cycle the four slides with the runner's accept rule -------
        const mcRng = mersenneTwisterRNG(13579);
        const ops = term.operators;
        let st = mode2State([2, 2], 1.5, 0.4, [1.5, 1.5]);
        let cur = logTarget(st);
        const ITERS = 320_000, BURN = 32_000, THIN = 4;
        const s0: number[] = [], s1: number[] = [], sd: number[] = [], ss: number[] = [], sm0: number[] = [], sm1: number[] = [];
        for (let it = 0; it < ITERS; it++) {
            const op = ops[it % ops.length];
            const { proposed, logHR } = op.propose(st, mcRng);
            const prop = logTarget(proposed);
            const logAcc = logHR + (prop - cur);
            let u = mcRng(); while (u <= 0) u = mcRng();
            if (Math.log(u) < logAcc) { st = proposed; cur = prop; }
            if (it >= BURN && it % THIN === 0) {
                const re = st.extra.get('bdmm.Re')!.value as number[];
                s0.push(re[0]); s1.push(re[1]);
                sd.push((st.extra.get('bdmm.delta')!.value as number[])[0]);
                ss.push((st.extra.get('bdmm.s')!.value as number[])[0]);
                const m = st.extra.get('bdmm.migration')!.value as number[];
                sm0.push(m[0]); sm1.push(m[1]);
            }
        }
        const unit = s0.map(() => 1);

        const wmean = (x: number[]) => { let a = 0, w = 0; for (let i = 0; i < x.length; i++) { a += rw[i] * x[i]; w += rw[i]; } return a / w; };
        const smean = (a: number[]) => a.reduce((p, x) => p + x, 0) / a.length;
        expect(smean(s0)).toBeCloseTo(wmean(r0), 0);
        expect(smean(s1)).toBeCloseTo(wmean(r1), 0);
        expect(smean(sd)).toBeCloseTo(wmean(rd), 0);
        expect(smean(ss)).toBeCloseTo(wmean(rs), 1);
        expect(smean(sm0)).toBeCloseTo(wmean(rm0), 0);
        expect(smean(sm1)).toBeCloseTo(wmean(rm1), 0);
        expect(marginalTV(s0, unit, r0, rw, 0, 8, 25)).toBeLessThan(0.05);
        expect(marginalTV(s1, unit, r1, rw, 0, 8, 25)).toBeLessThan(0.05);
        expect(marginalTV(sd, unit, rd, rw, 0, 6, 25)).toBeLessThan(0.05);
        expect(marginalTV(ss, unit, rs, rw, 0, 1, 20)).toBeLessThan(0.05);
        expect(marginalTV(sm0, unit, rm0, rw, 0, 8, 25)).toBeLessThan(0.05);
        expect(marginalTV(sm1, unit, rm1, rw, 0, 8, 25)).toBeLessThan(0.05);
    });
});

// A strongly leaf-type-ASYMMETRIC fixture (5 type-0, 1 type-1) plus a SMALL-migration prior (below)
// so the root/origin lineage strongly leans type 0 ⇒ the sampled origin type-frequency π has a
// genuinely NON-uniform posterior (π_0 pulled well above 1/2).
const typeOfOF = new Map<Node, number>([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 1]]);
const leafTypeOF: Record<number, string> = { 0: 't0', 1: 't0', 2: 't0', 3: 't0', 4: 't0', 5: 't1' };
const OF_MIG_RATE = 4;   // small migration (mean 0.25) so the root-type signal survives ⇒ π clearly non-uniform
function historyOF(): History {
    return {
        pairwise: new PairwiseAlignmentMap(), tree, branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
        leafAnnotations: new Map([['phylogeography.deme',
            new Map(Object.entries(leafTypeOF).map(([n, d]) => [Number(n), d])) as Map<Node, unknown>]]),
    };
}
function mode2StateOF(Re: number[], delta: number, s: number, mig: number[], pi: number[]): ChainState {
    const clockRates = new Map<BranchKey, number>();
    for (const bk of tree) clockRates.set(bk, 1.0);
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
        ['tree.clockRates', clockRatesStateSlot(clockRates)],
        ['tree.root', rootStateSlot(root)],
        ['bdmm.Re', { kind: 'RealArray', value: Re.slice() }],
        ['bdmm.delta', { kind: 'RealArray', value: [delta] }],
        ['bdmm.s', { kind: 'RealArray', value: [s] }],
        ['bdmm.migration', { kind: 'RealArray', value: mig.slice() }],
        ['bdmm.originFreq', { kind: 'RealArray', value: pi.slice() }],
    ]);
    return { history: historyOF(), extra };
}

describe('BDMM sampled origin-frequency π slide — detailed balance (Task 1)', () => {
    it('the originFreq Dirichlet slide recovers the NON-uniform π posterior (2-type, asymmetric leaves)', () => {
        // The origin type-frequency π is sampled (Dirichlet(α=1) prior, flat over the simplex); the
        // full posterior π(R_e,δ,s,m,π | tree) ∝ exp(bdmmLogDensity(…,π)) · priors is validated against
        // an INDEPENDENT importance-sampling reference (draw all params incl. π~Dir(1) from the priors,
        // weight by the density).  SMOKE-tunable via BDMM_OF_DB_ITERS / BDMM_OF_IS_N.  A COARSE RK4 grid
        // is shared by sampler + reference (DB-exact at any resolution — same density code) to keep it cheap.
        const OF_SUBSTEPS = 80;
        const density = (Re: number[], delta: number, s: number, mig: number[], pi: number[]): number => {
            const lambda: number[] = [], mu: number[] = [], psi: number[] = [];
            for (const r of Re) { const q = lambdaMuPsiFromReDeltaS(r, delta, s); lambda.push(q.lambda); mu.push(q.mu); psi.push(q.psi); }
            return bdmmLogDensity(tree, nodeTimes, typeOfOF, K, lambda, mu, psi, mig, RHO, COND, pi, OF_SUBSTEPS);
        };
        const term = bdmmTerm({
            types: ['t0', 't1'], samplingFraction: RHO, conditionOnSampling: COND,
            rePriorLogMean: RE_LM, rePriorLogSd: RE_LS, deltaPriorRate: DELTA_RATE, migPriorRate: OF_MIG_RATE,
            subSteps: OF_SUBSTEPS, sampleOriginFreq: true, originFreqPriorAlpha: 1,
        });
        const logTarget = (st: ChainState) => term.logProb(st);

        // --- IS reference: draw params + π~Dir(1) [= (u, 1−u), u~Uniform] from the priors -----------
        const refRng = mersenneTwisterRNG(20260710);
        const NIS = Number(process.env.BDMM_OF_IS_N ?? 300_000);
        const rpi0: number[] = [], rw: number[] = [];
        let swSum = 0, sw2Sum = 0;
        for (let i = 0; i < NIS; i++) {
            const Re = [Math.exp(RE_LM + RE_LS * gauss(refRng)), Math.exp(RE_LM + RE_LS * gauss(refRng))];
            let u = refRng(); while (u <= 0) u = refRng();
            const delta = -Math.log(u) / DELTA_RATE;
            const s = refRng();
            let u0 = refRng(); while (u0 <= 0) u0 = refRng();
            let u1 = refRng(); while (u1 <= 0) u1 = refRng();
            const mig = [-Math.log(u0) / OF_MIG_RATE, -Math.log(u1) / OF_MIG_RATE];
            const p0 = refRng();                                 // π ~ Dirichlet(1,1) ⇒ π_0 ~ Uniform(0,1)
            const pi = [p0, 1 - p0];
            const ld = density(Re, delta, s, mig, pi);
            if (!Number.isFinite(ld)) continue;
            const w = Math.exp(ld);
            rpi0.push(pi[0]); rw.push(w);
            swSum += w; sw2Sum += w * w;
        }
        const ess = (swSum * swSum) / sw2Sum;
        expect(ess).toBeGreaterThan(0.03 * rw.length);

        // --- The sampler: cycle all slides (incl. originFreqSlide) with the runner's accept rule -----
        const mcRng = mersenneTwisterRNG(97531);
        const ops = term.operators;
        let st = mode2StateOF([2, 2], 1.5, 0.4, [0.25, 0.25], [0.5, 0.5]);
        let cur = logTarget(st);
        const ITERS = Number(process.env.BDMM_OF_DB_ITERS ?? 360_000), BURN = Math.floor(0.1 * (process.env.BDMM_OF_DB_ITERS ? Number(process.env.BDMM_OF_DB_ITERS) : 360_000)), THIN = 4;
        const spi0: number[] = [];
        for (let it = 0; it < ITERS; it++) {
            const op = ops[it % ops.length];
            const { proposed, logHR } = op.propose(st, mcRng);
            const prop = logTarget(proposed);
            const logAcc = logHR + (prop - cur);
            let u = mcRng(); while (u <= 0) u = mcRng();
            if (Math.log(u) < logAcc) { st = proposed; cur = prop; }
            if (it >= BURN && it % THIN === 0) spi0.push((st.extra.get('bdmm.originFreq')!.value as number[])[0]);
        }
        const unit = spi0.map(() => 1);
        const wmean = (x: number[]) => { let a = 0, w = 0; for (let i = 0; i < x.length; i++) { a += rw[i] * x[i]; w += rw[i]; } return a / w; };
        const smean = (a: number[]) => a.reduce((p, x) => p + x, 0) / a.length;
        const refPi0 = wmean(rpi0), samPi0 = smean(spi0);
        // The origin-frequency posterior is genuinely NON-uniform (leaves lean type 0).
        expect(Math.abs(refPi0 - 0.5)).toBeGreaterThan(0.02);
        expect(samPi0).toBeCloseTo(refPi0, 1);                                   // sampler mean matches IS
        expect(marginalTV(spi0, unit, rpi0, rw, 0, 1, 20)).toBeLessThan(0.05);   // full π_0 marginal
    });
});
