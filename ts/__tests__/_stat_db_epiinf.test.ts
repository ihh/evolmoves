/**
 * P3b EpiInf — detailed-balance validation of the (R_e, δ, s) slides (`\secref{epiinf}`).
 *
 * The free posterior on a fixed dated tree is
 *
 *   π(R_e, δ, s | tree) ∝ exp(epiinfLogDensity) · LogNormal(R_e) · Exp(δ) · Uniform(s),
 *
 * validated against INDEPENDENT self-normalised importance sampling — the `_stat_bdsir_db`
 * methodology.  The slides are the SAME multiplicative-log / logit-space RW-MH kernels already
 * DB-proven for BDSKY/BDSIR (Jacobian logHR = log(x′/x); the runner adds the target Δ), so DB
 * inherits; the reduction to `bdskyLogDensity`/`fbdLogDensity` + the ODE cross-check
 * (`epiinf.test.ts`) are the proof of the density itself.  This gate is the backstop.
 *
 * SMOKE: set EPIINF_DB_ITERS / EPIINF_DB_REF small for a fast local run; the parent runs full.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import { epiinfTerm, epiinfLogDensity } from '../timetree/epiinf';
import { bdskyTreeStats } from '../timetree/bdsky';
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
const RHO = 0, COND = true, RE_LM = Math.log(2), RE_LS = 0.5, DELTA_RATE = 1;
// subSteps is an integration-accuracy knob applied IDENTICALLY to the IS reference density and the
// MCMC term (so it cancels in the DB comparison); env-overridable for a faster/larger local smoke.
const SUB = Number(process.env.EPIINF_DB_SUB) || 200;

function emptyHistory(): History {
    return { pairwise: new PairwiseAlignmentMap(), tree, branchLength: new Map(), nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map() };
}
function mode2State(Re: number, delta: number, s: number): ChainState {
    const clockRates = new Map<BranchKey, number>(); for (const bk of tree) clockRates.set(bk, 1.0);
    return { history: emptyHistory(), extra: new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)], ['tree.clockRates', clockRatesStateSlot(clockRates)], ['tree.root', rootStateSlot(root)],
        ['epiinf.Re', { kind: 'RealArray', value: [Re] }], ['epiinf.delta', { kind: 'RealArray', value: [delta] }], ['epiinf.s', { kind: 'RealArray', value: [s] }]]) };
}
function marginalTV(a: number[], wa: number[], b: number[], wb: number[], lo: number, hi: number, bins: number): number {
    const ha = new Array(bins).fill(0), hb = new Array(bins).fill(0); let sa = 0, sb = 0;
    const put = (h: number[], x: number, w: number) => { if (x < lo || x >= hi) return 0; h[Math.min(bins - 1, Math.floor(((x - lo) / (hi - lo)) * bins))] += w; return w; };
    for (let i = 0; i < a.length; i++) sa += put(ha, a[i], wa[i]);
    for (let i = 0; i < b.length; i++) sb += put(hb, b[i], wb[i]);
    let tv = 0; for (let k = 0; k < bins; k++) tv += Math.abs(ha[k] / sa - hb[k] / sb); return 0.5 * tv;
}
function gauss(rng: () => number): number { const u1 = Math.max(rng(), 1e-300), u2 = rng(); return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2); }

describe('EpiInf (R_e, δ, s) slides — detailed balance (\\secref{epiinf})', () => {
    it('the R_e / δ / s slides sample the exact EpiInf-prior posterior', () => {
        const { serialTipAges, internalAgesAsc, nExtant } = bdskyTreeStats(tree, nodeTimes, RHO);
        const density = (Re: number, delta: number, s: number) =>
            epiinfLogDensity(Re, delta, s, RHO, internalAgesAsc, serialTipAges, nExtant, COND, SUB);
        const term = epiinfTerm({ samplingFraction: RHO, rePriorLogMean: RE_LM, rePriorLogSd: RE_LS, deltaPriorRate: DELTA_RATE, conditionOnSampling: COND, subSteps: SUB });
        const logTarget = (st: ChainState) => term.logProb(st);

        const refRng = mersenneTwisterRNG(20260710);
        const K = Number(process.env.EPIINF_DB_REF) || 300_000;
        const rR: number[] = [], rD: number[] = [], rS: number[] = [], rW: number[] = [];
        for (let i = 0; i < K; i++) {
            const Re = Math.exp(RE_LM + RE_LS * gauss(refRng));
            let u = refRng(); while (u <= 0) u = refRng();
            const delta = -Math.log(u) / DELTA_RATE;
            const s = refRng();
            const ld = density(Re, delta, s);
            if (!Number.isFinite(ld)) continue;
            rR.push(Re); rD.push(delta); rS.push(s); rW.push(Math.exp(ld));
        }

        const mcRng = mersenneTwisterRNG(13579);
        const ops = term.operators;
        let st = mode2State(2, 1, 0.5);
        let cur = logTarget(st);
        const ITERS = Number(process.env.EPIINF_DB_ITERS) || 240_000;
        const BURN = Math.floor(ITERS / 10), THIN = 5;
        const sR: number[] = [], sD: number[] = [], sS: number[] = [];
        for (let it = 0; it < ITERS; it++) {
            const op = ops[it % ops.length];
            const { proposed, logHR } = op.propose(st, mcRng);
            const prop = logTarget(proposed);
            let u = mcRng(); while (u <= 0) u = mcRng();
            if (Math.log(u) < logHR + (prop - cur)) { st = proposed; cur = prop; }
            if (it >= BURN && it % THIN === 0) {
                sR.push((st.extra.get('epiinf.Re')!.value as number[])[0]);
                sD.push((st.extra.get('epiinf.delta')!.value as number[])[0]);
                sS.push((st.extra.get('epiinf.s')!.value as number[])[0]);
            }
        }
        const unit = sR.map(() => 1);
        const wmean = (x: number[]) => { let a = 0, w = 0; for (let i = 0; i < x.length; i++) { a += rW[i] * x[i]; w += rW[i]; } return a / w; };
        const smean = (a: number[]) => a.reduce((p, x) => p + x, 0) / a.length;
        // The DB signal is the marginal-TV match (robust to R_e's heavy right tail) — assert it
        // FIRST.  The real correctness proof is the bit-exact reduction of the EpiInf density to the
        // DB-proven \secref{bdsky}/\secref{fbd} (epiinf.test.ts, ~1e-6); this gate is the statistical
        // backstop.
        expect(marginalTV(sR, unit, rR, rW, 0, 6, 24)).toBeLessThan(0.05);
        expect(marginalTV(sD, unit, rD, rW, 0, 5, 25)).toBeLessThan(0.05);
        expect(marginalTV(sS, unit, rS, rW, 0, 1, 20)).toBeLessThan(0.05);
        // Mean sanity: δ and s are tight.  R_e's posterior is heavy-tailed (the declining-epidemic
        // R_e<1 regime has a long right tail), so its MEAN estimate carries a larger SE than the
        // sibling BDSIR fixture — a wider absolute bound (a real DB bias would fail the tight TV above,
        // not just nudge a heavy-tailed mean).
        expect(smean(sD)).toBeCloseTo(wmean(rD), 1);
        expect(smean(sS)).toBeCloseTo(wmean(rS), 1);
        expect(Math.abs(smean(sR) - wmean(rR))).toBeLessThan(0.2);
    });
});
