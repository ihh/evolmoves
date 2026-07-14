/**
 * DETAILED-BALANCE gate for the rescaled probability-space SMIDE Forward TRACEBACK
 * ({@link smideProbspaceForwardTraceback}) — the alignment SAMPLING path.
 *
 * (a) SAME-SEED PARITY: driven by the SAME seeded rng, the probspace traceback must sample the
 *     IDENTICAL state path (array-equal) and report the same logProb (< 1e-8) as the log-space
 *     reference {@link smideForwardTracebackLinearSpace}, across DNA + protein fixtures, full AND
 *     banded envelopes, and both budget regimes (whole-rect base case + genuine cut recursion).
 *     This is the strict gate: it proves the probspace arithmetic leaves every stochastic CHOICE
 *     (and hence the sampling law + reverse density) bit-for-bit unchanged.
 * (b) DISTRIBUTION: on a TINY fixture (Lx=Ly small, all alignment paths enumerable) the empirical
 *     path frequencies of N=20000 probspace samples match the EXACT posterior (from the full
 *     Forward matrix) to TV < 0.03 — it samples the correct LAW, not merely the log sampler's seed.
 * (c) logProb VALIDITY: the reported logProb of a sampled path equals the forward-consistent
 *     conditional density log[ P(path) / P(Forward) ] (a valid conditional sampling density).
 */
import {
    SmideForwardMatrix, SmidePairHMM, SmideStateIndex,
    smideForwardTracebackLinearSpace,
} from '../smide';
import { logPathProb } from '../hmm';
import { smideProbspaceForwardTraceback } from '../smide-probspace-traceback';
import { TKF92JointPairHMM, TKF92Params } from '../tkf';
import { FullEnvelope } from '../envelope';
import { MakeEnvelope as HistMakeEnvelope } from '../history';
import { DenseRateMatrix, denseRateMatrixFromJSON } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { PairwiseAlignment } from '../pairalign';
import { LogProfile } from '../felsenstein';
import { seededRNG, mersenneTwisterRNG } from '../rng';
import * as fs from 'fs';
import * as path from 'path';

const _M = SmideStateIndex.SmideStateM, _I = SmideStateIndex.SmideStateI, _D = SmideStateIndex.SmideStateD;

// ---- fixtures (match the probspace-forward test conventions) ----
function lcg(seed: number) { let s = seed >>> 0; return () => { s = (1103515245 * s + 12345) >>> 0; return s / 0x100000000; }; }
function randProfile(L: number, A: number, seed: number): LogProfile {
    const r = lcg(seed); const out: number[][] = [];
    for (let i = 0; i < L; i++) { const v = Array.from({ length: A }, () => r() + 0.02); const z = v.reduce((a, b) => a + b, 0); out.push(v.map(x => Math.log(x / z))); }
    return out;
}
function deltaPSWM(symbols: number[], A: number): LogProfile {
    return symbols.map((s) => { const r = new Array(A).fill(-Infinity); r[s] = 0; return r; });
}
function dnaParams(): TKF92Params {
    const m = new DenseRateMatrix(createDummyAlphabetMapping(['A', 'C', 'G', 'T']));
    const ex = [[0, 1, 0.3, 0.4], [1, 0, 0.5, 0.2], [0.3, 0.5, 0, 0.9], [0.4, 0.2, 0.9, 0]];
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, ex[i][j] * 0.25);
    m.setNegativeDiagonal();
    return { sub: m, indel: { lambda: 0.06, mu: 0.065, r: 0.4 } };
}
const lg = JSON.parse(fs.readFileSync(path.join(__dirname, '__data__/lg.json'), 'utf8'));
const protParams: TKF92Params = { sub: denseRateMatrixFromJSON(lg), indel: { lambda: 0.02, mu: 0.021, r: 0.5 } };

function indelGuide(Lx: number, Ly: number, seed: number): PairwiseAlignment {
    const rng = seededRNG(seed);
    const pairs: [number, number][] = [];
    let i = 0, j = 0;
    while (i < Lx && j < Ly) {
        const r = rng();
        if (r < 0.7) { pairs.push([i, j]); i++; j++; }
        else if (r < 0.85) { i++; }
        else { j++; }
    }
    return new PairwiseAlignment(pairs, Lx, Ly);
}

// =====================================================================================
// (a) SAME-SEED PATH PARITY  (the detailed-balance gate)
// =====================================================================================
describe('probspace traceback == log-space traceback, SAME seed → identical path + logProb', () => {
    const cases: Array<{ name: string; params: TKF92Params; A: number; Lx: number; Ly: number; t: number; band: number | null; soft: boolean }> = [
        { name: 'DNA full 20x18', params: dnaParams(), A: 4, Lx: 20, Ly: 18, t: 0.35, band: null, soft: true },
        { name: 'DNA full 40x40', params: dnaParams(), A: 4, Lx: 40, Ly: 40, t: 0.5, band: null, soft: false },
        { name: 'DNA full 30x44 (Lx<Ly transpose)', params: dnaParams(), A: 4, Lx: 30, Ly: 44, t: 0.35, band: null, soft: true },
        { name: 'DNA banded 40x38 K=8', params: dnaParams(), A: 4, Lx: 40, Ly: 38, t: 0.35, band: 8, soft: false },
        { name: 'DNA banded 34x44 K=8 (Lx<Ly transpose)', params: dnaParams(), A: 4, Lx: 34, Ly: 44, t: 0.4, band: 8, soft: true },
        { name: 'protein full 30x30', params: protParams, A: 20, Lx: 30, Ly: 30, t: 0.4, band: null, soft: true },
        { name: 'protein full 60x55', params: protParams, A: 20, Lx: 60, Ly: 55, t: 0.7, band: null, soft: false },
        { name: 'protein banded 60x55 K=12', params: protParams, A: 20, Lx: 60, Ly: 55, t: 0.5, band: 12, soft: true },
        { name: 'protein banded 55x60 K=12 (Lx<Ly transpose)', params: protParams, A: 20, Lx: 55, Ly: 60, t: 0.6, band: 12, soft: false },
    ];

    // Two budgets: Infinity (single whole-rect base case) and a small budget forcing REAL cut
    // recursion — both must be seed-for-seed identical to their log-space twins.
    const budgets = [Infinity, 64];

    for (const cs of cases) {
        for (const budget of budgets) {
            test(`${cs.name} budget=${budget}`, () => {
                const hmm = new TKF92JointPairHMM(cs.params, cs.t);
                const symsX = Array.from({ length: cs.Lx }, (_, i) => (i * 7 + 3) % cs.A);
                const symsY = Array.from({ length: cs.Ly }, (_, i) => (i * 5 + 1) % cs.A);
                const x = cs.soft ? randProfile(cs.Lx, cs.A, cs.Lx * 7 + 1) : deltaPSWM(symsX, cs.A);
                const y = cs.soft ? randProfile(cs.Ly, cs.A, cs.Ly * 13 + 2) : deltaPSWM(symsY, cs.A);
                const N = hmm.getLogTransitionMatrix().length;
                const env = cs.band === null
                    ? FullEnvelope(cs.Lx, cs.Ly, N)
                    : HistMakeEnvelope(cs.Lx, cs.Ly, hmm as unknown as import('../hmm').PairHMM, indelGuide(cs.Lx, cs.Ly, 4000 + cs.Lx), cs.band, null);

                let maxDlp = 0, mismatches = 0, total = 0;
                for (let seed = 1; seed <= 200; seed++) {
                    const logR = smideForwardTracebackLinearSpace(hmm as SmidePairHMM, x, y, env, mersenneTwisterRNG(seed), budget);
                    const psR = smideProbspaceForwardTraceback(hmm as SmidePairHMM, x, y, env, mersenneTwisterRNG(seed), budget);
                    total++;
                    const eq = logR.path.length === psR.path.length && logR.path.every((s, k) => s === psR.path[k]);
                    if (!eq) mismatches++;
                    maxDlp = Math.max(maxDlp, Math.abs(logR.logProb - psR.logProb));
                }
                // Aim for EXACT path parity; allow < 0.5% float-tie divergence with logProb still < 1e-6.
                expect(mismatches / total).toBeLessThan(0.005);
                expect(maxDlp).toBeLessThan(mismatches === 0 ? 1e-8 : 1e-6);
            });
        }
    }
});

// =====================================================================================
// (b) DISTRIBUTION: probspace traceback samples the correct posterior over paths (TV < 0.03)
// =====================================================================================
describe('probspace traceback samples the exact path posterior (tiny enumerable fixture)', () => {
    test('DNA 3x3, N=20000, TV < 0.03', () => {
        const A = 4;
        const hmm = new TKF92JointPairHMM(dnaParams(), 0.5);
        const x = deltaPSWM([0, 2, 1], A);   // A, G, C
        const y = deltaPSWM([0, 1, 3], A);   // A, C, T
        const Lx = 3, Ly = 3;
        const N = hmm.getLogTransitionMatrix().length;
        const env = FullEnvelope(Lx, Ly, N);

        // EXACT posterior over paths, computed INDEPENDENTLY of the sampler: enumerate every monotone
        // S..E path (0,0)->(Lx,Ly), score each with logPathProb (joint), normalize.  posterior(path)
        // = exp(joint(path) - logForward).  (logForward is the true marginal; enumeration's Σ joints
        // == exp(logForward), so this is self-consistent.)
        const forward = new SmideForwardMatrix(hmm, x, y, env).getLogForward();
        const exactP = new Map<string, number>();
        const enumerate = (i: number, j: number, states: SmideStateIndex[]) => {
            if (i === Lx && j === Ly) {
                const full = [...states, SmideStateIndex.SmideStateE];
                const key = full.join('');
                const joint = logPathProb(hmm as unknown as import('../hmm').PairHMM, full, x, y);
                exactP.set(key, Math.exp(joint - forward));
                return;
            }
            if (i < Lx && j < Ly) enumerate(i + 1, j + 1, [...states, _M]);
            if (j < Ly) enumerate(i, j + 1, [...states, _I]);
            if (i < Lx) enumerate(i + 1, j, [...states, _D]);
        };
        enumerate(0, 0, [SmideStateIndex.SmideStateS]);
        const exactMass = Array.from(exactP.values()).reduce((a, b) => a + b, 0);
        expect(exactMass).toBeGreaterThan(0.999);   // enumeration covers the full support

        const emp = new Map<string, number>();
        const NS = 20000;
        const rng = mersenneTwisterRNG(12345);
        for (let n = 0; n < NS; n++) {
            const r = smideProbspaceForwardTraceback(hmm, x, y, env, rng, Infinity);
            const key = r.path.join('');
            emp.set(key, (emp.get(key) ?? 0) + 1);
        }
        // TV(empirical, exact) over the union of paths.
        const keys = new Set([...emp.keys(), ...exactP.keys()]);
        let tv = 0;
        for (const key of keys) {
            const empP = (emp.get(key) ?? 0) / NS;
            const exP = exactP.get(key) ?? 0;
            tv += Math.abs(empP - exP);
        }
        tv *= 0.5;
        expect(tv).toBeLessThan(0.03);
    });
});

// =====================================================================================
// (c) logProb VALIDITY: sampled path's logProb == log[ P(path,data) / P(data) ]
// =====================================================================================
describe('probspace traceback logProb is a valid conditional density', () => {
    test('logProb == logPathProb(path) - logForward (full-matrix consistent), across seeds', () => {
        const A = 4;
        const hmm = new TKF92JointPairHMM(dnaParams(), 0.4);
        const x = randProfile(6, A, 101), y = randProfile(5, A, 202);
        const N = hmm.getLogTransitionMatrix().length;
        const env = FullEnvelope(6, 5, N);
        const forward = new SmideForwardMatrix(hmm, x, y, env).getLogForward();
        const rng = mersenneTwisterRNG(777);
        let maxErr = 0;
        for (let n = 0; n < 50; n++) {
            const r = smideProbspaceForwardTraceback(hmm, x, y, env, rng, Infinity);
            // The conditional sampling density P(path | data) must equal joint / marginal:
            //   logProb  ==  logPathProb(hmm, path, x, y)  -  logForward
            const joint = logPathProb(hmm as unknown as import('../hmm').PairHMM, r.path, x, y);
            const expected = joint - forward;
            maxErr = Math.max(maxErr, Math.abs(r.logProb - expected));
            expect(r.logProb).toBeLessThanOrEqual(1e-9);   // a conditional density's log is ≤ 0
        }
        expect(maxErr).toBeLessThan(1e-8);
    });
});
