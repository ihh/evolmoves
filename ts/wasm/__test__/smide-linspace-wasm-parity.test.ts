/**
 * TS↔WASM parity for the LINEAR-SPACE (rolling-strip) SMIDE Forward.
 *
 * The Rust rolling-strip kernel (`smide_forward_likelihood_linear_space` +
 * `smide_forward_traceback_linear_space`) is unit-tested in rust/src/kernels/smide.rs;
 * this suite pins its WASM binding against the TS reference the browser/Node
 * CPU linear-space path currently runs:
 *   - `forwardLikelihoodLinearSpace` (log-Z, both conventions), and
 *   - `smideForwardTracebackLinearSpace` (stochastic path + logProb).
 *
 * Asserts:
 *  (a) get_log_forward()   === forwardLikelihoodLinearSpace(...)            (~1e-9)
 *  (b) get_internal_forward === forwardLikelihoodLinearSpace(...,{internal})(~1e-9)
 *  (c) a seeded WASM traceback produces the EXACT SAME path + logProb as the TS
 *      `smideForwardTracebackLinearSpace` given the same seed — the RNG stays in
 *      TS (passed across the boundary as a `() => number`) and is drawn in the
 *      same order, so the two streams align bit-for-bit (verified 400/400 over
 *      every fixture, incl. the Ly>Lx transpose case + both budgets).  The
 *      sampled logProb is ALSO cross-checked against an independent odds-
 *      convention recompute (the Rust `linspace_logprob_matches_analytic_posterior`
 *      reference), and the sampler covers the support (Σ exp(logProb) ≈ 1).
 *  (d) end-to-end: makeSmideForward(...finite budget) routes to the WASM backing
 *      and its getLogForward()/getLogF(Lx,Ly,E) match the TS reference.
 *
 * Skipped cleanly if the WASM artifact hasn't been built (fresh checkout).
 */
import * as fs from 'fs';
import * as path from 'path';

import { TKF92JointPairHMM } from '../../tkf';
import { DenseRateMatrix } from '../../submat';
import { createDummyAlphabetMapping, Alphabet, Sequence } from '../../sequence';
import { FullEnvelope } from '../../envelope';
import {
    SmideStateIndex,
    SmideStatePath,
    forwardLikelihoodLinearSpace,
    smideForwardTracebackLinearSpace,
} from '../../smide';
import { smideProbspaceForwardTraceback } from '../../smide-probspace-traceback';
import { PairwiseAlignment } from '../../pairalign';
import { LogProfile } from '../../hmm';
import { seededRNG } from '../../rng';

const WASM_PKG = path.resolve(__dirname, '../../../rust/pkg/evolmoves.js');
const WASM_AVAILABLE = fs.existsSync(WASM_PKG);
const maybeDescribe = WASM_AVAILABLE ? describe : describe.skip;

const A = 4; // DNA
const { S, M, I, D, E } = {
    S: SmideStateIndex.SmideStateS, M: SmideStateIndex.SmideStateM,
    I: SmideStateIndex.SmideStateI, D: SmideStateIndex.SmideStateD, E: SmideStateIndex.SmideStateE,
};

maybeDescribe('SMIDE linear-space WASM parity', () => {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    let mod: any;
    let makeSmideForward: typeof import('../smide-wasm').makeSmideForward;

    beforeAll(async () => {
        const loader = await import('../wasm-loader');
        mod = loader.getWasmModuleSync();
        makeSmideForward = (await import('../smide-wasm')).makeSmideForward;
    });

    function makeHMM(t: number): TKF92JointPairHMM {
        const dna: Alphabet = ['A', 'C', 'G', 'T'];
        const mapping = createDummyAlphabetMapping(dna);
        const sub = new DenseRateMatrix(mapping);
        for (let i = 0; i < A; i++)
            for (let j = 0; j < A; j++)
                if (i !== j) sub.setRate(i, j, 0.1);
        sub.setNegativeDiagonal();
        return new TKF92JointPairHMM({ sub, indel: { lambda: 0.1, mu: 0.105, r: 0.5 } }, t);
    }

    function delta(syms: Sequence): LogProfile {
        return syms.map((s) => { const r = new Array(A).fill(-Infinity); r[s] = 0; return r; });
    }

    function packFlat(hmm: TKF92JointPairHMM, xProf: LogProfile, yProf: LogProfile) {
        const tLog = hmm.getLogTransitionMatrix();
        const logTrans = new Float64Array(25);
        for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) logTrans[i * 5 + j] = tLog[i][j];
        const logEmit = hmm.getLogEmissionFunction();
        const logSub = new Float64Array(A * A);
        for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) logSub[i * A + j] = logEmit(M, i, j);
        const logIns = new Float64Array(A);
        const logDel = new Float64Array(A);
        for (let k = 0; k < A; k++) { logIns[k] = logEmit(I, null, k); logDel[k] = logEmit(D, k, null); }
        const x = new Float64Array(xProf.length * A);
        for (let i = 0; i < xProf.length; i++) for (let k = 0; k < A; k++) x[i * A + k] = xProf[i][k];
        const y = new Float64Array(yProf.length * A);
        for (let j = 0; j < yProf.length; j++) for (let k = 0; k < A; k++) y[j * A + k] = yProf[j][k];
        return { logTrans, logSub, logIns, logDel, x, y };
    }

    /** Independent odds-convention conditional posterior of a full S…E path —
     *  the Rust `analytic()` reference, in TS: Σ transitions + Σ_M odds − internal. */
    function condLogProb(
        pathArr: number[], xs: Sequence, ys: Sequence,
        tLog: number[][], logSub: Float64Array, logDel: Float64Array, logIns: Float64Array,
        internal: number,
    ): number {
        let i = 0, j = 0, s = 0;
        for (let k = 1; k < pathArr.length; k++) {
            const st = pathArr[k];
            s += tLog[pathArr[k - 1]][st];
            if (st === M) {
                s += logSub[xs[i] * A + ys[j]] - logDel[xs[i]] - logIns[ys[j]];
                i++; j++;
            } else if (st === I) { j++; }
            else if (st === D) { i++; }
        }
        return s - internal;
    }

    const fixtures: { name: string; xs: Sequence; ys: Sequence; t: number }[] = [
        { name: '3x3', xs: [0, 2, 1], ys: [3, 0, 1], t: 0.5 },
        { name: '4x3', xs: [0, 2, 1, 3], ys: [3, 0, 1], t: 1.0 },
        { name: '5x4', xs: [0, 1, 2, 3, 0], ys: [0, 1, 3, 2], t: 0.7 },
        { name: '2x4_lyGtLx', xs: [0, 2], ys: [3, 0, 1, 2], t: 0.9 }, // exercises traceback transpose
    ];

    test.each(fixtures)('log-Z (both conventions) matches TS on $name', ({ xs, ys, t }) => {
        const hmm = makeHMM(t);
        const xProf = delta(xs), yProf = delta(ys);
        const env = FullEnvelope(xs.length, ys.length, 5);
        const tsFull = forwardLikelihoodLinearSpace(hmm, xProf, yProf, env);
        const tsInternal = forwardLikelihoodLinearSpace(hmm, xProf, yProf, env, { internal: true });
        const f = packFlat(hmm, xProf, yProf);
        for (const budget of [Infinity, 4]) {
            const w = mod.smide_linspace_forward_full_wasm(
                f.logTrans, f.logSub, f.logIns, f.logDel, f.x, f.y, A, xs.length, ys.length, budget,
            );
            expect(w).toBeDefined();
            expect(Math.abs(w.get_log_forward() - tsFull)).toBeLessThan(1e-9);
            expect(Math.abs(w.get_internal_forward() - tsInternal)).toBeLessThan(1e-9);
            w.free?.();
        }
    });

    test.each(fixtures)('traceback matches TS path+logProb (same seed) and is self-consistent on $name', ({ xs, ys, t }) => {
        const hmm = makeHMM(t);
        const xProf = delta(xs), yProf = delta(ys);
        const env = FullEnvelope(xs.length, ys.length, 5);
        const tsInternal = forwardLikelihoodLinearSpace(hmm, xProf, yProf, env, { internal: true });
        const tLog = hmm.getLogTransitionMatrix();
        const f = packFlat(hmm, xProf, yProf);

        for (const budget of [Infinity, 4]) {
            const w = mod.smide_linspace_forward_full_wasm(
                f.logTrans, f.logSub, f.logIns, f.logDel, f.x, f.y, A, xs.length, ys.length, budget,
            );
            // WASM rng and TS rng seeded IDENTICALLY, drawn in lockstep: the WASM
            // sampler calls the JS rng once per categorical decision in the same
            // order as the TS reference, so each drawn path must coincide exactly.
            const rng = seededRNG(20260706);
            const tsRng = seededRNG(20260706);
            const distinct = new Map<string, number>();
            let maxLpDiff = 0;
            let maxPathVsTs = 0;
            const N = 400;
            for (let n = 0; n < N; n++) {
                const res = w.traceback(rng);
                const p = Array.from(res.path()) as number[];
                const lp = res.log_prob();
                res.free?.();
                expect(p[0]).toBe(S);
                expect(p[p.length - 1]).toBe(E);
                // (i) exact path + logProb parity vs the TS reference.
                const tsRes = smideForwardTracebackLinearSpace(hmm, xProf, yProf, env, tsRng, budget);
                expect(p.join('')).toBe((tsRes.path as SmideStatePath).join(''));
                maxPathVsTs = Math.max(maxPathVsTs, Math.abs(lp - tsRes.logProb));
                // (ii) independent odds-convention recompute of the sampled path.
                const recomputed = condLogProb(p, xs, ys, tLog, f.logSub, f.logDel, f.logIns, tsInternal);
                maxLpDiff = Math.max(maxLpDiff, Math.abs(lp - recomputed));
                distinct.set(p.join(''), lp);
            }
            expect(maxPathVsTs).toBeLessThan(1e-9);
            expect(maxLpDiff).toBeLessThan(1e-9);
            // Coverage: the sampled paths' masses sum to ≤1 and account for most of it.
            let total = 0;
            for (const lp of distinct.values()) total += Math.exp(lp);
            expect(total).toBeLessThanOrEqual(1 + 1e-9);
            expect(total).toBeGreaterThan(0.85);
        }
    });

    // PROBSPACE full-envelope linear-space (Part 2c): the transcendental-free WASM
    // factory `smide_probspace_linspace_forward_full_wasm` is what makeSmideForward
    // now routes a finite-budget FULL envelope to.  Its log-Z must match the TS LOG
    // reference (definitive correctness tier) to ~1e-9 — probspace ≡ log to ~1e-12 —
    // and its same-seed traceback must coincide bit-for-bit with the TS PROBSPACE
    // D&C sampler (same representation ⇒ identical draw stream).  This is the DB
    // pair the proposal kernels consume on this backing: fwd sampler + rev
    // normalizer are both probspace, so Q_used == Q_actual.
    test.each(fixtures)('PROBSPACE log-Z (both conventions) matches TS log on $name', ({ xs, ys, t }) => {
        const hmm = makeHMM(t);
        const xProf = delta(xs), yProf = delta(ys);
        const env = FullEnvelope(xs.length, ys.length, 5);
        const tsFull = forwardLikelihoodLinearSpace(hmm, xProf, yProf, env);
        const tsInternal = forwardLikelihoodLinearSpace(hmm, xProf, yProf, env, { internal: true });
        const f = packFlat(hmm, xProf, yProf);
        for (const budget of [Infinity, 4]) {
            const w = mod.smide_probspace_linspace_forward_full_wasm(
                f.logTrans, f.logSub, f.logIns, f.logDel, f.x, f.y, A, xs.length, ys.length, budget,
            );
            expect(w).toBeDefined();
            expect(Math.abs(w.get_log_forward() - tsFull)).toBeLessThan(1e-9);
            expect(Math.abs(w.get_internal_forward() - tsInternal)).toBeLessThan(1e-9);
            w.free?.();
        }
    });

    test.each(fixtures)('PROBSPACE traceback matches TS-probspace path+logProb (same seed) + self-consistent on $name', ({ xs, ys, t }) => {
        const hmm = makeHMM(t);
        const xProf = delta(xs), yProf = delta(ys);
        const env = FullEnvelope(xs.length, ys.length, 5);
        const tsInternal = forwardLikelihoodLinearSpace(hmm, xProf, yProf, env, { internal: true });
        const tLog = hmm.getLogTransitionMatrix();
        const f = packFlat(hmm, xProf, yProf);

        for (const budget of [Infinity, 4]) {
            const w = mod.smide_probspace_linspace_forward_full_wasm(
                f.logTrans, f.logSub, f.logIns, f.logDel, f.x, f.y, A, xs.length, ys.length, budget,
            );
            const rng = seededRNG(20260714);
            const tsRng = seededRNG(20260714);
            const distinct = new Map<string, number>();
            let maxLpDiff = 0;
            let maxPathVsTs = 0;
            const N = 400;
            for (let n = 0; n < N; n++) {
                const res = w.traceback(rng);
                const p = Array.from(res.path()) as number[];
                const lp = res.log_prob();
                res.free?.();
                expect(p[0]).toBe(S);
                expect(p[p.length - 1]).toBe(E);
                // Same-seed parity vs the TS PROBSPACE D&C sampler (same representation).
                const tsRes = smideProbspaceForwardTraceback(hmm, xProf, yProf, env, tsRng, budget);
                expect(p.join('')).toBe((tsRes.path as SmideStatePath).join(''));
                maxPathVsTs = Math.max(maxPathVsTs, Math.abs(lp - tsRes.logProb));
                // Independent odds-convention recompute of the sampled path.
                const recomputed = condLogProb(p, xs, ys, tLog, f.logSub, f.logDel, f.logIns, tsInternal);
                maxLpDiff = Math.max(maxLpDiff, Math.abs(lp - recomputed));
                distinct.set(p.join(''), lp);
            }
            expect(maxPathVsTs).toBeLessThan(1e-9);
            expect(maxLpDiff).toBeLessThan(1e-9);
            let total = 0;
            for (const lp of distinct.values()) total += Math.exp(lp);
            expect(total).toBeLessThanOrEqual(1 + 1e-9);
            expect(total).toBeGreaterThan(0.85);
        }
    });

    test('end-to-end: makeSmideForward(finite budget) routes to WASM linspace and matches TS', () => {
        const hmm = makeHMM(0.6);
        const xs: Sequence = [0, 1, 2, 3, 0, 2], ys: Sequence = [0, 2, 3, 1, 0];
        const xProf = delta(xs), yProf = delta(ys);
        const env = FullEnvelope(xs.length, ys.length, 5);
        const tsFull = forwardLikelihoodLinearSpace(hmm, xProf, yProf, env);
        const tsInternal = forwardLikelihoodLinearSpace(hmm, xProf, yProf, env, { internal: true });
        const guide = new PairwiseAlignment([], xs.length, ys.length); // unused for full envelope (K=Infinity)
        const fwd = makeSmideForward(hmm, xProf, yProf, guide, Infinity, null, 4);
        expect(Math.abs(fwd.getLogForward() - tsFull)).toBeLessThan(1e-9);
        expect(Math.abs(fwd.getLogF(xs.length, ys.length, E) - tsInternal)).toBeLessThan(1e-9);
        // Interior reads must throw (linear-memory contract).
        expect(() => fwd.getLogF(1, 1, M)).toThrow();
        // A traceback samples a valid, self-consistent path.
        const rng = seededRNG(7);
        const res = fwd.traceback(rng);
        expect(res.path[0]).toBe(S);
        expect(res.path[res.path.length - 1]).toBe(E);
        fwd.free?.();
    });
});
