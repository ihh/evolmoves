/**
 * Parity gate for the ENVELOPE-AWARE rescaled-probspace full Forward matrix
 * ({@link buildProbspaceForwardMatrixEnveloped}) — the retain-cell probspace backing the CPU
 * TS-fallback dispatch uses for BANDED / LOCAL / MINIMAL-realign envelopes (Window 3 band swap).
 *
 * It must reproduce the log-space {@link SmideForwardMatrix} — the canonical `visits()`-convention
 * reference — to ~machine precision, in BOTH:
 *  - the scalar log-Forward (`getLogForward()` and the internal odds normalizer), AND
 *  - the stochastic traceback (bit-identical PATH for the same rng, via the shared `smideTraceback`
 *    walk over the retained probspace F) — the detailed-balance-critical property (sampler +
 *    normalizer come from ONE matrix, so `Q_used == Q_actual`).
 */
import fs from 'fs';
import path from 'path';
import { SmideForwardMatrix, smideTraceback } from '../smide';
import { makeSmideForward, wasmAvailable } from '../wasm/smide-wasm';
import { buildProbspaceForwardMatrixEnveloped } from '../smide-probspace';
import { TKF92JointPairHMM, TKF92Params } from '../tkf';
import { DenseRateMatrix, denseRateMatrixFromJSON } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { PairwiseAlignment } from '../pairalign';
import { MakeEnvelope, PairwiseEnvelopeCoordinates } from '../history';
import { LogProfile } from '../felsenstein';
import { AlignmentEnvelope } from '../envelope';
import { seededRNG } from '../rng';

const lgJson = JSON.parse(fs.readFileSync(path.join(__dirname, '__data__', 'lg.json'), 'utf-8'));

function dnaParams(A: number, lambda = 0.05, mu = 0.07, r = 0.4): TKF92Params {
    const alphabet = Array.from({ length: A }, (_, i) => String.fromCharCode(65 + i));
    const mapping = createDummyAlphabetMapping(alphabet);
    const rate = new DenseRateMatrix(mapping);
    for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) rate.setRate(i, j, 1 / A);
    rate.setNegativeDiagonal();
    return { sub: rate, indel: { lambda, mu, r } };
}
function proteinParams(lambda = 0.02, mu = 0.025, r = 0.5): TKF92Params {
    return { sub: denseRateMatrixFromJSON(lgJson), indel: { lambda, mu, r } };
}
function deltaPSWM(symbols: number[], A: number): LogProfile {
    return symbols.map((s) => { const r = new Array(A).fill(-Infinity); r[s] = 0; return r; });
}
function randSeq(len: number, A: number, seed: number): number[] {
    const rng = seededRNG(seed);
    return Array.from({ length: len }, () => Math.floor(rng() * A));
}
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

/** Enveloped-probspace getLogF closure (mirrors ProbspaceBackedForward). */
function makeGetLogF(m: ReturnType<typeof buildProbspaceForwardMatrixEnveloped>, Lx: number, Ly: number) {
    return (i: number, j: number, s: number): number => {
        if (s === 4) return (i === Lx && j === Ly) ? m.logForwardInternal : -Infinity;   // E
        if (s === 0) return (i === 0 && j === 0) ? 0 : -Infinity;                          // S
        const p = m.F[i][j][s - 1];
        return p > 0 ? Math.log(p) + m.cumScale[i] : -Infinity;
    };
}

/** Full parity check on one (hmm, x, y, env) case: scalar + internal + traceback path. */
function checkEnvParity(
    hmm: TKF92JointPairHMM, x: LogProfile, y: LogProfile, env: AlignmentEnvelope, seed: number,
): { dScalar: number; dInternal: number; pathSame: boolean } {
    const Lx = x.length, Ly = y.length;
    const oracle = new SmideForwardMatrix(hmm, x, y, env);
    const refFwd = oracle.getLogForward();
    const refInt = oracle.getLogF(Lx, Ly, 4);   // internal odds normalizer (what logAlignNodesProb divides by)

    const m = buildProbspaceForwardMatrixEnveloped(hmm, x, y, env);
    const psFwd = m.logForwardInternal + m.logDelTotal + m.logInsTotal;
    const psInt = m.logForwardInternal;

    const dScalar = Math.abs(refFwd - psFwd);
    const dInternal = Math.abs(refInt - psInt);

    // Traceback path parity: SAME rng, log-matrix walk vs probspace-matrix walk (both via smideTraceback).
    const r1 = oracle.traceback(seededRNG(9000 + seed));
    const getLogF = makeGetLogF(m, Lx, Ly);
    const r2 = smideTraceback(Lx, Ly, getLogF, hmm.getLogTransitionMatrix(), seededRNG(9000 + seed));
    const pathSame = r1.path.length === r2.path.length && r1.path.every((v: number, k: number) => v === r2.path[k]);

    expect(dScalar).toBeLessThan(1e-9);
    expect(dInternal).toBeLessThan(1e-9);
    expect(pathSame).toBe(true);
    return { dScalar, dInternal, pathSame };
}

describe('buildProbspaceForwardMatrixEnveloped matches SmideForwardMatrix (banded / local / minimal)', () => {
    const cases: Array<[string, number, number, number, boolean]> = [
        // label, Lx, Ly, bandK, protein?
        ['DNA banded 30x28 K=5', 30, 28, 5, false],
        ['DNA banded 40x40 K=8', 40, 40, 8, false],
        ['DNA banded 30x44 K=6 (Lx<Ly)', 30, 44, 6, false],
        ['PRO banded 40x36 K=8', 40, 36, 8, true],
        ['PRO banded 60x60 K=12', 60, 60, 12, true],
        ['PRO banded 36x50 K=6 (Lx<Ly)', 36, 50, 6, true],
    ];
    let maxScalar = 0, maxInt = 0;
    test.each(cases)('BANDED %s', (_label, Lx, Ly, K, protein) => {
        const A = protein ? 20 : 4;
        const params = protein ? proteinParams() : dnaParams(A);
        const hmm = new TKF92JointPairHMM(params, protein ? 0.5 : 0.3, false);
        const x = deltaPSWM(randSeq(Lx, A, 100 + Lx), A);
        const y = deltaPSWM(randSeq(Ly, A, 200 + Ly), A);
        const guide = indelGuide(Lx, Ly, 300 + Lx + Ly);
        const env = MakeEnvelope(Lx, Ly, hmm, guide, K, null);
        expect(env.coordBounds).toBeDefined();   // banded
        const { dScalar, dInternal } = checkEnvParity(hmm, x, y, env, Lx * 7 + Ly);
        maxScalar = Math.max(maxScalar, dScalar); maxInt = Math.max(maxInt, dInternal);
    });

    test.each(cases)('LOCAL %s', (_label, Lx, Ly, _K, protein) => {
        const A = protein ? 20 : 4;
        const params = protein ? proteinParams() : dnaParams(A);
        const hmm = new TKF92JointPairHMM(params, protein ? 0.5 : 0.3, false);
        const x = deltaPSWM(randSeq(Lx, A, 400 + Lx), A);
        const y = deltaPSWM(randSeq(Ly, A, 500 + Ly), A);
        const guide = indelGuide(Lx, Ly, 600 + Lx + Ly);
        // Local sub-region box: an interior rectangle (LocalAlignmentEnvelope, no coordBounds → visits path).
        const envCoords: PairwiseEnvelopeCoordinates = [
            [Math.floor(Lx * 0.2), Math.floor(Ly * 0.2)],
            [Math.floor(Lx * 0.8), Math.floor(Ly * 0.8)],
        ];
        const env = MakeEnvelope(Lx, Ly, hmm, guide, Infinity, envCoords);
        const { dScalar, dInternal } = checkEnvParity(hmm, x, y, env, Lx * 11 + Ly);
        maxScalar = Math.max(maxScalar, dScalar); maxInt = Math.max(maxInt, dInternal);
    });

    afterAll(() => {
        console.log(`[enveloped parity] max |Δscalar|=${maxScalar.toExponential(3)}  max |Δinternal|=${maxInt.toExponential(3)}`);
    });
});

// The PRODUCTION dispatch (WASM when available, else the TS probspace backing) for a banded
// envelope must match the log-space SmideForwardMatrix oracle — exercises the WASM
// smide_probspace_forward_banded_wasm factory end-to-end (marshalling + get_log_f + traceback).
describe('makeSmideForward BANDED production path matches SmideForwardMatrix', () => {
    test.each([
        ['DNA 30x28 K=5', 30, 28, 5, false],
        ['DNA 40x40 K=8', 40, 40, 8, false],
        ['PRO 40x36 K=8', 40, 36, 8, true],
        ['PRO 50x60 K=10 (Lx<Ly)', 50, 60, 10, true],
    ] as Array<[string, number, number, number, boolean]>)('%s (wasm=%s)', (_l, Lx, Ly, K, protein) => {
        const A = protein ? 20 : 4;
        const params = protein ? proteinParams() : dnaParams(A);
        const hmm = new TKF92JointPairHMM(params, protein ? 0.5 : 0.3, false);
        const x = deltaPSWM(randSeq(Lx, A, 700 + Lx), A);
        const y = deltaPSWM(randSeq(Ly, A, 800 + Ly), A);
        const guide = indelGuide(Lx, Ly, 900 + Lx + Ly);
        const env = MakeEnvelope(Lx, Ly, hmm, guide, K, null);
        const ref = new SmideForwardMatrix(hmm, x, y, env);
        const refFwd = ref.getLogForward();
        expect(Number.isFinite(refFwd)).toBe(true);

        const prod = makeSmideForward(hmm, x, y, guide, K, null);   // WASM when available, else TS probspace
        expect(prod.getLogForward()).toBeCloseTo(refFwd, 7);
        // internal odds normalizer (what logAlignNodesProb divides by)
        expect(prod.getLogF(Lx, Ly, 4)).toBeCloseTo(ref.getLogF(Lx, Ly, 4), 7);
        // traceback yields a finite-logProb valid path
        const tb = prod.traceback(seededRNG(4242));
        expect(Number.isFinite(tb.logProb)).toBe(true);
        expect(tb.path.length).toBeGreaterThan(0);
        prod.free?.();
    });

    test('wasm availability (diagnostic)', () => { expect(typeof wasmAvailable()).toBe('boolean'); });
});
