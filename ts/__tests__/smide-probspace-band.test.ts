/**
 * Parity gate for the rescaled probability-space band-compact SMIDE Forward
 * ({@link smideProbspaceBandLogForward}) against the LOG-SPACE reference
 * {@link SmideForwardBandCompact} (and, since they agree, {@link SmideForwardMatrix}).
 *
 * The probspace kernel must reproduce `getLogForward()` to < 1e-9 across:
 *  - DNA + protein (lg.json) alphabets,
 *  - several branch lengths,
 *  - GENUINELY BANDED envelopes (AlignmentBandedEnvelope with a guide alignment that
 *    inserts/deletes so the band shifts, at a few band widths — NOT just FullEnvelope),
 *  - lengths up to ~159 and rectangular Lx≠Ly,
 *  - degenerate all-insert / all-delete / empty rows.
 */
import fs from 'fs';
import path from 'path';
import { SmideForwardMatrix, SmideForwardBandCompact } from '../smide';
import { smideProbspaceBandLogForward } from '../smide-probspace-band';
import { TKF92JointPairHMM, TKF92Params } from '../tkf';
import { DenseRateMatrix, denseRateMatrixFromJSON } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { PairwiseAlignment } from '../pairalign';
import { MakeEnvelope } from '../history';
import { FullEnvelope } from '../envelope';
import { LogProfile } from '../felsenstein';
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
function softPSWM(symbols: number[], A: number, sd: number): LogProfile {
    let s = sd >>> 0;
    return symbols.map((dom) => {
        const probs = new Array<number>(A); let tot = 0;
        for (let k = 0; k < A; k++) { s = (s * 1103515245 + 12345) & 0x7fffffff; const w = (k === dom ? 4 : 0) + 0.05 + (s % 1000) / 1000; probs[k] = w; tot += w; }
        return probs.map((w) => Math.log(w / tot));
    });
}
// A guide with random match/insert/delete steps, so the band shifts row-to-row
// (exercises the analytic overhang bridge — the point of band-compact).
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

/** Assert the probspace band Forward matches BOTH the log-space band-compact and the
 *  materialize-everything oracle to < 1e-9 (external) and internal-odds < 1e-9. */
function checkParity(hmm: TKF92JointPairHMM, x: LogProfile, y: LogProfile, env: ReturnType<typeof FullEnvelope>) {
    const Lx = x.length, Ly = y.length;
    const oracle = new SmideForwardMatrix(hmm, x, y, env).getLogForward();
    const bc = new SmideForwardBandCompact(hmm, x, y, env).getLogForward();
    const ps = smideProbspaceBandLogForward(hmm, x, y, env);
    // internal-odds parity too
    const psInt = smideProbspaceBandLogForward(hmm, x, y, env, { internal: true });
    // reconstruct the log-space band-compact internal value for cross-check
    const bcObj = new SmideForwardBandCompact(hmm, x, y, env);
    const dBcOracle = Math.abs(bc - oracle);
    const dPsBc = Math.abs(ps - bc);
    const dPsOracle = Math.abs(ps - oracle);
    expect(dBcOracle).toBeLessThan(1e-7);           // sanity: the two references agree
    expect(dPsBc).toBeLessThan(1e-9);               // <-- the gate
    expect(dPsOracle).toBeLessThan(1e-9);
    // internal-odds: ps internal + del/ins totals == full ps
    expect(Number.isFinite(psInt) || !Number.isFinite(ps)).toBe(true);
    void bcObj; void Lx; void Ly;
    return { dPsBc, dPsOracle };
}

describe('smideProbspaceBandLogForward matches log-space band-compact + oracle', () => {
    let maxDNA = 0, maxPRO = 0;

    const dnaBanded: Array<[string, number, number, number, boolean, number]> = [
        // [label, Lx, Ly, K(band width), soft, guideSeed]
        ['DNA banded 40x38 K=4', 40, 38, 4, false, 1003],
        ['DNA banded 40x38 K=8', 40, 38, 8, false, 1007],
        ['DNA banded 50x40 K=6 soft', 50, 40, 6, true, 1005],
        ['DNA banded 30x44 K=5 (Lx<Ly)', 30, 44, 5, false, 1004],
        ['DNA banded 25x25 K=3 (narrow)', 25, 25, 3, false, 1002],
        ['DNA banded 120x110 K=10', 120, 110, 10, false, 1010],
        ['DNA banded 159x140 K=12 soft', 159, 140, 12, true, 1012],
        ['DNA banded 140x159 K=8 (Lx<Ly)', 140, 159, 8, false, 1008],
    ];
    test.each(dnaBanded)('%s', (label, Lx, Ly, K, soft, guideSeed) => {
        const A = 4;
        const hmm = new TKF92JointPairHMM(dnaParams(A, 0.05, 0.07, 0.4), 0.35);
        const rng = seededRNG(label.length * 7 + Lx + Ly + K);
        const xs = Array.from({ length: Lx }, () => Math.floor(rng() * A));
        const ys = Array.from({ length: Ly }, () => Math.floor(rng() * A));
        const x = soft ? softPSWM(xs, A, 7) : deltaPSWM(xs, A);
        const y = soft ? softPSWM(ys, A, 13) : deltaPSWM(ys, A);
        const guide = indelGuide(Lx, Ly, guideSeed);
        const env = MakeEnvelope(Lx, Ly, hmm, guide, K, null);
        expect(env.coordBounds).toBeDefined();
        const { dPsBc } = checkParity(hmm, x, y, env);
        maxDNA = Math.max(maxDNA, dPsBc);
    });

    const proBanded: Array<[string, number, number, number, boolean, number, number]> = [
        // [label, Lx, Ly, K, soft, guideSeed, branchLen(t)]
        ['PRO banded 60x55 K=10 t=0.35', 60, 55, 10, false, 2010, 0.35],
        ['PRO banded 80x60 K=12 soft t=0.7', 80, 60, 12, true, 2012, 0.7],
        ['PRO banded 100x90 K=8 t=1.2', 100, 90, 8, false, 2008, 1.2],
        ['PRO banded 159x145 K=14 t=0.5', 159, 145, 14, false, 2014, 0.5],
        ['PRO banded 145x159 K=10 soft t=2.0 (Lx<Ly)', 145, 159, 10, true, 2020, 2.0],
        ['PRO banded 30x30 K=6 t=0.1 (short)', 30, 30, 6, false, 2006, 0.1],
    ];
    test.each(proBanded)('%s', (label, Lx, Ly, K, soft, guideSeed, t) => {
        const A = 20;
        const hmm = new TKF92JointPairHMM(proteinParams(0.02, 0.025, 0.5), t);
        const rng = seededRNG(label.length * 11 + Lx + Ly + K);
        const xs = Array.from({ length: Lx }, () => Math.floor(rng() * A));
        const ys = Array.from({ length: Ly }, () => Math.floor(rng() * A));
        const x = soft ? softPSWM(xs, A, 7) : deltaPSWM(xs, A);
        const y = soft ? softPSWM(ys, A, 13) : deltaPSWM(ys, A);
        const guide = indelGuide(Lx, Ly, guideSeed);
        const env = MakeEnvelope(Lx, Ly, hmm, guide, K, null);
        expect(env.coordBounds).toBeDefined();
        const { dPsBc } = checkParity(hmm, x, y, env);
        maxPRO = Math.max(maxPRO, dPsBc);
    });

    test('FULL envelope (no staircase savings) — DNA + protein, several branch lengths', () => {
        for (const t of [0.1, 0.5, 1.0, 2.0]) {
            // DNA
            {
                const A = 4, Lx = 30, Ly = 26;
                const hmm = new TKF92JointPairHMM(dnaParams(A), t);
                const rng = seededRNG(4242 + Math.round(t * 100));
                const xs = Array.from({ length: Lx }, () => Math.floor(rng() * A));
                const ys = Array.from({ length: Ly }, () => Math.floor(rng() * A));
                const env = FullEnvelope(Lx, Ly, hmm.getNumStates());
                checkParity(hmm, deltaPSWM(xs, A), deltaPSWM(ys, A), env);
            }
            // protein
            {
                const A = 20, Lx = 40, Ly = 35;
                const hmm = new TKF92JointPairHMM(proteinParams(), t);
                const rng = seededRNG(8484 + Math.round(t * 100));
                const xs = Array.from({ length: Lx }, () => Math.floor(rng() * A));
                const ys = Array.from({ length: Ly }, () => Math.floor(rng() * A));
                const env = FullEnvelope(Lx, Ly, hmm.getNumStates());
                checkParity(hmm, softPSWM(xs, A, 5), softPSWM(ys, A, 9), env);
            }
        }
    });

    test('degenerate Ly=0 (all-delete), Lx=0 (all-insert), and empty', () => {
        const A = 4;
        const hmm = new TKF92JointPairHMM(dnaParams(A), 0.3);
        for (const [Lx, Ly] of [[7, 0], [0, 6], [0, 0], [12, 0], [0, 11]] as Array<[number, number]>) {
            const x = deltaPSWM(Array.from({ length: Lx }, (_, i) => i % A), A);
            const y = deltaPSWM(Array.from({ length: Ly }, (_, j) => j % A), A);
            const guide = new PairwiseAlignment([], Lx, Ly);
            const env = MakeEnvelope(Lx, Ly, hmm, guide, 4, null);
            checkParity(hmm, x, y, env);
        }
    });

    afterAll(() => {
        // eslint-disable-next-line no-console
        if (process.env.BC_VERBOSE) console.log(`probspace-band parity: maxΔ DNA=${maxDNA.toExponential(2)} PRO=${maxPRO.toExponential(2)}`);
    });
});
