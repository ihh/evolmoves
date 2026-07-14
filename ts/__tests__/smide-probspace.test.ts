/**
 * Parity gate: the rescaled probability-space SMIDE Forward (`smideProbspaceLogForward`) equals the
 * log-space reference (`SmideForwardMatrix.getLogForward`) to ~machine precision, across DNA + protein,
 * a range of lengths, gapped/degenerate profiles, and the empty-sequence corners.  The probspace kernel
 * is the fast path (3-8× fewer transcendentals — see doc/findings/kernel-perf-profile-2026-07-13.md);
 * this pins that it is numerically identical to the log-space golden.
 */
import { SmideForwardMatrix, forwardLikelihoodLinearSpace } from '../smide';
import { smideProbspaceLogForward, smideProbspaceLogForwardLinear } from '../smide-probspace';
import { TKF92JointPairHMM } from '../tkf';
import { FullEnvelope } from '../envelope';
import { denseRateMatrixFromJSON, DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import * as fs from 'fs';
import * as path from 'path';

function rng(seed: number) { let s = seed >>> 0; return () => { s = (1103515245 * s + 12345) >>> 0; return s / 0x100000000; }; }
function randProfile(L: number, A: number, seed: number): number[][] {
    const r = rng(seed); const out: number[][] = [];
    for (let i = 0; i < L; i++) { const v = Array.from({ length: A }, () => r() + 0.02); const z = v.reduce((a, b) => a + b, 0); out.push(v.map(x => Math.log(x / z))); }
    return out;
}
const oneHot = (idx: number, A: number) => { const r = new Array(A).fill(-Infinity); r[idx] = 0; return r; };

function dnaParams() {
    const m = new DenseRateMatrix(createDummyAlphabetMapping(['A', 'C', 'G', 'T']));
    const ex = [[0, 1, 0.3, 0.4], [1, 0, 0.5, 0.2], [0.3, 0.5, 0, 0.9], [0.4, 0.2, 0.9, 0]];
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, ex[i][j] * 0.25);
    m.setNegativeDiagonal();
    return { sub: m, indel: { lambda: 0.06, mu: 0.065, r: 0.4 } } as never;
}
const lg = JSON.parse(fs.readFileSync(path.join(__dirname, '__data__/lg.json'), 'utf8'));
const protParams = { sub: denseRateMatrixFromJSON(lg), indel: { lambda: 0.02, mu: 0.021, r: 0.5 } } as never;

describe('probspace SMIDE Forward == log-space getLogForward (machine precision)', () => {
    for (const [name, params, A] of [['DNA', dnaParams(), 4], ['protein', protParams, 20]] as const) {
        for (const t of [0.05, 0.3, 1.2]) {
            const hmm = new TKF92JointPairHMM(params, t);
            for (const [Lx, Ly] of [[1, 1], [3, 5], [40, 40], [80, 60], [159, 159]] as [number, number][]) {
                test(`${name} t=${t} ${Lx}x${Ly} soft profiles`, () => {
                    const x = randProfile(Lx, A, Lx * 7 + 1), y = randProfile(Ly, A, Ly * 13 + 2);
                    const env = FullEnvelope(Lx, Ly, hmm.getLogTransitionMatrix().length);
                    const ref = new SmideForwardMatrix(hmm, x, y, env).getLogForward();
                    expect(Math.abs(ref - smideProbspaceLogForward(hmm, x, y, env))).toBeLessThan(1e-9);          // full-matrix
                    expect(Math.abs(ref - smideProbspaceLogForwardLinear(hmm, x, y, env))).toBeLessThan(1e-9);   // linear-space
                    // internal (odds-convention) form matches too
                    const refI = forwardLikelihoodLinearSpace(hmm, x, y, env, { internal: true });
                    expect(Math.abs(refI - smideProbspaceLogForwardLinear(hmm, x, y, env, { internal: true }))).toBeLessThan(1e-9);
                });
            }
            test(`${name} t=${t} one-hot (degenerate) + empty corner`, () => {
                const x = [oneHot(0, A), oneHot(1 % A, A), oneHot(2 % A, A)];
                const y = [oneHot(1 % A, A), oneHot(0, A)];
                const env = FullEnvelope(x.length, y.length, hmm.getLogTransitionMatrix().length);
                expect(Math.abs(new SmideForwardMatrix(hmm, x, y, env).getLogForward() - smideProbspaceLogForward(hmm, x, y, env))).toBeLessThan(1e-9);
                // empty x, non-empty y (all-insert)
                const e0 = FullEnvelope(0, y.length, hmm.getLogTransitionMatrix().length);
                expect(Math.abs(new SmideForwardMatrix(hmm, [], y, e0).getLogForward() - smideProbspaceLogForward(hmm, [], y, e0))).toBeLessThan(1e-9);
                // both empty
                const ee = FullEnvelope(0, 0, hmm.getLogTransitionMatrix().length);
                expect(Math.abs(new SmideForwardMatrix(hmm, [], [], ee).getLogForward() - smideProbspaceLogForward(hmm, [], [], ee))).toBeLessThan(1e-9);
            });
        }
    }
});
