/**
 * Head-to-head perf: LOG-SPACE linear-space stochastic Forward traceback
 * ({@link smideForwardTracebackLinearSpace}) vs the rescaled PROBABILITY-SPACE traceback
 * ({@link smideProbspaceForwardTraceback}) at protein scale — the alignment SAMPLING path.
 *
 * Both sample from the identical conditional posterior (the SAME-SEED path-parity gate lives in
 * `ts/__tests__/smide-probspace-traceback.test.ts`); this quantifies the ms/call speedup from
 * moving the strip/subrect M/I/D recurrence + per-cell match emission out of log-space (per-cell
 * `logSumExp` over the M/I/D predecessors + `logSumExp` over the alphabet) into pure mul-add.
 *
 * Run: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/smide-probspace-traceback-check.ts
 */
import * as fs from 'fs';
import { smideForwardTracebackLinearSpace, SmidePairHMM } from '../smide';
import { smideProbspaceForwardTraceback } from '../smide-probspace-traceback';
import { TKF92JointPairHMM, TKF92Params } from '../tkf';
import { denseRateMatrixFromJSON } from '../submat';
import { PairwiseAlignment } from '../pairalign';
import { MakeEnvelope } from '../history';
import { LogProfile } from '../felsenstein';
import { seededRNG, mersenneTwisterRNG } from '../rng';
import { FullEnvelope } from '../envelope';

const lg = JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json', 'utf8'));
const params: TKF92Params = { sub: denseRateMatrixFromJSON(lg), indel: { lambda: 0.02, mu: 0.021, r: 0.5 } };

function softPSWM(symbols: number[], A: number, sd: number): LogProfile {
    let s = sd >>> 0;
    return symbols.map((dom) => {
        const probs = new Array<number>(A); let tot = 0;
        for (let k = 0; k < A; k++) { s = (s * 1103515245 + 12345) & 0x7fffffff; const w = (k === dom ? 4 : 0) + 0.05 + (s % 1000) / 1000; probs[k] = w; tot += w; }
        return probs.map((w) => Math.log(w / tot));
    });
}
function indelGuide(Lx: number, Ly: number, seed: number): PairwiseAlignment {
    const rng = seededRNG(seed);
    const pairs: [number, number][] = [];
    let i = 0, j = 0;
    while (i < Lx && j < Ly) { const r = rng(); if (r < 0.7) { pairs.push([i, j]); i++; j++; } else if (r < 0.85) { i++; } else { j++; } }
    return new PairwiseAlignment(pairs, Lx, Ly);
}

const A = 20;

function bench(label: string, L: number, K: number | null, budget: number) {
    const hmm = new TKF92JointPairHMM(params, 0.5) as unknown as SmidePairHMM;
    const rng = seededRNG(L * 13 + (K ?? 999));
    const xs = Array.from({ length: L }, () => Math.floor(rng() * A));
    const ys = Array.from({ length: L }, () => Math.floor(rng() * A));
    const x = softPSWM(xs, A, 7), y = softPSWM(ys, A, 13);
    const N = (hmm as SmidePairHMM).getLogTransitionMatrix().length;
    const env = K === null ? FullEnvelope(L, L, N) : MakeEnvelope(L, L, hmm as unknown as import('../hmm').PairHMM, indelGuide(L, L, 5000 + K), K, null);

    // parity spot-check + warm up
    let dMax = 0;
    for (let s = 1; s <= 10; s++) {
        const a = smideForwardTracebackLinearSpace(hmm, x, y, env, mersenneTwisterRNG(s), budget);
        const b = smideProbspaceForwardTraceback(hmm, x, y, env, mersenneTwisterRNG(s), budget);
        dMax = Math.max(dMax, Math.abs(a.logProb - b.logProb));
    }
    const nrep = L <= 120 ? 40 : 20;
    let t0 = performance.now();
    for (let r = 0; r < nrep; r++) smideForwardTracebackLinearSpace(hmm, x, y, env, mersenneTwisterRNG(r + 100), budget);
    const tLog = (performance.now() - t0) / nrep;
    t0 = performance.now();
    for (let r = 0; r < nrep; r++) smideProbspaceForwardTraceback(hmm, x, y, env, mersenneTwisterRNG(r + 100), budget);
    const tProb = (performance.now() - t0) / nrep;

    console.log(`  ${label.padEnd(26)} L=${String(L).padStart(3)} ${(K === null ? 'full' : 'K=' + K).padStart(6)} bud=${String(budget).padStart(6)}  Δlp=${dMax.toExponential(1)}  log=${tLog.toFixed(3).padStart(7)}ms prob=${tProb.toFixed(3).padStart(7)}ms  ${(tLog / tProb).toFixed(2)}x`);
}

console.log('protein (LG) linear-space stochastic Forward TRACEBACK — log-space vs probspace (both sample the same posterior).\n');
console.log('  budget=Infinity → single whole-rect base case; small budget → Hirschberg cut recursion.\n');
bench('whole-rect base case', 80, null, Infinity);
bench('whole-rect base case', 120, null, Infinity);
bench('whole-rect base case', 159, null, Infinity);
bench('whole-rect base case', 300, null, Infinity);
console.log('');
bench('cut recursion', 120, null, 4096);
bench('cut recursion', 159, null, 4096);
bench('cut recursion', 300, null, 4096);
console.log('');
bench('banded whole-rect', 159, 24, Infinity);
bench('banded cut recursion', 300, 32, 4096);
