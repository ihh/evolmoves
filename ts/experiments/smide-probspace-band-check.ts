/**
 * Head-to-head perf: LOG-SPACE band-compact Forward ({@link SmideForwardBandCompact}) vs the
 * rescaled PROBABILITY-SPACE band Forward ({@link smideProbspaceBandLogForward}) at protein
 * scale with a realistic band width around a guide alignment.
 *
 * Both compute the identical enveloped Forward likelihood (the parity gate lives in
 * `ts/__tests__/smide-probspace-band.test.ts`); this quantifies the speedup from moving the
 * per-cell M/I/D recurrence + match emission out of log-space (per-cell `logSumExp` +
 * `logSumExp` over the alphabet) into pure mul-add.
 *
 * Run: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/smide-probspace-band-check.ts
 */
import * as fs from 'fs';
import { SmideForwardBandCompact } from '../smide';
import { smideProbspaceBandLogForward } from '../smide-probspace-band';
import { TKF92JointPairHMM, TKF92Params } from '../tkf';
import { denseRateMatrixFromJSON } from '../submat';
import { PairwiseAlignment } from '../pairalign';
import { MakeEnvelope } from '../history';
import { LogProfile } from '../felsenstein';
import { seededRNG } from '../rng';

const lg = JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json', 'utf8'));
const params: TKF92Params = { sub: denseRateMatrixFromJSON(lg), indel: { lambda: 0.02, mu: 0.021, r: 0.5 } };

// Soft (realistic CLV-style) protein PSWM.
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
    while (i < Lx && j < Ly) {
        const r = rng();
        if (r < 0.7) { pairs.push([i, j]); i++; j++; }
        else if (r < 0.85) { i++; }
        else { j++; }
    }
    return new PairwiseAlignment(pairs, Lx, Ly);
}

const A = 20;
console.log('protein (LG), banded envelope around a guide (K = band width). Both compute the same logZ.\n');
console.log('  L    K     |Δ|       log(ms)   prob(ms)   speedup');
console.log('  ---------------------------------------------------');
for (const [L, K] of [[80, 16], [120, 20], [159, 24], [159, 40], [300, 32]] as Array<[number, number]>) {
    const hmm = new TKF92JointPairHMM(params, 0.5);
    const rng = seededRNG(L * 13 + K);
    const xs = Array.from({ length: L }, () => Math.floor(rng() * A));
    const ys = Array.from({ length: L }, () => Math.floor(rng() * A));
    const x = softPSWM(xs, A, 7), y = softPSWM(ys, A, 13);
    const guide = indelGuide(L, L, 5000 + K);
    const env = MakeEnvelope(L, L, hmm, guide, K, null);

    const logRef = new SmideForwardBandCompact(hmm, x, y, env).getLogForward();
    const probRef = smideProbspaceBandLogForward(hmm, x, y, env);
    const delta = Math.abs(logRef - probRef);

    const nrep = L <= 120 ? 60 : 30;
    // warm up
    for (let r = 0; r < 5; r++) { new SmideForwardBandCompact(hmm, x, y, env).getLogForward(); smideProbspaceBandLogForward(hmm, x, y, env); }
    let t0 = performance.now();
    for (let r = 0; r < nrep; r++) new SmideForwardBandCompact(hmm, x, y, env).getLogForward();
    const tLog = (performance.now() - t0) / nrep;
    t0 = performance.now();
    for (let r = 0; r < nrep; r++) smideProbspaceBandLogForward(hmm, x, y, env);
    const tProb = (performance.now() - t0) / nrep;

    console.log(`  ${String(L).padStart(3)}  ${String(K).padStart(3)}   ${delta.toExponential(2)}   ${tLog.toFixed(3).padStart(7)}   ${tProb.toFixed(3).padStart(7)}    ${(tLog / tProb).toFixed(2)}x`);
}
