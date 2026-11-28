/**
 * WebGPU parity for the FSA pair-HMM linear-space (Hirschberg) VITERBI.
 *
 * Compares `pairViterbiLinearSpaceWgsl` (GPU strips + CPU Hirschberg) against
 * the f64 reference `pairViterbi` from ts/fsa/viterbi_sl.ts.  Checks, per case:
 *   1. |gpu.logJoint − cpu.logJoint| < 1e-2  (f32 strip accuracy)
 *   2. the GPU alignment, RE-SCORED under the f64 model, is optimal
 *      (≥ cpu.logJoint − 1e-4) — robust to f32 tie-breaking on the crossing
 *   3. on small fixtures, the alignment columns match exactly
 * A small `budgetCells` forces the D&C recursion (multiple GPU strip cuts).
 *
 * Run: node --import tsx ts/webgpu/scripts/run-fsa-viterbi-parity.ts
 */
import '../../wasm/node-preload';  // FIRST: WASM loadable under ESM on any Node (ts/wasm/node-preload.ts)
import { buildPairHMMParams, PairHMMParams } from '../../fsa/pair_fb';
import { pairViterbi } from '../../fsa/viterbi_sl';
import { pairViterbiLinearSpaceWgsl } from '../dispatchers/fsa-viterbi';
import { tryGetHost, releaseHost } from '../host';

const S = 0, M = 1, I = 2, D = 3, E = 4;

/** Reversible non-uniform DNA Q (generic ⇒ no ties ⇒ unique optimal path). */
function reversibleQ(): { Q: number[][]; pi: number[] } {
    const pi = [0.27, 0.21, 0.33, 0.19];
    const exch = [[0, 1.3, 0.7, 0.9], [1.3, 0, 1.1, 0.5], [0.7, 1.1, 0, 1.7], [0.9, 0.5, 1.7, 0]];
    const Q: number[][] = Array.from({ length: 4 }, () => Array(4).fill(0));
    for (let a = 0; a < 4; a++) {
        let rs = 0;
        for (let b = 0; b < 4; b++) if (a !== b) { Q[a][b] = exch[a][b] * pi[b]; rs += Q[a][b]; }
        Q[a][a] = -rs;
    }
    return { Q, pi };
}

/** f64 log-probability of an alignment (columns) under the model — used to
 *  prove the GPU's path is optimal regardless of f32 crossing tie-breaks. */
function scoreAlignment(X: number[], Y: number[], params: PairHMMParams, columns: { a?: number; b?: number }[]): number {
    const lc = params.chi.map(r => r.map(v => v > 0 ? Math.log(v) : -Infinity));
    let prev = S, total = 0;
    for (const col of columns) {
        let s: number;
        if (col.a !== undefined && col.b !== undefined) { s = M; total += lc[prev][M] + Math.log(params.pi[X[col.a]] * params.P[X[col.a]][Y[col.b]]); }
        else if (col.b !== undefined) { s = I; total += lc[prev][I] + Math.log(params.pi[Y[col.b]]); }
        else { s = D; total += lc[prev][D] + Math.log(params.pi[X[col.a!]]); }
        prev = s;
    }
    total += lc[prev][E];
    return total;
}

function lcg(seed: number): () => number {
    let s = seed >>> 0;
    return () => { s = (1664525 * s + 1013904223) >>> 0; return s / 4294967296; };
}
function randSeq(rng: () => number, len: number): number[] {
    const a: number[] = []; for (let k = 0; k < len; k++) a.push(Math.floor(rng() * 4)); return a;
}
function colsEqual(a: { a?: number; b?: number }[], b: { a?: number; b?: number }[]): boolean {
    if (a.length !== b.length) return false;
    for (let k = 0; k < a.length; k++) if ((a[k].a ?? -1) !== (b[k].a ?? -1) || (a[k].b ?? -1) !== (b[k].b ?? -1)) return false;
    return true;
}

interface Case { name: string; X: number[]; Y: number[]; tau: number; checkCols: boolean; }
const { Q, pi } = reversibleQ();
const r1 = lcg(7), r2 = lcg(23), r3 = lcg(101);
const CASES: Case[] = [
    { name: 'small_identical', X: [0, 1, 2, 3, 0, 2], Y: [0, 1, 2, 3, 0, 2], tau: 0.3, checkCols: true },
    { name: 'small_diverged', X: [0, 1, 2, 3, 0, 2, 1, 3, 0], Y: [3, 0, 2, 1, 0, 2, 3, 1], tau: 1.0, checkCols: true },
    { name: 'medium_dna', X: randSeq(r1, 40), Y: randSeq(r1, 34), tau: 0.5, checkCols: true },
    { name: 'long_dna_a', X: randSeq(r2, 220), Y: randSeq(r2, 190), tau: 0.4, checkCols: false },
    { name: 'long_dna_b', X: randSeq(r3, 300), Y: randSeq(r3, 120), tau: 1.1, checkCols: false },
];

const LAMBDA = 0.03, MU = 0.034, R = 0.55;
const ATOL_LOGJOINT = 1e-2;   // f32 strip accuracy
const REOPT_TOL = 1e-4;       // GPU path must re-score within this of the optimum

async function main(): Promise<void> {
    const host = await tryGetHost();
    if (!host) {
        console.log('[fsa-viterbi parity] no WebGPU adapter — skipping');
        process.exitCode = 0;
        return;
    }
    let failed = 0;
    for (const c of CASES) {
        const params = buildPairHMMParams({ lambda: LAMBDA, mu: MU, r: R, tau: c.tau, Qsub: Q, pi });
        const cpu = pairViterbi(c.X, c.Y, params);
        // budgetCells small ⇒ exercise the D&C recursion (many GPU strip cuts).
        const gpu = await pairViterbiLinearSpaceWgsl(c.X, c.Y, params, { budgetCells: 4 * (c.Y.length + 1) });
        if (!gpu) { console.error(`[${c.name}] GPU returned null`); failed++; continue; }

        const dLog = Math.abs(gpu.logJoint - cpu.logJoint);
        const gpuRescored = scoreAlignment(c.X, c.Y, params, gpu.columns);
        const optGap = cpu.logJoint - gpuRescored;          // ≥ 0; 0 ⇒ GPU path optimal
        const colsOk = !c.checkCols || colsEqual(gpu.columns, cpu.columns);
        const ok = dLog < ATOL_LOGJOINT && optGap < REOPT_TOL && colsOk;
        const lab = ok ? 'OK ' : 'FAIL';
        console.log(`[${lab}] ${c.name.padEnd(16)} |ΔlogJoint|=${dLog.toExponential(1)}  optGap=${optGap.toExponential(1)}  cols(${gpu.columns.length})=${c.checkCols ? (colsOk ? 'match' : 'DIFFER') : 'n/a'}`);
        if (!ok) failed++;
    }
    releaseHost();
    if (failed > 0) { console.error(`\n${failed} case(s) failed`); process.exitCode = 1; }
    // ⚠ PASS sentinel: `scripts/test-gpu.sh` judges by the printed verdict, not the exit code.
    else { console.log('\nPASS run-fsa-viterbi-parity: all cases pass'); process.exitCode = 0; }
}

main().catch(e => { console.error(e); process.exitCode = 2; });
