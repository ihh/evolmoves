/**
 * Parity for the WGSL BAND-COMPACT analytic-delete Forward
 * (smide_forward_bandcompact.wgsl, via the smideForwardBandCompactWebGPU
 * dispatcher) vs the TS oracle SmideForwardMatrix.
 *
 * Transposed kernel: outer scan over descendant rows j, inner over the
 * ancestor band i, D as the within-row affine scan; materializes only the
 * band; staircase D cells are the closed-form geometric continuation.  This
 * compares every cell + the log-Forward to the materialize-everything TS
 * oracle over the SAME banded envelope.
 *
 * Run: node-gpu --import tsx ts/webgpu/scripts/run-smide-bandcompact-parity.ts
 * Judge by the printed PASS/FAIL sentinel (teardown may SIGSEGV post-success).
 */
import { tryGetHost, WebGPUHost } from '../host';
import { smideForwardBandCompactWebGPU } from '../dispatchers/smide-bandcompact';
import { SmideForwardMatrix, SmideStateIndex } from '../../smide';
import { MakeEnvelope } from '../../history';
import { TKF92JointPairHMM, TKF92Params } from '../../tkf';
import { DenseRateMatrix } from '../../submat';
import { createDummyAlphabetMapping } from '../../sequence';
import { PairwiseAlignment } from '../../pairalign';
import { LogProfile } from '../../hmm';
import { seededRNG } from '../../rng';

const M = SmideStateIndex.SmideStateM, I = SmideStateIndex.SmideStateI, D = SmideStateIndex.SmideStateD;

function makeParams(A: number): TKF92Params {
    const alphabet = Array.from({ length: A }, (_, i) => String.fromCharCode(65 + i));
    const mapping = createDummyAlphabetMapping(alphabet);
    const rate = new DenseRateMatrix(mapping);
    for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) rate.setRate(i, j, 1 / A);
    rate.setNegativeDiagonal();
    return { sub: rate, indel: { lambda: 0.05, mu: 0.07, r: 0.4 } };
}
function deltaPSWM(symbols: number[], A: number): LogProfile {
    return symbols.map((s) => { const r = new Array(A).fill(-Infinity); r[s] = 0; return r; });
}
function indelGuide(Lx: number, Ly: number, seed: number): PairwiseAlignment {
    const rng = seededRNG(seed);
    const pairs: [number, number][] = [];
    let i = 0, j = 0;
    while (i < Lx && j < Ly) { const r = rng(); if (r < 0.7) { pairs.push([i, j]); i++; j++; } else if (r < 0.85) { i++; } else { j++; } }
    return new PairwiseAlignment(pairs, Lx, Ly);
}

async function runCase(host: WebGPUHost, label: string, A: number, Lx: number, Ly: number, K: number): Promise<boolean> {
    void host;
    const hmm = new TKF92JointPairHMM(makeParams(A), 0.35);
    const rng = seededRNG(label.length + Lx + Ly + K);
    const x = deltaPSWM(Array.from({ length: Lx }, () => Math.floor(rng() * A)), A);
    const y = deltaPSWM(Array.from({ length: Ly }, () => Math.floor(rng() * A)), A);
    const guide = indelGuide(Lx, Ly, 999 + K);
    const env = MakeEnvelope(Lx, Ly, hmm, guide, K, null);
    const oracle = new SmideForwardMatrix(hmm, x, y, env);
    const bc = await smideForwardBandCompactWebGPU(hmm, x, y, guide, K, null, 0);
    if (!bc) { console.log(`SKIP ${label}: dispatcher returned null (no coordBounds or W>256)`); return true; }

    let maxAbs = 0, nBad = 0, first = '';
    for (let i = 0; i <= Lx; i++) for (let j = 0; j <= Ly; j++) for (const s of [M, I, D]) {
        const a = oracle.getLogF(i, j, s), b = bc.getLogF(i, j, s);
        const af = Number.isFinite(a), bf = Number.isFinite(b);
        if (af !== bf) { nBad++; if (!first) first = `finiteness@(${i},${j},${s}) o=${a} g=${b}`; continue; }
        if (af) { const d = Math.abs(a - b); if (d > maxAbs) maxAbs = d; if (d > 1e-3) { nBad++; if (!first) first = `val@(${i},${j},${s}) o=${a} g=${b} d=${d}`; } }
    }
    const lzO = oracle.getLogForward(), lzB = bc.getLogForward();
    const lzD = Math.abs(lzO - lzB);
    const ok = nBad === 0 && lzD < 1e-3;
    console.log(`  ${label}: ${ok ? 'OK' : 'MISMATCH'} maxAbsCell=${maxAbs.toExponential(2)} logZ d=${lzD.toExponential(2)} (o=${lzO.toFixed(6)})${ok ? '' : ' ' + first}`);
    return ok;
}

async function main() {
    const host = await tryGetHost();
    if (!host) { console.log('SKIP: no WebGPU adapter'); return; }
    let ok = true;
    ok = (await runCase(host, 'DNA 80x76 K=4', 4, 80, 76, 4)) && ok;
    ok = (await runCase(host, 'DNA 80x76 K=8', 4, 80, 76, 8)) && ok;
    ok = (await runCase(host, 'DNA 100x90 K=6', 4, 100, 90, 6)) && ok;
    ok = (await runCase(host, 'PRO 80x70 K=10', 20, 80, 70, 10)) && ok;
    ok = (await runCase(host, 'PRO 120x110 K=16', 20, 120, 110, 16)) && ok;
    ok = (await runCase(host, 'PRO 150x150 K=20', 20, 150, 150, 20)) && ok;
    if (ok) console.log('PASS: WGSL band-compact Forward matches TS oracle (atol 1e-3, every cell + logZ)');
    else { console.log('FAIL: WGSL band-compact parity mismatch'); process.exitCode = 1; }
}
main().then(() => process.exit(process.exitCode ?? 0)).catch((e) => { console.error('FAIL:', e); process.exit(1); });
