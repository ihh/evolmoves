/**
 * BMTR (\secref{batchforward}) parity harness — the batched SCALAR linear-space Forward
 * (ts/webgpu/dispatchers/smide-batched.ts, one dispatch for N candidates) vs the TS
 * reference `forwardLikelihoodLinearSpace` per candidate.  f32 GPU tier ⇒ atol 1e-3.
 *
 * Run:  node-gpu --import tsx ts/webgpu/scripts/run-smide-batched-parity.ts
 * SKIPs cleanly (exit 0) when no GPU host is available (bare node/tsx ⇒ WASM-only).
 * process.exit(0) at the end sidesteps the Dawn-Node teardown hang.
 */
import '../../wasm/node-preload';  // FIRST: WASM loadable under ESM on any Node (ts/wasm/node-preload.ts)
import { SmidePairHMM, SmideStateIndex, forwardLikelihoodLinearSpace, makeSmideLinSpaceCtx } from '../../smide';
import { FullEnvelope } from '../../envelope';
import { LogProfile } from '../../felsenstein';
import { Real } from '../../mathutil';
import { tryGetHost } from '../host';
import { smideForwardScalarBatchedWebGPU, smideForwardScalarBatchedChunked } from '../dispatchers/smide-batched';

const alphabet = ['A', 'C', 'G', 'T'];
const A = 4;
const logOrNinf = (p: number): number => (p > 0 ? Math.log(p) : -Infinity);
const logRow = (row: number[]): number[] => row.map(logOrNinf);

/** A candidate HMM whose indel/transition profile varies with `t` (a proxy for the
 *  per-candidate branch/pendant length) + a mildly non-uniform substitution matrix. */
function makeHMM(t: number): SmidePairHMM {
    const hmm = new SmidePairHMM(alphabet);
    const set = (f: SmideStateIndex, to: SmideStateIndex, p: number) => hmm.setLogTransitionMatrixEntry(f, to, logOrNinf(p));
    const S = SmideStateIndex.SmideStateS, M = SmideStateIndex.SmideStateM, I = SmideStateIndex.SmideStateI, D = SmideStateIndex.SmideStateD, E = SmideStateIndex.SmideStateE;
    const ins = Math.min(0.2, 0.02 + 0.15 * t);   // more indel as t grows
    const del = Math.min(0.2, 0.02 + 0.12 * t);
    const mm = 1 - ins - del - 0.01;
    set(S, M, mm); set(S, I, ins); set(S, D, del); set(S, E, 0.01);
    set(M, M, mm); set(M, I, ins); set(M, D, del); set(M, E, 0.01);
    set(I, M, mm); set(I, I, ins); set(I, D, del); set(I, E, 0.01);
    set(D, M, mm); set(D, I, 0);   set(D, D, del + ins); set(D, E, 0.01);
    const p = 0.7 - 0.3 * t, q = (1 - p) / 3;
    const sub = [[p, q, q, q], [q, p, q, q], [q, q, p, q], [q, q, q, p]];
    hmm.setLogSubstitutionMatrix(sub.map(logRow));
    hmm.setLogInsertionProbabilities(logRow([0.25, 0.25, 0.25, 0.25]));
    hmm.setLogDeletionProbabilities(logRow([0.25, 0.25, 0.25, 0.25]));
    return hmm;
}
function seqProfile(seq: number[]): LogProfile {
    return seq.map(s => { const p = new Array(A).fill(-Infinity); p[s] = 0; return p; });
}
function randSeq(len: number, seed: number): number[] {
    let s = (seed >>> 0) || 1;
    const out: number[] = [];
    for (let i = 0; i < len; i++) { s = (1103515245 * s + 12345) >>> 0; out.push(s % A); }
    return out;
}

async function main() {
    const host = await tryGetHost();
    if (host === null) { console.log('SKIP run-smide-batched-parity: no GPU host (bare node/tsx ⇒ WASM-only).'); process.exit(0); }
    console.log('GPU host OK:', host.device.label);

    // A batch spanning several sizes (all padded to the max bin (LX,LY) inside the dispatcher).
    const specs = [
        { lx: 12, ly: 10, t: 0.1 }, { lx: 20, ly: 24, t: 0.4 }, { lx: 33, ly: 30, t: 0.7 },
        { lx: 8, ly: 15, t: 0.2 }, { lx: 40, ly: 40, t: 0.9 }, { lx: 5, ly: 5, t: 0.05 },
        { lx: 64, ly: 50, t: 0.6 }, { lx: 1, ly: 1, t: 0.3 }, { lx: 27, ly: 41, t: 0.5 },
        { lx: 100, ly: 90, t: 0.8 },
    ];
    const refs: Real[] = [];
    const ctxs = specs.map((sp, b) => {
        const hmm = makeHMM(sp.t);
        const x = seqProfile(randSeq(sp.lx, 1000 + b));
        const y = seqProfile(randSeq(sp.ly, 5000 + b));
        const env = FullEnvelope(sp.lx, sp.ly, hmm.getNumStates());
        refs.push(forwardLikelihoodLinearSpace(hmm, x, y, env));
        return makeSmideLinSpaceCtx(hmm, x, y, env);
    });

    const gpu = await smideForwardScalarBatchedWebGPU(host, ctxs);

    let maxAbs = 0, fails = 0;
    for (let b = 0; b < specs.length; b++) {
        const d = Math.abs(gpu[b] - refs[b]);
        maxAbs = Math.max(maxAbs, d);
        const ok = d < 1e-3 || (!Number.isFinite(gpu[b]) && !Number.isFinite(refs[b]));
        if (!ok) { fails++; console.log(`  FAIL b=${b} (Lx=${specs[b].lx},Ly=${specs[b].ly}): gpu=${gpu[b].toFixed(6)} ref=${refs[b].toFixed(6)} |Δ|=${d.toExponential(3)}`); }
        else console.log(`  ok   b=${b} (Lx=${specs[b].lx},Ly=${specs[b].ly}): gpu=${gpu[b].toFixed(5)} ref=${refs[b].toFixed(5)} |Δ|=${d.toExponential(2)}`);
    }
    console.log(fails === 0 ? `PASS run-smide-batched-parity: ${specs.length} candidates, maxAbs=${maxAbs.toExponential(3)} < 1e-3` : `FAIL run-smide-batched-parity: ${fails}/${specs.length} candidates, maxAbs=${maxAbs.toExponential(3)}`);

    // CHUNKING (probe-batch-capacity): dispatching in capacity-bounded chunks must reproduce the
    // single all-N dispatch EXACTLY (each candidate reads only its own true (Lx,Ly); padding to a
    // chunk-local bin never enters the arithmetic).  Force a tiny cap so several chunks are exercised.
    const chunked = await smideForwardScalarBatchedChunked(host, ctxs, 3);
    let chunkMax = 0;
    for (let b = 0; b < specs.length; b++) {
        const dc = Math.abs(chunked[b] - gpu[b]);
        if (Number.isFinite(chunked[b]) || Number.isFinite(gpu[b])) chunkMax = Math.max(chunkMax, dc);
    }
    const chunkOK = chunkMax === 0;   // bit-identical: same kernel, same per-candidate inputs
    console.log(chunkOK
        ? `PASS chunked(cap=3)==single dispatch: maxAbs=${chunkMax.toExponential(3)} (bit-identical)`
        : `FAIL chunked(cap=3) vs single: maxAbs=${chunkMax.toExponential(3)} (expected 0)`);
    if (!chunkOK) fails++;

    process.exit(fails === 0 ? 0 : 1);
}
main().catch(e => { console.error('THREW', e); process.exit(1); });
